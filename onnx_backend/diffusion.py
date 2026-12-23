"""Offline, untrained diffusion components exported from diffusers and Transformers."""
import argparse
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from .lower import compile_program, plan


COMPONENTS = ("vae_decoder","unet","motion","text")
CASES = (*COMPONENTS,"resample","tiled")
EXTRAS = ("upsampler","text_dynamic","vae_dynamic","unet_dynamic")


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers import AutoencoderKL
        self.model = AutoencoderKL(block_out_channels=(32,64), layers_per_block=1,
                                   down_block_types=("DownEncoderBlock2D",)*2,
                                   up_block_types=("UpDecoderBlock2D",)*2)

    def forward(self,latent):
        return self.model.decode(latent,return_dict=False)[0]


class Denoiser(nn.Module):
    def __init__(self, motion):
        super().__init__()
        from diffusers import MotionAdapter, UNet2DConditionModel, UNetMotionModel
        self.model = UNet2DConditionModel(sample_size=8,block_out_channels=(32,64),
                         layers_per_block=1,cross_attention_dim=32,attention_head_dim=4,
                         down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
                         up_block_types=("UpBlock2D","CrossAttnUpBlock2D"))
        if motion:
            adapter = MotionAdapter(block_out_channels=(32,64),motion_layers_per_block=1,
                                    motion_num_attention_heads=4)
            self.model = UNetMotionModel.from_unet2d(self.model,adapter)

    def forward(self,latent,time,text):
        return self.model(latent,time,text,return_dict=False)[0]


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import CLIPTextConfig, CLIPTextModel
        cfg = CLIPTextConfig(vocab_size=256,hidden_size=64,intermediate_size=128,
                             num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=9)
        self.model = CLIPTextModel(cfg)

    def forward(self,tokens):
        return self.model(tokens,return_dict=False)[0]


class Resample(nn.Module):
    def forward(self,image):
        nearest = nn.functional.interpolate(image,scale_factor=2,mode="nearest")
        return nn.functional.interpolate(nearest,size=(23,31),mode="bilinear",align_corners=False)


class Tiled(nn.Module):
    def forward(self,q,k,v):
        return nn.functional.scaled_dot_product_attention(q,k,v)


class Upsampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode = nn.Sequential(nn.ConvTranspose2d(16,32,4,2,1),nn.SiLU(),
                                    nn.PixelShuffle(2),nn.Conv2d(8,3,3,padding=1))

    def forward(self,latent):
        return self.decode(latent)


@torch.no_grad()
def export(name):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(281)
        dynamic = name.endswith("_dynamic")
        if name in ("vae_decoder","vae_dynamic"):
            m = Decoder()
            data = dict(latent=torch.randn(1,4,8,8))
        elif name in ("unet","motion","unet_dynamic"):
            m = Denoiser(name=="motion")
            shape = (1,4,2,8,8) if name=="motion" else (2,4,8,8)
            data = dict(latent=torch.randn(shape),time=torch.tensor([284.]),text=torch.randn(2,9,32))
        elif name in ("text","text_dynamic"):
            m = Text()
            data = dict(tokens=torch.randint(0,256,(2,9)))
        elif name == "resample":
            m = Resample()
            data = dict(image=torch.randn(1,3,13,16))
        elif name == "tiled":
            m = Tiled()
            data = {key:torch.randn(1,4,2048,32) for key in "qkv"}
        elif name == "upsampler":
            m = Upsampler()
            data = dict(latent=torch.randn(1,16,8,8))
        else:
            raise ValueError(f"unsupported model {name}")
        m.eval()
        axes = None
        if dynamic:
            axes = {k:({0:"batch",2:"h",3:"w"} if k=="latent" else {0:"batch",1:"length"})
                    for k in data if k!="time"}
            axes["y"] = {0:"batch",2:"height",3:"width"} if "latent" in data else {0:"batch",1:"length"}
        with BytesIO() as stream:
            torch.onnx.export(m,tuple(data.values()),stream,dynamo=False,opset_version=17,
                              input_names=list(data),output_names=["y"],dynamic_axes=axes)
            graph = onnx.load_from_string(stream.getvalue())
        onnx.checker.check_model(graph)
        # Specialize and compare with different dimensions than those traced.
        if name=="text_dynamic":
            data = dict(tokens=torch.randint(0,256,(3,6)))
        elif name=="vae_dynamic":
            data = dict(latent=torch.randn(2,4,6,10))
        elif name=="unet_dynamic":
            data = dict(latent=torch.randn(1,4,10,12),time=torch.tensor([13.]),text=torch.randn(1,13,32))
        ref = m(**data).numpy()
        return graph, {k:v.numpy() for k,v in data.items()}, ref


def trial(name, device=None, repeat=3, pack=True, folder=None):
    graph,feeds,ref = export(name)
    steps = plan(graph)
    program = compile_program(graph,steps,feeds,pack)
    header = dict(workload=name, nodes=dict(Counter(s[0] for s in steps)),count=len(steps))
    if folder is not None:
        sub = folder/name
        sub.mkdir()
        onnx.save(graph,sub/"model.onnx")
        np.savez(sub/"in.npz", **feeds)
        np.savez(sub/"reference.npz", y=ref)
    if device is None:
        return dict(**header, **program.describe())
    results, receipt = program.run(device,repeat)
    y = results["y"]
    if y.shape != ref.shape or not np.isfinite(y).all():
        raise ValueError(f"{name}: wrong output size or nonfinite values")
    err = float(np.max(np.abs(y-ref)))
    l2 = float(np.linalg.norm(y-ref)/max(np.linalg.norm(ref),1e-8))
    np.testing.assert_allclose(y,ref,atol=0.003,rtol=0.002,equal_nan=False,err_msg=name)
    if l2 > 0.002:
        raise ValueError(f"{name}: relative L2 error {l2:g} > 0.002")
    return dict(**header, **receipt, max_abs_error=err,relative_l2=l2)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",choices=CASES+EXTRAS+("extras",),nargs="?")
    cli.add_argument("--check",action="store_true",help="Compare K200 execution against separate PyTorch reference")
    cli.add_argument("--save",type=Path,help="Create a new directory with models, inputs and reference outputs")
    cli.add_argument("--device",type=int,choices=[0,1],default=0)
    cli.add_argument("--repeat",type=int,default=3)
    cli.add_argument("--no-pack",action="store_true")
    args = cli.parse_args()
    if args.repeat<1:
        cli.error("expected a positive --repeat")
    if args.check and os.environ.get("K200_GUARDED")!="1":
        cli.error("use ./run -- python -m onnx_backend.diffusion --check")
    torch.set_num_threads(1)
    names = EXTRAS if args.model=="extras" else ([args.model] if args.model else CASES)
    if args.save:
        args.save.mkdir(parents=True,exist_ok=False)
    def check_all(d):
        for name in names:
            print(json.dumps(trial(name,d,args.repeat,not args.no_pack,args.save)),flush=True)
    if args.check:
        from k200.resident import Device
        with Device(args.device) as d:
            check_all(d)
    else:
        check_all(None)


if __name__ == "__main__":
    main()
