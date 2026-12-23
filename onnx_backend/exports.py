"""Export deterministic, untrained PyTorch networks and compare their ONNX execution.

No pretrained weights are fetched. Without --check, only lower the models and
report device plans. With --check, the PyTorch evaluation is a separate oracle.
"""
import argparse
from collections import Counter
from io import BytesIO
import json
import os

import numpy as np
import onnx
import torch
from torch import nn
import torch.nn.functional as F

from .lower import compile_program, plan


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(128, 384)
        self.norm = nn.LayerNorm(128)
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.proj(x).view(b,t,3,4,32).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v)
        return self.ffn(self.norm(y.transpose(1,2).reshape(b,t,-1)+x))+x


MODELS = ("transformer","resnet18","mobilenet_v3_small","shufflenet_v2_x0_5","squeezenet1_1")


@torch.no_grad()
def export(name):
    torch.manual_seed(1826)
    if name == "transformer":
        model = SelfAttention()
        x = torch.randn(2,13,128)
    else:
        import torchvision.models as models
        model = getattr(models, name)(weights=None)
        x = torch.randn(1,3,64,64)
    model.eval()
    with BytesIO() as stream:
        torch.onnx.export(model, (x,), stream, dynamo=False, opset_version=17,
                          input_names=["x"], output_names=["y"])
        graph = onnx.load_from_string(stream.getvalue())
    onnx.checker.check_model(graph)
    return graph, {"x":x.numpy()}, model(x).numpy()


def trial(name, device=None, repeat=3, pack=True):
    graph, feeds, ref = export(name)
    steps = plan(graph)
    p = compile_program(graph, steps, feeds, pack)
    header = dict(workload=name, nodes=dict(Counter(op for op,*_ in steps)), count=len(steps))
    if device is None:
        return dict(**header, **p.describe())
    ys, report = p.run(device, repeat)
    result = ys["y"]
    if result.shape != ref.shape or not np.isfinite(result).all():
        raise ValueError(f"{name}: unexpected output shape or non-finite result")
    max_abs = float(np.abs(result-ref).max())
    rel_l2 = float(np.linalg.norm(result-ref)/max(np.linalg.norm(ref),1e-8))
    np.testing.assert_allclose(result, ref, rtol=1e-3, atol=1e-3, equal_nan=False, err_msg=name)
    return dict(**header, **report, max_abs_error=max_abs, relative_l2=rel_l2)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=MODELS, nargs="?")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--repeat", type=int, default=3)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--no-pack", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    names = [args.model] if args.model else MODELS
    if not args.check:
        for name in names:
            print(json.dumps(trial(name,pack=not args.no_pack)),flush=True)
        return
    if os.environ.get("K200_GUARDED") != "1":
        cli.error("Use ./run -- python -B -m onnx_backend.exports --check [model]")
    from k200.resident import Device
    with Device(args.device) as d:
        for name in names:
            print(json.dumps(trial(name,d,args.repeat,not args.no_pack)),flush=True)


if __name__ == "__main__":
    main()
