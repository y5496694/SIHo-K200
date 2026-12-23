"""Small CPU differential tests. This module is never imported by the runtime."""
import json
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (AutoencoderKL, DEISMultistepScheduler, EulerDiscreteScheduler,
                       MotionAdapter, UNet2DConditionModel, UNetMotionModel)
from transformers import CLIPTextConfig, CLIPTextModel

from .graph import Graph
from .checkpoint import load_component
from .compare import compare
from .parallel import Pair, VideoBranches
from .weights import WeightCache, prepare
from .pipeline import coefficients, generate, integrate
from .__main__ import main, parse_args


class Reference:
    def __init__(self):
        self.uploads = 0
        self.peer_bytes = 0

    def tensor(self, x):
        self.uploads += 1
        return torch.as_tensor(x)

    def snapshot(self):
        return dict(uploads=self.uploads, readbacks=0, calls=0, peer_bytes=self.peer_bytes)

    def peer(self, x):
        self.peer_bytes += x.numel()*x.element_size()
        return x.clone()

    pack = staticmethod(lambda w:w)

    linear = staticmethod(F.linear)
    conv = staticmethod(F.conv2d)
    group_norm = staticmethod(F.group_norm)
    norm = staticmethod(lambda x, w, b, eps: F.layer_norm(x, (x.shape[-1],), w, b, eps))
    scale = staticmethod(lambda x, a, b=0: x*a+b)
    add = staticmethod(torch.add)
    mul = staticmethod(torch.mul)
    sigmoid = staticmethod(torch.sigmoid)
    silu = staticmethod(F.silu)
    gelu = staticmethod(F.gelu)
    softmax = staticmethod(lambda x: x.softmax(-1))
    bmm = staticmethod(lambda x, y, trans_b=False: torch.bmm(x, y.transpose(1,2) if trans_b else y))
    transpose = staticmethod(lambda x, axes: x.permute(*axes).contiguous())
    concat = staticmethod(torch.cat)
    upsample = staticmethod(lambda x: F.interpolate(x, scale_factor=2, mode="nearest"))
    # A native slice is either a contiguous aligned view or a dense copy.
    slice = staticmethod(lambda x, axis, start, end: x.narrow(axis, start, end-start).contiguous())
    embedding = staticmethod(lambda w, ids: F.embedding(torch.as_tensor(ids), w))
    sync = staticmethod(lambda: None)


class Differential(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.g = Graph(Reference(), score_elements=700)

    @torch.no_grad()
    def test_clip(self):
        config = CLIPTextConfig(vocab_size=64, hidden_size=32, intermediate_size=128,
                                num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=9)
        net = CLIPTextModel(config).eval()
        ids = torch.randint(0,64,(2,9))
        mask = torch.full((1,9,9), -10000.).triu(1)
        torch.testing.assert_close(self.g.text(net.text_model, ids, mask), net(ids).last_hidden_state,
                                   atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_vae(self):
        net = AutoencoderKL(block_out_channels=(32,64), layers_per_block=1,
                            down_block_types=("DownEncoderBlock2D",)*2,
                            up_block_types=("UpDecoderBlock2D",)*2).eval()
        x = torch.randn(1,4,8,8)
        torch.testing.assert_close(self.g.decode(net,x), net.decode(x).sample, atol=1e-5, rtol=1e-5)

    def run_unet(self, video):
        net = UNet2DConditionModel(sample_size=8, block_out_channels=(32,64),
                                    layers_per_block=1, cross_attention_dim=32, attention_head_dim=4,
                                    down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
                                    up_block_types=("UpBlock2D","CrossAttnUpBlock2D")).eval()
        t = torch.tensor([280])
        x = torch.randn(2,4,8,8)
        text = torch.randn(2,9,32)
        if video:
            adapter = MotionAdapter(block_out_channels=(32,64), motion_layers_per_block=1,
                                    motion_num_attention_heads=4)
            net = UNetMotionModel.from_unet2d(net, adapter).eval()
            ref = net(x.transpose(0,1)[None],t,text).sample[0].transpose(0,1)
        else:
            ref = net(x,t,text).sample
        for _ in range(2):
            actual = self.g.unet(net,x,net.time_proj(t),text,frames=2 if video else 1)
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_image(self):
        self.run_unet(False)

    @torch.no_grad()
    def test_video(self):
        self.run_unet(True)

    @torch.no_grad()
    def test_video_exchanges(self):
        first, second = Reference(), Reference()
        d = VideoBranches(first, second)
        for frames, h, w in ((2,1,1), (3,5,5), (4,3,3), (5,4,4), (6,4,5), (31,3,3)):
            c = 8
            x = torch.randn(frames, c, h, w)
            x[frames//2:] += 2
            weight, bias = torch.randn(c), torch.randn(c)
            split = d.split_frames(x)
            if frames % 2:
                # Poison the extra row to catch leaks into temporal statistics.
                split.b[-1] = 10000
            seq = d.to_sequences(split, frames, 4, d.replicate(weight), d.replicate(bias), 1e-5)
            expected = F.group_norm(x.transpose(0,1)[None].contiguous(), 4, weight, bias, 1e-5)
            expected = expected[0].permute(2,3,1,0).reshape(h*w,frames,c)
            torch.testing.assert_close(d.gather(seq)[:h*w], expected, atol=0, rtol=0)
            # Each output depends on all frames of its pixel, including those
            # belonging to the other PD during spatial attention.
            def temporal(a):
                return a + a.mean(1, keepdim=True)
            a = Pair(temporal(seq.a), temporal(seq.b))
            result = d.gather_frames(d.to_frames(a, split), frames)
            target = temporal(expected).permute(1,2,0).reshape(*x.shape) + x
            torch.testing.assert_close(result, target)
        with self.assertRaises(ValueError):
            d.split(torch.randn(3,4,6,6))
        self.assertEqual(first.uploads+second.uploads, 0)

    @torch.no_grad()
    def test_head_tiles(self):
        class Counts(Reference):
            def __init__(self):
                super().__init__()
                self.scores = []

            def bmm(self, x, y, trans_b=False):
                if trans_b:
                    self.scores.append(x.shape[0]*x.shape[1]*y.shape[1])
                return super().bmm(x, y, trans_b)

        for heads,length,keys,limit,masked,tiles in (
                (5,16,16,768,False,4), (5,16,16,128,False,10),
                (5,16,16,256,True,0), (5,16,12,256,False,0),
                (5,17,17,340,False,0), (1,16,16,512,False,0)):
            d = Counts()
            graph = Graph(d, score_elements=limit, head_tiles=True)
            q = torch.randn(2*heads,length,8)
            k, v = torch.randn(2,2*heads,keys,8)
            mask = torch.randn(1,length,keys) if masked else None
            out = graph.attend(q,k,v,heads,mask)
            reference = Graph(Reference()).attend(q,k,v,heads,mask)
            torch.testing.assert_close(out, reference, atol=1e-6, rtol=1e-6)
            self.assertEqual(graph.head_blocks, tiles)
            self.assertLessEqual(max(d.scores), limit)

    def test_compare(self):
        info = dict(mode="image", backend="resident", frames=1, width=2, height=1, output="a.png",
                    seed=14, k200={"0":dict(readbacks=1, card_to_host_bytes=24, device_failed=False)},
                    timings=dict(loop_calls=1, loop_uploads=0, loop_readbacks=0, total_s=6, denoising_s=3))
        alt = dict(info, output="b.png", timings=dict(info["timings"], total_s=4, denoising_s=1))
        raw = {"a.png":bytes(6), "b.png":bytes([255,0,16,0,0,0])}
        with patch(__package__+".compare.decode", lambda report:[raw[report["output"]]]):
            delta = compare(info,alt)
            self.assertEqual(delta["max_abs"],255)
            self.assertEqual(delta["differing_rgb_values"],2)
            self.assertEqual(delta["mean_abs"],271/6)
            self.assertEqual(delta["total_ratio"],1.5)
            self.assertEqual(delta["denoising_ratio"],3)
            self.assertIsNone(compare(info,info)["psnr_db"])
            for invalid in (dict(info, seed=1), dict(info, negative_prompt=True),
                            dict(info, timings=dict(info["timings"], loop_uploads=1))):
                with self.assertRaises(ValueError):
                    compare(info,invalid)

    def test_compare_text_cache(self):
        # The third frame is duplicated for spatial layers on the second PD.
        devices = {str(i): dict(readbacks=2-i,card_to_host_bytes=12*(2-i),
                                device_failed=False,ops={"bmm": 2}) for i in range(2)}
        stats = dict(loop_calls=4,loop_uploads=0,loop_readbacks=0,loop_peer_bytes=64,
                     total_s=1,denoising_s=.5)
        base = dict(mode="video",backend="resident",frames=3,width=1,height=1,k200=devices,
                    output="a.mp4",parallel_video=True,timings=dict(stats,loop_text_kv_bytes=400))
        shared = dict(base,shared_text=True,timings=dict(stats,loop_text_kv_bytes=200))
        with patch(__package__+".compare.decode", lambda report:[bytes(3)]*3):
            self.assertEqual(compare(base,shared)["text_kv_ratio"],2)
            single = dict(shared,parallel_video=False,timings=dict(stats,loop_text_kv_bytes=100))
            self.assertEqual(compare(base,single)["text_kv_ratio"],4)
            legacy = dict(base,timings=stats)
            self.assertNotIn("text_kv_ratio",compare(legacy,shared))
            for bad in (dict(base,shared_text=True), dict(legacy,shared_text=True)):
                with self.assertRaises(ValueError):
                    compare(base,bad)

    @torch.no_grad()
    def test_sharded_motion_unet(self):
        net = UNet2DConditionModel(sample_size=6, block_out_channels=(32,64),
                                   layers_per_block=1, cross_attention_dim=32, attention_head_dim=4,
                                   down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
                                   up_block_types=("UpBlock2D","CrossAttnUpBlock2D")).eval()
        adapter = MotionAdapter(block_out_channels=(32,64), motion_layers_per_block=1,
                                motion_num_attention_heads=4)
        net = UNetMotionModel.from_unet2d(net, adapter).eval()
        t = torch.tensor([280])
        frames = 4
        x = torch.randn(frames,4,6,6)
        text = torch.randn(1,9,32).repeat(frames,1,1)
        ref = net(x.transpose(0,1)[None],t,text).sample[0].transpose(0,1)
        first, second = Reference(), Reference()
        graph = Graph(first, score_elements=800, pack=True, head_tiles=True)
        graph.weights = prepare("unet", graph, net, peer=second)
        d = graph.d = VideoBranches(first,second)
        before = d.snapshot()
        out = graph.unet(net, d.split(x), d.replicate(net.time_proj(t)), d.split(text), frames)
        torch.testing.assert_close(d.gather(out), ref, atol=1e-5, rtol=1e-5)
        self.assertEqual(before["uploads"], d.snapshot()["uploads"])
        self.assertGreater(d.snapshot()["peer_bytes"], before["peer_bytes"])

    @torch.no_grad()
    def test_shared_video_text(self):
        from diffusers.models.attention_processor import Attention
        mod = Attention(query_dim=32, cross_attention_dim=24, heads=4, dim_head=8).eval()
        text = torch.randn(1, 7, 24)
        for frames in (2, 3, 8, 32):
            graph = Graph(Reference(), score_elements=224, head_tiles=True)
            for _ in range(2):
                x = torch.randn(frames, 13, 32)
                actual = graph.attention(mod, x, text)
                ref = mod(x, encoder_hidden_states=text.expand(frames, -1, -1))
                torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
                k,v = graph.kv[mod]
                self.assertEqual(k.shape, (4, 7, 8))
                self.assertEqual(v.shape, k.shape)
        with self.assertRaises(ValueError):
            Graph(Reference()).attention(mod, x, text.repeat(2,1,1))

    def test_cli_defaults(self):
        def image(*extra):
            return parse_args(["image", "--prompt", "x", "--output", "new-test-clip.png", *extra])
        large = ("--width","320","--height","320","--steps","12")
        self.assertFalse(image().parallel_cfg)
        self.assertTrue(image().pack)
        self.assertFalse(image("--no-pack").pack)
        self.assertTrue(image(*large).parallel_cfg)
        self.assertFalse(image(*large,"--guidance","1").parallel_cfg)
        self.assertFalse(image(*large,"--steps","11").parallel_cfg)
        self.assertFalse(image(*large,"--device","0").parallel_cfg)
        self.assertFalse(image(*large,"--denoiser-device","1").parallel_cfg)
        self.assertFalse(image(*large,"--no-parallel-cfg").parallel_cfg)
        self.assertEqual(image("--parallel-cfg","--device","1").denoiser_device,0)
        def video(*extra):
            return parse_args(["video","--prompt","x","--output","new-test-clip.mp4",*extra])
        self.assertFalse(video().parallel_cfg)
        self.assertTrue(video().parallel_vae)
        self.assertEqual(video().second_vae,1)
        self.assertEqual(video().denoiser_device,0)
        self.assertIsNone(video("--no-parallel-vae").second_vae)
        self.assertIsNone(video("--device","0").second_vae)
        self.assertIsNone(video("--denoiser-device","1").second_vae)
        self.assertEqual(video("--device","1","--parallel-vae").second_vae,0)
        self.assertFalse(video().parallel_video)
        self.assertFalse(video().shared_text)
        self.assertTrue(video("--shared-text").shared_text)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            image("--shared-text")
        self.assertFalse(image().head_tiles)
        self.assertEqual(video("--parallel-video").denoiser_device,1)
        self.assertEqual(video("--parallel-video","--device","1").denoiser_device,0)
        self.assertTrue(video("--parallel-video","--head-tiles").head_tiles)
        self.assertEqual(image("--negative-prompt","blur").negative_prompt,"blur")
        self.assertTrue(video("--parallel-video","--frames","3").parallel_video)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            video("--parallel-video","--denoiser-device","0")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            image("--negative-prompt","text","--guidance","1")

        jobs = image("--next", "a boat", "3", "new-test-clip-b.png").jobs
        self.assertEqual([(p, s) for p, s, _ in jobs], [("x", 42), ("a boat", 3)])
        for seed, path in (("3", "./new-test-clip.png"), ("bad", "other.png"), ("1", "bad.mp4")):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                image("--next", "prompt", seed, path)

    def test_weights(self):
        model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.LayerNorm(128),
                                    torch.nn.Linear(128, 64), torch.nn.Linear(64, 3)).eval().half()
        base = Graph(Reference(), pack=True)
        base.preload(model)
        d, peer = Reference(), Reference()
        def load(cache, target=d):
            graph = Graph(target, pack=True)
            pairs = prepare("test", graph, model, peer=peer, cache=cache, bundle=True)
            graph.clear()
            return pairs
        with WeightCache() as cache:
            for _ in range(2):
                pairs = load(cache)
                for p, w in base.weights.items():
                    torch.testing.assert_close(pairs[p].a, w, atol=0, rtol=0)
                    torch.testing.assert_close(pairs[p].b, w, atol=0, rtol=0)
            self.assertEqual(cache.hits, 1)
            self.assertEqual(base.d.uploads-d.uploads, 3)
            with self.assertRaises(ValueError):
                load(cache, Reference())
            with torch.no_grad():
                model[0].weight.add_(0.25)
            with self.assertRaises(ValueError):
                load(cache)
        with self.assertRaises(RuntimeError):
            load(cache)

    def test_local_weights(self):
        from safetensors import SafetensorError
        from safetensors.torch import save_file
        model = torch.nn.Linear(4,8).eval()
        with torch.device("meta"):
            schema = torch.nn.Linear(4,8)
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            name = directory/"검증 가중치.safetensors"
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                state = {k:v.to(dtype) for k,v in model.state_dict().items()}
                save_file(state, str(name))
                args = parse_args(["image", "--prompt", "x", "--output", str(directory/"x.png"),
                                   "--unet-weights", str(name)])
                self.assertEqual(args.unet_weights, name)
                loaded = load_component(schema, name)
                for k,v in state.items():
                    torch.testing.assert_close(loaded[k], v, atol=0, rtol=0)
                del loaded
            for invalid in ({"weight":state["weight"]}, dict(state, other=torch.ones(1)),
                            dict(state, bias=torch.zeros(7)),
                            dict(state, weight=torch.zeros(8,4,dtype=torch.int32))):
                save_file(invalid, str(name))
                with self.assertRaises(ValueError):
                    load_component(schema, name)
            self.assertTrue(schema.weight.is_meta)
            with self.assertRaises(ValueError):
                load_component(schema, directory/"missing.safetensors")
            unsafe = directory/"model.pt"
            unsafe.write_bytes(b"not a safetensors component")
            with self.assertRaises(ValueError):
                load_component(schema, unsafe)
            name.write_bytes(b"bad header")
            with self.assertRaises(SafetensorError):
                load_component(schema, name)

    def test_ldm_mapping(self):
        """Compare against the installed converter without any local checkpoints."""
        from .check_ldm import check_names
        cfg = CLIPTextConfig(vocab_size=64, hidden_size=32, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=77)
        text = CLIPTextModel(cfg).eval()
        unet = UNet2DConditionModel(sample_size=8, block_out_channels=(32,32,64,64), layers_per_block=2,
                                   cross_attention_dim=32, attention_head_dim=4).eval()
        vae = AutoencoderKL(block_out_channels=(32,32,64,64), layers_per_block=2,
                            down_block_types=("DownEncoderBlock2D",)*4,
                            up_block_types=("UpDecoderBlock2D",)*4).eval()
        tensors = check_names(dict(text=text, unet=unet, vae=vae))
        shape = tensors["first_stage_model.decoder.mid.attn_1.q.weight"].shape
        self.assertEqual(shape, (64,64,1,1))
        self.assertIn("model.diffusion_model.output_blocks.2.1.conv.weight",tensors)
        self.assertIn("model.diffusion_model.output_blocks.5.2.conv.weight",tensors)

    def test_ldm_validation(self):
        from safetensors.torch import save_file
        from .ldm import load_ldm
        # Explicitly specify source names and tensor geometry. The LDM VAE
        # projection may only drop unit spatial dimensions.
        clip = "cond_stage_model.transformer.text_model.embeddings."
        key = "first_stage_model.encoder.mid.attn_1.proj_out.weight"
        shape = (4,4)
        states = [
            {"text_model.embeddings.position_embedding.weight": torch.ones(77,4).half()},
            {"down_blocks.0.resnets.1.conv1.bias": torch.arange(4).bfloat16()},
            {"encoder.mid_block.attentions.0.to_out.0.weight": torch.randn(shape)},
        ]
        models = [SimpleNamespace(state_dict=lambda s=s: s) for s in states]
        checkpoint = {clip+"position_embedding.weight": next(iter(states[0].values())),
                      "model.diffusion_model.input_blocks.2.0.in_layers.2.bias": next(iter(states[1].values())),
                      key: next(iter(states[2].values())).reshape(4,4,1,1)}
        position = clip+"position_ids"
        with TemporaryDirectory() as temp:
            target = Path(temp)/"sd15.safetensors"
            for extra in ({}, {position: torch.arange(77).reshape(1,77),
                              "model_ema.num_updates": torch.tensor(10), "model_ema.decay": torch.tensor(.99)}):
                save_file({**checkpoint, **extra},str(target))
                actual = load_ldm(*models,target)
                for name,expected in zip(("text","unet","vae"), states):
                    torch.testing.assert_close(actual[name], expected, atol=0, rtol=0)
                del actual
            for bad in ({key: torch.randn(4,4,3,3)}, {key: torch.ones(4,4,1,1,dtype=torch.int32)},
                        {position: torch.arange(77).flip(0).reshape(1,77)},
                        {"model_ema.decay": torch.ones(2)}, {"extra": torch.zeros(1)},
                        {key: None}):
                state = {k:v for k,v in {**checkpoint, **bad}.items() if v is not None}
                save_file(state, str(target))
                with self.assertRaises(ValueError):
                    load_ldm(*models,target)

    def test_ldm_assets(self):
        from .models import _assets
        overrides = {"text":None,"unet":None,"vae":None}
        with patch("huggingface_hub.snapshot_download",return_value="folder") as fetch:
            _assets(False, True, "sd15.safetensors", overrides)
            self.assertTrue(fetch.call_args.kwargs["local_files_only"])
            files = fetch.call_args.kwargs["allow_patterns"]
            self.assertFalse(any(x.endswith(".safetensors") for x in files))
            self.assertIn("scheduler/scheduler_config.json",files)
            _assets(False, True, None, dict(overrides, unet="unet.safetensors"))
            files = fetch.call_args.kwargs["allow_patterns"]
            self.assertNotIn("unet/*.fp16.safetensors",files)
            self.assertIn("vae/*.fp16.safetensors",files)

    def test_lora(self):
        from dataclasses import replace
        from safetensors.torch import save_file
        from .lora import load_adapters
        text = torch.nn.Sequential(torch.nn.Linear(6,12)).eval()
        net = torch.nn.Sequential(torch.nn.Conv2d(4,12,3,bias=False), torch.nn.Conv2d(12,4,1)).eval()
        down,up = torch.randn(2,6),torch.randn(12,2)
        a,b = torch.randn(3,4,3,3),torch.randn(12,3,1,1)
        c,e = torch.randn(2,12),torch.randn(4,2)
        with TemporaryDirectory() as temp:
            first, second = (Path(temp)/f"{i}.safetensors" for i in (1,2))
            save_file({"text_encoder.0.lora_A.weight":down,"text_encoder.0.lora_B.weight":up,
                       "lora_unet_0.lora_down.weight":a,"lora_unet_0.lora_up.weight":b,
                       "lora_unet_0.alpha":torch.tensor(6.),
                       "unet.1.lora.down.weight":c,"unet.1.lora.up.weight":e}, str(first))
            save_file({"lora_te_0.lora_down.weight":down,"lora_te_0.lora_up.weight":up,
                       "lora_te_0.alpha":torch.tensor([1.])}, str(second))
            patches, report = load_adapters(text,net,[(first,.6),(second,-.4)])
            self.assertEqual(report,[dict(scale=.6,layers=3,max_rank=3),dict(scale=-.4,layers=1,max_rank=2)])
            # Only mutate a private copy for the version check below.
            updated, other = patches[text[0].weight]
            patches[text[0].weight] = replace(updated, down=updated.down.clone()), other
            d,peer = Reference(),Reference()
            snapshots = [x.weight.detach().clone() for x in (text[0],net[0],net[1])]
            with WeightCache() as cache:
                def load(changes):
                    graph = Graph(d,pack=True,updates=changes)
                    return prepare("patch",graph,text,net,peer=peer,cache=cache)
                values = load(patches)
                for param,expect in ((text[0].weight,snapshots[0]+.4*(up@down)),
                                     (net[0].weight,snapshots[1]+1.2*(b.reshape(12,3)@a.reshape(3,-1)).reshape(12,4,3,3)),
                                     (net[1].weight,snapshots[2]+.6*(e@c).reshape(4,12,1,1))):
                    torch.testing.assert_close(values[param].a,expect)
                    torch.testing.assert_close(values[param].b,expect)
                before = d.uploads
                load(patches)
                self.assertEqual(d.uploads,before)
                self.assertEqual(cache.hits,1)
                with self.assertRaises(ValueError):
                    load({})
                patches[text[0].weight][0].down.add_(1)
                with self.assertRaises(ValueError):
                    load(patches)
            for layer,old in zip((text[0],net[0],net[1]), snapshots):
                torch.testing.assert_close(layer.weight,old,atol=0,rtol=0)
            disabled, _ = load_adapters(text,net,[(first,0.)])
            graph = Graph(Reference(), updates=disabled)
            graph.preload(text,net)
            self.assertEqual(graph.d.uploads, len(graph.weights))
            for layer,old in zip((text[0],net[0],net[1]), snapshots):
                torch.testing.assert_close(graph.weights[layer.weight],old,atol=0,rtol=0)

    def test_lora_validation(self):
        from safetensors.torch import save_file
        from .lora import load_adapters
        text = torch.nn.Sequential(torch.nn.Linear(6,12)).eval()
        net = torch.nn.Sequential(torch.nn.Linear(6,12)).eval()
        a,b = "unet.0.lora_A.weight","unet.0.lora_B.weight"
        good = {a:torch.randn(2,6),b:torch.randn(12,2)}
        with TemporaryDirectory() as temp:
            f = Path(temp)/"adapter.safetensors"
            for bad in ({a:good[a]}, {**good,"unet.0.dora_scale":torch.ones(12)},
                        {**good,a:torch.zeros(2,6,dtype=torch.int32)}, {**good,b:torch.ones(12,3)},
                        {**good,"unet.0.alpha":torch.tensor(float("nan"))},
                        {**good,"unet.0.alpha":torch.ones(2)}, {a:torch.ones(0,6), b:torch.ones(12,0)},
                        {"unet.1.lora_A.weight":good[a],"unet.1.lora_B.weight":good[b]},
                        {**good,"lora_unet_0.lora_down.weight":good[a].clone(),
                         "lora_unet_0.lora_up.weight":good[b].clone()}):
                save_file(bad,str(f))
                with self.assertRaises(ValueError):
                    load_adapters(text,net,[(f,1.)])
            argv = ["image","--prompt","test","--output",str(Path(temp)/"out.png")]
            for invalid in (["--lora-scale","1"],["--lora",str(f),"--lora-scale","inf"],
                            ["--lora",str(f),"--lora-scale","1","--lora-scale","2"]):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse_args(argv+invalid)
            two = argv+["--lora",str(f)]*2
            self.assertEqual(parse_args(two).adapters,[(f,1.),(f,1.)])
            self.assertEqual(parse_args(two+["--lora-scale",".7"]).adapters,[(f,.7),(f,.7)])
            self.assertEqual(parse_args(two+["--lora-scale",".7","--lora-scale","0"]).adapters,
                             [(f,.7),(f,0.)])

    def test_media_command_options(self):
        """Exercise both CLI reports without the native library or a model download."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            checkpoint = directory/"local.safetensors"
            checkpoint.touch()  # This test substitutes the loader, not the CLI parser.
            local_args = [arg for name in ("text","unet","vae")
                          for arg in ("--"+name+"-weights", str(checkpoint))]
            for mode, extension, frames, flags in (
                    ("image", "png", 1, ["--parallel-cfg","--negative-prompt","blur"]),
                    ("video", "mp4", 5, ["--parallel-video","--frames","5","--shared-text"])):
                argv = [mode,"--offline","--output",str(directory/("x."+extension)),
                        "--prompt","boat","--width","64","--height","64","--load-threads","1",
                        "--head-tiles","--score-mb","16",*flags]
                with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as done:
                    parse_args([mode,"--help"])
                self.assertEqual(done.exception.code,0)
                for flag in ("--head-tiles","--checkpoint","--lora","--lora-scale",flags[0],*local_args[::2]):
                    self.assertIn(flag,output.getvalue())
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse_args([*argv,"--unet-weights",str(directory/"missing.safetensors")])

                class Device:
                    def __init__(self, index):
                        self.reads = frames if index == 0 else 0

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        pass

                    def snapshot(self):
                        return dict(readbacks=self.reads, card_to_host_bytes=self.reads*64*64*12)

                pixels = np.arange(frames*64*64*3,dtype=np.uint8).reshape(frames,64,64,3)
                with ExitStack() as stack:
                    load = stack.enter_context(patch(__package__+".models.load"))
                    run = stack.enter_context(patch(__package__+".pipeline.generate",
                                                    return_value=(pixels,{})))
                    encode = stack.enter_context(patch("media.__main__.encode"))
                    stack.enter_context(patch.dict("sys.modules", {"k200.resident":SimpleNamespace(Device=Device)}))
                    report = stack.enter_context(redirect_stdout(StringIO()))
                    metadata = [dict(scale=.75,layers=2,max_rank=64)]
                    load.return_value.lora_report = metadata
                    options = (["--checkpoint",str(checkpoint),"--lora",str(checkpoint),
                                "--lora-scale",".75"] if frames > 1 else [])
                    main([*argv,*options,*local_args])
                    load.assert_called_once_with(mode=="video", True, text_weights=checkpoint,
                                                 unet_weights=checkpoint, vae_weights=checkpoint,
                                                 checkpoint=checkpoint if frames > 1 else None,
                                                 adapters=[(checkpoint,.75)] if frames > 1 else [])
                    encode.assert_called_once()
                    self.assertEqual(run.call_args.kwargs["negative_prompt"],"blur" if frames==1 else "")
                    self.assertEqual(run.call_args.kwargs["parallel_video"],frames>1)
                    self.assertEqual(run.call_args.kwargs["shared_text"],frames>1)
                record = json.loads(report.getvalue())
                self.assertEqual(record["local_weights"],["text","unet","vae"])
                self.assertEqual(record["local_checkpoint"],frames>1)
                self.assertEqual(record.get("lora"),metadata if frames>1 else None)
                self.assertNotIn(str(checkpoint),report.getvalue())
                self.assertEqual(record["negative_prompt"],frames==1)
                self.assertEqual(record["parallel_video"],frames>1)
                self.assertEqual(record.get("shared_text",False),frames>1)
                self.assertTrue(record["head_tiles"])
                self.assertEqual(record["score_mb"],16)

    def test_coefficients(self):
        for steps, scheduler in [(4, EulerDiscreteScheduler(timestep_spacing="trailing")),
                                 (8, DEISMultistepScheduler()), (16, DEISMultistepScheduler())]:
            scheduler.set_timesteps(steps)
            rows = coefficients(scheduler, isinstance(scheduler, EulerDiscreteScheduler))
            x = torch.randn(1,4,8,8)
            prev = None
            for row, t in zip(rows, scheduler.timesteps, strict=True):
                eps = torch.randn_like(x)
                torch.testing.assert_close(row[0]*x, scheduler.scale_model_input(x,t))
                actual = integrate(Reference(),x,eps,prev,row)
                x = scheduler.step(eps,t,x).prev_sample
                torch.testing.assert_close(actual,x,atol=1e-4,rtol=1e-4)
                prev = eps

    @staticmethod
    def _tiny_pipe():
        class Tokens:
            model_max_length = 9
            def __call__(self, prompts, **kwargs):
                ids = [(np.arange(9)+sum(map(ord, p)))%64 for p in prompts]
                return SimpleNamespace(input_ids=np.stack(ids))

        cfg = CLIPTextConfig(vocab_size=64, hidden_size=32, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=9)
        unet = UNet2DConditionModel(sample_size=8, block_out_channels=(32,64),
                                   layers_per_block=1, cross_attention_dim=32, attention_head_dim=4,
                                   down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
                                   up_block_types=("UpBlock2D","CrossAttnUpBlock2D")).eval()
        vae = AutoencoderKL(block_out_channels=(32,)*4, layers_per_block=1,
                            down_block_types=("DownEncoderBlock2D",)*4,
                            up_block_types=("UpDecoderBlock2D",)*4).eval()
        return SimpleNamespace(tokenizer=Tokens(), text_encoder=CLIPTextModel(cfg).eval(), vae=vae,
                               unet=unet, scheduler=DEISMultistepScheduler())

    @torch.no_grad()
    def test_lora_pipeline(self):
        """Match two explicitly merged reference matrices through the full denoising loop."""
        from safetensors.torch import save_file
        from .lora import load_adapters
        pipe = self._tiny_pipe()
        targets = [
            ("lora_te_text_model_encoder_layers_0_self_attn_q_proj",
             pipe.text_encoder.text_model.encoder.layers[0].self_attn.q_proj.weight),
            ("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q",
             pipe.unet.down_blocks[0].attentions[0].transformer_blocks[0].attn1.to_q.weight),
        ]
        matrices = {}
        for name, param in targets:
            matrices[name+".lora_down.weight"] = .2*torch.randn(4,param.shape[1])
            matrices[name+".lora_up.weight"] = .2*torch.randn(param.shape[0],4)
            matrices[name+".alpha"] = torch.tensor(2)
        args = dict(device=Reference(),denoiser=Reference(),width=64,height=64,steps=3,
                    parallel_cfg=True,prompt="test",seed=5,frames=1)
        baseline, _ = generate(pipe, **args)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.safetensors"
            save_file(matrices,str(path))
            pipe.updates, _ = load_adapters(pipe.text_encoder,pipe.unet,[(path,.75)])
            with WeightCache() as cache:
                changed, stats = generate(pipe, cache=cache, **args)
                repeat, _ = generate(pipe, cache=cache, **args)
                self.assertEqual(cache.hits,3)
                self.assertEqual(stats["loop_uploads"]+stats["loop_readbacks"],0)
                self.assertFalse(np.array_equal(baseline,changed))
                np.testing.assert_array_equal(changed,repeat)
            pipe.updates = {}
        for name, param in targets:
            update = matrices[name+".lora_up.weight"] @ matrices[name+".lora_down.weight"]
            param.add_(.375*update)
        explicit, _ = generate(pipe, **args)
        np.testing.assert_array_equal(changed,explicit)

    @torch.no_grad()
    def test_pipeline_preload(self):
        pipe = self._tiny_pipe()
        unet = pipe.unet
        for frames in (1,3,4):
            if frames > 1:
                adapter = MotionAdapter(block_out_channels=(32,64), motion_layers_per_block=1,
                                        motion_num_attention_heads=4)
                pipe.unet = UNetMotionModel.from_unet2d(unet, adapter).eval()
                pipe.scheduler = EulerDiscreteScheduler(timestep_spacing="trailing")
            d = Reference()
            rgb, timing = generate(pipe,device=d,denoiser=d,width=64,height=64,steps=3,
                                    prompt="test",seed=5,frames=frames)
            self.assertEqual(np.shape(rgb),(frames,64,64,3))
            self.assertEqual(timing["loop_uploads"],0)
            if frames == 1:
                rgb2, timing = generate(pipe,device=Reference(),denoiser=Reference(),width=64,height=64,
                                        steps=3,prompt="test",seed=5,frames=1,parallel_cfg=True)
                self.assertEqual(timing["loop_peer_bytes"],3*2*4*8*8*4)
                self.assertEqual(timing["loop_uploads"],0)
                np.testing.assert_allclose(rgb2,rgb,rtol=0,atol=1)
                control, _ = generate(pipe, device=d, denoiser=d, width=64, height=64,
                                      steps=3, prompt="test", negative_prompt="blur", seed=5, frames=1)
                negative, report = generate(pipe, device=Reference(), denoiser=Reference(),
                                            width=64, height=64, steps=3, prompt="test", seed=5,
                                            frames=1, negative_prompt="blur", parallel_cfg=True)
                self.assertFalse(np.array_equal(negative, rgb))
                self.assertEqual(report["loop_uploads"], 0)
                np.testing.assert_allclose(negative,control,rtol=0,atol=1)
            else:
                primary, secondary = Reference(), Reference()
                rgb2, timing = generate(pipe,device=primary,denoiser=primary,width=64,height=64,
                                        steps=3,prompt="test",seed=5,frames=frames,second_vae=secondary)
                self.assertEqual(timing["loop_uploads"],0)
                self.assertEqual(secondary.uploads,0)
                self.assertGreater(secondary.peer_bytes,0)
                np.testing.assert_array_equal(rgb2,rgb)
                sharded, report = generate(pipe, device=primary, denoiser=secondary,
                                          width=64, height=64, steps=3, prompt="test", seed=5,
                                          frames=frames, parallel_video=True, head_tiles=True)
                self.assertGreater(report["loop_peer_bytes"],0)
                self.assertEqual(report["loop_uploads"],0)
                self.assertEqual(secondary.uploads,0)
                np.testing.assert_allclose(sharded,rgb,rtol=0,atol=1)
                for split in (False,True):
                    shared, data = generate(pipe, device=primary, denoiser=secondary if split else primary,
                                            width=64, height=64, steps=3, prompt="test", seed=5,
                                            frames=frames, parallel_video=split, head_tiles=True,
                                            shared_text=True)
                    np.testing.assert_allclose(shared, rgb, rtol=0, atol=1)
                    self.assertEqual(data["loop_uploads"]+data["loop_readbacks"],0)
                    self.assertGreater(data["loop_text_kv_bytes"],0)
                    expected = report if split else timing
                    copies = (frames+1)//2 if split else frames
                    self.assertEqual(data["loop_text_kv_bytes"]*copies,expected["loop_text_kv_bytes"])

            # A cache retains only checkpoint tensors. Changing a prompt
            # must invalidate projected attention keys and values.
            primary, secondary = Reference(), Reference()
            args = dict(device=primary, denoiser=secondary if frames in (1,4) else primary,
                        width=64, height=64, steps=3, frames=frames, parallel_cfg=frames==1,
                        parallel_video=frames==4,
                        second_vae=secondary if frames>1 else None)
            with WeightCache() as cache:
                for i, prompt in enumerate(("first", "second", "first")):
                    control, _ = generate(pipe, prompt=prompt, seed=5, bundle=False, **args)
                    before = primary.uploads
                    got, timings = generate(pipe, prompt=prompt, seed=5, cache=cache,
                                            bundle=True, **args)
                    self.assertEqual(cache.hits, i*3)
                    self.assertEqual(timings["loop_uploads"], 0)
                    self.assertEqual(timings["loop_readbacks"], 0)
                    if i:
                        # The CPU mock embedding consumes token IDs directly.
                        self.assertEqual(primary.uploads-before, 3)
                    np.testing.assert_array_equal(got, control)


if __name__ == "__main__":
    unittest.main()
