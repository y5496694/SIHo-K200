"""Offline layout regressions and an opt-in K200 check for FX, export and Dynamo."""
import argparse
import itertools
import json
import os
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from k200.dynamo import compile_inference
from k200.graph import _ops, compile_module
from k200.graph_ops import BooleanMask
from k200.torch_export import ExportRunner
from tests.test_graph_ops import RefDevice


class KVHeads(nn.Module):
    return_kv = True

    def forward(self, x):
        q, k, v = x.split_with_sizes([96, 32, 32], dim=-1)
        q = q.unflatten(-1, (-1, 16)).movedim(2, 1)
        k = torch.unflatten(k, -1, (2, 16)).swapaxes(1, 2)
        v = v.unflatten(-1, (2, -1)).swapdims(1, 2)
        k = torch.repeat_interleave(k, repeats=3, dim=-3, output_size=6)
        v = v.repeat_interleave(3, dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        result = out.moveaxis(1, 2).flatten(2)
        return (result, k, v) if self.return_kv else (result,)


class GroupedKV(KVHeads):
    return_kv = False


class TileAndSplit(nn.Module):
    def forward(self, x):
        a, b, c = torch.tensor_split(x, 3, dim=1)
        return (a.repeat(2, 1, 2, 1), torch.tile(b, (1, 3)), c.expand_as(a),
                torch.repeat_interleave(x, 2), x.tile(2, 1, 3), b.reshape_as(a.flatten(1)))


class VideoPixels(nn.Module):
    def __init__(self):
        super().__init__()
        self.unflatten = nn.Unflatten(-2, (4, -1))
        self.up = nn.PixelShuffle(2)
        self.down = nn.PixelUnshuffle(2)

    def forward(self, x):
        frames = self.unflatten(x).movedim(-1, -3)
        pixels = self.up(frames)
        return pixels, self.down(pixels).moveaxis(-3, -1), pixels.permute(0, 2, 1, 3, 4)


class PatchAxes(nn.Module):
    def forward(self, x):
        a, b, c = x.tensor_split((1, -2), dim=-1)
        y = torch.movedim(x, (0, -1), (-1, 1))
        return (torch.flatten(input=y, start_dim=1, end_dim=-2),
                torch.swapaxes(b, axis0=1, axis1=-1), torch.swapdims(a, -4, -3),
                torch.moveaxis(c, (-1, 0), (2, 1)))


class VideoResize(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Upsample(scale_factor=(2, 3), mode="nearest")

    def forward(self, x):
        return (F.interpolate(x, size=(8, 10, 21), mode="nearest-exact"),
                self.up(x.flatten(0, 1)),
                F.interpolate(x.flatten(0, 2), scale_factor=3))


CASES = {
    "kv_heads": (KVHeads, (2, 17, 160)),
    "grouped_kv": (GroupedKV, (2, 17, 160)),
    "tile_split": (TileAndSplit, (2, 5, 3)),
    "video_pixels": (VideoPixels, (2, 3, 20, 12)),
    "patch_axes": (PatchAxes, (2, 3, 4, 6, 5)),
    "video_resize": (VideoResize, (2, 3, 4, 5, 7)),
}
FRONTS = ("fx", "export", "compile")


class LayoutDevice(RefDevice):
    """Only test code may execute the card primitives with CPU arithmetic."""
    def __init__(self):
        super().__init__()
        stats = self.stats
        stats.update(uploads=0, readbacks=0, broadcasts=0, transposes=0, bmms=0)

        class Tensor(torch.Tensor):
            def numpy(value):
                stats["card_to_host_bytes"] += value.nbytes
                stats["readbacks"] += 1
                return super().numpy()

        self.tensor_type = Tensor

    def tensor(self, x):
        self.stats["uploads"] += 1
        return super().tensor(x).contiguous().as_subclass(self.tensor_type)

    def snapshot(self):
        stats = super().snapshot()
        stats["ops"] = {op:stats[op+"s"] for op in ("broadcast", "transpose", "bmm")}
        return stats

    def bmm(self, *args):
        self.stats["bmms"] += 1
        return super().bmm(*args)

    def expand(self, x, shape):
        if len(shape)>4:
            raise AssertionError("Unexpected high-rank broadcast")
        self.stats["broadcasts"] += 1
        return self.op(super().expand, x, shape)

    def transpose(self, x, order):
        if len(order)>4:
            raise AssertionError("Unexpected high-rank transpose")
        self.stats["transposes"] += 1
        return self.op(super().transpose, x, order)

    def slice(self, x, i, start, end):
        return self.op(super().slice, x, i, start, end)


@torch.no_grad()
def compare(name, frontend, d, repeat=2, *, hardware=False):
    cls, shape = CASES[name]
    model = cls().eval()
    rng = torch.Generator().manual_seed(731)
    x = torch.randn(shape, generator=rng)
    before = d.snapshot()
    if frontend == "fx":
        run = compile_module(model, d)
    elif frontend == "export":
        run = ExportRunner(torch.export.export(model, (x,)), d)
    else:
        run = compile_inference(model, d)
    receipts = []
    worst = 0.
    try:
        for _ in range(repeat):
            # All eager reference arithmetic is outside the measured call.
            ref = model(x)
            out = run(x)
            receipt = run.backend.receipt if frontend=="compile" else run.receipt
            delta = receipt["inference"]
            if delta["calls"]<1 or any(delta[k] for k in
                    ("card_to_host_bytes", "host_to_card_bytes", "peer_bytes")):
                raise AssertionError(receipt)
            if not isinstance(out, tuple) or len(out)!=len(ref):
                raise AssertionError("Unexpected output structure")
            if receipt["input_bytes"]!=x.nbytes or receipt["output_bytes"]!=sum(t.nbytes for t in ref):
                raise AssertionError(receipt)
            receipts.append(receipt)
            for i, (actual, expected) in enumerate(zip(out, ref)):
                if name in ("kv_heads", "grouped_kv") and i==0:
                    if actual.dtype!=expected.dtype or actual.shape!=expected.shape:
                        raise AssertionError("Attention output metadata mismatch")
                    err = float((actual-expected).norm()/expected.norm().clamp_min(1e-7))
                    if not err < (.02 if hardware else 1e-5):
                        raise AssertionError(("Attention relative L2 error", err))
                    worst = max(worst, err)
                else:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            x = torch.randn(shape, generator=rng)
        if frontend=="compile" and (run.backend.compilations!=1 or run.backend.runs!=repeat):
            raise AssertionError("Expected one reused static Dynamo plan")
    finally:
        if frontend=="compile":
            run.close()
    end = d.snapshot()
    if (end["uploads"]-before["uploads"]!=repeat or
            end["readbacks"]-before["readbacks"]!=len(ref)*repeat):
        raise AssertionError(end)
    expected_ops = {
        "kv_heads": {"bmm":2, "broadcast":2}, "grouped_kv": {"bmm":2, "broadcast":0},
        "tile_split": {"broadcast":5}, "video_resize": {"broadcast":4},
        "video_pixels": {"transpose":7}, "patch_axes": {"transpose":4},
    }
    for op, count in expected_ops[name].items():
        if end["ops"].get(op, 0)-before["ops"].get(op, 0)!=count*repeat:
            raise AssertionError(("Unexpected operation count", op, name, end))
    return dict(model=name, frontend=frontend, passes=repeat, max_relative_l2=worst,
                outputs=len(ref), first=receipts[0], last=receipts[-1])


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.device = LayoutDevice()
        self.funcs, self.methods = _ops(self.device)

    def test_frontends(self):
        for name, frontend in itertools.product(CASES, FRONTS):
            with self.subTest(name=name, frontend=frontend):
                compare(name, frontend, self.device)

    def test_repetitions(self):
        f, m = self.funcs, self.methods
        for shape in ((3,), (1, 2), (2, 3, 1), (2, 1, 3, 1)):
            x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
            for dim in (None, *range(-x.ndim, x.ndim)):
                expected = x.repeat_interleave(3, dim)
                torch.testing.assert_close(m["repeat_interleave"](x, 3, dim), expected)
            for counts in ((), (2,), (3, 2), (2, 1, 3, 1, 2), (1, 1, 1, 1)):
                expected = x.tile(counts)
                torch.testing.assert_close(f[torch.tile](x, counts), expected)
                torch.testing.assert_close(m["tile"](x, dims=counts), expected)
                if len(counts)>=len(shape):
                    torch.testing.assert_close(m["repeat"](x, repeats=counts), expected)
        before = self.device.stats["calls"]
        m["repeat"](x, 2, 3, 4, 1, 1, 1)
        self.assertEqual(self.device.stats["calls"]-before, 1)

    @torch.no_grad()
    def test_grouping_checks_each_shape(self):
        class Attention(nn.Module):
            def forward(self, q, k, v, mask):
                return F.scaled_dot_product_attention(
                    query=q, key=k.repeat_interleave(3, dim=1),
                    value=torch.repeat_interleave(v, 3, -3), attn_mask=mask, scale=.17)

        model = Attention().eval()
        graph = compile_module(model, self.device)
        for batch, broadcasts in ((2, 0), (1, 4), (2, 0)):
            q, k, v = torch.randn(2, 6, 5, 8), torch.randn(batch, 2, 7, 8), torch.randn(batch, 2, 7, 16)
            mask = torch.rand(2, 6, 5, 7)>.1
            mask[..., 0] = True
            before = self.device.stats["broadcasts"]
            torch.testing.assert_close(graph(q, k, v, mask), model(q, k, v, mask))
            self.assertEqual(self.device.stats["broadcasts"]-before, broadcasts)

    @torch.no_grad()
    def test_expand_kv_idiom(self):
        class ExpandKV(nn.Module):
            def forward(self, x):
                a = x[:, :, None, :, :].expand(-1, -1, 3, -1, -1)
                b = x.unsqueeze(2).expand_as(a)
                c = x.unsqueeze(2).expand(size=(-1, -1, 3, -1, -1), implicit=True)
                shape = a.reshape(2, 6, 3, 8)
                return shape, b.reshape_as(shape), c.reshape(-1).view_as(shape)

        model = ExpandKV().eval()
        x = torch.randn(2, 2, 8, 3).transpose(-1, -2)
        ref = x.repeat_interleave(3, dim=1)
        for run in (compile_module(model, self.device),
                    ExportRunner(torch.export.export(model, (x,)), self.device),
                    compile_inference(model, self.device)):
            try:
                before = self.device.stats["broadcasts"]
                torch.testing.assert_close(run(x), (ref, ref, ref), atol=0, rtol=0)
                self.assertEqual(self.device.stats["broadcasts"]-before, 3)
            finally:
                if hasattr(run, "close"):
                    run.close()

    @torch.no_grad()
    def test_non_head_repeats_keep_sequence_order(self):
        class RepeatedTime(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k.repeat_interleave(2, -2),
                                                      v.repeat_interleave(2, -2), is_causal=True)

        model = RepeatedTime().eval()
        args = torch.randn(2, 2, 5, 8), torch.randn(2, 1, 7, 8), torch.randn(2, 1, 7, 8)
        torch.testing.assert_close(compile_module(model, self.device)(*args), model(*args))
        self.assertEqual(self.device.stats["broadcasts"], 4)

    @torch.no_grad()
    def test_repeated_queries_are_not_private(self):
        class Shared(nn.Module):
            def forward(self, x):
                k = x.repeat_interleave(2, dim=1)
                v = x.repeat_interleave(2, dim=1)
                return F.scaled_dot_product_attention(k, k, v)

        model = Shared().eval()
        x = torch.randn(2, 2, 7, 8)
        torch.testing.assert_close(compile_module(model, self.device)(x), model(x))
        self.assertEqual(self.device.stats["broadcasts"], 2)

    def test_invalid_private_kv(self):
        class Invalid(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1, output_size=3),
                                                      v.repeat_interleave(2, 1))

        graph = compile_module(Invalid().eval(), self.device)
        with self.assertRaisesRegex(ValueError, "output_size"):
            graph(torch.randn(2, 4, 5, 8), torch.randn(2, 2, 7, 8), torch.randn(2, 2, 7, 8))
        self.assertEqual(self.device.stats["calls"], 0)

    def test_axis_order(self):
        x = torch.arange(96, dtype=torch.float32).reshape(2, 2, 3, 2, 4)
        self.methods["permute"](x, 1, 4, 2, 3, 0)
        self.assertEqual(self.device.stats["calls"], 1)
        for order in itertools.permutations(range(x.ndim)):
            y = self.methods["permute"](x, dims=order)
            torch.testing.assert_close(y, x.permute(order))
        for source in itertools.permutations(range(5), 2):
            for target in ((-1, 1), (2, 0), (-3, -2)):
                y = self.funcs[torch.movedim](x, source, target)
                torch.testing.assert_close(y, x.movedim(source, target))

    def test_pixel_shuffle(self):
        for batch, factor in itertools.product(((), (2,), (2, 1, 3)), (1, 2, 3)):
            x = torch.randn(*batch, 2*factor*factor, 3, 5)
            y = F.pixel_shuffle(x, factor)
            torch.testing.assert_close(self.funcs[F.pixel_shuffle](x, factor), y)
            torch.testing.assert_close(self.funcs[F.pixel_unshuffle](y, factor), x)

    def test_nearest(self):
        op = self.funcs[F.interpolate]
        for rank, mode, factor in itertools.product((1, 2, 3), ("nearest", "nearest-exact"), range(1,17)):
            x = torch.randn(1, 2, *(3,)*rank)
            scales = (factor,)+(2,)*(rank-1)
            target = tuple(3*s for s in scales)
            expected = F.interpolate(x, scale_factor=scales, mode=mode)
            torch.testing.assert_close(op(x, size=target, mode=mode), expected, atol=0, rtol=0)
            torch.testing.assert_close(op(x, scale_factor=scales, mode=mode), expected, atol=0, rtol=0)

    def test_invalid_nearest(self):
        x = torch.randn(2, 3, 5, 7)
        for kw in ({}, dict(size=(2, 7)), dict(size=(10, 21), scale_factor=2),
                   dict(scale_factor=2, mode="bilinear"), dict(size=(10, 14), recompute_scale_factor=True),
                   dict(scale_factor=1.5), dict(scale_factor=(2,)), dict(scale_factor=True),
                   dict(scale_factor=41), dict(scale_factor=0), dict(scale_factor=2, align_corners=True),
                   dict(scale_factor=2, antialias=True), dict(scale_factor=float("nan"))):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.funcs[F.interpolate](x, **kw)
        self.assertEqual(self.device.stats["calls"], 0)

    def test_keywords(self):
        x = torch.randn(3, 5)
        f, m = self.funcs, self.methods
        torch.testing.assert_close(f[torch.split](tensor=x, split_size_or_sections=2), x.split(2))
        torch.testing.assert_close(m["split"](x, split_size=2), x.split(2))
        torch.testing.assert_close(m["split_with_sizes"](x, split_sizes=(1, 2)), x.split((1, 2)))
        torch.testing.assert_close(m["tensor_split"](x, sections=2), x.tensor_split(2))
        torch.testing.assert_close(f[torch.tensor_split](input=x, indices=(-3, -1), dim=1),
                                   x.tensor_split((-3, -1), dim=1))

    def test_invalid_layouts_fail_before_launch(self):
        x = torch.randn(2, 3, 5)
        m = self.methods
        for op, args, kw in (
                ("repeat", (x, 2), {}), ("repeat", (x, -1, 1, 1), {}),
                ("tile", (x, 1<<28, 2), {}), ("tile", (x, 0), {}),
                ("tile", (x, True), {}), ("tile", (x, [2]*65), {}),
                ("tile", (x, 1), {"dims":None}), ("repeat", (x, 1, 1, 2), {"repeats":None}),
                ("expand", (x, -1, 2, 3, 5), {}), ("expand", (x, 2, 3, 6), {}),
                ("expand", (x, 2, -1, 5), {"implicit":1}), ("expand", (x, 1<<28, 2, 3, 5), {}),
                ("expand_as", (x, torch.randn(2, 3, 6)), {}), ("reshape_as", (x, torch.randn(4, 5)), {}),
                ("flatten", (x, True), {}), ("flatten", (x.long(),), {}),
                ("repeat_interleave", (x, torch.tensor([1, 2])), {}),
                ("repeat_interleave", (x, 0), {}), ("repeat_interleave", (x, 2, 3), {}),
                ("repeat_interleave", (x, 1<<28), {}), ("repeat_interleave", (x, 2), {"output_size":2}),
                ("movedim", (x, [0, -3], [1, 2]), {}), ("movedim", (x, [1, 2], [-1, 2]), {}),
                ("movedim", (x, [-1], 0), {}), ("swapaxes", (x, -4, 1), {}),
                ("unflatten", (x, 1, (2, -1)), {}), ("unflatten", (x, 1, (-1, -1)), {}),
                ("unflatten", (x, 1, (0, 3)), {}), ("unflatten", (x, 1, (1,)), {}),
                ("split", (x, (1, 0, 1)), {}), ("tensor_split", (x, 3), {}),
                ("tensor_split", (x, (1, -1)), {}), ("tensor_split", (x, (-3,)), {}),
                ("tensor_split", (x, torch.tensor([1])), {}),
                ("tensor_split", (x, 2, 0), {"dim":0}), ("tensor_split", (x, 2), {"indices":None}),
                ("tensor_split", (torch.randn(4097), 4097), {}),
                ("tile", (BooleanMask(x), 2), {}), ("tile", (x.long(), 2), {})):
            with self.subTest(op=op, args=str(args[1:]), kw=kw), self.assertRaises(ValueError):
                m[op](*args, **kw)
        for fn in (F.pixel_shuffle, F.pixel_unshuffle):
            for factor in (0, -1, 2, True, 1.5):
                with self.assertRaises(ValueError):
                    self.funcs[fn](x, factor)
        self.assertEqual(self.device.stats["calls"], 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--frontend", choices=FRONTS)
    parser.add_argument("models", nargs="*", help=", ".join(CASES))
    args = parser.parse_args()
    if args.repeat<2 or any(name not in CASES for name in args.models):
        parser.error("Supply at least two calls per model and valid model names")
    if os.environ.get("K200_GUARDED")!="1":
        parser.error("Use ./run -- python -B -m tests.test_layout_ops --check")
    torch.set_num_threads(1)
    from k200.resident import Device
    fronts = (args.frontend,) if args.frontend else FRONTS
    for name, frontend in itertools.product(args.models or CASES, fronts):
        with Device(args.pd) as d:
            result = compare(name, frontend, d, args.repeat, hardware=True)
            d.sync()
            stats = d.snapshot()
            if stats["device_failed"] or stats["live_bytes"]:
                raise AssertionError(stats)
            print(json.dumps({**result, "stats":stats}), flush=True)


if __name__=="__main__":
    main()
