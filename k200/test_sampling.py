"""Offline interpolation comparisons and opt-in guarded tests for the three front ends."""
import argparse
import itertools
import json
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from k200.dynamo import compile_inference
from k200.graph import compile_module
from k200.solo_torch import bridge
from k200.torch_export import ExportRunner
from tests.test_layout_ops import LayoutDevice


class GridDevice(LayoutDevice):
    """Account for integer coordinates and reduction operations in offline tests."""

    def token_ids(self, ids):
        self.stats["host_to_card_bytes"] += ids.nbytes
        self.stats["uploads"] += 1
        return torch.as_tensor(ids).clone()

    def sum(self, x, dim, keep):
        return self.op(super().sum, x, dim, keep)

    def mul(self, x, y):
        return self.op(super().mul, x, y)


class Wave(nn.Module):
    def forward(self, x):
        a = F.interpolate(x, scale_factor=1.75, mode="linear", align_corners=False)
        b = F.interpolate(x, scale_factor=1.75, mode="linear", align_corners=False,
                          recompute_scale_factor=True)
        return a, b, F.interpolate(x, size=1, mode="linear", align_corners=True)


class Photo(nn.Module):
    def __init__(self):
        super().__init__()
        self.zoom = nn.Upsample(scale_factor=(1.25, .75), mode="bilinear", align_corners=False)
        self.match = nn.UpsamplingBilinear2d(size=(7, 11))

    def forward(self, x):
        y = self.zoom(x)
        return y, self.match(y), F.interpolate(input=x, mode="bilinear", size=(9, 9))


class Video(nn.Module):
    def forward(self, x):
        return (F.interpolate(x, size=(5, 7, 11), mode="trilinear", align_corners=False),
                F.interpolate(x, size=(1, 3, 6), mode="trilinear", align_corners=True))


class Nearest(nn.Module):
    def forward(self, x):
        return (F.interpolate(x, size=(2, 5, 9), mode="nearest"),
                F.interpolate(x, scale_factor=(1.5, 1.25, .75), mode="nearest-exact"))


CASES = {
    "audio": (Wave, (2, 4, 17)),
    "photo": (Photo, (2, 4, 13, 16)),
    "video": (Video, (1, 4, 3, 6, 8)),
    "nearest": (Nearest, (1, 4, 3, 6, 8)),
}
FRONTS = ("fx", "export", "compile")


def engine(front, model, d, args):
    if front == "fx":
        return compile_module(model, d)
    if front == "export":
        return ExportRunner(torch.export.export(model, args), d)
    return compile_inference(model, d)


@torch.no_grad()
def compare(name, front, d, repeat=2):
    factory, shape = CASES[name]
    model = factory().eval()
    rng = torch.Generator().manual_seed(1217)
    x = torch.randn(shape, generator=rng)
    run = engine(front, model, d, (x,))
    worst = 0.
    receipts = []
    try:
        for step in range(repeat):
            expected = model(x)
            result = run(x)
            receipt = getattr(run, "backend", run).receipt
            delta = receipt["inference"]
            if (delta["calls"] < 1 or any(delta[k] for k in ("host_to_card_bytes", "card_to_host_bytes", "peer_bytes"))
                    or receipt["input_bytes"] != x.nbytes or receipt["output_bytes"] != sum(t.nbytes for t in expected)
                    or receipt["prepared_grid"] != (step == 0) or (receipt["grid_bytes"] > 0) != (step == 0)):
                raise AssertionError(receipt)
            receipts.append(receipt)
            if not isinstance(result, tuple) or len(result) != len(expected):
                raise AssertionError("Unexpected interpolation result")
            for actual, reference in zip(result, expected):
                torch.testing.assert_close(actual, reference, atol=0 if name=="nearest" else 5e-6, rtol=0)
                worst = max(worst, float((actual-reference).abs().max()))
            x = torch.randn(shape, generator=rng)
        if front == "compile" and (run.backend.compilations != 1 or run.backend.runs != repeat):
            raise AssertionError("Expected a single static Dynamo plan")
    finally:
        if hasattr(run, "close"):
            run.close()
    return dict(model=name, frontend=front, passes=repeat, max_abs_error=worst, runs=receipts)


class Interpolation(unittest.TestCase):
    def test_frontends(self):
        for name, front in itertools.product(CASES, FRONTS):
            with self.subTest(name=name, front=front):
                compare(name, front, GridDevice())

    @torch.no_grad()
    def test_direct(self):
        # Non-integral nearest factors, up/down mixed axes and half-pixel ties.
        for rank in (1, 2, 3):
            shape = (1, 4, *(5, 7, 9)[:rank])
            x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
            linear = ("linear", "bilinear", "trilinear")[rank-1]
            for mode, align in (("nearest", None), ("nearest-exact", None), (linear, True), (linear, False)):
                for options in (dict(size=(1, 4, 2)[:rank]), dict(scale_factor=(1.5, .6, 1.8)[:rank]),
                                dict(size=(13, 19, 18)[:rank]),
                                dict(scale_factor=1.375, recompute_scale_factor=True)):
                    with self.subTest(rank=rank, mode=mode, align=align, options=options):
                        m = nn.Upsample(mode=mode, align_corners=align, **options).eval()
                        y = compile_module(m, GridDevice())(x)
                        torch.testing.assert_close(y, m(x), rtol=0 if align is None else 1e-6, atol=0)

    @torch.no_grad()
    def test_rebuild_only_on_shape_change(self):
        class Match(nn.Module):
            def forward(self, x, target):
                return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
        m = Match().eval()
        g = compile_module(m, GridDevice())
        for old, new, expected in ((5, 7, 112), (5, 7, 0), (5, 9, 144), (7, 9, 144), (7, 9, 0)):
            x, other = torch.randn(1, 3, old, old), torch.randn(2, 1, new, new)
            torch.testing.assert_close(g(x, other), m(x, other))
            # Equal axes share the same pair of indices and coefficient vectors.
            self.assertEqual(g.receipt["grid_bytes"], expected)

    @torch.no_grad()
    def test_folding_and_meta_only(self):
        m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                          nn.Upsample(scale_factor=1.5, mode="bilinear", align_corners=False)).eval()
        x = torch.randn(2, 3, 7, 11)
        ref = m(x)
        d = GridDevice()
        g = compile_module(m, d)
        seen = []
        conv = nn.Conv2d.forward

        def check(layer, input):
            seen.append((layer.weight.device.type, input.device.type))
            return conv(layer, input)

        with patch.object(nn.Conv2d, "forward", check):
            torch.testing.assert_close(g(x), ref, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(g(x), ref, atol=2e-6, rtol=1e-5)
            self.assertEqual(g.receipt["folded_batchnorm"], 1)
        self.assertEqual(seen, [("meta", "meta")])

    @torch.no_grad()
    def test_constant_sharing_and_reduced_limit(self):
        class Shared(nn.Module):
            def forward(self, x, y):
                return (F.interpolate(x, size=7, mode="bilinear"),
                        F.interpolate(y, size=7, mode="bilinear"))
        m = Shared().eval()
        inputs = (torch.randn(1, 2, 5, 5), torch.randn(3, 4, 5, 5))
        with patch("k200.sampling._MAX_AXIS", 12):
            g = compile_module(m, GridDevice())
            torch.testing.assert_close(g(*inputs), m(*inputs))
            self.assertEqual(g.receipt["grid_bytes"], 7*4*4)

    @torch.no_grad()
    def test_bridge(self):
        for target in ("cuda", "vulkan"):
            m = Photo().eval()
            x = torch.randn(1, 4, 9, 13)
            expected = m(x)
            with bridge(GridDevice()) as receipts:
                marked = m.to(target)
                for _ in range(2):
                    torch.testing.assert_close(marked(x), expected)
                self.assertEqual(len(receipts), 2)
                self.assertEqual(receipts[-1]["grid_bytes"], 0)

    @torch.no_grad()
    def test_invalid(self):
        class Bad(nn.Module):
            def __init__(self, opts):
                super().__init__()
                self.opts = opts
            def forward(self, x):
                return F.interpolate(x, **self.opts)
        x = torch.randn(2, 3, 5, 7)
        for options in ({}, dict(scale_factor=.01), dict(scale_factor=float("nan")),
                        dict(size=(7, 10), scale_factor=1.5), dict(size=1 << 21),
                        dict(mode="nearest", scale_factor=1.1),
                        dict(mode="linear", size=5), dict(mode="nearest", size=(2, 7), antialias=True),
                        dict(size=5, align_corners=True), dict(scale_factor=True), dict(size=(-2, 3)),
                        dict(size=(10, 14), recompute_scale_factor=True)):
            with self.subTest(options=options):
                d = GridDevice()
                with self.assertRaises(ValueError):
                    compile_module(Bad(options).eval(), d)(x)
                self.assertEqual(d.snapshot()["calls"], 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pd", type=int, choices=(0, 1), default=0)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument("--frontend", choices=FRONTS)
    p.add_argument("models", nargs="*")
    args = p.parse_args()
    if not args.check or os.environ.get("K200_GUARDED") != "1":
        p.error("Use ./run -- python -B -m k200.test_sampling --check")
    if args.repeat < 2 or any(name not in CASES for name in args.models):
        p.error("Use at least two repeats and valid model names.")
    from k200.resident import Device
    torch.set_num_threads(1)
    for name, front in itertools.product(args.models or CASES, [args.frontend] if args.frontend else FRONTS):
        with Device(args.pd) as d:
            result = compare(name, front, d, args.repeat)
            d.sync()
            stats = d.snapshot()
            if stats["device_failed"] or stats["live_bytes"]:
                raise AssertionError(stats)
            print(json.dumps({**result, "stats": stats}), flush=True)


if __name__ == "__main__":
    main()
