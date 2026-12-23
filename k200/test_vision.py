"""Static filters, padding and resampling tested against PyTorch CPU references."""
import argparse
import itertools
import json
import os
import random
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from k200.graph import compile_module
from k200.test_sampling import FRONTS, GridDevice, engine


class VisionDevice(GridDevice):
    abs = staticmethod(torch.abs)
    amax = staticmethod(lambda x, dim, keep: x.amax(dim=dim, keepdim=keep))
    amin = staticmethod(lambda x, dim, keep: x.amin(dim=dim, keepdim=keep))

    def conv(self, *args):
        return self.op(F.conv2d, *args)

    def conv2d(self, *args):
        return self.op(F.conv2d, *args)

    def concat(self, *args):
        return self.op(torch.cat, *args)

    def mean(self, *args):
        return self.op(super().mean, *args)


class Filters(nn.Module):
    def forward(self, x):
        return (F.interpolate(x, size=(9, 17), mode="bicubic", align_corners=False),
                F.interpolate(x, size=(9, 17), mode="bicubic", align_corners=False, antialias=True),
                F.interpolate(x, size=(7, 13), mode="bilinear", align_corners=True, antialias=True),
                F.interpolate(x, size=(6, 8), mode="area"))


class Borders(nn.Module):
    def forward(self, x):
        return (F.pad(x, (2, 1, 1, 2), "reflect"), F.pad(x, (1, 2, 1, 1), "replicate"),
                F.pad(x, (1, 1, 1, 1), "circular"), F.pad(x, (-1, 2, 2, -1), "constant", .5))


class Decode(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode = nn.Sequential(nn.ConvTranspose2d(16, 32, 4, 2, 1), nn.SiLU(),
                                    nn.PixelShuffle(2), nn.Conv2d(8, 3, 3, padding=1))

    def forward(self, x):
        return (self.decode(x),)


class Audio(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio = nn.Sequential(nn.Conv1d(16, 32, 3, padding="same"), nn.ReLU(),
                                   nn.ConvTranspose1d(32, 16, 4, 2, 1))

    def forward(self, x):
        return (self.audio(x),)


class Mixed(nn.Module):
    """Small image encoder/decoder with a four-head attention bottleneck."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(16, 32, 3, padding="same"), nn.SiLU(),
                                  nn.GroupNorm(4, 32), nn.Conv2d(32, 64, 3, 2, 1))
        self.projection = nn.Sequential(nn.RMSNorm((16, 64)), nn.Linear(64, 128))
        self.decode = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GLU(1),
                                    nn.LayerNorm((8, 8)), nn.Conv2d(16, 3, 3, padding=1))

    def forward(self, x):
        y = self.stem(x)
        batch, channels, height, width = y.shape
        tokens = self.projection(y.flatten(2).transpose(1, 2))
        q, k, v = tokens.split((64, 32, 32), dim=-1)
        q = q.reshape(batch, -1, 4, 16).transpose(1, 2)
        k = k.reshape(batch, -1, 2, 16).transpose(1, 2)
        v = v.reshape(batch, -1, 2, 16).transpose(1, 2)
        k = k.unsqueeze(2).expand(-1, -1, 2, -1, -1).flatten(1, 2)
        result = F.scaled_dot_product_attention(q, k, v.repeat_interleave(2, 1))
        residual = result.transpose(1, 2).reshape(batch, height*width, channels)
        z = self.decode(y + residual.transpose(1, 2).reshape(batch, channels, height, width))
        image = F.interpolate(z, size=(7, 13), mode="bicubic", antialias=True)
        return image, F.normalize(residual, dim=-1)


CASES = {
    "filters": (Filters, (2, 4, 11, 16)),
    "borders": (Borders, (2, 4, 7, 8)),
    "decode": (Decode, (1, 16, 8, 8)),
    "audio": (Audio, (2, 16, 32)),
    "mixed": (Mixed, (1, 16, 8, 8)),
}


@torch.no_grad()
def compare(name, front, d, repeat=2, *, hardware=False):
    factory, shape = CASES[name]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(281)
        m = factory().eval()
    rng = torch.Generator().manual_seed(917)
    x = torch.randn(shape, generator=rng)
    run = engine(front, m, d, (x,))
    worst_rel = worst_abs = 0.
    receipts = []
    try:
        for step in range(repeat):
            expected = m(x)
            result = run(x)
            receipt = getattr(run, "backend", run).receipt
            receipts.append(receipt)
            delta = receipt["inference"]
            if (delta["calls"] < 1 or any(delta[k] for k in ("host_to_card_bytes", "card_to_host_bytes", "peer_bytes"))
                    or receipt["input_bytes"] != x.nbytes or receipt["output_bytes"] != sum(t.nbytes for t in expected)
                    or (receipt.get("grid_bytes", 0) > 0) != (name in ("filters", "mixed") and step==0)):
                raise AssertionError(receipt)
            if not isinstance(result, tuple) or len(result) != len(expected):
                raise AssertionError("Unexpected output structure")
            for got, ref in zip(result, expected):
                if got.dtype != ref.dtype or got.shape != ref.shape:
                    raise AssertionError("Invalid output shape or dtype")
                err = float((got-ref).norm()/ref.norm().clamp_min(1e-7))
                if not err < (.015 if hardware and name in ("decode", "audio", "mixed") else 1e-5):
                    raise AssertionError(("Relative L2", err))
                if name == "borders":
                    torch.testing.assert_close(got, ref, atol=0, rtol=0)
                worst_abs = max(worst_abs, float((got-ref).abs().max()))
                worst_rel = max(worst_rel, err)
            x = torch.randn(shape, generator=rng)
        if front=="compile" and (run.backend.compilations!=1 or run.backend.runs!=repeat):
            raise AssertionError("Dynamo recompiled the same shape")
    finally:
        if hasattr(run, "close"):
            run.close()
    if name in ("decode", "audio", "mixed"):
        convs, linears = (4, 1) if name == "mixed" else (2, 0)
        if hardware:
            ops = d.snapshot()["ops"]
            if (ops.get("pack_int16") != convs + linears or ops.get("conv_packed") != repeat*convs
                    or ops.get("linear_packed", 0) != repeat*linears
                    or ops.get("embedding") != (1 + 2*repeat if name == "mixed" else 1)):
                raise AssertionError(ops)
            if name == "mixed" and (ops.get("bmm") != 2*repeat or ops.get("broadcast", 0)
                                     or ops.get("layer_norm") != repeat or ops.get("broadcast_div") != repeat):
                raise AssertionError(ops)
        elif d.packs != convs + linears:
            raise AssertionError("Repeated filter preparation")
    return dict(model=name, frontend=front, passes=repeat, runs=receipts,
                max_relative_l2=worst_rel, max_abs_error=worst_abs)


class VisionOperators(unittest.TestCase):
    @torch.no_grad()
    def test_norms_and_glu(self):
        class Norms(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.LayerNorm((5, 8))
                self.rms = nn.RMSNorm((5, 8))
                self.gate = nn.GLU(1)
                self.group = nn.GroupNorm(2, 4)

            def forward(self, x):
                y = self.gate(self.group(x))
                return (self.layer(y), self.rms(y), F.normalize(y, dim=-1),
                        torch.linalg.vector_norm(x, ord=1, dim=-2),
                        torch.linalg.vector_norm(x, ord=float("inf"), dim=-1),
                        torch.linalg.vector_norm(x, ord=-float("inf"), dim=-1),
                        x.norm(2, dim=(-2, -1), keepdim=True))
        for shape, front in itertools.product(((2, 4, 5, 8), (2, 4, 3, 5, 8)), FRONTS):
            x = torch.randn(shape)
            x[0, 0] = 0
            m = Norms().eval()
            g = engine(front, m, VisionDevice(), (x,))
            try:
                torch.testing.assert_close(g(x), m(x), rtol=2e-5, atol=2e-6)
            finally:
                if hasattr(g, "close"):
                    g.close()

    @torch.no_grad()
    def test_binary_expands(self):
        class Combine(nn.Module):
            def forward(self, x, y, z):
                # The shared output and the operation with a third tensor need
                # their original materialized shape. The rest are private.
                shared = y.expand_as(x)
                return (x + y.expand_as(x), y.expand_as(x).sub(x), x * y.expand_as(x),
                        torch.div(input=x, other=y.expand_as(x)), F.normalize(x, dim=-1),
                        shared, x * shared, y.expand_as(x) + z)

        args = torch.randn(2, 5, 8), torch.rand(2, 5, 1) + 1, torch.rand(1, 1, 8)
        m = Combine().eval()
        for front in FRONTS:
            d = VisionDevice()
            g = engine(front, m, d, args)
            try:
                torch.testing.assert_close(g(*args), m(*args))
                self.assertEqual(d.stats["broadcasts"], 2)
            finally:
                if hasattr(g, "close"):
                    g.close()
        # A generic binary operation would broadcast these shapes together,
        # but expand_as explicitly forbids shrinking the last axis first.
        class Invalid(nn.Module):
            def forward(self, x, y):
                return x + y.expand_as(x)
        with self.assertRaisesRegex(ValueError, "expand"):
            compile_module(Invalid().eval(), VisionDevice())(args[1], args[0])

    @torch.no_grad()
    def test_channel_norm(self):
        class AudioFeatures(nn.Module):
            def forward(self, x):
                y = F.group_norm(x, 2)
                return F.normalize(y, dim=-1), F.normalize(x, dim=-1)
        x = torch.randn(2, 4, 9)
        x[0, 0] = 0
        m = AudioFeatures().eval()
        for front in FRONTS:
            g = engine(front, m, VisionDevice(), (x,))
            try:
                torch.testing.assert_close(g(x), m(x))
            finally:
                if hasattr(g, "close"):
                    g.close()

    def test_frontends(self):
        for name, front in itertools.product(CASES, FRONTS):
            with self.subTest(name=name, front=front):
                compare(name, front, VisionDevice())

    @torch.no_grad()
    def test_transposed(self):
        # Grouped channels, dilation, asymmetric axes, excess padding,
        # output_padding and unbatched input. Keep the fixture deterministic.
        rng = random.Random(313)
        torch.manual_seed(37)
        for rank in (1, 2):
            def pair(low, high):
                return tuple(rng.randint(low, high) for _ in range(rank))
            for i in range(32):
                sizes, kernel, stride = pair(7, 11), pair(1, 5), pair(1, 4)
                pad, dilation = pair(0, 2), pair(1, 2)
                extra = tuple(rng.randrange(s) for s in stride)
                groups = rng.choice((1, 2, 4))
                cls = nn.ConvTranspose1d if rank==1 else nn.ConvTranspose2d
                m = cls(4, 8, kernel, stride, pad, extra, groups, bool(i%2), dilation).eval()
                x = torch.randn(2, 4, *sizes)
                if i%3==0:
                    x = x[0]
                g = compile_module(m, VisionDevice(), pack=bool(i%2))
                torch.testing.assert_close(g(x), m(x), atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_dynamic_batch_and_shapes(self):
        class Dynamic(nn.Module):
            def __init__(self):
                super().__init__()
                self.up = nn.ConvTranspose2d(4, 8, 4, stride=2, padding=1)

            def forward(self, x):
                y = self.up(x)
                return F.interpolate(y, size=x.shape[-2:], mode="bicubic", antialias=True)
        d = VisionDevice()
        m = Dynamic().eval()
        g = compile_module(m, d)
        for shape in ((1, 4, 5, 7), (2, 4, 11, 13), (2, 4, 11, 13)):
            x = torch.randn(shape)
            torch.testing.assert_close(g(x), m(x), atol=4e-6, rtol=1e-5)
        self.assertEqual(d.packs, 1)
        self.assertEqual(g.receipt["grid_bytes"], 0)

    @torch.no_grad()
    def test_explicit_output_size(self):
        m = nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1).eval()
        g = compile_module(m, VisionDevice())
        for shape, output in (((2, 4, 5, 7), (2, 8, 10, 14)), ((4, 5, 7), (9, 14))):
            x = torch.randn(shape)
            torch.testing.assert_close(g(x, output_size=output), m(x, output_size=output))
        with self.assertRaisesRegex(ValueError, "requested output"):
            g(x, output_size=(11, 12))

    @torch.no_grad()
    def test_padding_modules(self):
        x = torch.randn(1, 4, 7, 9)
        for m in (nn.ReflectionPad2d((1, 2, 1, 2)), nn.ZeroPad2d(3), nn.CircularPad2d(2),
                  nn.ReplicationPad2d(3), nn.ConstantPad2d((-1, 2, -2, 1), .5),
                  nn.Conv2d(4, 4, 3, padding=1, padding_mode="reflect"),
                  nn.Conv2d(4, 4, 3, padding=1, padding_mode="replicate"),
                  nn.Conv2d(4, 4, 3, padding="valid"), nn.Conv2d(4, 4, 1, padding=2)):
            net = nn.Sequential(m).eval()
            torch.testing.assert_close(compile_module(net, VisionDevice())(x), net(x))

    @torch.no_grad()
    def test_area(self):
        for rank, front in itertools.product((1, 2, 3), FRONTS):
            class Area(nn.Module):
                def forward(self, x):
                    return F.interpolate(x, scale_factor=.75, mode="area")
            x = torch.randn(1, 3, *((11, 7, 5)[:rank]))
            m = Area().eval()
            g = engine(front, m, VisionDevice(), (x,))
            try:
                torch.testing.assert_close(g(x), m(x))
            finally:
                if hasattr(g, "close"):
                    g.close()

    @torch.no_grad()
    def test_invalid(self):
        class Dynamic(nn.Module):
            def forward(self, x, w):
                return F.conv_transpose2d(x, w, stride=2)
        x = torch.randn(1, 3, 5, 7)
        g = compile_module(Dynamic().eval(), VisionDevice())
        with self.assertRaisesRegex(ValueError, "dedicated constant"):
            g(x, torch.randn(3, 4, 3, 3))
        for module in (nn.ReflectionPad2d(5), nn.CircularPad2d(8), nn.ConstantPad2d((-7, 1, 0, 0), 0)):
            with self.assertRaises(ValueError):
                compile_module(module.eval(), VisionDevice())(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pd", type=int, choices=(0, 1), default=0)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument("--frontend", choices=FRONTS)
    p.add_argument("models", nargs="*")
    args = p.parse_args()
    if not args.check or os.environ.get("K200_GUARDED") != "1":
        p.error("Use ./run -- python -B -m k200.test_vision --check")
    if args.repeat < 2 or any(name not in CASES for name in args.models):
        p.error("Use at least two repeats and valid model names.")
    from k200.resident import Device
    torch.set_num_threads(1)
    for name, front in itertools.product(args.models or CASES, [args.frontend] if args.frontend else FRONTS):
        with Device(args.pd) as d:
            result = compare(name, front, d, args.repeat, hardware=True)
            d.sync()
            stats = d.snapshot()
            if stats["device_failed"] or stats["live_bytes"]:
                raise AssertionError(stats)
            print(json.dumps({**result, "stats": stats}), flush=True)


if __name__ == "__main__":
    main()
