"""Guarded and offline checks of implicit GQA lowering and causal-mask reuse."""
import argparse
import itertools
import json
import os
from statistics import median
import unittest
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from k200.graph import compile_module
from k200.test_sampling import engine, FRONTS
from tests.test_layout_ops import LayoutDevice


class GroupedDevice(LayoutDevice):
    def __init__(self):
        super().__init__()
        self.masks = 0

    def causal_mask(self, m, n):
        self.masks += 1
        result = super().causal_mask(m, n)
        self.mask = weakref.ref(result)
        return result


class Heads(nn.Module):
    expose = False

    def forward(self, q, k, v):
        batch, heads, length, width = k.shape
        key = k[:, :, None, :, :].expand(batch, heads, 4, length, width)
        key = key.reshape(batch, heads*4, length, width)
        value = v.unsqueeze(-3).expand(-1, -1, 4, -1, -1).flatten(1, 2)
        out = F.scaled_dot_product_attention(q, key, value)
        return (out, key, value) if self.expose else (out,)


class Shared(Heads):
    expose = True


class MultiQuery(nn.Module):
    def forward(self, q, k, v):
        return (F.scaled_dot_product_attention(
            query=q, key=k.expand(-1, 8, -1, -1), value=v.expand(-1, 8, -1, -1),
            scale=.19),)


class Stacked(nn.Module):
    def forward(self, q, k, v):
        for _ in range(2):
            key = torch.unsqueeze(k, 2).expand(-1, -1, 4, -1, -1)
            key = torch.reshape(key, (q.shape[0], -1, k.shape[-2], k.shape[-1]))
            q = F.scaled_dot_product_attention(q, key, v.repeat_interleave(4, 1), is_causal=True)
        return (q,)


CASES = {
    "shared": (Shared, 2, 2, 2),
    "grouped": (Heads, 2, 2, 0),
    "mqa": (MultiQuery, 1, 2, 0),
    "stacked": (Stacked, 2, 4, 0),
}


def data(rng, heads, batch=2, steps=13, length=129):
    return tuple(torch.randn(*shape, generator=rng) for shape in
                 ((batch, 8, steps, 16), (batch, heads, length, 16), (batch, heads, length, 16)))


@torch.no_grad()
def compare(name, front, d, repeat=2, *, hardware=False):
    cls, heads, products, copies = CASES[name]
    m = cls().eval()
    rng = torch.Generator().manual_seed(2407)
    args = data(rng, heads)
    run = engine(front, m, d, args)
    worst = 0.
    receipts = []
    try:
        for _ in range(repeat):
            expected = m(*args)
            result = run(*args)
            receipt = getattr(run, "backend", run).receipt
            receipts.append(receipt)
            delta = receipt["inference"]
            if (delta["calls"] < 1 or any(delta[k] for k in ("host_to_card_bytes", "card_to_host_bytes", "peer_bytes"))
                    or receipt["input_bytes"] != sum(t.nbytes for t in args)
                    or receipt["output_bytes"] != sum(t.nbytes for t in expected)):
                raise AssertionError(receipt)
            if not isinstance(result, tuple) or len(result) != len(expected):
                raise AssertionError("Invalid grouped attention output")
            for i, (actual, ref) in enumerate(zip(result, expected)):
                if i:
                    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
                else:
                    if actual.shape != ref.shape or actual.dtype != ref.dtype:
                        raise AssertionError("Attention result metadata mismatch")
                    err = float((actual-ref).norm()/ref.norm().clamp_min(1e-7))
                    if not err < (.02 if hardware else 1e-5):
                        raise AssertionError(("Attention relative L2", err))
                    worst = max(worst, err)
            args = data(rng, heads)
        if front == "compile" and (run.backend.compilations != 1 or run.backend.runs != repeat):
            raise AssertionError("Expected a single static Dynamo plan")
    finally:
        if hasattr(run, "close"):
            run.close()
    stats = d.snapshot()
    ops = stats["ops"]
    masks = ops.get("causal_mask", 0) if hardware else d.masks
    if (ops.get("bmm") != repeat * products or ops.get("broadcast", 0) != copies * repeat
            or masks != int(name == "stacked")):
        raise AssertionError(stats)
    return dict(model=name, frontend=front, passes=repeat, max_relative_l2=worst,
                median_s=median(r["inference_s"] for r in receipts), runs=receipts)


class GroupedAttention(unittest.TestCase):
    def test_frontends(self):
        for name, front in itertools.product(CASES, FRONTS):
            with self.subTest(name=name, front=front):
                compare(name, front, GroupedDevice())

    @torch.no_grad()
    def test_mask_lifetime(self):
        d = GroupedDevice()
        m = Stacked().eval()
        g = compile_module(m, d)
        rng = torch.Generator().manual_seed(39)
        for batch, steps, length, calls in ((1, 5, 7, 1), (2, 5, 7, 1), (2, 5, 9, 2),
                                            (2, 7, 9, 3), (2, 5, 7, 4)):
            args = data(rng, 2, batch, steps, length)
            torch.testing.assert_close(g(*args), m(*args), rtol=1e-5, atol=2e-6)
            self.assertEqual(d.masks, calls)
            self.assertIsNotNone(d.mask())
        self.assertEqual(d.stats["broadcasts"], 0)
        del g
        self.assertIsNone(d.mask())

    @torch.no_grad()
    def test_other_reshapes_and_causal_masks(self):
        class Other(nn.Module):
            def forward(self, q, k, v, mask):
                # Interleaving time steps cannot become a head grouping.
                a = k.unsqueeze(3).expand(-1, -1, -1, 2, -1).flatten(2, 3)
                # The value expansion has a different, valid head layout.
                b = v.unsqueeze(2).expand(-1, -1, 2, -1, -1).reshape(2, 4, -1, 8)
                return F.scaled_dot_product_attention(q, a, b, attn_mask=mask)
        d = GroupedDevice()
        m = Other().eval()
        g = compile_module(m, d)
        args = torch.randn(2, 4, 3, 8), torch.randn(2, 4, 7, 8), torch.randn(2, 2, 14, 8)
        for _ in range(2):
            mask = torch.rand(1, 1, 3, 14) > .3
            mask[:, :, 2] = False
            torch.testing.assert_close(g(*args, mask), m(*args, mask))
        self.assertEqual(d.stats["broadcasts"], 4)
        self.assertEqual(d.masks, 0)

    @torch.no_grad()
    def test_shared_intermediate(self):
        class SharedExpand(nn.Module):
            def forward(self, q, k, v):
                key = k.unsqueeze(2).expand(-1, -1, 4, -1, -1)
                value = v.unsqueeze(2).expand(-1, -1, 4, -1, -1)
                out = F.scaled_dot_product_attention(q, key.flatten(1, 2), value.flatten(1, 2))
                return out, key
        d = GroupedDevice()
        m = SharedExpand().eval()
        args = data(torch.Generator().manual_seed(83), 2)
        torch.testing.assert_close(compile_module(m, d)(*args), m(*args))
        self.assertEqual(d.stats["broadcasts"], 2)

    @torch.no_grad()
    def test_changed_expansion(self):
        class Dynamic(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q,
                    k.unsqueeze(2).expand(2, -1, 4, -1, -1).flatten(1, 2),
                    v.unsqueeze(2).expand(2, -1, 4, -1, -1).flatten(1, 2))
        m = Dynamic().eval()
        d = GroupedDevice()
        g = compile_module(m, d)
        q = torch.randn(2, 8, 5, 8)
        for batch in (2, 1, 2):
            args = q, torch.randn(batch, 2, 7, 8), torch.randn(batch, 2, 7, 8)
            before = d.stats["broadcasts"]
            torch.testing.assert_close(g(*args), m(*args))
            self.assertEqual(d.stats["broadcasts"] - before, 0 if batch==2 else 2)

    def test_invalid_reshape(self):
        class Bad(nn.Module):
            def forward(self, q, k, v):
                key = k.unsqueeze(2).expand(-1, -1, 4, -1, -1).reshape(2, -1, -1, 16)
                return F.scaled_dot_product_attention(q, key, v.repeat_interleave(4, 1))
        g = compile_module(Bad().eval(), GroupedDevice())
        with self.assertRaises((RuntimeError, ValueError)):
            g(*data(torch.Generator().manual_seed(39), 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pd", type=int, choices=(0, 1), default=0)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--check", action="store_true")
    p.add_argument("--frontend", choices=FRONTS)
    p.add_argument("models", nargs="*")
    args = p.parse_args()
    if not args.check or os.environ.get("K200_GUARDED") != "1":
        p.error("Use ./run -- python -B -m k200.test_grouped --check")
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
