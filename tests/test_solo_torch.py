"""Offline FX graph and launcher tests using a CPU arithmetic test double."""
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from k200.graph import compile_module
from k200.solo_torch import bridge


class Reference:
    def __init__(self):
        self.stats = dict(calls=0, host_to_card_bytes=0, card_to_host_bytes=0, peer_bytes=0)
        self.packs = 0

    def tensor(self, x):
        self.stats["host_to_card_bytes"] += x.nbytes
        return x.detach().clone()

    def pack(self, x):
        self.packs += 1
        return x

    def linear(self, *args):
        self.stats["calls"] += 1
        return F.linear(*args)

    def conv(self, *args):
        self.stats["calls"] += 1
        return F.conv2d(*args)

    def snapshot(self):
        return self.stats.copy()

    sync = staticmethod(lambda: None)
    add = staticmethod(torch.add)
    mul = staticmethod(torch.mul)
    bmm = staticmethod(lambda x, y, trans_b=False: torch.bmm(x, y.transpose(1, 2) if trans_b else y))
    scale = staticmethod(lambda x, scale, offset=0.: scale*x + offset)
    concat = staticmethod(torch.cat)
    transpose = staticmethod(lambda x, dims: x.permute(dims).contiguous())
    relu = staticmethod(F.relu)
    sigmoid = staticmethod(torch.sigmoid)
    silu = staticmethod(F.silu)
    gelu = staticmethod(F.gelu)
    softmax = staticmethod(lambda x: torch.softmax(x, -1))
    masked_softmax = staticmethod(lambda x: torch.softmax(x, -1).nan_to_num())
    norm = staticmethod(lambda x, w, b, eps: F.layer_norm(x, (x.shape[-1],), w, b, eps))
    group_norm = staticmethod(F.group_norm)


class GraphTests(unittest.TestCase):
    def test_target_devices_and_cache(self):
        torch.manual_seed(42)
        x = torch.randn(3, 8)
        original = nn.Module._call_impl
        for target in ("cuda", "vulkan"):
            d = Reference()
            model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4)).eval()
            reference = model(x)
            with bridge(d) as runs:
                if target == "cuda":
                    model.cuda()
                else:
                    model.to(device=torch.device(target))
                for _ in range(2):
                    torch.testing.assert_close(model(x.to(target)), reference)
                self.assertEqual(d.packs, 2)
                self.assertEqual(len(runs), 2)
                self.assertEqual(runs[-1]["input_bytes"], x.nbytes)
                model.cpu()
                model(x)
                self.assertEqual(len(runs), 2)
            self.assertIs(nn.Module._call_impl, original)

    def test_attention_and_residual(self):
        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(8, 8)
                self.norm = nn.LayerNorm(8)

            def forward(self, x):
                y = self.norm(x)
                q = self.proj(y)
                a = torch.softmax(torch.bmm(q, y.transpose(1, 2))*0.125, dim=-1)
                out = x + torch.bmm(a, y)
                cat = torch.cat([out, q], dim=2).reshape(x.shape[0], -1)
                return cat, out

        model = Attention().eval()
        graph = compile_module(model, Reference())
        x = torch.randn(2, 3, 8)
        torch.testing.assert_close(graph(x=x), model(x))

    def test_conv_and_norm(self):
        model = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.SiLU(),
                              nn.Flatten(), nn.Linear(8*4*4, 5)).eval()
        x = torch.randn(3, 4, 4, 4)
        torch.testing.assert_close(compile_module(model, Reference())(x), model(x))

    def test_scaled_attention(self):
        class Heads(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = nn.Linear(8, 8)

            def forward(self, x, mask):
                q = self.q(x)
                y = F.scaled_dot_product_attention(q, x, x, attn_mask=mask)
                return y, q @ x.transpose(-1, -2)

        model = Heads().eval()
        x, mask = torch.randn(2, 4, 3, 8), torch.randn(3, 3)
        torch.testing.assert_close(compile_module(model, Reference())(x, mask), model(x, mask))

    def test_errors_are_not_fallback(self):
        model = nn.Linear(5, 3)
        d = Reference()
        with self.assertRaisesRegex(ValueError, "eval"):
            compile_module(model, d)
        graph = compile_module(model.eval(), d)
        x = torch.randn(2, 5)
        torch.testing.assert_close(graph(x), model(x))
        with torch.no_grad():
            model.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "changed"):
            graph(x)

        class Unsupported(nn.Module):
            def forward(self, x):
                return x.sort()

        with bridge(d) as runs:
            with self.assertRaisesRegex(ValueError, "sort"):
                Unsupported().eval().cuda()(x)
            self.assertFalse(runs)

        class ConstantArithmetic(nn.Module):
            def forward(self, x):
                return x + torch.randn(2, 5)

        with self.assertRaisesRegex(ValueError, "Concrete tensor"):
            compile_module(ConstantArithmetic().eval(), d)

    def test_transfer_leak(self):
        class Readback(Reference):
            def linear(self, *args):
                self.stats["card_to_host_bytes"] += 4
                return super().linear(*args)
        with self.assertRaisesRegex(RuntimeError, "transfers"):
            compile_module(nn.Linear(4, 2).eval(), Readback())(torch.zeros(1, 4))
