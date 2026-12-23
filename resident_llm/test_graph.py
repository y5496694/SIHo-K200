"""CPU unit tests. Requires neither model files nor a K200."""
import argparse
import unittest

import torch
import torch.nn.functional as F

from .__main__ import parse, parse_devices, check_transfers
from .model_graph import DIM, HEADS, H, KV, GROUP, Qwen, attention, constants
from .verify import TorchReference


class TestResident(unittest.TestCase):
    def test_device_selection(self):
        self.assertTrue(parse(["질문"]).pack)
        self.assertFalse(parse(["질문", "--no-pack"]).pack)
        self.assertEqual(parse_devices("0"), (0,))
        self.assertEqual(parse_devices("1,0"), (1, 0))
        for invalid in ("", "0,0", "0,1,2", "-1", "0,", "all"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_devices(invalid)

    def test_transfer_audit(self):
        runs = [dict(prompt_tokens=36, selected_tokens=11), dict(prompt_tokens=36, selected_tokens=1)]
        previous = dict(host_to_card_bytes=1000, card_to_host_bytes=0, peer_bytes=0, readbacks=0)
        current = dict(host_to_card_bytes=1000 + 82*4, card_to_host_bytes=12*8, peer_bytes=0, readbacks=12)
        stats = check_transfers([previous], [current], runs)
        self.assertEqual(stats["input_ids"], 82)
        self.assertEqual(stats["selected_ids"], 12)
        other = dict(previous, peer_bytes=(82+12)*H*4)
        check_transfers([previous, previous], [current, other], runs)
        with self.assertRaises(RuntimeError):
            check_transfers([previous], [dict(current, card_to_host_bytes=12*8 + H*4)], runs)

    def test_greedy_reset_and_eos(self):
        class Device:
            argmax = staticmethod(int)
            sync = staticmethod(lambda: None)

        class Toy(Qwen):
            def __init__(self):
                self.d = Device()
                self.devices, self.stages = [self.d], []
                self.chunk, self.limit = 2, 8

            def step(self, ids, logits=True):
                self.position += len(ids)
                return (151645 if self.position == 5 else self.position) if logits else None

        model = Toy()
        for _ in range(2):
            ids, stats = model.generate([5, 4, 3], 4)
            self.assertEqual((ids, stats["selected_tokens"], stats["stop"]), ([3, 4], 3, "eos"))
        self.assertEqual(model.generate([1]*5, 1)[0], [])
        self.assertEqual(model.generate([1]*3, 1)[1]["stop"], "length")
        with self.assertRaises(ValueError):
            model.generate([1]*8, 2)

    def test_cached_gqa_matches_full_causal_attention(self):
        # Compare grouped Q/K projection, signed sin, cached mask and one-token
        # layout against ordinary causal attention with explicitly repeated KV.
        d = TorchReference()
        n = 8
        rng = torch.Generator().manual_seed(97)
        x = torch.randn(n, H, generator=rng)
        width = (HEADS + 2*KV) * DIM
        w = {"qkv": torch.randn(width, H, generator=rng) / H**0.5,
             "qkv_bias": torch.randn(width, generator=rng), "out": torch.eye(H)}
        cos, sin, mask = constants(d, n, n)
        q, k, v = F.linear(x, w["qkv"], w["qkv_bias"]).split([H, KV*DIM, KV*DIM], -1)

        def rotate(y):
            y = y.reshape(n, -1, DIM)
            left, right = y.chunk(2, -1)
            s = sin[:, :, DIM//2:]
            return (y * cos + torch.cat([-right * s, left * s], -1)).transpose(0, 1)

        keys = rotate(k).repeat_interleave(GROUP, 0)
        values = v.reshape(n, KV, DIM).transpose(0, 1).repeat_interleave(GROUP, 0)
        ref = F.scaled_dot_product_attention(rotate(q), keys, values, is_causal=True)
        ref = ref.transpose(0, 1).reshape(n, H)
        for steps in ((8,), (3, 4, 1), (1,)*n):
            pos, cache, outputs = 0, None, []
            for count in steps:
                rows = slice(pos, pos+count)
                causal = mask[None, :count, n-pos:n+count] if count > 1 else None
                out, cache = attention(d, x[rows], w, cache, cos[rows], sin[rows], causal)
                outputs.append(out)
                pos += count
            torch.testing.assert_close(torch.cat(outputs), ref, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
