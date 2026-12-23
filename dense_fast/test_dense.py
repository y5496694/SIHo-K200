"""Host-only tests. Never starts llama-server or probes the K200."""
import os
import re
import unittest
from unittest.mock import patch

from .__main__ import BIN, OPTIMIZED, build, environment, layout, parse, receipts


class Plans(unittest.TestCase):
    def test_hbm_and_sharding(self):
        rules, sizes = layout(64, 48, 2)
        self.assertEqual(sum(sizes.values()), 6870.78125)
        _, full = layout(64, 64, 2)
        self.assertEqual(sum(full.values()), 7354.53125)
        self.assertLess(sum(full.values())+640, 8064)
        for i in range(64):
            for name in ("ffn_gate", "ffn_down", "ffn_up", "attn_q", "attn_qkv_gate",
                         "attn_output", "ssm_out", "attn_k", "attn_v"):
                actual = [r.split("=")[1] for r in rules if
                          re.fullmatch(r.split("=")[0], f"blk.{i}.{name}.weight")]
                if name.startswith("ffn_") or i >= 16:
                    pd = 1 if name in ("attn_k", "attn_v") and i >= 40 else 0
                    self.assertEqual(actual, [f"KUNLUN{pd}"])
                else:
                    self.assertEqual(actual, [])
        self.assertEqual(rules[-1], r"^output\.weight$=KUNLUN0")

    def test_head_only(self):
        rules, sizes = layout(0, 0, 0)
        self.assertEqual(len(rules), 1)
        self.assertEqual(sum(sizes.values()), 757.8125)

    def test_prior_env_does_not_force_four_devices(self):
        with patch.dict(os.environ, {"KUNLUN_DENSE_FFN_PANEL": "1",
                                     "GGML_KUNLUN_DENSE_TP_DEVICES": "0,1,2,3", "LLAMA_ARG_MODEL": "bad"}):
            env, _ = environment(9, 0)
            self.assertNotIn("KUNLUN_DENSE_FFN_PANEL", env)
            self.assertNotIn("LLAMA_ARG_MODEL", env)
            self.assertNotIn("KUNLUN_MTP_SHORTLIST_MODEL", env)
            self.assertEqual(env["GGML_KUNLUN_DENSE_TP_DEVICES"], "0,1")

    def test_guard(self):
        with patch.dict(os.environ, {"K200_GUARDED": "0"}), self.assertRaises(RuntimeError):
            build(parse(["테스트"]))

    def test_packer_and_tuning(self):
        env, _ = environment(9, 2, True)
        self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[0], str(OPTIMIZED))
        self.assertEqual(env["KUNLUN_DENSE_JOIN"], "1")
        env, _ = environment(9, 0, False, True)
        self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[0], str(BIN))
        self.assertNotIn("KUNLUN_DENSE_JOIN", env)

    def test_only_count_completed_two_way_heads(self):
        log = """KUNLUN Q6 output PD0: rows=99 chips=4 vocabulary=248320
KUNLUN Q6 output PD0: rows=9 chips=2 vocabulary=248320
KUNLUN Q6 shard ARGMAX PD0: rows=8
KUNLUN dense fused FFN PD0: calls=112 pairs=0 chained=122 chips=2"""
        self.assertEqual(receipts(log), dict(q6_rows=9, q6_shard_argmax_rows=8, fused_ffn=112))


class Streaming(unittest.TestCase):
    def test_utf8_chunks(self):
        from .interactive import read_chunks
        lines=[b': keepalive',b'',b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
               'data: {"choices":[{"delta":{"content":"서울"}}]}'.encode(),
               b'data: {"choices":[]}',b'data: [DONE]']
        self.assertEqual(list(read_chunks(lines)),['서울'])
        with self.assertRaises(RuntimeError):
            list(read_chunks(lines[:-1]))
        with self.assertRaises(RuntimeError):
            list(read_chunks([b'data: {"error":"test"}']))

    def test_default_plan(self):
        args=parse(['--interactive'])
        self.assertTrue(args.tuned)
        self.assertEqual((args.attention_layers,args.ffn_layers,args.mtp),(64,64,2))
        self.assertFalse(parse(['hello','--no-tuned']).tuned)
