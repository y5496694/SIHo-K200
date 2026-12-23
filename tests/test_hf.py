import os
import unittest


@unittest.skipUnless(os.getenv("K200_GUARDED") == "1", "requires ./run and a K200")
class Transformers(unittest.TestCase):
    def test_decode(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from k200.hf import generate
        torch.manual_seed(22)
        torch.set_num_threads(2)
        config = LlamaConfig(vocab_size=320, hidden_size=256, intermediate_size=512,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128,
                             pad_token_id=0, bos_token_id=1, eos_token_id=2)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).eval()
        x = {"input_ids":torch.arange(3, 25).unsqueeze(0)}
        ref = model.generate(**x, max_new_tokens=8, do_sample=False, use_cache=True)
        got, report = generate(model, x, 8, 32000, 64)
        print("Random weights, generated token parity", got.tolist(), report)
        torch.testing.assert_close(got, ref[:, 22:])
        self.assertGreater(report["k200"]["cached_weight_hits"], 0)
