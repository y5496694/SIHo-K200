"""Create deterministic tiny, offline HF checkpoints and greedy test vectors.

These random weights are for numerical testing only. No device is used here.
"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from .local import parse, encode
from .local_spec import ARCHITECTURES, Spec


def tiny_model(family):
    from transformers import (Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM,
                              LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM,
                              Phi3Config, Phi3ForCausalLM, GemmaConfig, GemmaForCausalLM,
                              Gemma2Config, Gemma2ForCausalLM, Gemma3TextConfig, Gemma3ForCausalLM,
                              PhiConfig, PhiForCausalLM, Starcoder2Config, Starcoder2ForCausalLM,
                              GraniteConfig, GraniteForCausalLM)
    common = dict(hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                  num_hidden_layers=3, intermediate_size=256, vocab_size=256,
                  max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                  attn_implementation="eager")
    if family == "qwen2":
        config = Qwen2Config(**common, tie_word_embeddings=True,
                             rope_scaling={"rope_type":"linear","factor":2.0})
        cls = Qwen2ForCausalLM
    elif family == "qwen3":
        # Distinct attention and hidden widths. Three fused biased projections,
        # biased output, Q/K head norms, and one KV head for all four queries.
        common["num_key_value_heads"] = 1
        config = Qwen3Config(**common, head_dim=64, attention_bias=True)
        cls = Qwen3ForCausalLM
    elif family == "llama":
        config = LlamaConfig(**common, attention_bias=True, mlp_bias=True,
                             rope_scaling={"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
                                           "high_freq_factor":4.0,"original_max_position_embeddings":64})
        cls = LlamaForCausalLM
    elif family == "mistral":
        config = MistralConfig(**common, sliding_window=5)
        cls = MistralForCausalLM
    elif family == "phi3":
        config = Phi3Config(**common, sliding_window=8, partial_rotary_factor=0.5,
                            original_max_position_embeddings=128)
        cls = Phi3ForCausalLM
    elif family == "gemma":
        config = GemmaConfig(**common, head_dim=32, attention_bias=True, tie_word_embeddings=False)
        cls = GemmaForCausalLM
    elif family == "gemma2":
        config = Gemma2Config(**common, head_dim=32, sliding_window=5, query_pre_attn_scalar=16,
                              attn_logit_softcapping=0.25, final_logit_softcapping=2.0)
        cls = Gemma2ForCausalLM
    elif family == "gemma3_text":
        config = Gemma3TextConfig(**common, head_dim=32, sliding_window=5, sliding_window_pattern=2,
                                  query_pre_attn_scalar=64, rope_local_base_freq=1024.0,
                                  rope_scaling={"rope_type":"linear","factor":2.0})
        cls = Gemma3ForCausalLM
    elif family == "phi":
        config = PhiConfig(**common, qk_layernorm=True, partial_rotary_factor=0.5)
        cls = PhiForCausalLM
    elif family == "starcoder2":
        config = Starcoder2Config(**common, sliding_window=5, use_bias=True, tie_word_embeddings=False)
        cls = Starcoder2ForCausalLM
    elif family == "granite":
        config = GraniteConfig(**common, attention_bias=True, mlp_bias=True, embedding_multiplier=2.0,
                               residual_multiplier=0.75, attention_multiplier=0.5, logits_scaling=1.25)
        cls = GraniteForCausalLM
    else:
        raise ValueError(f"Unknown test family {family}")
    with torch.random.fork_rng(devices=[]):
        # Fix non-EOS vectors with enough separation between the first two
        # logits for a useful packed-device comparison.
        seeds = {"gemma3_text":672, "granite":674, "phi":675, "starcoder2":679}
        torch.random.default_generator.manual_seed(seeds.get(family,671))
        model = cls(config).eval()
        # HF initializes all biases to zero. Make omitted bias terms observable.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith(".bias"):
                    param.normal_(0,0.02)
                if family.startswith("gemma") and name.endswith("norm.weight"):
                    param.normal_(0,0.1)
        return model


def write_tokenizer(folder):
    words = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "user", "assistant", "system", "thinking", "한국어"]
    vocab = {w:i for i,w in enumerate(words + [str(i) for i in range(len(words),256)])}
    tok = Tokenizer(models.WordLevel(vocab,unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(words[:4])
    tok.save(str(folder / "tokenizer.json"))
    fmt = ("{{ bos_token }} {% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
           "{% if add_generation_prompt %}assistant{% if enable_thinking %} thinking{% endif %}{% endif %}")
    cfg = dict(chat_template=fmt, bos_token={"content":"[BOS]"}, eos_token="[EOS]")
    (folder / "tokenizer_config.json").write_text(json.dumps(cfg),encoding="utf-8")


def checkpoint(folder,family):
    model = tiny_model(family)
    model.save_pretrained(folder, safe_serialization=True,
                          max_shard_size="512KB" if family != "qwen2" else "5MB")
    write_tokenizer(folder)
    return model


@torch.inference_mode()
def greedy(model, ids, n):
    answer, eos = [], None
    for _ in range(n):
        logits = model(torch.tensor([ids+answer]), use_cache=False).logits
        token = logits[0,-1].argmax().item()
        if token == model.config.eos_token_id:
            eos = token
            break
        answer.append(token)
    return answer, eos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="A new directory for the test files")
    p.add_argument("--families", nargs="+", choices=tuple(ARCHITECTURES), default=tuple(ARCHITECTURES))
    args = p.parse_args()
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    prompt = "한국어 17 217 108 55 40 64 78 9 21 36 20"
    results = []
    for family in args.families:
        folder = output / family
        model = checkpoint(folder,family)
        args = parse(["--model",str(folder),prompt])
        tok, ids = encode(args,Spec.load(folder))
        answer,eos = greedy(model,ids,8)
        results.append(dict(family=family,prompt=prompt,prompt_ids=ids,tokens=8,
                            token_ids=answer,eos_id=eos,answer=tok.decode(answer)))
    text = json.dumps(results,ensure_ascii=False,indent=2)
    (output / "reference.json").write_text(text+"\n",encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
