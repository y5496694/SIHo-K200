"""Autoregressive decoding from local Hugging Face safetensors, no remote Python."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from . import accelerate


def generate(model, inputs, tokens, min_macs, cache_mb):
    started = perf_counter()
    with accelerate(min_macs=min_macs, cache_mb=cache_mb) as stats:
        response = model.generate(**inputs, do_sample=False, max_new_tokens=tokens, use_cache=True)
    if not stats.calls:
        raise RuntimeError("No KL1 dispatch. Check architecture or lower --min-macs.")
    return response[:, inputs["input_ids"].size(1):], {
        "seconds": perf_counter()-started, "k200": stats.snapshot()}


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-macs", type=int, default=1024**2)
    parser.add_argument("--cache-mb", type=int, default=4096)
    parser.add_argument("--raw", action="store_true")
    a = parser.parse_args()
    if not a.model.is_dir() or min(a.tokens, a.threads) < 1:
        parser.error("Expected local model directory and positive threads and tokens")
    torch.set_num_threads(a.threads)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.chat_template and not a.raw:
        text = tokenizer.apply_chat_template([{"role":"user","content":a.prompt}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    else:
        inputs = tokenizer(a.prompt, return_tensors="pt")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, use_safetensors=True, local_files_only=True, trust_remote_code=False,
        dtype="auto", attn_implementation="eager").eval()
    new, report = generate(model, inputs, a.tokens, a.min_macs, a.cache_mb)
    print(tokenizer.decode(new[0], skip_special_tokens=True))
    print(json.dumps(dict(report, tokens=new.size(1))), file=sys.stderr)


if __name__ == "__main__":
    main()
