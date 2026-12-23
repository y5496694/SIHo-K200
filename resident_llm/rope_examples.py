"""Offline HF checkpoints and checks for the long-context RoPE examples."""
import argparse
import json
from pathlib import Path

from .local_check import check
from .local_spec import Spec, read_json, require


REFERENCE = Path(__file__).with_name("rope_reference.json")
CASES = {
    "yarn2": ("qwen2", 69),
    "yarn3": ("qwen3", 69),
    "short": ("phi3", 9),
    "switch": ("phi3", 15),
    "long": ("phi3", 69),
}
SEEDS = {"qwen2":738, "qwen3":734, "phi3":732}


def model_for(family):
    """Synthetic FP32 test weights. They are not intended to produce prose."""
    import torch
    from transformers import (Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM,
                              Phi3Config, Phi3ForCausalLM)

    common = dict(initializer_range=0.04, hidden_size=128, num_attention_heads=4,
                  num_key_value_heads=2, num_hidden_layers=3, intermediate_size=256,
                  vocab_size=256, max_position_embeddings=128, bos_token_id=1,
                  eos_token_id=2, pad_token_id=0, attn_implementation="eager")
    yarn = dict(rope_type="yarn",factor=4.0,original_max_position_embeddings=32)
    if family == "qwen2":
        config = Qwen2Config(**common,rope_scaling=yarn,rope_theta=1e6)
        cls = Qwen2ForCausalLM
    elif family == "qwen3":
        config = Qwen3Config(**common,head_dim=64,
                             rope_scaling=dict(yarn,beta_fast=6.,beta_slow=0.6,truncate=False,
                                               mscale=1.5,mscale_all_dim=0.5))
        cls = Qwen3ForCausalLM
    elif family == "phi3":
        config = Phi3Config(**common,original_max_position_embeddings=18,partial_rotary_factor=0.5,
                            rope_scaling=dict(type="longrope",
                                              short_factor=[1.,1.,1.,1.5,2.,2.75,3.,3.25],
                                              long_factor=[4.,4.25,6.,7.,9.,12.,17.,32.]))
        cls = Phi3ForCausalLM
    else:
        raise ValueError(f"unknown example model {family}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEEDS[family])
        return cls(config).eval()


def prompt(length):
    return "한국어 " + " ".join(str(9+(13*i+8)%247) for i in range(length-4))


def prepare(root):
    """Regenerate vectors from independent full-prefix HF calls, without a K200."""
    import torch
    from .local import parse, encode
    from .local_examples import greedy, write_tokenizer

    torch.set_num_threads(1)
    root.mkdir(parents=True,exist_ok=False)
    cases = {}
    for family in SEEDS:
        folder = root/family
        model = model_for(family)
        model.save_pretrained(folder,safe_serialization=True,max_shard_size="512KB")
        write_tokenizer(folder)
        spec = Spec.load(folder)
        for case,(name,n) in CASES.items():
            if family != name:
                continue
            args = parse(["--model",str(folder),prompt(n)])
            tok, ids = encode(args,spec)
            require(len(ids)==n, "changed test tokenizer")
            answer, eos = greedy(model,ids,8)
            require(len(answer)==8 and eos is None, "early stop in reference vector")
            cases[case] = dict(family=family, prompt_ids=ids, tokens=8, token_ids=answer, eos_id=eos,
                               answer=tok.decode(answer), replayed_tokens=18 if case=="switch" else 0)
    (root/"reference.json").write_text(json.dumps(cases,indent=2,ensure_ascii=False)+"\n")
    return cases


def references():
    rows = read_json(REFERENCE)
    require(set(rows)==set(CASES), "incomplete RoPE reference")
    return rows


def check_case(result):
    """Validate one real-device run and its token-only traffic."""
    family = result["config"]["family"]
    case = next((k for k,v in CASES.items() if v==(family,result["prompt_tokens"])),None)
    require(case is not None, "unexpected family or prompt length")
    ref = references()[case]
    _, devices, count = check(result,{family:ref})
    expected = "longrope" if family=="phi3" else "yarn"
    require(result["config"]["rope"]["rope_type"]==expected and
            result["layout"]["limit"]==128 and result["layout"]["chunk"]==8 and
            result["layout"]["packed_layers"] and result["layout"]["packed_head"],
            "different RoPE or execution settings")
    require(count==2 and all(r["answer"]==ref["answer"] for r in result["runs"]),
            "wrong repeat count or text")
    if family=="phi3":
        require(all("replayed_tokens" in r for r in result["runs"]), "missing Phi-3 replay counter")
    return case,devices,count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command",required=True)
    command.add_parser("prepare").add_argument("folder",type=Path)
    verify = command.add_parser("check")
    verify.add_argument("files",type=Path,nargs="+")
    verify.add_argument("--require-pd",type=int,choices=(0,1),action="append")
    args = parser.parse_args()
    if args.command=="prepare":
        require(prepare(args.folder)==references(),"changed offline reference")
        for key,(family,n) in CASES.items():
            print(key,family,prompt(n),sep="\t")
        return
    seen = set()
    runs = 0
    for path in args.files:
        case,devices,count = check_case(read_json(path))
        require((case,devices) not in seen,"duplicate device result")
        seen.add((case,devices))
        runs += count
    for pd in args.require_pd or ():
        require(all((k,(pd,)) in seen for k in CASES), f"missing PD{pd} runs")
    print(json.dumps(dict(cases=len(seen), runs=runs, verified_ids=runs*8)))


if __name__ == "__main__":
    main()
