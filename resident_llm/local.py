"""Run local dense Qwen2/3, Llama, Mistral, Phi, Gemma, StarCoder2 or Granite with K200-only inference."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from safetensors import SafetensorError
from tokenizers import Tokenizer

from . import MODEL
from .local_spec import MIB, Spec, Weights, object_no_duplicates, placement, read_json, require


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--model", type=Path, default=MODEL, help="Local folder with config.json and safetensors")
    p.add_argument("--messages", type=Path, help="Local JSON array of text chat messages")
    p.add_argument("--system", help="Optional system message for a single prompt")
    p.add_argument("--raw", action="store_true", help="Use tokenizer special tokens without chat formatting")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="Pass enable_thinking to a compatible chat template")
    p.add_argument("--tokens", type=int, default=64, help="Maximum selected tokens including any EOS")
    p.add_argument("--context", type=int, help="Reserved positions, default prompt length + budget - 1")
    p.add_argument("--chunk", type=int, default=128, help="Prompt tokens per pass, 1..128")
    p.add_argument("--devices", choices=("auto","0","1","0,1","1,0"), default="auto",
                   help="Prefer one PD, use both when needed or specify stages")
    p.add_argument("--split", type=int, help="Number of layers on the first of two PDs")
    p.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True,
                   help="Use resident INT16 matrices for the decoder layers")
    p.add_argument("--pack-head", action=argparse.BooleanOptionalAction, default=None,
                   help="Pack final projection, defaults to --pack")
    p.add_argument("--repeats","--repeat", type=int, default=1,
                   help="Repeat with the same resident weights and a fresh KV cache")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--inspect",action="store_true",help="Check weights and HBM plan without tokenizer or device")
    mode.add_argument("--dry-run", action="store_true", help="Also check the prompt, no device required")
    out = p.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="Include generated IDs, timing and transfer counters")
    out.add_argument("--stream", action="store_true", help="Print text as tokens arrive")
    return p


def parse(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.tokens < 1 or a.repeats < 1 or not 1 <= a.chunk <= 128 or (a.context is not None and a.context < 1):
        p.error("expected positive tokens, repeats, context and chunk in 1..128")
    if a.inspect:
        if a.messages or a.prompt is not None or a.system is not None or a.thinking is not None or a.raw:
            p.error("--inspect checks the model only, use --dry-run for a prompt")
    elif (a.prompt is not None) == bool(a.messages) or (a.prompt is not None and not a.prompt.strip()):
        p.error("provide one nonempty prompt or --messages")
    if a.raw and (a.messages or a.system is not None or a.thinking is not None):
        p.error("--raw cannot use chat options")
    if a.messages and a.system is not None:
        p.error("put system content inside --messages")
    if a.stream and (a.repeats > 1 or a.inspect or a.dry_run):
        p.error("--stream expects one live generation")
    if a.pack_head is None:
        a.pack_head = a.pack
    a.model = a.model.expanduser().resolve()
    return a


def chat_messages(a):
    if a.messages:
        f = a.messages.expanduser()
        require(f.is_file() and f.stat().st_size <= 8*MIB, "expected a local messages file up to 8 MiB")
        data = json.loads(f.read_text(encoding="utf-8"), object_pairs_hook=object_no_duplicates)
        require(isinstance(data,list) and data and all(
            isinstance(m,dict) and set(m) == {"role","content"} and
            m["role"] in ("system","assistant","user") and isinstance(m["content"],str)
            for m in data), "expected a JSON array of role/content text messages")
        return data
    items = [dict(role="user",content=a.prompt)]
    if a.system is not None:
        items.insert(0,dict(role="system",content=a.system))
    return items


def render(a):
    from transformers.utils.chat_template_utils import render_jinja_template
    cfg = read_json(a.model / "tokenizer_config.json", optional=True)
    file = a.model / "chat_template.jinja"
    template = cfg.get("chat_template")
    if file.is_file():
        require(file.stat().st_size <= MIB, "oversized chat template")
        template = file.read_text(encoding="utf-8")
    if isinstance(template,list):
        require(all(isinstance(t,dict) and isinstance(t.get("name"),str) and "template" in t
                    for t in template), "invalid named chat templates")
        template = object_no_duplicates((t["name"],t["template"]) for t in template)
    if isinstance(template,dict):
        template = template.get("default")
    require(isinstance(template,str) and template.strip(), "no local default chat template, try --raw")
    kwargs = {}
    for key in ("bos_token","eos_token","pad_token","unk_token","sep_token"):
        v = cfg.get(key)
        if isinstance(v,dict):
            v = v.get("content")
        if isinstance(v,str):
            kwargs[key] = v
    if a.thinking is not None:
        require("enable_thinking" in template, "chat template does not accept enable_thinking")
        kwargs["enable_thinking"] = a.thinking
    messages = chat_messages(a)
    try:
        rendered, _ = render_jinja_template(conversations=[messages], chat_template=template,
                                            add_generation_prompt=True, **kwargs)
    except Exception as exc:
        raise ValueError(f"local chat template failed: {exc}") from exc
    return rendered[0]


def encode(a,spec):
    path = a.model / "tokenizer.json"
    require(path.is_file(), "expected tokenizer.json in the local model directory")
    text = a.prompt if a.raw else render(a)
    try:
        tok = Tokenizer.from_file(str(path))
        tok.no_padding()
        tok.no_truncation()
        ids = tok.encode(text,add_special_tokens=a.raw).ids
    except Exception as exc:
        raise ValueError(f"local tokenizer failed: {exc}") from exc
    require(ids and 0 <= min(ids) and max(ids) < spec.vocab, "empty input or ID outside model vocabulary")
    return tok, ids


def choose(s, a, limit):
    options = [(0,), (0,1)] if a.split is None else [(0,1)]
    if a.devices != "auto":
        options = [tuple(int(i) for i in a.devices.split(","))]
    messages = []
    for devices in options:
        try:
            profile = placement(s,limit,a.chunk,devices,a.pack,a.pack_head,a.split)
            return devices, profile
        except ValueError as exc:
            messages.append(f"{devices}: {exc}")
    raise ValueError("no feasible resident placement: " + " / ".join(messages))


def audit(before, after, runs, hidden, longrope_boundary=None):
    sent = 0
    for r in runs:
        positions = r["prompt_tokens"] + r["selected_tokens"] - 1
        replayed = (longrope_boundary if longrope_boundary is not None and
                    r["prompt_tokens"] <= longrope_boundary < positions else 0)
        observed = r.get("replayed_tokens", 0)
        if type(observed) is not int or observed != replayed:
            raise RuntimeError("unexpected Phi-3 LongRoPE replay count")
        sent += positions + replayed
    selected = sum(r["selected_tokens"] for r in runs)
    actual = {}
    for i,(a,b) in enumerate(zip(before,after,strict=True)):
        expected = dict(host_to_card_bytes=4*sent if i == 0 else 0,
                        card_to_host_bytes=8*selected if i == len(before)-1 else 0,
                        peer_bytes=4*sent*hidden if i == 1 else 0,
                        readbacks=selected if i == len(before)-1 else 0)
        delta = {k:b[k]-a[k] for k in expected}
        if delta != expected or b["calls"] <= a["calls"] or b["device_failed"]:
            raise RuntimeError(f"stage {i}: expected token-only inference {expected}, observed {delta}")
        for k,v in delta.items():
            actual[k] = actual.get(k,0) + v
    return dict(actual, input_ids=sent, selected_ids=selected, host_token_ids_only=True)


def main(argv=None):
    a = parse(argv)
    require(a.model.is_dir(),"--model requires an existing local directory")
    s = Spec.load(a.model)
    if a.inspect:
        limit = a.context or min(s.max_positions,2048)
    else:
        tok, ids = encode(a,s)
        required = len(ids) + a.tokens - 1
        limit = a.context or required
        require(required <= limit, f"prompt and budget need {required} positions, context is {limit}")
    devices, layout = choose(s,a,limit)
    info = dict(backend="kunlun-local-safetensors", model=str(a.model), config=asdict(s),
                devices=devices, layout=layout, hardware_probed=False)
    if not a.inspect:
        info.update(prompt_tokens=len(ids),token_budget=a.tokens)
    with ExitStack() as stack:
        with Weights(a.model,s) as src:
            info.update(files=src.file_count, tensors=len(src.sources), weight_types=sorted(src.types))
            if a.inspect or a.dry_run:
                print(json.dumps(info,ensure_ascii=False))
                return
            if os.environ.get("K200_GUARDED") != "1":
                raise ValueError("start through ./run -- python -m resident_llm.local")
            import torch
            from k200.resident import Device
            from .local_graph import LocalDecoder
            torch.set_num_threads(1)
            start = perf_counter()
            physical = [stack.enter_context(Device(i)) for i in devices]
            model = LocalDecoder(physical,s,src,layout)
        info.update(hardware_probed=True,setup_s=perf_counter()-start,
                    after_setup=[d.snapshot() for d in physical])
        stream = None
        if a.stream:
            from tokenizers.decoders import DecodeStream
            decoder = DecodeStream(skip_special_tokens=True)
            printed = []
            def stream(token):
                piece = decoder.step(tok,token)
                if piece:
                    printed.append(piece)
                    print(piece,end="",flush=True)
        runs = []
        for _ in range(a.repeats):
            r = model.generate(ids,a.tokens,on_token=stream)
            require(all(tok.id_to_token(i) is not None for i in r["token_ids"]),
                    "generated ID has no tokenizer entry, check local tokenizer/model pairing")
            r["answer"] = tok.decode(r["token_ids"],skip_special_tokens=True)
            runs.append(r)
        answer = runs[-1]["answer"]
        if stream is not None:
            prefix = "".join(printed)
            require(answer.startswith(prefix), "incremental tokenizer disagrees with full decode")
            print(answer[len(prefix):])
        info.update(runs=runs, answer=answer, final=[d.snapshot() for d in physical],
                    identical=all((r["token_ids"],r["eos_id"]) == (runs[0]["token_ids"],runs[0]["eos_id"])
                                  for r in runs))
        info["inference_transfers"] = audit(info["after_setup"],info["final"],runs,s.hidden,s.longrope_boundary)
        rates = [r["post_first_tps"] for r in runs if r["post_first_tps"] is not None]
        info["median_first_token_s"] = median(r["first_token_s"] for r in runs)
        info["median_post_first_tps"] = median(rates) if rates else None
        del model
    if not a.stream:
        print(json.dumps(info,ensure_ascii=False) if a.json else info["answer"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, SafetensorError) as exc:
        sys.exit(f"resident_llm.local: {exc}")
