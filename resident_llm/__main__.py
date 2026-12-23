"""Run Qwen2.5-0.5B-Instruct with weights and KV state held by the K200."""
import argparse
from contextlib import ExitStack
import json
import os
from statistics import median
import sys
from time import perf_counter

from . import MODEL


def parse_devices(value):
    try:
        ids = tuple(map(int, value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Pass a PD index or two comma-separated indices") from error
    if len(ids) not in (1, 2) or min(ids) < 0 or len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError("Pass one or two distinct nonnegative PD indices")
    return ids


def check_transfers(before, after, runs):
    """Enforce the token-only host transfer contract, excluding one-time setup."""
    from .model_graph import H

    sent = sum(r["prompt_tokens"] + r["selected_tokens"] - 1 for r in runs)
    received = sum(r["selected_tokens"] for r in runs)
    expected = dict(host_to_card_bytes=sent * 4, card_to_host_bytes=received * 8,
                    readbacks=received, peer_bytes=0)
    if len(after) == 2:
        # All input rows cross to stage two. Only the final rows return to the head.
        expected["peer_bytes"] = (sent + received) * H * 4
    actual = {key: sum(b[key] - a[key] for a, b in zip(before, after)) for key in expected}
    if actual != expected:
        raise RuntimeError(f"Unexpected inference transfers. Expected {expected}, observed {actual}")
    return dict(actual, input_ids=sent, selected_ids=received, host_token_ids_only=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", help="사용자 질문")
    p.add_argument("--system", default="한국어로 간결하게 답하세요.")
    p.add_argument("--raw", action="store_true", help="채팅 템플릿 없이 입력")
    p.add_argument("--tokens", type=int, default=64, help="최대 생성 토큰 수")
    p.add_argument("--devices", type=parse_devices, default=(0,), help="PD 하나 또는 두 개 (예: 0,1)")
    p.add_argument("--chunk", type=int, default=128, help="한 번에 처리할 프롬프트 토큰 수 (1~128)")
    p.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True,
                   help="선형 가중치를 장치용 INT16으로 변환 (기본 활성화)")
    p.add_argument("--pack-head", action=argparse.BooleanOptionalAction,
                   help="출력층만 별도로 패킹 여부를 선택 (기본값은 --pack과 동일)")
    p.add_argument("--repeats", type=int, default=1, help="KV를 초기화하고 동일 질문 반복")
    p.add_argument("--json", action="store_true", help="토큰 및 측정 결과 포함")
    p.add_argument("--dry-run", action="store_true", help="가중치를 읽거나 장치를 열지 않고 입력만 점검")
    args = p.parse_args(argv)
    if not args.prompt.strip() or args.tokens < 1 or args.repeats < 1 or not 1 <= args.chunk <= 128:
        p.error("Expected a prompt, positive tokens and repeats, and a prefill chunk between 1 and 128")
    return args


def main(argv=None):
    args = parse(argv)
    if not (MODEL / "model.safetensors").is_file():
        raise SystemExit("Run python -m resident_llm.fetch to prepare the pinned model.")
    if not args.dry_run and os.getenv("K200_GUARDED") != "1":
        raise SystemExit("Start through ./run -- python -m resident_llm to enable the KL1 guard.")
    from .model_graph import Qwen, CONTEXT, encode, tokenizer

    tok = tokenizer()
    ids = encode(tok, args.prompt, args.system, args.raw)
    limit = len(ids) + args.tokens - 1
    if limit > CONTEXT:
        raise SystemExit(f"Requested {limit} context positions. Model limit is {CONTEXT}.")
    head_pack = args.pack if args.pack_head is None else args.pack_head
    info = dict(model="Qwen/Qwen2.5-0.5B-Instruct", backend="kunlun-resident",
                devices=args.devices, layers_per_pd=24 // len(args.devices),
                packed_layers=args.pack, packed_head=head_pack, chunk=args.chunk,
                prompt_tokens=len(ids), context_capacity=limit, hardware_probed=False)
    if args.dry_run:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return
    from k200.resident import Device
    import torch
    torch.set_num_threads(1)
    with ExitStack() as stack:
        start = perf_counter()
        devices = [stack.enter_context(Device(i)) for i in args.devices]
        graph = Qwen(devices, limit, pack=args.pack, pack_head=head_pack, chunk=args.chunk)
        info.update(hardware_probed=True, setup_s=perf_counter()-start,
                    after_setup=[d.snapshot() for d in devices])
        runs = []
        for _ in range(args.repeats):
            output, stats = graph.generate(ids, args.tokens)
            runs.append(dict(stats, token_ids=output, answer=tok.decode(output, skip_special_tokens=True)))
        info.update(runs=runs, answer=runs[-1]["answer"], final=[d.snapshot() for d in devices],
                    identical=all(r["token_ids"] == runs[0]["token_ids"] for r in runs))
        info["inference_transfers"] = check_transfers(info["after_setup"], info["final"], runs)
        rates = [r["decode_tps"] for r in runs if r["decode_tps"] is not None]
        info["median_decode_tps"] = median(rates) if rates else None
        del graph
    print(json.dumps(info, ensure_ascii=False, indent=2) if args.json else info["answer"])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        sys.exit(f"resident_llm: {exc}")
