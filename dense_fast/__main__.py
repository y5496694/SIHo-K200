"""Qwen3.8-27B Q4_0 with two-way tensor parallel FFN, attention and Q6_K vocabulary."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from llm.qwen import HOST, K200, SDK, XDNN, api, check_port, probe, spread_cores

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = Path(os.getenv("K200_DENSE_PROJECT", K200))
BUILD = Path(os.getenv("K200_LAUNCH_PACK", K200 / "k200-launch-pack-v1"))
OPTIMIZED = ROOT / "dense27/quant/build-lib"
BIN = BUILD / "build/bin"
KERNELS = BUILD / "install/lib/kunlunk200/kernels"
WEIGHTS = K200 / "models/deployment-validation"
MODEL = WEIGHTS / "Qwen3.8-27B-Q4_0-experiment.gguf"
DRAFT = WEIGHTS / "mtp-Qwen3.8-27B-Q4_0.gguf"
ALIAS = "qwen3.8-27b-k200-hybrid"
MIB = 1 << 20


def deploy():
    path = PREVIOUS / "k200-deploy/k200.py"
    spec = importlib.util.spec_from_file_location("dense_deploy", path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module


def check_model(reader, path, draft):
    data = reader.inspect_gguf(path)
    expected = {"general.architecture": "qwen35", "qwen35.block_count": 65 if draft else 64,
                "qwen35.embedding_length": 5120, "qwen35.feed_forward_length": 17408}
    head = dict(type="Q4_0" if draft else "Q6_K", shape=[5120, 248320])
    if (data["bytes"] != (1680271936 if draft else 15476864256)
            or data["output_tensor"] != head
            or data["tensor_types"].get("Q4_0") != (10 if draft else 401)
            or any(data["metadata"].get(k) != v for k, v in expected.items())):
        raise ValueError(f"Expected the local Qwen3.8-27B Q4_0 snapshot: {path}")


def layout(ffn, attention, mtp):
    # Packed Q4 micro bank stores 16 code bytes and 2 scale bytes per 32 values.
    # All selected shard dimensions are exact multiples of 256. Q6 stores one
    # signed byte per weight plus one FP32 scale per 16 weights on the device.
    sizes = {
        "ffn": 3 * 5120 * 17408 * ffn * 18 // 32 // 2,
        "query": 5120 * (16384 * 3 + 12288) * (attention // 4) * 18 // 32 // 2,
        "key_value": 5120 * 1024 * 2 * (attention // 4) * 18 // 32 // 2,
        "out": 6144 * 5120 * attention * 18 // 32 // 2,
        "vocabulary": 5120 * 248320 * 5 // 4 // 2,
        "draft_ffn": 3 * 5120 * 17408 * 18 // 32 // 2 if mtp else 0,
    }
    rules = []

    def rule(start, stop, pattern, pd=0):
        indices = "|".join(map(str, range(start, stop)))
        rules.append(rf"^blk\.({indices})\.{pattern}\.weight$=KUNLUN{pd}")

    if ffn:
        rule(64-ffn, 64, "ffn_(gate|up|down)")
    if attention:
        rule(64-attention, 64, "attn_(qkv_gate|q)")
        rule(64-attention, 64, "(attn_output|ssm_out)")
        rule(64-attention, 64-attention//2, "attn_(k|v)")
        rule(64-attention//2, 64, "attn_(k|v)", 1)
    rules.append(r"^output\.weight$=KUNLUN0")
    return rules, {name: value/MIB for name, value in sizes.items()}


def environment(cores, mtp, tuned=False, stock_lib=False):
    clean = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")
             and not k.startswith(("KUNLUN_", "GGML_", "LLAMA_ARG_"))}
    paths = [BIN, BUILD / "install/lib", SDK / "lib64", XDNN / "so"]
    if not stock_lib:
        paths.insert(0, OPTIMIZED)
    settings = dict(LD_LIBRARY_PATH=os.pathsep.join(map(str, paths)), HF_HUB_OFFLINE="1",
                    GGML_BACKEND_PATH=str(BIN / "libggml-kunlun.so"),
                    KUNLUN_KERNEL_DIR=str(KERNELS), KUNLUN_PEER_BOARD_MAP="0,0",
                    KUNLUN_PEER_HOST_STAGING="0", GGML_KUNLUN_MOE_REFERENCE="0",
                    GGML_KUNLUN_DENSE_TP_DEVICES="0,1", GGML_KUNLUN_DENSE_TP_ATTENTION="1",
                    GGML_KUNLUN_DENSE_TP_OUTPUT_PROJECTIONS="1", GGML_KUNLUN_DENSE_Q6_HEAD="1",
                    GGML_KUNLUN_WIDE_Q4="1", OMP_NUM_THREADS=str(cores),
                    MKL_NUM_THREADS=str(cores), OPENBLAS_NUM_THREADS=str(cores))
    for flag in ("STREAM", "SMALL_BATCH", "TILE_TUNING", "SHORT_QUANT", "TILE_STREAM",
                 "TILE_BALANCED", "COMPACT_ACTIVATIONS", "COMPACT_DIRECT", "ONCHIP",
                 "CHAIN", "BATCH_CHAIN", "Q6_BATCH", "HEAD_ARGMAX"):
        settings["KUNLUN_DENSE_" + flag] = "1"
    settings.update(KUNLUN_GDN_ROW_FUSION="1", KUNLUN_GDN_CACHE_LOCAL="1")
    if tuned:
        # Enable paths with 2-way and single-board handling. Leave the 4-PD
        # fanout, replicated weight panels and deferred input paths disabled.
        settings.update(KUNLUN_DENSE_JOIN="1", KUNLUN_DENSE_DIRECT_READBACK="1",
                        KUNLUN_DENSE_QKV_READBACK="1", KUNLUN_DENSE_SDK_OUTPUT="1",
                        KUNLUN_DENSE_THREE="1", KUNLUN_DENSE_SMALL_COUNTERS="1",
                        KUNLUN_GDN_BALANCE="1", KUNLUN_GDN_DIRECT_STATE="1",
                        KUNLUN_GDN_PIPELINE="1", KUNLUN_DIRECT_REPLAY_CACHE="1",
                        KUNLUN_OUTPUT_CPU_CONT="1")
    if mtp:
        settings.update(KUNLUN_MTP_SHORTLIST_MODEL=str(DRAFT), KUNLUN_MTP_KV_ONLY="1",
                        KUNLUN_MTP_FINITE_GREEDY="1", KUNLUN_MTP_SYNC_STATE_ROWS="1",
                        KUNLUN_MTP_ADAPTIVE_WINDOW=str(mtp), KUNLUN_MTP_LIGHT_PLANES="1",
                        KUNLUN_MTP_VECTOR_SELECT="1")
    return clean | settings, settings


def build(args):
    if not args.dry_run and os.getenv("K200_GUARDED") != "1":
        raise RuntimeError("Start with ./run -- python -m dense_fast")
    binary = (BIN / "llama-server").resolve(strict=True)
    for path in (BIN / "libggml-kunlun.so", BUILD / "install/lib/libkunlunk200.so",
                 KERNELS / "kunlun-dense-q6-panel.bin", KERNELS / "kunlun-dense-q6-shard-argmax.bin"):
        path.resolve(strict=True)
    reader = deploy()
    check_model(reader, MODEL, False)
    if args.mtp:
        check_model(reader, DRAFT, True)
    cpus = spread_cores(reader, args.cores)
    env, settings = environment(args.cores, args.mtp, args.tuned, args.stock_lib)
    rules, pieces = layout(args.ffn_layers, args.attention_layers, args.mtp)
    used = sum(pieces.values())
    available = [8064, 8064]
    if not args.dry_run:
        cards, visible = probe(binary, env, reader)
        match = [card for card in cards.values() if {p["device"] for p in card} == {"KUNLUN0", "KUNLUN1"}]
        if not match or not {"KUNLUN0", "KUNLUN1"} <= visible:
            raise RuntimeError("PD 0 and 1 must be on the same K200")
        available = [p["total_mib"]-p["used_mib"] for p in match[0]]
    if min(available) < used + 640:
        raise RuntimeError(f"Not enough free HBM for {used:.1f} MiB/PD plus workspace. Reduce --attention-layers")
    threads = str(args.cores)
    mask = hex(sum(1 << cpu for cpu in cpus))
    command = [str(binary), "--model", str(MODEL), "--alias", ALIAS, "--host", HOST, "--port", str(args.port),
               "--ctx-size", str(args.context), "--parallel", "1", "--threads", threads,
               "--threads-batch", threads, "--threads-http", "1", "--poll", "0", "--poll-batch", "0",
               "--cpu-mask", mask, "--cpu-strict", "1", "--cpu-mask-batch", mask, "--cpu-strict-batch", "1",
               "--batch-size", "512", "--ubatch-size", "128", "--device", "KUNLUN0,KUNLUN1",
               "--split-mode", "layer", "--cache-ram", "64", "--load-mode", "mmap", "--lazy-mode", "auto",
               "--gpu-layers", "0", "--fit", "off", "--override-tensor", ",".join(rules), "--no-kv-offload",
               "--backend-sampling", "--samplers", "", "--no-webui", "--cors-origins", "localhost",
               "--no-warmup", "--reasoning", "off", "--jinja"]
    if args.mtp:
        command.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp),
                        "--spec-draft-model", str(DRAFT), "--spec-draft-sampling", "greedy",
                        "--spec-draft-p-min", "0", "--spec-draft-device", "KUNLUN0",
                        "--spec-draft-ngl", "0", "--no-spec-draft-backend-sampling",
                        "--spec-draft-override-tensor", r"^output\.weight$=CPU,^blk\.64\.ffn_(gate|up|down)\.weight$=KUNLUN0"])
    library = OPTIMIZED / "libkunlunk200.so.0"
    if args.stock_lib or not library.is_file():
        library = BUILD / "install/lib/libkunlunk200.so.0"
    info = dict(backend="kunlun-dense-hybrid", model=MODEL.name, draft=DRAFT.name if args.mtp else None,
                planned_library=str(library.resolve(strict=True)),
                cpus=cpus, pds=[0, 1], ffn_layers=args.ffn_layers, attention_layers=args.attention_layers,
                mtp=args.mtp, tuned=args.tuned, context=args.context, kv="host", weights_mib_per_pd=used,
                detail_mib_per_pd=pieces, available_mib=available, hardware_probed=not args.dry_run)
    return info, command, env, settings


def receipts(log):
    head = sum(map(int, re.findall(r"KUNLUN Q6 output PD0: rows=(\d+) chips=2 vocabulary=248320", log)))
    ffn = sum(map(int, re.findall(r"KUNLUN dense fused FFN PD0: calls=(\d+).*?chips=2", log)))
    reductions = sum(map(int, re.findall(r"KUNLUN Q6 shard ARGMAX PD0: rows=(\d+)", log)))
    return dict(q6_rows=head, q6_shard_argmax_rows=reductions, fused_ffn=ffn)


def question(args):
    start = time.monotonic()
    response = api(args.port, "/v1/chat/completions", {
        "model": ALIAS, "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": args.tokens, "cache_prompt": False, "stream": False}, timeout=600)
    answer = response["choices"][0]["message"]["content"]
    if not answer or not answer.strip():
        raise RuntimeError("Empty assistant response")
    return dict(answer=answer.strip(), timings=response.get("timings", {}), usage=response["usage"],
                request_s=time.monotonic()-start)


def run(args, info, command, env):
    check_port(args.port)
    os.sched_setaffinity(0, info["cpus"])
    if args.serve:
        os.execve(command[0], command, env)
    start = time.monotonic()
    runs = []
    if args.interactive:
        print('Qwen3.8 27B와 MTP 로딩 중...',file=sys.stderr,flush=True)
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None and time.monotonic()-start < 300:
                try:
                    if api(args.port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.4)
            else:
                raise RuntimeError(f"Server startup failed, exit code {process.poll()}")
            info["setup_s"] = time.monotonic()-start
            # Read only the child server's mappings to identify the actual packer.
            try:
                mappings = Path(f"/proc/{process.pid}/maps").read_text().splitlines()
                info["loaded_libraries"] = sorted({line.split(None, 5)[5] for line in mappings
                                                   if "/libkunlunk200.so" in line})
            except OSError:
                info["loaded_libraries"] = None
            if [m["id"] for m in api(args.port, "/v1/models")["data"]] != [ALIAS]:
                raise RuntimeError("Unexpected model on this port")
            if args.interactive or args.stream:
                from .interactive import loop
                count=loop(args, HOST, ALIAS)
            else:
                for _ in range(args.repeats):
                    runs.append(question(args))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            output.seek(0)
            log = output.read().decode(errors="replace")
            if process.returncode or args.json or sys.exc_info()[0]:
                sys.stderr.write(log)
    proof = receipts(log)
    if args.interactive or args.stream:
        if process.returncode or proof["q6_rows"]<count:
            raise RuntimeError(f"Expected clean two-chip shutdown, got {proof}, exit {process.returncode}")
        return None
    if process.returncode or proof["q6_rows"] < sum(r["usage"]["completion_tokens"] for r in runs):
        raise RuntimeError(f"Expected a two-chip Q6 computation and clean shutdown: {proof}, exit {process.returncode}")
    rates = [r["timings"]["predicted_per_second"] for r in runs if r["timings"].get("predicted_n", 0)>1]
    return dict(info, runs=runs, answer=runs[-1]["answer"], same_text=len({r["answer"] for r in runs}) == 1,
                median_decode_tps=statistics.median(rates) if rates else None, **proof)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--cores", type=int, choices=range(1, 10), default=9)
    p.add_argument("--port", type=int, default=18467)
    p.add_argument("--ffn-layers", type=int, choices=range(0, 65, 8), default=64)
    p.add_argument("--attention-layers", type=int, choices=range(0, 65, 8), default=64)
    p.add_argument("--mtp", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--tuned", action=argparse.BooleanOptionalAction, default=True, help="두 칩 투영 결합, 직접 회수 및 GDN 최적화 사용")
    p.add_argument("--stock-lib", action="store_true", help="기존 세션의 가중치 패커 라이브러리 사용")
    p.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    p.add_argument("--json", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--interactive", action="store_true", help="Keep weights resident and stream independent replies")
    p.add_argument("--stream", action="store_true", help="Write tokens immediately")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if (args.interactive or args.stream) and (args.serve or args.json or args.repeats!=1):
        p.error("Streaming requires a single terminal session without --json, --serve or --repeats")
    if not (args.dry_run or args.serve or args.interactive or (args.prompt and args.prompt.strip())):
        p.error("Pass a question or --serve")
    if not 512 <= args.context <= 8192 or not 0 < args.tokens < args.context or not 1 <= args.port <= 65535:
        p.error("Use context 512–8192, tokens below context size and a valid port")
    return args


def main(argv=None):
    args = parse(argv)
    info, command, env, settings = build(args)
    if args.dry_run:
        print(json.dumps(dict(info, argv=command, environment=settings), ensure_ascii=False, indent=2))
        return
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    result = run(args, info, command, env)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["answer"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        sys.exit(f"dense_fast: {exc}")
