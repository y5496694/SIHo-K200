#!/usr/bin/env python3
"""Loopback-only llama.cpp launcher and chat client for the station's KL1 build."""
import argparse
import functools
from http.client import HTTPConnection
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time

K200 = Path(os.getenv("K200_HOME", Path.home() / "k200")).resolve()
PREVIOUS = Path(os.getenv("K200_UNIVERSAL", K200 / "universal")).resolve()
BUILD = PREVIOUS / "final-build"
STATION = Path(os.getenv("K200_STATION", K200 / "station-k200-live")).resolve()
PLUGIN = Path(__file__).resolve().with_name("libsdnn.so")
GPU_BIN = BUILD / "llama-build/bin"
CPU_BIN = K200 / "qwen4-4pd/build-cpu/bin"
SDK = Path(os.getenv("XRE", K200 / "sdk/xpu-4.33.0")).resolve()
XDNN = Path(os.getenv("XDNN", K200 / "sdk/xdnn")).resolve()
NAME = "Qwen4-35B-A3B-Heretic-v3-KO-Gate"
STEM = NAME + "-Q4_K_M"
MODELS = K200 / "qwen4-4pd/models" / ("pbomaster-" + STEM)
MODEL = MODELS / (STEM + ".gguf")
PROJECTOR = MODELS / ("mmproj-" + NAME + "-BF16.gguf")
HOST = "127.0.0.1"
PORT = 18462
MIB = 1 << 20
QUESTION = "대한민국의 수도는 어디인가요? 도시 이름만 한글 두 글자로 답하세요."
BENCH_PROMPT = "한글의 창제 배경과 원리를 쉬운 한국어로 열 문장 이상 자세히 설명하세요."


@functools.cache
def planner():
    # The GGUF reader and per-PD allocator come from the external deployment tools.
    folder = PREVIOUS / "k200-deploy"
    if not (folder / "k200.py").is_file():
        raise FileNotFoundError(f"{folder}/k200.py 없음. K200_UNIVERSAL 경로를 확인하세요.")
    spec = importlib.util.spec_from_file_location("kl1_llama_deploy", folder / "k200.py")
    deploy = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(deploy)
        return deploy
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous


def environment(cpu, cores):
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH") and
           not k.startswith(("LLAMA_ARG_", "GGML_", "KUNLUN_"))}
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(cores)
    env["HF_HUB_OFFLINE"] = "1"
    if cpu:
        env["LD_LIBRARY_PATH"] = str(CPU_BIN)
    else:
        libs = (GPU_BIN, BUILD / "install/lib", SDK / "lib64", XDNN / "so")
        env.update(LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
                   GGML_BACKEND_PATH=str(GPU_BIN / "libggml-kunlun.so"),
                   KUNLUN_KERNEL_DIR=str(BUILD / "install/lib/kunlunk200/kernels"))
    return env


def probe(binary, env, deploy):
    def read(args):
        output = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=15)
        if output.returncode:
            raise RuntimeError(output.stdout[-2000:])
        return output.stdout

    cards = deploy.inventory(read([SDK / "bin/xpu_smi", "-m"]))
    visible = set(re.findall(r"^\s*(KUNLUN\d+):", read([binary, "--list-devices"]), re.M))
    return cards, visible


def offline_inventory(n):
    # For --dry-run only. None of these capacities are substituted at runtime.
    cards = {f"assumed-{card}": [
        dict(device=f"KUNLUN{2*card+i}", board_chip=i, used_mib=0, total_mib=8064)
        for i in range(2)] for card in range(n)}
    return cards, {chip["device"] for pair in cards.values() for chip in pair}


def spread_cores(deploy, count):
    allowed = os.sched_getaffinity(0)
    physical = []
    for cpu in sorted(allowed):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if cpu == min(deploy.cpu_list(path.read_text()) & allowed):
            physical.append(cpu)
    if count > len(physical):
        raise ValueError(f"물리 코어 {len(physical)}개만 사용할 수 있습니다.")
    return [physical[i * len(physical) // count] for i in range(count)]


def build(args):
    if not args.cpu and not args.dry_run and os.getenv("K200_GUARDED") != "1":
        raise RuntimeError("K200은 ./run -- python3 llm/qwen.py 명령으로 실행하세요.")
    sdnn = args.sdnn or (not args.cpu and not args.ggml and not args.panel and
                         args.cards == 1 and args.model == MODEL)
    if args.cores is None:
        args.cores = 9 if sdnn else 4
    if args.pin is None:
        args.pin = sdnn
    if sdnn and (args.cpu or args.panel or args.ggml or args.cards != 1 or args.model != MODEL):
        raise ValueError("--sdnn은 K200 한 장과 기본 Heretic 파일에서 지원합니다.")
    if args.cpu and (args.panel or args.cards != 1):
        raise ValueError("--cpu와 K200 배치 옵션을 함께 사용할 수 없습니다.")
    if args.vision and args.model != MODEL:
        raise ValueError("--vision은 기본 Heretic 모델의 전용 프로젝터를 사용합니다.")
    if args.model == MODEL and MODEL.stat().st_size != 36_078_192_352:
        raise ValueError(f"기본 모델 크기 오류: {MODEL}")
    if args.vision and PROJECTOR.stat().st_size != 902_822_432:
        raise ValueError(f"프로젝터 크기 오류: {PROJECTOR}")
    deploy = planner()
    env = environment(args.cpu or sdnn, args.cores)
    server = ((CPU_BIN if args.cpu or sdnn else GPU_BIN) / "llama-server").resolve(strict=True)
    alias = args.model.stem + ("-cpu" if args.cpu else "-k200-sdnn" if sdnn else "-k200")
    if not 1 <= args.port <= 65535 or not 256 <= args.context <= 1048576:
        raise ValueError("포트 또는 문맥 길이가 범위를 벗어났습니다.")
    common = ["--model", str(args.model.resolve(strict=True)), "--host", HOST, "--port", str(args.port)]
    summary = {"model": str(args.model), "alias": alias, "context": args.context,
               "port": args.port, "hardware_probed": False, "backend": "cpu" if args.cpu else "kunlun"}
    if args.cpu or sdnn:
        cores = deploy.physical_cores(args.cores)
        deploy.model_files(args.model)
        command = [str(server), *common, "--ctx-size", str(args.context), "--batch-size", "128",
                   "--ubatch-size", "128", "--cache-ram", "512",
                   "--parallel", "1", "--threads", str(len(cores)),
                   "--threads-batch", str(len(cores)), "--threads-http", "1", "--poll", "0",
                   "--poll-batch", "0", "--device", "none", "--gpu-layers", "0", "--fit", "off",
                   "--no-kv-offload", "--no-op-offload"]
        if sdnn:
            if not PLUGIN.is_file():
                raise FileNotFoundError("llm/build-sdnn으로 SDNN 플러그인을 먼저 빌드하세요.")
            if not args.dry_run:
                smi = subprocess.check_output([SDK / "bin/xpu_smi", "-m"], text=True, timeout=8,
                                              env=environment(False, args.cores))
                cards = deploy.inventory(smi)
                if len(cards) != 1:
                    raise RuntimeError("단일 카드 SDNN 구성은 K200 한 장이 필요합니다.")
                _, chips = deploy.gpu_selection(cards, None, 1, {"KUNLUN0", "KUNLUN1"})
                if any(c["total_mib"] - c["used_mib"] < 1344 for c in chips):
                    raise RuntimeError("SDNN에 필요한 HBM 여유 공간이 부족합니다.")
            libs = (STATION / "lib", CPU_BIN, SDK / "lib64", XDNN / "so")
            env.update(LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
                       LD_PRELOAD=str(PLUGIN), K200_SDNN_MODEL=str(MODEL))
            summary.update(backend="kunlun-sdnn", strategy="q6-k-output", pd=["KUNLUN0","KUNLUN1"],
                           hardware_probed=not args.dry_run, planned_weight_mib={"KUNLUN0":303.125,
                                                                              "KUNLUN1":303.125})
    else:
        deploy.k200_policy.checked_server(server, args.cards)
        options = ["launch", "--server", str(server), *common, "--cards", str(args.cards),
                   "--context", str(args.context), "--cache-mib", "512", "--batch", "128", "--ubatch", "128",
                   "--cores", str(args.cores), "--auto-profile", "--margin-mib", "1024"]
        if args.model == MODEL:
            options += ["--qsa-short"]
        if args.panel:
            options += ["--moe-panel-dir", str(BUILD / "moe-panel")]
        launch = deploy.parser().parse_args(options)
        launch.placement = "fit"
        if args.dry_run:
            cards, visible = offline_inventory(args.cards)
            summary["assumed_free_mib_per_pd"] = 8064
        else:
            cards, visible = probe(server, env, deploy)
            summary["hardware_probed"] = True
        result = deploy.plan(launch, cards, visible)
        cores, command = result["cpus"], result["argv"]
        policy = result["policy"]
        env.update(result["environment"])
        devices = policy["devices"]
        if policy["kind"] == "moe":
            allocated = {dev: policy["matrix_bytes"].get(dev, 0) + policy["expert_bytes"].get(dev, 0)
                         for dev in devices}
            if any(not 0 < allocated[dev] <= budget*MIB
                   for dev, budget in zip(devices, policy["budget_mib"])):
                raise RuntimeError("모든 PD에 여유 공간을 남기는 분할에 실패했습니다.")
            summary.update(planned_weight_mib={k: round(v/MIB, 2) for k, v in allocated.items()},
                           host_expert_layers=len(policy["expert_layers_host"]),
                           matrices=sum(len(ops) for d in policy["gpu_matrices"].values()
                                        for ops in d.values()))
        summary.update(strategy=policy["strategy"], pd=devices, budget_mib=policy["budget_mib"],
                       warnings=result["warnings"])
    # For one question, avoid the CPU repack pass over the entire GGUF.
    # For a persistent server its decode benefit amortizes over many requests.
    if args.repack is False or (args.repack is None and args.command == "chat" and sdnn):
        command.append("--no-repack")
    if args.vision:
        command.extend(["--mmproj", str(PROJECTOR), "--no-mmproj-offload"])
        ffmpeg = Path(os.getenv("K200_FFMPEG_DIR", "/usr/bin")).resolve()
        if (ffmpeg / "ffmpeg").is_file():
            env["LLAMA_ARG_VIDEO_FFMPEG_DIR"] = str(ffmpeg)
    if args.pin:
        cores = spread_cores(deploy, args.cores)
        mask = hex(sum(1 << cpu for cpu in cores))
        command.extend(["--cpu-mask", mask, "--cpu-strict", "1", "--cpu-mask-batch", mask,
                        "--cpu-strict-batch", "1"])
    command[command.index("--poll") + 1] = str(args.poll)
    if args.mtp_depth:
        if args.model != MODEL:
            raise ValueError("--mtp는 기본 Heretic 모델 전용입니다.")
        command.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_depth),
                        "--spec-draft-n-min", "1"])
    command.extend(["--alias", alias, "--jinja", "--reasoning", "off", "--no-webui", "--no-warmup",
                    "--cors-origins", "localhost"])
    if args.model == MODEL:
        command.extend(["--flash-attn", "on"])
    summary.update(cpus=cores, argv=command)
    return summary, env


def api(port, route, payload=None, timeout=120):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        data = json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if data else "GET", route, data, {"Content-Type": "application/json"})
        reply = conn.getresponse()
        body = reply.read()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}: {body[:512].decode(errors='replace')}")
        return json.loads(body)
    finally:
        conn.close()


def ask(port, prompt, tokens, expected=None):
    models = [item["id"] for item in api(port, "/v1/models")["data"]]
    if len(models) != 1 or (expected is not None and models != [expected]):
        raise RuntimeError(f"모델 확인 실패: {models}")
    start = time.monotonic()
    response = api(port, "/v1/chat/completions", {
        "model": models[0], "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": tokens, "stream": False})
    answer = response["choices"][0]["message"]["content"]
    if not answer or not answer.strip():
        raise RuntimeError("빈 답변입니다.")
    return {"model": models[0], "answer": answer.strip(), "usage": response.get("usage"),
            "request_s": round(time.monotonic()-start, 4),
            "timings": response.get("timings")}


def dispatch(log):
    # Count compute lines emitted after matmuls, never device discovery or weight uploads.
    return sorted(set(re.findall(
        r"KUNLUN (?:affine Q4_K|common dispatch|Q6 SDNN dispatch|wide Q4) PD(\d+):", log)))


def check_port(port):
    # A previous smoke test may have closed the last HTTP connection only
    # moments ago. Match llama-server's SO_REUSEADDR, never SO_REUSEPORT.
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind((HOST, port))
        check.listen(1)


def one_shot(summary, env, args):
    check_port(args.port)
    chat = args.command == "chat"
    runs = []
    with tempfile.TemporaryFile(mode="w+b") as output:
        process = subprocess.Popen(summary["argv"], env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 240
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if api(args.port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass  # 503 while loading weights
                time.sleep(0.5)
            else:
                raise RuntimeError(f"서버를 준비하지 못했습니다. 종료 코드 {process.poll()}")
            result = ask(args.port, args.prompt if chat else QUESTION, args.tokens if chat else 12,
                         summary["alias"])
            if not chat and "서울" not in result["answer"]:
                raise RuntimeError(f"기준 질문에 대한 응답을 확인하세요. {result['answer']}")
            if not chat and args.bench_tokens:
                runs = [ask(args.port, BENCH_PROMPT, args.bench_tokens, summary["alias"])
                        for _ in range(args.repeats)]
                result["benchmark"] = runs[0]
                if len(runs) > 1:
                    result.update(benchmark_runs=runs,
                                  same_text=len({r["answer"] for r in runs}) == 1,
                                  median_decode_tps=statistics.median(
                                      r["timings"]["predicted_per_second"] for r in runs))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            output.seek(0)
            log = output.read().decode(errors="replace")
            if not chat or process.returncode != 0 or sys.exc_info()[0]:
                sys.stderr.write(log)
        expected = sorted(dev.removeprefix("KUNLUN") for dev in summary.get("pd", []))
        observed = dispatch(log)
        if observed != expected or process.returncode != 0:
            raise RuntimeError(f"연산 확인 실패. 예상 PD {expected}, 실제 {observed}, 코드 {process.returncode}")
        if summary["backend"] == "kunlun-sdnn":
            # MTP can run a projection during startup. Require evidence beyond initialization.
            columns = sum(map(int, re.findall(r"KUNLUN SDNN full vocabulary columns=(\d+) rows=248320", log)))
            generated = result["usage"]["completion_tokens"]
            generated += sum(r["usage"]["completion_tokens"] for r in runs)
            if columns < generated:
                raise RuntimeError(f"SDNN 출력층 실행 수 부족. 계산 {columns}, 생성 {generated}")
            result["sdnn_columns"] = columns
        return dict(result, backend=summary["backend"], dispatch_pd=observed)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for mode in ("serve", "smoke", "ask", "chat"):
        q = sub.add_parser(mode)
        q.add_argument("--port", type=int, default=PORT)
        if mode in ("ask", "chat"):
            q.add_argument("prompt")
            q.add_argument("--tokens", type=int, default=256)
            q.add_argument("--json", action="store_true")
        if mode == "ask":
            continue
        q.add_argument("--model", type=Path, default=MODEL, help="첫 GGUF 분할 파일")
        backend = q.add_mutually_exclusive_group()
        backend.add_argument("--cpu", action="store_true", help="명시적 CPU 전용 모드")
        backend.add_argument("--sdnn", action="store_true", help="기본 Heretic 모델용 한 장의 K200에서 Q6_K 출력층 분할")
        backend.add_argument("--ggml", action="store_true", help="일반 GGML-Kunlun 텐서 배치 사용")
        mtp = q.add_mutually_exclusive_group()
        mtp.add_argument("--mtp", dest="mtp_depth", action="store_const", const=1,
                         help="Heretic의 내장 MTP 초안 토큰 1개")
        mtp.add_argument("--mtp-depth", type=int, choices=(0, 1, 2))
        q.add_argument("--pin", action=argparse.BooleanOptionalAction,
                       help="작업 스레드를 각기 다른 물리 코어에 고정 (SDNN 기본값)")
        q.add_argument("--poll", type=int, choices=range(101), default=0, metavar="0..100")
        q.add_argument("--cards", type=int, choices=(1, 2), default=1)
        q.add_argument("--cores", type=int, choices=range(1, 10), help="SDNN 기본 9코어, 그 외 4코어")
        q.add_argument("--context", type=int, default=1024 if mode == "smoke" else 8192)
        q.add_argument("--dry-run", action="store_true", help="장치 접근 없이 배치와 명령 확인")
        q.add_argument("--vision", action="store_true", help="기본 모델의 BF16 입력 프로젝터")
        q.add_argument("--repack", action=argparse.BooleanOptionalAction,
                       help="시작 시 CPU 가중치 재배열. 단발 SDNN chat은 기본적으로 생략")
        q.add_argument("--panel", action="store_true", help="실험용 KL1 전문가 커널")
        if mode == "smoke":
            q.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
            q.add_argument("--bench-tokens", type=int, choices=(16, 32, 64, 128, 192),
                           help="정답 확인 뒤 한국어 서술형 추가 측정")
    return p


def main():
    args = parser().parse_args()
    if args.command in ("ask", "chat") and (args.tokens <= 0 or not args.prompt.strip()):
        raise ValueError("질문과 양수인 --tokens가 필요합니다.")
    if args.command == "ask":
        result = ask(args.port, args.prompt, args.tokens)
        print(json.dumps(result, ensure_ascii=False) if args.json else result["answer"])
        return
    if args.command == "smoke" and not args.bench_tokens and args.repeats > 1:
        raise ValueError("--repeats에는 --bench-tokens가 필요합니다.")
    info, env = build(args)
    if args.dry_run:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return
    if args.command != "chat":
        print(json.dumps(info, ensure_ascii=False), file=sys.stderr, flush=True)
    os.sched_setaffinity(0, info["cpus"])
    if args.command == "serve":
        os.execve(info["argv"][0], info["argv"], env)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    result = one_shot(info, env, args)
    print(result["answer"] if args.command == "chat" and not args.json else
          json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        sys.exit(f"qwen: {exc}")
