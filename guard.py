"""Run one foreground workload while checking Kunlun KL1 and CPU telemetry."""
import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

K = Path(os.environ.get("K200_HOME", Path.home() / "k200"))
PCI = Path("/sys/bus/pci/devices")
XPU = Path("/proc/xpu")
LOGS = Path(__file__).resolve().parent / "guard-logs"
THERMAL_PD, THERMAL_CPU = 72, 75
BDF = re.compile(r"(?:[0-9a-f]{4}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", re.I)


def read(file):
    return file.read_text().strip()


def tasks_issued(dev):
    # KL1 exposes all eight hardware queues; SMI polls do not submit kernels.
    rows = re.findall(r"^tq(\d+)\s+:\s+(\w+) / \d+ / \d+ / (\d+) /", read(dev / "tqinfo"), re.M)
    if [(int(i), state) for i, state, _ in rows] != [(i, "NORMAL") for i in range(8)]:
        raise RuntimeError(f"{dev}: queue error or unreadable task counters")
    return sum(int(n) for _, _, n in rows)


def telemetry():
    if not (XPU / "version").is_file():
        raise RuntimeError("kunlun driver unavailable (/proc/xpu/version missing)")
    smi = subprocess.run([str(Path(os.environ["XRE"]) / "bin/xpu_smi"), "-m"],
                         check=True, timeout=4, capture_output=True, text=True)
    pds, cards = {}, {}
    for line in smi.stdout.splitlines():
        f = line.split()
        if not f or not BDF.fullmatch(f[0]):
            continue
        if len(f) < 23 or f[21].upper() != "K200":
            raise RuntimeError("unexpected device or malformed xpu_smi row")
        bdf = (f[0] if len(f[0]) == 12 else "0000:" + f[0]).lower()
        idx = int(f[2])
        if idx in pds:
            raise RuntimeError(f"duplicate PD {idx}")
        dev = XPU / f"dev{idx}"
        pds[idx] = dict(pci=bdf, slot=int(f[22]), die_c=float(f[4]), hbm_c=float(f[6]),
                        used_mib=float(f[17]), total_mib=float(f[18]),
                        state=read(dev / "state"), resets=int(read(dev / "reset_count")),
                        tasks_issued=tasks_issued(dev))
        if bdf not in cards:
            pci = PCI / bdf
            root = pci.resolve(strict=True).parent
            if (pci / "driver").resolve(strict=True).name != "kunlun":
                raise RuntimeError(f"{bdf} is not bound to kunlun")
            aer = {name: int(read(root / ("aer_rootport_total_err_" + name)))
                   for name in ("cor", "nonfatal", "fatal")}
            cards[bdf] = dict(root=root.name, aer=aer, width=int(read(pci / "current_link_width")),
                              speed=read(pci / "current_link_speed"))
    if set(pds) != {int(d.name[3:]) for d in XPU.glob("dev[0-9]*")}:
        raise RuntimeError("incomplete xpu_smi device list")
    cpus = [int(read(t)) / 1000 for hw in Path("/sys/class/hwmon").glob("hwmon*")
            if read(hw / "name") == "coretemp" for t in hw.glob("temp*_input")]
    return dict(driver=read(XPU / "version"), cpu_c=max(cpus, default=None), cards=cards, pds=pds)


def check(s, baseline=None):
    if not s["cards"]:
        raise RuntimeError("no K200 in xpu_smi output")
    for bdf, card in s["cards"].items():
        slots = sorted(p["slot"] for p in s["pds"].values() if p["pci"] == bdf)
        if slots != [0, 1] or card["width"] < 1 or not card["speed"].startswith(tuple("123456789")):
            raise RuntimeError(f"{bdf}: missing PD or invalid link")
    for i, p in s["pds"].items():
        if p["state"] != "RUNNING":
            raise RuntimeError(f"PD {i}: {p['state']}")
        if not all(0 < p[k] < THERMAL_PD for k in ("die_c", "hbm_c")):
            raise RuntimeError(f"PD {i} exceeds thermal limit or invalid sensor: {p['die_c']}/{p['hbm_c']} C")
        if not 0 <= p["used_mib"] <= p["total_mib"] or not 0 < p["total_mib"] <= 8192:
            raise RuntimeError(f"PD {i}: invalid memory telemetry")
    if s["cpu_c"] is None or not 0 < s["cpu_c"] < THERMAL_CPU:
        raise RuntimeError(f"CPU at thermal limit or invalid sensor: {s['cpu_c']} C")
    if baseline:
        if s["cards"] != baseline["cards"]:
            raise RuntimeError("PCIe topology, link or AER counters changed")
        def device_ids(data):
            return {i: (p["pci"], p["slot"], p["resets"]) for i, p in data["pds"].items()}
        if device_ids(s) != device_ids(baseline) or s["driver"] != baseline["driver"]:
            raise RuntimeError("K200 device, driver or reset count changed")


@contextlib.contextmanager
def lock():
    q = K / "qwen4-4pd"
    experiments = q / "experiments/sdnn-codex-v1"
    with contextlib.ExitStack() as stack:
        for path in (experiments / "goal-supervisor.lock", experiments / "owner.lock",
                     q / "temporary-module.lock", K / "workload.lock"):
            if not path.exists() and path != K / "workload.lock":
                continue
            stream = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"K200 busy ({path})") from None
        yield


def stop(proc):
    # Include workers left in the foreground command's process group.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        until = time.monotonic() + 2
        while time.monotonic() < until:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=3)


def supervise(cmd, seconds, log):
    requested = None

    def request_stop(signum, frame):
        nonlocal requested
        requested = signum

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, request_stop)

    def sample(stage, baseline=None):
        data = telemetry()
        log(stage, **data)
        check(data, baseline)
        return data

    baseline = sample("before")
    if requested:
        return 128 + requested
    import resource
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    allowed = sorted(os.sched_getaffinity(0))
    proc = subprocess.Popen(cmd, start_new_session=True, env=dict(os.environ, K200_GUARDED="1"))
    try:
        deadline = time.monotonic() + seconds if seconds else math.inf
        while True:
            if requested:
                code = 128 + requested
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"K200 command timed out after {seconds:g}s")
            try:
                code = proc.wait(timeout=min(1.0, remaining))
                break
            except subprocess.TimeoutExpired:
                sample("sample", baseline)
    finally:
        stop(proc)
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    log("host", inherited_cpus=allowed, elapsed_s=time.monotonic()-started,
        user_s=used.ru_utime-usage.ru_utime, system_s=used.ru_stime-usage.ru_stime)
    final = sample("after", baseline)
    log("work", tasks_issued={i: p["tasks_issued"] - baseline["pds"][i]["tasks_issued"]
                              for i, p in final["pds"].items()})
    return code if code >= 0 else 128 - code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="print live JSON status and exit")
    parser.add_argument("--timeout", "--seconds", type=float, default=0,
                        help="wall time limit in seconds (default: no deadline)")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command [arg ...]")
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.status == bool(cmd) or args.timeout < 0 or not math.isfinite(args.timeout):
        parser.error("use ./run --status or ./run [--timeout seconds] -- command [arg ...]")
    if args.status:
        status = {}
        try:
            status = telemetry()
            check(status)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, KeyError) as err:
            status["error"] = str(err)
        print(json.dumps(status, indent=2))
        return int("error" in status)

    LOGS.mkdir(mode=0o700, exist_ok=True)
    path = LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
    print(f"K200 telemetry: {path}", file=sys.stderr, flush=True)
    with path.open("x", buffering=1) as out:
        def log(stage, **fields):
            print(json.dumps(dict(at=time.time(), stage=stage, **fields)), file=out)
        try:
            with lock():
                code = supervise(cmd, args.timeout, log)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, KeyError) as err:
            code = 124 if isinstance(err, TimeoutError) else 125
            log("error", message=str(err))
            print(f"K200 guard: {err}", file=sys.stderr)
        log("exit", code=code)
        return code


if __name__ == "__main__":
    sys.exit(main())
