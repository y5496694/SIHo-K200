"""Check the published SIHo K200 archive or look up a run. No hardware required."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def rows(pattern):
    for path in sorted(DATA.glob(pattern)):
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def verify_files():
    files = {p.name: p for p in DATA.iterdir() if p.suffix in (".csv", ".json")}
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        path = files.pop(name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
        if path.suffix == ".json":
            json.loads(path.read_bytes())
    check(not files, f"Missing hashes for {list(files)}")


def verify_samples(runs):
    counts, offsets = Counter(), {}
    maxima = defaultdict(dict)
    fields = {"cpu_c": "cpu_peak_c"}
    for pd in ("pd0_", "pd1_"):
        fields[pd + "used_mib"] = pd + "peak_mib"
        for sensor in ("die", "hbm"):
            fields[pd + sensor + "_c"] = pd + sensor + "_peak_c"
    for row in rows("sensors-*.csv"):
        rid, offset = row["run_id"], int(row["offset_ms"])
        check(rid in runs and offset >= offsets.get(rid, 0), rid)
        check(counts[rid] or offset == 0, rid)
        offsets[rid] = offset
        counts[rid] += 1
        peak = maxima[rid]
        for key, target in fields.items():
            if row[key]:
                peak[target] = max(float(row[key]), peak.get(target, -math.inf))
    for rid, run in runs.items():
        check(counts[rid] == int(run["observations"]), f"{rid} sample count")
        for key in fields.values():
            expected = float(run[key]) if run[key] else None
            check(maxima[rid].get(key) == expected, f"{rid} {key}")
    print(f"{sum(counts.values()):,} observations across {len(offsets)} runs")


def verify_requests(runs):
    requests = defaultdict(list)
    for pattern in ("requests-*.csv", "hybrid.csv", "media.csv"):
        seen = set()
        for row in rows(pattern):
            rid = row["run_id"]
            check(rid in runs and runs[rid]["experiment"] == row["experiment"], rid)
            key = (rid, row["row"], row.get("group"), row.get("trial"))
            check(key not in seen, f"{pattern} repeated key {key}")
            seen.add(key)
            if pattern.startswith("requests"):
                requests[row["experiment"]].append(row)
        print(f"{pattern}  {len(seen):,} rows")
    return requests


def near(actual, expected, label):
    check(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
          f"{label} measured {actual}, expected {expected}")


def decode(batch):
    return sum(int(r["output_tokens"]) - 1 for r in batch) / sum(
        float(r["post_first_s"]) for r in batch
    )


def verify_models(requests, summary):
    for case in ("eval", "full", "fast"):
        trials = [requests[f"pm-{case}{i}"] for i in range(1, 4)]
        reference = summary["deployed"][case]
        for batch, expected in zip(trials, reference["trials"]):
            check(len(batch) == expected["requests"], case)
            near(decode(batch), expected["post_first_tps"], case)
        tps = median(map(decode, trials))
        prefill = median(float(batch[0]["prefill_s"]) for batch in trials)
        near(tps, reference["median"]["post_first_tps"], case)
        near(prefill, reference["median"]["first_s"], case)
        print(f"27B {case}  {tps:.4f} tokens/s, first prefill {prefill:.4f} s")
    for tag, key in (("pm-rdoc16", "first"), ("pm-ropen16", "again")):
        row = requests[tag][0]
        target = summary["sixteen_k"][key]
        near(float(row["elapsed_s"]), target["elapsed_s"], tag)
        near(int(row["prompt_tokens"]), target["prompt"], tag)
        if key == "again":
            near(int(row["cached_tokens"]), target["reused"], tag)
        print(f"{tag}  {float(row['elapsed_s']):.3f} s")
    for tag, key in (("pm-control35", "before"), ("pm-installed35", "after")):
        rate = decode(requests[tag][:1])
        near(rate, summary["installed"][key]["post_first_tps"], tag)
        print(f"35B {tag}  {rate:.4f} tokens/s")


def verify_kernels(summary):
    gate = list(rows("gate.csv"))
    check(len(gate) == summary["gate"]["cases"], "Gate case count")
    for key in ("elements", "comp_diffs", "exact_diffs", "fast_diffs"):
        check(sum(int(r[key]) for r in gate) == summary["gate"][key], key)
    samples = defaultdict(list)
    for row in rows("hc.csv"):
        samples[row["source"], row["quant"], row["method"]].append(float(row["us_per_matrix"]))
    for (source, quant, method), values in samples.items():
        check(len(values) == (21 if source == "real" else 11), method)
        if source == "real":
            near(median(values), summary["qwen4"]["hc_avx2_us"][quant][method], method)
    print(f"Gate  {len(gate)} cases, HC  {sum(map(len, samples.values()))} samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run", help="Exact run ID or experiment name")
    options.add_argument("--errors", action="store_true", help="List nonzero exits")
    args = parser.parse_args()
    records = list(rows("runs.csv"))
    runs = {r["run_id"]: r for r in records}
    check(len(runs) == len(records) == 939, "run count or duplicate ID")
    if args.errors:
        for r in records:
            if r["exit_code"] != "0":
                print(r["run_id"], r["exit_code"], r["experiment"] or "-", r["guard_event"])
        return
    if args.run is not None:
        selected = [r for r in records if args.run and args.run in (r["run_id"], r["experiment"])]
        if not selected:
            parser.error(f"Unknown run {args.run!r}")
        for run in selected:
            print(json.dumps(run, indent=2))
            for pattern in ("requests-*.csv", "hybrid.csv", "media.csv"):
                for row in rows(pattern):
                    if row["run_id"] == run["run_id"]:
                        print(json.dumps({k: v for k, v in row.items() if v}))
        return
    verify_files()
    verify_samples(runs)
    summary = json.loads((DATA / "pm-summary.json").read_bytes())
    verify_models(verify_requests(runs), summary)
    verify_kernels(summary)
    print(f"OK  {len(runs)} runs, including {sum(r['exit_code'] != '0' for r in records)} nonzero exits")


if __name__ == "__main__":
    main()
