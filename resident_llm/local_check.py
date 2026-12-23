"""Compare saved resident_llm.local --json device runs with offline HF vectors."""
import argparse
import json
from pathlib import Path

from .local_spec import ARCHITECTURES, read_json, require


REFERENCE = Path(__file__).with_name("local_reference.json")


def references():
    rows = json.loads(REFERENCE.read_text(encoding="utf-8"))
    by_family = {row["family"]:row for row in rows}
    require(len(rows) == len(by_family) and by_family.keys() == ARCHITECTURES.keys(),
            "incomplete or duplicate local reference vectors")
    return by_family


def check(result, vectors):
    family = result["config"]["family"]
    expected = vectors[family]
    devices = tuple(result["devices"])
    require(devices in ((0,),(1,),(0,1),(1,0)), "invalid PD order")
    require(result["backend"] == "kunlun-local-safetensors" and result["hardware_probed"] is True,
            "expected a device run")
    require(result["identical"] is True and result["runs"], "missing or inconsistent runs")
    prompt = len(expected["prompt_ids"])
    selected = len(expected["token_ids"]) + int(expected["eos_id"] is not None)
    replayed = expected.get("replayed_tokens",0)
    require(result["prompt_tokens"] == prompt and result["token_budget"] == expected["tokens"],
            "different prompt length or token budget")
    for i,run in enumerate(result["runs"]):
        require(run["token_ids"] == expected["token_ids"] and run["eos_id"] == expected["eos_id"],
                f"{family} {devices} run {i}: expected {expected['token_ids']}, got {run['token_ids']}")
        require(run["selected_tokens"] == selected and run["prompt_tokens"] == prompt,
                "different run lengths")
        require(type(run.get("replayed_tokens",0)) is int and run.get("replayed_tokens",0)==replayed,
                "different LongRoPE replay length")
    n = len(result["runs"])
    sent, received = (prompt + selected - 1 + replayed)*n, selected*n
    expected_bytes = dict(host_to_card_bytes=4*sent, card_to_host_bytes=8*received,
                          peer_bytes=4*sent*result["config"]["hidden"] if len(devices)==2 else 0,
                          input_ids=sent, selected_ids=received, readbacks=received)
    transfers = result["inference_transfers"]
    require(transfers["host_token_ids_only"] is True and
            all(transfers[k] == v for k,v in expected_bytes.items()), "unexpected device transfers")
    return family, devices, n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--require-pd", type=int, choices=(0,1), action="append",
                   help="Require all families on this single PD. Can be repeated.")
    args = p.parse_args(argv)
    vectors = references()
    seen, runs = set(), 0
    for file in args.files:
        try:
            family, devices, count = check(read_json(file),vectors)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(f"{file}: {exc}")
        seen.add((family,devices))
        runs += count
    for pd in args.require_pd or ():
        missing = [f for f in vectors if (f,(pd,)) not in seen]
        if missing:
            p.error(f"missing PD{pd} runs for {', '.join(missing)}")
    print(json.dumps(dict(checked_runs=runs, family_device_pairs=len(seen),
                          families=sorted({family for family,_ in seen}))))


if __name__ == "__main__":
    main()
