"""Compare resident image or video receipts and decoded RGB, without opening a device.

Supply single-request JSON reports from runs with the same prompt. Paths in
the reports are resolved from the current working directory, as at generation.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import log10
from pathlib import Path

import numpy as np


def decode(report):
    path = Path(report["output"])
    size = report["width"], report["height"]
    if report["mode"] == "image":
        from PIL import Image
        with Image.open(path) as img:
            if img.mode != "RGB" or img.size != size:
                raise ValueError(f"Unexpected RGB image at {path}")
            yield img.tobytes()
    elif report["mode"] == "video":
        import imageio_ffmpeg as ff
        stream = ff.read_frames(str(path), pix_fmt="rgb24", input_params=["-threads", "1"])
        try:
            meta = next(stream)
            if meta["size"] != size or meta["fps"] != report["fps"]:
                raise ValueError(f"Unexpected video geometry at {path}")
            yield from stream
        finally:
            stream.close()
    else:
        raise ValueError("Expected an image or video report")


def check(report):
    t = report["timings"]
    devices = report["k200"].values()
    if (report["backend"] != "resident" or not devices or t["loop_calls"] <= 0
            or t["loop_uploads"] or t["loop_readbacks"]
            or any(s["device_failed"] for s in devices)
            or sum(s["readbacks"] for s in devices) != report["frames"]
            or sum(s["card_to_host_bytes"] for s in devices)
            != 12 * report["frames"] * report["width"] * report["height"]):
        raise ValueError("Unexpected device traffic or execution failure")
    if report.get("parallel_video") and (
            len(devices) != 2 or t["loop_peer_bytes"] <= 0
            or any(s["ops"].get("bmm", 0) == 0 for s in devices)):
        raise ValueError("Expected attention on both devices with direct transfers")
    if report.get("shared_text") and (report["mode"] != "video" or "loop_text_kv_bytes" not in t):
        raise ValueError("Expected video text cache counters with --shared-text")
    if "loop_text_kv_bytes" in t and t["loop_text_kv_bytes"] <= 0:
        raise ValueError("Expected a positive text cache size")


def text_copies(report):
    """Include the extra local frame of an odd clip in parallel video mode."""
    if report["mode"] == "image":
        return 2 if report.get("guidance", 7.5) > 1 else 1
    shards = 2 if report.get("parallel_video") else 1
    local = (report["frames"] + shards - 1) // shards
    return shards if report.get("shared_text") else local*shards


def compare(base, candidate):
    for item in (base, candidate):
        check(item)
    for name in ("mode", "base", "base_revision", "motion", "motion_revision",
                 "seed", "width", "height", "frames", "fps", "steps", "guidance", "packed"):
        if base.get(name) != candidate.get(name):
            raise ValueError(f"Different {name} settings")
    if bool(base.get("negative_prompt")) != bool(candidate.get("negative_prompt")):
        raise ValueError("Negative prompt settings differ")
    total = mismatch = l1 = l2 = largest = 0
    frame_mae = []
    distinct = set()
    for a, b in zip(decode(base), decode(candidate), strict=True):
        if len(a) != len(b) or len(b) != 3 * candidate["width"] * candidate["height"]:
            raise ValueError("Unexpected decoded frame length")
        diff = np.abs(np.frombuffer(a, np.uint8).astype(np.int16) - np.frombuffer(b, np.uint8))
        total += len(b)
        mismatch += int(np.count_nonzero(diff))
        absolute = int(diff.sum())
        l1 += absolute
        l2 += int(np.square(diff, dtype=np.int32).sum())
        largest = max(largest, int(diff.max()))
        frame_mae.append(absolute / len(b))
        distinct.add(sha256(b).digest())
    if len(frame_mae) != candidate["frames"] or total == 0:
        raise ValueError("Unexpected number of decoded frames")
    old, new = base["timings"], candidate["timings"]
    result = dict(output=candidate["output"], frames=len(frame_mae), distinct_frames=len(distinct),
                  rgb_values=total, differing_rgb_values=mismatch, max_abs=largest,
                  mean_abs=l1 / total, frame_mae=frame_mae,
                  psnr_db=10 * log10(255**2 * total / l2) if l2 else None,
                  total_s=new["total_s"], total_ratio=old["total_s"] / new["total_s"],
                  denoising_s=new["denoising_s"],
                  denoising_ratio=old["denoising_s"] / new["denoising_s"])
    if "loop_text_kv_bytes" in old and "loop_text_kv_bytes" in new:
        initial, final = old["loop_text_kv_bytes"], new["loop_text_kv_bytes"]
        if initial * text_copies(candidate) != final * text_copies(base):
            raise ValueError("Text cache size does not match the number of prompt copies")
        result.update(text_kv_bytes=final, text_kv_ratio=initial / final)
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidates", type=Path, nargs="+")
    args = cli.parse_args()
    base = json.loads(args.baseline.read_text())
    for path in args.candidates:
        result = compare(base, json.loads(path.read_text()))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
