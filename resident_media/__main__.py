"""DreamShaper and AnimateDiff inference using only K200 model operations."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter

from .checkpoint import weight_file


def component_arg(value):
    try:
        return weight_file(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for mode, ext in (("image", ".png"), ("video", ".mp4")):
        s = modes.add_parser(mode)
        s.add_argument("--prompt", required=True)
        s.add_argument("--output", required=True, type=Path)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--next", dest="more", nargs=3, action="append", default=[],
                       metavar=("PROMPT", "SEED", "OUTPUT"),
                       help="Run another request. Packed checkpoints stay resident across requests.")
        s.add_argument("--width", type=int, default=256)
        s.add_argument("--height", type=int, default=256)
        s.add_argument("--offline", action="store_true")
        s.add_argument("--checkpoint", type=component_arg, metavar="FILE",
                       help="Local SD 1.5 LDM safetensors file. Per-component options take precedence.")
        s.add_argument("--lora", action="append", type=component_arg, metavar="FILE", default=[],
                       help="SD 1.x U-Net or CLIP LoRA safetensors. Repeat for more adapters.")
        s.add_argument("--lora-scale", action="append", type=float, default=[], metavar="GAIN",
                       help="LoRA gain, default 1. Supply one for all files or one per file in order.")
        for name, component in (("text", "CLIP text encoder"), ("unet", "2-D U-Net"), ("vae", "VAE")):
            s.add_argument(f"--{name}-weights", type=component_arg, metavar="FILE",
                           help=f"Local FP16/BF16/FP32 {component} safetensors file for the same layout")
        s.add_argument("--device", type=int, help="K200 PD for CLIP and VAE (default 0)")
        s.add_argument("--denoiser-device", type=int, help="Optional second PD, requires peer copy")
        s.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True,
                       help="Pack linear and Conv2D weights on K200 (default on)")
        s.add_argument("--score-mb", type=int, default=32, help="Attention score chunk size in MiB")
        s.add_argument("--head-tiles", action="store_true",
                       help="Tile large U-Net self-attention by heads before rows. May change rounding.")
        s.add_argument("--load-threads", type=int, default=2, help="Host model setup threads")
        if mode == "image":
            s.add_argument("--steps", type=int, default=16)
            s.add_argument("--guidance", type=float, default=7.5)
            s.add_argument("--negative-prompt", default="",
                           help="Replace the empty prompt in classifier-free guidance")
            s.add_argument("--parallel-cfg", action=argparse.BooleanOptionalAction,
                           help="Split CFG across PDs (auto at 320x320+, 12+ steps, guidance>1, no PD flags)")
            s.set_defaults(frames=1, fps=None, parallel_vae=False, parallel_video=False, shared_text=False)
        else:
            s.add_argument("--frames", type=int, default=6)
            s.add_argument("--fps", type=int, default=6)
            s.add_argument("--parallel-vae", action=argparse.BooleanOptionalAction,
                           help="Decode frame pairs on adjacent PDs (default on without PD flags)")
            s.add_argument("--parallel-video", action="store_true",
                           help="Split the video U-Net across two PDs. May change rounding.")
            s.add_argument("--shared-text", action="store_true",
                           help="Share one set of U-Net text keys and values per PD across video frames. May change rounding.")
            s.set_defaults(steps=4, guidance=1., parallel_cfg=False, negative_prompt="")
        s.set_defaults(ext=ext)
    a = p.parse_args(argv)
    if a.lora_scale and (not a.lora or len(a.lora_scale) not in (1, len(a.lora))
                         or not all(math.isfinite(s) for s in a.lora_scale)):
        p.error("Provide one finite --lora-scale for all --lora files or one per file")
    gains = a.lora_scale or [1.]
    a.adapters = list(zip(a.lora, gains*len(a.lora) if len(gains)==1 else gains, strict=True))
    a.jobs = []
    seen = set()
    for prompt, seed, output in [(a.prompt, a.seed, a.output), *a.more]:
        try:
            seed = int(seed)
        except ValueError:
            p.error("Use an integer seed")
        if not -(2**63) <= seed < 2**64:
            p.error("Seed outside the supported torch.Generator range")
        output = Path(output)
        if (not prompt.strip() or output.suffix.lower()!=a.ext or output.exists()
                or output.is_symlink() or output.resolve() in seen):
            p.error(f"Supply a nonempty prompt and a distinct new {a.ext} path for every request")
        seen.add(output.resolve())
        a.jobs.append((prompt, seed, output))
    if any(n < 64 or n%64 for n in (a.width, a.height)):
        p.error("Width and height must be positive multiples of 64")
    if not 1 <= a.steps <= 999 or a.load_threads < 1 or a.score_mb < 1:
        p.error("Use 1–999 steps, positive load threads and positive attention chunk size")
    if not math.isfinite(a.guidance) or a.guidance < 1:
        p.error("Expected finite guidance >= 1")
    if a.negative_prompt and a.guidance <= 1:
        p.error("A negative prompt requires guidance > 1")
    if a.mode == "video" and (not 2 <= a.frames <= 32 or a.fps < 1):
        p.error("Use 2–32 frames and a positive frame rate")
    if a.parallel_cfg is None:
        a.parallel_cfg = (min(a.width, a.height) >= 320 and a.steps >= 12 and a.guidance > 1
                          and a.device is None and a.denoiser_device is None)
    if a.parallel_vae is None:
        a.parallel_vae = a.device is None and a.denoiser_device is None
    if a.device is None:
        a.device = 0
    if a.denoiser_device is None:
        a.denoiser_device = (a.device ^ 1) if a.parallel_cfg or a.parallel_video else a.device
    if a.parallel_cfg and (a.device == a.denoiser_device or a.guidance <= 1):
        p.error("Parallel CFG requires two different PDs and guidance > 1")
    if a.parallel_video and a.device == a.denoiser_device:
        p.error("Parallel video requires two different PDs")
    a.second_vae = (a.device ^ 1) if a.parallel_vae else None
    return a


def interval(current, before):
    """Per-request traffic and work. Memory peaks span the device lifetime."""
    result = current.copy()
    for name in ("calls", "pool_hits", "slice_views", "waits", "uploads", "readbacks",
                 "host_to_card_bytes", "card_to_host_bytes", "peer_bytes"):
        result[name] -= before[name]
    result["ops"] = {name: count-before["ops"].get(name, 0)
                     for name, count in current["ops"].items()
                     if count != before["ops"].get(name, 0)}
    return result


def main(argv=None):
    a = parse_args(argv)
    import numpy as np
    import torch
    from PIL import Image
    from media.__main__ import encode
    from media.models import BASE, BASE_REV, MOTION, MOTION_REV
    from .models import load
    from .pipeline import generate
    from .weights import WeightCache

    torch.set_num_threads(a.load_threads)
    before = perf_counter()
    video = a.mode == "video"
    pipe = load(video, a.offline, text_weights=a.text_weights,
                unet_weights=a.unet_weights, vae_weights=a.vae_weights, checkpoint=a.checkpoint,
                adapters=a.adapters)
    loaded = perf_counter()
    from k200.resident import Device
    with ExitStack() as stack:
        ids = (a.device, a.denoiser_device, a.second_vae)
        devices = {i: stack.enter_context(Device(i)) for i in dict.fromkeys(ids) if i is not None}
        multiple = len(a.jobs)>1
        # Unpacked video weights can exhaust the HBM work buffer budget.
        # Keep the usual stage-by-stage release policy in --no-pack mode.
        cache = stack.enter_context(WeightCache()) if multiple and a.pack else None
        for index, (prompt, seed, output) in enumerate(a.jobs):
            if multiple:
                start = {i: d.snapshot() for i,d in devices.items()}
                hits = cache.hits if cache else 0
            rgb, timings = generate(
                pipe, device=devices[a.device], denoiser=devices[a.denoiser_device],
                prompt=prompt, seed=seed, width=a.width, height=a.height, steps=a.steps,
                frames=a.frames, pack=a.pack, guidance=a.guidance, score_mb=a.score_mb,
                parallel_cfg=a.parallel_cfg, second_vae=devices.get(a.second_vae), cache=cache,
                parallel_video=a.parallel_video, head_tiles=a.head_tiles,
                negative_prompt=a.negative_prompt, shared_text=a.shared_text,
            )
            if cache is not None and index+1 == len(a.jobs):
                cache.close()
            stats = {i: d.snapshot() for i,d in devices.items()}
            if multiple:
                stats = {i: interval(end, start[i]) for i,end in stats.items()}
            if index+1 == len(a.jobs):
                # As in the single-request path, release devices before final encoding.
                stack.close()
            if (sum(s["readbacks"] for s in stats.values()) != a.frames
                    or sum(s["card_to_host_bytes"] for s in stats.values()) != a.width*a.height*3*4*a.frames):
                raise RuntimeError("Expected exactly one RGB float32 readback per frame")
            if any(frame.shape != (a.height,a.width,3) or not np.ptp(frame) for frame in rgb):
                raise RuntimeError("Unexpected output dimensions or empty result")
            encode([Image.fromarray(frame) for frame in rgb], output, a.fps)
            report = dict(mode=a.mode, backend="resident", base=BASE, base_revision=BASE_REV,
                          output=str(output), seed=seed, width=a.width, height=a.height,
                          steps=a.steps, frames=a.frames, guidance=a.guidance, packed=a.pack,
                          device=a.device, denoiser_device=a.denoiser_device, parallel_cfg=a.parallel_cfg,
                          parallel_vae=a.parallel_vae, second_vae_device=a.second_vae,
                          parallel_video=a.parallel_video, head_tiles=a.head_tiles, score_mb=a.score_mb,
                          negative_prompt=bool(a.negative_prompt),
                          load_s=round(loaded-before,3) if index==0 else 0., timings=timings, k200=stats,
                          pixel_std=round(float(np.std(rgb)),3))
            if video:
                report.update(fps=a.fps, motion=MOTION, motion_revision=MOTION_REV, shared_text=a.shared_text,
                              frame_mae=round(float(np.abs(np.diff(np.asarray(rgb,dtype=np.int16),axis=0)).mean()),3))
            report["local_weights"] = [name for name in ("text", "unet", "vae")
                                       if getattr(a, name+"_weights") is not None]
            report["local_checkpoint"] = a.checkpoint is not None
            if a.adapters:
                report["lora"] = pipe.lora_report
            if multiple:
                report.update(request_index=index, weight_stages_reused=cache.hits-hits if cache else 0,
                              memory_peaks="session")
            print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
