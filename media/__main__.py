import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from .models import BASE, BASE_REV, MOTION, MOTION_REV


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Local diffusion inference")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, ext in [("image", ".png"), ("video", ".mp4")]:
        p = modes.add_parser(mode)
        p.add_argument("--prompt", required=True, help="English text recommended")
        p.add_argument("--output", type=Path, required=True, help=f"New {ext} file")
        p.add_argument("--device", choices=["k200", "cpu"], default="k200",
                       help="k200 requires at least one successful device operation")
        p.add_argument("--offline", action="store_true", help="Use only cached files")
        p.add_argument("--base-dir", type=Path, help="Trusted local SD 1.5 Diffusers directory")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--width", type=int, default=384)
        p.add_argument("--height", type=int, default=384)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--min-macs", type=int, help="Override K200 operation size threshold")
        p.add_argument("--cache-mb", type=int, help="Override K200 weights cache budget")
        if mode == "video":
            p.add_argument("--frames", type=int, default=8)
            p.add_argument("--fps", type=int, default=8)
            p.set_defaults(steps=4)
        else:
            p.add_argument("--steps", type=int, default=20)
            p.set_defaults(frames=1, fps=None)
        p.set_defaults(ext=ext)
    a = parser.parse_args(argv)
    if a.output.suffix.lower() != a.ext:
        parser.error(f"--output must end in {a.ext}")
    if a.output.exists():
        parser.error(f"File exists, choose a new path for --output ({a.output})")
    if not a.prompt.strip():
        parser.error("Empty prompt")
    if a.base_dir and not (a.base_dir / "model_index.json").is_file():
        parser.error("Missing model_index.json in --base-dir")
    if any(n < 64 or n % 8 for n in (a.width, a.height)):
        parser.error("Width and height must each be a multiple of 8 and at least 64")
    if a.steps < 1 or a.threads < 1:
        parser.error("Steps and threads must be positive")
    options = [v for v in (a.min_macs, a.cache_mb) if v is not None]
    if any(v < 0 for v in options) or (options and a.device == "cpu"):
        parser.error("Use nonnegative --min-macs and --cache-mb with --device k200 only")
    if a.mode == "video" and (not 2 <= a.frames <= 32 or a.fps < 1):
        parser.error("Use 2–32 frames and a positive frame rate")
    return a


def video_hashes(path, size, fps):
    """Decode the new MP4 and return one checksum per frame."""
    import imageio_ffmpeg as ff
    lines = subprocess.check_output(
        [ff.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-threads", "2",
         "-i", str(path), "-an", "-f", "framehash", "-"],
        text=True, timeout=60,
    ).splitlines()
    if (f"#dimensions 0: {size[0]}x{size[1]}" not in lines
            or f"#tb 0: 1/{fps}" not in lines):
        raise RuntimeError("Unexpected video dimensions or frame rate")
    return [line.rsplit(",", 1)[1].strip() for line in lines if line.startswith("0,")]


def encode(frames, output, fps):
    """Publish only after checking that decoding produces the expected frame count."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        if fps is None:
            frames[0].save(staged, format="PNG")
            from PIL import Image
            with Image.open(staged) as img:
                img.verify()
        else:
            import imageio_ffmpeg as ff
            writer = ff.write_frames(
                str(staged), frames[0].size, codec="libx264", fps=fps, macro_block_size=1,
                output_params=["-threads", "2", "-movflags", "+faststart"],
            )
            writer.send(None)
            try:
                for frame in frames:
                    writer.send(frame.convert("RGB").tobytes())
            finally:
                writer.close()
            hashes = video_hashes(staged, frames[0].size, fps)
            if len(hashes) != len(frames) or len(set(hashes)) < 2:
                raise RuntimeError("Video integrity check failed")
        os.link(staged, output)


def main(argv=None):
    a = parse_args(argv)
    import numpy as np
    import torch
    from .inference import load_pipeline

    torch.set_num_threads(a.threads)
    video = a.mode == "video"
    started = perf_counter()
    if a.device == "k200":
        from k200 import accelerate
        options = {k: v for k, v in vars(a).items()
                   if k in ("min_macs", "cache_mb") and v is not None}
        context = accelerate(**options)
    else:
        context = nullcontext()
    pipe = load_pipeline(video, a.offline, a.device, a.base_dir)
    loaded = perf_counter()
    kwargs = dict(prompt=a.prompt, width=a.width, height=a.height, num_inference_steps=a.steps,
                  generator=torch.Generator().manual_seed(a.seed))
    if video:
        kwargs.update(num_frames=a.frames, guidance_scale=1.0, decode_chunk_size=min(4, a.frames))
    with torch.no_grad(), context as stats:
        result = pipe(**kwargs)
    elapsed = perf_counter() - loaded
    counters = stats.snapshot() if stats is not None else None
    if a.device == "k200" and (not counters or counters["calls"] < 1):
        raise RuntimeError("No K200 operations completed. Use --device cpu for CPU inference.")
    if not video and result.nsfw_content_detected and result.nsfw_content_detected[0]:
        raise RuntimeError("Image rejected by the model safety checker.")
    frames = result.frames[0] if video else result.images
    if len(frames) != a.frames or any(f.size != (a.width, a.height) for f in frames):
        raise RuntimeError("Unexpected output dimensions")
    pixels = np.stack([np.asarray(f) for f in frames])
    if not np.ptp(pixels):
        raise RuntimeError("Empty generation")
    encode(frames, a.output, a.fps)
    report = dict(mode=a.mode, base=str(a.base_dir or BASE),
                  base_revision=None if a.base_dir else BASE_REV,
                  output=str(a.output), width=a.width, height=a.height, frames=a.frames,
                  seed=a.seed, steps=a.steps, threads=a.threads, device=a.device,
                  load_s=round(loaded-started, 3), inference_s=round(elapsed, 3),
                  k200=counters, pixel_std=round(float(pixels.std()), 2))
    if video:
        report.update(motion=MOTION, motion_revision=MOTION_REV, fps=a.fps,
                      frame_mae=round(float(np.abs(np.diff(pixels.astype("int16"), axis=0)).mean()), 3))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
