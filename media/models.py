"""Pinned weights shared by image and video generation."""
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

BASE = "Lykon/dreamshaper-8"
BASE_REV = "a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917"
MOTION = "ByteDance/AnimateDiff-Lightning"
MOTION_REV = "027c893eec01df7330f5d4b733bc9485ee02e8b2"
MOTION_FILE = "animatediff_lightning_4step_diffusers.safetensors"


def weights(video: bool, offline: bool, base_dir: Path | None = None) -> tuple[Path, Path | None]:
    """Fetch only fp16 safetensors plus metadata, never third-party Python or pickles."""
    base = base_dir or Path(snapshot_download(
        BASE, revision=BASE_REV,
        allow_patterns=["*.json", "*.txt", "*.fp16.safetensors"],
        local_files_only=offline, token=False, max_workers=4,
    ))
    adapter = None
    if video:
        adapter = Path(hf_hub_download(
            MOTION, MOTION_FILE, revision=MOTION_REV,
            local_files_only=offline, token=False,
        ))
    return base, adapter
