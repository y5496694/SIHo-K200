"""Launch a local PyTorch inference script with KL1 operator dispatch."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import runpy
import sys

import torch
from . import accelerate
from .compat import MapDevices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-devices", action="store_true",
                   help="Translate common .cuda(), .to() and factory device arguments to CPU storage")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--devices", type=int, default=0, help="Count of KL1 PDs, 0 for auto")
    p.add_argument("--min-macs", type=int, default=64*1024**2)
    p.add_argument("--cache-mb", type=int, default=4096)
    p.add_argument("script", type=Path)
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.script.is_file() or a.threads <= 0:
        p.error("Supply a script and a positive thread count")
    torch.set_num_threads(a.threads)
    sys.argv = [str(a.script), *a.args]
    sys.path.insert(0, str(a.script.resolve().parent))
    with accelerate(devices=a.devices, cache_mb=a.cache_mb, min_macs=a.min_macs) as stats:
        with MapDevices() if a.map_devices else nullcontext():
            try:
                runpy.run_path(str(a.script), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
    print(json.dumps(stats.snapshot()), file=sys.stderr)
    if not stats.calls:
        sys.exit("No K200 operators ran. Check operator support and --min-macs.")


if __name__ == "__main__":
    main()
