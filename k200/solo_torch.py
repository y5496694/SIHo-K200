"""Run local PyTorch eval modules marked with .cuda() or .to('vulkan') on KL1."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from torch import nn

from .compat import MapDevices, _target
from .graph import compile_module


@contextmanager
def bridge(device, *, pack=True, promote=False):
    """Temporarily map device arguments and intercept calls to marked module roots."""
    modules, receipts = {}, []
    original_call = nn.Module._call_impl
    original_to = nn.Module.to
    original_cpu = nn.Module.cpu
    tracing = False

    def mark(module):
        modules[id(module)] = [module, None]
        return module

    def cuda(module, device=None):
        if device is not None and not _target(device):
            raise ValueError(f"Invalid .cuda target {device}")
        return mark(module)

    def to(module, *args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        if _target(target):
            if args:
                args = (torch.device("cpu"), *args[1:])
            else:
                kwargs["device"] = torch.device("cpu")
            return mark(original_to(module, *args, **kwargs))
        if isinstance(target, (str, torch.device, torch.Tensor)):
            modules.pop(id(module), None)
        return original_to(module, *args, **kwargs)

    def cpu(module):
        modules.pop(id(module), None)
        return original_cpu(module)

    def invoke(module, *args, **kwargs):
        nonlocal tracing
        entry = modules.get(id(module))
        if entry is None or tracing:
            return original_call(module, *args, **kwargs)
        if entry[1] is None:
            tracing = True
            try:
                entry[1] = compile_module(module, device, pack=pack, promote=promote)
            finally:
                tracing = False
        result = entry[1](*args, **kwargs)
        receipts.append(entry[1].receipt)
        return result

    with patch.object(nn.Module, "cuda", cuda), patch.object(nn.Module, "to", to), \
            patch.object(nn.Module, "cpu", cpu), patch.object(nn.Module, "_call_impl", invoke), MapDevices():
        try:
            yield receipts
        finally:
            modules.clear()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--promote", action="store_true",
                   help="Accept FP16/BF16 weights and inputs, run and return FP32")
    p.add_argument("script", type=Path)
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if not a.script.is_file() or a.device < 0:
        p.error("Supply a local Python script and a nonnegative PD index")
    if os.getenv("K200_GUARDED") != "1":
        p.error("Start through ./run -- python -m k200.solo_torch")
    from .resident import Device

    torch.set_num_threads(1)
    original = sys.argv, sys.path[:]
    try:
        sys.argv = [str(a.script), *a.args]
        sys.path.insert(0, str(a.script.resolve().parent))
        with Device(a.device) as d, bridge(d, pack=a.pack, promote=a.promote) as receipts:
            try:
                runpy.run_path(str(a.script), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
            if not receipts:
                raise RuntimeError("No marked eval module executed. Call model.cuda() or model.to('vulkan').")
            print(json.dumps(dict(backend="kunlun-resident", packed=a.pack, promote=a.promote, runs=receipts,
                                  k200=d.snapshot())), file=sys.stderr)
    finally:
        sys.argv, sys.path[:] = original


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        sys.exit(f"k200.solo_torch: {exc}")
