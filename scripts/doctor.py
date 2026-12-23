"""Inspect a local SIHo - K200 build environment without opening the card."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("K200_HOME", Path.home() / "k200"))
XRE = Path(os.getenv("XRE", HOME / "sdk/xpu-4.33.0"))
XDNN = Path(os.getenv("XDNN", HOME / "sdk/xdnn"))
VK = Path(os.getenv("SDK", ROOT / ".vk/usr"))
EXPECTED = "e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true", help="also check for the driver and CPU sensors")
    args = parser.parse_args()
    missing = []

    def need(label, ok):
        print(f"[{'ok' if ok else 'missing or different'}] {label}")
        if not ok:
            missing.append(label)

    need("Linux x86_64", sys.platform == "linux" and platform.machine() == "x86_64")
    for cmd in ("g++", "make", "xxd", "python3.12"):
        need(cmd, shutil.which(cmd))
    need("Python 3.12 development headers", any((base / "python3.12/Python.h").is_file()
         for base in (Path("/usr/include"), ROOT / ".headers/usr/include")))
    need(".venv", os.access(ROOT / ".venv/bin/python", os.X_OK))
    need("PyTorch pybind11 headers", (ROOT / ".venv/lib/python3.12/site-packages/torch/include/pybind11/pybind11.h").is_file())
    for item in (XRE / "include/xpu/runtime.h", XRE / "lib64/libxpurt.so",
                 XDNN / "include/xpu/xdnn.h", VK / "include/vulkan/vulkan.h",
                 VK / "lib/x86_64-linux-gnu/libvulkan.so", VK / "lib/x86_64-linux-gnu/libvulkan_lvp.so"):
        need(item, item.is_file())
    for item in (XRE / "bin/xpu_smi", VK / "bin/glslangValidator", VK / "bin/spirv-remap"):
        need(item, item.is_file() and os.access(item, os.X_OK))
    need("Lavapipe ICD", any((VK / "share/vulkan/icd.d").glob("lvp_icd*.json")))
    lib = XDNN / "so/libxpuapi.so"
    try:
        digest = sha256(lib.read_bytes()).hexdigest()
    except OSError:
        digest = None
    need(f"tested KL1 libxpuapi.so ({EXPECTED})", digest == EXPECTED)
    if args.runtime:
        need("writable K200_HOME for the workload lock", HOME.is_dir() and os.access(HOME, os.W_OK))
        need("Kunlun driver", Path("/proc/xpu/version").is_file())
        need("coretemp", any(p.read_text().strip() == "coretemp" for p in
                             Path("/sys/class/hwmon").glob("hwmon*/name") if os.access(p, os.R_OK)))
    if missing:
        print(f"{len(missing)} prerequisites missing. See README.md for per-target requirements.")
        return 1
    print("Core prerequisites found. Use ./k200ctl status to check a running device.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
