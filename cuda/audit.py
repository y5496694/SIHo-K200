"""Offline symbol and linkage checks. Never load a device library."""
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
LIBRARY = BUILD / "libk200_cuda.so"
RESIDENT = ROOT.parent / "k200" / "_resident.so"
PUBLIC = r"(?:cuda|cublas|cudnn|k200Cuda|k200Cudnn)\w+"


def read(*args):
    return subprocess.check_output(args, text=True)


def sdk_symbols(path):
    return {
        line.split()[-1]
        for line in read("nm", "-D", "-u", path).splitlines()
        if "xpu" in line
    }


def compare(name, expected, actual):
    if expected != actual:
        missing = ", ".join(sorted(expected - actual)) or "none"
        extra = ", ".join(sorted(actual - expected)) or "none"
        raise SystemExit(f"{name} missing {missing}, unexpected {extra}")


def main():
    declared = set()
    for header in (ROOT / "include").glob("*.h"):
        declared.update(re.findall(rf"\b({PUBLIC})\s*\(", header.read_text()))
    table = read("nm", "-D", "--defined-only", LIBRARY)
    exports = set(re.findall(rf"\bT ({PUBLIC})$", table, re.MULTILINE))
    compare("C APIs", declared, exports)
    if re.search("mock_blas_|k200dnn.*(?:Mock|inactive)", read("nm", "-C", LIBRARY)):
        raise SystemExit("CPU inference test symbols found in production library")
    for exe in (
        "test_cpu", "test_cpu_ex", "test_cpu_lt", "test_cpu_dnn", "test_cpu_ops",
        "test_cpu_gemv", "test_cpu_grouped", "test_cpu_mixed", "test_cpu_scaled", "test_cpu_decoder", "example_cpu_dnn",
    ):
        dynamic = read("readelf", "-d", BUILD / exe)
        if re.search(r"NEEDED.*lib(?:xpu|k200)", dynamic):
            raise SystemExit(f"unexpected hardware dependency in {exe}")
    print(f"{len(exports)} public C functions, CPU test targets isolated")
    if not RESIDENT.is_file():
        raise SystemExit(f"SDK reference library missing at {RESIDENT}")
    actual = sdk_symbols(LIBRARY)
    if not actual:
        raise SystemExit("no K200 calls found")
    compare("SDK calls", set(), actual - sdk_symbols(RESIDENT))
    print(f"{len(actual)} K200 SDK imports shared with {RESIDENT.name}")


if __name__ == "__main__":
    main()
