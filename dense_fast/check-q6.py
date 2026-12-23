"""Build and check the optimized Q6 packer against the original, without a device."""
import os
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parent
home = Path(os.getenv("K200_HOME", Path.home() / "k200"))
build = Path(os.getenv("K200_LAUNCH_PACK", home / "k200-launch-pack-v1"))
source = (build/"library/src/q6-k.inc").read_text()
start = source.index("std::vector<unsigned char> q6_pack(")
ref = source[start:source.index("\n}", start)+2].replace("q6_pack(", "reference_q6_pack(", 1)
test = (base/"check-q6.cpp").read_text().replace("/* insert original q6_pack here */", ref)
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
subprocess.run(["g++", "-O3", "-mssse3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror", "-std=c++17",
                "-x", "c++", "-", "-o", "check-q6"], input=test, text=True, cwd=base, check=True)
if sys.argv[1:] == ["--gguf"]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(base.parent))
    from dense27.index import MODEL, read_index
    _, _, tensors = read_index(MODEL)
    output = tensors["output.weight"]
    if output["type"] != "Q6_K" or output["shape"] != [5120, 248320]:
        raise ValueError("Unexpected Q6_K vocabulary")
    with MODEL.open("rb") as f:
        f.seek(output["offset"])
        subprocess.run(["./check-q6", "--gguf"], stdin=f, cwd=base, check=True)
else:
    subprocess.run(["./check-q6"], cwd=base, check=True)
