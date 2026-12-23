#!/usr/bin/env python3
"""Requantize only output.weight of Qwen3.8-27B-Q4_0-experiment.gguf, on CPU."""
import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
K200 = Path(os.getenv("K200_HOME", Path.home() / "k200"))
SOURCE = K200 / "models/deployment-validation/Qwen3.8-27B-Q4_0-experiment.gguf"
DEST = HERE / "models/Qwen3.8-27B-K200-Q4_0.gguf"
LIBRARY = K200 / "dual/build/llama/bin/libggml-base.so"
NAME = b"output.weight"
Q6_K, Q4_0 = 14, 2
WIDTH, ROWS = 5120, 248320
OLD_ROW, NEW_ROW = WIDTH // 256 * 210, WIDTH // 32 * 18
CHUNK = 8 << 20


class InitParams(C.Structure):
    _fields_ = [("no_alloc", C.c_bool), ("ctx", C.c_void_p)]


def load(path=LIBRARY):
    lib = C.CDLL(os.fspath(path))
    ptr, i64, string, size, i32 = C.c_void_p, C.c_int64, C.c_char_p, C.c_size_t, C.c_int
    def bind(name, result, *args):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result

    bind("gguf_init_from_file", ptr, string, InitParams)
    bind("gguf_free", None, ptr)
    bind("gguf_get_n_tensors", i64, ptr)
    bind("gguf_get_data_offset", size, ptr)
    bind("gguf_get_meta_size", size, ptr)
    bind("gguf_get_meta_data", None, ptr, ptr)
    bind("gguf_set_tensor_type", None, ptr, string, i32)
    for suffix, result in (("name", string), ("type", i32), ("ne", C.POINTER(i64)),
                           ("offset", size), ("size", size)):
        bind("gguf_get_tensor_" + suffix, result, ptr, i64)
    for name in ("dequantize_row_q6_K", "quantize_row_q4_0_ref", "dequantize_row_q4_0"):
        bind(name, None, ptr, ptr, i64)
    return lib


def check(condition, message):
    if not condition:
        raise ValueError(message)


def header(lib, path, convert):
    """Require a lossless GGUF header round trip. GGML computes the new offsets."""
    ctx = lib.gguf_init_from_file(os.fsencode(path), InitParams(True, None))
    check(ctx, "GGUF open failed")
    try:
        def serialize():
            data = C.create_string_buffer(lib.gguf_get_meta_size(ctx))
            lib.gguf_get_meta_data(ctx, data)
            return data.raw

        def layout():
            return [(lib.gguf_get_tensor_name(ctx, i), lib.gguf_get_tensor_type(ctx, i),
                     tuple(lib.gguf_get_tensor_ne(ctx, i)[:4]),
                     lib.gguf_get_tensor_size(ctx, i), lib.gguf_get_tensor_offset(ctx, i))
                    for i in range(lib.gguf_get_n_tensors(ctx))]

        data = lib.gguf_get_data_offset(ctx)
        with path.open("rb") as src:
            raw = src.read(data)
        check(raw == serialize(), "GGUF metadata round trip failed")
        tensors = layout()
        check(len(tensors) == 755, "unexpected tensor count")
        check(tensors[0] == (NAME, Q6_K if convert else Q4_0, (WIDTH, ROWS, 1, 1),
                             ROWS * (OLD_ROW if convert else NEW_ROW), 0), "wrong head")
        check(tensors[1][4] == tensors[0][3], "unexpected padding after head")
        check(path.stat().st_size == data + tensors[-1][4] + tensors[-1][3], "wrong file size")
        if not convert:
            return raw
        lib.gguf_set_tensor_type(ctx, NAME, Q4_0)
        new_tensors = layout()
        delta = ROWS * (OLD_ROW - NEW_ROW)
        check(new_tensors[0] == (NAME, Q4_0, (WIDTH, ROWS, 1, 1), ROWS * NEW_ROW, 0),
              "wrong destination head")
        check(new_tensors[1:] == [(*t[:-1], t[-1] - delta) for t in tensors[1:]],
              "unexpected changes outside head")
        result = serialize()
        check(len(result) == data, "unexpected header size")
        return result
    finally:
        lib.gguf_free(ctx)


def requantize(lib, raw):
    check(len(raw) and len(raw) % 210 == 0, "expected complete Q6_K blocks")
    src = np.frombuffer(raw, dtype=np.uint8)
    x = np.empty(src.size // 210 * 256, dtype=np.float32)
    y = np.empty_like(x)
    out = np.empty(x.size // 32 * 18, dtype=np.uint8)
    lib.dequantize_row_q6_K(src.ctypes.data, x.ctypes.data, x.size)
    check(np.isfinite(x).all(), "invalid Q6_K weight")
    lib.quantize_row_q4_0_ref(x.ctypes.data, out.ctypes.data, x.size)
    lib.dequantize_row_q4_0(out.ctypes.data, y.ctypes.data, x.size)
    check(np.isfinite(y).all(), "invalid Q4_0 weight")
    return out, x, y


def convert_head(lib, src, dst, rows=ROWS, batch=256):
    xx = yy = ee = peak = 0.
    for start in range(0, rows, batch):
        n = min(batch, rows - start)
        raw = src.read(n * OLD_ROW)
        check(len(raw) == n * OLD_ROW, "truncated Q6_K head")
        out, x, y = requantize(lib, raw)
        dst.write(out)
        err = x - y
        xx += float(np.sum(x * x, dtype=np.float64))
        yy += float(np.sum(y * y, dtype=np.float64))
        ee += float(np.sum(err * err, dtype=np.float64))
        peak = max(peak, float(np.max(np.abs(err))))
    check(xx > 0 and yy > 0, "empty head")
    return dict(weights=rows * WIDTH, rmse=math.sqrt(ee / (rows * WIDTH)),
                relative_l2=math.sqrt(ee / xx), max_abs=peak,
                cosine=(xx + yy - ee) / (2 * math.sqrt(xx * yy)))


def verify_tail(src, dst, data):
    with src.open("rb") as a, dst.open("rb") as b:
        a.seek(data + ROWS * OLD_ROW)
        b.seek(data + ROWS * NEW_ROW)
        while True:
            old = a.read(CHUNK)
            check(old == b.read(CHUNK), "non-head bytes changed")
            if not old:
                return


def verify(lib, src, dst):
    """Compare the header, recompute every output row, and compare the rest verbatim."""
    meta = header(lib, src, True)
    check(header(lib, dst, False) == meta, "GGUF verification failed")
    with src.open("rb") as a, dst.open("rb") as b:
        a.seek(len(meta))
        b.seek(len(meta))
        for first in range(0, ROWS, 256):
            n = min(256, ROWS - first)
            expected, _, _ = requantize(lib, a.read(n * OLD_ROW))
            check(expected.tobytes() == b.read(n * NEW_ROW), f"head mismatch at batch {first}")
    verify_tail(src, dst, len(meta))
    return dict(destination=dst.name, verified_tensors=755, requantized_tensors=1)


def convert(lib, src, dst):
    if dst.exists():
        raise FileExistsError(dst)
    meta = header(lib, src, True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / dst.name
        with src.open("rb") as reader, stage.open("xb") as writer:
            reader.seek(len(meta))
            writer.write(meta)
            stats = convert_head(lib, reader, writer)
            print("Converted head", stats, file=sys.stderr, flush=True)
            shutil.copyfileobj(reader, writer, length=CHUNK)
            writer.flush()
            os.fsync(writer.fileno())
        check(header(lib, stage, False) == meta, "GGUF verification failed")
        verify_tail(src, stage, len(meta))
        os.link(stage, dst)  # atomic publication, never replace an existing file
    return dict(source=src.name, destination=dst.name, source_bytes=src.stat().st_size,
                destination_bytes=dst.stat().st_size, data_offset=len(meta),
                preserved_tensors=754, output_weight=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--verify-only", action="store_true", help="check all tensors without writing")
    args = parser.parse_args()
    action = verify if args.verify_only else convert
    print(json.dumps(action(load(args.library), args.source, args.destination), indent=2))
