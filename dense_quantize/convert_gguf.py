#!/usr/bin/env python3
"""Import a local dense Qwen3.8-27B GGUF into the K200 Q4_0 layout offline."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dense27.index import FMT, TYPES, read_index
from dense_quantize import requantize as q
from dense_quantize.requantize import check
import numpy as np


MIXED = q.SOURCE.with_name('Qwen3.8-27B-Q4_K_M.gguf')
TYPE = {kind: code for code, (kind, _, _) in TYPES.items()}
FLOATS = {'F32', 'F16', 'BF16'}
# SHA-256 of sorted, typed GGUF records from the validated model. Ignore
# descriptive metadata, tensor order and the original quantization recipe.
ARCH = '2a777944731739273d4c2796924df9ffdad98054b2151fb527b3d3236e7af86b'
TOKENIZER = 'e8fce070ddb269684b811688d9d06f8f86308b090ec1ad7119714e3877c785a9'
DECODE = {
    'Q4_0': 'dequantize_row_q4_0', 'Q5_0': 'dequantize_row_q5_0',
    'Q8_0': 'dequantize_row_q8_0', 'Q4_K': 'dequantize_row_q4_K',
    'Q5_K': 'dequantize_row_q5_K', 'Q6_K': 'dequantize_row_q6_K',
    'F16': 'ggml_fp16_to_fp32_row', 'BF16': 'ggml_bf16_to_fp32_row',
}


def load(path=q.LIBRARY):
    lib = q.load(path)
    for name in DECODE.values():
        fn = getattr(lib, name)
        fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
        fn.restype = None
    lib.gguf_set_val_u32.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
    lib.gguf_set_val_u32.restype = None
    return lib


def fingerprints(header):
    """Include complete vocabulary, merge strings and token types skipped by read_index."""
    pos = 24

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from('<' + fmt, header, pos)[0]
        pos += struct.calcsize('<' + fmt)
        return value

    def skip(length):
        nonlocal pos
        pos += length
        check(pos <= len(header), 'truncated metadata')

    entries = {}
    for _ in range(struct.unpack_from('<Q', header, 16)[0]):
        start = pos
        size = take('Q')
        key = header[pos:pos + size]
        skip(size)
        check(key not in entries, 'duplicate metadata key')
        kind, count = take('I'), 1
        if kind == 9:
            kind, count = take('I'), take('Q')
            check(count <= 1_000_000, 'oversized array')
        if kind == 8:
            for _ in range(count):
                skip(take('Q'))
        else:
            skip(count * struct.calcsize('<' + FMT[kind]))
        entries[key] = (start, pos)

    def fingerprint(prefix):
        h = hashlib.sha256()
        for key in sorted(entries):
            if key.startswith(prefix):
                h.update(memoryview(header)[slice(*entries[key])])
        return h.hexdigest()

    return fingerprint(b'qwen35.'), fingerprint(b'tokenizer.')


def schema():
    """Target name -> (GGML shape, type). No tensor joining or permutation."""
    table = {'token_embd.weight': ((5120, 248320), 'Q4_0'),
             'output.weight': ((5120, 248320), 'Q4_0'),
             'output_norm.weight': ((5120,), 'F32')}
    for layer in range(64):
        f32 = {'attn_norm.weight': (5120,), 'post_attention_norm.weight': (5120,)}
        q4 = {'ffn_up.weight': (5120, 17408), 'ffn_gate.weight': (5120, 17408),
              'ffn_down.weight': (17408, 5120)}
        if layer % 4 == 3:
            f32.update({'attn_k_norm.weight': (256,), 'attn_q_norm.weight': (256,)})
            q4.update({'attn_k.weight': (5120, 1024), 'attn_v.weight': (5120, 1024),
                       'attn_q.weight': (5120, 12288), 'attn_output.weight': (6144, 5120)})
        else:
            f32.update({'ssm_a': (48,), 'ssm_dt.bias': (48,), 'ssm_norm.weight': (128,),
                        'ssm_conv1d.weight': (4, 10240)})
            q4.update({'attn_qkv_gate.weight': (5120, 16384),
                       'ssm_beta_alpha.weight': (5120, 96), 'ssm_out.weight': (6144, 5120)})
        for group, kind in ((f32, 'F32'), (q4, 'Q4_0')):
            for key, shape in group.items():
                table[f'blk.{layer}.{key}'] = shape, kind
    return table


TARGET = schema()


def validate(meta, tensors, header):
    check(meta.get('general.architecture') == 'qwen35' and
          meta.get('general.type', 'model') == 'model', 'expected a dense qwen35 model')
    check(meta.get('general.quantization_version', 2) == 2, 'unexpected quantization version')
    check(not any(key.startswith('split.') for key in meta), 'split GGUF is not supported')
    check(tensors.keys() == TARGET.keys(), 'expected 755 tensors with fused QKV gate and beta/alpha')
    for name, item in tensors.items():
        shape, kind = TARGET[name]
        check(tuple(item['shape']) == shape, 'incompatible shape of ' + name)
        check(item['type'] in DECODE or item['type'] == 'F32', 'unsupported type of ' + name)
        check(kind == 'Q4_0' or item['type'] in FLOATS, 'expected floating point ' + name)
    arch, tokenizer = fingerprints(header)
    check(arch == ARCH, 'qwen35 metadata does not match the K200 graph')
    check(tokenizer == TOKENIZER, 'tokenizer or chat template does not match Qwen3.8-27B')


def nbytes(kind, count):
    _, block, size = TYPES[TYPE[kind]]
    check(count > 0 and count % block == 0, 'incomplete ' + kind + ' block')
    return count // block * size


@dataclass
class Plan:
    header: bytes
    tensors: dict
    size: int


def plan(lib, source):
    meta, offset, tensors = read_index(source)
    check(offset <= 64 << 20, 'oversized header')
    with source.open('rb') as f:
        raw = f.read(offset)
    validate(meta, tensors, raw)
    ctx = lib.gguf_init_from_file(os.fsencode(source), q.InitParams(True, None))
    check(ctx, 'GGUF open failed')
    try:
        def serialize():
            data = C.create_string_buffer(lib.gguf_get_meta_size(ctx))
            lib.gguf_get_meta_data(ctx, data)
            return data.raw

        check(raw == serialize(), 'GGUF metadata round trip failed')
        check(lib.gguf_get_n_tensors(ctx) == len(TARGET), 'wrong tensor count')
        if 'general.quantization_version' not in meta:
            lib.gguf_set_val_u32(ctx, b'general.quantization_version', 2)
        if meta.get('general.file_type') != 2:
            lib.gguf_set_val_u32(ctx, b'general.file_type', 2)
        # Check input order before each GGML call. Subsequent offsets are
        # recomputed by gguf_set_tensor_type, independently checked below.
        cursor = 0
        for i, (name, item) in enumerate(tensors.items()):
            shape, kind = TARGET[name]
            check(lib.gguf_get_tensor_name(ctx, i) == name.encode() and
                  lib.gguf_get_tensor_size(ctx, i) == item['bytes'] and
                  lib.gguf_get_tensor_type(ctx, i) == TYPE[item['type']] and
                  tuple(lib.gguf_get_tensor_ne(ctx, i)[:4]) == shape + (1,) * (4 - len(shape)),
                  'inconsistent GGUF tensor ' + name)
            if item['type'] != kind:
                lib.gguf_set_tensor_type(ctx, name.encode(), TYPE[kind])
            length = nbytes(kind, math.prod(shape))
            check(lib.gguf_get_tensor_type(ctx, i) == TYPE[kind] and
                  lib.gguf_get_tensor_size(ctx, i) == length and
                  lib.gguf_get_tensor_offset(ctx, i) == cursor and length % 32 == 0,
                  'invalid output layout for ' + name)
            cursor += length
        result = serialize()
        return Plan(result, tensors, len(result) + cursor)
    finally:
        lib.gguf_free(ctx)


def decode(lib, kind, raw, count):
    check(len(raw) == nbytes(kind, count), 'truncated ' + kind + ' payload')
    if kind == 'F32':
        values = np.frombuffer(raw, dtype='<f4')
    else:
        values = np.empty(count, dtype='<f4')
        convert = getattr(lib, DECODE[kind])
        convert(np.frombuffer(raw, dtype=np.uint8).ctypes.data, values.ctypes.data, count)
    check(np.isfinite(values).all(), 'non-finite ' + kind + ' weights')
    return values


def transform(lib, raw, count, source_type, target_type):
    x = decode(lib, source_type, raw, count)
    if source_type == target_type:
        return raw, None
    if target_type == 'F32':
        check(source_type in FLOATS, 'only floating point norms supported')
        return x.tobytes(), None
    check(target_type == 'Q4_0', 'unsupported output format')
    out = np.empty(nbytes('Q4_0', count), np.uint8)
    lib.quantize_row_q4_0_ref(x.ctypes.data, out.ctypes.data, count)
    y = decode(lib, 'Q4_0', out, count)
    err = x - y
    xx, ee = (float(np.einsum('i,i->', a, a, dtype=np.float64)) for a in (x, err))
    return out.tobytes(), (count, xx, ee, float(np.max(np.abs(err))))


def summary(source, layout):
    kinds = Counter(t['type'] + '->' + TARGET[name][1] for name, t in layout.tensors.items())
    return dict(source=source.name, source_bytes=source.stat().st_size,
                destination_bytes=layout.size, data_offset=len(layout.header),
                tensor_count=len(layout.tensors), type_counts=dict(sorted(kinds.items())),
                architecture_sha256=ARCH, tokenizer_sha256=TOKENIZER)


def batches(src, tensors):
    """Produce whole rows in file order, bounded by one million scalars per job."""
    for name, item in tensors.items():
        check(src.tell() == item['offset'], 'unexpected gap before ' + name)
        width = item['shape'][0]
        total = math.prod(item['shape']) // width
        rows = max(1, (1 << 20) // width)
        for start in range(0, total, rows):
            count = min(rows, total - start) * width
            raw = src.read(nbytes(item['type'], count))
            yield name, start, raw, count, item['type'], TARGET[name][1]
    check(not src.read(1), 'unexpected trailing data')


def process(lib, layout, src, dst, workers, verify):
    """Bound outstanding futures and write results in source order."""
    check(1 <= workers <= 8, 'expected 1..8 worker threads')
    source_hash, output_hash = hashlib.sha256(), hashlib.sha256()
    source_hash.update(src.read(next(iter(layout.tensors.values()))['offset']))
    losses = {}

    def consume(data, key):
        if verify:
            check(dst.read(len(data)) == data, 'verification failed at ' + key)
        else:
            check(dst.write(data) == len(data), 'incomplete write at ' + key)
        output_hash.update(data)

    def finish(job):
        name, row, task = job
        data, loss = task.result()
        consume(data, f'{name} row {row}')
        if loss is not None:
            group = 'output.weight' if name == 'output.weight' else 'other_matrices'
            sums = losses.setdefault(group, [0, 0., 0., 0.])
            for i in range(3):
                sums[i] += loss[i]
            sums[3] = max(sums[3], loss[3])

    consume(layout.header, 'header')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for name, start, raw, count, before, after in batches(src, layout.tensors):
            source_hash.update(raw)
            task = pool.submit(transform, lib, raw, count, before, after)
            pending.append((name, start, task))
            if len(pending) >= 2 * workers:
                finish(pending.popleft())
        while pending:
            finish(pending.popleft())
    check(dst.tell() == layout.size, 'incomplete destination')
    if verify:
        check(not dst.read(1), 'trailing data in destination')
    errors = {name: dict(weights=n, rmse=math.sqrt(ee / n),
                         relative_l2=math.sqrt(ee / xx) if xx else None, max_abs=peak)
              for name, (n, xx, ee, peak) in losses.items()}
    return dict(source_sha256=source_hash.hexdigest(), destination_sha256=output_hash.hexdigest(),
                requantization_error=errors)


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def run(lib, source, destination=None, workers=4, verify=False):
    if destination is not None and not verify and os.path.lexists(destination):
        raise FileExistsError(destination)
    original = stamp(source)
    layout = plan(lib, source)
    report = summary(source, layout)
    if destination is None:
        check(not verify, 'missing verification path')
        return report
    report['destination'] = destination.name
    with source.open('rb') as src:
        if verify:
            existing = stamp(destination)
            with destination.open('rb') as dst:
                report.update(process(lib, layout, src, dst, workers, True))
            check(original == stamp(source) and existing == stamp(destination),
                  'file changed during verification')
            return dict(report, verified_tensors=len(layout.tensors))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.d27-') as dst:
            report.update(process(lib, layout, src, dst, workers, False))
            dst.flush()
            os.fsync(dst.fileno())
            dst.seek(0)
            h = hashlib.sha256()
            for block in iter(lambda: dst.read(q.CHUNK), b''):
                h.update(block)
            check(h.hexdigest() == report['destination_sha256'], 'read-back mismatch')
            check(original == stamp(source), 'source changed during conversion')
            os.link(dst.name, destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--library', type=Path, default=q.LIBRARY)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inspect', action='store_true', help='Validate the layout without reading weights')
    mode.add_argument('--destination', type=Path, help='Create a new K200 GGUF without overwriting')
    mode.add_argument('--verify-only', type=Path, metavar='FILE', help='Recompute and compare every byte')
    opts = parser.parse_args()
    path = opts.destination or opts.verify_only
    try:
        report = run(load(opts.library.expanduser()), opts.source.expanduser(),
                     path.expanduser() if path else None, opts.workers, opts.verify_only is not None)
    except (OSError, AttributeError, ValueError, struct.error, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
