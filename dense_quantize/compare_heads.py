#!/usr/bin/env python3
"""Compare two imported Q4_0 files against the original GGUF output projection."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dense_quantize import convert_gguf as g
from dense_quantize.requantize import check, CHUNK
import numpy as np


def compare(lib, source, first, second):
    profiles = []
    for path in (source, first, second):
        meta, offset, tensors = g.read_index(path)
        with path.open('rb') as f:
            check(offset <= 64 << 20, 'oversized header')
            g.validate(meta, tensors, f.read(offset))
        profiles.append(tensors)
    for tensors in profiles[1:]:
        check(all(item['type'] == g.TARGET[name][1] for name, item in tensors.items()),
              'expected two dense Q4_0 models')

    identical, changed = 0, []
    heads = [tensors['output.weight'] for tensors in profiles]
    width, rows = heads[0]['shape']
    count = differing_bytes = 0
    norm = err1 = err2 = 0.
    with source.open('rb') as src, first.open('rb') as a, second.open('rb') as b:
        for stream, head in zip((src, a, b), heads):
            stream.seek(head['offset'])
        for start in range(0, rows, 256):
            n = min(256, rows - start) * width
            count += n
            kind = heads[0]['type']
            x = g.decode(lib, kind, src.read(g.nbytes(kind, n)), n)
            p, q = [f.read(g.nbytes('Q4_0', n)) for f in (a, b)]
            differing_bytes += int(np.count_nonzero(np.frombuffer(p, np.uint8) != np.frombuffer(q, np.uint8)))
            e1, e2 = (x - g.decode(lib, 'Q4_0', data, n) for data in (p, q))
            xx, ee1, ee2 = (float(np.einsum('i,i->', t, t, dtype=np.float64)) for t in (x, e1, e2))
            norm += xx
            err1 += ee1
            err2 += ee2
        for name, info in profiles[1].items():
            if name == 'output.weight':
                continue
            a.seek(info['offset'])
            b.seek(profiles[2][name]['offset'])
            for start in range(0, info['bytes'], CHUNK):
                n = min(info['bytes'] - start, CHUNK)
                left, right = a.read(n), b.read(n)
                check(len(left) == len(right) == n, 'incomplete ' + name)
                if left != right:
                    changed.append(name)
                    break
            else:
                identical += 1

    def error(path, e):
        return dict(model=path.name, rmse=math.sqrt(e / count),
                    relative_l2=math.sqrt(e / norm) if norm else None)

    return dict(source=source.name, output_weights=count, differing_output_bytes=differing_bytes,
                first=error(first, err1), second=error(second, err2),
                other_identical_tensors=identical, other_changed_tensors=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'first', 'second'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(g.load(), args.source, args.first, args.second), indent=2))
