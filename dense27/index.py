#!/usr/bin/env python3
"""Read the Qwen3.8 27B GGUF index offline. Does not import or open the XPU SDK."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import math
import mmap
import os
import re
import struct

NAME = 'Qwen3.8-27B-Q4_0-experiment'
K200 = Path(os.getenv('K200_HOME', Path.home() / 'k200'))
MODEL = K200 / 'models/deployment-validation' / (NAME + '.gguf')
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 6: ('Q5_0', 32, 22), 2: ('Q4_0',32,18),8: ('Q8_0', 32, 34),
         12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210),
         30: ('BF16', 1, 2)}
FMT = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
MIB = 1 << 20


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_index(path):
    with path.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as f:
        def take(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

        def string():
            n = take('Q')
            need(n <= 1 << 20, 'oversized metadata string')
            return f.read(n).decode()

        def value(t):
            if t == 8:
                return string()
            if t in FMT:
                return take(FMT[t])
            need(t == 9, 'unexpected metadata type')
            dtype, count = take('I'), take('Q')
            need(count <= 1000000, 'unexpected array count')
            if dtype == 8:
                for _ in range(count):
                    f.seek(take('Q'), 1)
                return None
            need(dtype in FMT, 'unexpected metadata array')
            if count > 512:
                f.seek(count * struct.calcsize('<'+FMT[dtype]), 1)
                return None
            return [take(FMT[dtype]) for _ in range(count)]

        need(f.read(4) == b'GGUF' and take('I') == 3, 'expected GGUF v3')
        count, fields = take('Q'), take('Q')
        need(1 <= count <= 5000 and 1 <= fields <= 1024, 'unexpected GGUF header')
        meta = {}
        for _ in range(fields):
            key = string()
            meta[key] = value(take('I'))
        tensors = {}
        for _ in range(count):
            key, rank = string(), take('I')
            need(1 <= rank <= 4 and key not in tensors, key)
            shape = [take('Q') for _ in range(rank)]
            dtype, block, bytes_ = TYPES[take('I')]
            need(min(shape) > 0 and shape[0] % block == 0, key)
            tensors[key] = dict(shape=shape, type=dtype, bytes=math.prod(shape)//block*bytes_,
                                offset=take('Q'))
        alignment = meta.get('general.alignment',32)
        need(alignment == 32, 'unexpected alignment')
        data = prev = (f.tell()+alignment-1)//alignment*alignment
        for key, t in sorted(tensors.items(), key=lambda kv:kv[1]['offset']):
            t['offset'] += data
            end = t['offset'] + t['bytes']
            need(t['offset'] % alignment == 0 and 0 <= t['offset']-prev < alignment and end <= len(f), key)
            prev = end
        need(0 <= len(f)-prev < alignment, 'trailing payload')
        return meta, data, tensors
