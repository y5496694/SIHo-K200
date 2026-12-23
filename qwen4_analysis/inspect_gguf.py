#!/usr/bin/env python3
"""Read the Korean Heretic GGUF index offline. Does not import or open the XPU SDK."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import math
import mmap
import os
import re
import struct

NAME = 'Qwen4-35B-A3B-Heretic-v3-KO-Gate-Q4_K_M'
K = Path(os.getenv('K200_HOME', Path.home() / 'k200')).resolve()
MODEL = K / 'qwen4-4pd/models' / ('pbomaster-' + NAME) / (NAME + '.gguf')
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 6: ('Q5_0', 32, 22), 8: ('Q8_0', 32, 34),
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
        need(meta['general.architecture'] == 'qwen4exp' and
             'Heretic' in meta['general.name'], 'expected local Qwen4 Heretic')
        for key, expected in [('block_count',41), ('nextn_predict_layers',1), ('expert_count',256),
                              ('expert_used_count',8), ('embedding_length',2048)]:
            need(meta['qwen4exp.'+key] == expected, key)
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


def inspect(path, context=4096, cache=0, *, dual_rows=True):
    meta, header, tensors = read_index(path)
    need(128 <= context <= 4096 and context % 128 == 0, 'context must be 128..4096, aligned to 128')
    need(0 <= cache <= 20, 'bank cache must be 0..20')
    recurrent = meta['qwen4exp.attention.recurrent_layers']
    need(len(recurrent) == 41 and sum(recurrent[:40]) == 30, 'hybrid layer count')
    ple = tensors['per_layer_token_embd.weight']
    need(ple['shape'] == [128,160003584] and ple['type'] == 'Q5_0', 'unexpected PLE table')
    sizes = Counter()
    kinds = Counter()
    pd = [Counter(),Counter()]
    experts = {}
    for name, t in tensors.items():
        size = t['bytes']
        match = re.match(r'blk\.(\d+)\.',name)
        layer = int(match[1]) if match else None
        owner = int(layer >= 21) if layer is not None else int(name.startswith('output'))
        category = 'resident_dense'
        if layer == 40:
            category = 'unused_mtp'
        elif t is ple:
            category = 'host_ple'
        elif '_exps.weight' in name:
            need(t['type'] in ('Q4_K','Q6_K') and t['shape'] in ([2048,512,256],[512,2048,256]), name)
            category = 'host_q4' if t['type']=='Q4_K' else 'resident_q6_experts'
            t['expert_bytes'] = size//256
            experts.setdefault(layer,[]).append(t)
        if category != 'unused_mtp':
            pd[owner][category] += size
            t['pd'] = owner
        t['placement'] = category
        sizes[category] += size
        kinds[t['type']] += 1
    need(set(experts) == set(range(40)) and all(len(rows)==3 for rows in experts.values()), 'expert coverage')
    for i, amounts in enumerate(pd):
        attention = recurrent[:21] if i == 0 else recurrent[21:40]
        amounts['kv_estimate'] = (len(attention)-sum(attention))*context*(2048+512)
        amounts['recurrent_estimate'] = sum(attention)*(128*4096+3*8192)*4 + (294912 if i==0 else 0)
        amounts['window_max'] = (3+cache)*144*MIB
        # The other PD's immutable projection rows are retained in local HBM.
        # The temporary router, activations and routed experts use scratch.
        amounts['peer_weights_max'] = 512*MIB if dual_rows else 0
        amounts['payload_and_state_estimate'] = sum(amounts[x] for x in (
            'resident_dense','resident_q6_experts','window_max','peer_weights_max','kv_estimate','recurrent_estimate'))
        amounts['remaining_before_runtime_estimate'] = 8064*MIB-amounts['payload_and_state_estimate']
    total = sum(sizes.values())
    cold = sizes['host_q4']//32
    return dict(model=str(path), name=meta['general.name'], file_bytes=path.stat().st_size,
                header_bytes=header, tensor_count=len(tensors), tensor_types=dict(kinds),
                payload_bytes=total, padding_bytes=path.stat().st_size-header-total,
                placement_bytes=dict(sizes), assumed_context=context,
                assumed_additional_banks_per_pd=cache, assumed_pd_capacity_mib=8064, dual_rows=dual_rows,
                assumed_layers=['0-20','21-39 + output'], pd_bytes=[dict(s) for s in pd],
                all_main_expert_bytes_per_token=(sizes['host_q4']+sizes['resident_q6_experts'])//32,
                cold_q4_h2d_per_token=cold, ple_raw_per_token=16*88, ple_staged_per_token=16*96,
                cold_q4_pcie_gen2_x8_ideal_ms=cold/4e6,
                notes='Tensor sizes come from the GGUF index. Memory assumes the strict layer split without MTP and reserves the full peer cache limit when enabled. Compute scratch including staged experts, driver state, alignment and allocator overhead are additional. Link time is a theoretical uncached lower bound for one Gen2 x8 link at 4 GB/s.'), tensors


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--cache',type=int,default=0)
    p.add_argument('--no-dual-rows',action='store_true')
    p.add_argument('--manifest',action='store_true')
    args = p.parse_args()
    summary, index = inspect(args.model,args.context,args.cache,dual_rows=not args.no_dual_rows)
    if args.manifest:
        summary['tensors'] = index
    print(json.dumps(summary,indent=2,ensure_ascii=False))
