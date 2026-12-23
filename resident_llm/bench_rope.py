"""Reproduce CPU setup cost only. No K200 access or model files required."""
import json
from statistics import median
from time import perf_counter

import torch

from .local_graph import rotary_tables
from .local_spec import Spec


def previous(s, limit):
    """Original full-size FP32 default table preparation."""
    dim = s.rotary_dim
    freq = 1 / (s.theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(limit,dtype=torch.float32),freq)
    cos, sin = angles.cos(), angles.sin()
    return (torch.cat([cos, cos], dim=1).reshape(limit, 1, dim),
            torch.cat([-sin, sin], dim=1).reshape(limit, 1, dim))


@torch.inference_mode()
def measure(spec, limit, repeats=9):
    original = previous(spec, limit)
    current = rotary_tables(spec, limit)
    if not all(torch.equal(x.view(torch.int32), y.view(torch.int32))
               for x, y in zip(original,current,strict=True)):
        raise AssertionError("different FP32 rotary tables")
    del original, current
    times = [[],[]]
    for i in range(repeats):
        for index in (i%2, 1-i%2):
            start = perf_counter()
            tables = (previous, rotary_tables)[index](spec, limit)
            times[index].append((perf_counter()-start)*1000)
            del tables
    before, after = [round(median(samples),4) for samples in times]
    return dict(positions=limit, dim=spec.rotary_dim, samples=repeats,
                verified_bytes=8*limit*spec.rotary_dim, bit_differences=0,
                original_ms=before, blocked_ms=after)


def main():
    torch.set_num_threads(1)
    s = Spec(family="qwen3",hidden=128,layers=1,ffn=256,heads=1,kv=1,dim=128,
             vocab=256,max_positions=131072,epsilon=1e-6,theta=1e6,rope={"rope_type":"default"},
             tied=False,qkv_bias=False,out_bias=False,mlp_bias=False,eos=())
    for limit in (32768,131072):
        print(json.dumps(measure(s,limit)),flush=True)


if __name__=="__main__":
    main()
