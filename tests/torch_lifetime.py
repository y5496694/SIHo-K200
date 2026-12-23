"""Run alternating static shapes, release each compiled plan, inspect real HBM allocation counters."""
import argparse
import gc
import json
import torch
from torch import nn
from k200.dynamo import compile_inference


def run(pd):
    from k200.resident import Device
    torch.manual_seed(212)
    torch.set_num_threads(1)
    with torch.no_grad(),Device(pd) as d:
        base=d.snapshot()['live_bytes']
        for n in range(3):
            m=nn.Sequential(nn.Linear(512,1024),nn.SiLU(),nn.Linear(1024,512)).eval()
            f=compile_inference(m,d)
            err=0.
            allocations=[]
            for size in (16,32,64,32,16,64):
                x=torch.randn(size,512)
                ref=m(x)
                y=f(x)
                d.sync()
                err=max(err,float(torch.linalg.vector_norm(y-ref)/torch.linalg.vector_norm(ref)))
                allocations.append(d.snapshot()['live_bytes']-base)
            assert err<.002 and f.backend.runs==6
            assert min(allocations)>0 and max(allocations)==min(allocations),allocations
            if n!=1:f.close()
            del f
            gc.collect()
            d.sync()
            after=d.snapshot()['live_bytes']
            assert after==base, (after,base)
            print(json.dumps(dict(pd=pd,live_bytes=allocations,after=after,base=base,
                                  max_relative_l2=err,explicit_close=n!=1)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pd',type=int,default=0)
    run(p.parse_args().pd)
