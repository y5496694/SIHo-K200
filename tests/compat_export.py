"""Compare captured programs against seeded PyTorch. References run outside the device receipt."""
import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch.utils._pytree import tree_leaves

from k200.dynamo import compile_inference
from k200.torch_export import ExportRunner
from tests.compat_torch import models


def sample(model,name):
    return torch.export.export(model.eval(),name)


@torch.no_grad()
def measure(kind,name,d,repeat,pack,fold):
    torch.manual_seed(102)
    m,data=models(name)
    x=data[0]
    ref=tree_leaves(m.eval()(*x))
    if kind=='dynamo':
        run=compile_inference(m,d,pack=pack,fold_bn=fold,promote=True)
        stats=run.backend
    else:
        run=stats=ExportRunner(sample(m,x),d,pack=pack,fold_bn=fold,promote=True)
    times=[]
    peak=0.
    for _ in range(repeat):
        out=tree_leaves(run(*x))
        assert len(ref)==len(out)
        times.append(stats.receipt['inference_s'])
        for a,b in zip(out,ref):
            if a is None and b is None:continue
            assert a.shape==b.shape and torch.isfinite(a).all()
            err=float(torch.linalg.vector_norm(a-b.float())/torch.linalg.vector_norm(b.float()).clamp_min(1e-7))
            peak=max(peak,err)
            assert err<.02,(name,kind,err)
    if kind=='dynamo':
        assert stats.compilations==1 and stats.runs==repeat
    return dict(model=name,kind=kind,packed=pack,passes=repeat,max_relative_l2=peak,
                median_s=median(times),last=stats.receipt,stats=d.snapshot())


def fixture(folder):
    torch.manual_seed(33)
    m,b=models('decoder')
    torch.export.save(sample(m,b[0]),folder/'decoder.pt2')
    np.savez(folder/'in.npz',arg0=b[0][0].numpy())
    np.save(folder/'reference.npy',m(*b[0]).detach().numpy())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='*')
    p.add_argument('--kind',choices=('export','dynamo','both'),default='both')
    p.add_argument('--pd',type=int,default=0)
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--unfused',action='store_true')
    p.add_argument('--fixture',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.fixture:
        fixture(args.fixture)
        return
    from k200.resident import Device
    for kind in (('export','dynamo') if args.kind=='both' else (args.kind,)):
        names=['decoder','embedding','causal','masked','mixed','cnn','half','resnet18','mobilenet_v2']
        if kind=='export':names+=['encoder','cross','vit']
        for name in args.names or names:
            with Device(args.pd) as d:
                r=measure(kind,name,d,args.repeat,not args.raw,not args.unfused)
                print(json.dumps(dict(r,pd=args.pd)),flush=True)


if __name__=='__main__':
    main()
