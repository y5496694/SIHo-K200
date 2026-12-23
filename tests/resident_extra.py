"""Compare KL1 inference operators with independent PyTorch references."""
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from k200.resident import Device


def compare(d,kind):
    torch.manual_seed(32)
    x=torch.randn(2,3,7,13)
    b=torch.rand(1,3,1,1)+.7
    a=d.tensor(x)
    v=d.tensor(b)
    if kind in ('cos','sin','sqrt','rsqrt','exp','log','erf','tanh','square','abs','gelu','gelu_tanh','leaky_relu','clip'):
        src=torch.rand(4,32)+.1 if kind in ('sqrt','log','rsqrt') else torch.linspace(-6,6,128).reshape(4,32)
        args={'clip':(-.55,.85),'leaky_relu':(.125,)}.get(kind,())
        fn={'gelu':F.gelu,'gelu_tanh':lambda t:F.gelu(t,approximate='tanh'),
            'leaky_relu':F.leaky_relu}.get(kind,getattr(torch,kind,None))
        yield getattr(d,kind)(d.tensor(src),*args),fn(src,*args)
    elif kind in ('div','sub'):
        yield getattr(d,kind)(a,v),getattr(torch,kind)(x,b)
        yield getattr(d,kind)(a,a),getattr(torch,kind)(x,x)
    elif kind in ('mean','sum','amax','amin'):
        for i in (1,-1,0,2):
            yield getattr(d,kind)(a,i,False),getattr(torch,kind)(x,dim=i)
    elif kind=='expand':
        yield d.expand(v,x.shape),b.expand_as(x)
        y=d.tensor(b.reshape(3,1,1,1))
        yield d.expand(y,(2,3,4,7,13)),b.reshape(3,1,1,1).expand(2,3,4,7,13)
    elif kind=='ids':
        w=torch.randn(503,64)
        t=d.tensor(w)
        ids=torch.tensor([[15,22,502],[122,0,15]])
        idx=d.token_ids(ids)
        before=d.snapshot()
        result=d.lookup(t,idx)
        assert d.snapshot()['uploads']==before['uploads']
        yield result,F.embedding(ids,w)
        for bad in [[-1],[503],[1<<32],[2.5]]:
            try:d.lookup(t,d.token_ids(bad))
            except ValueError:continue
            raise AssertionError('invalid tokens')
    elif kind=='mask':
        for q,k,past in [(7,7,0),(4,8,2),(37,5,0),(1,1,0),(21,192,171)]:
            ref=torch.full((q,k),-torch.inf).triu(past+1)
            yield d.causal_mask(q,k,past),ref
    elif kind=='maskbias':
        cut=x>0
        for good in [True,False]:
            yield d.mask_bias(d.tensor(cut.float()),good),torch.where(cut==good,0.,-torch.inf)
    elif kind=='safe':
        x[...,3,:]=-torch.inf
        x[:,:,4,7:]=-torch.inf
        yield d.masked_softmax(d.tensor(x)),torch.softmax(x,-1).nan_to_num()
    elif kind=='adaptive':
        for dims in [(1,1),(2,3)]:
            yield d.adaptive_avg(a,*dims),F.adaptive_avg_pool2d(x,dims)
    elif kind in ('maxpool','avgpool'):
        for kernel,stride,pad in [((2,2),(2,2),(0,0)),((3,3),(2,2),(1,1)),((3,2),(1,2),(0,1))]:
            for include in ([True] if kind=='maxpool' else [True,False]):
                ref=F.max_pool2d(x,kernel,stride,pad) if kind=='maxpool' else F.avg_pool2d(x,kernel,stride,pad,count_include_pad=include)
                yield d.pool2d(a,kernel,stride,pad,kind=='maxpool',include),ref
    elif kind in ('depth','group','asym','dilated'):
        g={'depth':16,'group':4}.get(kind,1)
        ks=(1,3) if kind=='asym' else (3,3)
        st=(1,2) if kind=='asym' else (1,1)
        pad=(0,1) if kind=='asym' else (1,1)
        dil=(2,2) if kind=='dilated' else (1,1)
        x,w=torch.randn(1,16,16,24),torch.randn(16,16//g,*ks)
        for pack in (False,True):
            u=d.tensor(w)
            yield d.conv2d(d.tensor(x),d.pack(u) if pack else u,None,st,pad,dil,g),F.conv2d(x,w,None,st,pad,dil,g)
    else:raise ValueError(kind)


KINDS='sqrt rsqrt exp log erf tanh square abs cos sin gelu gelu_tanh leaky_relu clip sub div mean sum amax amin expand ids mask maskbias safe adaptive maxpool avgpool asym depth group dilated'.split()
def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('kinds',nargs='*')
    p.add_argument('--probe',action='store_true')
    p.add_argument('--pd',type=int,default=0)
    args=p.parse_args()
    for kind in args.kinds or KINDS:
        print('Testing',kind,flush=True)
        try:
            with Device(args.pd) as d:
                errors=[]
                for out,ref in compare(d,kind):
                    y=torch.from_numpy(out.numpy())
                    assert y.shape==ref.shape,(y.shape,ref.shape)
                    assert torch.equal(torch.isfinite(y),torch.isfinite(ref)),(y.flatten()[:9],ref.flatten()[:9])
                    assert torch.equal(y[~torch.isfinite(ref)],ref[~torch.isfinite(ref)])
                    z=torch.isfinite(ref)
                    rel=float(torch.linalg.vector_norm(y[z]-ref[z])/torch.linalg.vector_norm(ref[z]).clamp_min(1e-7))
                    errors.append(rel)
                    if rel>=(.002 if kind in ('gelu','gelu_tanh') else .0005):
                        raise AssertionError((rel,y.flatten()[:4],ref.flatten()[:4]))
                    del out
                print(json.dumps(dict(op=kind,errors=errors,stats=d.snapshot()['ops'])),flush=True)
        except Exception as e:
            print('FAIL',kind,str(e)[:250],flush=True)
            if not args.probe:raise


if __name__=='__main__':main()
