"""Real KL1 tests. All PyTorch reference computations are outside the measured graph."""
from argparse import ArgumentParser
from statistics import median
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from k200.solo_torch import bridge


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.table=nn.Embedding(2048,256)
        self.norm=nn.RMSNorm(256,eps=1e-5)
        self.qkv=nn.Linear(256,512,bias=False)
        self.proj=nn.Linear(256,256)
        self.gate=nn.Linear(256,768)
        self.out=nn.Linear(384,256)

    def forward(self,tokens):
        x=self.table(tokens)
        b,t=x.shape[0],x.shape[1]
        q,k,v=self.qkv(self.norm(x)).split((256,128,128),dim=-1)
        q=q.view(b,t,8,32).transpose(1,2)
        k=k.view(b,t,4,32).transpose(1,2)
        v=v.view(b,t,4,32).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        x=x+self.proj(y.transpose(1,2).reshape(b,t,-1))
        left,right=self.gate(self.norm(x)).chunk(2,-1)
        return (x+self.out(F.silu(left)*right))[:,-1,:]


class Causal(nn.Module):
    def forward(self,q,k,v):
        # Include every query. The final position of a square score matrix
        # has no blocked columns and cannot expose masked-prefix failures.
        return F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)


class Masked(nn.Module):
    def forward(self,q,k,v,mask):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=True)


class Mixed(nn.Module):
    def forward(self,x,y):
        a=x@y
        b=a.transpose(-2,-1).softmax(dim=-2)
        c=torch.stack([a[...,::2],a[...,1::2]],-1).flatten(-2)
        return (c-a*.1).mean((-1,1)), b, a.square().sum(-1), torch.sin(a/13)


def models(name):
    if name=='encoder':
        layer=nn.TransformerEncoderLayer(128,4,256,batch_first=True,dropout=0.,activation='gelu')
        return nn.TransformerEncoder(layer,2,nn.LayerNorm(128),enable_nested_tensor=False),[
            (torch.randn(2,19,128),),(torch.randn(3,64,128),torch.ones(64,64,dtype=torch.bool).triu(1))]
    if name=='cross':
        return nn.MultiheadAttention(128,4,kdim=64,vdim=32,batch_first=False),[
            (torch.randn(17,2,128),torch.randn(32,2,64),torch.randn(32,2,32))]
    if name=='vit':
        from torchvision.models.vision_transformer import VisionTransformer
        model=VisionTransformer(image_size=64,patch_size=8,num_layers=3,num_heads=4,
                                hidden_dim=128,mlp_dim=256,num_classes=32)
        nn.init.normal_(model.heads.head.weight,std=.1)
        return model,[(torch.randn(2,3,64,64),)]
    if name=='decoder':
        return Decoder(),[(torch.randint(0,2048,(2,n)),)for n in (13,64,113)]
    if name=='embedding':
        return nn.Embedding(48,64),[(torch.tensor(17),),(torch.tensor([3,13]),)]
    if name=='causal':
        return Causal(),[(torch.randn(2,h,m,32),torch.randn(2,2,n,32),torch.randn(2,2,n,32))
                         for h,m,n in ((6,27,27),(2,11,41),(4,29,13))]
    if name=='masked':
        mask=torch.rand(1,1,17,27)>.24
        mask[:,:,2,:]=False
        return Masked(),[(torch.randn(2,6,17,64),torch.randn(2,2,27,64),torch.randn(2,2,27,48),m)
                         for m in (mask,torch.where(mask,0.,-torch.inf))]
    if name=='mixed':
        return Mixed(),[(torch.randn(2,1,11,64),torch.randn(1,3,64,48))]
    if name=='cnn':
        m=nn.Sequential(nn.Conv2d(3,32,3,2,1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),
                        nn.MaxPool2d(3,2,1),nn.Conv2d(32,32,3,1,1,groups=32),
                        nn.BatchNorm2d(32),nn.Hardswish(),nn.Conv2d(32,64,1),
                        nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,16))
        return m,[(torch.randn(2,3,64,64),),(torch.randn(1,3,96,96),)]
    if name=='half':
        return nn.Sequential(nn.Linear(64,128),nn.GELU(approximate='tanh'),nn.Linear(128,32)).half(),[(torch.randn(32,64).half(),)]
    from torchvision import models
    return getattr(models,name)(weights=None),[(torch.randn(1,3,224,224),)]


def compare(name,d,alias,repeat,pack=True):
    torch.manual_seed(102)
    m,batches=models(name)
    m.eval()
    with torch.no_grad():
        refs=[m(*x)for x in batches]
        with bridge(d,pack=pack,promote=True) as runs:
            if alias=='cuda':m.cuda()
            else:m.to(alias)
            errors=[]
            for _ in range(repeat):
                for x,ref in zip(batches,refs):
                    out=m(*(t.to(alias)for t in x))
                    for a,b in zip(torch.utils._pytree.tree_leaves(out),torch.utils._pytree.tree_leaves(ref)):
                        assert a.shape==b.shape and a.isfinite().all(), name
                        err=float(torch.linalg.vector_norm(a-b.float())/torch.linalg.vector_norm(b.float()).clamp_min(1e-7))
                        errors.append(err)
                        assert err<.02,(name,err)
            assert len(runs)==len(batches)*repeat
            assert all(not r['inference'][k] for r in runs for k in ('host_to_card_bytes','card_to_host_bytes','peer_bytes'))
            result=dict(model=name,logical_device=alias,packed=pack,passes=len(runs),
                        max_relative_l2=max(errors),median_s=median(r['inference_s']for r in runs),
                        first=runs[0],last=runs[-1])
    return result


def main():
    p=ArgumentParser()
    p.add_argument('names',nargs='*')
    p.add_argument('--target',choices=('cuda','vulkan','both'),default='both')
    p.add_argument('--pd',type=int,default=0)
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    from k200.resident import Device
    for name in args.names or ['decoder','embedding','causal','masked','mixed','cnn','half','resnet18','mobilenet_v2',
                                'encoder','cross','vit']:
        for target in (('cuda','vulkan') if args.target=='both' else (args.target,)):
            try:
                with Device(args.pd) as d:
                    result=compare(name,d,target,args.repeat,not args.raw)
                    d.sync()
                    result['stats']=d.snapshot()
                    print(json.dumps(result),flush=True)
            except Exception as e:
                print('FAIL',name,repr(e),flush=True)
                if not args.probe:raise


if __name__=='__main__':
    main()
