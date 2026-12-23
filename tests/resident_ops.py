import torch
import torch.nn.functional as F
import numpy as np
from k200.resident import Device
torch.set_num_threads(1)
torch.manual_seed(104)
def verify(name, out, ref, tol=5e-4):
    y=out.numpy()
    r=ref.numpy()
    assert y.shape==r.shape
    err=np.linalg.norm(y-r)/max(np.linalg.norm(r),1e-8)
    print(name,y.shape,err,flush=True)
    assert err<tol, (name,y.flatten()[:10],r.flatten()[:10])

with Device(0) as d:
    half=np.arange(65536,dtype=np.uint16).view(np.float16)
    finite=half[np.isfinite(half)]
    assert np.array_equal(d.tensor(finite).numpy(),finite.astype(np.float32))
    print('fp16 input',len(finite),'finite values exact')
    x=torch.randn(3,64)
    w=torch.randn(96,64)
    b=torch.randn(96)
    a,u,t=map(d.tensor,[x,w,b])
    verify('linear',d.linear(a,u,t),F.linear(x,w,b))
    verify('packed',d.linear(a,d.pack(u),t),F.linear(x,w,b))
    verify('silu',d.silu(a),F.silu(x))
    verify('gelu',d.gelu(a),F.gelu(x),.002)
    verify('sigmoid',d.sigmoid(a),x.sigmoid())
    verify('relu',d.relu(a),x.relu())
    verify('softmax',d.softmax(a),F.softmax(x,dim=-1))
    verify('rms',d.rms_norm(a,u0:=d.tensor(w[0]),1e-6),F.rms_norm(x,(64,),w[0],1e-6))
    verify('norm',d.norm(a,u0,u0,1e-5),F.layer_norm(x,(64,),w[0],w[0],1e-5))
    verify('embedding',d.embedding(u,[1,40,27]),w[[1,40,27]])
    v=torch.randn(1,151936)
    idx=d.argmax(d.tensor(v))
    print('argmax',idx, v.argmax().item(),flush=True)
    assert idx==v.argmax().item()
    verify('transpose',d.transpose(a.reshape(3,2,32),[1,0,2]),x.view(3,2,32).transpose(0,1))
    verify('slice',d.slice(a,1,10,22),x[:,10:22])
    view=d.slice(d.tensor(x),0,1,3)
    scratch=d.tensor(-x)
    verify('slice view',view,x[1:])
    assert d.snapshot()['slice_views']==1
    verify('concat',d.concat([a,a],1),torch.cat([x,x],dim=1))
    z=torch.randn(2,32,8,8)
    zt=d.tensor(z)
    g=torch.randn(32)
    gt=d.tensor(g)
    verify('group',d.group_norm(zt,4,gt,gt,1e-5),F.group_norm(z,4,g,g))
    verify('upsample',d.upsample(zt),F.interpolate(z,scale_factor=2))
    c=torch.randn(32,32,3,3)
    verify('conv',d.conv(zt,d.pack(d.tensor(c)),gt,padding=1),F.conv2d(z,c,g,padding=1))
    for n,m,k,l in [(2,7,64,37),(2,7,37,64),(256,6,40,6)]:
        a=torch.randn(n,m,k)
        b=torch.randn(n,l,k)
        verify('bmm',d.bmm(d.tensor(a),d.tensor(b),True),a @ b.transpose(-1,-2))
    with Device(1) as pd1:
        verify('peer',pd1.peer(zt),z)
        packed = pd1.peer(d.pack(d.tensor(c)))
        verify('peer packed',pd1.conv(pd1.peer(zt),packed,pd1.peer(gt),padding=1),F.conv2d(z,c,g,padding=1))
        assert pd1.snapshot()['peer_bytes'] == (z.numel()*2+g.numel())*4+c.numel()*2+256
    print(d.snapshot())
