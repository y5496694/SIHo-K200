"""Fold constant Conv2d + BatchNorm2d chains once on the device before packing."""
from torch import fx, nn
from torch.nn import functional as F

from .graph_ops import require


def _parts(gm,conv,bn):
    if conv.kwargs or bn.kwargs or len(conv.users)!=1 or not conv.args:
        return
    if conv.op==bn.op=='call_module':
        c=gm.get_submodule(conv.target)
        b=gm.get_submodule(bn.target)
        if (type(c) is not nn.Conv2d or type(b) is not nn.BatchNorm2d or
            c.padding_mode!='zeros' or b.training or not b.track_running_stats
            or len(conv.args)!=1 or len(bn.args)!=1):
            return
        return c.weight,c.bias,c.stride,c.padding,c.dilation,c.groups,\
            b.running_mean,b.running_var,b.weight,b.bias,b.eps
    if (conv.op==bn.op=='call_function' and conv.target is F.conv2d and bn.target is F.batch_norm
            and 2<=len(conv.args)<=7 and 3<=len(bn.args)<=8):
        if any(n.op!='get_attr' for n in (*conv.all_input_nodes[1:],*bn.all_input_nodes[1:])):
            return
        def get(n):
            obj=gm
            for key in n.target.split('.'):
                obj=getattr(obj,key)
            return obj
        w,b,*opts=fx.node.map_arg((*conv.args[1:],*(None,1,0,1,1)[len(conv.args)-2:]),get)
        mean,var,gain,shift,training,_,eps=fx.node.map_arg(
            (*bn.args[1:],*(None,None,False,.1,1.e-5)[len(bn.args)-3:]),get)
        if not training:
            return w,b,*opts,mean,var,gain,shift,eps


def _fold(parts,d,transfer,fn,pack):
    w,b,st,pad,dil,groups,mean,var,scale,offset,eps=parts
    channels=(w.shape[0],)
    require(mean is not None and var is not None and all(v is None or v.shape==channels
            for v in (b,mean,var,scale,offset)), "BatchNorm channels")
    gain=d.rsqrt(d.scale(transfer(var),1.,eps))
    if scale is not None:
        gain=d.mul(gain,transfer(scale))
    bias=d.scale(transfer(mean),-1.) if b is None else d.sub(transfer(b),transfer(mean))
    bias=d.mul(bias,gain)
    if offset is not None:
        bias=d.add(bias,transfer(offset))
    weight=d.mul(transfer(w),gain.reshape(-1,1,1,1))
    if pack:
        weight=d.pack(weight)
    return lambda x: fn(x,weight,bias,st,pad,dil,groups)


def fold_batchnorm(gm,d,transfer,funcs,pack):
    ops={}
    unused=set()
    for bn in list(gm.graph.nodes):
        if bn.op not in ('call_function','call_module') or not bn.args:
            continue
        conv=bn.args[0]
        if not isinstance(conv,fx.Node) or conv in ops:
            continue
        parts=_parts(gm,conv,bn)
        if parts is None:
            continue
        ops[conv]=_fold(parts,d,transfer,funcs[F.conv2d],pack)
        unused.update((*conv.all_input_nodes[1:],*bn.all_input_nodes[1:]))
        conv.args=(conv.args[0],)
        bn.replace_all_uses_with(conv)
        gm.graph.erase_node(bn)
    for n in unused:
        if n.op=='get_attr' and not n.users:
            gm.graph.erase_node(n)
    return ops
