"""Lower a static, inference-only torch.export program without running its forward on CPU."""
from argparse import ArgumentParser
import json
import operator
from pathlib import Path

import torch
from torch import fx
from torch.nn import functional as F
from torch.utils import _pytree as tree

from .graph import CompiledModule
from .graph_ops import axis, require


# Only allow overloads whose *arguments* match these front-end functions.
_DIRECT = {
    "linear.default": F.linear, "conv2d.default": F.conv2d, "conv1d.default": F.conv1d,
    "conv1d.padding": F.conv1d, "conv2d.padding": F.conv2d, "pad.default": F.pad,
    "conv_transpose1d.default": F.conv_transpose1d, "conv_transpose2d.input": F.conv_transpose2d,
    "glu.default": F.glu, "linalg_vector_norm.default": torch.linalg.vector_norm,
    "clamp_min.default": torch.clamp_min, "clamp_max.default": torch.clamp_max,
    "max_pool2d.default": F.max_pool2d, "avg_pool2d.default": F.avg_pool2d,
    "adaptive_avg_pool2d.default": F.adaptive_avg_pool2d, "gelu.default": F.gelu,
    "relu.default": F.relu, "silu.default": F.silu, "leaky_relu.default": F.leaky_relu,
    "hardswish.default": F.hardswish, "hardsigmoid.default": F.hardsigmoid,
    "rms_norm.default": F.rms_norm, "dropout.default": F.dropout,
    "scaled_dot_product_attention.default": F.scaled_dot_product_attention,
    "squeeze.dim": torch.squeeze, "squeeze.dims": torch.squeeze,
    "squeeze.default": torch.squeeze, "unsqueeze.default": torch.unsqueeze,
    "transpose.int": torch.transpose, "permute.default": torch.permute,
    "moveaxis.int": torch.moveaxis, "moveaxis.intlist": torch.moveaxis,
    "movedim.int": torch.movedim, "movedim.intlist": torch.movedim,
    "swapaxes.default": torch.swapaxes, "swapdims.default": torch.swapdims,
    "repeat_interleave.self_int": torch.repeat_interleave, "tile.default": torch.tile,
    "pixel_shuffle.default": F.pixel_shuffle, "pixel_unshuffle.default": F.pixel_unshuffle,
    "view.default": torch.reshape, "reshape.default": torch.reshape,
    "flatten.using_ints": torch.flatten, "chunk.default": torch.chunk,
    "unflatten.int": torch.unflatten,
    "split.Tensor": torch.split, "split_with_sizes.default": torch.split_with_sizes,
    "tensor_split.sections": torch.tensor_split, "tensor_split.indices": torch.tensor_split,
    "unbind.int": torch.unbind, "softmax.int": torch.softmax,
    "cat.default": torch.cat, "stack.default": torch.stack,
    "pow.Tensor_Scalar": torch.pow, "clamp.default": torch.clamp,
    "sum.dim_IntList": torch.sum, "mean.dim": torch.mean,
}
for _name in ('sin','cos','exp','log','sqrt','rsqrt','square','tanh','sigmoid','erf',
              'abs','neg','matmul','bmm','mm','amax','amin','mean','sum'):
    _DIRECT[_name+'.default']=getattr(torch,_name)
for _name in ('add','sub','mul','div'):
    for _suffix in ('.Tensor','.Scalar'):
        _DIRECT[_name+_suffix]=getattr(torch,_name)

_NEAREST = {f"{op}{rank}d.vec": (rank,mode)
            for rank in (1,2,3)
            for op,mode in (("upsample_nearest","nearest"),("_upsample_nearest_exact","nearest-exact"))}
_LINEAR = {f"upsample_{mode}{rank}d.vec": (rank,mode)
           for rank, mode in ((1,"linear"), (2,"bilinear"), (2,"bicubic"), (3,"trilinear"))}
_LINEAR.update({f"_upsample_{mode}2d_aa.vec": (2,mode) for mode in ("bilinear","bicubic")})

# If a private allocation has exactly one user, this activation cannot
# change an input, a weight, another output or a view that is still live.
_FRESH = {'linear.default','conv1d.default','conv2d.default','conv1d.padding','conv2d.padding',
          'conv_transpose1d.default','conv_transpose2d.input','batch_norm.default','layer_norm.default',
          'group_norm.default','add.Tensor','add_.Tensor','mul.Tensor','max_pool2d.default'}
_PRIVATE = {'relu_.default':'relu.default', 'silu_.default':'silu.default',
            'hardswish_.default':'hardswish.default', 'hardsigmoid_.default':'hardsigmoid.default',
            'leaky_relu_.default':'leaky_relu.default', 'hardtanh_.default':'hardtanh.default',
            'add_.Tensor':'add.Tensor'}


def _name(n):
    require(n.op=='call_function' and isinstance(n.target,torch._ops.OpOverload)
            and n.target.namespace=='aten',f"Unsupported export node {n.op} {n.target}")
    return str(n.target).removeprefix('aten.')


def _lower(g,n,args,kwargs):
    if n.target is operator.getitem:
        return g.call_function(operator.getitem,args,kwargs)
    name=_name(n)
    if name in _PRIVATE:
        parent=n.args[0]
        require(len(parent.users)==1 and parent.op=='call_function' and _name(parent) in _FRESH,
                'In-place export operation requires a private intermediate')
        name=_PRIVATE[name]
    if name in ("adaptive_avg_pool1d.default","adaptive_avg_pool2d.default","adaptive_avg_pool3d.default") and not kwargs:
        # Export lowers area interpolation to adaptive average pooling.
        if (len(args)==2 and isinstance(args[1], (tuple,list)) and
                len(args[1])+2 == n.args[0].meta['val'].ndim and all(type(t) is int for t in args[1])
                and tuple(args[1]) != (1,1)):
            return g.call_function(F.interpolate,args,dict(mode="area"))
    if name in _DIRECT:
        if name in ('max_pool2d.default','avg_pool2d.default') and len(args)>2 and args[2]==[]:
            args=(*args[:2],None,*args[3:])
        return g.call_function(_DIRECT[name],args,kwargs)
    if name=='expand.default':
        return g.call_method("expand", args, kwargs)
    require(not kwargs, f"Unsupported options for {n.target}")
    if name in _NEAREST:
        rank,mode=_NEAREST[name]
        require(len(args)==3 and n.args[0].meta['val'].ndim==rank+2, "Interpolation rank mismatch")
        return g.call_function(F.interpolate,args,dict(mode=mode))
    if name in _LINEAR:
        rank,mode=_LINEAR[name]
        require(len(args)==4 and n.args[0].meta['val'].ndim==rank+2, "Interpolation rank mismatch")
        x,size,align,scale=args
        return g.call_function(F.interpolate,(x,size,scale),
                               dict(mode=mode,align_corners=align,antialias="_aa." in name))
    if name=='embedding.default':
        w,x,*options=args
        return g.call_function(F.embedding,(x,w,*options[:1]))
    if name=='batch_norm.default':
        x,w,b,mean,var,train,momentum,eps,_=args
        require(not train,'Training-mode BatchNorm')
        return g.call_function(F.batch_norm,(x,mean,var,w,b,False,momentum,eps))
    if name in ('layer_norm.default','group_norm.default'):
        fn=F.layer_norm if name=='layer_norm.default' else F.group_norm
        return g.call_function(fn,args[:5])
    if name=='hardtanh.default':
        return g.call_function(torch.clamp,(args[0],args[1] if len(args)>1 else -1.,
                                            args[2] if len(args)>2 else 1.))
    if name in ('repeat.default','expand_as.default','reshape_as.default','view_as.default'):
        return g.call_method(name.split('.')[0],args)
    if name=='t.default':
        return g.call_method("t",args)
    if name in ('detach.default','contiguous.default','clone.default'):
        return args[0]
    if name in ('select.int','slice.Tensor'):
        rank=n.args[0].meta['val'].ndim
        index=[slice(None)]*rank
        if name=='select.int':
            index[axis(args[1],rank)]=args[2]
        else:
            dim,start,end,step=(*args[1:],*(0,None,None,1)[len(args)-1:])
            index[axis(dim,rank)]=slice(start,end,step)
        return g.call_function(operator.getitem,(args[0],tuple(index)))
    raise ValueError(f"Unsupported export operator {n.target}")


def _output_spec(value,promote):
    if isinstance(value,fx.Node):
        require('val' in value.meta,"Missing output metadata in exported graph")
        value=value.meta['val']
    if isinstance(value,torch.Tensor):
        require(value.dtype==torch.float32 or
                (promote and value.dtype in (torch.float16,torch.bfloat16)),
                "Unsupported tensor result type in exported graph")
        return (torch.Tensor,tuple(value.shape))
    require(value is None or type(value) in (int,float,str,bool),"Unsupported static output")
    return (type(value),value)


def _translate(program,promote):
    signature=program.graph_signature
    require(not program.range_constraints,"Only static export shapes are supported")
    require(all(s.kind.name=='USER_OUTPUT' for s in signature.output_specs),
            "State mutation, training or token output in exported graph")
    root=torch.nn.Module()
    graph=fx.Graph()
    remap={}
    inputs=[]
    specs=iter(signature.input_specs)
    for n in program.graph.nodes:
        if n.op=='placeholder':
            spec=next(specs)
            kind=spec.kind.name
            if kind=='USER_INPUT':
                value=n.meta.get('val')
                require(isinstance(value,torch.Tensor) and all(type(i) is int for i in value.shape),
                        "Expected static tensor inputs")
                remap[n]=graph.placeholder(f'arg{len(inputs)}')
                inputs.append((tuple(value.shape),value.dtype,value.stride()))
            else:
                require(kind in ('PARAMETER','BUFFER','CONSTANT_TENSOR'),f"Unsupported input {kind}")
                if not n.users:
                    continue
                tensor=program.state_dict.get(spec.target,program.constants.get(spec.target))
                require(isinstance(tensor,torch.Tensor),f"Missing constant {spec.target}")
                key=f'weight{len(remap)}'
                root.register_buffer(key,tensor)
                remap[n]=graph.get_attr(key)
        elif n.op=='call_function':
            args,kw=fx.node.map_arg((n.args,n.kwargs),remap.__getitem__)
            remap[n]=_lower(graph,n,args,kw)
        elif n.op=='output':
            outputs=[_output_spec(x,promote) for x in n.args[0]]
            graph.output(fx.node.map_arg(n.args[0],remap.__getitem__))
        else:
            raise ValueError(f"Unsupported export node {n.op}")
    graph.lint()
    return fx.GraphModule(root,graph).eval(),inputs,outputs


class ExportRunner:
    """Compile once per static program. Outputs use the program's pytree."""
    def __init__(self,program,device,*,pack=True,promote=False,fold_bn=True):
        module,self.inputs,self.outputs=_translate(program,promote)
        self.spec=program.call_spec
        self.engine=CompiledModule(module,device,pack,promote,traced=True,fold_bn=fold_bn)

    @property
    def receipt(self):
        return self.engine.receipt

    def __call__(self,*args,**kwargs):
        values,spec=tree.tree_flatten((args,kwargs))
        require(spec==self.spec.in_spec and len(values)==len(self.inputs),"Export input structure mismatch")
        for value,expected in zip(values,self.inputs):
            require(isinstance(value,torch.Tensor) and (tuple(value.shape),value.dtype,value.stride())==expected,
                    f"Export input shape, dtype or stride mismatch, expected {expected}")
        out=list(self.engine(*values))
        require(len(out)==len(self.outputs),"Export output count mismatch")
        for value,(kind,expected) in zip(out,self.outputs):
            if kind is torch.Tensor:
                require(isinstance(value,torch.Tensor) and value.dtype==torch.float32 and
                        tuple(value.shape)==expected,"Export output shape or dtype mismatch")
            else:
                require(type(value) is kind and value==expected,"Export static output mismatch")
        return tree.tree_unflatten(out,self.spec.out_spec)


def main():
    import numpy as np
    from .resident import Device
    p=ArgumentParser(description='Run a trusted local static .pt2 model on one K200 PD')
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True,help='NPZ with flat inputs arg0, arg1, ...')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pd',type=int,choices=(0,1),default=0)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--promote',action='store_true')
    p.add_argument('--raw',action='store_true')
    args=p.parse_args()
    require(args.repeat>0,'--repeat must be positive')
    program=torch.export.load(args.model)
    with torch.no_grad(),Device(args.pd) as d:
        runner=ExportRunner(program,d,pack=not args.raw,promote=args.promote)
        with np.load(args.inputs,allow_pickle=False) as src:
            keys=[f'arg{i}' for i in range(len(runner.inputs))]
            require(set(keys)==set(src.files),f'Expected input arrays {keys}')
            argv,kw=tree.tree_unflatten([torch.from_numpy(src[k]) for k in keys],runner.spec.in_spec)
        for _ in range(args.repeat):
            result=runner(*argv,**kw)
            print(json.dumps(runner.receipt),flush=True)
        with args.output.open('wb') as out:
            np.savez(out,**{f'out{i}':(t.numpy() if isinstance(t,torch.Tensor) else np.asarray(t)) for i,t in enumerate(tree.tree_leaves(result)) if t is not None})


if __name__=='__main__':
    main()
