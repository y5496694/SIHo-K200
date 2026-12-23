"""Recognize dynamic CLIP-style causal masks, without evaluating data on the CPU."""
from collections import Counter

import numpy as np
from onnx import TensorProto

from .program import Ref, require


def causal_steps(steps, outputs):
    """Replace only a closed, exact position range / triangular mask pattern."""
    source,uses = {},Counter(outputs)
    for i,(_,inputs,_,names) in enumerate(steps):
        uses.update(n for n in inputs if n)
        for n in names:
            if n:
                require(n not in source,f"duplicate output {n}")
                source[n] = i
    skip,replacements = set(),{}
    def match(name,op,limit,count=1):
        i = source.get(name)
        if i is not None and i<limit and steps[i][0]==op and uses[name]==count:
            return i
        return None
    for i,(op,inputs,_,names) in enumerate(steps):
        if op != "Where":
            continue
        cond,allow,block = inputs
        cast = match(cond,"Cast",i)
        if cast is not None and steps[cast][2]["to"] == TensorProto.BOOL:
            cond = steps[cast][1][0]
        else:
            cast = None
        less = match(cond,"Less",cast if cast is not None else i)
        if less is None:
            continue
        indices,column = steps[less][1]
        view = match(column,"Reshape",less)
        if view is None or steps[view][2].get("allowzero",0) not in (0,1):
            continue
        value,shape = steps[view][1]
        add = match(value,"Add",view)
        if add is None or steps[add][1][0] != indices:
            continue
        arange = match(indices,"Range",add,2)
        if arange is None:
            continue
        # All five removed outputs are private. Their bounds and fill values
        # are checked against the actual dimensions during specialization.
        skip.update((arange,add,view,less))
        if cast is not None:
            skip.add(cast)
        args = (*steps[arange][1],steps[add][1][1],shape,allow,block)
        replacements[i] = ("_CausalMask",args,{},names)
    for i,step in enumerate(steps):
        if i not in skip:
            yield replacements.get(i,step)


def causal_mask(p, inputs):
    start,limit,delta,one,shape,allow,block = inputs
    require(all(isinstance(t,np.ndarray) and t.dtype==np.int64 and t.shape==()
                for t in (start,limit,delta,one)) and (start.item(),delta.item(),one.item())==(0,1,1),
            "causal Range: expected INT64 positions from zero with unit step")
    n = limit.item()
    require(0<n and n*n <= 1<<28 and isinstance(shape,np.ndarray) and shape.dtype==np.int64
            and shape.tolist()==[n,1], "causal Range: unsupported position dimensions")
    require(isinstance(allow,Ref) and p.const_scalars.get(allow)==0 and isinstance(block,Ref)
            and block.shape==(n,n) and p.calls[block].op=="full",
            "causal Range: expected zero or a constant blocked score")
    value = p.calls[block].params[1]
    require(value<0, "causal Range: expected negative blocked score")
    out = p.emit("causal_mask",(n,n),(),n,n,0,setup=True)
    if np.isfinite(value):
        out = p.emit("clip",(n,n),(out,),value,0.,setup=True)
    p.weights.add(out)
    p.rewrites["causal_range"] += 1
    return out
