"""Inference-only torch.compile adapter for fixed shapes and frozen module state."""
import operator
import copy
import weakref

import torch
from torch import fx, nn
from torch.nn import functional as F

from .graph import CompiledModule, _state, require


_FRESH = (F.linear, F.conv1d, F.conv2d, F.conv_transpose1d, F.conv_transpose2d,
          F.batch_norm, F.group_norm, F.layer_norm,
          operator.add, torch.add, operator.mul, torch.mul, F.max_pool2d)
_ACTS = {F.relu:1, F.silu:1, F.hardsigmoid:1, F.hardswish:1, F.relu6:1,
         F.leaky_relu:2, F.hardtanh:3}


def _functionalize(graph,n,args,kwargs):
    fn=n.target
    if n.op=='call_function':
        if fn is operator.iadd:
            fn=operator.add
        elif fn in _ACTS:
            idx=_ACTS[fn]
            inplace=args[idx] if len(args)>idx else kwargs.pop("inplace",False)
            if inplace:
                parent=args[0]
                require(len(n.args[0].users)==1 and parent.op=='call_function' and parent.target in _FRESH,
                        "In-place activation on a shared value")
            args=args[:idx]
            if fn is F.hardtanh:
                low=args[1] if len(args)>1 else kwargs.pop("min_val",-1.)
                high=args[2] if len(args)>2 else kwargs.pop("max_val",1.)
                fn,args=torch.clamp,(args[0],low,high)
        if n.target is operator.iadd:
            # Dynamo may encode a residual update as iadd even in eval().
            require(len(n.args[0].users)==1 and args[0].op=='call_function' and args[0].target in _FRESH,
                    "In-place addition on a shared value")
        return graph.call_function(fn,args,dict(kwargs))
    if n.op=='call_method':
        return graph.call_method(fn,args,dict(kwargs))
    raise ValueError(f"Unsupported Dynamo node {n.op} {fn}")


class Backend:
    """Use with torch.compile(m, backend=Backend(m, d), dynamic=False, fullgraph=True)."""
    def __init__(self,model,device,*,pack=True,promote=False,fold_bn=True):
        require(isinstance(model,nn.Module) and not any(m.training for m in model.modules()),
                'Call model.eval() before K200 compilation')
        self.model=model
        self.device=device
        self.pack,self.promote,self.fold_bn=pack,promote,fold_bn
        self.state=_state(model)
        self.compilations=0
        self.runs=0
        self.receipt=None
        self.active=None
        self.plans={}

    def close(self):
        """Release card storage even if PyTorch keeps the compiled code."""
        self.active=None
        self.plans.clear()
        self.model=None
        self.device=None

    def _check(self):
        require(self.model is not None,'K200 backend is closed')
        require(not torch.is_grad_enabled(), "K200 inference requires torch.no_grad()")
        require(not any(m.training for m in self.model.modules()) and self.state==_state(self.model),
                'Model state changed after compilation')

    def __call__(self,gm,example_inputs):
        self._check()
        state={id(t) for t in (*self.model.parameters(),*self.model.buffers())}
        root=nn.Module()
        graph=fx.Graph()
        dynamic=[]
        frozen={}
        remap={}
        for n in gm.graph.nodes:
            if n.op=='placeholder':
                i=len(dynamic)+len(frozen)
                t=example_inputs[i]
                require(isinstance(t,torch.Tensor), "Use dynamic=False for K200 compilation")
                if id(t) in state:
                    key=f'weight{i}'
                    root.register_buffer(key,t)
                    frozen[i]=t
                    remap[n]=graph.get_attr(key)
                else:
                    dynamic.append(i)
                    remap[n]=graph.placeholder(f'arg{i}')
                continue
            a,kw=fx.node.map_arg((n.args,n.kwargs),remap.__getitem__)
            if n.op=='output':
                graph.output(a[0])
            else:
                remap[n]=_functionalize(graph,n,a,dict(kw))
        graph.lint()
        key=self.compilations
        self.plans[key]=(root,graph,frozen,dynamic)
        self.compilations+=1
        # Dynamo keeps code objects alive beyond the lifetime of their
        # callers. Avoid a global reference to a device or uploaded weights.
        owner=weakref.ref(self)

        def invoke(*values):
            backend=owner()
            require(backend is not None,'K200 backend expired')
            return backend._execute(key,values)
        return invoke

    def _execute(self,key,values):
        self._check()
        root,graph,frozen,dynamic=self.plans[key]
        require(all(values[i] is t for i,t in frozen.items()),"Unexpected parameter substitution")
        if self.active is None or self.active[0]!=key:
            # Keep one device plan per model. Shape changes must never stack
            # another complete copy of the weights in HBM.
            self.active=None
            model=fx.GraphModule(root,copy.deepcopy(graph)).eval()
            self.active=(key,CompiledModule(model,self.device,self.pack,self.promote,
                                             traced=True,fold_bn=self.fold_bn))
        engine=self.active[1]
        output=engine(*(values[i] for i in dynamic))
        self.runs+=1
        self.receipt=engine.receipt
        return output


def compile_inference(model,device,**options):
    """Compile a complete model or fail. Make accidental eager execution visible."""
    backend=Backend(model,device,**options)
    owner=weakref.ref(backend)

    def capture(gm,inputs):
        handle=owner()
        require(handle is not None,'K200 backend expired')
        return handle(gm,inputs)

    def entry(*args,**kwargs):
        return model(*args,**kwargs)

    # TorchDynamo caches plans per code object. Compiling nn.Module directly
    # makes unrelated instances share the same wrapper and its recompile
    # limit. Give each independent model a private entry and the normal limit.
    entry.__code__=entry.__code__.replace()
    optimized=torch.compile(entry,backend=capture,dynamic=False,fullgraph=True)

    @torch.no_grad()
    def run(*args,**kwargs):
        backend._check()
        before=backend.runs
        output=optimized(*args,**kwargs)
        require(backend.runs==before+1,'Expected one complete K200 execution')
        return output
    run.backend=backend
    run.close=backend.close
    return run
