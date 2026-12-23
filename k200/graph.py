"""Strict inference-only FX lowering to resident KL1 operations."""
import inspect
from math import prod
import operator
import weakref
from time import perf_counter

import torch
from torch import fx, nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

from .graph_ops import (BooleanMask, Interleave, _layout_shape, axis as _axis, binary_expand_as,
                        extend, norm_rows, private_expand)
from . import attention, spatial
from .fold import fold_batchnorm
from .sampling import Grids


def require(condition, message):
    if not condition:
        raise ValueError(message)


class _TraceOnly(TorchDispatchMode):
    """Refuse eager tensor arithmetic on constants while the Python graph is traced."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        raise ValueError(f"Concrete tensor operation during symbolic trace: {func}")


def _validate_tensor(t):
    require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
            and t.layout == torch.strided and t.ndim > 0 and t.numel() > 0,
            "Expected nonempty CPU-resident FP32 inputs or weights")


def _flatten(input, start_dim=0, end_dim=-1):
    s = _layout_shape(input)
    i, j = _axis(start_dim, len(s)), _axis(end_dim, len(s))
    require(i <= j, "Invalid flatten dimensions")
    return input.reshape(*s[:i], prod(s[i:j+1]), *s[j+1:])


def _reshape(x, *shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    require(shape, "Scalar output unsupported")
    return x.reshape(*shape)


def _size(x, dim=None):
    return x.shape if dim is None else x.shape[dim]


def _ops(d, causal_mask=None):
    def unsqueeze(input, dim):
        i = _axis(dim, len(input.shape) + 1)
        return input.reshape(*input.shape[:i], 1, *input.shape[i:])

    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        x, w, b = norm_rows(input, normalized_shape, weight, bias)
        y = d.norm(x, w, b, eps)
        return y if x is input else y.reshape(*input.shape)

    def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
        shape = _layout_shape(input)
        require(len(shape)>=2 and type(num_groups) is int and num_groups>0 and
                shape[1]%num_groups==0 and prod(shape)//num_groups > 1 and
                all(t is None or tuple(t.shape)==shape[1:2] for t in (weight,bias)),
                "Invalid GroupNorm dimensions")
        x = input if len(shape)==4 else input.reshape(shape[0],shape[1],-1,1)
        y = d.group_norm(x, num_groups, weight, bias, eps)
        return y if x is input else y.reshape(*shape)

    def unary(fn):
        def call(input, inplace=False):
            require(not inplace, "In-place operations unsupported")
            return fn(input)
        return call

    def cat(tensors, dim=0):
        return d.concat(list(tensors), dim)

    def mm(input, mat2):
        require(len(input.shape) == len(mat2.shape) == 2, "mm requires two matrices")
        return funcs[torch.matmul](input, mat2)

    def dropout(input, p=0.5, training=True, inplace=False):
        require(not training and not inplace, "Expected Dropout in eval mode")
        return input

    def pad(input, pad, mode="constant", value=None):
        return spatial.padding(d, input, pad, mode, value)

    funcs = {
        torch.mm: mm, torch.bmm: lambda input, mat2: d.bmm(input, mat2),
        torch.flatten: _flatten, torch.reshape: lambda input, shape: _reshape(input, shape),
        torch.unsqueeze: unsqueeze, torch.cat: cat, torch.concat: cat,
        torch.sigmoid: lambda input: d.sigmoid(input), F.relu: unary(d.relu),
        torch.relu: unary(d.relu), F.silu: unary(d.silu),
        F.linear: lambda input, weight, bias=None: d.linear(input, weight, bias),
        F.conv1d: spatial.functional(d, 1), F.conv2d: spatial.functional(d, 2),
        F.conv_transpose1d: spatial.functional(d, 1, True), F.conv_transpose2d: spatial.functional(d, 2, True),
        F.pad: pad, torch._C._nn.pad: pad,
        F.layer_norm: layer_norm, F.group_norm: group_norm, F.dropout: dropout,
    }
    methods = {
        "bmm": funcs[torch.bmm], "size": _size, "mm": mm,
        "t": lambda x: mm_transpose(d,x), "unsqueeze": unsqueeze,
        "reshape": _reshape, "view": _reshape, "flatten": _flatten,
        "contiguous": lambda x: x,
        "relu": d.relu, "sigmoid": d.sigmoid,
    }
    extend(d,funcs,methods,causal_mask)
    return funcs, methods


def mm_transpose(d,x):
    require(len(x.shape)<=2, "t() accepts at most two dimensions")
    return d.transpose(x,(1,0)) if len(x.shape)==2 else x


def _module(m, upload, funcs, d, pack, private=False, self_only=False):
    cls = type(m)
    if cls is nn.MultiheadAttention:
        return attention.mha(m, upload, d, pack, self_only=self_only)
    if cls is nn.TransformerEncoderLayer:
        return attention.encoder_layer(m, upload, d, pack, funcs)
    if cls is nn.TransformerEncoder:
        return attention.encoder(m, upload, d, pack, funcs)
    if cls is nn.TransformerDecoderLayer:
        return attention.decoder_layer(m, upload, d, pack, funcs)
    if cls is nn.TransformerDecoder:
        return attention.decoder(m, upload, d, pack, funcs)
    if cls is nn.Transformer:
        return attention.transformer(m, upload, d, pack, funcs)
    if cls in spatial.PAD_MODULES:
        return lambda input: spatial.padding(d, input, m.padding, spatial.PAD_MODULES[cls], getattr(m, "value", None))
    if cls in (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d):
        rank = 1 if cls in (nn.Conv1d, nn.ConvTranspose1d) else 2
        transposed = cls in (nn.ConvTranspose1d, nn.ConvTranspose2d)
        fmt = (rank, m.groups) if transposed else ((1, 0) if rank == 1 else True)
        w = upload(m.weight, fmt)
        b = upload(m.bias)
        if transposed:
            return lambda input, output_size=None: spatial.convolution(
                d, rank, input, w, b, m.stride, m.padding, m.dilation, m.groups, transposed=True,
                output_padding=m.output_padding, output_size=output_size)
        return lambda input: spatial.convolution(
            d, rank, input, w, b, m.stride, m.padding, m.dilation, m.groups, mode=m.padding_mode)
    if cls in (nn.Linear, nn.LayerNorm, nn.GroupNorm):
        w = upload(m.weight, cls is nn.Linear)
        b = upload(m.bias)
        if cls is nn.Linear:
            return lambda x: funcs[F.linear](x, w, b)
        if cls is nn.LayerNorm:
            return lambda x: funcs[F.layer_norm](x, m.normalized_shape, w, b, m.eps)
        return lambda x: funcs[F.group_norm](x, m.num_groups, w, b, m.eps)
    if cls is nn.Embedding:
        require(m.max_norm is None, "Embedding cannot modify weights")
        w = upload(m.weight)
        return lambda x: d.lookup(w, x)
    if cls is nn.RMSNorm:
        w = upload(m.weight)
        return lambda x: funcs[F.rms_norm](x,m.normalized_shape,w,m.eps)
    if cls in (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d):
        require(m.track_running_stats and m.running_mean is not None and m.running_var is not None,
                "BatchNorm requires frozen running statistics")
        mean, var = upload(m.running_mean), upload(m.running_var)
        gain = d.rsqrt(d.scale(var, 1., m.eps))
        if m.affine:
            gain = d.mul(gain, upload(m.weight))
            shift = d.sub(upload(m.bias), d.mul(mean,gain))
        else:
            shift = d.scale(d.mul(mean,gain), -1.)
        def batchnorm(x):
            rank = len(x.shape)
            require(rank in {nn.BatchNorm1d:(2,3),nn.BatchNorm2d:(4,),nn.BatchNorm3d:(5,)}[cls]
                    and x.shape[1] == m.num_features,"BatchNorm input shape")
            shape = (1,m.num_features)+(1,)*(rank-2)
            return d.add(d.mul(x,gain.reshape(*shape)),shift.reshape(*shape))
        return batchnorm
    if cls is nn.MaxPool2d:
        return lambda x: funcs[F.max_pool2d](x,m.kernel_size,m.stride,m.padding,m.dilation,
                                              m.ceil_mode,m.return_indices)
    if cls is nn.AvgPool2d:
        return lambda x: funcs[F.avg_pool2d](x,m.kernel_size,m.stride,m.padding,m.ceil_mode,
                                              m.count_include_pad,m.divisor_override)
    if cls is nn.AdaptiveAvgPool2d:
        return lambda x: funcs[F.adaptive_avg_pool2d](x,m.output_size)
    require(not getattr(m, "inplace", False) or private,
            "In-place activation needs an unshared, freshly computed intermediate")
    if cls is nn.LeakyReLU:
        return lambda x: d.leaky_relu(x,m.negative_slope)
    if cls in (nn.ReLU6,nn.Hardsigmoid,nn.Hardswish):
        return funcs[{nn.ReLU6:F.relu6,nn.Hardsigmoid:F.hardsigmoid,nn.Hardswish:F.hardswish}[cls]]
    if cls in (nn.Identity, nn.Dropout, nn.Dropout2d):
        return lambda x: x
    if cls is nn.Flatten:
        return lambda x: _flatten(x, m.start_dim, m.end_dim)
    if cls is nn.Unflatten:
        return lambda input: funcs[torch.unflatten](input, m.dim, m.unflattened_size)
    if cls is nn.PixelShuffle:
        return lambda input: funcs[F.pixel_shuffle](input, m.upscale_factor)
    if cls is nn.PixelUnshuffle:
        return lambda input: funcs[F.pixel_unshuffle](input, m.downscale_factor)
    if cls in (nn.Upsample, nn.UpsamplingNearest2d, nn.UpsamplingBilinear2d):
        return lambda input: funcs[F.interpolate](input, m.size, m.scale_factor, m.mode,
                                                  m.align_corners, m.recompute_scale_factor)
    if cls is nn.Softmax:
        return lambda x: funcs[F.softmax](x, m.dim)
    if cls is nn.GELU:
        return lambda x: funcs[F.gelu](x, approximate=m.approximate)
    if cls is nn.GLU:
        return lambda x: funcs[F.glu](x, m.dim)
    if cls in (nn.ReLU, nn.Sigmoid, nn.SiLU):
        return funcs[{nn.ReLU: F.relu, nn.Sigmoid: torch.sigmoid, nn.SiLU: F.silu}[cls]]
    raise ValueError(f"Unsupported module {cls.__name__}")


def _private_input(n, graph):
    if len(n.all_input_nodes)!=1:
        return False
    x=n.all_input_nodes[0]
    if len(x.users)!=1:
        return False
    if x.op=='call_module':
        return type(graph.get_submodule(x.target)) in (nn.Linear,nn.Conv1d,nn.Conv2d,
            nn.ConvTranspose1d,nn.ConvTranspose2d,nn.BatchNorm2d,
            nn.BatchNorm1d,nn.BatchNorm3d,nn.GroupNorm,nn.LayerNorm,nn.MaxPool2d)
    return x.op=='call_function' and x.target in (operator.add,torch.add,torch.mul,operator.mul,
        F.linear,F.conv1d,F.conv2d,F.conv_transpose1d,F.conv_transpose2d,F.layer_norm,F.group_norm)


def _private_binary_expands(nodes, d):
    # In particular, export lowers F.normalize to x / denominator.expand_as(x).
    # Keep the actual expansion if its result is shared or used with another tensor.
    functions = (torch.add, torch.sub, torch.mul, torch.div, torch.true_divide,
                 operator.add, operator.sub, operator.mul, operator.truediv)
    for n in nodes:
        if n.op != "call_method" or n.target != "expand_as" or len(n.users) != 1:
            continue
        target = n.args[1] if len(n.args) > 1 else n.kwargs.get("other")
        user = next(iter(n.users))
        if ((user.op == "call_function" and user.target in functions)
                or (user.op == "call_method" and user.target in ("add", "sub", "mul", "div"))):
            a = user.args[0] if user.args else user.kwargs.get("input")
            b = user.args[1] if len(user.args)>1 else user.kwargs.get("other")
            if isinstance(target, fx.Node) and ((a is n and b is target) or (b is n and a is target)):
                yield n, lambda x, other: binary_expand_as(d, x, other)


def _private_kv_repeats(nodes, d):
    # A repeated tensor must appear exactly once, in the key or value slot
    # of a single attention call. The runtime validates shapes on every call.
    def private(value, user):
        return (isinstance(value, fx.Node) and len(value.users) == 1 and
                sum(x is value for x in (*user.args, *user.kwargs.values())) == 1)

    def candidate(t, user):
        if not private(t, user):
            return
        if ((t.op == "call_method" and t.target == "repeat_interleave") or
                (t.op == "call_function" and t.target is torch.repeat_interleave)):
            return t, Interleave.plan
        collapse = ((t.op == "call_method" and t.target in ("reshape", "flatten", "reshape_as")) or
                    (t.op == "call_function" and t.target in (torch.reshape, torch.flatten)))
        if collapse:
            source = t.args[0] if t.args else t.kwargs.get("input")
            if not private(source, t):
                return
            t = source
        if t.op == "call_method" and t.target == "expand":
            return t, private_expand(d, collapse)

    for n in nodes:
        if n.op != "call_function" or n.target is not F.scaled_dot_product_attention:
            continue
        key = n.args[1] if len(n.args)>1 else n.kwargs.get("key")
        value = n.args[2] if len(n.args)>2 else n.kwargs.get("value")
        k, v = candidate(key, n), candidate(value, n)
        if k and v:
            yield k
            yield v


class _CausalMask:
    """One triangle per graph. Avoid retaining a long history's full score matrix."""
    def __init__(self, device):
        self.device = device
        self.value = None

    def __call__(self, m, n):
        if m*n > 1 << 20:
            return self.device.causal_mask(m, n)
        if self.value is None or tuple(self.value.shape) != (m, n):
            self.value = self.device.causal_mask(m, n)
        return self.value


def _transfer(device, t, promote):
    if isinstance(t,torch.Tensor) and t.device.type=='cpu' and t.layout==torch.strided and t.numel():
        if t.dtype in (torch.int32,torch.int64):
            return device.token_ids(t.detach().numpy())
        if t.dtype==torch.bool:
            require(t.ndim>0,"Boolean masks must be non-scalar")
            return BooleanMask(device.tensor(t.float()))
        if promote and t.dtype in (torch.float16,torch.bfloat16):
            return device.tensor(t)
    _validate_tensor(t)
    return device.tensor(t)


def _state(module):
    # .to(), set_() and .data replacement can swap the storage while the
    # Parameter object survives. Track the source tensor layout and storage.
    require(not nn.modules.module._global_forward_hooks and
            not nn.modules.module._global_forward_pre_hooks, "Global forward hooks unsupported")
    require(not torch.is_autocast_enabled("cpu"), "Exit CPU autocast before using K200 inference")
    tracked = list(module.named_parameters(remove_duplicate=False))
    tracked.extend(module.named_buffers(remove_duplicate=False))
    for name,child in module.named_modules():
        require(not child._forward_hooks and not child._forward_pre_hooks,"Forward hooks unsupported")
        tracked.extend((name+'.'+k,t) for k,t in vars(child).items() if isinstance(t,torch.Tensor))
    require(not any(t.is_inference() for _,t in tracked),
            "Construct model weights outside torch.inference_mode() so updates can be tracked")
    return [(k,id(t),t._version,weakref.ref(t.untyped_storage()),t.data_ptr(),t.dtype,t.device,t.storage_offset(),
             tuple(t.shape),t.stride()) for k,t in tracked]


def _trace(model, signature):
    # FX traces into its root even for standard leaf modules. Keep their
    # validation and dynamic control flow out of the symbolic tracer.
    if type(model) in (nn.MultiheadAttention, nn.TransformerEncoder, nn.TransformerEncoderLayer,
                       nn.TransformerDecoderLayer, nn.TransformerDecoder, nn.Transformer,
                       nn.ConvTranspose1d,nn.ConvTranspose2d,
                       nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,nn.RMSNorm,nn.Embedding):
        parent = nn.Module()
        parent.add_module("root", model)
        graph = fx.Graph()
        values = tuple(graph.placeholder(name) for name in signature.parameters)
        graph.output(graph.call_module("root", values))
        return fx.GraphModule(parent, graph)
    return fx.symbolic_trace(model)


class CompiledModule:
    """Fixed eval graph and resident weights. Invoke with host FP32 tensors."""
    def __init__(self, model, device, pack, promote, *, traced=False, fold_bn=True):
        self.promote = promote
        self.model, self.device = model, device
        self.signature = inspect.signature(model.forward)
        self.receipt = None
        for m in model.modules():
            require(not m.training, "Call model.eval() before K200 compilation")
            require(not m._forward_hooks and not m._forward_pre_hooks, "Forward hooks unsupported")
        with _TraceOnly():
            graph = model if traced else _trace(model,self.signature)
        self.state = _state(model)
        self._causal = _CausalMask(device)
        # Some operation closures share the dispatch registry. Keep HBM
        # ownership on this module, independent of registry garbage collection.
        funcs, methods = _ops(device, weakref.proxy(self._causal))
        self.grids = Grids(graph)
        self.ops = (fold_batchnorm(graph,device,lambda t:_transfer(device,t,promote),funcs,pack)
                    if fold_bn else {})
        self.folded = len(self.ops)
        self.nodes = list(graph.graph.nodes)
        self.constants = {}
        weights = {}

        def upload(t, matrix=False):
            if t is None:
                return None
            key = (id(t), matrix if isinstance(matrix,tuple) else bool(pack and matrix))
            if key not in weights:
                w = _transfer(device, t, promote)
                if isinstance(matrix, tuple):
                    weights[key] = spatial.prepare_filter(device, w, *matrix, pack)
                else:
                    weights[key] = device.pack(w) if key[1] else w
            return weights[key]

        for n in self.nodes:
            if n in self.ops:
                continue
            if n.op == "call_module":
                shared = len(n.args)>=3 and n.args[0] is n.args[1] and n.args[0] is n.args[2]
                self.ops[n] = _module(graph.get_submodule(n.target), upload, funcs, device, pack,
                                      _private_input(n, graph), shared)
            elif n.op == "call_function" and n.target in funcs:
                self.ops[n] = funcs[n.target]
            elif n.op == "call_method" and n.target in methods:
                self.ops[n] = methods[n.target]
            elif n.op == "get_attr":
                t = graph
                for name in n.target.split("."):
                    t = getattr(t, name)
                formats = {spatial.weight_format(user,n) for user in n.users}
                matrix = formats.pop() if len(formats)==1 else False
                self.constants[n] = upload(t, matrix)
            elif n.op not in ("placeholder", "output"):
                raise ValueError(f"Unsupported FX node {n.op} {n.target}")
        self.ops.update(_private_kv_repeats(self.nodes, device))
        self.ops.update(_private_binary_expands(self.nodes, device))
        for n in self.grids.resize:
            self.ops[n] = self.grids.operation(n, device)
        device.sync()

    def __call__(self, *args, **kwargs):
        require(not any(m.training for m in self.model.modules()) and _state(self.model) == self.state,
                "Model changed after compilation. Recompile the eval module.")
        d = self.device
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        grid_bytes = 0
        new_grid = False
        if self.grids.resize:
            start_bytes = d.snapshot()["host_to_card_bytes"]
            new_grid = self.grids.prepare(d, bound.arguments)
            grid_bytes = d.snapshot()["host_to_card_bytes"] - start_bytes
        values = self.constants.copy()
        before = d.snapshot()
        inputs = {}
        for n in self.nodes:
            if n.op == "placeholder":
                t = bound.arguments[n.target]
                if (n.target == "output_size" and type(self.model) in (nn.ConvTranspose1d, nn.ConvTranspose2d)
                        and isinstance(t,(tuple,list)) and all(type(v) is int for v in t)):
                    values[n] = tuple(t)
                elif t is None or isinstance(t,(bool,int,float)):
                    values[n]=t
                else:
                    if id(t) not in inputs:
                        inputs[id(t)] = _transfer(d, t, self.promote)
                    values[n] = inputs[id(t)]
        inputs.clear()
        d.sync()
        ready = d.snapshot()
        start = perf_counter()
        for n in self.nodes:
            if n.op in ("placeholder", "get_attr"):
                continue
            argv, kw = fx.node.map_arg((n.args, n.kwargs), values.__getitem__)
            if n.op == "output":
                output = argv[0]
                break
            values[n] = self.ops[n](*argv, **kw)
            for source in n.all_input_nodes:
                if next(reversed(source.users)) is n:
                    del values[source]
        d.sync()
        elapsed = perf_counter() - start
        final = d.snapshot()
        delta = {k: final[k] - ready[k] for k in ("calls", "host_to_card_bytes", "card_to_host_bytes", "peer_bytes")}
        if delta["calls"] < 1 or any(v for k, v in delta.items() if k != "calls"):
            raise RuntimeError(f"Expected resident K200 kernels without intermediate transfers: {delta}")
        def to_host(t):
            if t is None or type(t) in (int,bool,float,str):
                return t
            return torch.from_numpy(t.numpy())
        result = tree_map(to_host, output)
        after = d.snapshot()
        self.receipt = dict(inference=delta, inference_s=elapsed, folded_batchnorm=self.folded,
                            input_bytes=ready["host_to_card_bytes"] - before["host_to_card_bytes"],
                            output_bytes=after["card_to_host_bytes"] - final["card_to_host_bytes"])
        if self.grids.resize:
            self.receipt.update(grid_bytes=grid_bytes, prepared_grid=new_grid)
        return result


def compile_module(module, device, *, pack=True, promote=False, fold_bn=True):
    """Trace an eval module symbolically and upload its frozen FP32 parameters."""
    return CompiledModule(module, device, pack, promote, fold_bn=fold_bn)
