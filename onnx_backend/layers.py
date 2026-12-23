"""ONNX reductions, normalizations, convolutions and pooling."""
from math import isfinite, prod, sqrt

import numpy as np
from onnx import TensorProto

from .program import axis, broadcast, require


def axes(values, rank):
    dims = tuple(axis(v, rank) for v in values)
    require(len(dims) == len(set(dims)), "repeated axis")
    return dims


def reduce(p, op, x, dims, keep):
    dims = sorted(axes(dims, len(x.shape)), reverse=True)
    if not dims:
        return x
    # Coalesce consecutive reduction axes into a single device reduction.
    shape = tuple(1 if i in dims else n for i, n in enumerate(x.shape) if keep or i not in dims)
    y = x
    while dims:
        high = low = dims.pop(0)
        while dims and dims[0] == low-1:
            low = dims.pop(0)
        blocks = (prod(y.shape[:low]), prod(y.shape[low:high+1]), prod(y.shape[high+1:]))
        # Reducing a contiguous tail as a matrix avoids a transpose.
        data = blocks[:2] if blocks[2] == 1 else blocks
        reduced = p.emit(op, (blocks[0], 1, *data[2:]), (p.view(y, data),), 1, True)
        y = p.view(reduced, (*y.shape[:low], *y.shape[high+1:]))
    return p.view(y, shape)


def composite_reduce(p, op, x, dims, keep):
    """Apply pre- and post-operations also for noop_with_empty_axes."""
    if op == "ReduceLogSumExp":
        if not dims:
            return x
        maximum = reduce(p, "amax", x, dims, True)
        # Subtract a finite shift even when every entry in a row is -inf.
        limit = float(np.finfo(np.float32).max)
        maximum = p.unary("clip", maximum, -limit, limit)
        shifted = p.binary("sub", x, maximum)
        total = reduce(p, "sum", p.unary("exp", shifted), dims, keep)
        return p.binary("add", p.unary("log", total), p.view(maximum, total.shape))
    if op == "ReduceL1":
        x = p.unary("abs", x)
    if op in ("ReduceL2", "ReduceSumSquare"):
        x = p.unary("square", x)
    result = reduce(p, "sum", x, dims, keep)
    if op == "ReduceL2":
        return p.unary("sqrt", result)
    if op == "ReduceLogSum":
        return p.unary("log", result)
    return result


def _bn_step(p, op, operands, *params, static=True):
    """Share setup tensors only when all source refs and scalar options match."""
    key = ("batchnorm", op, operands, params)
    if static and key in p.transforms:
        return p.transforms[key]
    ref = p.emit(op, operands[0].shape, operands, *params, setup=static)
    if static:
        p.transforms[key] = ref
        p.weights.add(ref)
    return ref


def _fold_conv(p, x, gain, shift, mean):
    """Fold constant per-output-channel factors before optional weight packing."""
    step = p.calls[x]
    if step.op not in ("conv", "conv2d"):
        return None
    activation, weight, bias = step.operands
    if p.calls[weight].op == "pack":
        weight, = p.calls[weight].operands
    if any(t is not None and t not in p.weights for t in (weight, bias, gain, shift, mean)):
        return None
    channel = p.view(gain, (weight.shape[0], 1, 1, 1))
    scaled = _bn_step(p, "mul", (weight, channel))
    if bias is None:
        centered = _bn_step(p, "scale", (mean,), -1., 0.)
    else:
        centered = _bn_step(p, "sub", (bias, mean))
    delta = _bn_step(p, "mul", (centered, gain))
    offset = _bn_step(p, "add", (delta, shift))
    p.rewrites["conv_batchnorm"] += 1
    return p.emit(step.op, x.shape, (activation, p.weight(scaled), offset), *step.params)


def normalization(p, op, inputs, a, output_count, *, fold_conv=False):
    x, w = inputs[:2]
    bias = inputs[2] if len(inputs) > 2 else None
    eps = a.get("epsilon", 1e-5)
    require(eps > 0 and isfinite(eps) and a.get("stash_type", TensorProto.FLOAT) == TensorProto.FLOAT,
            f"{op}: require positive epsilon and FP32 stash type")
    rank = len(x.shape)
    if op in ("LayerNormalization", "RMSNormalization"):
        k = axis(a.get("axis", -1), rank)
        tail = x.shape[k:]
        require(all(t is None or broadcast(t.shape, x.shape) == x.shape for t in (w, bias)),
                f"{op}: scale or bias shape mismatch")
        if output_count == 1 and w.shape == tail and (bias is None or bias.shape == tail):
            dim = prod(tail)
            data = p.view(x, (*x.shape[:k], dim))
            weight = p.view(w, (dim,))
            if op == "LayerNormalization":
                b = None if bias is None else p.view(bias, (dim,))
                y = p.emit("norm", data.shape, (data, weight, b), eps)
            else:
                y = p.emit("rms_norm", data.shape, (data, weight), eps)
            return (p.view(y, x.shape),)
        dims = range(k, rank)
        centered = x
        mean = None
        if op == "LayerNormalization":
            mean = reduce(p, "mean", x, dims, True)
            centered = p.binary("sub", x, mean)
        var = reduce(p, "mean", p.binary("mul", centered, centered), dims, True)
        inv = p.unary("rsqrt", p.scale(var, 1.0, eps))
        y = p.binary("mul", p.binary("mul", centered, inv), w)
        if bias is not None:
            y = p.binary("add", y, bias)
        return (y, mean, inv)[:output_count]
    require(rank >= 2, f"{op}: expected batch and channel axes")
    b, c = x.shape[:2]
    if op == "BatchNormalization":
        require(a.get("training_mode", 0) == 0, "training BatchNormalization unsupported")
        require(all(t.shape == (c,) for t in inputs[1:]), "BatchNormalization: expected channel vectors")
        mean, var = inputs[3:]
        coef_shape = (1, c, *([1] * (rank - 2)))
        # For frozen weights, do the coefficient calculation once on the K200.
        static = var in p.weights and w in p.weights
        adj = _bn_step(p, "scale", (var,), 1.0, eps, static=static)
        inv = _bn_step(p, "rsqrt", (adj,), static=static)
        coef = _bn_step(p, "mul", (w, inv), static=static)
        if static and fold_conv:
            folded = _fold_conv(p, x, coef, bias, mean)
            if folded is not None:
                return (folded,)
        centered = p.binary("sub", x, p.view(mean, coef_shape))
        y = p.binary("mul", centered, p.view(coef, coef_shape))
        return (p.binary("add", y, p.view(bias, coef_shape)),)
    require(rank >= 3, f"{op}: expected at least one spatial dimension")
    groups = c if op == "InstanceNormalization" else a["num_groups"]
    require(groups > 0 and c % groups == 0, f"{op}: invalid group count")
    require(w.shape == bias.shape == (c,), f"{op}: expected channel scale and bias")
    x4 = p.view(x, (b, c, 1, prod(x.shape[2:]))) if rank != 4 else x
    # group_norm takes the integer group count between the tensor arguments.
    y = p.emit("group_norm", x4.shape, (x4, w, bias), groups, eps)
    return (p.view(y, x.shape),)


def spatial(p, op, inputs, a):
    x = inputs[0]
    rank = len(x.shape)
    if rank == 5:
        from .temporal import temporal
        return temporal(p, op, inputs, a)
    require(rank in (3, 4), f"{op}: expected a 1D, 2D or 3D spatial input")
    x4 = x if rank == 4 else p.view(x, (*x.shape[:2], 1, x.shape[2]))
    b, c, h, width = x4.shape
    spatial_rank = rank - 2
    conv = op == "Conv"
    if conv:
        w = inputs[1]
        bias = inputs[2] if len(inputs) > 2 else None
        groups = a.get("group", 1)
        require(len(w.shape) == rank and groups > 0 and w.shape[1]*groups == c and w.shape[0] % groups == 0,
                "Conv: invalid channels or groups")
        require(bias is None or bias.shape == (w.shape[0],), "Conv: bias must be per output channel")
        require(tuple(a.get("kernel_shape", w.shape[2:])) == w.shape[2:], "Conv: kernel shape mismatch")
        filters = w.shape[0]
        w4 = w if rank == 4 else p.view(w, (*w.shape[:2], 1, w.shape[2]))
        kernel = w4.shape[2:]
    else:
        filters = c
        require(a.get("ceil_mode", 0) in (0, 1) and a.get("storage_order", 0) == 0,
                f"{op}: invalid ceil mode or column-major indexing")
        kernel = (1,) * (4 - rank) + tuple(a["kernel_shape"])
    def pair(key):
        return (1,) * (4 - rank) + tuple(a.get(key, [1] * spatial_rank))
    strides = pair("strides")
    dilation = pair("dilations")
    require(all(len(item) == 2 and min(item) > 0 for item in (kernel, strides, dilation)),
            f"{op}: expected positive spatial parameters")
    require(conv or dilation == (1, 1), f"{op}: dilated pools unsupported")
    effective = tuple((k-1)*d+1 for k, d in zip(kernel, dilation))
    auto = a.get("auto_pad", b"NOTSET")
    require(auto in (b"NOTSET", b"VALID", b"SAME_UPPER", b"SAME_LOWER"), f"{op}: invalid auto_pad")
    require(auto == b"NOTSET" or "pads" not in a, f"{op}: both auto_pad and pads set")
    if auto.startswith(b"SAME"):
        total = tuple(max(0, ((s-1)//st)*st+k-s) for s, st, k in zip((h, width), strides, effective))
        before = tuple((v + int(auto == b"SAME_LOWER")) // 2 for v in total)
        after = tuple(v - pad for v, pad in zip(total, before))
    else:
        raw = a.get("pads", [0] * (2 * spatial_rank))
        require(len(raw) == 2*spatial_rank and min(raw) >= 0, f"{op}: invalid pads")
        before = (0,) * (4-rank) + tuple(raw[:spatial_rank])
        after = (0,) * (4-rank) + tuple(raw[spatial_rank:])
    native, corrections = [], []
    for dim, (sz, k, st, l, r) in enumerate(zip((h, width), effective, strides, before, after), 2):
        if a.get("ceil_mode", 0):
            last = (sz+l+r-k+st-1)//st * st
            if last < sz+l:
                r = max(r, last+k-sz-l)
        if l == r and (l < k if conv else l <= k//2):
            native.append(l)
        else:
            if op == "AveragePool" and not a.get("count_include_pad", 0):
                # Explicit zero padding makes the native operator see a full
                # window. Recover the requested valid count one axis at a time.
                count = (sz+l+r-k)//st + 1
                require(0 < count <= 1<<20 and max(k,st) < 65536,
                        "AveragePool: invalid or excessive window count")
                key = ("pool_divisor", dim, sz, l, count, k, st)
                if key not in p.transforms:
                    start = np.arange(count, dtype=np.int64)*st-l
                    valid = np.minimum(start+k, sz)-np.maximum(start, 0)
                    require(valid.min() > 0, "AveragePool: window outside input")
                    scale = (k/valid).astype(np.float32)
                    shape = (count, 1) if dim == 2 else (count,)
                    p.transforms[key] = p.upload(scale.reshape(shape), True)
                corrections.append(p.transforms[key])
            x4 = p.pad(x4, dim, l, r, float("-inf") if op == "MaxPool" else 0.0)
            native.append(0)
    pads = tuple(native)
    h, width = x4.shape[2:]
    oh, ow = tuple((s+2*pad-k)//st+1 for s, pad, st, k in zip((h, width), pads, strides, effective))
    shape = (b, filters, oh, ow)
    if conv:
        require(max(strides) < 64 and max(dilation) < 64 and max(pads) < 65536 and
                all(pad < k for pad, k in zip(pads, effective)), "unsupported Conv parameters")
        packed = p.weight(w4)
        if groups == 1 and dilation == (1, 1) and pads[0] == pads[1] and strides[0] == strides[1]:
            y = p.emit("conv", shape, (x4, packed, bias), strides[0], pads[0])
        else:
            y = p.emit("conv2d", shape, (x4, packed, bias), strides, pads, dilation, groups)
    else:
        include = a.get("count_include_pad", 0)
        require(max(*kernel, *strides) < 65536 and all(pad <= k//2 for pad, k in zip(pads, kernel)),
                "unsupported pool parameters")
        require(include in (0, 1), "invalid count_include_pad")
        y = p.emit("pool2d", shape, (x4,), kernel, strides, pads, op == "MaxPool", bool(include))
        for scale in corrections:
            y = p.binary("mul", y, scale)
            p.rewrites["pool_divisors"] += 1
    return y if rank == 4 else p.view(y, (b, filters, ow))


def activation(p, op, x, a):
    if op == "Softsign":
        return p.binary("div", x, p.scale(p.unary("abs", x), 1., 1.))
    if op in ("Softplus", "Mish"):
        # log1p(exp(x)) without exp overflow on large positive activations.
        residual = p.unary("exp", p.scale(p.unary("abs", x), -1.))
        softplus = p.binary("add", p.unary("relu", x), p.unary("log", p.scale(residual, 1., 1.)))
        return softplus if op == "Softplus" else p.binary("mul", x, p.unary("tanh", softplus))
    if op == "Elu":
        negative = p.scale(p.unary("relu", p.scale(x, -1.)), -1.)
        alpha = a.get("alpha", 1.)
        return p.binary("add", p.unary("relu", x), p.scale(p.unary("exp", negative), alpha, -alpha))
    if op in ("HardSigmoid", "HardSwish"):
        alpha = 1 / 6 if op == "HardSwish" else a.get("alpha", 0.2)
        gate = p.unary("clip", p.scale(x, alpha, a.get("beta", 0.5)), 0.0, 1.0)
        return p.binary("mul", x, gate) if op == "HardSwish" else gate
    if op == "Swish":
        alpha = a.get("alpha", 1.0)
        if alpha == 1:
            return p.unary("silu", x)
        return p.binary("mul", x, p.unary("sigmoid", p.scale(x, alpha)))
    if op == "LeakyRelu":
        return p.unary("leaky_relu", x, a.get("alpha", 0.01))
    if op == "Gelu":
        mode = a.get("approximate", b"none")
        require(mode in (b"none", b"tanh"), "Gelu: expected none or tanh")
        if mode == b"tanh":
            return p.unary("gelu_tanh", x)
        gate = p.unary("erf", p.scale(x, 1 / sqrt(2)))
        return p.binary("mul", x, p.scale(gate, 0.5, 0.5))
    raise ValueError(f"unsupported activation {op}")
