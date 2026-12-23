"""Translate ONNX nodes using input dimensions and integer controls only."""
from collections import Counter
from math import prod

import numpy as np
from onnx import TensorProto as T, defs, helper, numpy_helper

from .__main__ import signature, validate
from .attention import attention, chain, chains, rotary, softmax
from .contractions import einsum, matmul
from .layers import activation, axes, composite_reduce, normalization, reduce, spatial
from .program import Program, Ref, axis, broadcast, require
from .positions import causal_mask, causal_steps
from .sampling import border, conv_transpose, depth_space, resize, stepped_slice, take, tile

COMPOSITE = {"ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSum", "ReduceLogSumExp"}
# Every attribute listed here is either handled or explicitly rejected below.
ATTRS = {
    "Constant": {"value", "value_float", "value_floats", "value_int", "value_ints"},
    "Cast": {"to", "saturate"}, "Gemm": {"alpha", "beta", "transA", "transB"},
    "Einsum": {"equation"},
    "PRelu": set(), "Elu": {"alpha"}, "Softsign": set(), "Softplus": set(), "Mish": set(),
    "Sum": set(), "Mean": set(), "Reciprocal": set(),
    "MatMul": set(), "Add": set(), "Sub": set(), "Mul": set(), "Div": set(), "Neg": set(), "Pow": set(),
    "Relu": set(), "Sigmoid": set(), "Sqrt": set(), "Exp": set(), "Log": set(), "Erf": set(),
    "Tanh": set(), "Gelu": {"approximate"}, "Swish": {"alpha"}, "LeakyRelu": {"alpha"},
    "HardSigmoid": {"alpha", "beta"}, "HardSwish": set(),
    "Sin": set(), "Cos": set(), "Abs": set(), "LogSoftmax": {"axis"},
    "Clip": set(), "Softmax": {"axis"}, "Transpose": {"perm"}, "Concat": {"axis"},
    "Split": {"axis", "num_outputs"}, "Flatten": {"axis"}, "Identity": set(),
    "Reshape": {"allowzero"}, "Expand": set(), "Shape": {"start", "end"}, "Size": set(),
    "Gather": {"axis"}, "Slice": set(), "Squeeze": set(), "Unsqueeze": set(), "Pad": {"mode"},
    "ConstantOfShape": {"value"}, "Equal": set(), "Where": set(), "Tile": set(),
    "Range": set(), "Less": set(),
    "Resize": {"mode", "coordinate_transformation_mode", "nearest_mode", "cubic_coeff_a",
               "exclude_outside", "extrapolation_value", "antialias", "axes", "keep_aspect_ratio_policy"},
    "Conv": {"group", "pads", "dilations", "auto_pad", "strides", "kernel_shape"},
    "ConvTranspose": {"group", "pads", "dilations", "auto_pad", "strides", "kernel_shape",
                      "output_padding", "output_shape"},
    "DepthToSpace": {"blocksize","mode"}, "SpaceToDepth": {"blocksize"},
    "MaxPool": {"kernel_shape", "pads", "strides", "auto_pad", "ceil_mode", "dilations", "storage_order"},
    "AveragePool": {"kernel_shape", "pads", "strides", "auto_pad", "ceil_mode", "dilations", "count_include_pad"},
    "GlobalAveragePool": set(), "ReduceMean": {"axes", "keepdims", "noop_with_empty_axes"},
    "ReduceSum": {"keepdims", "noop_with_empty_axes"},
    "GlobalMaxPool": set(), "ReduceMax": {"axes", "keepdims", "noop_with_empty_axes"},
    "ReduceMin": {"axes", "keepdims", "noop_with_empty_axes"},
    **{op: {"axes", "keepdims", "noop_with_empty_axes"} for op in COMPOSITE},
    "LayerNormalization": {"axis", "epsilon", "stash_type"},
    "RMSNormalization": {"axis", "epsilon", "stash_type"},
    "GroupNormalization": {"epsilon", "num_groups", "stash_type"},
    "InstanceNormalization": {"epsilon"},
    "BatchNormalization": {"epsilon", "momentum", "training_mode"},
    "Attention": {"q_num_heads", "kv_num_heads", "is_causal", "scale", "softcap",
                  "softmax_precision", "qk_matmul_output_mode"},
    "RotaryEmbedding": {"num_heads", "rotary_embedding_dim", "interleaved"},
}
TYPES = (T.FLOAT, T.FLOAT16, T.INT32, T.INT64, T.BOOL)
REDUCTIONS = {"ReduceMean": "mean", "ReduceSum": "sum", "ReduceMax": "amax", "ReduceMin": "amin",
              "GlobalMaxPool": "amax", "GlobalAveragePool": "mean"}


def plan(model):
    graph = model.graph
    require(len(model.opset_import) == 1 and model.opset_import[0].domain == "" and
            13 <= model.opset_import[0].version <= 24, "Expected default ONNX domain, opset 13–24")
    version = model.opset_import[0].version
    require(not graph.sparse_initializer and not model.functions, "Sparse and custom functions unsupported")
    require(graph.output and graph.node, "Expected a nonempty graph")
    for value in [*graph.input, *graph.value_info]:
        require(value.type.tensor_type.elem_type in TYPES, f"{value.name}: unsupported tensor type")
    for out in graph.output:
        require(out.type.tensor_type.elem_type == T.FLOAT, f"{out.name}: expected FP32 output")
    for weight in graph.initializer:
        require(weight.data_type in TYPES, f"{weight.name}: unsupported initializer type")
    steps = []
    for node in graph.node:
        op = node.op_type
        require(not node.domain and op in ATTRS, f"Unsupported ONNX operator {node.domain}/{op}")
        require(defs.has(op, version, ""), f"{op}: unavailable at opset {version}")
        schema = defs.get_schema(op, version, "")
        require(not schema.deprecated, f"{op}: deprecated at opset {version}")
        require(schema.min_input <= len(node.input) <= schema.max_input and
                schema.min_output <= len(node.output) <= schema.max_output, f"{op}: invalid arity")
        require(all(node.input[:schema.min_input]), f"{op}: missing required input")
        outputs = list(node.output)
        while outputs and not outputs[-1]:
            outputs.pop()
        require(outputs and outputs[0], f"{op}: missing output")
        require(len(outputs) == 1 or op in ("Split", "LayerNormalization", "Attention"),
                f"{op}: optional outputs unsupported")
        require(op != "Split" or all(outputs), "Split: all outputs must be named")
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        require(attrs.keys() <= ATTRS[op] and attrs.keys() <= schema.attributes.keys(),
                f"{op}: unsupported attributes for opset {version}")
        require(all(k in attrs for k, v in schema.attributes.items() if v.required),
                f"{op}: missing required attribute")
        if op == "Attention" and len(node.input) == 7 and node.input[6]:
            require(not any(node.input[4:6]) and not any(outputs[1:3]),
                    "Attention: external lengths cannot be combined with past or present KV")
        require(op != "BatchNormalization" or not attrs.get("training_mode"), "unsupported training mode")
        require(op != "Cast" or attrs["to"] in (T.FLOAT, T.INT32, T.INT64, T.BOOL), "Cast: unsupported target")
        steps.append((op, tuple(node.input), attrs, tuple(outputs)))
    if any(op in ("Range","Less") for op, *_ in steps):
        controls = list(causal_steps(steps,(o.name for o in graph.output)))
    else:
        controls = steps
    require(all(op not in ("Range","Less") and not (op=="Cast" and a["to"]==T.BOOL)
                for op,_,a,_ in controls), "Range/Less/boolean Cast require a CLIP causal mask pattern")
    return steps


def constant(attrs):
    require(len(attrs) == 1, "Constant: expected a single value")
    key, value = next(iter(attrs.items()))
    if key == "value":
        require(value.data_type in TYPES, "Constant: unsupported type")
        return numpy_helper.to_array(value)
    return np.asarray(value, dtype=np.float32 if key.startswith("value_float") else np.int64)


def control(x, rank=1):
    require(isinstance(x, np.ndarray) and x.dtype in (np.int64, np.int32) and
            x.ndim == rank and x.size <= 64, "expected a small integer dimension or axis vector")
    return x.tolist()


def adjusted_shape(old, sizes, allow_zero):
    require(allow_zero in (0, 1), "Reshape: invalid allowzero")
    shape = []
    for i, size in enumerate(sizes):
        if size == 0 and not allow_zero:
            require(i < len(old), "Reshape: missing source for zero dimension")
            size = old[i]
        require(size == -1 or size > 0, "Reshape: empty or invalid dimension")
        shape.append(size)
    require(shape.count(-1) <= 1, "Reshape: multiple inferred dimensions")
    if -1 in shape:
        shape[shape.index(-1)] = prod(old) // -prod(shape)
    require(prod(shape) == prod(old), f"Reshape: element count changed from {old} to {shape}")
    return tuple(shape)


def slices(inputs):
    x, starts, ends = inputs[:3]
    starts, ends = control(starts), control(ends)
    dims = control(inputs[3]) if len(inputs) > 3 and inputs[3] is not None else range(len(starts))
    steps = control(inputs[4]) if len(inputs) > 4 and inputs[4] is not None else [1]*len(starts)
    require(isinstance(x, Ref) or all(step == 1 for step in steps),
            "Slice: integer views require unit steps")
    require(len(dims) == len(starts) == len(ends) == len(steps) and all(t != 0 for t in steps),
            "Slice: require matching bounds and nonzero steps")
    for dim, begin, end, step in zip(axes(dims, len(x.shape)), starts, ends, steps):
        yield dim, *slice(begin, end, step).indices(x.shape[dim])


def reshape(p, x, shape):
    if isinstance(x, Ref):
        return p.view(x, shape)
    require(x.size <= (1 << 20) and x.dtype in (np.int32, np.int64) and x.flags.c_contiguous,
            "integer layout changes must be contiguous index views")
    return x.reshape(shape)


def constant_of_shape(p, dims, attrs):
    shape = tuple(control(dims))
    require(all(s >= 0 for s in shape), "ConstantOfShape: negative dimension")
    value = np.array([0], np.float32)
    if "value" in attrs:
        value = numpy_helper.to_array(attrs["value"])
    require(value.shape == (1,), "ConstantOfShape: expected a one-element vector")
    if value.dtype == np.float32:
        out = p.emit("full",shape,(),shape,value.item(),setup=True)
        p.weights.add(out)
        return out
    require(value.dtype in (np.int64,np.int32) and len(shape) <= 1 and prod(shape) <= 64,
            "ConstantOfShape: integer fill is limited to shape vectors")
    return np.full(shape, value.item(), value.dtype)


def shape_select(op, xs):
    require(all(isinstance(t,np.ndarray) and t.ndim <= 1 and t.size <= 64 for t in xs),
            f"{op}: expected small shape vectors")
    a,b = xs[-2:]
    require(a.dtype == b.dtype and a.dtype in (np.int32,np.int64),
            f"{op}: expected matching integer dimensions")
    if op == "Equal":
        return np.asarray(a==b)
    require(xs[0].dtype == np.bool_, "Where: expected boolean shape condition")
    return np.where(xs[0],a,b)


def shape_arithmetic(op, x, y):
    """Scalar/vector shape formulas only, e.g. PyTorch's exported chunk boundaries."""
    require(x.dtype == y.dtype and x.ndim <= 1 and y.ndim <= 1 and
            max(x.size, y.size) <= 64, "expected integer shape operands")
    u, v = np.broadcast_arrays(x, y)
    result = []
    for i, j in zip(u.flat, v.flat):
        a, b = int(i), int(j)
        if op == "Div":
            require(b != 0, "division by zero in dimension formula")
            z = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        elif op == "Mul":
            z = a * b
        else:
            z = a + b if op == "Add" else a - b
        require(np.iinfo(x.dtype).min <= z <= np.iinfo(x.dtype).max, "dimension formula overflow")
        result.append(z)
    return np.asarray(result, dtype=x.dtype).reshape(u.shape)


def layout(p, op, inputs, a):
    x = inputs[0]
    rank = len(x.shape)
    if op == "Shape":
        return np.asarray(x.shape[slice(a.get("start"), a.get("end"))], dtype=np.int64)
    if op == "Size":
        return np.asarray(prod(x.shape), dtype=np.int64)
    if op == "Identity":
        return x
    if op == "Cast":
        if a["to"] == T.FLOAT:
            if not isinstance(x, Ref):
                require(x.size == 1, "Cast: expected a scalar head dimension")
                key = ("dimension",x.shape,int(x.item()))
                if key not in p.transforms:
                    out = p.emit("full", x.shape, (), x.shape, float(x.item()), setup=True)
                    p.weights.add(out)
                    p.transforms[key] = out
                return p.transforms[key]
            # The explicit FP16 input transfer performs the cast on device.
            return x
        require(isinstance(x, np.ndarray) and x.ndim < 2 and x.size <= 64,
                "Cast: integer shape controls only")
        dtype = np.int64 if a["to"] == T.INT64 else np.int32
        return x.astype(dtype)
    if op == "Concat":
        if isinstance(x, Ref):
            require(all(isinstance(t, Ref) for t in inputs), "Concat: mixed types")
            return p.concat(inputs, a["axis"])
        require(axis(a["axis"], rank) == 0 and rank == 1 and
                all(isinstance(t, np.ndarray) and t.dtype == x.dtype and t.ndim == 1 for t in inputs)
                and sum(t.size for t in inputs) <= 64, "unsupported integer Concat")
        return np.concatenate(inputs)
    if op == "Gather":
        dim = axis(a.get("axis", 0), rank)
        if isinstance(x, Ref):
            return take(p, x, dim, inputs[1])
        require(dim == 0, "Gather: integer table requires axis 0")
        ids = inputs[1]
        require(x.ndim == 1 and x.size <= 64 and isinstance(ids, np.ndarray) and
                ids.ndim < 2 and ids.size <= 64, "unsupported integer Gather")
        return np.asarray(np.take(x, ids, axis=0))
    if op == "Slice":
        for dim, begin, end, step in slices(inputs):
            if isinstance(x, Ref):
                x = stepped_slice(p, x, dim, begin, end, step)
            else:
                require(x.ndim == 1 and x.size <= 64, "unsupported integer Slice")
                x = x[begin:end]
        return x
    if op == "Reshape":
        return reshape(p, x, adjusted_shape(x.shape, control(inputs[1]), a.get("allowzero", 0)))
    if op == "Squeeze":
        if len(inputs) == 1 or inputs[1] is None:
            dims = [i for i, n in enumerate(x.shape) if n == 1]
        else:
            dims = axes(control(inputs[1]), rank)
        require(all(x.shape[i] == 1 for i in dims), "Squeeze: non-singleton dimension")
        return reshape(p, x, tuple(n for i, n in enumerate(x.shape) if i not in dims))
    if op == "Unsqueeze":
        dims = control(inputs[1])
        size = rank + len(dims)
        dims = axes(dims, size)
        old = iter(x.shape)
        return reshape(p, x, tuple(1 if i in dims else next(old) for i in range(size)))
    raise ValueError(f"unsupported layout {op}")


def split(p, inputs, attrs, count):
    x = inputs[0]
    dim = axis(attrs.get("axis", 0), len(x.shape))
    length = x.shape[dim]
    if len(inputs) > 1 and inputs[1] is not None:
        require("num_outputs" not in attrs, "Split: both split and num_outputs set")
        sizes = control(inputs[1])
    else:
        if "num_outputs" in attrs:
            require(attrs["num_outputs"] == count, "Split: incorrect num_outputs")
        else:
            require(length % count == 0, "Split: unequal parts require explicit lengths or num_outputs")
        chunk = (length + count - 1) // count
        sizes = [chunk] * (count-1) + [length - (count-1)*chunk]
    require(len(sizes) == count and min(sizes) > 0 and sum(sizes) == length, "invalid Split sizes")
    offset, ys = 0, []
    for n in sizes:
        ys.append(p.slice(x, dim, offset, offset+n))
        offset += n
    return tuple(ys)


def lower(p, op, xs, a, count, *, fold_conv=False, opset=23):
    if op in ("Shape", "Size", "Cast", "Identity", "Concat", "Gather", "Slice",
              "Reshape", "Squeeze", "Unsqueeze"):
        return (layout(p, op, xs, a),)
    x = xs[0]
    require(isinstance(x, Ref), f"{op}: integer input is not a dimension or index")
    rank = len(x.shape)
    if op == "Resize":
        return (resize(p, xs, a),)
    if op == "Tile":
        return (tile(p, x, control(xs[1])),)
    if op == "Split":
        return split(p, xs, a, count)
    if op == "Expand":
        return (p.expand(x, broadcast(x.shape, tuple(control(xs[1])))),)
    if op == "Pad":
        mode = a.get("mode", b"constant")
        require(mode in (b"constant", b"reflect", b"edge") or (mode == b"wrap" and opset >= 19),
                "Pad: unsupported mode or opset")
        dims = axes(control(xs[3]), rank) if len(xs) > 3 and xs[3] is not None else tuple(range(rank))
        pads = control(xs[1])
        require(len(pads) == 2*len(dims), "Pad: invalid pads")
        fill = 0.0
        if len(xs) > 2 and xs[2] is not None:
            require(xs[2] in p.const_scalars, "Pad: scalar initializer required")
            fill = p.const_scalars[xs[2]]
        for i, d in enumerate(dims):
            left, right = pads[i], pads[i+len(dims)]
            x = (p.pad(x, d, left, right, fill) if mode == b"constant" else
                 border(p, x, d, left, right, mode))
        return (x,)
    if op in REDUCTIONS or op in COMPOSITE:
        if op.startswith("Global"):
            require(rank >= 3, f"{op}: missing spatial dimensions")
            dims = tuple(range(2, rank))
        else:
            dims = control(xs[1]) if len(xs) > 1 and xs[1] is not None else a.get("axes", ())
        keep, noop = a.get("keepdims", 1), a.get("noop_with_empty_axes", 0)
        require(keep in (0, 1) and noop in (0, 1), f"{op}: invalid reduction flags")
        if not dims and not noop:
            dims = tuple(range(rank))
        if op in COMPOSITE:
            return (composite_reduce(p, op, x, dims, keep),)
        return (reduce(p, REDUCTIONS[op], x, dims, keep),)
    if op == "RotaryEmbedding":
        require(all(isinstance(v, Ref) for v in xs[:3]), "RotaryEmbedding: invalid inputs")
        return (rotary(p, xs, a),)
    if op == "Attention":
        require(all(v is None or isinstance(v, Ref) for v in xs[:6]),
                "Attention: expected FP32 operands and FP32 or boolean mask")
        lengths = xs[6] if len(xs) == 7 else None
        if lengths is not None:
            require(isinstance(lengths, np.ndarray) and lengths.dtype == np.int64 and
                    lengths.ndim == 1 and 0 < lengths.size <= 64,
                    "Attention: nonpad_kv_seqlen must be an INT64 vector of up to 64 lengths")
            # Like a Reshape control, these integers specialize the device plan.
            # The session compares their exact bytes before reusing it.
            lengths = tuple(lengths.tolist())
        return attention(p, xs[:6], a, count, opset=opset, lengths=lengths)[:count]
    require(all(v is None or isinstance(v, Ref) for v in xs), f"{op}: expected FP32 inputs")
    if op == "_AttentionChain":
        return (chain(p, xs, **a),)
    if op.endswith("Normalization"):
        return normalization(p, op, xs, a, count, fold_conv=fold_conv)
    if op in ("AveragePool", "MaxPool", "Conv"):
        return (spatial(p, op, xs, a),)
    if op == "ConvTranspose":
        return (conv_transpose(p,xs,a),)
    if op in ("DepthToSpace","SpaceToDepth"):
        return (depth_space(p,op,x,a),)
    if op == "Transpose":
        return (p.transpose(x, a.get("perm", list(reversed(range(rank))))),)
    if op == "Flatten":
        k = a.get("axis", 1)
        require(-rank <= k <= rank, "Flatten: axis out of range")
        k = k if k >= 0 else k+rank
        return (p.view(x, (prod(x.shape[:k]), prod(x.shape[k:]))),)
    if op == "Einsum":
        return (einsum(p, xs, a["equation"]),)
    if op == "MatMul":
        return (matmul(p, x, xs[1]),)
    if op == "Gemm":
        w = xs[1]
        require(rank == len(w.shape) == 2, "Gemm: expected matrices")
        if a.get("transA", 0):
            x = p.transpose(x, (1, 0))
        if a.get("transB", 0):
            w = p.transpose(w, (1, 0))
        y = p.scale(matmul(p, x, w), a.get("alpha", 1.0))
        if len(xs) == 3 and xs[2] is not None:
            require(broadcast(xs[2].shape, y.shape) == y.shape, "Gemm: invalid bias broadcast")
            y = p.binary("add", y, p.scale(xs[2], a.get("beta", 1.0)))
        return (y,)
    if op in ("Add", "Sub", "Mul", "Div"):
        return (p.binary(op.lower(), x, xs[1]),)
    if op in ("Sum", "Mean"):
        for operand in xs[1:]:
            x = p.binary("add", x, operand)
        return (p.scale(x, 1./len(xs)) if op == "Mean" else x,)
    if op in ("Relu", "Sigmoid", "Tanh", "Sqrt", "Exp", "Log", "Erf", "Abs", "Cos", "Sin"):
        return (p.unary(op.lower(), x),)
    if op in ("Reciprocal", "Pow"):
        exponent = -1. if op == "Reciprocal" else p.const_scalars.get(xs[1])
        if exponent == -1.:
            return (p.binary("div", p.upload(np.array(1., np.float32), True), x),)
        powers = {2.: "square", .5: "sqrt", -.5: "rsqrt"}
        require(exponent in powers, "Pow: expected scalar FP32 exponent 2, 0.5, -0.5 or -1")
        return (p.unary(powers[exponent], x),)
    if op == "Neg":
        return (p.scale(x, -1.0),)
    if op == "PRelu":
        slope = xs[1]
        require(broadcast(x.shape, slope.shape) == x.shape, "PRelu: invalid slope broadcast")
        neg = p.unary("relu", p.scale(x, -1.))
        return (p.binary("sub", p.unary("relu", x), p.binary("mul", slope, neg)),)
    if op in ("Gelu", "LeakyRelu", "Swish", "HardSigmoid", "HardSwish",
              "Softplus", "Softsign", "Elu", "Mish"):
        return (activation(p, op, x, a),)
    if op == "Clip":
        limits = [-float(np.finfo(np.float32).max), float(np.finfo(np.float32).max)]
        for i, v in enumerate(xs[1:]):
            if v is not None:
                require(v in p.const_scalars, "Clip: scalar initializer bounds required")
                limits[i] = p.const_scalars[v]
        require(limits[0] <= limits[1], "Clip: invalid bounds")
        return (p.unary("clip", x, *limits),)
    if op == "Softmax":
        return (softmax(p, x, a.get("axis", -1)),)
    if op == "LogSoftmax":
        dims = (axis(a.get("axis", -1), rank),)
        centered = p.binary("sub", x, reduce(p, "amax", x, dims, True))
        total = reduce(p, "sum", p.unary("exp", centered), dims, True)
        return (p.binary("sub", centered, p.unary("log", total)),)
    raise ValueError(f"unsupported ONNX operator {op}")


def compile_program(model, steps, feeds, pack, *, fold_bn=False):
    p = Program(pack)
    sig, symbols = signature(model.graph), {}
    validate(feeds, sig["inputs"], symbols)
    values, half, masks = {}, set(), set()
    shapes, int_constants, direct_ids, empty_float = set(), set(), set(), set()
    index_inputs = {}

    def bind(name, data, constant_input):
        require(name not in values, f"duplicate tensor {name}")
        if constant_input and data.dtype == np.float32 and data.shape == (0,):
            # Older exporters encode omitted Resize ROI/scales as empty tensors.
            empty_float.add(name)
            values[name] = None
            return
        if data.dtype == np.float16:
            half.add(name)
        if data.dtype in (np.int64, np.int32):
            direct_ids.add(name)
            if constant_input:
                int_constants.add(name)
        values[name] = p.upload(data, constant_input)
        if not constant_input:
            if isinstance(values[name], Ref):
                p.input_names[values[name]] = name
            else:
                index_inputs[name] = name
        if data.dtype == np.bool_:
            masks.add(name)
            values[name] = p.emit("mask_bias", data.shape, (values[name],), True, setup=True)

    for w in model.graph.initializer:
        bind(w.name, numpy_helper.to_array(w), True)
    for name, array in feeds.items():
        bind(name, array, False)
    output_names = tuple(o.name for o in model.graph.output)
    # A public or shared activation must retain the original convolution.
    # Do not emit a second, numerically different convolution in that case.
    exclusive = set()
    if fold_bn:
        uses = Counter(n for _, names, _, _ in steps for n in names)
        uses.update(output_names)
        exclusive = {out[0] for op, _, _, out in steps if op == 'Conv' and uses[out[0]] == 1}
    if any(op in ("Range","Less") for op,*_ in steps):
        steps = list(causal_steps(steps,output_names))
    for op, names, attrs, outputs in chains(steps,output_names):
        if op == "Constant":
            bind(outputs[0], constant(attrs), True)
            continue
        require(all(not name or name in values for name in names), f"{op}: missing input")
        require(all(n not in empty_float or (op=="Resize" and i in (1,2)) for i,n in enumerate(names)),
                f"{op}: unsupported empty input")
        require(not half.intersection(names) or (op == "Cast" and attrs["to"] == T.FLOAT),
                f"{op}: FP16 data requires explicit Cast to FLOAT")
        require(all(n not in masks or (op == "Attention" and i == 3) for i, n in enumerate(names)),
                f"{op}: boolean input must be a direct Attention mask")
        xs = [values[name] if name else None for name in names]
        integer = isinstance(xs[0], np.ndarray)
        dims = bool(shapes.intersection(names)) and all(
            not n or n in shapes or n in int_constants for n in names)
        if op == "Gather" and not integer:
            require(names[1] in direct_ids, "Gather: expected direct token index input")
            if names[1] in int_constants:
                # Exporters commonly select the last hidden state with -1.
                # Only an immutable index can be normalized at plan time.
                ids = xs[1]
                size = xs[0].shape[axis(attrs.get("axis", 0), len(xs[0].shape))]
                require(0 < ids.size <= 1 << 20, "Gather: invalid index count")
                if ids.min() < 0:
                    require(ids.min() >= -size and ids.max() < size, "Gather: out-of-range indices")
                    key = ("gather_indices", names[1], size)
                    if key not in p.transforms:
                        p.transforms[key] = np.asarray(ids % size, dtype=np.int32)
                    xs[1] = p.transforms[key]
        if op == "RotaryEmbedding" and len(names) == 4 and names[3]:
            require(names[3] in direct_ids, "RotaryEmbedding: expected direct position input")
        if op == "Attention" and len(names) == 7 and names[6]:
            require(names[6] in direct_ids, "Attention: expected direct KV lengths")
        if op == "Cast" and integer and attrs["to"] == T.FLOAT:
            require(dims, "Cast to FLOAT requires a shape dimension or floating input")
        if op == "_CausalMask":
            require(all(n in shapes or n in int_constants for n in names[:5]),
                    "causal Range: require constant or shape-derived dimensions")
            ys = (causal_mask(p,xs),)
        elif op == "Slice" and integer and xs[0].ndim>1:
            require(names[0] in int_constants and xs[0].size<=(1<<20) and
                    all(not n or n in shapes or n in int_constants for n in names[1:]),
                    "expected constant position table and shape-derived bounds")
            t = xs[0]
            for d,start,end,_ in slices(xs):
                t = t[(slice(None),)*d+(slice(start,end),)]
            require(t.flags.c_contiguous and t.size, "expected a nonempty contiguous position view")
            direct_ids.add(outputs[0])
            ys = (t,)
        elif op == "ConstantOfShape":
            require(names[0] in shapes or names[0] in int_constants,
                    "ConstantOfShape: expected shape metadata")
            ys = (constant_of_shape(p,xs[0],attrs),)
        elif op in ("Equal", "Where"):
            require(dims, f"{op}: only shape formulas may use integer conditions")
            ys = (shape_select(op,xs),)
        elif op in ("Add", "Sub", "Mul", "Div") and integer:
            require(dims and isinstance(xs[1], np.ndarray),
                    f"{op}: only shape formulas may use integer arithmetic")
            ys = (shape_arithmetic(op, *xs),)
        else:
            ys = lower(p, op, xs, attrs, len(outputs), opset=model.opset_import[0].version,
                       fold_conv=op == "BatchNormalization" and names[0] in exclusive)
        # Track contiguous views of token/position inputs back to their
        # original feed. Any other value use (including Gather on a shape
        # vector) specializes the plan to the exact integer contents.
        for i, name in enumerate(names):
            if name not in index_inputs:
                continue
            source = index_inputs[name]
            if i == 0 and op in ("Identity", "Reshape", "Squeeze", "Unsqueeze"):
                index_inputs[outputs[0]] = source
            elif (op == "Gather" and i == 1 and not integer) or (op == "RotaryEmbedding" and i == 3):
                p.input_names[p.ids[id(xs[i])][1]] = source
            elif op not in ("Shape", "Size"):
                p.control_names.add(source)
        for name, ref in zip(outputs, ys, strict=True):
            if name:
                require(name not in values, f"duplicate output {name}")
                values[name] = ref
                if op in ("Shape", "Size") or (isinstance(ref, np.ndarray) and (dims or op == "ConstantOfShape")):
                    shapes.add(name)
                if op in ("Identity","Reshape","Squeeze","Unsqueeze") and names[0] in direct_ids:
                    # Treat a contiguous view of the same ID buffer as direct input.
                    direct_ids.add(name)
                    if names[0] in int_constants and all(not n or n in int_constants for n in names):
                        int_constants.add(name)
    for out in model.graph.output:
        x = values.get(out.name)
        require(isinstance(x, Ref) and out.name not in half | masks, f"{out.name}: expected resident FP32 output")
        p.outputs[out.name] = x
    # Check output dimensions and all symbolic constraints before device setup.
    # The views carry no tensor payload, only shape, dtype and zero strides.
    specs = {k: np.broadcast_to(np.float32(0), x.shape) for k, x in p.outputs.items()}
    validate(specs, sig["outputs"], symbols)
    return p
