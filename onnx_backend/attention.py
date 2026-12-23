"""Lower ONNX matrix and attention operations to resident device calls."""
from collections import Counter
from math import isfinite, prod, sqrt

from onnx import TensorProto

from .contractions import einsum, matmul, matrix_equation
from .program import Ref, axis, broadcast, require


SCORE_ELEMENTS = 8 << 20  # 32 MiB per FP32 score buffer, before softmax scratch


def chains(steps, outputs):
    """Find unshared attention paths using MatMul or ordered Einsum.

    Fuse before tensor shapes are materialized so a hypothetical full attention
    matrix can exceed the device allocation limit. Side outputs prevent fusion.
    """
    uses = Counter(outputs)
    source = {}
    matches, skip = {}, set()
    for i,(_,names,_,results) in enumerate(steps):
        uses.update(n for n in names if n)
        for n in results:
            if n:
                require(n not in source, f"duplicate output {n}")
                source[n] = i

    def single(name, op, end):
        i = source.get(name)
        if (i is not None and i < end and uses[name] == 1 and i not in matches and i not in skip
                and steps[i][0] == op):
            return i
        return None

    def matrix(i):
        op, names, attrs, _ = steps[i]
        return op == "MatMul" or (op == "Einsum" and len(names) == 2
                                  and matrix_equation(attrs["equation"]) is not None)

    def product(name, end):
        i = source.get(name)
        if i is not None and matrix(i):
            return single(name, steps[i][0], end)
        return None

    def pattern(name, end):
        dot = product(name, end)
        if dot is not None:
            return dot, None, ""
        for op in ("Mul", "Div"):
            scale = single(name, op, end)
            if scale is None:
                continue
            a, b = steps[scale][1]
            dot = product(a, scale)
            if dot is not None:
                return dot, scale, b
            if op == "Mul":
                dot = product(b, scale)
                if dot is not None:
                    return dot, scale, a
        return None

    for i,(op,names,attrs,results) in enumerate(steps):
        if not matrix(i):
            continue
        softmax = single(names[0],"Softmax",i)
        if softmax is None:
            continue
        scores = steps[softmax][1][0]
        mask = ""
        add = single(scores,"Add",softmax)
        if add is not None:
            left,right = steps[add][1]
            match = pattern(left, add)
            if match is not None:
                mask = right
            else:
                match = pattern(right, add)
                mask = left
        else:
            match = pattern(scores, softmax)
        if match is None:
            continue
        dot, scaled, factor = match
        q,k = steps[dot][1]
        scale = None if scaled is None else steps[scaled][0].lower()
        options = dict(scale=scale, softmax_axis=steps[softmax][2].get("axis",-1),
                       score_eq=steps[dot][2].get("equation"), value_eq=attrs.get("equation"))
        matches[i] = ("_AttentionChain",(q,k,names[1],mask,factor),options,results)
        skip.update(j for j in (softmax, dot, scaled, add) if j is not None)
    for i,step in enumerate(steps):
        if i not in skip:
            yield matches.get(i,step)


def softmax(p, x, dim):
    dim = axis(dim, len(x.shape))
    perm = list(range(len(x.shape)))
    perm[-1], perm[dim] = perm[dim], perm[-1]
    return p.transpose(p.unary("masked_softmax", p.transpose(x, perm)), perm)


def chain(p, inputs, scale, softmax_axis, score_eq, value_eq):
    q, kt, v, mask, factor = inputs

    def run(x, bias, multiplier):
        dots = matmul(p,x,kt) if score_eq is None else einsum(p, (x,kt), score_eq)
        if scale is not None:
            dots = p.binary(scale, dots, multiplier)
        if bias is not None:
            dots = p.binary("add", dots, bias)
        prob = softmax(p, dots, softmax_axis)
        return matmul(p,prob,v) if value_eq is None else einsum(p, (prob,v), value_eq)

    if min(len(t.shape) for t in (q,kt,v)) < 2:
        return run(q, mask, factor)
    batches = broadcast(q.shape[:-2],kt.shape[:-2])
    width = kt.shape[-1 if score_eq is None else matrix_equation(score_eq)]
    length = q.shape[-2]
    expected = (*batches,length,width)
    if any(t is not None and broadcast(expected,t.shape) != expected for t in (mask, factor)):
        return run(q, mask, factor)
    if axis(softmax_axis, len(expected)) != len(expected)-1:
        return run(q, mask, factor)
    p.rewrites["attention_chain"] += 1
    if scale is not None:
        p.rewrites["scaled_attention_chain"] += 1
    block = max(1,SCORE_ELEMENTS//(prod(batches)*width))
    if length <= block:
        return run(q, mask, factor)
    head = v.shape[-1 if value_eq is None else matrix_equation(value_eq)]
    require(prod(broadcast(batches,v.shape[:-2])) * length * head <= 1<<28,
            "attention output exceeds 1 GiB")
    require(length <= 1024*block, "attention needs too many query blocks")
    outputs = []
    for start in range(0,length,block):
        stop = min(length,start+block)
        chunk = p.slice(q,-2,start,stop)
        def tile(t):
            if t is not None and len(t.shape) >= 2 and t.shape[-2] == length:
                return p.slice(t, -2, start, stop)
            return t
        outputs.append(run(chunk, tile(mask), tile(factor)))
    p.rewrites["attention_tiles"] += len(outputs)
    return p.concat(outputs,-2)


def _external_bias(p, lengths, width, query_length, start, size, causal, setup):
    """Build one additive FP32 bias tile on the PD, shared across Q heads.

    With a right-aligned external cache, query i can see keys 0..n-L+i.
    The last row thus ends at n-1, so the causal mask covers padding too.
    Noncausal padding needs only a single broadcast row for each sample.
    """
    rows = size if causal else 1
    offsets = tuple(n - query_length + start if causal else n - 1 for n in lengths)
    if min(offsets) >= width - 1:
        return None
    if len(set(offsets)) == 1:
        offsets = offsets[:1]
    key = ("external_bias", offsets, rows, width)
    if setup and key in p.transforms:
        return p.transforms[key]

    def sample(offset):
        # The existing causal kernel takes a nonnegative offset. Prepend
        # fully blocked rows when the valid cache is shorter than the query.
        empty = min(rows, max(0, -offset))
        if empty:
            shape = (empty, width)
            blocked = p.emit("full", shape, (), shape, float("-inf"), setup=setup)
            if empty == rows:
                return blocked
        visible = (rows-empty, width)
        bias = p.emit("causal_mask", visible, (), *visible, offset+empty, setup=setup)
        if not empty:
            return bias
        return p.emit("concat", (rows, width), (blocked, bias), 0, setup=setup)

    by_offset = {offset: sample(offset) for offset in dict.fromkeys(offsets)}
    if len(offsets) == 1:
        out = by_offset[offsets[0]]
    else:
        parts = tuple(by_offset[offset] for offset in offsets)
        joined = p.emit("concat", (len(parts)*rows, width), parts, 0, setup=setup)
        out = p.view(joined, (len(parts), 1, rows, width))
    if setup:
        p.transforms[key] = out
    return out


def attention(p, inputs, a, results=4, *, opset=23, lengths=None):
    q, k, v, mask, pk, pv = (*inputs, *([None] * (6 - len(inputs))))
    require(len(q.shape) == len(k.shape) == len(v.shape) in (3, 4),
            "Attention: Q, K, V must all be rank 3 or all rank 4")
    require((pk is None) == (pv is None), "Attention: past key and value must be paired")
    require(a.get("softmax_precision", TensorProto.FLOAT) == TensorProto.FLOAT,
            "Attention: only FP32 softmax is supported")
    flatten = len(q.shape) == 3
    if flatten:
        def split(x, heads):
            b, length, hidden = x.shape
            require(heads > 0 and hidden % heads == 0, "Attention: invalid head count")
            x = p.view(x, (b, length, heads, hidden // heads))
            return p.transpose(x, (0, 2, 1, 3))
        q = split(q, a.get("q_num_heads", 0))
        k = split(k, a.get("kv_num_heads", 0))
        v = split(v, a.get("kv_num_heads", 0))
    b, h, length, dim = q.shape
    nk, width = k.shape[1:3]
    vdim = v.shape[-1]
    require(k.shape == (b, nk, width, dim) and v.shape[:3] == k.shape[:3] and h % nk == 0,
            "Attention: incompatible batch, sequence, head count or head size")
    require(a.get("q_num_heads", h) == h and a.get("kv_num_heads", nk) == nk,
            "Attention: inconsistent head counts")
    past = 0
    if pk is not None:
        require(len(pk.shape) == 4 and pk.shape[:2] == (b, nk) and pk.shape[3] == dim and
                pv.shape == (*pk.shape[:3], vdim), "Attention: invalid past key/value shapes")
        past = pk.shape[2]
        k, v = p.concat((pk, k), 2), p.concat((pv, v), 2)
        width += past
    # A single KV head serves consecutive Q heads by folding them into M.
    # Neither K nor V needs a repeat-interleave allocation for GQA/MQA.
    count = b * nk
    factor = a.get("scale", 1.0 / sqrt(dim))
    require(isfinite(factor) and factor >= 0, "Attention: invalid scaling factor")
    cap = a.get("softcap", 0)
    require(isfinite(cap) and cap >= 0, "Attention: invalid softcap")
    causal = a.get("is_causal", 0)
    require(causal in (0, 1), "Attention: invalid is_causal")
    mode = a.get("qk_matmul_output_mode", 0)
    require(0 <= mode <= 3, "Attention: invalid debug mode")
    if lengths is not None:
        require(opset >= 24 and pk is None and len(lengths) == b and
                0 <= min(lengths) and max(lengths) <= width,
                "Attention: expected one length per batch item within the external KV cache")
        p.rewrites["attention_external"] += 1
    if mask is not None:
        require(isinstance(mask, Ref) and mask.shape, "Attention: expected a mask with a key axis")
        columns = mask.shape[-1]
        expected = (b,h,length,columns)
        require((columns == width or (opset >= 24 and columns < width)) and
                (lengths is None or columns >= max(lengths)) and
                broadcast(mask.shape, expected) == expected, "Attention: invalid mask extent")
    # The fourth output exposes every score, including the unused tail.
    # Otherwise trim K and V before scaling and before both contractions.
    if lengths is not None and results < 4:
        live = max(1, max(lengths))
        if live < width:
            p.rewrites["attention_skipped_scores"] += b*h*length*(width-live)
            k, v = p.slice(k,2,0,live), p.slice(v,2,0,live)
            width = live
    if mask is not None and columns != width:
        if columns > width:
            mask = p.slice(mask,-1,0,width)
        else:
            mask = p.pad(mask,-1,0,width-columns,float("-inf"))
            p.rewrites["attention_mask_pad"] += 1
    # An explicitly exported debug score matrix must be materialized in full.
    block = length if results == 4 else max(1, SCORE_ELEMENTS // (b*h*width))
    require(length <= 1024*block, "Attention needs too many query blocks")
    require(b*h*length*vdim <= (1<<28), "Attention output exceeds 1 GiB")
    q4 = p.scale(q,sqrt(factor))
    k3 = p.view(p.scale(k,sqrt(factor)), (count,width,dim))
    v3 = p.view(v, (count,width,vdim))
    pieces = []
    for start in range(0,length,block):
        end = min(start+block,length)
        size = end-start
        rows = (h//nk)*size
        q3 = p.view(p.slice(q4,2,start,end), (count,rows,dim))
        scores = p.emit("bmm",(count,rows,width),(q3,k3),True)
        raw = p.view(scores, (b,h,size,width))
        capped = raw
        if cap:
            capped = p.scale(p.unary("tanh",p.scale(raw,1.0/cap)),cap)
        masked = capped
        if lengths is not None:
            bias = _external_bias(p,lengths,width,length,start,size,causal,
                                  setup=not causal or block >= length)
            if bias is not None:
                masked = p.binary("add",masked,bias)
        elif causal and start+past < width-1:
            args = (size,width,start+past)
            key = ("causal", *args)
            if block < length:
                # Construct the mask tile next to its use, never retain an
                # entire triangular matrix in setup for large sequences.
                bias = p.emit("causal_mask",(size,width),(),*args)
            else:
                if key not in p.transforms:
                    p.transforms[key] = p.emit("causal_mask",(size,width),(),*args,setup=True)
                bias = p.transforms[key]
            masked = p.binary("add",masked,bias)
        if mask is not None:
            tile = mask
            if len(mask.shape) >= 2 and mask.shape[-2] == length:
                tile = p.slice(mask,-2,start,end)
            masked = p.binary("add",masked,tile)
        masked_input = causal or mask is not None or masked is not capped
        prob = p.unary("masked_softmax" if masked_input else "softmax",masked)
        mid = (raw,capped,masked,prob)[mode] if results == 4 else None
        weights = p.view(prob,(count,rows,width))
        y = p.emit("bmm",(count,rows,vdim),(weights,v3),False)
        pieces.append(p.view(y,(b,h,size,vdim)))
    if len(pieces) > 1:
        p.rewrites["attention_tiles"] += len(pieces)
    y = p.concat(pieces,2)
    if flatten:
        y = p.view(p.transpose(y, (0, 2, 1, 3)), (b, length, h * vdim))
    return y, k, v, mid


def rotary(p, inputs, a):
    x, cos, sin = inputs[:3]
    require(len(x.shape) in (3, 4), "RotaryEmbedding: expected rank 3 or 4")
    original = x.shape
    if len(original) == 3:
        b, length, hidden = original
        h = a.get("num_heads", 0)
        require(h > 0 and hidden % h == 0, "RotaryEmbedding: invalid num_heads")
        x = p.transpose(p.view(x, (b, length, h, hidden // h)), (0, 2, 1, 3))
    b, h, length, size = x.shape
    require(a.get("num_heads", h) in (0, h), "RotaryEmbedding: inconsistent num_heads")
    dim = a.get("rotary_embedding_dim", 0) or size
    interleaved = a.get("interleaved", 0)
    require(0 < dim <= size and dim % 2 == 0 and interleaved in (0, 1), "invalid rotary dimensions")
    half = dim // 2
    if len(inputs) == 4 and inputs[3] is not None:
        cos, sin = p.lookup(cos, inputs[3]), p.lookup(sin, inputs[3])
    require(cos.shape == sin.shape == (b, length, half), "RotaryEmbedding: invalid cache shape")
    cos, sin = (p.view(t, (b, 1, length, half)) for t in (cos, sin))
    block = p.slice(x, 3, 0, dim)
    if interleaved:
        pairs = p.view(block, (b*h*length, half, 2))
        a0, a1 = (p.view(p.slice(pairs, 2, i, i+1), (b, h, length, half)) for i in range(2))
    else:
        a0, a1 = p.slice(block, 3, 0, half), p.slice(block, 3, half, dim)
    re = p.binary("sub", p.binary("mul", cos, a0), p.binary("mul", sin, a1))
    im = p.binary("add", p.binary("mul", sin, a0), p.binary("mul", cos, a1))
    if interleaved:
        pair = p.concat([p.view(t, (b*h*length, half, 1)) for t in (re, im)], 2)
        y = p.view(pair, (b, h, length, dim))
    else:
        y = p.concat((re, im), 3)
    if dim < size:
        y = p.concat((y, p.slice(x, 3, dim, size)), 3)
    if len(original) == 3:
        y = p.view(p.transpose(y, (0, 2, 1, 3)), original)
    return y
