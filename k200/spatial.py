"""Resident padding, 1D/2D convolution and static transposed filters."""
from dataclasses import dataclass
from math import prod

import numpy as np
from torch import nn
from torch.nn import functional as F

from .graph_ops import _MAX_ELEMENTS, _layout_shape, require


PAD_MODULES = {
    **dict.fromkeys((nn.ZeroPad1d, nn.ZeroPad2d, nn.ZeroPad3d,
                     nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d), "constant"),
    **dict.fromkeys((nn.ReflectionPad1d, nn.ReflectionPad2d, nn.ReflectionPad3d), "reflect"),
    **dict.fromkeys((nn.ReplicationPad1d, nn.ReplicationPad2d, nn.ReplicationPad3d), "replicate"),
    **dict.fromkeys((nn.CircularPad1d, nn.CircularPad2d, nn.CircularPad3d), "circular"),
}


def _border(d, x, dim, left, right, mode="constant", value=0.):
    if not left and not right:
        return x
    n = x.shape[dim]
    require(0 < n + left + right and
            prod(x.shape)//n * (n+left+right) <= _MAX_ELEMENTS, "Padding would create an invalid tensor")
    if left < 0 or right < 0:
        require(mode == "constant" and max(0, -left) + max(0, -right) < n,
                "Negative padding needs a nonempty constant-mode crop")
        x = d.slice(x, dim, max(0, -left), n + min(0, right))
        left, right = max(0, left), max(0, right)
        n = x.shape[dim]

    def edge(count, start):
        if not count:
            return []
        shape = (*x.shape[:dim], count, *x.shape[dim+1:])
        if mode == "constant":
            return [d.full(shape, float(value))]
        if mode == "replicate":
            i = 0 if start else n-1
            item = d.slice(x, dim, i, i+1)
            before, tail = prod(shape[:dim]), prod(shape[dim+1:])
            y = d.expand(item.reshape(before, 1, tail), (before, count, tail))
            return [y.reshape(*shape)]
        if mode == "circular":
            require(count <= n, "Circular padding cannot wrap more than once")
            i = n-count if start else 0
            return [d.slice(x, dim, i, i+count)]
        require(mode == "reflect" and count < n and count <= 32,
                "Reflection padding must be smaller than its axis and at most 32")
        first = count if start else n-2
        return [d.slice(x, dim, i, i+1) for i in range(first, first-count, -1)]

    pieces = edge(left, True) + [x] + edge(right, False)
    return x if len(pieces) == 1 else d.concat(pieces, dim)


def padding(d, input, pad, mode="constant", value=None):
    rank = len(_layout_shape(input))
    require(isinstance(pad, (tuple, list)) and len(pad) % 2 == 0 and len(pad) <= rank*2
            and all(type(t) is int for t in pad), "Expected one pair of integers per padded axis")
    if mode == "constant":
        require(value is None or type(value) in (int, float), "Expected a scalar padding value")
    else:
        require(mode in ("reflect", "replicate", "circular") and value in (None, 0)
                and 1 <= len(pad)//2 <= 3 and rank-len(pad)//2 in (1, 2),
                "Expected spatial padding of a batched or unbatched 1D/2D/3D input")
    x = input
    for i in range(0, len(pad), 2):
        x = _border(d, x, rank-1-i//2, pad[i], pad[i+1], mode, 0 if value is None else value)
    return x


@dataclass(frozen=True)
class Filter:
    tensor: object
    rank: int
    groups: int


def weight_format(user, weight):
    if (user.op != "call_function" or
            (user.args[1] if len(user.args)>1 else user.kwargs.get("weight")) is not weight):
        return False
    if user.target in (F.linear, F.conv2d):
        return True
    if user.target is F.conv1d:
        return (1, 0)
    if user.target in (F.conv_transpose1d, F.conv_transpose2d):
        groups = user.args[6] if len(user.args)>6 else user.kwargs.get("groups", 1)
        require(type(groups) is int and groups > 0, "Expected constant positive groups")
        return (1 if user.target is F.conv_transpose1d else 2, groups)
    return False


def prepare_filter(d, w, rank, groups, pack):
    require(len(w.shape) == rank + 2, "Invalid convolution weight rank")
    a, b, *kernel = w.shape
    if groups:
        # Convert [input,output/group,...] to [output,input/group,...]
        # with all spatial axes reversed. The device does this once.
        taps = prod(kernel)
        require(groups > 0 and a % groups == 0 and taps <= 1 << 20, "Invalid transposed filter")
        w = d.transpose(w.reshape(groups, a//groups, b, taps), (3, 0, 2, 1)).reshape(taps, a*b)
        if taps > 1:
            w = d.lookup(w, d.token_ids(np.arange(taps-1, -1, -1, dtype=np.int32)))
        w = d.transpose(w, (1, 0))
        a, b = b*groups, a//groups
    h, width = (1, kernel[0]) if rank == 1 else kernel
    w = w.reshape(a, b, h, width)
    return Filter(d.pack(w) if pack else w, rank, groups)


def _options(value, rank):
    result = (value,)*rank if type(value) is int else value
    require(isinstance(result, (tuple, list)) and len(result)==rank and
            all(type(t) is int for t in result), "Expected one integer per spatial dimension")
    return tuple(result)


def _spaced(d, x, dim, stride):
    if stride == 1:
        return x
    require(prod(x.shape)*stride <= _MAX_ELEMENTS, "Zero-spaced convolution input exceeds 1 GiB")
    count, tail = prod(x.shape[:dim+1]), prod(x.shape[dim+1:])
    zeros = d.full((count, stride-1, tail), 0.)
    y = d.concat([x.reshape(count, 1, tail), zeros], 1)
    return y.reshape(*x.shape[:dim], x.shape[dim]*stride, *x.shape[dim+1:])


def _deconv(d, x, kernel, stride, dilation, pad, extra):
    native = []
    for i, (k, s, dil, p, e) in enumerate(zip(kernel, stride, dilation, pad, extra), 2):
        require(0 <= e < max(s, dil), "Invalid convolution output padding")
        span = (k-1)*dil
        require((x.shape[i]-1)*s + e + span + 1 > 2*p, "Empty transposed convolution output")
        # Symmetric overlap goes to the ordinary Conv. Account for trailing
        # zeros from _spaced by cropping or extending only the residual.
        start, stop = span-p, span-p+e-(s-1)
        common = max(0, min(start, stop))
        x = _border(d, _spaced(d, x, i, s), i, start-common, stop-common)
        native.append(common)
    return x, tuple(native)


def convolution(d, rank, input, weight, bias, stride, padding, dilation, groups,
                *, transposed=False, output_padding=0, output_size=None, mode="zeros"):
    shape = _layout_shape(input)
    require(len(shape) in (rank+1, rank+2) and type(groups) is int and groups>0,
            "Invalid convolution rank or groups")
    unbatched = len(shape) == rank+1
    x = input.reshape(1, *shape) if unbatched else input
    if isinstance(weight, Filter):
        require(weight.rank==rank and weight.groups==(groups if transposed else 0),
                "Incorrect convolution filter plan")
        w = weight.tensor
    else:
        require(not transposed and len(weight.shape)==rank+2,
                "Transposed convolution needs a dedicated constant weight")
        w = weight if rank==2 else weight.reshape(*weight.shape[:2], 1, weight.shape[-1])
    kernel = w.shape[-rank:]
    st, dil = _options(stride, rank), _options(dilation, rank)
    require(all(0 < t < 64 for t in st+dil), "Invalid convolution stride or dilation")
    if isinstance(padding, str):
        require(not transposed and (padding=="valid" or (padding=="same" and max(st)==1)),
                "Expected valid padding or same padding with unit stride")
        edges = tuple((k-1)*s if padding=="same" else 0 for k,s in zip(kernel,dil))
        sides = tuple((t//2, t-t//2) for t in edges)
        pad = tuple(a for a, _ in sides)
    else:
        pad = _options(padding, rank)
        require(all(0 <= p < 65536 for p in pad), "Invalid convolution padding")
        sides = tuple((p,p) for p in pad)
    if transposed:
        extra = _options(output_padding, rank)
        if output_size is not None:
            require(isinstance(output_size, (tuple, list)) and len(output_size) in (rank, len(shape))
                    and all(type(t) is int for t in output_size), "Expected static output_size")
            base = tuple((v-1)*s - 2*p + (k-1)*r + 1
                         for v,s,p,k,r in zip(x.shape[2:], st, pad, kernel, dil))
            extra = tuple(t-b for t,b in zip(output_size[-rank:], base))
            require(all(0 <= e < s for e,s in zip(extra, st)), "Invalid requested output size")
        x, pad = _deconv(d, x, kernel, st, dil, pad, extra)
        st = (1,)*rank
    elif mode != "zeros":
        require(mode in ("reflect", "replicate", "circular"), "Unsupported convolution padding")
        for i, (a,b) in enumerate(sides, 2):
            x = _border(d, x, i, a, b, mode)
        pad = (0,)*rank
    else:
        # Handle asymmetric 'same' and oversized pads outside XDNN.
        pad = tuple(min(p, (k-1)*r) for p,k,r in zip(pad,kernel,dil))
        for i, ((a,b),p) in enumerate(zip(sides,pad), 2):
            x = _border(d, x, i, a-p, b-p)
    if rank == 1:
        x = x.reshape(*x.shape[:2], 1, x.shape[-1])
        st, pad, dil = (1,*st), (0,*pad), (1,*dil)
    if groups==1 and dil==(1,1) and st[0]==st[1] and pad[0]==pad[1]:
        y = d.conv(x, w, bias, st[0], pad[0])
    else:
        y = d.conv2d(x, w, bias, st, pad, dil, groups)
    if rank == 2 and not unbatched:
        return y
    return y.reshape(*y.shape[int(unbatched):2], *y.shape[-rank:])


def functional(d, rank, transposed=False):
    def conv(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        return convolution(d, rank, input, weight, bias, stride, padding, dilation, groups)

    def deconv(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
        return convolution(d, rank, input, weight, bias, stride, padding, dilation, groups,
                           transposed=True, output_padding=output_padding)
    return deconv if transposed else conv
