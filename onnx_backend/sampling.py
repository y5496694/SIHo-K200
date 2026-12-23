"""Compile ONNX image/video sampling to resident indexing and interpolation.

The host generates coordinate constants from static dimensions only. All pixel
access, replication and interpolation happens through the resident device.
"""
from math import floor, prod

import numpy as np

from .layers import axes
from .program import Ref, require


def tile(p, x, repeats):
    require(len(x.shape) == len(repeats) and all(r >= 1 for r in repeats),
            "Tile: expected a positive repeat count per dimension")
    for dim, count in enumerate(repeats):
        if count == 1:
            continue
        before, tail = prod(x.shape[:dim]), prod(x.shape[dim:])
        flat = p.view(x, (before, 1, tail))
        repeated = p.expand(flat, (before, count, tail))
        x = p.view(repeated, (*x.shape[:dim], x.shape[dim]*count, *x.shape[dim+1:]))
    return x


def coordinates(length, target, scale, transform):
    points = np.arange(target, dtype=np.float64)
    if transform == b"align_corners":
        return points * (length-1) / max(target-1,1)
    if transform == b"asymmetric":
        return points / scale
    if transform == b"pytorch_half_pixel" and target == 1:
        return points
    offset = 0.0
    if transform == b"half_pixel_symmetric":
        # Keep the ONNX expression order, including exact half-pixel ties.
        offset = length * 0.5 * (1.0 - target / (length * scale))
    return offset + (points + 0.5) / scale - 0.5


def nearest(points, convention):
    lower = np.floor(points)
    if convention == b"round_prefer_floor":
        return lower + (points - lower > 0.5)
    if convention == b"round_prefer_ceil":
        return lower + (points - lower >= 0.5)
    return lower if convention == b"floor" else np.ceil(points)


def sample(p, x, dim, pos, linear):
    old = x.shape[dim]
    before, tail = prod(x.shape[:dim]), prod(x.shape[dim+1:])
    rows = p.view(x, (before, old, tail))
    # Move the sampled dimension to the front for a rank-2 embedding lookup.
    if before != 1:
        rows = p.transpose(rows, (1,0,2))
    table = p.view(rows, (old, before*tail))
    low = np.floor(pos).astype(np.int32)
    gathered = p.lookup(table,low)
    if linear:
        high = np.minimum(low+1,old-1)
        coeff = (pos-low).astype(np.float32)[:, None]
        right = p.binary("mul",p.lookup(table,high),p.upload(coeff,True))
        left = p.binary("mul",gathered,p.upload(1-coeff,True))
        gathered = p.binary("add",left,right)
    if before != 1:
        gathered = p.transpose(p.view(gathered,(len(pos),before,tail)),(1,0,2))
    return p.view(gathered,(*x.shape[:dim],len(pos),*x.shape[dim+1:]))


def resize(p, inputs, attrs):
    x, roi, scales, sizes = (*inputs,*([None]*(4-len(inputs))))
    rank = len(x.shape)
    mode = attrs.get("mode",b"nearest")
    transform = attrs.get("coordinate_transformation_mode",b"half_pixel")
    convention = attrs.get("nearest_mode",b"round_prefer_floor")
    require(3 <= rank <= 5 and mode in (b"nearest",b"linear"), "Resize: expected nearest/linear NC[D]HW or NCW")
    require(transform in (b"asymmetric",b"half_pixel",b"pytorch_half_pixel",
                          b"align_corners",b"half_pixel_symmetric"), "Resize: unsupported coordinate transform")
    require(convention in (b"floor",b"ceil",b"round_prefer_floor",b"round_prefer_ceil"),
            "Resize: unsupported nearest_mode")
    require(attrs.get("antialias",0) == attrs.get("exclude_outside",0) == 0 and
            attrs.get("keep_aspect_ratio_policy",b"stretch") == b"stretch",
            "Resize: antialias, exclude_outside and aspect ratio policies unsupported")
    dims = axes(attrs.get("axes",range(rank)),rank)
    require(dims and (sizes is None) != (scales is None), "Resize: provide sizes or scales")
    if sizes is not None:
        require(isinstance(sizes,np.ndarray) and sizes.dtype==np.int64 and sizes.shape==(len(dims),),
                "Resize: expected INT64 output sizes")
        targets = sizes.tolist()
        ratios = [v / x.shape[i] for i,v in zip(dims,targets)]
    else:
        require(isinstance(scales,Ref) and scales in p.weights and scales.shape==(len(dims),)
                and p.calls[scales].op=="tensor", "Resize: expected constant FP32 scales")
        values = p.calls[scales].params[0]
        require(values.dtype == np.float32 and np.isfinite(values).all() and (values > 0).all(),
                "Resize: invalid scales")
        ratios = values.tolist()
        targets = [floor(x.shape[i]*v) for i,v in zip(dims,ratios)]
    out = list(x.shape)
    for i,n,s in zip(dims,targets,ratios):
        require(i>=2 or s==1, "Resize: batch and channel dimensions must be unchanged")
        require(0<n<=1<<20, "Resize: invalid or excessive output dimension")
        out[i] = n
    require(prod(out) <= 1<<28, "Resize: output exceeds 1 GiB")
    maps = {}
    for i,n,s in zip(dims,targets,ratios):
        if s==1:
            continue
        pts = coordinates(x.shape[i],n,s,transform)
        if mode==b"nearest":
            pts = nearest(pts,convention)
        maps[i] = np.clip(pts,0,x.shape[i]-1)
    if (mode==b"nearest" and rank==4 and maps.keys()=={2,3}
            and all(out[i]==2*x.shape[i] and np.array_equal(maps[i],np.arange(out[i])//2) for i in maps)):
        p.rewrites["nearest_2x"] += 1
        return p.emit("upsample",out,(x,))
    # Downsample first to keep temporary matrices small in mixed resizes.
    for i in sorted(maps,key=lambda d:out[d]/x.shape[d]):
        x = sample(p,x,i,maps[i],mode==b"linear")
    return x


def depth_space(p, op, x, attrs):
    """Pixel shuffle and its inverse using rank-4 or smaller transposes."""
    block = attrs["blocksize"]
    mode = attrs.get("mode",b"DCR")
    require(len(x.shape)==4 and block>0 and mode in (b"DCR",b"CRD"),
            f"{op}: expected NCHW, positive blocksize, and DCR/CRD mode")
    b,c,h,w = x.shape
    area = block*block
    if block == 1:
        return x
    if op == "DepthToSpace":
        require(c%area==0, "DepthToSpace: channels must be divisible by blocksize squared")
        c //= area
        if mode == b"DCR":
            x = p.transpose(p.view(x,(b,area,c,h*w)), (0,2,1,3))
        x = p.transpose(p.view(x,(b*c,area,h,w)), (0,2,1,3))
        x = p.transpose(p.view(x,(b*c*h,block,block,w)), (0,1,3,2))
        return p.view(x,(b,c,h*block,w*block))
    require(h%block==0 and w%block==0, "SpaceToDepth: dimensions must be multiples of blocksize")
    h,w = h//block,w//block
    x = p.transpose(p.view(x,(b*c*h,block,w,block)), (0,1,3,2))
    x = p.transpose(p.view(x,(b*c,h,area,w)), (0,2,1,3))
    x = p.transpose(p.view(x,(b,c,area,h*w)), (0,2,1,3))
    return p.view(x,(b,c*area,h,w))


def spaced(p, x, dim, stride):
    """Insert stride-1 zeros after each sample, including the last."""
    if stride == 1:
        return x
    n,tail = prod(x.shape[:dim+1]),prod(x.shape[dim+1:])
    shape = (n,stride-1,tail)
    zeros = p.emit("full",shape,(),shape,0.0)
    data = p.concat((p.view(x,(n,1,tail)),zeros),1)
    return p.view(data,(*x.shape[:dim],x.shape[dim]*stride,*x.shape[dim+1:]))


def conv_transpose(p, inputs, attrs):
    """Lower transposed Conv to spatially reversed Conv over a zero-spaced input."""
    from .layers import spatial
    x,w = inputs[:2]
    bias = inputs[2] if len(inputs)==3 else None
    spatial_rank = len(x.shape)-2
    groups = attrs.get("group",1)
    kernel = w.shape[2:]
    require(spatial_rank in (1,2,3) and len(kernel)==spatial_rank and groups>0 and
            w.shape[0]==x.shape[1] and w.shape[0]%groups==0, "ConvTranspose: invalid rank or channels")
    require(tuple(attrs.get("kernel_shape",kernel))==kernel and prod(kernel)<=1<<20,
            "ConvTranspose: invalid kernel shape")
    outputs = w.shape[1]*groups
    require(bias is None or bias.shape==(outputs,), "ConvTranspose: invalid bias")
    strides = attrs.get("strides",[1]*spatial_rank)
    dilation = attrs.get("dilations",[1]*spatial_rank)
    extra = attrs.get("output_padding",[0]*spatial_rank)
    require(all(len(v)==spatial_rank for v in (strides,dilation,extra)) and
            all(0<s<64 and 0<d<64 and 0<=e<max(s,d) for s,d,e in zip(strides,dilation,extra)),
            "ConvTranspose: invalid strides, dilations or output_padding")
    auto = attrs.get("auto_pad",b"NOTSET")
    require(auto in (b"NOTSET",b"VALID",b"SAME_UPPER",b"SAME_LOWER") and
            (auto==b"NOTSET" or "pads" not in attrs), "ConvTranspose: invalid auto_pad")
    pads = attrs.get("pads",[0]*(2*spatial_rank))
    require(len(pads)==2*spatial_rank and min(pads)>=0, "ConvTranspose: invalid pads")
    size = attrs.get("output_shape")
    if size is None and auto.startswith(b"SAME"):
        size = [n*s for n,s in zip(x.shape[2:],strides)]
    require(size is None or (len(size)==spatial_rank and min(size)>0), "ConvTranspose: invalid output_shape")
    native = []
    for i,(k,s,d,e) in enumerate(zip(kernel,strides,dilation,extra)):
        span = (k-1)*d
        base = s*(x.shape[i+2]-1)+e+span+1
        if size is None:
            left,right = pads[i],pads[i+spatial_rank]
        else:
            padding = base-size[i]
            require(padding>=0, "ConvTranspose: output_shape implies negative padding")
            left = (padding+int(auto!=b"SAME_UPPER"))//2
            right = padding-left
        require(base-left-right>0, "ConvTranspose: empty output dimension")
        x = spaced(p,x,i+2,s)
        # Compensate for trailing zeros and delegate symmetric overlap to Conv.
        start,stop = span-left,span-right+e-(s-1)
        common = max(0,min(start,stop))
        native.append(common)
        x = p.pad(x,i+2,start-common,stop-common,0.0)
    # Reorder channels by group and flip spatial axes with a single reversed
    # lookup. Constant weights are transformed and packed just once on device.
    count = prod(kernel)
    channels = w.shape[0]//groups
    key = ("deconv_filter", w, groups)
    if key not in p.transforms:
        table = p.view(w,(groups,channels,outputs//groups,count))
        table = p.view(p.transpose(table,(3,0,2,1)),(count,outputs*channels))
        if count>1:
            ids = np.arange(count-1,-1,-1,dtype=np.int32)
            table = p.lookup(table,ids,setup=table in p.weights)
        table = p.transpose(table,(1,0))
        p.transforms[key] = p.view(table,(outputs,channels,*kernel))
    weight = p.transforms[key]
    p.rewrites["conv_transpose"] += 1
    cfg = {"group":groups,"dilations":dilation,"pads":native*2}
    return spatial(p,"Conv",(x,weight,bias),cfg)


def take(p, x, dim, ids):
    """Gather an arbitrary axis via a single rank-two device embedding."""
    if dim == 0 and len(x.shape) == 2:
        return p.lookup(x, ids)
    length = x.shape[dim]
    leading, trailing = x.shape[:dim], x.shape[dim+1:]
    before, after = prod(leading), prod(trailing)
    table = p.view(x, (before, length, after))
    if before > 1 and length > 1:
        table = p.transpose(table, (1, 0, 2))
    result = p.lookup(p.view(table, (length, before*after)), ids)
    if before > 1 and ids.size > 1:
        result = p.transpose(p.view(result, (ids.size, before, after)), (1, 0, 2))
    return p.view(result, (*leading, *ids.shape, *trailing))


def stepped_slice(p, x, dim, start, stop, step):
    if step == 1:
        return p.slice(x, dim, start, stop)
    count = len(range(start, stop, step))
    require(0 < count <= 1 << 20, "Slice: invalid or excessive sampled length")
    if count == 1:
        return p.slice(x, dim, start, start+1)
    key = ("slice_indices", start, stop, step)
    if key not in p.transforms:
        p.transforms[key] = np.arange(start, stop, step, dtype=np.int32)
    return take(p, x, dim, p.transforms[key])


def border(p, x, dim, left, right, mode):
    """Build an index map for one padded axis. Never inspect image values."""
    if left <= 0 and right <= 0:
        return p.slice(x, dim, -left, x.shape[dim]+right)
    start = max(-left, 0)
    size = x.shape[dim] - start + min(right, 0)
    low, high = max(left, 0), max(right, 0)
    require(size > 0 and size+low+high <= 1 << 20, "Pad: invalid or excessive axis length")
    key = ("pad_indices", mode, start, size, low, high)
    if key not in p.transforms:
        ids = np.arange(-low, size+high, dtype=np.int32)
        if mode == b"reflect":
            require(max(low, high) < size, "Pad: reflect width must be smaller than cropped axis")
            ids = np.minimum(np.abs(ids), 2*(size-1)-ids)
        elif mode == b"edge":
            ids = np.clip(ids, 0, size-1)
        else:
            require(mode == b"wrap", "Pad: unsupported mode")
            ids %= size
        p.transforms[key] = ids+start
    return take(p, x, dim, p.transforms[key])
