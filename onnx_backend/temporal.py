"""Process NCDHW tensors with existing 2D device operations."""
import numpy as np

from .program import require


# Bound the duplicated temporal windows during long video inference. The
# original input and concatenated result still have the usual per-tensor cap.
WINDOW_ELEMENTS = 32 << 20


def _window_batch(p, x, count, kernel, stride, dilation, before, after):
    """Yield (frames, N, C * kernel, H, W) as 4D convolution batches."""
    n, c, depth, h, w = x.shape
    if stride == kernel and dilation == 1 and not (before or after) and depth == count * kernel:
        # A temporal patch projection has disjoint windows. No index table.
        p.rewrites["temporal_patches"] += 1
        patches = p.view(x, (n*c, count, kernel*h*w))
        if n*c > 1 and count > 1:
            patches = p.transpose(patches, (1, 0, 2))
        yield p.view(patches, (count*n, c*kernel, h, w))
        return

    frame = n*c*h*w
    require(frame*kernel <= 1 << 28, "Conv: one temporal window exceeds 1 GiB")
    chunk = max(1, min(WINDOW_ELEMENTS // (frame*kernel), (1 << 20) // kernel))
    require(kernel <= 1 << 20 and count <= 1024*chunk, "Conv: too many temporal windows")
    # Upload only the frame numbers. All temporal zero padding, data
    # selection and window transposes take place on the device.
    table = p.view(x, (n*c, depth, h*w))
    if n*c > 1 and depth > 1:
        table = p.transpose(table, (1, 0, 2))
    table = p.pad(p.view(table, (depth, frame)), 0, before, after, 0.0)
    for start in range(0, count, chunk):
        stop = min(count, start+chunk)
        key = ("temporal_indices", start, stop, stride, kernel, dilation)
        if key not in p.transforms:
            ids = (np.arange(start, stop, dtype=np.int32)[:, None] * stride
                   + np.arange(kernel, dtype=np.int32)[None, :] * dilation)
            p.transforms[key] = ids.reshape(-1)
        columns = p.lookup(table, p.transforms[key])
        if n*c > 1 and kernel > 1:
            columns = p.view(columns, (stop-start, kernel, n*c, h*w))
            columns = p.transpose(columns, (0, 2, 1, 3))
        yield p.view(columns, ((stop-start)*n, c*kernel, h, w))


def temporal(p, op, inputs, attrs):
    from .layers import spatial

    x = inputs[0]
    n, c, depth, h, w = x.shape
    conv = op == "Conv"
    if conv:
        weight = inputs[1]
        require(len(weight.shape) == 5, "Conv: expected 3D filters")
        kernel = weight.shape[2:]
        require(tuple(attrs.get("kernel_shape", kernel)) == kernel, "Conv: kernel shape mismatch")
    else:
        kernel = tuple(attrs["kernel_shape"])
    stride = tuple(attrs.get("strides", (1, 1, 1)))
    dilation = tuple(attrs.get("dilations", (1, 1, 1)))
    pads = tuple(attrs.get("pads", (0,)*6))
    auto = attrs.get("auto_pad", b"NOTSET")
    require(all(len(v) == 3 and min(v) >= 1 for v in (stride, dilation, kernel))
            and len(pads) == 6 and min(pads) >= 0, f"{op}: invalid 3D parameters")
    require(auto in (b"NOTSET", b"VALID", b"SAME_UPPER", b"SAME_LOWER") and
            (auto == b"NOTSET" or "pads" not in attrs), f"{op}: invalid auto_pad")
    # The last two axes use the same parameters as the 2D implementation.
    cfg = dict(attrs, kernel_shape=kernel[1:], strides=stride[1:], dilations=dilation[1:])
    if "pads" in attrs:
        cfg["pads"] = pads[1:3] + pads[4:6]
    if not conv:
        # The reduction over a cuboid separates exactly by axis. Apply
        # pooling in space first, then down columns of the same spatial site.
        data = p.view(x, (n*c, depth, h, w))
        pooled = spatial(p, op, (data,), cfg)
        oh, ow = pooled.shape[2:]
        time = dict(attrs, kernel_shape=(kernel[0], 1), strides=(stride[0], 1),
                    dilations=(dilation[0], 1))
        if "pads" in attrs:
            time["pads"] = (pads[0], 0, pads[3], 0)
        data = p.view(pooled, (n*c, 1, depth, oh*ow))
        pooled = spatial(p, op, (data,), time)
        p.rewrites["temporal_pool"] += 1
        return p.view(pooled, (n, c, pooled.shape[2], oh, ow))

    kd, st, dil = kernel[0], stride[0], dilation[0]
    require(max(stride) < 64 and max(dilation) < 64, "Conv: unsupported stride or dilation")
    span = 1 + (kd-1)*dil
    left, right = pads[0], pads[3]
    if auto.startswith(b"SAME"):
        total = max(0, (depth-1)//st*st + span - depth)
        left = (total + int(auto == b"SAME_LOWER"))//2
        right = total - left
    count = (depth+left+right-span)//st + 1
    require(count > 0 and count*n*weight.shape[0] <= 1 << 28, "Conv: invalid output depth")
    # C and temporal kernel dimensions are already contiguous in the filter.
    filters, channels = weight.shape[:2]
    w4 = p.view(weight, (filters, channels*kd, *kernel[1:]))
    ys = [spatial(p, op, (batch, w4, *inputs[2:]), cfg)
          for batch in _window_batch(p, x, count, kd, st, dil, left, right)]
    p.rewrites["temporal_conv_batches"] += len(ys)
    y = p.concat(ys, 0)
    oh, ow = y.shape[2:]
    y = p.view(y, (count, n*filters, oh*ow))
    if n*filters > 1 and count > 1:
        y = p.transpose(y, (1, 0, 2))
    return p.view(y, (n, filters, count, oh, ow))
