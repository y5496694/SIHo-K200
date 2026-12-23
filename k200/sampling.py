"""Prepare static interpolation grids once, then sample device-resident feature maps."""
from copy import deepcopy
from dataclasses import dataclass
from math import floor, isfinite, prod

import numpy as np
import torch
from torch import fx, nn
from torch.nn import functional as F

from .graph_ops import _MAX_ELEMENTS, _layout_shape, _nearest, require


_MODULES = (nn.Upsample, nn.UpsamplingNearest2d, nn.UpsamplingBilinear2d)
_LINEAR = ("linear", "bilinear", "trilinear")
_NEAREST = ("nearest", "nearest-exact")
_MAX_AXIS = 1 << 20  # Device.token_ids limit, also bounds host coordinate tables


@dataclass(frozen=True)
class _Spec:
    shape: tuple
    targets: tuple
    factors: tuple
    mode: str
    align: bool
    antialias: bool


def _spec(input, size=None, scale_factor=None, mode="nearest", align_corners=None,
          recompute_scale_factor=None, antialias=False):
    shape = tuple(input.shape)
    spatial = shape[2:]
    require(1 <= len(spatial) <= 3 and
            (mode in (*_NEAREST, "area", _LINEAR[len(spatial)-1])
             or (mode == "bicubic" and len(spatial) == 2)), "Unsupported interpolation mode or rank")
    require(type(antialias) is bool and (not antialias or mode in ("bilinear", "bicubic")),
            "Antialias requires bilinear or bicubic interpolation")
    require(align_corners is None or (mode in (*_LINEAR, "bicubic") and type(align_corners) is bool),
            "Invalid interpolation align_corners")
    require((size is None) != (scale_factor is None)
            and (recompute_scale_factor is None or type(recompute_scale_factor) is bool)
            and not (size is not None and recompute_scale_factor), "Choose size or scale_factor")
    value = scale_factor if size is None else size
    values = tuple(value) if isinstance(value, (tuple, list)) else (value,) * len(spatial)
    require(len(values) == len(spatial) and all(0 < n <= _MAX_AXIS for n in spatial),
            "Interpolation rank or source dimension out of range")
    factors = (None,) * len(spatial)
    if size is not None:
        targets = values
    else:
        require(all(type(s) in (int, float) and 0 < s <= _MAX_AXIS and isfinite(s) for s in values),
                "Expected positive finite scale factors")
        targets = tuple(floor(n*s) for n, s in zip(spatial, values))
        if not recompute_scale_factor:
            factors = values
    require(all(type(t) is int and 0 < t <= _MAX_AXIS for t in targets)
            and prod(shape[:2]) * prod(targets) <= _MAX_ELEMENTS, "Interpolation output out of range")
    # The single-column CPU path can duplicate the first row for a vertical
    # resize, unlike the regular antialiased path. Do not silently diverge.
    require(not antialias or targets[1] != 1 or targets[0] in (1, spatial[0]),
            "Antialiased vertical resizing to a single column is ambiguous")
    return _Spec(shape, targets, factors, mode, bool(align_corners), antialias)


def _cubic(distance, alpha):
    t = np.abs(distance)
    inside = ((alpha + 2)*t - (alpha + 3))*t*t + 1
    outside = ((alpha*t - 5*alpha)*t + 8*alpha)*t - 4*alpha
    return np.where(t < 1, inside, np.where(t < 2, outside, 0.))


def _span(start, stop, target):
    taps = int((stop-start).max())
    require(0 < taps <= 128 and taps*target <= 4*_MAX_AXIS,
            "Interpolation requires too many samples per location")
    return start + np.arange(taps, dtype=np.int32)[:, None]


def _coordinates(n, target, factor, mode, align, rank, antialias=False):
    """Generate only 1-D indices and weights. No image data is read here."""
    dst = np.arange(target, dtype=np.float32)
    scale = np.float32(n / target if factor is None else 1. / factor)
    if align:
        scale = np.float32((n-1) / max(1, target-1) if target > 1 else 0)
    if mode == "nearest":
        # Some PyTorch NCHW kernels special-case these output sizes while
        # others honor the fractional scale. Require an unambiguous map.
        require(rank != 4 or n == 1 or target not in (n, 2*n) or
                factor is None or factor == target//n,
                "Ambiguous nearest scale. Set recompute_scale_factor=True or use size.")
        loc = dst*scale
    elif mode == "nearest-exact":
        loc = (dst + np.float32(.5))*scale
    elif target == n and (mode != "bicubic" or antialias):
        return np.arange(n, dtype=np.int32), None
    elif mode == "area":
        edges = np.arange(target+1, dtype=np.int64)*n
        start = (edges[:-1]//target).astype(np.int32)
        stop = ((edges[1:]+target-1)//target).astype(np.int32)
        idx = _span(start, stop, target)
        weights = (idx < stop).astype(np.float32)/(stop-start).astype(np.float32)
        return np.minimum(idx, n-1), weights
    elif antialias:
        # Wider filters only on axes being reduced. Renormalize near edges.
        center = (dst + np.float32(.5))*scale
        width = max(scale, np.float32(1.))
        radius = width * (2 if mode == "bicubic" else 1)
        start = np.maximum(0, (center-radius+.5).astype(np.int32))
        stop = np.minimum(n, (center+radius+.5).astype(np.int32))
        idx = _span(start, stop, target)
        t = (idx.astype(np.float32) + .5 - center)*(1./width)
        coeff = _cubic(t, -.5) if mode == "bicubic" else np.maximum(0, 1.-np.abs(t))
        coeff *= idx < stop
        total = coeff.sum(axis=0)
        require((total > 0).all(), "Empty antialias filter")
        return np.minimum(idx, n-1), coeff/total
    elif align:
        loc = dst*scale
    else:
        # Match a single FP32 rounding of the half-pixel multiply-add.
        loc = ((dst.astype(np.float64) + .5)*scale - .5).astype(np.float32)
    if mode == "bicubic":
        floor_pos = np.floor(loc)
        offsets = np.arange(-1, 3, dtype=np.int32)[:, None]
        weight = _cubic((loc-floor_pos) - offsets.astype(np.float32), -.75)
        return np.clip(floor_pos.astype(np.int32)+offsets, 0, n-1), weight
    loc = np.clip(loc, 0, n-1)
    low = loc.astype(np.int32)
    if mode in _NEAREST:
        return low, None
    weight = loc - low.astype(np.float32)
    if not weight.any():
        return low, None
    return np.stack((low, np.minimum(low+1, n-1))), np.stack((1. - weight, weight))


def _upload(d, indices, weight, max_taps):
    if weight is None:
        return d.token_ids(indices), None
    # Query all neighbors at once unless the operation would exceed the
    # native ID count or tensor size. Large cases use one gather per tap.
    if len(indices) <= max_taps:
        ids = d.token_ids(indices)
    else:
        ids = tuple(d.token_ids(row) for row in indices)
    coeff = d.tensor(torch.from_numpy(weight[:, :, None]))
    return ids, coeff


def _flat_nearest(d, spec, shared):
    # An arbitrary nearest grid needs only one spatial gather, including
    # D,H,W resizes. Its table occupies four bytes per output location.
    spatial = spec.shape[2:]
    key = (spatial, spec.targets, spec.factors, spec.mode)
    if key not in shared:
        indices = np.zeros((1,), dtype=np.int32)
        for n, target, factor in zip(spatial, spec.targets, spec.factors):
            axis, _ = _coordinates(n, target, factor, spec.mode, False, len(spec.shape))
            indices = (indices[:, None] * n + axis).reshape(-1)
        shared[key] = d.token_ids(indices)
    return shared[key]


def _prepare(d, spec, shared):
    spatial = spec.shape[2:]
    sizes = list(zip(spatial, spec.targets, spec.factors))
    # Keep the one-broadcast fast path. No coordinate uploads are needed.
    if spec.mode in _NEAREST and all(t % n == 0 and 1 <= t//n <= 16
                                       and (f is None or f == t//n) for n, t, f in sizes):
        return None
    if spec.mode in _NEAREST and len(spatial) >= 2 and prod(spec.targets) <= _MAX_AXIS:
        return _flat_nearest(d, spec, shared)
    order = sorted(range(len(sizes)), key=lambda i: sizes[i][1]/sizes[i][0])
    steps = []
    total = prod(spec.shape)
    for i in order:
        n, target, factor = sizes[i]
        total = total//n * target
        if spec.mode == "area" and n % target == 0:
            steps.append((i+2, target, None))
            continue
        max_taps = min(128, _MAX_AXIS//target, _MAX_ELEMENTS//total)
        params = (n, target, factor, spec.mode, spec.align, len(spec.shape), spec.antialias)
        key = (*params, max_taps)
        if key not in shared:
            low, weight = _coordinates(*params)
            if n == target and weight is None and np.array_equal(low, np.arange(n)):
                shared[key] = None
            else:
                shared[key] = _upload(d, low, weight, max_taps)
        if shared[key] is not None:
            steps.append((i+2, target, shared[key]))
    return steps


def _apply(d, x, spec, steps):
    require(_layout_shape(x) == spec.shape, "Interpolation plan shape mismatch")
    if steps is None:
        return _nearest(d, x, size=spec.targets, mode=spec.mode)
    if not isinstance(steps, list):
        n, c = spec.shape[:2]
        table = d.transpose(x.reshape(n*c, -1), (1, 0))
        result = d.lookup(table, steps)
        return d.transpose(result, (1, 0)).reshape(n, c, *spec.targets)
    for dim, target, lookup in steps:
        shape = x.shape
        start, tail = prod(shape[:dim]), prod(shape[dim+1:])
        if lookup is None:
            bins = x.reshape(start*target, shape[dim]//target, tail)
            x = d.mean(bins, 1, False).reshape(*shape[:dim], target, *shape[dim+1:])
            continue
        ids, coeff = lookup
        table = x.reshape(start, shape[dim], tail)
        if start > 1:
            table = d.transpose(table, (1, 0, 2))
        table = table.reshape(shape[dim], start*tail)
        if coeff is None:
            y = d.lookup(table, ids)
        elif isinstance(ids, tuple):
            y = None
            for i, row in enumerate(ids):
                factor = d.slice(coeff, 0, i, i+1).reshape(target, 1)
                part = d.mul(d.lookup(table, row), factor)
                y = part if y is None else d.add(y, part)
        else:
            samples = d.lookup(table, ids)
            y = d.sum(d.mul(samples, coeff), 0, False)
        if start > 1:
            y = d.transpose(y.reshape(target, start, tail), (1, 0, 2))
        x = y.reshape(*shape[:dim], target, *shape[dim+1:])
    return x


def _meta(t):
    if not isinstance(t, torch.Tensor):
        require(t is None or type(t) in (int, float, bool), "Expected a static interpolation argument")
        return t
    dtype = torch.float32 if t.is_floating_point() else t.dtype
    return torch.empty(t.shape, device="meta", dtype=dtype)


def _meta_module(module):
    # Avoid copying any real parameter or buffer, including very large filters.
    tensors = (*module.parameters(), *module.buffers())
    return deepcopy(module, {id(t): _meta(t) for t in tensors})


def _resize_module(m):
    def resize(input):
        return _spec(input, m.size, m.scale_factor, m.mode, m.align_corners, m.recompute_scale_factor)
    return resize


class Grids:
    """Plan only the ancestors of resize nodes, before uploading model inputs.

    Shape propagation uses storage-free meta tensors. Capture the argument
    tuples before BN folding mutates the graph. One signature stays resident.
    """
    def __init__(self, graph):
        self.resize = {}
        nodes = list(graph.graph.nodes)
        for n in nodes:
            if n.op == "call_function" and n.target is F.interpolate:
                self.resize[n] = _spec
            elif n.op == "call_module":
                m = graph.get_submodule(n.target)
                if type(m) in _MODULES:
                    self.resize[n] = _resize_module(m)
        required = set(self.resize)
        for n in reversed(nodes):
            if n in required:
                required.update(n.all_input_nodes)
        self.trace = []
        for n in nodes:
            if n not in required:
                continue
            target = n.target
            if n in self.resize:
                target = self.resize[n]
            elif n.op == "call_module":
                target = _meta_module(graph.get_submodule(target))
            elif n.op == "get_attr":
                obj = graph
                for name in target.split("."):
                    obj = getattr(obj, name)
                target = _meta(obj)
            self.trace.append((n, target, n.args, n.kwargs))
        self.prepared = {}
        self.signature = None

    def operation(self, n, d):
        def run(*args, **kwargs):
            spec = self.resize[n](*args, **kwargs)
            planned, steps = self.prepared[n]
            require(spec == planned, "Interpolation parameters changed during inference")
            return _apply(d, args[0] if args else kwargs["input"], spec, steps)
        return run

    @torch.no_grad()
    def prepare(self, d, inputs):
        signature = tuple((tuple(t.shape), t.dtype) if isinstance(t, torch.Tensor) else (type(t), t)
                          for t in inputs.values())
        if self.signature == signature:
            return False
        self.prepared.clear()
        self.signature = None
        values, specs = {}, {}
        for n, target, args, kwargs in self.trace:
            a, kw = fx.node.map_arg((args, kwargs), values.__getitem__)
            if n in self.resize:
                spec = target(*a, **kw)
                specs[n] = spec
                value = torch.empty(*spec.shape[:2], *spec.targets, device="meta", dtype=torch.float32)
            elif n.op == "placeholder":
                value = _meta(inputs[target])
            elif n.op == "get_attr":
                value = target
            elif n.op == "call_method":
                value = getattr(a[0], target)(*a[1:], **kw)
            else:
                value = target(*a, **kw)
            values[n] = value
        shared = {}
        self.prepared = {n: (spec, _prepare(d, spec, shared)) for n, spec in specs.items()}
        self.signature = signature
        return True
