"""Dispatch selected ATen operations to XRE. Keep tensors in ordinary CPU memory."""
from collections import Counter
from contextlib import contextmanager
import ctypes as c
import os
from pathlib import Path
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _Transfer(c.Structure):
    _fields_ = [(field, c.c_uint64) for field in ("pds", "hits", "uploaded", "downloaded", "resident")]


def _library():
    lib = c.CDLL(str(Path(__file__).with_name("libk200.so")))
    ptr, integer = c.c_void_p, c.c_int
    lib.kl1_open.argtypes = [integer] * 3
    lib.kl1_open.restype = ptr
    lib.kl1_close.argtypes = [ptr]
    lib.kl1_close.restype = None
    lib.k200_error.argtypes = []
    lib.k200_error.restype = c.c_char_p
    tensors = [ptr] * 3 + [c.c_uint64, c.POINTER(_Transfer)]
    lib.kl1_mm.argtypes = [ptr, integer, integer, integer, *tensors]
    lib.kl1_bmm.argtypes = [ptr] + [integer]*4 + [ptr]*3 + [c.POINTER(_Transfer)]
    lib.kl1_conv.argtypes = [ptr, c.POINTER(integer), *tensors]
    return lib


class _Offload(TorchDispatchMode):
    def __init__(self, devices, cache_mb, min_macs, pack):
        super().__init__()
        if not 0 <= cache_mb <= 5100 or not 0 <= devices <= 4 or min_macs < 0:
            raise ValueError("invalid devices, cache_mb or min_macs")
        self.lib = _library()
        self.engine = self.lib.kl1_open(devices, cache_mb, int(pack))
        if not self.engine:
            raise RuntimeError(self.lib.k200_error().decode())
        self.cache_mb, self.min_macs, self.pack = cache_mb, min_macs, pack
        self.weights = {}
        self.next_id = 0
        self.calls = self.macs = self.hits = self.uploaded = self.downloaded = self.peak = 0
        self.ops, self.skips, self.pd_calls = Counter(), Counter(), Counter()
        self.elapsed = 0.

    def close(self):
        if self.engine:
            self.lib.kl1_close(self.engine)
            self.engine = None
            self.weights.clear()

    def snapshot(self):
        return dict(calls=self.calls, ops=dict(self.ops), macs=self.macs, cpu_ops=dict(self.skips),
                    pd_calls=dict(self.pd_calls), cached_weight_hits=self.hits,
                    cache_peak_bytes=self.peak, host_to_card_bytes=self.uploaded,
                    card_to_host_bytes=self.downloaded, dispatch_seconds=round(self.elapsed, 6),
                    compute="XDNN INT16", packed=self.pack, min_macs=self.min_macs)

    def _key(self, w):
        # View, version and lifetime must all match. A recycled data pointer alone is unsafe.
        base = w._base if w._base is not None else w
        if not self.cache_mb or w.is_inference() or base.is_inference():
            return 0
        key = (id(base), w.data_ptr(), w.shape, w.stride(), w.dtype)
        version = w._version
        old = self.weights.get(key)
        if old and old[0]() is base and old[1] == version:
            return old[2]
        self.next_id += 1
        if len(self.weights) > 8192:
            self.weights.clear()
        self.weights[key] = weakref.ref(base), version, self.next_id
        return self.next_id

    def _execute(self, op, x, w, shape, macs, conv=None):
        start = time.perf_counter()
        key = self._key(w) if op != "bmm" else 0
        a = x.resolve_neg().to(torch.float32).contiguous()
        weight = (w.t() if w.ndim == 2 else w).resolve_neg().to(torch.float32).contiguous()
        y = torch.empty(shape, dtype=torch.float32, device="cpu")
        t = _Transfer()
        args = (a.data_ptr(), weight.data_ptr(), y.data_ptr(), key, c.byref(t))
        if op == "bmm":
            result = self.lib.kl1_bmm(self.engine, *shape, x.shape[-1], *args[:3], c.byref(t))
        elif conv is not None:
            result = self.lib.kl1_conv(self.engine, (c.c_int*11)(*conv), *args)
        else:
            result = self.lib.kl1_mm(self.engine, *shape, x.shape[1], *args)
        if result:
            raise RuntimeError(f"KL1 {op} {tuple(x.shape)} x {tuple(w.shape)}: "
                               f"{self.lib.k200_error().decode()}")
        self.calls += 1
        self.ops[op] += 1
        self.macs += macs
        self.hits += t.hits
        self.uploaded += t.uploaded
        self.downloaded += t.downloaded
        self.peak = max(self.peak, t.resident)
        self.pd_calls.update(range(t.pds))
        self.elapsed += time.perf_counter() - start
        return y

    def _eligible(self, x, w, bias, macs, output):
        return (macs >= self.min_macs and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
                and all(a.device.type == "cpu" and a.layout == torch.strided and a.dtype == x.dtype
                        and not a.is_neg() and 0 < a.numel() <= 2**27
                        for a in (x, w, bias) if a is not None)
                and 0 < output <= 2**27)

    def _mm(self, x, b, bias=None, *, alpha=1, beta=1):
        if x.ndim != 2 or b.ndim != 2 or x.shape[1] != b.shape[0] or alpha != 1 or beta != 1:
            return None
        m, k = x.shape
        n = b.shape[1]
        if bias is not None and bias.shape not in ((n,), (1,n), (m,n)):
            return None
        if not self._eligible(x, b, bias, m*n*k, m*n):
            return None
        y = self._execute("mm" if bias is None else "addmm", x, b, (m, n), m*n*k)
        if bias is not None:
            y.add_(bias)
        return y.to(x.dtype)

    def _bmm(self, x, b):
        if x.ndim != 3 or b.ndim != 3 or x.size(0) != b.size(0) or x.size(2) != b.size(1):
            return None
        batch, m, k = x.shape
        n = b.shape[2]
        macs = batch*m*n*k
        if batch > 1024 or not self._eligible(x, b, None, macs, batch*m*n):
            return None
        return self._execute("bmm", x, b, (batch, m, n), macs).to(x.dtype)

    def _conv(self, x, w, bias, stride, padding, dilation, transposed, output_pad, groups):
        if (transposed or groups != 1 or x.ndim != 4 or w.ndim != 4 or x.shape[1] != w.shape[1]
                or tuple(dilation) != (1,1) or tuple(output_pad) != (0,0)):
            return None
        batch, channels, h, width = x.shape
        filters, _, kh, kw = w.shape
        ph, pw = padding
        sh, sw = stride
        if (kh != kw or kh not in (1,3,5,7) or ph != pw or not 0 <= ph < kh
                or sh != sw or sh not in (1,2) or (bias is not None and bias.shape != (filters,))):
            return None
        oh, ow = (h+2*ph-kh)//sh+1, (width+2*pw-kw)//sw+1
        size = batch*filters*oh*ow
        macs = size*channels*kh*kw
        if min(oh,ow) < 1 or not self._eligible(x, w, bias, macs, size):
            return None
        def chunk(z, rows):
            output = (z.size(0), filters, rows, ow)
            cost = z.size(0)*filters*rows*ow*channels*kh*kw
            return self._execute("conv2d", z, w, output, cost,
                                 (*z.shape, filters, kh, kw, sh, sw, ph, pw))

        # Bound im2col workspace. VAE decoders often process 256–512px tiles.
        # Overlap by one receptive-field radius and discard the artificial boundaries.
        budget = 2**27 // (channels*kh*kw*ow)
        if batch*oh <= budget:
            y = chunk(x, oh)
        elif budget >= oh:
            y = torch.cat([chunk(z, oh) for z in x.split(budget//oh)], dim=0)
        elif sh == 1 and 2*ph+1 == kh and budget >= 16+2*ph:
            step = budget-2*ph
            y = torch.empty((batch, filters, oh, ow), dtype=torch.float32, device="cpu")
            for index in range(batch):
                for start in range(0, oh, step):
                    end = min(oh, start+step)
                    lo, hi = max(0, start-ph), min(h, end+ph)
                    part = chunk(x[index:index+1, :, lo:hi], hi-lo)
                    y[index:index+1, :, start:end].copy_(part[:, :, start-lo:end-lo])
        else:
            return None
        if bias is not None:
            y.add_(bias.view(1,-1,1,1))
        fmt = torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        return y.to(dtype=x.dtype, memory_format=fmt)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        aten = torch.ops.aten
        if func == aten.mm.default:
            y = self._mm(*args, **kwargs)
        elif func == aten.bmm.default:
            y = self._bmm(*args, **kwargs)
        elif func == aten.addmm.default:
            y = self._mm(args[1], args[2], args[0], **kwargs)
        elif func == aten.convolution.default:
            y = self._conv(*args, **kwargs)
        else:
            return func(*args, **kwargs)
        if y is not None:
            return y
        self.skips[str(func)] += 1
        return func(*args, **kwargs)


@contextmanager
def accelerate(*, devices=0, cache_mb=4096, min_macs=64*1024**2, pack=True):
    """Use with CPU tensors. A cache budget is per die. SDK errors abort the operation."""
    if os.environ.get("K200_GUARDED") != "1":
        raise RuntimeError("Please launch under ./run -- python ... for device monitoring")
    engine = _Offload(devices, cache_mb, min_macs, pack)
    try:
        with torch.no_grad(), engine:
            yield engine
    finally:
        engine.close()
