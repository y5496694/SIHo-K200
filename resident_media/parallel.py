"""Classifier-free guidance, video denoising or VAE frames on two K200 queues.

Pair equal-shaped tensors on two PDs. Independent graph operations enqueue
the first branch and then the second without a host barrier between them.
Peer copies synchronize both queues. A single host thread owns both queues
and the SDK device selector.
"""


class Pair:
    __slots__ = ("a", "b", "shape")

    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.shape = a.shape
        if self.shape != b.shape:
            raise ValueError("Parallel branch shapes differ")

    def reshape(self, *shape):
        return Pair(self.a.reshape(*shape), self.b.reshape(*shape))


class Branches:
    def __init__(self, first, second):
        if first is second:
            raise ValueError("Parallel execution requires two distinct PDs")
        self.first, self.second = first, second

    def replicate(self, x):
        return Pair(x, self.second.peer(x))

    def split(self, x):
        rows = x.shape[0]
        if rows % 2:
            raise ValueError("Parallel branches require equal leading dimensions")
        first = self.first.slice(x, 0, 0, rows//2)
        second = self.first.slice(x, 0, rows//2, rows)
        return Pair(first, self.second.peer(second))

    def gather(self, x):
        return self.first.concat([x.a, self.first.peer(x.b)], 0)

    def concat(self, tensors, axis):
        return Pair(self.first.concat([t.a for t in tensors], axis),
                    self.second.concat([t.b for t in tensors], axis))

    def sync(self):
        self.first.sync()
        self.second.sync()

    def snapshot(self):
        a = self.first.snapshot()
        b = self.second.snapshot()
        return {k: a[k]+b[k] for k in ("calls", "uploads", "readbacks", "peer_bytes")}

    def __getattr__(self, name):
        if name not in {"linear", "conv", "norm", "group_norm", "slice", "bmm", "softmax",
                        "add", "mul", "transpose", "scale", "gelu", "silu", "upsample"}:
            raise AttributeError(name)
        first, second = getattr(self.first, name), getattr(self.second, name)

        def enqueue(*args, **kwargs):
            # Keyword arguments here are scalar convolution or GEMM options.
            a = first(*(x.a if isinstance(x,Pair) else x for x in args), **kwargs)
            b = second(*(x.b if isinstance(x,Pair) else x for x in args), **kwargs)
            return Pair(a,b)

        setattr(self, name, enqueue)
        return enqueue


class VideoBranches(Branches):
    """Alternate between frame shards and complete temporal sequences.

    Frames are split contiguously for convolutions and spatial attention.
    Each PD runs the motion transformer for half the pixels, with every
    frame and every channel at each pixel. GroupNorm needs the full video
    and runs on the first PD before that split.
    """

    def split_frames(self, x):
        frames = x.shape[0]
        if frames < 2:
            raise ValueError("Parallel video requires at least two frames")
        if frames % 2 == 0:
            return self.split(x)
        # Keep a single padding frame on the second PD only. It participates
        # in per-frame work, never in GroupNorm across time or temporal attention.
        local = (frames+1)//2
        left = self.first.slice(x, 0, 0, local)
        right = self.second.peer(self.first.slice(x, 0, local, frames))
        last = self.second.slice(right, 0, local-2, local-1)
        return Pair(left, self.second.concat([right, last], 0))

    def gather_frames(self, x, frames):
        local = x.shape[0]
        if 2*local == frames:
            return self.gather(x)
        if 2*local != frames+1 or frames < 2:
            raise ValueError("Expected the two halves of a single video")
        right = self.second.slice(x.b, 0, 0, local-1)
        return self.first.concat([x.a, self.first.peer(right)], 0)

    def to_sequences(self, x, frames, groups, weight, bias, eps):
        _, c, h, w = x.shape
        d = self.first
        a = self.gather_frames(x, frames).reshape(1, frames, c, h*w)
        a = d.transpose(a, (0, 2, 1, 3))
        a = d.group_norm(a, groups, weight.a if weight is not None else None,
                         bias.a if bias is not None else None, eps)
        a = d.transpose(a, (0, 3, 2, 1)).reshape(h*w, frames, c)
        if h*w % 2:
            # The transformer is independent across pixels. Duplicate a
            # *whole* sequence after norm and discard it before the skip.
            a = d.concat([a, d.slice(a, 0, h*w-1, h*w)], 0)
        return self.split(a)

    def to_frames(self, a, residual):
        local, c, h, w = residual.shape
        # [pixel, frame, channel] -> [frame, channel, pixel]. Each PD
        # already has half the pixels it needs. Exchange only the rest.
        pixels, frames, _ = a.shape
        a = self.transpose(a.reshape(1, pixels, frames, c), (0, 2, 3, 1)).reshape(frames, c, pixels)
        early = self.slice(a, 0, 0, local)
        late = self.slice(a, 0, local, frames)
        if frames % 2:
            late = self.concat([late, self.slice(a, 0, frames-1, frames)], 0)
        x = Pair(self.first.concat([early.a, self.first.peer(early.b)], 2),
                 self.second.concat([self.second.peer(late.a), late.b], 2))
        if h*w % 2:
            x = self.slice(x, 2, 0, h*w)
        return self.add(residual, x.reshape(*residual.shape))
