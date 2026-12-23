"""Shape-specialized ONNX instructions for one resident K200 device.

Only tensor dimensions and integer ONNX control inputs participate in lowering.
The instruction builder has no access to an accelerator or to activation values.
"""
from collections import Counter
from dataclasses import dataclass
from math import prod
from time import perf_counter
from statistics import median

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def axis(i, rank):
    require(-rank <= i < rank, f"axis {i} outside rank {rank}")
    return i % rank


def broadcast(*shapes):
    # Compute with dimensions alone, without creating data arrays.
    return np.broadcast_shapes(*shapes)


@dataclass(eq=False, frozen=True)
class Ref:
    shape: tuple


@dataclass
class Call:
    op: str
    operands: tuple
    params: tuple
    setup: bool


class Program:
    def __init__(self, pack):
        self.pack = pack
        self.calls = {}
        self.weights = set()
        self.transforms = {}
        self.flipped = {}
        self.ids = {}
        # Runtime upload roots and shape-sensitive integer controls. A
        # reusable session separates these from true one-time initializers.
        self.input_names = {}
        self.control_names = set()
        self.const_scalars = {}
        self.outputs = {}
        self.rewrites = Counter()

    def emit(self, op, shape, operands=(), *params, setup=False):
        shape = tuple(int(d) for d in shape)
        require(all(d > 0 for d in shape) and prod(shape) <= (1 << 28),
                f"{op}: empty or oversized device tensor {shape}")
        require(all(x is None or isinstance(x, Ref) for x in operands),
                f"{op}: integer shape/indices cannot be used as activations")
        if setup:
            require(all(x is None or self.calls[x].setup for x in operands),
                    f"{op}: cannot compute a weight from runtime data")
        out = Ref(shape)
        self.calls[out] = Call(op, tuple(operands), params, setup)
        return out

    def upload(self, array, constant):
        if array.dtype in (np.int64, np.int32):
            return array
        require(array.dtype in (np.float16, np.float32, np.bool_), "expected float data or boolean mask")
        # Repeated exported scale formulas often have separate but identical
        # scalar literals. Match bit patterns, including the sign of zero.
        key = None
        if constant and array.dtype == np.float32 and array.size == 1:
            key = ("scalar",array.shape,array.tobytes())
            if key in self.transforms:
                return self.transforms[key]
        x = self.emit("tensor", array.shape, (), array, setup=True)
        if constant:
            self.weights.add(x)
            if key is not None:
                self.transforms[key] = x
            if not array.ndim and array.dtype == np.float32:
                self.const_scalars[x] = float(array)
        return x

    def lookup(self, table, ids, setup=False):
        require(isinstance(table, Ref) and len(table.shape) == 2 and
                isinstance(ids, np.ndarray) and ids.dtype in (np.int32, np.int64),
                "Gather requires a rank-2 table and integer input indices")
        require(0 < ids.size <= (1 << 20) and 0 <= ids.min() and ids.max() < table.shape[0],
                "unsupported negative or out-of-range Gather indices")
        # Reuse the same uploaded integer buffer for multiple tables.
        key = id(ids)
        if key not in self.ids:
            data = np.ascontiguousarray(ids, dtype=np.int32)
            tokens = self.emit("token_ids", data.shape, (), data, setup=True)
            self.ids[key] = (ids, tokens)
        tokens = self.ids[key][1]
        out = self.emit("lookup", (*tokens.shape, table.shape[1]), (table, tokens), setup=setup)
        if setup:
            self.weights.add(out)
        return self.view(out, (*ids.shape, table.shape[1]))

    def transform(self, op, x, shape, *params):
        key = (op, x, *params)
        if key not in self.transforms:
            static = x in self.weights
            y = self.emit(op, shape, (x,), *params, setup=static)
            if static:
                self.weights.add(y)
            self.transforms[key] = y
        return self.transforms[key]

    def view(self, x, shape):
        shape = tuple(shape)
        require(prod(shape) == prod(x.shape), f"cannot reshape {x.shape} to {shape}")
        if shape == x.shape:
            return x
        return self.transform("reshape", x, shape, shape)

    def transpose(self, x, perm):
        order = tuple(range(len(x.shape)))
        perm = tuple(perm)
        require(tuple(sorted(perm)) == order, "Transpose: invalid permutation")
        if perm == order:
            return x
        swapped = len(perm) >= 2 and perm == (*order[:-2], order[-1], order[-2])
        if swapped and x in self.flipped:
            return self.flipped[x]
        y = self.transform("transpose", x, tuple(x.shape[i] for i in perm), perm)
        if swapped:
            self.flipped[y] = x
        return y

    def weight(self, x):
        if self.pack and x in self.weights:
            return self.transform("pack", x, x.shape)
        return x

    def expand(self, x, shape):
        require(broadcast(x.shape, shape) == shape, f"cannot expand {x.shape} to {shape}")
        if x.shape == shape:
            return x
        if prod(shape) == prod(x.shape):
            return self.view(x, shape)
        return self.emit("expand", shape, (x,), shape)

    def pad(self, x, dim, left, right, value):
        """Crop or pad one dimension using only device operations."""
        dim = axis(dim, len(x.shape))
        if left < 0 or right < 0:
            x = self.slice(x, dim, max(0, -left), x.shape[dim] + min(0, right))
        parts = [x]
        for count, start in ((left, True), (right, False)):
            if count <= 0:
                continue
            shape = (*x.shape[:dim], count, *x.shape[dim+1:])
            key = ("pad", shape, value)
            if key not in self.transforms:
                self.transforms[key] = self.emit("full", shape, (), shape, value, setup=True)
            parts.insert(0 if start else len(parts), self.transforms[key])
        return self.concat(parts, dim)

    def binary(self, op, a, b):
        shape = broadcast(a.shape, b.shape)
        if op == "add":
            grouped = self.affine_group_norm(a,b,shape)
            if grouped is not None:
                return grouped
        if op == "div" and a.shape == shape and self.const_scalars.get(b) == 1:
            self.rewrites["divide_by_one"] += 1
            return a
        if op == "mul":
            for x, y in ((a, b), (b, a)):
                s = self.calls[x]
                if s.op == "sigmoid" and s.operands[0] == y:
                    self.rewrites["silu"] += 1
                    return self.unary("silu", y)
        if prod(shape) == 1 and a in self.weights and b in self.weights:
            key = (op,a,b)
            if key not in self.transforms:
                y = self.emit(op,shape,(a,b),setup=True)
                self.weights.add(y)
                self.transforms[key] = y
            return self.transforms[key]
        return self.emit(op, shape, (a, b))

    def unary(self, op, x, *params):
        if prod(x.shape) == 1 and x in self.weights:
            return self.transform(op,x,x.shape,*params)
        return self.emit(op, x.shape, (x,), *params)

    def strip_views(self, x):
        while self.calls[x].op == "reshape":
            x = self.calls[x].operands[0]
        return x

    def affine_group_norm(self, a, b, shape):
        """Recognize PyTorch GroupNorm exported as InstanceNorm + scale + bias."""
        if len(shape) < 3:
            return None
        batch, channels = shape[:2]
        channel_shape = (channels, *([1]*(len(shape)-2)))
        def vector(t):
            return t in self.weights and t.shape in (channel_shape,(1,*channel_shape))
        def constant(t,value):
            step = self.calls[t]
            return t in self.weights and step.op=="tensor" and np.all(step.params[0]==value)
        for mul,bias in ((a,b),(b,a)):
            step = self.calls[mul]
            if step.op != "mul" or mul.shape != shape or not vector(bias):
                continue
            for normalized,w in (step.operands,step.operands[::-1]):
                if normalized.shape != shape or not vector(w):
                    continue
                norm = self.calls[self.strip_views(normalized)]
                if norm.op != "group_norm":
                    continue
                data,one,zero = norm.operands
                groups,eps = norm.params
                if (data.shape[0] != batch or channels % groups or
                        not constant(one,1) or not constant(zero,0)):
                    continue
                # Both groupings flatten the same consecutive elements per batch.
                layout = shape if len(shape)==4 else (batch,channels,1,prod(shape[2:]))
                x = self.view(self.strip_views(data),layout)
                args = (x,self.view(w,(channels,)),self.view(bias,(channels,)))
                out = self.emit("group_norm",layout,args,groups,eps)
                self.rewrites["affine_group_norm"] += 1
                return self.view(out,shape)
        return None

    def scale(self, x, a, b=0.0):
        if a == 1 and b == 0:
            return x
        return self.unary("scale", x, a, b) if b else self.unary("scale", x, a)

    def slice(self, x, dim, begin, end):
        dim = axis(dim, len(x.shape))
        require(0 <= begin < end <= x.shape[dim], "empty or out-of-range Slice")
        if not begin and end == x.shape[dim]:
            return x
        shape = (*x.shape[:dim], end - begin, *x.shape[dim+1:])
        return self.emit("slice", shape, (x,), dim, begin, end)

    def concat(self, xs, dim):
        shape = list(xs[0].shape)
        dim = axis(dim, len(shape))
        for x in xs[1:]:
            require(x.shape[:dim] == tuple(shape[:dim]) and x.shape[dim+1:] == tuple(shape[dim+1:]),
                    "Concat: mismatched dimensions")
            shape[dim] += x.shape[dim]
        return xs[0] if len(xs) == 1 else self.emit("concat", shape, xs, dim)

    def schedule(self):
        # A folded sigmoid or K transpose may still have other users. Walk the
        # final dependency graph so only genuinely dead results disappear.
        uses = Counter(self.outputs.values())
        for ref, step in reversed(self.calls.items()):
            if uses[ref]:
                uses.update(x for x in step.operands if x is not None)
        prepare, infer = [], []
        queued = set()

        def queue(ref):
            if ref is not None and ref not in queued and self.calls[ref].setup:
                step = self.calls[ref]
                for x in step.operands:
                    queue(x)
                prepare.append((ref, step))
                queued.add(ref)

        # Upload one initializer just before transforming it, enabling the
        # allocator to release the unpacked copy before touching the next.
        for ref, step in self.calls.items():
            if uses[ref] and not step.setup:
                for x in step.operands:
                    queue(x)
                infer.append((ref, step))
        for ref in self.outputs.values():
            queue(ref)
        # Break the recursive closure's cycle so feeds and initializers are
        # released with this program, even when cyclic GC is disabled.
        del queue
        return prepare, infer, uses

    def describe(self):
        prep, infer, _ = self.schedule()
        return dict(setup_ops=dict(Counter(s.op for _, s in prep)),
                    resident_ops=dict(Counter(s.op for _, s in infer)),
                    rewrites=dict(self.rewrites),
                    outputs={name: list(t.shape) for name, t in self.outputs.items()})

    @staticmethod
    def execute(d, program, values, uses):
        for ref, step in program:
            args = [values[x] if x is not None else None for x in step.operands]
            if step.op == "reshape":
                out = args[0].reshape(ref.shape)
            elif step.op == "concat":
                out = d.concat(args, *step.params)
            elif step.op == "group_norm":
                groups, eps = step.params
                out = d.group_norm(args[0], groups, args[1], args[2], eps)
            else:
                out = getattr(d, step.op)(*args, *step.params)
                if step.op == "tensor" and ref.shape == () and out.shape == (1,):
                    out = out.reshape(())
            if tuple(out.shape) != ref.shape:
                raise RuntimeError(f"{step.op}: expected {ref.shape}, device returned {out.shape}")
            values[ref] = out
            for x in step.operands:
                if x is not None:
                    uses[x] -= 1
                    if not uses[x]:
                        del values[x]
            del args, out

    def run(self, d, repeat):
        require(repeat >= 1, "positive repeat count required")
        prep, infer, uses = self.schedule()
        start = perf_counter()
        base = {}
        self.execute(d, prep, base, uses)
        d.sync()
        setup_s = perf_counter() - start
        setup = d.snapshot()
        times = []
        fields = ("calls", "host_to_card_bytes", "card_to_host_bytes", "peer_bytes")
        before = setup
        for _ in range(repeat):
            values, left = base.copy(), uses.copy()
            start = perf_counter()
            self.execute(d, infer, values, left)
            d.sync()
            times.append(perf_counter() - start)
            final = d.snapshot()
            if final["calls"] <= before["calls"] or any(final[k] != before[k] for k in fields[1:]):
                raise RuntimeError("No resident kernel or unexpected inference transfer")
            before = final
        delta = {key: final[key] - setup[key] for key in fields}
        results = {name: values[x].numpy() for name, x in self.outputs.items()}
        readback = d.snapshot()
        if readback["card_to_host_bytes"] - final["card_to_host_bytes"] != sum(v.nbytes for v in results.values()):
            raise RuntimeError("Output size disagrees with K200 readback count")
        receipt = dict(device="kunlun-resident", pd=d.id, packed=self.pack, setup_s=setup_s,
                       inference_s=times, after_setup=setup, inference=delta,
                       repeat=repeat, median_inference_s=median(times), resident_inputs_reused=repeat > 1,
                       k200=readback, **self.describe())
        return results, receipt
