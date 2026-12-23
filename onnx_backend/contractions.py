"""Compile ONNX matrix contractions with shape arithmetic only.

Repeated labels within an operand select a diagonal on the device. For a pair
of operands, combine all contracted axes into one GEMM inner dimension. Skip
replication of singleton heads by including them in the free matrix axes.
"""
from collections import Counter
from itertools import combinations
from math import prod
import string

import numpy as np

from .layers import reduce
from .program import broadcast, require
from .sampling import take


def matmul(p, x, w):
    """ONNX MatMul with NumPy vector promotion and leading-dimension broadcast."""
    require(x.shape and w.shape, "MatMul requires at least vector operands")
    a_vector, b_vector = len(x.shape) == 1, len(w.shape) == 1
    if a_vector:
        x = p.view(x, (1, x.shape[0]))
    if b_vector:
        w = p.view(w, (w.shape[0], 1))
    m, k = x.shape[-2:]
    k2, n = w.shape[-2:]
    require(k == k2, "MatMul: contracting dimensions differ")
    batches = broadcast(x.shape[:-2], w.shape[:-2])
    if prod(w.shape[:-2]) == 1:
        # A shared RHS needs one linear call, even for rank-4 attention projections.
        if w in p.flipped:
            rhs = p.view(p.flipped[w], (n, k))
        else:
            rhs = p.transpose(p.view(w, (k, n)), (1, 0))
        y = p.emit("linear", (*x.shape[:-1], n), (x, p.weight(rhs)))
    else:
        transpose = w in p.flipped
        if transpose:
            w = p.flipped[w]
            p.rewrites["bmm_trans_b"] += 1
        a = p.expand(x, (*batches, m, k))
        # Consecutive query heads can share a single K/V matrix. Fold the
        # suffix of broadcast dimensions into rows instead of copying the RHS.
        width = len(batches)
        rhs_batch = (1,)*(width+2-len(w.shape)) + w.shape[:-2]
        while width and rhs_batch[width-1] == 1:
            width -= 1
        rows = m * prod(batches[width:])
        if rows != m:
            p.rewrites["shared_bmm_rhs"] += 1
        rhs = p.view(w, (*rhs_batch[:width], *w.shape[-2:]))
        rhs = p.expand(rhs, (*batches[:width], *w.shape[-2:]))
        count = prod(batches[:width])
        a = p.view(a, (count, rows, k))
        rhs = p.view(rhs, (count, *w.shape[-2:]))
        y = p.emit("bmm", (count, rows, n), (a, rhs), transpose)
    return p.view(y, (*batches, *(() if a_vector else (m,)), *(() if b_vector else (n,))))


def matrix_equation(equation):
    """Recognize ordered [batch]ij,[batch]jk->[batch]ik or transposed RHS.

    Return the RHS column axis. Detailed rank and broadcast checks stay in
    einsum(), including the case of a singleton contracting dimension.
    """
    if len(equation) > 4096:
        return None
    parts = equation.decode("ascii").replace(" ", "").split("->")
    if len(parts) != 2 or parts[0].count(",") != 1:
        return None
    a, b = parts[0].split(",")
    result = parts[1]
    if a.startswith("...") and b.startswith("...") and result.startswith("..."):
        a, b, result = a[3:], b[3:], result[3:]
    if (len(a) < 2 or len(result) != len(a) or a[:-1] != result[:-1] or
            len(set(a + result)) != len(a)+1 or not all(c in string.ascii_letters for c in a+result)):
        return None
    if b == a[:-2]+a[-1]+result[-1]:
        return -1
    if b == a[:-2]+result[-1]+a[-1]:
        return -2
    return None


def _equation(inputs, equation):
    require(0 < len(inputs) <= 16 and len(equation) <= 4096, "Einsum: excessive operands or equation")
    parts = equation.decode("ascii").replace(" ", "").split("->")
    terms = parts[0].split(",")
    require(len(parts) <= 2 and len(terms) == len(inputs), "Einsum: malformed operand list")
    for s in [*terms, *parts[1:]]:
        require(s.count("...") <= 1 and all(c in string.ascii_letters for c in s.replace("...", "")),
                "Einsum: malformed subscript")
    counts = {len(t.shape)-len(s)+3 for s,t in zip(terms, inputs) if "..." in s}
    require(len(counts) <= 1 and min(counts, default=0) >= 0, "Einsum: inconsistent ellipsis rank")
    # Internal labels cannot collide with upper- or lowercase ASCII indices.
    dots = "".join(chr(128+i) for i in range(next(iter(counts), 0)))
    names = [s.replace("...", dots) for s in terms]
    sizes = {}
    for labels, t in zip(names, inputs):
        require(len(labels) == len(t.shape), "Einsum: input rank mismatch")
        local = {}
        for label, n in zip(labels, t.shape):
            require(local.setdefault(label, n) == n, "Einsum: expected square diagonal")
            old = sizes.setdefault(label, n)
            require(n == old or min(n, old) == 1, "Einsum: inconsistent dimensions")
            sizes[label] = max(n, old)
    if len(parts) == 2:
        result = parts[1].replace("...", dots)
        require(set(result) <= sizes.keys() and len(set(result)) == len(result) and
                (not dots or "..." in parts[1]), "Einsum: invalid output labels")
    else:
        counts = Counter("".join(terms).replace("...", ""))
        result = dots + "".join(sorted(c for c,freq in counts.items() if freq == 1))
    require(prod(sizes[c] for c in result) <= 1 << 28, "Einsum: output exceeds 1 GiB")
    return names, result


def _order(p, x, labels, desired):
    """Move axes in contiguous groups. Keep all device permutations at rank <= 4."""
    if labels == desired:
        return x
    dims = dict(zip(labels, x.shape, strict=True))
    if len(labels) <= 4:
        return p.transpose(x, tuple(labels.index(c) for c in desired))
    for i, c in enumerate(desired):
        j = labels.index(c)
        if j == i:
            continue
        left, span, right = (prod(dims[d] for d in group) for group in
                             (labels[:i], labels[i:j], labels[j+1:]))
        if dims[c] > 1 and span > 1:
            x = p.view(x, (left, span, dims[c], right))
            x = p.transpose(x, (0, 2, 1, 3))
        labels = labels[:i] + c + labels[i:j] + labels[j+1:]
    return p.view(x, tuple(dims[c] for c in desired))


def _diagonals(p, x, labels):
    while len(set(labels)) < len(labels):
        c = next(c for c in labels if labels.count(c) > 1)
        n, copies = x.shape[labels.index(c)], labels.count(c)
        rest = labels.replace(c, "")
        x = _order_diagonal(p, x, labels, c)
        x = p.view(x, (n**copies, *x.shape[copies:]))
        require(n <= 1 << 20, "Einsum: diagonal too long")
        stride = sum(n**i for i in range(copies))
        ids = np.arange(n, dtype=np.int32) * stride
        x = take(p, x, 0, ids)
        labels = c+rest
        p.rewrites["einsum_diagonals"] += 1
    return x, labels


def _order_diagonal(p, x, labels, c):
    # Disambiguate all copies before applying a permutation.
    axes = "".join(chr(i) for i in range(len(labels)))
    order = sorted(range(len(labels)), key=lambda i: labels[i] != c)
    return _order(p, x, axes, "".join(axes[i] for i in order))


def _reduce_private(p, x, labels, keep):
    axes = [i for i,c in enumerate(labels) if c not in keep]
    return reduce(p, "sum", x, axes, False), "".join(c for c in labels if c in keep)


def _without_singletons(p, x, labels, other):
    dims = dict(zip(labels, x.shape))
    keep = "".join(c for c in labels if dims[c] != 1 or other.get(c, 1) == 1)
    if keep != labels:
        p.rewrites["einsum_broadcast_axes"] += len(labels)-len(keep)
        x = p.view(x, tuple(dims[c] for c in keep))
    return x, keep


def _pair(p, a, b, keep):
    x, left = a
    y, right = b
    # A frozen projection can be transformed and packed once as RHS.
    if x in p.weights and y not in p.weights:
        x, y = y, x
        left, right = right, left
    x, left = _without_singletons(p, x, left, dict(zip(right, y.shape)))
    y, right = _without_singletons(p, y, right, dict(zip(left, x.shape)))
    x, left = _reduce_private(p, x, left, keep.union(right))
    y, right = _reduce_private(p, y, right, keep.union(left))
    dims = dict(zip(left, x.shape))
    dims.update(zip(right, y.shape))
    batch = "".join(c for c in left if c in right and c in keep)
    inner = "".join(c for c in left if c in right and c not in keep)
    rows = "".join(c for c in left if c not in right)
    cols = "".join(c for c in right if c not in left)
    bsize, m, k, n = [prod(dims[c] for c in s) for s in (batch, rows, inner, cols)]
    x = _order(p, x, left, batch+rows+inner)
    x = p.view(x, (bsize, m, k))
    raw_rhs = right == batch+cols+inner
    if not raw_rhs:
        y = _order(p, y, right, batch+inner+cols)
    if k == 1:
        z = p.binary("mul", x, p.view(y, (bsize, 1, n)))
    elif m == n == 1:
        products = p.binary("mul", x, p.view(y, x.shape))
        z = reduce(p, "sum", products, (-1,), False)
    else:
        if raw_rhs:
            y = p.transpose(p.view(y, (bsize, n, k)), (0, 2, 1))
        else:
            y = p.view(y, (bsize, k, n))
        z = matmul(p, x, y)
    labels = batch+rows+cols
    return p.view(z, tuple(dims[c] for c in labels)), labels


def einsum(p, inputs, equation):
    names, result = _equation(inputs, equation)
    terms = [_diagonals(p, x, s) for x,s in zip(inputs, names)]
    while len(terms) > 1:
        # Prefer the smallest live intermediate. Never expand a shared
        # reduction index into a full Cartesian product of activations.
        def cost(pair):
            i,j = pair
            keep = set(result).union(*(s for k,(_,s) in enumerate(terms) if k not in pair))
            dims = {}
            for x,s in (terms[i], terms[j]):
                for c,n in zip(s, x.shape):
                    dims[c] = max(n, dims.get(c, 1))
            return prod(dims[c] for c in dims.keys() & keep), prod(dims.values()), i, j, keep

        _, _, i, j, keep = min(map(cost, combinations(range(len(terms)), 2)))
        terms[i] = _pair(p, terms[i], terms.pop(j), keep)
    x, labels = _reduce_private(p, *terms[0], set(result))
    p.rewrites["einsum"] += 1
    return _order(p, x, labels, result)
