"""Opt-in, process-local reuse of frozen model parameters.

A cached stage owns only prepared parameter tensors. Keep prompt keys, values,
token IDs, masks, timesteps and latents in a fresh Graph for each request.
"""
from os import getpid
from threading import get_ident
from weakref import ref

from .parallel import Pair


class WeightCache:
    """Use as a context manager inside the lifetime of the selected PDs."""

    def __init__(self):
        self._owner = (getpid(), get_ident())
        self._entries = {}
        self.closed = False
        self.hits = 0

    def _check(self):
        if self.closed or self._owner != (getpid(), get_ident()):
            raise RuntimeError("A weight cache is valid only in its owning thread and process")

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.closed:
            return
        self._check()
        self.closed = True
        self._entries.clear()


def _mark(tensor):
    if tensor.is_inference():
        raise ValueError("Load a versioned checkpoint outside inference_mode")
    return (id(tensor), tensor._version, ref(tensor.untyped_storage()), tensor.data_ptr(),
            tuple(tensor.shape), tensor.dtype, tensor.stride())


def _fingerprint(models, updates):
    """Reject replaced modules, in-place edits and storage moves.

    This session is only for frozen checkpoints. Never mutate mapped bytes
    externally or via unsafe .data aliases that bypass Torch version tracking.
    """
    marks = []
    for model in models:
        if model.training:
            raise ValueError("Expected a frozen evaluation model")
        for _,tensor in (*model.named_parameters(remove_duplicate=False),
                         *model.named_buffers(remove_duplicate=False)):
            marks.append(_mark(tensor))
            for update in updates.get(tensor, ()):
                marks.append((update.factor, _mark(update.down), _mark(update.up)))
    return tuple(marks)


def _vectors(graph, models, peer, paired):
    """One H2D cast per dtype for small aligned affine and bias vectors.

    A native slice on axis 0 whose two boundaries are multiples of 64
    float32 elements is an HBM alias. No device kernel or raw DMA is needed.
    The replica uses one peer copy for the whole slab before taking views.
    """
    import torch
    groups = {}
    for model in models:
        for p in model.parameters():
            if (p.ndim == 1 and p.numel() and p.numel() % 64 == 0
                    and p.dtype in (torch.float16, torch.bfloat16, torch.float32)):
                groups.setdefault(p.dtype, {})[p] = None
    for group in groups.values():
        if len(group) < 2 or sum(p.numel() for p in group) > 2**21:
            continue
        slab = graph.d.tensor(torch.cat([p.detach() for p in group]))
        mirror = peer.peer(slab) if peer is not None else None
        start = 0
        for p in group:
            end = start + p.numel()
            view = graph.d.slice(slab, 0, start, end)
            graph.weights[p] = view
            if peer is not None:
                paired[p] = Pair(view, peer.slice(mirror, 0, start, end))
            start = end


def prepare(stage, graph, *models, peer=None, cache=None, bundle=False):
    """Populate a fresh graph and optionally return a separate paired mapping."""
    if cache is not None:
        cache._check()
        key = (graph.d, peer, graph.pack, bundle, models, _fingerprint(models, graph.updates))
        if stage in cache._entries:
            previous, first, paired = cache._entries[stage]
            if previous != key:
                raise ValueError(f"{stage} checkpoint, device or packing changed. Use a new weight cache")
            graph.weights.update(first)
            cache.hits += 1
            return paired.copy()

    paired = {}
    if bundle:
        _vectors(graph, models, peer, paired)
    graph.preload(*models)
    if peer is not None:
        for p, w in graph.weights.items():
            if p not in paired:
                paired[p] = Pair(w, peer.peer(w))
    if cache is not None:
        # Graph.clear() clears its own dictionaries at each stage boundary.
        cache._entries[stage] = key, graph.weights.copy(), paired.copy()
    return paired
