"""A reusable, single-PD K200 session for the supported ONNX tensor subset.

Only the Python metadata and run interface resemble ONNX Runtime. No ORT
provider, CPU execution path or automatic graph partitioning is involved.
"""
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from traceback import clear_frames

from google.protobuf.message import DecodeError
import numpy as np
import onnx

from .__main__ import signature, validate
from .lower import compile_program, plan
from .program import Call, Program, require
from .promotion import promote_feeds, promote_model


@dataclass
class NodeArg:
    name: str
    type: str
    shape: list | None


def _metadata(specs):
    types = {"float32": "float", "float16": "float16", "bool": "bool", "int32": "int32", "int64": "int64"}
    return [NodeArg(s["name"], f"tensor({types[s['dtype']]})",
                    None if s["shape"] is None else list(s["shape"])) for s in specs]


def _inline_only(message):
    # Serialized model bytes have no trusted directory for sidecar files.
    # Check this before ONNX validation or conversion accesses any tensor.
    if isinstance(message, onnx.TensorProto):
        require(not message.external_data and message.data_location != onnx.TensorProto.EXTERNAL,
                "External tensor data requires a local ONNX model path")
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                _inline_only(child)


def _load(source):
    try:
        if isinstance(source, bytes):
            model = onnx.load_model_from_string(source)
            _inline_only(model)
            onnx.checker.check_model(model)
        else:
            require(isinstance(source, (str, os.PathLike)), "Expected an ONNX model path or bytes")
            path = Path(source)
            onnx.checker.check_model(str(path))
            model = onnx.load(path, load_external_data=True)
    except (DecodeError, onnx.checker.ValidationError) as exc:
        raise ValueError(f"Invalid ONNX model: {exc}") from exc
    require(not model.training_info, "Training graphs are unsupported")
    return model


def _open_device(index):
    if os.environ.get("K200_GUARDED") != "1":
        raise RuntimeError("K200 inference requires ./run -- python ...")
    from k200.resident import Device
    return Device(index)


def _traffic(before, after, *, upload=None, download=0):
    keys = ("calls", "host_to_card_bytes", "card_to_host_bytes", "peer_bytes")
    delta = {k: after[k] - before[k] for k in keys}
    if (after.get("device_failed") or delta["calls"] < 0 or delta["peer_bytes"] or
            delta["card_to_host_bytes"] != download or
            (upload is not None and delta["host_to_card_bytes"] != upload)):
        raise RuntimeError(f"Unexpected K200 state or transfer: {delta}")
    return delta


class _Prepared:
    """Own only the static values needed by subsequent runs.

    The single-shot program treats the first feed as part of setup. Here
    every setup step reachable from that feed must run again, including
    boolean mask conversion. Never retain the original per-request arrays.
    """
    def __init__(self, program, feeds):
        self.shapes = {k: v.shape for k, v in feeds.items()}
        self.controls = {k: feeds[k].tobytes() for k in program.control_names}
        self.outputs = program.outputs
        self.values = {}
        self.limits = {}
        for step in program.calls.values():
            if step.op == "lookup":
                table, indices = step.operands
                if indices in program.input_names:
                    name = program.input_names[indices]
                    self.limits[name] = min(self.limits.get(name, table.shape[0]), table.shape[0])

        prepare, self.infer, self.uses = program.schedule()
        require(any(step.op != "reshape" for _, step in self.infer),
                "Graph requires no resident inference kernel")
        self.static, self.inputs, self.refresh = [], [], []
        changing = set()
        for ref, step in prepare:
            if ref in program.input_names:
                require(step.op in ("tensor", "token_ids"), "Invalid runtime upload")
                self.inputs.append((ref, step.op, program.input_names[ref]))
                changing.add(ref)
            elif any(x in changing for x in step.operands):
                self.refresh.append((ref, step))
                changing.add(ref)
            else:
                self.static.append((ref, step))
        self.description = dict(
            weight_ops=dict(Counter(s.op for _, s in self.static)),
            input_ops=dict(Counter(s.op for ref, s in prepare if ref in changing)),
            resident_ops=dict(Counter(s.op for _, s in self.infer)),
            rewrites=dict(program.rewrites), controls=sorted(self.controls))

    def matches(self, feeds):
        return (all(feeds[k].shape == shape for k, shape in self.shapes.items()) and
                all(feeds[k].tobytes() == value for k, value in self.controls.items()))

    def bind(self, feeds):
        # Check in the source dtype: int64 values must not wrap to valid
        # int32 IDs. A shared position input can index several tables.
        for name, limit in self.limits.items():
            data = feeds[name]
            require(0 <= data.min() and data.max() < limit,
                    f"{name}: negative or out-of-range Gather indices")
        uploads = []
        for ref, op, name in self.inputs:
            array = feeds[name]
            if op == "token_ids":
                array = np.ascontiguousarray(array, dtype=np.int32).reshape(ref.shape)
            elif array.dtype == np.bool_:
                # The K200 tensor API uploads boolean masks as 0/1 FP32.
                array = array.astype(np.float32, order="C")
            uploads.append((ref, Call(op, (), (array,), True)))
        return uploads

    def prepare(self, device):
        Program.execute(device, self.static, self.values, self.uses)
        self.static.clear()
        device.sync()

    def release(self):
        # An interrupted setup can still own the host initializer arrays.
        self.static.clear()
        self.values.clear()

    def run(self, device, uploads, outputs, before):
        values, left = self.values.copy(), self.uses.copy()
        try:
            start = perf_counter()
            Program.execute(device, uploads, values, left)
            Program.execute(device, self.refresh, values, left)
            device.sync()
            ready = perf_counter()
            loaded = device.snapshot()
            input_bytes = sum(s.params[0].nbytes for _, s in uploads)
            inputs = _traffic(before, loaded, upload=input_bytes)
            begin = perf_counter()
            Program.execute(device, self.infer, values, left)
            device.sync()
            end = perf_counter()
            finished = device.snapshot()
            inference = _traffic(loaded, finished, upload=0)
            if not inference["calls"]:
                raise RuntimeError("No resident inference kernel ran")
            read = perf_counter()
            results = [values[self.outputs[k]].numpy() for k in outputs]
            readback_s = perf_counter() - read
        finally:
            values.clear()
        for k, array in zip(outputs, results, strict=True):
            if array.shape != self.outputs[k].shape or array.dtype != np.float32:
                raise RuntimeError(f"{k}: inconsistent K200 result")
        after = device.snapshot()
        readback = _traffic(finished, after, upload=0, download=sum(x.nbytes for x in results))
        if before.get("live_bytes") != after.get("live_bytes"):
            raise RuntimeError("K200 retained temporary tensors after readback")
        return results, dict(input_s=ready-start, inference_s=end-begin, readback_s=readback_s,
                             inputs=inputs, inference=inference, readback=readback,
                             live_bytes=after.get("live_bytes"), **self.description)


class InferenceSession:
    """Use a trusted ONNX path or self-contained model bytes with one K200 PD.

    Model validation and metadata inspection are offline. The first run
    opens the device and prepares constants. Use as a context manager.
    """
    def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, *,
                 device=0, pack=False, fold_bn=False, promote=False):
        require(all(x is None for x in (sess_options, providers, provider_options)),
                "ORT providers and session options are unsupported; use K200 device=0 or 1")
        require(type(device) is int and device in (0, 1), "Expected K200 PD 0 or 1")
        require(all(type(x) is bool for x in (pack, fold_bn, promote)), "Expected boolean session flags")
        model = _load(path_or_bytes)
        self._inputs = signature(model.graph)["inputs"]
        if promote:
            model, _ = promote_model(model)
        self._steps = plan(model)
        self._outputs = signature(model.graph)["outputs"]
        self._model = model
        self._index, self._pack, self._fold, self._promote = device, pack, fold_bn, promote
        self._owner = os.getpid()
        self._lock = Lock()
        self._stack = ExitStack()
        self._device = self._prepared = None
        self._closed = False
        self._preparations = 0
        self.last_run = None

    def get_inputs(self):
        return _metadata(self._inputs)

    def get_outputs(self):
        return _metadata(self._outputs)

    def _check_owner(self):
        if self._owner != os.getpid():
            raise RuntimeError("K200 session inherited across fork")

    def _check_open(self):
        if self._closed:
            raise RuntimeError("K200 session is closed")

    def __getstate__(self):
        raise TypeError("K200 sessions own device buffers and cannot be copied or pickled")

    def _release_weights(self):
        # A saved validation traceback can still reference the prepared plan.
        if self._prepared is not None:
            self._prepared.release()
            self._prepared = None

    def _clear(self):
        self._release_weights()
        if self._device is None:
            return None
        self._device.trim()
        end = self._device.snapshot()
        if end.get("live_bytes", 0):
            raise RuntimeError("K200 session failed to release resident tensors")
        return end

    def clear_cache(self):
        """Release prepared weights and pooled buffers, keeping the model and device."""
        self._check_owner()
        with self._lock:
            self._check_open()
            try:
                return self._clear()
            except BaseException:
                self._close()
                raise

    def _close(self):
        self._closed = True
        self._release_weights()
        self._device = self._model = self._steps = None
        self._stack.close()

    def close(self):
        self._check_owner()
        with self._lock:
            self._close()

    def __enter__(self):
        self._check_owner()
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def run(self, output_names, input_feed, run_options=None):
        """Return host FP32 NumPy arrays in the requested graph-output order."""
        self._check_owner()
        with self._lock:
            self._check_open()
            self.last_run = None
            start = perf_counter()
            require(run_options is None, "ORT RunOptions are unsupported")
            names = [s["name"] for s in self._outputs]
            require(output_names is None or (isinstance(output_names, (list, tuple)) and
                    all(isinstance(k, str) and k in names for k in output_names)),
                    f"Expected graph output names from {names}")
            outputs = list(output_names or names)
            require(isinstance(input_feed, Mapping) and all(isinstance(k, str) and isinstance(v, np.ndarray)
                    for k, v in input_feed.items()), "input_feed must map input names to NumPy arrays")
            feeds = {k: np.asarray(v) for k, v in input_feed.items()}
            if self._promote:
                feeds = promote_feeds(feeds, self._inputs, {})
            else:
                validate(feeds, self._inputs, {})
            # Distinct input names may initially alias the same ndarray.
            # Snapshot bounded token/control arrays before validating their
            # values. Larger arrays can only serve as shape metadata.
            for key, array in feeds.items():
                if array.dtype.kind == "i":
                    feeds[key] = array.copy(order="C") if array.size <= 1 << 20 else array.view()
            hit = self._prepared is not None and self._prepared.matches(feeds)
            if hit:
                prepared = self._prepared
            else:
                program = compile_program(self._model, self._steps, feeds, self._pack, fold_bn=self._fold)
                prepared = _Prepared(program, feeds)
                del program
            uploads = prepared.bind(feeds)
            planned = perf_counter()
            # No invalid feed or failed shape plan should evict a valid cache.
            try:
                if self._device is None:
                    self._device = self._stack.enter_context(_open_device(self._index))
                if not hit and self._prepared is not None:
                    self._clear()
                d = self._device
                before = d.snapshot()
                if not hit:
                    prepared.prepare(d)
                    self._prepared = prepared
                    self._preparations += 1
                ready = d.snapshot() if not hit else before
                setup_s = perf_counter() - planned
                setup = _traffic(before, ready, upload=0 if hit else None)
                result, report = prepared.run(d, uploads, outputs, ready)
            except BaseException as exc:
                # A partial kernel failure may invalidate both stream and cache.
                prepared.release()
                # The traceback can outlive the session. Release operands in
                # unwound kernel and readback frames before closing the PD.
                clear_frames(exc.__traceback__)
                self._close()
                raise
            self.last_run = dict(pd=self._index, packed=self._pack, fold_bn=self._fold,
                                 promoted=self._promote, cache_hit=hit, preparations=self._preparations,
                                 plan_s=planned-start, setup_s=setup_s, setup=setup, outputs=outputs,
                                 total_s=perf_counter()-start, **report)
            return result
