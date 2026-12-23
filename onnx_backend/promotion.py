"""Explicit ONNX FP16 storage to FP32 graph conversion before lowering."""
from math import prod

import numpy as np
import onnx
from onnx import AttributeProto as A, TensorProto as T, numpy_helper

from .__main__ import signature, validate
from .program import require


MAX_ELEMENTS = 1 << 28  # Same 1 GiB FP32 operand limit as Program.emit.


def _widen_tensor(t):
    if t.data_type != T.FLOAT16:
        return 0
    # A half tensor can use raw_data or the low 16 bits of int32_data.
    # Decode with ONNX first, retaining its name, dimensions and metadata.
    raw = numpy_helper.to_array(t).astype("<f4").tobytes()
    t.ClearField("int32_data")
    t.raw_data = raw
    t.data_type = T.FLOAT
    return 1


def _check_cast(node, types):
    target = next((a.i for a in node.attribute if a.name == "to"), None)
    source = types.get(node.input[0])
    require(source is not None, f"Cast: unknown input type for {node.input[0]}")
    # A request for an explicit FP16 rounding boundary cannot be rewritten
    # into an FP32 identity. The resident planner checks integer shape uses.
    require(target != T.FLOAT16, "Cast to FLOAT16 is unsupported in promotion mode")
    if target == T.FLOAT:
        require(source in (T.FLOAT16, T.FLOAT, T.INT32, T.INT64), "Cast: unsupported source type")
    if target in (T.INT32, T.INT64):
        require(source in (T.INT32, T.INT64) and not (source == T.INT64 and target == T.INT32),
                "Cast: expected non-narrowing integer shape conversion")
    if target == T.BOOL:
        require(source == T.BOOL, "Cast: expected a boolean causal condition")


def promote_model(model):
    """Return a separate, checked FP32 model and a record of the conversion.

    Strictly check source types *before* widening. Otherwise, for example,
    Add(half, float) would accidentally become a type-correct Add(float, float).
    Graph inference supplies a copy and element types. It runs no model kernels.
    """
    require(not model.training_info and not model.functions and not model.graph.sparse_initializer,
            "promotion requires a dense inference graph without custom functions")
    require(all(a.type not in (A.GRAPH, A.GRAPHS, A.SPARSE_TENSOR, A.SPARSE_TENSORS, A.TENSORS)
                for node in model.graph.node for a in node.attribute),
            "promotion does not support nested graphs, sparse tensors or tensor lists")
    # Fail before allocating an obviously oversized converted graph. ONNX
    # checks the exact serialized size again after the conversion.
    tensors = list(model.graph.initializer)
    tensors.extend(a.t for node in model.graph.node for a in node.attribute if a.type == A.TENSOR)
    for t in tensors:
        require(not t.external_data and t.data_location != T.EXTERNAL,
                f"{t.name}: load external data before promotion")
        require(all(d >= 0 for d in t.dims), f"{t.name}: negative tensor dimension")
    payload = sum(4*prod(t.dims) if t.data_type == T.FLOAT16 else t.ByteSize() for t in tensors)
    require(payload <= onnx.checker.MAXIMUM_PROTOBUF, "promoted graph exceeds the ONNX protobuf limit")
    require(all(prod(t.dims) <= MAX_ELEMENTS for t in tensors if t.data_type == T.FLOAT16),
            "promoted tensor exceeds 1 GiB")
    try:
        onnx.checker.check_model(model)
        converted = onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True, data_prop=False)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        raise ValueError(f"Invalid source graph for FP16 promotion: {exc}") from exc
    g = converted.graph
    types = {w.name: w.data_type for w in g.initializer}
    for value in (*g.input, *g.value_info, *g.output):
        elem = value.type.tensor_type.elem_type
        require(elem and types.get(value.name, elem) == elem,
                f"{value.name}: unknown or conflicting tensor type")
        types[value.name] = elem
        if elem == T.FLOAT16:
            value.type.tensor_type.elem_type = T.FLOAT
    constants = 0
    for node in g.node:
        if node.op_type == "Cast":
            _check_cast(node, types)
        for a in node.attribute:
            if a.type == A.TENSOR:
                require(node.op_type in ("Constant", "ConstantOfShape") and a.name == "value",
                        f"{node.op_type}: unsupported tensor attribute {a.name}")
                constants += _widen_tensor(a.t)
    initializers = sum(_widen_tensor(w) for w in g.initializer)
    require(converted.ByteSize() <= onnx.checker.MAXIMUM_PROTOBUF,
            "promoted graph exceeds the ONNX protobuf limit")
    try:
        onnx.checker.check_model(converted, full_check=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        raise ValueError(f"Invalid promoted FP32 graph: {exc}") from exc
    source, execution = signature(model.graph), signature(g)
    info = dict(mode="fp16_to_fp32", reference="promoted_fp32",
                source_inputs=source["inputs"], source_outputs=source["outputs"],
                execution_inputs=execution["inputs"], execution_outputs=execution["outputs"],
                widened_inputs=[s["name"] for s in source["inputs"] if s["dtype"] == "float16"],
                widened_initializers=initializers, widened_constants=constants)
    return converted, info


def promote_feeds(feeds, source_inputs, symbols):
    """Preserve the original input file contract including integer and bool types."""
    validate(feeds, source_inputs, symbols)
    for name, v in feeds.items():
        if v.dtype == np.float16:
            require(v.size <= MAX_ELEMENTS, f"{name}: promoted input exceeds 1 GiB")
    return {k: v.astype(np.float32, order="C") if v.dtype == np.float16 else v
            for k, v in feeds.items()}
