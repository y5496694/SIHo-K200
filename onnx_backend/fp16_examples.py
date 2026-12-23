"""Export small fixed-seed FP16 ONNX fixtures with their original input types."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, numpy_helper

from .workloads import CASES


EXAMPLES = ("vision", "decoder", "encoder", "boolean", "cached", "broadcast")


def example(name):
    if name not in EXAMPLES:
        raise ValueError("Expected a known floating-point fixture")
    model, inputs = CASES[name]()
    graph = model.graph
    for spec in (*graph.input, *graph.output, *graph.value_info):
        if spec.type.tensor_type.elem_type == T.FLOAT:
            spec.type.tensor_type.elem_type = T.FLOAT16
    for tensor in graph.initializer:
        if tensor.data_type == T.FLOAT:
            half = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(half, tensor.name))
    feeds = {k: v.astype(np.float16) if v.dtype == np.float32 else v for k, v in inputs.items()}
    onnx.checker.check_model(model, full_check=True)
    return model, feeds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=EXAMPLES)
    p.add_argument("directory", type=Path, help="A new directory for model.onnx and in.npz")
    args = p.parse_args(argv)
    model, feeds = example(args.case)
    args.directory.mkdir(parents=True, exist_ok=False)
    onnx.save(model, args.directory/"model.onnx")
    np.savez(args.directory/"in.npz", **feeds)


if __name__ == "__main__":
    main()
