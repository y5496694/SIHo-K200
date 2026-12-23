"""Create a deterministic ONNX Gemm/Relu example for a local smoke test."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def create(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / "model.onnx"
    inputs = directory / "in.npz"
    if model.exists() or inputs.exists():
        raise FileExistsError(f"Use a new example directory ({directory})")
    rng = np.random.default_rng(42)
    n = 512
    weights = rng.standard_normal((n, n), dtype=np.float32) / np.float32(n**0.5)
    bias = rng.standard_normal((n,), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w", "b"], ["z"], transB=1),
         helper.make_node("Relu", ["z"], ["scores"])],
        "dense_relu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", n])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", n])],
        [numpy_helper.from_array(weights, "w"), numpy_helper.from_array(bias, "b")],
    )
    network = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(network)
    with model.open("xb") as f:
        onnx.save(network, f)
    with inputs.open("xb") as f:
        np.savez(f, x=rng.standard_normal((320, n), dtype=np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
