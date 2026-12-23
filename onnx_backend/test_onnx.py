"""Portable CPU checks of conversion, validation and named NPZ I/O."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import helper, TensorProto

from .__main__ import main, validate
from .example import create


class OnnxTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_cpu(self):
        with redirect_stdout(io.StringIO()) as out:
            main(["--model", str(self.root/"model.onnx"), "--inputs", str(self.root/"in.npz"),
                  "--output", str(self.root/"out.npz"), "--device", "cpu", "--threads", "1",
                  "--repeat", "2", "--verify"])
        return json.loads(out.getvalue())

    def test_dense_reference(self):
        create(self.root)
        report = self.run_cpu()
        self.assertIsNone(report["k200"])
        self.assertEqual(report["outputs"], {"scores": [320, 512]})
        self.assertLess(report["max_abs_error"]["scores"], 1e-4)

    def test_split_output_order(self):
        def value(key, width):
            return helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", width])
        graph = helper.make_graph(
            [helper.make_node("Add", ["x", "y"], ["sum"]),
             helper.make_node("Split", ["sum"], ["file", "second"], axis=1)],
            "multi", [value("x", 4), value("y", 4)],
            [value("second", 2), value("x", 4), value("file", 2)],
        )
        network = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.save(network, self.root/"model.onnx")
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        np.savez(self.root/"in.npz", y=a+1, x=a)
        self.run_cpu()
        with np.load(self.root/"out.npz", allow_pickle=False) as out:
            self.assertEqual(out.files, ["second", "x", "file"])
            np.testing.assert_array_equal(out["second"], (2*a+1)[:, 2:])
            np.testing.assert_array_equal(out["file"], (2*a+1)[:, :2])
            np.testing.assert_array_equal(out["x"], a)

    def test_invalid_names_types_and_shapes(self):
        specs = [dict(name="x", shape=["batch", 4], dtype="float32")]
        a = np.ones((3, 4), dtype=np.float32)
        for bad in ({"z": a}, {"x": a.T}, {"x": a.astype("int32")}, {"x": a[:1]}):
            with self.assertRaises(ValueError):
                validate(bad, specs, {"batch": 3})


if __name__ == "__main__":
    unittest.main()
