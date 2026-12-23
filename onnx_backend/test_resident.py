"""Portable checks of the strict ONNX planner, device lifetime and audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from .example import create
from .resident import plan, run


class Array(np.ndarray):
    def numpy(self):
        self.device_stats["card_to_host_bytes"] += self.nbytes
        return np.asarray(self)


class ReferenceDevice:
    id = 0

    def __init__(self):
        self.stats = dict(host_to_card_bytes=0, card_to_host_bytes=0, calls=0, peer_bytes=0)

    def result(self, array):
        self.stats["calls"] += 1
        x = array.view(Array)
        x.device_stats = self.stats
        return x

    def tensor(self, x):
        self.stats["host_to_card_bytes"] += x.nbytes
        return self.result(x)

    def linear(self, x, w):
        return self.result(x @ w.T)

    def scale(self, x, a):
        return self.result(x*a)

    def add(self, x, y):
        return self.result(x+y)

    def relu(self, x):
        return self.result(np.maximum(x, 0))

    def transpose(self, x, perm):
        return self.result(x.transpose(perm))

    def sync(self):
        pass

    def snapshot(self):
        return self.stats.copy()


class ResidentTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as folder:
            create(Path(folder))
            self.model = onnx.load(Path(folder)/"model.onnx")
            with np.load(Path(folder)/"in.npz", allow_pickle=False) as data:
                self.feeds = {"x": data["x"]}

    def test_example_and_replay(self):
        for transposed in (True, False):
            if not transposed:
                node = self.model.graph.node[0]
                node.ClearField("attribute")
                node.attribute.extend([onnx.helper.make_attribute("alpha", 0.5),
                                       onnx.helper.make_attribute("beta", 0.75)])
            d = ReferenceDevice()
            ys, report = run(d, self.model, plan(self.model), self.feeds, 3, False)
            ref = ReferenceEvaluator(self.model).run(None, self.feeds)[0]
            np.testing.assert_allclose(ys["scores"], ref, atol=1e-5)
            self.assertEqual(report["inference"]["host_to_card_bytes"], 0)
            self.assertEqual(d.stats["card_to_host_bytes"], ref.nbytes)

    def test_unsupported_op_rejected(self):
        self.model.graph.node[1].op_type = "NonZero"
        with self.assertRaisesRegex(ValueError, "NonZero"):
            plan(self.model)

    def test_illegal_readback_rejected(self):
        class BadDevice(ReferenceDevice):
            def relu(self, x):
                x.numpy()
                return super().relu(x)
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            run(BadDevice(), self.model, plan(self.model), self.feeds, 1, False)
