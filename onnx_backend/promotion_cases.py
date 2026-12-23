"""Portable tests registered by test_operators, without loading a device runtime."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from .__main__ import signature, write_outputs
from .fp16_examples import EXAMPLES, example
from .lower import compile_program, plan
from .promotion import promote_feeds, promote_model
from .resident import main, run_program
from .workloads import CASES, model, node


def lowered(original, feeds, pack=False):
    source = signature(original.graph)
    promoted, info = promote_model(original)
    values = promote_feeds(feeds, source["inputs"], {})
    steps = plan(promoted)
    program = compile_program(promoted, steps, values, pack)
    return promoted, info, values, program, steps


def half_output(ops, feeds, shape, weights=None):
    net, _ = model(ops, feeds, {"y":shape}, weights)
    net.graph.output[0].type.tensor_type.elem_type = T.FLOAT16
    return net


def rounded_reference(case):
    # Independent FP32 oracle. Start from the original FP32 fixture and round
    # only stored model data, never intermediate values, through binary16.
    original, data = CASES[case]()
    def rounded(x):
        return x.astype(np.float16).astype(np.float32) if x.dtype == np.float32 else x
    for w in original.graph.initializer:
        w.CopyFrom(numpy_helper.from_array(rounded(numpy_helper.to_array(w)), w.name))
    return ReferenceEvaluator(original).run(None, {k:rounded(v) for k,v in data.items()})


class Promotion(unittest.TestCase):
    def evaluate(self, original, feeds, pack=False):
        from .test_operators import Simulator
        net, info, values, program, steps = lowered(original, feeds, pack)
        actual, report = run_program(Simulator(), program, steps, 2)
        expected = ReferenceEvaluator(net).run(None, values)
        for (name, y), ref in zip(actual.items(), expected, strict=True):
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(ref.dtype, np.float32)
            np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5, equal_nan=False, err_msg=name)
        for field in ("host_to_card_bytes", "card_to_host_bytes", "peer_bytes"):
            self.assertEqual(report["inference"][field], 0)
        self.assertGreater(report["inference"]["calls"], 0)
        self.assertEqual(report["k200"]["card_to_host_bytes"], sum(v.nbytes for v in actual.values()))
        return actual, info, values

    def test_examples(self):
        for name in EXAMPLES:
            original, feeds = example(name)
            raw = original.SerializeToString()
            oracle = rounded_reference(name)
            with self.assertRaisesRegex(ValueError, "FP32 output"):
                plan(original)
            for pack in (False, True):
                with self.subTest(name=name, pack=pack):
                    got, info, values = self.evaluate(original, feeds, pack)
                    self.assertEqual(original.SerializeToString(), raw)
                    self.assertEqual(info["reference"], "promoted_fp32")
                    for k, v in feeds.items():
                        if v.dtype == np.float16:
                            self.assertEqual(values[k].dtype, np.float32)
                            np.testing.assert_array_equal(values[k], v.astype(np.float32))
                        else:
                            self.assertIs(values[k], v)
                    for actual, expected in zip(got.values(), oracle, strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)

    def test_literals_and_intermediate_type(self):
        x = np.array([[2048, -2, 1, 0], [7, -5, 4, 8]], np.float16)
        # Both raw_data and int32_data encodings of half literals.
        offset = helper.make_tensor("typed", T.FLOAT16, [], [1.0])
        fill = helper.make_tensor("fill", T.FLOAT16, [1], [0.5])
        ops = [node("Constant", "", "b", value=offset), node("Add", "x b", "z"),
               node("Shape", "x", "dims"), node("ConstantOfShape", "dims", "v", value=fill),
               node("Add", "z v", "sum"), node("Clip", "sum low", "y")]
        original = half_output(ops, {"x":x}, x.shape, {"low":np.asarray(-0.25,np.float16)})
        original.graph.value_info.append(helper.make_tensor_value_info("z", T.FLOAT16, x.shape))
        out, info, _ = self.evaluate(original, {"x":x})
        self.assertEqual(info["widened_constants"], 2)
        self.assertEqual(info["widened_initializers"], 1)
        np.testing.assert_array_equal(out["y"], np.maximum(x.astype(np.float32)+1.5, -0.25))
        # Explicitly check absence of intermediate half rounding.
        self.assertEqual(out["y"][0,0], 2049.5)

    def test_exact_storage_and_integer_controls(self):
        raw = np.array([0, 0x8000, 1, 0x7bff, 0xfc00], dtype=np.uint16).view(np.float16)
        inputs = {"x":np.ones((2,5), np.float16)}
        ops = [node("Constant", "", "axes", value=helper.make_tensor("axis", T.INT64, [1], [-1])),
               node("Add", "x w", "z"), node("ReduceSum", "z axes", "y", keepdims=1)]
        original = half_output(ops, inputs, (2,1), {"w":raw})
        net, _, _, _, _ = lowered(original, inputs)
        w = net.graph.initializer[0]
        self.assertEqual(w.data_type, T.FLOAT)
        self.assertEqual(w.raw_data, raw.astype("<f4").tobytes())
        axis = net.graph.node[0].attribute[0].t
        self.assertEqual(axis.data_type, T.INT64)
        np.testing.assert_array_equal(numpy_helper.to_array(axis), [-1])

    def test_oversized_declaration_and_unsupported_types(self):
        original, _ = example("vision")
        original.graph.initializer[0].dims[:] = [1 << 29]
        with self.assertRaisesRegex(ValueError, "protobuf limit"):
            promote_model(original)
        original.graph.initializer[0].dims[:] = [(1 << 28)+1]
        with self.assertRaisesRegex(ValueError, "1 GiB"):
            promote_model(original)
        # A zero-stride view checks the limit without allocating 1 GiB.
        x = np.broadcast_to(np.float16(0), ((1 << 28)+1,))
        with self.assertRaisesRegex(ValueError, "1 GiB"):
            promote_feeds({"x":x}, [{"name":"x", "dtype":"float16", "shape":[None]}], {})
        net, _ = example("encoder")
        net.graph.input[0].type.tensor_type.elem_type = T.BFLOAT16
        with self.assertRaises(ValueError):
            promote_model(net)

    def test_mixed_inputs_explicit_widening(self):
        feeds = {"half":np.asarray([[1,-1]], np.float16), "full":np.asarray([[.125,1]], np.float32)}
        ops = [node("Cast","half","x",to=T.FLOAT), node("Add","x full","y")]
        original, _ = model(ops, feeds, {"y":(1,2)})
        result, info, mapped = self.evaluate(original, feeds)
        np.testing.assert_array_equal(result["y"], [[1.125,0]])
        self.assertEqual(info["widened_inputs"], ["half"])
        self.assertIs(mapped["full"], feeds["full"])
        for bad in (dict(feeds, half=feeds["half"].astype(np.float32)),
                    dict(feeds, full=feeds["full"].astype(np.float16)), {"half":feeds["half"]}):
            with self.assertRaises(ValueError):
                lowered(original, bad)
        # The original explicit-Cast model still compiles without promotion.
        compile_program(original, plan(original), feeds, False)

    def test_invalid_source_never_repaired(self):
        x = np.ones((2,4), np.float16)
        for name, ops, params in [
                ("mixed", [node("Add", "x r", "y")], {"r":np.ones_like(x,dtype=np.float32)}),
                ("half axis", [node("ReduceSum", "x r", "y")], {"r":np.array([1],np.float16)}),
                ("narrow axis", [node("ReduceSum", "x r", "y")], {"r":np.array([1],np.int32)}),
                ("bounds", [node("Softmax", "x", "y", axis=2)], {}),
                ("float dimensions", [node("Reshape", "x r", "y")], {"r":np.array([2,4],np.float16)})]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                lowered(half_output(ops, {"x":x}, x.shape, params), {"x":x})
        bad = half_output([node("Add", "x b", "y")], {"x":x}, x.shape, {"b":x})
        bad.graph.input.append(helper.make_tensor_value_info("b", T.FLOAT, x.shape))
        with self.assertRaises(ValueError):
            lowered(bad, {"x":x})

    def test_cast_boundaries(self):
        x = np.ones((2,4), np.float32)
        for dtype in (np.float32, np.int64, np.float16):
            feeds = {"x":x.astype(dtype)}
            net = half_output([node("Cast", "x", "t", to=T.FLOAT16),node("Relu","t","y")],
                              feeds, x.shape)
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "Cast to FLOAT16"):
                lowered(net, feeds)
        for dtype, target in ((np.float16, T.INT64),(np.float16, T.INT32),(np.int64, T.INT32),
                              (np.float16,T.BOOL)):
            ops = [node("Cast","x","r",to=target), node("Cast","r","y",to=T.FLOAT)]
            net, feeds = model(ops, {"x":x.astype(dtype)}, {"y":x.shape})
            with self.subTest(dtype=dtype, target=target), self.assertRaisesRegex(ValueError, "Cast"):
                lowered(net, feeds)
        net, feeds = model([node("Cast","ids","y",to=T.FLOAT)], {"ids":x.astype(np.int64)}, {"y":x.shape})
        with self.assertRaisesRegex(ValueError,"shape dimension"):
            lowered(net, feeds)

    def test_indices_masks_and_dynamic_shapes(self):
        for name, key, dtype in (("decoder","ids",np.int32), ("decoder","pos",np.float16),
                                 ("boolean","mask",np.float16), ("cached","mask",np.bool_)):
            net, feeds = example(name)
            feeds[key] = feeds[key].astype(dtype)
            with self.subTest(name=name,key=key), self.assertRaisesRegex(ValueError,"expected numeric"):
                lowered(net, feeds)
        net, feeds = example("encoder")
        feeds["mask"] = feeds["mask"][:,:,:1,:]
        with self.assertRaisesRegex(ValueError,"expected"):
            lowered(net, feeds)

    def test_cli_inspection_and_external_weights(self):
        net, feeds = example("vision")
        with TemporaryDirectory() as folder:
            path = Path(folder)
            onnx.save_model(net, path/"model.onnx", save_as_external_data=True,
                            all_tensors_to_one_file=True, location="weights.bin", size_threshold=0)
            np.savez(path/"in.npz", **feeds)
            saved = [(file,file.read_bytes()) for file in path.iterdir()]
            options = ["--model",str(path/"model.onnx"),"--inspect"]
            with self.assertRaisesRegex(ValueError, "load external data"):
                promote_model(onnx.load(path/"model.onnx", load_external_data=False))
            with self.assertRaisesRegex(ValueError,"FP32 output"):
                main(options)
            for specialize in (False, True):
                args = options+["--promote"]
                if specialize:
                    args.extend(["--inputs",str(path/"in.npz"),"--pack"])
                with redirect_stdout(StringIO()) as out:
                    main(args)
                result = json.loads(out.getvalue())
                self.assertEqual(result["inputs"][0]["dtype"],"float16")
                self.assertTrue(all(x["dtype"]=="float32" for x in result["outputs"]))
                self.assertEqual(result["promotion"]["execution_inputs"][0]["dtype"],"float32")
                self.assertEqual(result["promotion"]["execution_outputs"],result["outputs"])
                self.assertEqual(result["promotion"]["widened_initializers"],6)
                self.assertEqual("resident_ops" in result,specialize)
                if specialize:
                    self.assertEqual(result["output_shapes"],{"y":[2,16],"avg":[2,16,4,4]})
            for file, contents in saved:
                self.assertEqual(file.read_bytes(), contents)
            values, _, _ = self.evaluate(onnx.load(path/"model.onnx"), feeds)
            write_outputs(path/"out.npz", values)
            with np.load(path/"out.npz", allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {"avg","y"})
                for key in archive.files:
                    self.assertEqual(archive[key].dtype, np.float32)
                    np.testing.assert_array_equal(archive[key],values[key])

    def test_default_cli_preserves_original_contract(self):
        net, inputs = CASES["math"]()
        with TemporaryDirectory() as folder:
            path = Path(folder)
            onnx.save(net, path/"model.onnx")
            np.savez(path/"in.npz", **inputs)
            args = ["--model",str(path/"model.onnx"),"--inputs",str(path/"in.npz"),"--inspect"]
            with redirect_stdout(StringIO()) as out:
                main(args)
            result = json.loads(out.getvalue())
            self.assertNotIn("promotion",result)
            self.assertEqual(result["inputs"][0]["dtype"],"float16")
            self.assertEqual(result["outputs"][0]["dtype"],"float32")
            np.savez(path/"in.npz", half=inputs["half"].astype(np.float32))
            with self.assertRaisesRegex(ValueError,"expected numeric float16"):
                main([*args,"--promote"])
