"""Session lifecycle and numerical tests using only a portable test double."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from . import bench_session
from .bench_bn import conv_bn
from .fp16_examples import example
from .promotion import promote_feeds, promote_model
from .session import InferenceSession
from .test_operators import Array, Simulator
from .workloads import CASES, cached, decoder, encoder, generator, model, node


class Buffer(Array):
    def numpy(self):
        return super().numpy().copy()


class TrackedDevice(Simulator):
    """Emulate separate storage and count live buffers, including prepared weights."""
    def __init__(self, index):
        super().__init__()
        self.id = index
        self.stats.update(live_bytes=0, reserved_bytes=0, device_failed=False)
        self.ops = Counter()
        self.closed = False
        self.trims = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        self.at_close = self.stats["live_bytes"]

    def trim(self):
        self.trims += 1
        self.stats["reserved_bytes"] = self.stats["live_bytes"]

    @staticmethod
    def _release(stats, size):
        stats["live_bytes"] -= size

    def result(self, x, dtype=np.float32):
        out = np.array(x, dtype=dtype, copy=True).view(Buffer)
        out.stats = self.stats
        self.stats["live_bytes"] += out.nbytes
        self.stats["reserved_bytes"] = max(self.stats["live_bytes"], self.stats["reserved_bytes"])
        weakref.finalize(out, self._release, self.stats, out.nbytes)
        return out

    def tensor(self, x):
        return super().tensor(x.astype(np.float32) if x.dtype == np.bool_ else x)

    def __getattr__(self, name):
        fn = super().__getattr__(name)
        def counted(*args):
            self.ops[name] += 1
            return fn(*args)
        return counted


def compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5, equal_nan=False)


class Interface(unittest.TestCase):
    def test_metadata_and_no_unprotected_driver(self):
        net, feeds = encoder()
        with patch.dict(os.environ, {"K200_GUARDED": "0"}):
            with InferenceSession(net.SerializeToString()) as runner:
                inputs = runner.get_inputs()
                self.assertEqual([(v.name, v.type) for v in inputs], [("x", "tensor(float)"), ("mask", "tensor(float)")])
                inputs[0].shape[0] = 999
                self.assertEqual(runner.get_inputs()[0].shape, ["B", "T", 128])
                self.assertEqual(runner.get_outputs()[0].name, "y")
                self.assertIsNone(runner.clear_cache())
                with self.assertRaisesRegex(RuntimeError, "./run"):
                    runner.run(None, feeds)

    def test_invalid_models_and_options(self):
        net, _ = decoder()
        data = net.SerializeToString()
        for kwargs in (dict(device=-1), dict(device=True), dict(device=2), dict(pack=1),
                       dict(fold_bn="yes"), dict(promote=0), dict(sess_options=object()),
                       dict(providers=["CPUExecutionProvider"]), dict(provider_options=[{}])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                InferenceSession(data, **kwargs)
        for bad in (net, b"bad ONNX", b"", bytearray(data)):
            with self.subTest(kind=type(bad)), self.assertRaises(ValueError):
                InferenceSession(bad)
        half, _ = example("decoder")
        with self.assertRaisesRegex(ValueError, "FP32 output"):
            InferenceSession(half.SerializeToString())
        unsupported, _ = model([node("Floor","x","y")], {"x":np.ones(2,np.float32)}, {"y":(2,)})
        with self.assertRaisesRegex(ValueError, "Unsupported ONNX operator"):
            InferenceSession(unsupported.SerializeToString())


class Reuse(unittest.TestCase):
    def setUp(self):
        self.devices = []
        def allocate(index):
            d = TrackedDevice(index)
            self.devices.append(d)
            return d
        factory = patch("onnx_backend.session._open_device", side_effect=allocate)
        factory.start()
        self.addCleanup(factory.stop)

    @property
    def d(self):
        return self.devices[-1]

    def test_path_bytes_and_release(self):
        net, feeds = decoder()
        expected = ReferenceEvaluator(net).run(None, feeds)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"net.onnx"
            onnx.save_model(net, path, save_as_external_data=True, all_tensors_to_one_file=True,
                            location="data.bin", size_threshold=0)
            with self.assertRaisesRegex(ValueError, "External tensor"):
                InferenceSession(path.read_bytes())
            for source in (path, str(path)):
                with InferenceSession(source, device=1, pack=True) as runner:
                    self.assertEqual(runner.get_inputs()[0].type, "tensor(int64)")
                    compare(runner.run(None, feeds), expected)
                    self.assertEqual(self.d.id, 1)
                    self.assertGreater(self.d.stats["live_bytes"], 0)
                    self.assertEqual(runner.clear_cache()["live_bytes"], 0)
                    compare(runner.run([], feeds), expected)
                    self.assertEqual(runner.last_run["preparations"], 2)
                runner.close()
                self.assertTrue(self.d.closed)
                self.assertEqual(self.d.at_close, 0)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    runner.run(None, feeds)

    def test_input_replacement_and_output_order(self):
        net, feeds = decoder()
        oracle = ReferenceEvaluator(net)
        with InferenceSession(net.SerializeToString(), pack=True) as runner:
            first = runner.run(None, feeds)
            compare(first, oracle.run(None, feeds))
            self.assertEqual(runner.last_run["input_ops"], {"token_ids":2})
            packed = self.d.ops["pack"]
            self.assertGreater(packed, 0)
            for key in ("pos", "ids"):
                feeds[key] += 1
                feeds[key] %= (256 if key=="ids" else 32)
                expected = oracle.run(None, feeds)
                actual = runner.run(["pv", "y", "pv"], feeds)
                compare(actual, [expected[2], expected[0], expected[2]])
                self.assertFalse(np.shares_memory(actual[0],actual[2]))
                self.assertFalse(np.array_equal(actual[1],first[0]))
                record = runner.last_run
                self.assertTrue(record["cache_hit"])
                self.assertFalse(any(record["setup"].values()))
                self.assertEqual(self.d.ops["pack"], packed)
                self.assertEqual(record["inputs"]["host_to_card_bytes"], 208)
                self.assertEqual(record["readback"]["card_to_host_bytes"], sum(x.nbytes for x in actual))
                self.assertEqual(record["inference"]["host_to_card_bytes"], 0)
                self.assertEqual(record["inference"]["card_to_host_bytes"], 0)
            compare(runner.run(("pk",), feeds), [expected[1]])
            self.assertEqual(runner.last_run["readback"]["card_to_host_bytes"],expected[1].nbytes)

    def test_invalid_calls_do_not_evict(self):
        net, feeds = decoder()
        errors = []
        with InferenceSession(net.SerializeToString(), pack=True) as runner:
            expected = runner.run(None, feeds)
            before = self.d.snapshot()
            for name, value in (("ids", -1), ("ids", 256), ("ids", 2**32+1), ("pos", 32)):
                wrong = feeds[name].copy()
                wrong[0,0] = value
                try:
                    runner.run(None, dict(feeds, **{name:wrong}))
                except ValueError as exc:
                    self.assertIn("Gather", str(exc))
                    errors.append(exc)
                else:
                    self.fail(f"Invalid {name} index accepted")
            for bad in ({},dict(feeds,extra=feeds["pos"]),dict(feeds,ids=feeds["ids"].astype(np.int32)),
                        dict(feeds,pos=[0]),dict(feeds,pos=feeds["pos"][:,:-1]),None):
                with self.assertRaises(ValueError):
                    runner.run(None,bad)
            for names in (["missing"],["y",0],"pk",True):
                with self.assertRaises(ValueError):
                    runner.run(names,feeds)
            with self.assertRaises(ValueError):
                runner.run(None,feeds,run_options=object())
            self.assertEqual(self.d.snapshot(),before)
            self.assertIsNone(runner.last_run)
            compare(runner.run(None, feeds),expected)
            self.assertTrue(runner.last_run["cache_hit"])
        # Saved validation tracebacks may refer to the prepared plan.
        self.assertEqual(self.d.at_close, 0)
        errors.clear()

    def test_independent_aliased_id_views(self):
        rand = generator(44)
        ids = np.array([[2,3,0]],np.int64)
        ops = [node("Identity","a","same"),node("Reshape","same shape","i"),
               node("Reshape","b shape","j"),node("Gather","wide i","x"),
               node("Gather","short i","y"),node("Gather","wide j","z")]
        net, feeds = model(ops, {"a":ids,"b":ids}, {k:(3,4) for k in "xyz"},
            {"wide":rand(9,4),"short":rand(5,4),"shape":np.array([3],np.int64)})
        with InferenceSession(net.SerializeToString()) as runner:
            oracle = ReferenceEvaluator(net)
            compare(runner.run(None, feeds),oracle.run(None,feeds))
            feeds["b"] = np.array([[4,8,2]],np.int64)
            compare(runner.run(None, feeds),oracle.run(None,feeds))
            self.assertTrue(runner.last_run["cache_hit"])
            self.assertEqual(runner.last_run["input_ops"], {"token_ids":2})
            with self.assertRaisesRegex(ValueError,"Gather"):
                runner.run(None,dict(feeds,a=feeds["b"]))

    def test_data_dependent_setup_mask(self):
        net, feeds = cached(True)
        oracle = ReferenceEvaluator(net)
        with InferenceSession(net.SerializeToString()) as runner:
            self.assertEqual(runner.get_inputs()[3].type,"tensor(bool)")
            for i in range(4):
                feeds["mask"][:, :, 1, :] = i % 2 == 1
                out = runner.run(None, feeds)
                compare(out, oracle.run(None,feeds))
                self.assertEqual(bool(out[0][:,:,1].any()),bool(i%2))
                self.assertEqual(self.d.ops["mask_bias"],i+1)
                self.assertEqual(runner.last_run["preparations"],1)

    def test_runtime_control_is_also_an_id(self):
        # One input participates both in lookup and in shape lowering.
        x = np.arange(-3,3,dtype=np.float32)
        ops = [node("Identity","dims","sizes"),node("Reshape","x sizes","layout"),
               node("Relu","layout","y"),node("Gather","table dims","z")]
        net, feeds = model(ops, {"x":x,"dims":np.array([3,2],np.int64)},
                           {"y":("M","N"),"z":(2,4)}, {"table":generator(3)(9,4)})
        with InferenceSession(net.SerializeToString()) as runner:
            oracle = ReferenceEvaluator(net)
            compare(runner.run(None,feeds),oracle.run(None,feeds))
            self.assertEqual(runner.last_run["controls"],["dims"])
            feeds["dims"][:] = [3,3]
            with self.assertRaisesRegex(ValueError,"Reshape"):
                runner.run(None,feeds)
            self.assertEqual(self.d.trims,0)
            feeds["dims"][:] = [3,2]
            compare(runner.run(None,feeds),oracle.run(None,feeds))
            self.assertTrue(runner.last_run["cache_hit"])
            feeds["dims"][:] = [2,3]
            compare(runner.run(None,feeds),oracle.run(None,feeds))
            self.assertEqual((self.d.trims,runner.last_run["preparations"]),(1,2))

    def test_integer_shape_gather_and_slice(self):
        x = np.arange(8,dtype=np.float32)
        ops = [node("Gather","bounds index","begin"),node("Slice","x begin end","z"),
               node("Relu","z","y")]
        net,feeds = model(ops,{"x":x,"index":np.array([0]),"end":np.array([4])},
                          {"y":("N",)},{"bounds":np.array([0,2],np.int64)})
        with InferenceSession(net.SerializeToString()) as runner:
            compare(runner.run(None,feeds),[x[:4]])
            feeds["index"][0] = 1
            feeds["end"][0] = 6
            compare(runner.run(None,feeds),[x[2:6]])
            self.assertEqual(runner.last_run["controls"],["end","index"])
            self.assertEqual(runner.last_run["preparations"],2)

    def test_dynamic_symbol_replacement(self):
        net, feeds = encoder(1,7)
        with InferenceSession(net.SerializeToString(), pack=True) as runner:
            first = runner.run(None, feeds)
            model2, data2 = encoder(2,9)
            with self.assertRaisesRegex(ValueError,"mask"):
                runner.run(None,dict(feeds,mask=data2["mask"]))
            compare(runner.run(None,feeds),first)
            self.assertTrue(runner.last_run["cache_hit"])
            compare(runner.run(None,data2),ReferenceEvaluator(model2).run(None,data2))
            self.assertEqual(self.d.trims,1)
            self.assertEqual(runner.last_run["preparations"],2)
            self.assertFalse(runner.last_run["cache_hit"])

    def test_fold_and_dynamic_weights(self):
        for dynamic in (None,"w","gain","var"):
            net,feeds = conv_bn(dynamic=dynamic, size=7)
            with InferenceSession(net.SerializeToString(), pack=True, fold_bn=True) as runner:
                oracle = ReferenceEvaluator(net)
                compare(runner.run(None,feeds),oracle.run(None,feeds))
                first = self.d.ops["pack"]
                feeds[dynamic or "x"] *= .75
                compare(runner.run(None,feeds),oracle.run(None,feeds))
                self.assertEqual(first,self.d.ops["pack"])
                self.assertEqual(bool(first),dynamic!="w")
                self.assertEqual("conv_batchnorm" in runner.last_run["rewrites"],dynamic is None)

    def test_strict_half_and_promotion(self):
        for promote in (False,True):
            source,feeds = example("encoder") if promote else CASES["math"]()
            with InferenceSession(source.SerializeToString(), promote=promote, pack=True) as runner:
                self.assertEqual(runner.get_inputs()[0].type,"tensor(float16)")
                self.assertEqual(runner.get_outputs()[0].type,"tensor(float)")
                net,info = promote_model(source) if promote else (source,None)
                for j in range(2):
                    feeds[next(iter(feeds))] *= .75
                    execution = promote_feeds(feeds,info["source_inputs"],{}) if promote else feeds
                    out = runner.run(None,feeds)
                    compare(out,ReferenceEvaluator(net).run(None,execution))
                    self.assertEqual(runner.last_run["cache_hit"],bool(j))
                    self.assertEqual(runner.last_run["inputs"]["host_to_card_bytes"],
                                     sum(x.nbytes for x in execution.values()))
                with self.assertRaises(ValueError):
                    runner.run(None,{k:v.astype(np.float32) for k,v in feeds.items()})

    def test_temporary_host_arrays_and_serialization(self):
        x = generator(21)(4,8)
        w = generator(22)(8,12)
        net,_ = model([node("MatMul","x w","y")],{"x":x},{"y":(4,12)},{"w":w})
        with InferenceSession(net.SerializeToString(), pack=True) as runner:
            tmp = x.copy()
            watch = weakref.ref(tmp)
            out = runner.run(None,{"x":tmp})
            del tmp
            # The first request's feeds should be released without cyclic GC.
            self.assertIsNone(watch())
            compare(out,[x@w])
            def call(i):
                v = x * (i+1)
                compare(runner.run(None,{"x":v}),[v@w])
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(call,range(12)))
            self.assertEqual(self.d.ops["pack"],1)
            self.assertEqual(len(self.devices),1)
        self.assertEqual(self.d.at_close,0)

    def test_transfer_and_execution_failures_close_session(self):
        net,feeds = encoder()
        for key in ("host_to_card_bytes","card_to_host_bytes","peer_bytes",None):
            with InferenceSession(net.SerializeToString()) as runner:
                runner.run(None,feeds)
                op = self.d.linear
                def faulty(*args):
                    if not key:
                        raise RuntimeError("mock device failure")
                    self.d.stats[key] += 1
                    return op(*args)
                self.d.linear = faulty
                with self.assertRaises(RuntimeError):
                    runner.run(None,feeds)
                self.assertTrue(self.d.closed)
                self.assertEqual(self.d.at_close, 0)
                self.assertIsNone(runner.last_run)
                with self.assertRaisesRegex(RuntimeError,"closed"):
                    runner.run(None,feeds)

    def test_failed_setup_and_readback_release_before_close(self):
        net, feeds = encoder()
        upload = TrackedDevice.tensor

        def track_upload(device, x):
            uploads.append(weakref.ref(x))
            return upload(device, x)

        def faulty(*args):
            raise RuntimeError("mock device failure")

        for owner, method in ((TrackedDevice, "pack"), (Buffer, "numpy")):
            uploads = []
            with (self.subTest(method=method), patch.object(TrackedDevice, "tensor", track_upload),
                  patch.object(owner, method, faulty, create=True)):
                with InferenceSession(net.SerializeToString(), pack=True) as runner:
                    try:
                        runner.run(None, feeds)
                    except RuntimeError as exc:
                        # A caller may keep the original traceback for diagnostics.
                        self.assertEqual(str(exc), "mock device failure")
                        self.assertIsNotNone(exc.__traceback__)
                        self.assertTrue(self.d.closed)
                        self.assertEqual(self.d.at_close, 0)
                        self.assertEqual(self.d.stats["live_bytes"], 0)
                        if method == "pack":
                            self.assertTrue(uploads)
                            self.assertTrue(all(ref() is None for ref in uploads))
                    else:
                        self.fail(f"{method} failure did not propagate")

    def test_ownership_and_caller_memory(self):
        x = generator(4)(3,5)
        net,feeds = model([node("Add","x bias","sum")],{"x":x},
                          {"x":x.shape,"sum":x.shape,"bias":(5,)},{"bias":x[0].copy()})
        with InferenceSession(net.SerializeToString()) as runner:
            out = runner.run(None,feeds)
            compare(out,[x,x+x[0],x[0]])
            for f in (copy.copy,copy.deepcopy,pickle.dumps):
                with self.assertRaises(TypeError):
                    f(runner)
            with patch("onnx_backend.session.os.getpid",return_value=-1):
                with self.assertRaisesRegex(RuntimeError,"fork"):
                    runner.run(None,feeds)
            # Mutating a previous answer cannot modify the input or the
            # resident initializer, including graph outputs that alias them.
            for value in out:
                value.fill(42)
            compare(runner.run(None,feeds),[x,x+x[0],x[0]])

    def test_kernel_free_graph_rejected(self):
        net,feeds = model([node("Identity","x","y")],{"x":np.ones(3,np.float32)},{"y":(3,)})
        with InferenceSession(net.SerializeToString()) as runner:
            with self.assertRaisesRegex(ValueError,"kernel"):
                runner.run(None,feeds)
        self.assertFalse(self.devices)

    def test_benchmark_protocol(self):
        for name in bench_session.FIXTURES:
            for promote in (False, True):
                with self.subTest(name=name,promote=promote):
                    report = bench_session.measure(name,device=0,repeat=2,pack=True,fold_bn=True,promote=promote)
                    self.assertEqual(report["preparations"],1)
                    self.assertTrue(report["released"])
                    self.assertEqual(report["saved_upload_bytes"]>0,name!="boolean")
