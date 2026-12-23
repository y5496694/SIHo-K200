"""Offline conformance, specialization, memory and operator-count regressions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator
import torch
import torch.nn.functional as F

from .bench_extensions import attention_block, cases, check, save
from .bench_external import verify
from .contractions import einsum
from .lower import compile_program, plan
from .program import Program
from .session import InferenceSession
from .test_operators import Simulator
from .test_session import TrackedDevice
from .workloads import generator, model, node


def compile_pair(pair, pack=True):
    net, feeds = pair
    return compile_program(net, plan(net), feeds, pack)


def compare(pair, pack=True):
    p = compile_pair(pair, pack)
    results, report = p.run(Simulator(), 2)
    verify(*pair, results, 1e-5)
    return report


class Verification(unittest.TestCase):
    def test_offline_fixtures(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "examples"
            save(folder)
            with self.assertRaises(FileExistsError):
                save(folder)
            for name, (original, feeds) in cases():
                path = folder / name
                self.assertEqual(onnx.load(path/"model.onnx"), original)
                with np.load(path/"in.npz", allow_pickle=False) as data:
                    self.assertEqual(data.files, list(feeds))
                    for key in feeds:
                        np.testing.assert_array_equal(feeds[key], data[key])
                p = compile_pair((original, feeds))
                prep, infer, _ = p.schedule()
                for ref, step in prep+infer:
                    self.assertLessEqual(np.prod(ref.shape)*4, 512<<10)
                    if step.op == "transpose":
                        self.assertLessEqual(len(ref.shape), 4)

    def test_benchmark(self):
        with redirect_stdout(io.StringIO()) as buf:
            check(Simulator(), 2, 1e-5)
        rows = {v["case"]:v for v in map(json.loads, buf.getvalue().splitlines())}
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows["expanded_mqa"]["resident_ops"]["expand"], 2)
        self.assertEqual(rows["shared_mqa"]["rewrites"]["shared_bmm_rhs"], 2)
        self.assertEqual(rows["einsum_mqa"]["rewrites"]["einsum"], 2)
        self.assertEqual(rows["einsum_projection"]["setup_ops"]["pack"], 1)
        self.assertEqual(rows["temporal_patch"]["rewrites"]["temporal_patches"], 1)
        self.assertNotIn("lookup", rows["temporal_patch"]["resident_ops"])
        self.assertEqual(rows["deconv3d"]["setup_ops"]["lookup"], 1)
        self.assertEqual(rows["audio_frames"]["resident_ops"]["lookup"], 3)
        for row in rows.values():
            for k in ("host_to_card_bytes", "peer_bytes", "card_to_host_bytes"):
                self.assertEqual(row["inference"][k], 0)


class Matrix(unittest.TestCase):
    def test_broadcast_suffix(self):
        rand = generator(7)
        for left, right in [((2,3,4), (2,1,1)), ((3,4), (2,1,1)), ((2,1,3), (1,5,1)),
                            ((2,1,4), (3,1)), ((2,1,3), (4,1,5,1))]:
            for transposed in (False, True):
                dims = np.broadcast_shapes(left, right)
                inputs = dict(x=rand(*left,5,6), w=rand(*right,*((7,6) if transposed else (6,7))))
                ops = [node("MatMul", "x wt" if transposed else "x w", "y")]
                if transposed:
                    axes = list(range(len(right))) + [len(right)+1, len(right)]
                    ops.insert(0, node("Transpose", "w", "wt", perm=axes))
                with self.subTest(left=left, right=right, transpose=transposed):
                    r = compare(model(ops, inputs, dict(y=(*dims,5,7))))
                    self.assertEqual(r["rewrites"]["shared_bmm_rhs"], 1)

    @patch("onnx_backend.attention.SCORE_ELEMENTS", 2*3*9*2)
    def test_query_tiles(self):
        for scale in ("Mul", "Div"):
            for mask in (False, True):
                rand = generator(123)
                inputs = dict(q=rand(2,3,7,4), kt=rand(2,1,4,9), v=rand(2,1,9,6),
                              factor=np.abs(rand(7,1))+.25)
                ops = [node("MatMul", "q kt", "dot"), node(scale,"dot factor","s")]
                if mask:
                    inputs["bias"] = rand(1,1,7,9)
                    ops.append(node("Add", "s bias", "masked"))
                ops += [node("Softmax", "masked" if mask else "s", "probs"),
                        node("MatMul", "probs v", "y")]
                with self.subTest(scale=scale, mask=mask):
                    r = compare(model(ops, inputs, dict(y=(2,3,7,6))))
                    self.assertEqual(r["rewrites"]["attention_tiles"], 4)
                    self.assertEqual(r["rewrites"]["scaled_attention_chain"], 1)
                    self.assertNotIn("expand", r["resident_ops"])
                    r = compare(model(ops, inputs, dict(s=(2,3,7,9), y=(2,3,7,6))))
                    self.assertNotIn("attention_chain", r["rewrites"])

    def test_large_scaled_plan(self):
        # A real allocation of the untiled score matrix would need 8 GiB.
        feeds = dict(q=(1,8,16384,64), k=(1,1,16384,64), v=(1,1,16384,64))
        inputs = {name:np.broadcast_to(np.float32(.5), shape) for name,shape in feeds.items()}
        ops = [node("Transpose", "k", "kt", perm=[0,1,3,2]), node("MatMul", "q kt", "dot"),
               node("Div", "dot d", "s"), node("Softmax", "s", "p"), node("MatMul", "p v", "y")]
        p = compile_pair(model(ops, inputs, dict(y=feeds["q"]), dict(d=np.array(8., np.float32))))
        self.assertEqual(p.rewrites["attention_tiles"], 256)
        self.assertTrue(all(np.prod(t.shape) <= 8<<20 for t,s in p.calls.items() if s.op == "div"))

        ops[:2] = [node("Einsum", "q k", "dot", equation="bhqd,bhkd->bhqk")]
        ops[-1] = node("Einsum", "p v", "y", equation="bhqk,bhkv->bhqv")
        p = compile_pair(model(ops, inputs, dict(y=feeds["q"]), dict(d=np.array(8., np.float32))))
        self.assertEqual(p.rewrites["attention_tiles"], 256)
        self.assertEqual(p.rewrites["einsum"], 512)

    @patch("onnx_backend.attention.SCORE_ELEMENTS", 2*3*9*2)
    def test_einsum_tiles(self):
        rand = generator(36)
        for dim in (3, -1, 2):
            for transpose in (True, False):
                inputs = dict(q=rand(2,3,7,4), k=rand(2,1,9,4),
                              v=rand(2,1,*((6,9) if transpose else (9,6))))
                eq = "bhqk,bhvk->bhqv" if transpose else "bhqk,bhkv->bhqv"
                ops = [node("Einsum","q k","dot",equation="...qd, ...kd -> ...qk"),
                       node("Softmax","dot","p",axis=dim), node("Einsum","p v","y",equation=eq)]
                with self.subTest(axis=dim, transpose=transpose):
                    report = compare(model(ops,inputs,dict(y=(2,3,7,6))))
                    self.assertEqual(report["rewrites"].get("attention_tiles", 0), 0 if dim == 2 else 4)

    def test_invalid_fusions(self):
        for name in ("dot", "scaled", "prob", "score"):
            net, data = attention_block()
            net.graph.output.append(helper.make_tensor_value_info(name, 1, [2,8,16,128]))
            self.assertNotIn("attention_chain", compare((net,data))["rewrites"])
        rand = generator(5)
        ops = [node("MatMul", "q kt", "dot"), node("Div", "factor dot", "s"),
               node("Softmax", "s", "p"), node("MatMul", "p v", "y")]
        inputs = dict(q=rand(2,3), kt=rand(3,4), factor=rand(1), v=rand(4,5))
        self.assertNotIn("attention_chain", compare(model(ops, inputs, dict(y=(2,5))))["rewrites"])


class Contractions(unittest.TestCase):
    def test_equations(self):
        rand = generator(225)
        for eq, shapes in [("...mk,...kn->...mn", ((2,1,4,5),(1,3,5,6))),
                           ("...x,xy", ((2,4,3),(3,6))),
                           ("bii->b", ((2,4,4),)), ("iiij->ji", ((2,2,2,4),)),
                           ("abc,bd,ca->ad", ((2,3,4),(3,6),(4,2))),
                           ("abcde->ebdac", ((2,1,3,4,5),)), ("ij,ji->", ((2,3),(3,2))),
                           ("t,b->tb", ((7,),(5,))), ("bcd,cd->b", ((2,3,4),(3,4))),
                           ("i,->i", ((12,),()))]:
            with self.subTest(eq=eq):
                inputs = {f"x{i}":rand(*s) for i,s in enumerate(shapes)}
                shape = np.einsum(eq,*inputs.values()).shape
                r = compare(model([node("Einsum", " ".join(inputs), "y", equation=eq)],
                                  inputs, dict(y=shape)))
                self.assertEqual(r["rewrites"]["einsum"], 1)

    def test_invalid_equations(self):
        p = Program(False)
        rand = generator(226)
        x = p.upload(rand(2,3), False)
        w = p.upload(rand(2,2,2), False)
        for eq, operands in [(b"ii->i",[x]), (b"ij->ik",[x]), (b"ii",[x,x]),
                             (b"ij->ii",[x]), (b"i..j",[x]), (b"ij,ij->ij",[x,x,x]),
                             (b"...i,...i",[x,w]), (b".i,j",[x,x]), (b"ij,ijk->k",[x,w]),
                             (b"ij->ji->ij",[x])]:
            with self.subTest(eq=eq), self.assertRaises(ValueError):
                einsum(p, operands, eq)

    def test_random_contractions(self):
        rand, rng = generator(441), Random(51)
        for _ in range(160):
            dims = {k:rng.randint(1,4) for k in "abcde"}
            labels = [rng.sample(list(dims), rng.randint(1,4)) for _ in range(rng.randint(2,4))]
            arrays = [rand(*(rng.choice([1, dims[c], dims[c]]) for c in term)) for term in labels]
            unique = sorted(set().union(*labels))
            result = rng.sample(unique, rng.randint(0,len(unique)))
            eq = ",".join("".join(t) for t in labels)+"->"+"".join(result)
            with self.subTest(eq=eq, shapes=[x.shape for x in arrays]):
                p = Program(True)
                xs = [p.upload(x, i==1) for i,x in enumerate(arrays)]
                p.outputs["y"] = einsum(p, xs, eq.encode())
                y, _ = p.run(Simulator(), 1)
                expected = np.einsum(eq, *arrays)
                self.assertEqual(y["y"].shape, expected.shape)
                np.testing.assert_allclose(y["y"], expected, atol=2e-5, rtol=2e-5)


class Spatial(unittest.TestCase):
    def test_partial_average(self):
        x = generator(482)(2,3,6,7,8)
        for rank in (3,4,5):
            d = rank - 2
            data = x[(0,)*(5-rank)]
            for opts in (dict(ceil_mode=1), dict(pads=[0]*d+[1]*d),
                         dict(auto_pad="SAME_UPPER"), dict(auto_pad="SAME_LOWER")):
                dims = (3,4,4) if "auto_pad" in opts else (3,3,4)
                n = node("AveragePool", "x", "y", kernel_shape=[3]*d, strides=[2]*d, **opts)
                with self.subTest(rank=rank, attrs=opts):
                    r = compare(model([n], dict(x=data), dict(y=(*data.shape[:2],*dims[-d:]))))
                    self.assertGreater(r["rewrites"]["pool_divisors"], 0)

    def test_video_kernels(self):
        for operation, shape in [("Conv", (2,4,4,5,4)), ("ConvTranspose", (2,4,13,5,4)),
                                 ("MaxPool", (2,2,4,5,4)), ("AveragePool", (2,2,4,5,4))]:
            rand = generator(87)
            opts = dict(kernel_shape=[3,3,3], pads=[1]*6, strides=[2,1,1])
            weights = {}
            if operation.startswith("Conv"):
                channels = (4,2) if operation == "Conv" else (2,4)
                weights.update(w=rand(*channels,3,3,3)/4, b=rand(4))
            ops = [node(operation, "x w b" if weights else "x", "y", **opts)]
            with self.subTest(op=operation), patch("onnx_backend.temporal.WINDOW_ELEMENTS", 1):
                r = compare(model(ops, dict(x=rand(2,2,7,5,4)), dict(y=shape), weights))
                if weights:
                    self.assertEqual(r["rewrites"]["temporal_conv_batches"], shape[2])
                    self.assertEqual(r["setup_ops"]["pack"], 1)

    def test_temporal_group_dilation_and_same(self):
        rand = generator(70)
        x, w, b = rand(2,4,7,6,5), rand(6,2,2,3,3)/8, rand(6)
        for padding in ("SAME_UPPER", "SAME_LOWER", "VALID", "NOTSET"):
            opts = dict(dilations=[2,1,1], strides=[3,2,2], group=2, auto_pad=padding)
            pads = dict(SAME_UPPER=(1,1,0,1,1,1), SAME_LOWER=(1,1,1,0,1,1),
                        VALID=(0,0,0,0,0,0), NOTSET=(0,2,0,1,1,0))[padding]
            if padding == "NOTSET":
                opts["pads"] = [pads[i] for i in (4,2,0,5,3,1)]
            ref = F.conv3d(F.pad(torch.from_numpy(x), pads), torch.from_numpy(w), torch.from_numpy(b),
                           stride=opts["strides"], dilation=opts["dilations"], groups=2)
            with self.subTest(auto_pad=padding):
                net = model([node("Conv","x w b","y",**opts)], dict(x=x), dict(y=ref.shape), dict(w=w,b=b))
                actual, _ = compile_pair(net).run(Simulator(),1)
                np.testing.assert_allclose(actual["y"], ref.numpy(), rtol=1e-5, atol=1e-5)

    def test_deconv_groups(self):
        rand = generator(888)
        x, w = rand(2,4,4,4,4), rand(4,3,3,2,2)/4
        for groups in (1,2):
            opts = dict(strides=[2,2,2], group=groups, pads=[1,0,0]*2, output_padding=[1,0,0])
            ref = F.conv_transpose3d(torch.from_numpy(x), torch.from_numpy(w), stride=2, padding=(1,0,0),
                                     groups=groups, output_padding=(1,0,0))
            pair = model([node("ConvTranspose", "x w", "y", **opts)], dict(x=x), dict(y=ref.shape), dict(w=w))
            actual, _ = compile_pair(pair).run(Simulator(), 1)
            np.testing.assert_allclose(actual["y"], ref.numpy(), rtol=1e-5, atol=1e-5)

    def test_invalid_geometry(self):
        rand = generator(29)
        for opts in [dict(pads=[1,2]), dict(strides=[64,1,1]), dict(dilations=[0,1,1]),
                     dict(pads=[0]*6, auto_pad="SAME_UPPER"), dict(pads=[-1]*6),
                     dict(group=3), dict(kernel_shape=[2,3,3]), dict(auto_pad="ZERO")]:
            with self.subTest(args=opts), self.assertRaises(ValueError):
                compile_pair(model([node("Conv", "x w", "y", **opts)], dict(x=rand(2,2,7,7,7)),
                                   dict(y=(2,2,5,5,5)), dict(w=rand(2,2,3,3,3))))


class Sampling(unittest.TestCase):
    def test_gather(self):
        rand = generator(21)
        for shape in [(4,), (1,4), (4,4,4), (1,4,4,4,4)]:
            for axis, n in enumerate(shape):
                for index in [np.array(0), np.array([-1,0,-n]), np.array([[0,n-1],[0,0]], np.int32)]:
                    with self.subTest(axis=axis, shape=shape, idx=index):
                        pair = model([node("Gather", "x idx", "y", axis=axis-len(shape))],
                                     dict(x=rand(*shape)), dict(y=(*shape[:axis],*index.shape,*shape[axis+1:])),
                                     dict(idx=index))
                        self.assertEqual(compare(pair)["resident_ops"]["lookup"], 1)

    def test_pad(self):
        x = generator(112)(2,3,7,6)
        for mode in ("reflect", "wrap", "edge"):
            pads = np.array([2,1,1,2], np.int64)
            op = helper.make_node("Pad", ["x","pads","","axes"], ["y"], mode=mode)
            pair = model([op], dict(x=x), dict(y=(2,3,10,9)), dict(pads=pads, axes=np.array([-1,2])))
            with self.subTest(mode=mode):
                compare(pair)
            cropped = model([op], dict(x=x), dict(y=(2,3,8,7)),
                            dict(pads=np.array([-1,2,2,-1]), axes=np.array([-1,2])))
            result, _ = compile_pair(cropped).run(Simulator(), 1)
            expected = np.pad(x[:,:,:-1,1:], [(0,0),(0,0),(2,0),(0,2)], mode=mode)
            np.testing.assert_array_equal(result["y"], expected)

    def test_stepped_slice(self):
        x = generator(23)(2,7,8,9)
        weights = dict(starts=np.array([0,1,-1]), ends=np.array([7,8,-(1<<63)]),
                       axes=np.array([1,2,-1]), steps=np.array([2,2,-2]))
        op = node("Slice", "x starts ends axes steps", "y")
        r = compare(model([op], dict(x=x), dict(y=(2,4,4,5)), weights))
        self.assertEqual(r["resident_ops"]["lookup"], 3)

    @patch("onnx_backend.session._open_device", TrackedDevice)
    def test_direct_ids_and_dynamic_steps(self):
        x = generator(23)(2,5,8)
        feeds = dict(x=x, idx=np.array([1,2,4]), steps=np.array([2]), starts=np.array([0]), ends=np.array([8]))
        ops = [node("Gather","x idx","sel",axis=1), node("Slice","sel starts ends axes steps","y")]
        net, _ = model(ops, feeds, dict(y=(2,3,4)), dict(axes=np.array([2])))
        with InferenceSession(net.SerializeToString()) as session:
            def run(hit):
                y, = session.run(None, feeds)
                ref, = ReferenceEvaluator(net).run(None, feeds)
                np.testing.assert_array_equal(y, ref)
                self.assertEqual(session.last_run["cache_hit"], hit)
            run(False)
            feeds["idx"][:] = [3,3,0]
            run(True)
            feeds.update(steps=np.array([-2]), starts=np.array([7]), ends=np.array([-(1<<63)]))
            run(False)
            for invalid in (5, -1, 1<<32):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    session.run(None, dict(feeds, idx=np.array([0,1,invalid])))
            run(True)

    def test_rejections(self):
        x = generator(3)(2,3)
        for op, controls in [(node("Slice","x start end dim step","y"),
                              dict(start=[0], end=[1], dim=[1], step=[0])),
                             (node("Pad","x pads","y",mode="reflect"),dict(pads=[0,3,0,1])),
                             (node("Gather","x idx","y", axis=1),dict(idx=[0,1,-4]))]:
            with self.subTest(op=op.op_type), self.assertRaises(ValueError):
                compile_pair(model([op], dict(x=x), dict(y=x.shape),
                                   {key:np.array(value) for key,value in controls.items()}))


class Numerics(unittest.TestCase):
    def test_activations_and_powers(self):
        rand = generator(19)
        x = rand(2,4,5)
        inputs = dict(x=x, a=np.abs(x)+.25, b=rand(4,1), c=rand(1,5))
        ops = [node("PRelu","x b","p"), node("Mean","p b c","m"), node("Sum","b c x","s"),
               node("Elu","x","e",alpha=1.7), node("Softplus","x","u"), node("Softsign","x","v"),
               node("Mish","x","z"), node("Reciprocal", "a", "r")]
        weights = {}
        for i, power in enumerate((-1., -.5, .5, 2.)):
            weights[f"w{i}"] = np.array(power, np.float32)
            ops.append(node("Pow",f"a w{i}",f"y{i}"))
        compare(model(ops, inputs, {op.output[0]:x.shape for op in ops}, weights))

    def test_reduction_schema(self):
        x = np.abs(generator(711)(2,4,5))+.1
        for op in ("ReduceL1","ReduceL2","ReduceSumSquare","ReduceLogSum","ReduceLogSumExp"):
            for version in (13,18,24):
                with self.subTest(op=op, version=version):
                    dims = [0,-1]
                    if version < 18:
                        weights = {}
                        n = node(op, "x", "y", axes=dims, keepdims=0)
                    else:
                        weights = dict(axes=np.array(dims))
                        n = node(op, "x axes", "y", keepdims=0)
                    compare(model([n],dict(x=x),dict(y=(4,)),weights,version))

    def test_empty_axes(self):
        # In composite reductions noop_with_empty_axes skips the reduction
        # itself. Older reference evaluator versions skip the square/log too.
        x = np.abs(generator(611)(2,3))+.1
        expected = {"ReduceL1":np.abs(x), "ReduceL2":np.abs(x), "ReduceSumSquare":x*x,
                    "ReduceLogSum":np.log(x), "ReduceLogSumExp":x}
        ops = [node(op, "x", op, noop_with_empty_axes=1) for op in expected]
        result, _ = compile_pair(model(ops, dict(x=x), {k:x.shape for k in expected})).run(Simulator(),1)
        for name, ref in expected.items():
            np.testing.assert_allclose(result[name], ref, atol=1e-6, rtol=1e-6)

    def test_stable_tails(self):
        x = np.array([[999.,1000.],[-999.,-1000.]], np.float32)
        z = np.array([[1., np.inf],[-np.inf,-np.inf]], np.float32)
        ops = [node("Softplus","x","sp"), node("Mish","x","m"),
               node("ReduceLogSumExp","x dim","y"), node("ReduceLogSumExp","z dim","unbounded")]
        pair = model(ops, dict(x=x,z=z), dict(sp=x.shape,m=x.shape,y=(2,1),unbounded=(2,1)),
                     dict(dim=np.array([1])))
        with np.errstate(divide="ignore",over="raise",invalid="raise"):
            result, _ = compile_pair(pair).run(Simulator(),1)
        softplus = np.logaddexp(x, 0.)
        np.testing.assert_allclose(result["sp"], softplus)
        np.testing.assert_allclose(result["m"], np.tanh(softplus)*x)
        np.testing.assert_allclose(result["y"], np.logaddexp.reduce(x, axis=1, keepdims=True))
        np.testing.assert_array_equal(result["unbounded"], [[np.inf],[-np.inf]])


if __name__ == "__main__":
    unittest.main()
