"""Exercise the ONNX device program with an independent portable arithmetic double."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.reference import ReferenceEvaluator
import torch
import torch.nn.functional as F

from .lower import plan, compile_program
from .bench_bn import conv_bn
from .promotion_cases import Promotion as Promotion
from .resident import main, run
from .workloads import CASES, check, encoder, generator, model, node


class Array(np.ndarray):
    def __array_finalize__(self, parent):
        self.stats = getattr(parent, "stats", None)

    def numpy(self):
        self.stats["card_to_host_bytes"] += self.nbytes
        return np.asarray(self)


def tensor(x):
    return torch.from_numpy(np.array(x, copy=True))


def masked(x):
    return np.nan_to_num(tensor(x).softmax(-1).numpy(), nan=0.0)


class Simulator:
    id = 0
    OPS = dict(
        full=lambda shape, value:np.full(shape,value,np.float32),
        add=np.add, mul=np.multiply, sub=np.subtract, div=np.divide, sigmoid=lambda x:1/(1+np.exp(-x)),
        relu=lambda x:np.maximum(x,0), silu=lambda x:x/(1+np.exp(-x)), scale=lambda x,a,b=0:x*a+b,
        softmax=masked, masked_softmax=masked, rsqrt=lambda x:1/np.sqrt(x), clip=np.clip,
        gelu_tanh=lambda x:F.gelu(tensor(x),approximate="tanh").numpy(), erf=lambda x:torch.erf(tensor(x)).numpy(),
        leaky_relu=lambda x,a:np.maximum(x,0)+a*np.minimum(x,0),
        mean=np.mean, sum=np.sum, amax=np.max, amin=np.min,
        linear=lambda x,w:x @ w.T, bmm=lambda x,w,tr:x @ (w.swapaxes(-1,-2) if tr else w),
        transpose=np.transpose, concat=np.concatenate, expand=np.broadcast_to, pack=np.copy,
        upsample=lambda x:np.repeat(np.repeat(x,2,axis=-1),2,axis=-2),
        slice=lambda x,d,a,b:x[(slice(None),)*d+(slice(a,b),)], lookup=lambda table,ids:table[ids],
        norm=lambda x,w,b,eps:F.layer_norm(tensor(x),(x.shape[-1],),tensor(w),None if b is None else tensor(b),eps).numpy(),
        rms_norm=lambda x,w,eps:x*w/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps),
        group_norm=lambda x,g,w,b,e:F.group_norm(tensor(x),g,tensor(w),tensor(b),e).numpy(),
        pool2d=lambda x,k,s,p,m,i:F.max_pool2d(tensor(x),k,s,p).numpy() if m else
            F.avg_pool2d(tensor(x),k,s,p,count_include_pad=i).numpy(),
        causal_mask=lambda q,k,p:np.where(np.arange(k)<=np.arange(q)[:,None]+p,0,-np.inf),
        mask_bias=lambda x,a:np.where(x.astype(bool)==a,0,-np.inf),
    )
    for name in ("sin","cos","abs","sqrt","tanh","exp","log","square"):
        OPS[name] = getattr(np,name)
    OPS["conv"] = OPS["conv2d"] = lambda x,w,b,*opts:F.conv2d(
        tensor(x),tensor(w),None if b is None else tensor(b),*opts).numpy()

    def __init__(self):
        self.stats = dict(host_to_card_bytes=0, card_to_host_bytes=0, calls=0, peer_bytes=0)

    def result(self, x, dtype=np.float32):
        result = np.asarray(x,dtype=dtype).view(Array)
        result.stats = self.stats
        return result

    def tensor(self, x):
        self.stats["host_to_card_bytes"] += x.nbytes
        return self.result(np.ascontiguousarray(x))

    def token_ids(self, ids):
        self.stats["host_to_card_bytes"] += ids.nbytes
        return self.result(ids,np.int32)

    def __getattr__(self, op):
        fn = self.OPS[op]
        def call(*args):
            self.stats["calls"] += 1
            if op in ("mean","sum","amax","amin"):
                x,a,k = args
                return self.result(fn(x,axis=a,keepdims=k))
            return self.result(fn(*args))
        return call

    def sync(self):
        pass

    def snapshot(self):
        return self.stats.copy()


class Operators(unittest.TestCase):
    def test_fold_conv(self):
        for packed in (False, True):
            for groups in (1, 2):
                for bias in (False, True):
                    with self.subTest(pack=packed, groups=groups, bias=bias):
                        net, data = conv_bn(size=7, groups=groups, bias=bias)
                        p = compile_program(net, plan(net), data, packed, fold_bn=True)
                        result, r = p.run(Simulator(), 3)
                        self.assertEqual(r["resident_ops"], {"conv" if groups == 1 else "conv2d": 1})
                        self.assertEqual(r["rewrites"], {"conv_batchnorm": 1})
                        self.assertEqual(r["setup_ops"].get("pack", 0), int(packed))
                        self.assertEqual(r["inference"]["calls"], 3)
                        ref, = ReferenceEvaluator(net).run(None, data)
                        np.testing.assert_allclose(result["y"], ref, rtol=1e-5, atol=1e-5)

    def test_only_exclusive_static_conv(self):
        for kw in [dict(dynamic=k) for k in ("w", "b", "gain", "shift", "mean", "var")] + [
                   dict(extra="public"), dict(extra="shared"), {}]:
            with self.subTest(kw=kw):
                net, data = conv_bn(size=7, **kw)
                p = compile_program(net, plan(net), data, True, fold_bn=bool(kw))
                results, r = p.run(Simulator(), 2)
                self.assertNotIn("conv_batchnorm", r["rewrites"])
                self.assertEqual(r["resident_ops"]["conv"], 1)
                self.assertEqual(r["resident_ops"]["sub"], 1)
                for out, ref in zip(results.values(), ReferenceEvaluator(net).run(None, data), strict=True):
                    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    def test_fold_shared_weights(self):
        for eps, packs in ((.0002, 1), (.5, 2)):
            net, data = conv_bn(size=7)
            net.graph.node.extend([
                node("Conv", "y w b", "middle", pads=[1]*4),
                node("BatchNormalization", "middle gain shift mean var", "z", epsilon=eps)])
            net.graph.output[0].name = "z"
            p = compile_program(net, plan(net), data, True, fold_bn=True)
            result, report = p.run(Simulator(), 2)
            self.assertEqual(report["setup_ops"]["pack"], packs)
            self.assertEqual(report["rewrites"]["conv_batchnorm"], 2)
            self.assertEqual(report["resident_ops"], {"conv": 2})
            expected, = ReferenceEvaluator(net).run(None, data)
            np.testing.assert_allclose(result["z"], expected, atol=1e-5, rtol=1e-5)

    def compare(self, pair, pack=True):
        net, data = pair
        actual, report = run(Simulator(), net, plan(net), data, 2, pack)
        expected = ReferenceEvaluator(net).run(None, data)
        for (name, a), b in zip(actual.items(), expected, strict=True):
            self.assertEqual(a.shape,b.shape)
            np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5,equal_nan=False,err_msg=name)
        self.assertEqual(report["inference"]["host_to_card_bytes"],0)
        self.assertEqual(report["inference"]["card_to_host_bytes"],0)
        return report

    def test_workloads(self):
        for key, make in CASES.items():
            for pack in (False,True):
                with self.subTest(key=key,pack=pack):
                    report = self.compare(make(),pack)
                    if key == "decoder":
                        self.assertNotIn("expand", report["resident_ops"])
                        self.assertEqual(report["setup_ops"]["token_ids"], 2)
                        self.assertEqual(report["rewrites"]["silu"],1)
                    if key == "encoder":
                        self.assertEqual(report["rewrites"]["bmm_trans_b"],1)
                        self.assertEqual(report["resident_ops"]["transpose"],4)

    def test_attestation(self):
        with redirect_stdout(io.StringIO()) as buf:
            check(Simulator(), CASES)
        self.assertEqual(len(buf.getvalue().splitlines()),len(CASES))

    def test_inspect_with_symbolic_inputs(self):
        for b,t in ((1,4),(3,8)):
            net, data = encoder(b,t)
            with TemporaryDirectory() as folder:
                path = Path(folder)
                onnx.save(net,path/"m.onnx")
                np.savez(path/"in.npz",**data)
                with redirect_stdout(io.StringIO()) as buf:
                    main(["--model",str(path/"m.onnx"),"--inspect","--inputs",str(path/"in.npz"),"--pack"])
                info = json.loads(buf.getvalue())
                self.assertEqual(info["output_shapes"]["y"], [b,t,128])
                self.assertEqual(info["setup_ops"]["pack"],1)
                self.assertEqual(info["resident_ops"]["bmm"],2)

    def test_shape_variants(self):
        rng = generator(12)
        for a,b in [((4,), (4,)), ((3,4),(4,)), ((4,),(4,7)), ((3,4),(2,4,7)),
                     ((4,),(2,3,4,5)), ((3,5,4),(1,1,4,2)), ((1,2,3,4),(2,1,4,7))]:
            for const in (False,True):
                with self.subTest(left=a,right=b,const=const):
                    data = {"x":rng(*a)}
                    params = {}
                    (params if const else data)["w"] = rng(*b)
                    y = np.matmul(data["x"],(params or data)["w"])
                    self.compare(model([node("MatMul","x w","y")],data,{"y":y.shape},params))

    def test_reused_weight_and_both_transposes(self):
        rng = generator(13)
        data = {"x":rng(4,3),"bias":rng(3,1)}
        params = {"w":rng(7,4)}
        ops = [node("Gemm","x w bias","u",transA=1,transB=1,alpha=0.75,beta=0.2),
               node("Gemm","x w","v",transA=1,transB=1),
               node("Mul","u v","out")]
        event = self.compare(model(ops,data,{"out":(3,7),"u":(3,7)},params))
        self.assertEqual(event["setup_ops"]["pack"],1)

    def test_scalar_embedding(self):
        rng = generator(16)
        self.compare(model([node("Gather","w idx","y")],{"idx":np.asarray(2,np.int64)},
                           {"y":(3,)},{"w":rng(5,3)}))

    def test_normalization_axes_and_stats(self):
        rng = generator(17)
        data = {"x":rng(2,3,4)}
        params = {"w":rng(3,4),"b":rng(3,4)}
        for output in ("y","y mean inv"):
            outs = {"y":(2,3,4)}
            if output != "y":
                outs.update(mean=(2,1,1),inv=(2,1,1))
            self.compare(model([node("LayerNormalization","x w b",output,axis=1)],data,outs,params))

    def test_layout_variants(self):
        rng = generator(23)
        ops = [node("Relu","x","u"), node("Unsqueeze","u new","ux"),
               node("Squeeze","ux new","back"), node("Slice","back begins ends dims","s"),
               node("Split","s","a b c",axis=-1,num_outputs=3),
               node("Concat","b a c","y",axis=-1)]
        params = {"new":np.array([0,-1]),"begins":np.array([1,-8]),"ends":np.array([9,-1]),
                  "dims":np.array([-2,-1])}
        self.compare(model(ops,{"x":rng(2,5,9)},{"y":(2,4,7)},params))

    def test_group_and_instance_norm(self):
        rng = generator(4)
        for op,ver,n in (("GroupNormalization",21,4),
                         ("InstanceNormalization",17,4)):
            attrs = {} if op == "InstanceNormalization" else dict(num_groups=2)
            self.compare(model([node(op,"x w b","y",**attrs)],{"x":rng(2,4,5,6)},{"y":(2,4,5,6)},
                               {"w":rng(n),"b":rng(n)},version=ver))

    def test_invalid_controls_and_metadata(self):
        rng = generator(9)
        for op,inputs,param,attrs in [
                ("Reshape","x a",np.array([5,-1]),{}),
                ("Reshape","x a",np.array([0,0]),dict(allowzero=1)),
                ("Reshape","x a",np.array([-1,-1]),{}),
                ("Unsqueeze","x a",np.array([0,-4]),{}),
                ("Softmax","x",None,dict(axis=2)),
                ("Squeeze","x a",np.array([0]),{}),
                ("Gather","x a",np.array([-1]),{}),
                ("Transpose","x",None,dict(perm=[1,1])),
                ("ReduceMax","x a",np.array([1,-1]),{}),
                ("Add","x a",np.array([1,2,3]),{}),
                ("Pow","x a",np.array(3.0,np.float32),{}),
                ("Attention","x x x",None,{})]:
            with self.subTest(op=op), self.assertRaises(ValueError):
                net,feeds = model([node(op,inputs,"y",**attrs)],{"x":rng(2,3)},
                                  {"y":(2,3)},{} if param is None else {"a":param})
                compile_program(net,plan(net),feeds,True)

    def test_weight_numeric_guards(self):
        rng = generator(15)
        for y in (rng(2,4).astype(np.float16), np.zeros((2,4),dtype=bool)):
            net,feeds = model([node("Add","x y","output")],{"x":rng(2,4),"y":y},{"output":(2,4)})
            with self.assertRaises(ValueError):
                compile_program(net,plan(net),feeds,False)

    def test_signature_mismatch_before_upload(self):
        net, feeds = encoder()
        for key in ("missing", "wrong_symbol", "wrong_dtype", "output"):
            values = feeds.copy()
            if key == "missing":
                del values["x"]
            elif key == "wrong_symbol":
                values["mask"] = values["mask"][:,:,:1,:]
            elif key == "wrong_dtype":
                values["mask"] = values["mask"].astype(np.float16)
            else:
                net.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 5
            with self.subTest(key=key), self.assertRaises(ValueError):
                compile_program(net, plan(net), values, True)

    def test_repeated_head_shapes_and_rope(self):
        rng = generator(52)
        for interleaved in (0, 1):
            params = {"cos": rng(2,5,4), "sin": rng(2,5,4)}
            ops = [node("RotaryEmbedding","x cos sin","y",rotary_embedding_dim=8,interleaved=interleaved)]
            self.compare(model(ops, {"x":rng(2,3,5,12)}, {"y":(2,3,5,12)}, params))
        for n in (1, 2, 4):
            x = {"q":rng(2,4,6,12), "k":rng(2,n,8,12), "v":rng(2,n,8,5)}
            self.compare(model([node("Attention","q k v","y")],x,{"y":(2,4,6,5)}))
        x["v"] = rng(2,1,8,5)
        net, data = model([node("Attention","q k v","y")],x,{"y":(2,4,6,5)})
        with self.assertRaises(ValueError):
            compile_program(net,plan(net),data,False)

    def test_shape_arithmetic_and_index_separation(self):
        rng = generator(17)
        params = {"idx":np.array([0]),"step":np.array([2]),"begin":np.array([0])}
        ops = [node("Shape","x","shape"),node("Gather","shape idx","size"),
               node("Div","size step","end"),node("Slice","x begin end","part"),
               node("Sigmoid","part","y")]
        self.compare(model(ops,{"x":rng(9,4)},{"y":(4,4)},params))
        # An integer model input cannot be evaluated as a shape-derived value.
        ops = [node("Add","ids idx","new"),node("Gather","x new","y")]
        net, data = model(ops,{"x":rng(9,4),"ids":np.array([2])},{"y":(1,4)},params)
        with self.assertRaises(ValueError):
            compile_program(net,plan(net),data,False)

    def test_pad_and_hard_swish(self):
        rng = generator(20)
        data = {"x":rng(2,3,5,7)}
        params = {"pads":np.array([0,0,-1,1,0,0,3,2])}
        ops = [node("HardSwish","x","z"),node("Pad","z pads","y")]
        self.compare(model(ops,data,{"y":(2,3,7,10)},params))

    def test_deny_metadata_only_and_intermediate_transfers(self):
        class BadDevice(Simulator):
            def relu(self, x):
                self.stats["calls"] += 1
                self.stats["peer_bytes"] += 1
                return x
        for op,device in (("Identity", Simulator()), ("Relu",BadDevice())):
            net,data = model([node(op,"x","y")],{"x":generator(22)(2,3)},{"y":(2,3)})
            with self.assertRaisesRegex(RuntimeError,"resident kernel|transfer"):
                run(device,net,plan(net),data,2,False)
