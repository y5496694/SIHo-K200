"""Offline coverage for resident diffusion exports, sampling and attention rewrites."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from .diffusion import CASES, EXTRAS, trial
from .lower import compile_program, plan
from .test_operators import Simulator
from .workloads import cached, generator, model, node


class Rewrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def compare(self, pair):
        graph,feeds = pair
        p = compile_program(graph,plan(graph),feeds,True)
        actual,receipt = p.run(Simulator(),2)
        ref = ReferenceEvaluator(graph).run(None,feeds)
        for (name,t),oracle in zip(actual.items(),ref,strict=True):
            self.assertEqual(t.shape,oracle.shape)
            np.testing.assert_allclose(t,oracle,atol=1e-5,rtol=1e-5,equal_nan=False,err_msg=name)
        return receipt

    def test_resize_scales(self):
        rng = generator(32)
        data = {"x":rng(1,2,4,6)}
        for transform in ("half_pixel","asymmetric","align_corners","pytorch_half_pixel","half_pixel_symmetric"):
            for method in ("floor","ceil","round_prefer_floor","round_prefer_ceil","linear"):
                with self.subTest(mode=transform,method=method):
                    scales = np.array([1,1,1.75,0.75],np.float32)
                    attrs = dict(coordinate_transformation_mode=transform)
                    if method == "linear":
                        attrs["mode"] = "linear"
                    else:
                        attrs["nearest_mode"] = method
                    op = helper.make_node("Resize",["x","","scales"],["y"],**attrs)
                    self.compare(model([op],data,{"y":(1,2,7,4)},{"scales":scales}))

    def test_resize_sizes_and_axes(self):
        rng = generator(31)
        data = {"x":rng(1,2,2,3,4)}
        for coords in ("half_pixel","pytorch_half_pixel","align_corners"):
            for dims in ([2,-1],[-1,2]):
                with self.subTest(coords=coords,dims=dims):
                    op = helper.make_node("Resize",["x","","","sizes"],["y"],axes=dims,mode="linear",
                                          coordinate_transformation_mode=coords)
                    sizes = np.array([1,7] if dims[0]==2 else [7,1],np.int64)
                    self.compare(model([op],data,{"y":(1,2,1,3,7)},{"sizes":sizes}))

    def test_resize_optional_placeholders(self):
        data = {"x":generator(30)(1,3,4,6)}
        op = node("Resize","x roi scale sizes","y",mode="nearest")
        params = dict(roi=np.array([],np.float32),scale=np.array([],np.float32),sizes=np.array([1,3,8,12]))
        graph,feeds = model([op],data,{"y":(1,3,8,12)},params)
        p = compile_program(graph,plan(graph),feeds,True)
        result,report = p.run(Simulator(),1)
        np.testing.assert_array_equal(result["y"],data["x"].repeat(2,-1).repeat(2,-2))
        self.assertEqual(report["rewrites"]["nearest_2x"],1)

    def test_resize_rejects(self):
        data = {"x":generator(30)(1,3,4,6)}
        for attrs in (dict(mode="cubic"),dict(antialias=1),dict(exclude_outside=1),
                      dict(coordinate_transformation_mode="tf_crop_and_resize"),dict(axes=[2,2,3,1])):
            op = helper.make_node("Resize",["x","","scale"],["y"],**attrs)
            params = {"scale":np.array([1,1,2,2],np.float32)}
            graph,feeds = model([op],data,{"y":(1,3,8,12)},params)
            with self.assertRaises(ValueError):
                compile_program(graph,plan(graph),feeds,False)
        for values in ([1,1,0,1],[1,1,1,np.nan],[1,1,1e18,1],[1,2,1,1]):
            op = helper.make_node("Resize",["x","","scale"],["y"])
            graph,feeds = model([op],data,{"y":(1,3,8,12)},{"scale":np.array(values,np.float32)})
            with self.assertRaises(ValueError):
                compile_program(graph,plan(graph),feeds,False)

    def test_pixel_rearrangement(self):
        rng = generator(35)
        for block in (2,3):
            for op,mode in (("DepthToSpace","DCR"),("DepthToSpace","CRD"),("SpaceToDepth",None)):
                small,large = (2,3*block**2,3,5),(2,3,3*block,5*block)
                x,y = (small,large) if mode else (large,small)
                attrs = dict(blocksize=block)
                if mode:
                    attrs["mode"] = mode
                self.compare(model([node(op,"x","y",**attrs)],{"x":rng(*x)},{"y":y}))

    def test_transposed_convolution(self):
        rng = generator(36)
        for rank in (1,2):
            conv = F.conv_transpose1d if rank==1 else F.conv_transpose2d
            for groups in (1,2):
                for k,s,d,e,pad in ((4,2,1,0,1),(3,2,1,1,1),(2,3,1,2,1),
                                    (3,1,2,1,1),(2,2,2,0,1),(3,1,1,0,4)):
                    x = rng(2,8,*[8]*rank)
                    w,b = rng(8,12//groups,*[k]*rank),rng(12)
                    oracle = conv(*(torch.from_numpy(t) for t in (x,w,b)),stride=s,padding=pad,
                                  output_padding=e,groups=groups,dilation=d).numpy()
                    op = node("ConvTranspose","x w b","y",group=groups,strides=[s]*rank,dilations=[d]*rank,
                              pads=[pad]*rank*2,output_padding=[e]*rank)
                    graph,feeds = model([op],{"x":x},{"y":oracle.shape},{"w":w,"b":b})
                    p = compile_program(graph,plan(graph),feeds,True)
                    actual,receipt = p.run(Simulator(),1)
                    np.testing.assert_allclose(actual["y"],oracle,rtol=1e-5,atol=1e-5)
                    self.assertEqual(receipt["setup_ops"]["lookup"],1)
                    self.assertEqual(receipt["setup_ops"]["pack"],1)
                    self.assertNotIn("lookup",receipt["resident_ops"])

    def test_transposed_padding_choices(self):
        rng = generator(37)
        x,w = rng(1,4,5,6),rng(4,3,3,4)
        base = F.conv_transpose2d(torch.from_numpy(x),torch.from_numpy(w),stride=(2,3)).numpy()
        for attrs,top,left in ((dict(auto_pad="SAME_UPPER"),0,0),(dict(auto_pad="SAME_LOWER"),1,1),
                               (dict(output_shape=[10,18]),1,1),(dict(pads=[1,0,0,1]),1,0)):
            op = node("ConvTranspose","x w","y",strides=[2,3],**attrs)
            graph,feeds = model([op],{"x":x,"w":w},{"y":(1,3,10,18)})
            p = compile_program(graph,plan(graph),feeds,True)
            actual,receipt = p.run(Simulator(),1)
            ref = base[:,:,top:top+10,left:left+18]
            np.testing.assert_allclose(actual["y"],ref,rtol=1e-5,atol=1e-5)
            self.assertNotIn("pack",receipt["setup_ops"])
            self.assertIn("lookup",receipt["resident_ops"])

    def test_shapes_and_indices(self):
        rng = generator(28)
        feeds = {"ids":np.arange(12,dtype=np.int64).reshape(2,6),"table":rng(32,16)}
        params = dict(dst=np.array([3,4]),reps=np.array([2,1,3]))
        ops = [node("Reshape","ids dst","layout"),node("Gather","table layout","x"),
               node("Tile","x reps","expanded"),node("Shape","expanded","shape"),
               node("ConstantOfShape","shape","base"),node("Add","expanded base","y")]
        report = self.compare(model(ops,feeds,{"y":(6,4,48)},params))
        self.assertEqual(report["resident_ops"]["expand"],2)
        self.assertEqual(report["setup_ops"]["token_ids"],1)
        params = dict(want=np.array([3,-1,7]),dim=np.array([3]),minus=np.array(-1))
        ops = [node("ConstantOfShape","dim","ones",value=numpy_helper.from_array(np.array([1]))),
               node("Mul","ones minus","neg"),node("Equal","neg want","select"),
               node("Where","select ones want","shape"),node("Expand","x shape","y")]
        self.compare(model(ops,{"x":rng(1,1,7)},{"y":(3,1,7)},params))
        # A runtime integer vector may not become host-side Equal / Where data.
        bad = dict(x=rng(1,1,7),want=params.pop("want"))
        graph,values = model(ops,bad,{"y":(3,1,7)},params)
        with self.assertRaisesRegex(ValueError,"only shape formulas"):
            compile_program(graph,plan(graph),values,False)

    def test_dynamic_causal_pattern(self):
        data = {"x":generator(45)(4,4)}
        params = dict(zero=np.array(0),n=np.array(4),one=np.array(1),shape=np.array([4,1]),
                      dims=np.array([4,4]),allowed=np.array(0,np.float32))
        ops = [node("ConstantOfShape","dims","blocked",value=numpy_helper.from_array(np.array([-100.],np.float32))),
               node("Range","zero n one","idx"),node("Add","idx one","shift"),
               node("Reshape","shift shape","rows"),node("Less","idx rows","condition"),
               node("Where","condition allowed blocked","mask"),node("Add","x mask","y")]
        pair = model(ops,data,{"y":(4,4)},params)
        report = self.compare(pair)
        self.assertEqual(report["rewrites"]["causal_range"],1)
        self.assertEqual(report["setup_ops"]["causal_mask"],1)
        self.assertNotIn("causal_mask",report["resident_ops"])
        for key,val in (("one",np.array(2)),("zero",np.array(1)),("shape",np.array([1,4])),
                        ("allowed",np.array(1,np.float32))):
            g,feeds = model(ops,data,{"y":(4,4)},dict(params,**{key:val}))
            with self.assertRaisesRegex(ValueError,"causal Range"):
                compile_program(g,plan(g),feeds,False)
        # Exporting or reusing an internal position vector precludes removal.
        other = [*ops,node("Cast","idx","debug",to=onnx.TensorProto.FLOAT)]
        graph,_ = model(other,data,{"y":(4,4),"debug":(4,)},params)
        with self.assertRaisesRegex(ValueError,"causal mask pattern"):
            plan(graph)

    def test_fusion_requires_identity_and_channelwise(self):
        rng = generator(29)
        feeds = {"x":rng(2,8,3,4)}
        ops = [node("Reshape","x buckets","a"),node("InstanceNormalization","a gamma beta","normalized"),
               node("Reshape","normalized image","y0"),node("Mul","scale y0","y1"),node("Add","bias y1","y")]
        for gamma,beta,scale,fused in ((1,0,(8,1,1),True),(1,0,(1,8,1,1),True),
                                      (1,1,(8,1,1),False),(0,0,(8,1,1),False),(1,0,(4,),False)):
            params = dict(buckets=np.array([2,4,-1]),image=np.array(feeds["x"].shape),
                          gamma=np.full((4,),gamma,np.float32),beta=np.full((4,),beta,np.float32),
                          scale=rng(*scale),bias=rng(8,1,1))
            pair = model(ops,feeds,{"y":feeds["x"].shape},params)
            report = self.compare(pair)
            self.assertEqual("affine_group_norm" in report["rewrites"],fused)

    @patch("onnx_backend.attention.SCORE_ELEMENTS",168)
    def test_attention_chain(self):
        rng = generator(22)
        for mask_shape in ((1,1,11,7),(7,),(2,4,1,7),None):
            feeds = dict(q=rng(2,4,11,8),k=rng(2,4,8,7),v=rng(2,4,7,6))
            ops = [node("MatMul","q k","scores")]
            if mask_shape:
                feeds["bias"] = rng(*mask_shape)
                ops.append(node("Add","bias scores","masked"))
            ops.extend((node("Softmax","masked" if mask_shape else "scores","prob"),
                        node("MatMul","prob v","y")))
            report = self.compare(model(ops,feeds,{"y":(2,4,11,6)}))
            self.assertEqual(report["rewrites"]["attention_tiles"],4)
            self.assertEqual(report["resident_ops"]["bmm"],8)
            for output in ("scores","prob"):
                report = self.compare(model(ops,feeds,{"y":(2,4,11,6),output:(2,4,11,7)}))
                self.assertNotIn("attention_chain",report["rewrites"])

    @patch("onnx_backend.attention.SCORE_ELEMENTS",192)
    def test_tiled_attention_with_cache(self):
        for boolean in (True,False):
            g,inputs = cached(boolean)
            report = self.compare((g,inputs))
            self.assertNotIn("attention_tiles",report["rewrites"])
            del g.graph.output[-1]
            del g.graph.node[0].output[-1]
            report = self.compare((g,inputs))
            self.assertEqual(report["rewrites"]["attention_tiles"],3)
            self.assertEqual(report["resident_ops"]["causal_mask"],3)
            self.assertNotIn("causal_mask",report["setup_ops"])

    def test_attention_plan_larger_than_single_allocation(self):
        # Full score matrix would need 8 GiB. Planning must not materialize it.
        shape = (1,8,16384,16)
        data = {name:np.broadcast_to(np.float32(0),shape) for name in "qkv"}
        ops = [node("Transpose","k","kt",perm=[0,1,3,2]),node("MatMul","q kt","scores"),
               node("Softmax","scores","weights"),node("MatMul","weights v","y")]
        for nodes in (ops,[node("Attention","q k v","y",is_causal=1)]):
            g,inputs = model(nodes,data,{"y":shape})
            p = compile_program(g,plan(g),inputs,True)
            self.assertEqual(p.describe()["rewrites"]["attention_tiles"],256)
            self.assertTrue(all(np.prod(ref.shape)<=8<<20 for ref,op in p.calls.items()
                                if op.op in ("masked_softmax","softmax")))

    def test_export_components(self):
        with warnings.catch_warnings(), TemporaryDirectory() as tmp:
            warnings.simplefilter("ignore")
            for name in CASES+EXTRAS:
                with self.subTest(name=name):
                    report = trial(name,Simulator(),1,folder=Path(tmp))
                    self.assertLess(report["max_abs_error"],1e-5)
                    self.assertEqual(report["inference"]["host_to_card_bytes"],0)
                    self.assertEqual(report["inference"]["card_to_host_bytes"],0)
                    if name in ("vae_decoder","unet","motion"):
                        self.assertGreater(report["rewrites"]["affine_group_norm"],0)
                    if name == "tiled":
                        self.assertEqual(report["rewrites"]["attention_tiles"],2)
                    if name == "text_dynamic":
                        self.assertEqual(report["rewrites"]["causal_range"],1)
                        self.assertEqual(report["outputs"]["y"],[3,6,64])
                    if name == "vae_dynamic":
                        self.assertEqual(report["outputs"]["y"],[2,3,12,20])
                    if name == "unet_dynamic":
                        self.assertEqual(report["outputs"]["y"],[1,4,10,12])
                    onnx.checker.check_model(str(Path(tmp)/name/"model.onnx"))
