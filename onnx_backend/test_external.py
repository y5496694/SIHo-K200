"""Offline ONNX Attention-24 cache handling, mask alignment and session checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from .bench_external import check, example, verify
from .lower import compile_program, plan
from .session import InferenceSession
from .test_operators import Simulator
from .test_session import TrackedDevice


def compile_pair(pair):
    net,feeds = pair
    return compile_program(net,plan(net),feeds,False)


class ExternalAttention(unittest.TestCase):
    def compare(self,pair):
        net,feeds = pair
        p = compile_pair(pair)
        actual,report = p.run(Simulator(),2)
        verify(net,feeds,actual,1e-5)
        self.assertNotIn("expand",report["resident_ops"])
        self.assertEqual(report["inference"]["host_to_card_bytes"],0)
        self.assertEqual(report["inference"]["card_to_host_bytes"],0)
        return actual,report

    def test_heterogeneous_lengths(self):
        for lengths in ((9,), (0,0), (2,5), (5,8), (9,9), (8,3,8)):
            for causal in (False, True):
                for flatten in (False, True):
                    for mask in (None,"bool","float"):
                        with self.subTest(lengths=lengths,causal=causal,flatten=flatten,mask=mask):
                            out,info = self.compare(example(lengths=lengths,causal=causal,
                                                           flatten=flatten,mask=mask))
                            self.assertEqual(info["rewrites"]["attention_skipped_scores"],
                                             len(lengths)*4*5*(12-max(1,max(lengths))))
                            if causal or not any(lengths):
                                for i,n in enumerate(lengths):
                                    if n<5:
                                        leading=out["y"][i,:5-n] if flatten else out["y"][i,:,:5-n]
                                        np.testing.assert_array_equal(leading,0)

    def test_debug_outputs(self):
        for mode in range(4):
            for mask in (None,"bool","float"):
                with self.subTest(mode=mode,mask=mask):
                    out,r=self.compare(example(debug=mode,mask=mask))
                    self.assertNotIn("attention_skipped_scores",r["rewrites"])
                    self.assertEqual(out["debug"].shape,(2,4,5,12))
                    if mode==3:
                        np.testing.assert_array_equal(out["debug"][0,:,:3,:],0)
                        np.testing.assert_array_equal(out["debug"][:,:,:,9:],0)
                    if mode==2:
                        np.testing.assert_array_equal(out["debug"][:,:,:,9:],-np.inf)

    @patch("onnx_backend.attention.SCORE_ELEMENTS",144)
    def test_tiles_and_offset(self):
        for causal in (True,False):
            for lengths in ((1,9),(8,7),(0,9)):
                _,r=self.compare(example(lengths=lengths,causal=causal,mask="float"))
                self.assertEqual(r["rewrites"]["attention_tiles"],3)
                self.assertEqual(r["resident_ops"]["bmm"],6)
                if causal:
                    self.assertNotIn("causal_mask",r["setup_ops"])
                else:
                    self.assertNotIn("causal_mask",r["resident_ops"])

    def test_short_mask(self):
        for shape in ((1,1,5,9),(4,5,9),(5,9),(9,)):
            for mask in ("bool","float"):
                net,feeds=example(lengths=None,mask=mask,causal=False)
                arr=feeds["mask"][0,0]
                feeds["mask"]=np.broadcast_to(arr[0] if len(shape)==1 else arr,shape).copy()
                net.graph.input[3].CopyFrom(helper.make_tensor_value_info(
                    "mask", T.BOOL if mask=="bool" else T.FLOAT, shape))
                _,r=self.compare((net,feeds))
                self.assertEqual(r["rewrites"]["attention_mask_pad"],1)

    def test_optional_slot_and_initializer(self):
        net,feeds=example(lengths=None,mask=None)
        net.graph.node[0].input.extend(["","","",""])
        self.compare((net,feeds))
        net,feeds=example()
        del net.graph.input[-1]
        net.graph.initializer.append(numpy_helper.from_array(feeds.pop("lengths"),"lengths"))
        self.assertFalse(compile_pair((net,feeds)).control_names)
        self.compare((net,feeds))

    def test_reject_unsupported_controls(self):
        for args in (dict(lengths=(-1,9)),dict(lengths=(10,13),mask=None),
                     dict(lengths=(np.iinfo(np.int64).max,3),mask=None),dict(lengths=(1,)*65),
                     dict(columns=8),dict(columns=13),dict(version=23,lengths=None)):
            with self.subTest(args=args),self.assertRaisesRegex(ValueError,"Attention"):
                compile_pair(example(**args))
        for arr in (np.array([1,2],np.int32),np.ones(2,np.float32),np.ones(2,bool),
                    np.array([1],np.int64),np.array([[1],[2]],np.int64),np.array(2,np.int64)):
            net,feeds=example()
            feeds["lengths"]=arr
            net.graph.input[-1].CopyFrom(helper.make_tensor_value_info(
                "lengths",helper.np_dtype_to_tensor_dtype(arr.dtype),list(arr.shape)))
            with self.subTest(arr=arr),self.assertRaisesRegex(ValueError,"Attention"):
                compile_pair((net,feeds))
        for i in (4,5,1,2):
            net,_=example(debug=3)
            node=net.graph.node[0]
            if i>=4:
                node.input[i]="k" if i==4 else "v"
            else:
                node.output[i]="present"
            with self.assertRaisesRegex(ValueError,"external lengths"):
                plan(net)

    @patch("onnx_backend.session._open_device",side_effect=TrackedDevice)
    def test_reuse(self,allocate):
        net,feeds=example()
        expected=ReferenceEvaluator(net)
        with InferenceSession(net.SerializeToString()) as s:
            for index,(valid,hit) in enumerate([([2,9],False),([2,9],True),([9,2],False),
                                                ([8,3],False),([8,3],True)]):
                feeds["lengths"][:]=valid
                feeds["mask"][:,:,1,:]=bool(index%2)
                y,=s.run(None,feeds)
                np.testing.assert_allclose(y,expected.run(None,feeds)[0],atol=1e-5,rtol=1e-5)
                self.assertEqual(s.last_run["controls"],["lengths"])
                self.assertEqual(s.last_run["cache_hit"],hit)
                self.assertEqual(s.last_run["inputs"]["host_to_card_bytes"],
                                 4*sum(x.size for name,x in feeds.items() if name!="lengths"))
                if index==3:
                    with self.assertRaisesRegex(ValueError,"Attention"):
                        s.run(None,dict(feeds,lengths=np.array([2,-1],np.int64)))
        allocate.assert_called_once()

    def test_benchmark(self):
        report=StringIO()
        with redirect_stdout(report):
            check(Simulator(),2,tolerance=1e-5)
        rows=[json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual([r["case"] for r in rows],["gqa","mqa","mha","prob","short","full","trim"])
        self.assertEqual(rows[-2]["qk_shape"],[4,128,512])
        self.assertEqual(rows[-1]["qk_shape"],[4,128,128])
        self.assertEqual(rows[-1]["rewrites"]["attention_skipped_scores"],196608)
        self.assertEqual(rows[-1]["setup_upload_bytes"],rows[-2]["setup_upload_bytes"])


if __name__=="__main__":
    unittest.main()
