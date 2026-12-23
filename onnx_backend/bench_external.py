"""Measure ONNX Attention-24 with one K200 PD and verify each result independently."""
from argparse import ArgumentParser
import json
import os

import numpy as np
from onnx import helper
from onnx.reference import ReferenceEvaluator

from .lower import compile_program, plan
from .program import require
from .workloads import generator, model


def example(*, lengths=(2,9), heads=4, kv_heads=2, queries=5, width=12, dim=32, value_dim=16,
            causal=True, flatten=False, mask="bool", columns=9, debug=None, softcap=None,
            keep_full=False, version=24):
    """Use finite activations and a deliberately masked second query."""
    rand = generator(2704)
    b = len(lengths) if lengths is not None else 2
    params = dict(is_causal=int(causal))
    if softcap is not None:
        params["softcap"] = softcap
    def data(h, t, d):
        x = rand(b,h,t,d)/2
        if flatten:
            return x.transpose(0,2,1,3).copy().reshape(b,t,h*d)
        return x

    feeds = dict(q=data(heads,queries,dim), k=data(kv_heads,width,dim),
                 v=data(kv_heads,width,value_dim))
    if flatten:
        params.update(q_num_heads=heads, kv_num_heads=kv_heads)
    inputs = ["q","k","v"]
    if mask:
        inputs.append("mask")
        allowed = np.ones((1,1,queries,columns),np.bool_)
        allowed[:,:,1:2] = False
        allowed[:,:,-1,1:3] = False
        if mask == "bool":
            feeds["mask"] = allowed
        elif mask == "float":
            feeds["mask"] = np.where(allowed,rand(*allowed.shape)/10,-np.inf).astype(np.float32)
        else:
            raise ValueError(mask)
    if lengths is not None:
        inputs += [""]*(6-len(inputs)) + ["lengths"]
        feeds["lengths"] = np.asarray(lengths,np.int64)
    shape = (b,queries,heads*value_dim) if flatten else (b,heads,queries,value_dim)
    outputs = dict(y=shape)
    names = ["y"]
    if debug is not None or keep_full:
        # A named, unused fourth result keeps both contractions at the
        # full cache width. Only Y is downloaded in the benchmark pair.
        names += ["","","debug"]
        if debug is not None:
            params["qk_matmul_output_mode"] = debug
            outputs["debug"] = (b,heads,queries,width)
    op = helper.make_node("Attention",inputs,names,**params)
    return model([op],feeds,outputs,version=version)


def cases():
    yield "gqa",example()
    yield "mqa",example(kv_heads=1,flatten=True,lengths=(0,9),mask="float",columns=12)
    yield "mha",example(heads=2,causal=False,lengths=(7,12),mask=None)
    yield "prob",example(kv_heads=1,mask="float",debug=3,softcap=5.)
    yield "short",example(lengths=None,causal=False)
    for keep in (True,False):
        yield "full" if keep else "trim",example(lengths=(96,128), heads=8, kv_heads=2,
                queries=32,width=512,dim=64,value_dim=64,mask=None,keep_full=keep)


def verify(net, feeds, outputs, tolerance):
    expected = ReferenceEvaluator(net).run(None, feeds)
    errors = {}
    for (key,actual), ref in zip(outputs.items(),expected,strict=True):
        require(actual.shape == ref.shape and actual.dtype == ref.dtype, key+" signature")
        np.testing.assert_allclose(actual,ref,atol=tolerance,rtol=tolerance,
                                   equal_nan=False,err_msg=key)
        finite = np.isfinite(ref)
        errors[key] = float(np.max(np.abs(actual[finite]-ref[finite]),initial=0))
    return errors


def check(device, repeats=7, tolerance=.001):
    full = None
    for name,(net,feeds) in cases():
        p = compile_program(net,plan(net),feeds,False)
        qk,sv = [ref for ref,step in p.calls.items() if step.op=="bmm"]
        require(sv.shape[:2]==qk.shape[:2],name+" head grouping")
        before = device.snapshot()
        result,report = p.run(device,repeats)
        upload = report["after_setup"]["host_to_card_bytes"]-before["host_to_card_bytes"]
        errors = verify(net,feeds,result,tolerance)
        if name=="full":
            full=result["y"]
        if name=="trim":
            np.testing.assert_allclose(result["y"],full,atol=tolerance,rtol=tolerance,equal_nan=False)
        print(json.dumps(dict(case=name,qk_shape=qk.shape,setup_upload_bytes=upload,
                              values=sum(t.size for t in result.values()),
                              max_abs_error=errors,**report),allow_nan=False),flush=True)


def main():
    parser = ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--device",type=int,choices=(0,1),default=0)
    parser.add_argument("--repeat",type=int,default=7)
    args = parser.parse_args()
    if os.environ.get("K200_GUARDED")!="1":
        parser.error("Use ./run -- python -B -m onnx_backend.bench_external")
    if not 1<=args.repeat<=100:
        parser.error("Use 1 to 100 repeats")
    from k200.resident import Device
    with Device(args.device) as d:
        check(d,args.repeat)


if __name__=="__main__":
    main()
