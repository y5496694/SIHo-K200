"""Seeded ONNX fixtures for resident CPU and K200 tests.

Create one standalone model using
    python -m onnx_backend.workloads decoder my-directory
Run the device tests using
    ./run -- python -m onnx_backend.workloads --check
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from .lower import compile_program, plan


def model(nodes, feeds, outputs, weights=None, version=23, symbols=None):
    inputs = [helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(a.dtype),
                                            (symbols or {}).get(k, list(a.shape)))
              for k, a in feeds.items()]
    values = [helper.make_tensor_value_info(k, T.FLOAT, list(shape)) for k, shape in outputs.items()]
    params = [numpy_helper.from_array(v, k) for k, v in (weights or {}).items()]
    graph = helper.make_graph(nodes, "k200_onnx", inputs, values, params)
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)], ir_version=11)
    onnx.checker.check_model(net)
    return net, feeds


def node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs.split(), outputs.split(), **attrs)


def generator(seed):
    rng = np.random.default_rng(seed)
    return lambda *dims: rng.standard_normal(dims, dtype=np.float32)


def encoder(batch=2, length=17):
    """Primitive opset-17 attention with dynamic axes and a single QKV projection."""
    b, t, h, d = batch, length, 4, 32
    f = h*d
    rand = generator(11)
    params = {"proj": rand(f, 3*f)/np.sqrt(np.float32(f)), "bias": rand(3*f)/10,
              "inv": np.asarray(d**-0.5, np.float32), "gamma": np.ones(f, np.float32),
              "beta": rand(f)/10, "zero": np.asarray(0, np.int64), "cols": np.asarray([-1,h,d]),
              "axes": np.asarray([0]), "out_shape": np.asarray([0,0,f])}
    ops = [node("Shape", "x", "s"), node("Gather", "s zero", "batch"),
           node("Unsqueeze", "batch axes", "size"), node("Concat", "size cols", "target", axis=0),
           node("MatMul", "x proj", "QKV"), node("Add", "QKV bias", "qkv"),
           node("Split", "qkv", "q k v", axis=-1)]
    for v in "qkv":
        ops.extend([node("Reshape", v+" target", v+"r"),
                    node("Transpose", v+"r", v+"h", perm=[0,2,1,3])])
    ops.extend([node("Transpose", "kh", "kt", perm=[0,1,3,2]), node("MatMul", "qh kt", "dot"),
                node("Mul", "dot inv", "scaled"), node("Add", "scaled mask", "scores"),
                node("Softmax", "scores", "prob", axis=-1), node("MatMul", "prob vh", "context"),
                node("Transpose", "context", "back", perm=[0,2,1,3]),
                node("Reshape", "back out_shape", "flat"), node("Add", "x flat", "skip"),
                node("LayerNormalization", "skip gamma beta", "y")])
    return model(ops, {"x": rand(b,t,f), "mask": rand(1,1,t,t)/10}, {"y": ("B","T",f)},
                 params, version=17, symbols={"x": ["B","T",f], "mask":[1,1,"T","T"]})


def decoder():
    """Scaled MQA/GQA with token embeddings, RMS, rotary phases, SwiGLU and caches."""
    b,t,h,n,d = 2,13,4,2,32
    f = h*d
    rand = generator(12)
    rng = np.random.default_rng(13)
    ids = rng.integers(0,256,(b,t),dtype=np.int64)
    pos = np.broadcast_to(np.arange(t, dtype=np.int64), (b,t)).copy()
    phase = np.arange(32,dtype=np.float32)[:,None] / np.power(np.float32(10000),
             np.arange(0,d,2, dtype=np.float32)/d)
    params = {"embed": rand(256,f), "gamma": np.ones(f, np.float32), "phase_c": np.cos(phase),
              "phase_s": np.sin(phase), "wq": rand(f,f)/16, "wk": rand(f,n*d)/16,
              "wv": rand(f,n*d)/16, "gate": rand(f,f*2)/16, "down": rand(f,f)/16,
              "shards": np.asarray([f,f],dtype=np.int64)}
    ops = [node("Gather", "embed ids", "token"),
           node("RMSNormalization","token gamma","x"),
           node("MatMul", "x wq", "q0"), node("MatMul", "x wk", "k0"), node("MatMul", "x wv", "v"),
           node("RotaryEmbedding", "q0 phase_c phase_s pos", "q", num_heads=h),
           node("RotaryEmbedding", "k0 phase_c phase_s pos", "k", num_heads=n),
           node("Attention", "q k v", "context pk pv", q_num_heads=h, kv_num_heads=n, is_causal=1),
           node("Add", "token context", "mid"), node("MatMul", "mid gate", "z"),
           node("Split", "z shards", "a b", axis=-1), node("Sigmoid", "a", "s"),
           node("Mul", "a s", "silu"), node("Mul", "silu b", "hidden"),
           node("MatMul", "hidden down", "branch"), node("Add", "mid branch", "skip"),
           node("RMSNormalization", "skip gamma", "y")]
    return model(ops, {"ids": ids, "pos": pos}, {"y": (b,t,f), "pk": (b,n,t,d), "pv": (b,n,t,d)}, params)


def cached(boolean=False):
    b,t,s,h,n,d,v,past = 2,5,9,4,1,32,16,3
    rand = generator(14)
    mask = np.ones((1,1,t,s+past),dtype=np.bool_)
    mask[:,:,1,:] = False
    mask[:,:,-1,1:3] = False
    data = {"q":rand(b,h,t,d)/2, "k":rand(b,n,s,d)/2, "v":rand(b,n,s,v)/2,
            "mask":mask if boolean else np.where(mask,0,-np.inf).astype(np.float32),
            "pk":rand(b,n,past,d)/2,"pv":rand(b,n,past,v)/2}
    ops = [node("Attention","q k v mask pk pv","y present_k present_v prob",
                softcap=5.0, is_causal=1, qk_matmul_output_mode=3)]
    return model(ops, data, {"y":(b,h,t,v), "present_k":(b,n,past+s,d),
                             "present_v":(b,n,past+s,v), "prob":(b,h,t,past+s)})


def vision():
    rand = generator(15)
    c = 16
    params = {"w":rand(c,c,3,3)/16, "b":rand(c)/10, "weight":np.ones(c,np.float32),
              "center":rand(c)/10, "var":np.abs(rand(c))+1, "grouped":rand(c,c//2,3,3)/8}
    ops = [node("Conv","x w b","features",pads=[1]*4),node("BatchNormalization","features weight b center var","norm"),
           node("LeakyRelu","norm","activated",alpha=0.05), node("MaxPool","activated","pool",kernel_shape=[2,2],strides=[2,2]),
           node("Conv","pool grouped","conv",group=2,auto_pad="SAME_UPPER"),
           node("GroupNormalization","conv weight b","group",num_groups=4),
           node("AveragePool","group","avg",kernel_shape=[2,2],strides=[2,2]),
           node("GlobalAveragePool","avg","glob"), node("Flatten","glob","y")]
    return model(ops, {"x":rand(2,c,16,16)}, {"y":(2,c),"avg":(2,c,4,4)}, params)


def math_ops():
    rand = generator(16)
    params = {"exponent":np.array(2, np.float32), "epsilon":np.array(1.0,np.float32),
              "low":np.array(-1,np.float32),"high":np.array(1,np.float32),"axes":np.array([-1,0],np.int64)}
    ops = [node("Cast","half","x",to=T.FLOAT), node("Gelu","x","g"),node("Gelu","x","t",approximate="tanh"),
           node("Pow","g exponent","sq"), node("Add","sq epsilon","positive"),
           node("Sqrt","positive","root"),node("Div","g root","normalized"),
           node("Sub","normalized t","diff"),node("Clip","diff low high","clipped"),
           node("LogSoftmax","clipped","scores",axis=1),node("ReduceMean","scores axes","y",keepdims=0)]
    return model(ops, {"half":(rand(2,13,32)/2).astype(np.float16)}, {"y": (13,), "scores":(2,13,32)},params)


def broadcasted():
    rand = generator(17)
    ops = [node("MatMul", "a b", "x"),node("Softmax","x","s",axis=1),
           node("ReduceSum","s axes","r",keepdims=0),node("Expand","r target","y")]
    return model(ops, {"a":rand(2,1,7,32)/4,"b":rand(1,3,32,16)/4},
                 {"x":(2,3,7,16),"y":(4,2,7,16)},
                 {"axes":np.asarray([1],np.int64),"target":np.asarray([4,2,7,16],np.int64)})


CASES = {"encoder":encoder, "decoder":decoder, "cached":cached,
         "boolean":lambda:cached(True), "vision":vision, "math":math_ops, "broadcast":broadcasted}


def check(device, names, repeats=3, pack=True):
    for name in names:
        net, feeds = CASES[name]()
        plan_ = compile_program(net, plan(net), feeds, pack)
        out, report = plan_.run(device, repeats)
        expected = ReferenceEvaluator(net).run(None, feeds)
        errors = {}
        for (key, value), ref in zip(out.items(), expected, strict=True):
            assert value.shape == ref.shape and value.dtype == ref.dtype, (key, value.shape, ref.shape)
            np.testing.assert_allclose(value, ref, atol=1e-3, rtol=1e-3,
                                       err_msg=f"{name}.{key}", equal_nan=False)
            errors[key] = float(np.max(np.abs(value-ref)))
        if name in ("cached", "boolean"):
            assert not out["prob"][:,:,1].any() and not out["y"][:,:,1].any()
        print(json.dumps(dict(workload=name, max_abs_error=errors, **report)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true", help="Run guarded K200 trials and compare with ONNX")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--no-pack", action="store_true")
    a = parser.parse_args()
    if a.check:
        if a.directory or os.environ.get("K200_GUARDED") != "1":
            parser.error("Use ./run -- python -m onnx_backend.workloads --check [case]")
        from k200.resident import Device
        with Device(a.device) as device:
            check(device, [a.case] if a.case else CASES, a.repeat, not a.no_pack)
        return
    if not a.case or not a.directory:
        parser.error("Supply a model name and a new directory")
    m, feeds = CASES[a.case]()
    a.directory.mkdir(parents=True,exist_ok=False)
    onnx.save(m,a.directory/"model.onnx")
    np.savez(a.directory/"in.npz",**feeds)


if __name__ == "__main__":
    main()
