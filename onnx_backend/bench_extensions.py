"""Small deterministic verification of resident ONNX model fragments on one PD."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np
import onnx

from .bench_external import verify
from .lower import compile_program, plan
from .program import require
from .workloads import generator, model, node


def attention_block(*, expand=False, einsum=False, dims=(2, 8, 16, 128, 64)):
    """The same query/key/value data with explicit copies or shared K and V."""
    b, h, q, k, d = dims
    rand = generator(1234)
    feeds = dict(q=rand(b,h,q,d)/2, k=rand(b,1,k,d)/2, v=rand(b,1,k,d)/2,
                 mask=rand(1,1,q,k)/10)
    weights = dict(inv=np.array(d**-.5, np.float32))
    ops = []
    if expand:
        weights["target"] = np.array([b,h,k,d], np.int64)
        for name in ("k", "v"):
            ops.append(node("Expand", name+" target", name+"h"))
    key, value = ("kh", "vh") if expand else ("k", "v")
    if einsum:
        ops.append(node("Einsum", "q "+key, "dot", equation="bhqd,bhkd->bhqk"))
    else:
        ops += [node("Transpose", key, "kt", perm=[0,1,3,2]), node("MatMul", "q kt", "dot")]
    ops += [node("Mul", "inv dot", "scaled"), node("Add", "mask scaled", "score"),
            node("Softmax", "score", "prob", axis=-1)]
    if einsum:
        ops.append(node("Einsum", "prob "+value, "y", equation="bhqk,bhkd->bhqd"))
    else:
        ops.append(node("MatMul", "prob "+value, "y"))
    return model(ops, feeds, dict(y=(b,h,q,d)), weights)


def cases():
    rand = generator(2112)
    yield "expanded_mqa", attention_block(expand=True)
    yield "shared_mqa", attention_block()
    yield "einsum_mqa", attention_block(einsum=True)
    yield "einsum_projection", model(
        [node("Einsum", "x w", "y", equation="btd,hdf->bthf")],
        dict(x=rand(2,16,64)/4), dict(y=(2,16,4,16)), dict(w=rand(4,64,16)/4))
    x = rand(1,8,6,8,8)/4
    yield "conv3d", model(
        [node("Conv", "x w b", "y", pads=[1]*6)],
        dict(x=x), dict(y=(1,16,6,8,8)), dict(w=rand(16,8,3,3,3)/8, b=rand(16)/8))
    yield "temporal_patch", model(
        [node("Conv", "x w", "y", strides=[2,2,2])],
        dict(x=x), dict(y=(1,16,3,4,4)), dict(w=rand(16,8,2,2,2)/8))
    yield "deconv3d", model(
        [node("ConvTranspose", "x w", "y", strides=[2,1,1], pads=[1]*6)],
        dict(x=x), dict(y=(1,8,11,8,8)), dict(w=rand(8,8,3,3,3)/8))
    yield "temporal_pool", model(
        [node(op, "x", name, kernel_shape=[2]*3, strides=[2]*3)
         for name,op in (("avg","AveragePool"), ("peak","MaxPool"))],
        dict(x=x), dict(avg=(1,8,3,4,4), peak=(1,8,3,4,4)))
    yield "audio_frames", model(
        [node("Pad", "x pads", "p", mode="reflect"),
         node("Slice", "p starts ends axes steps", "subsampled"),
         node("Gather", "subsampled select", "y", axis=1)],
        dict(x=rand(2,8,96), select=np.array([6,0,4,6], np.int64)),
        dict(y=(2,4,56)),
        dict(pads=np.array([0,0,8]*2, np.int64), starts=np.array([-1], np.int64),
             ends=np.array([-(1<<63)], np.int64), axes=np.array([-1], np.int64),
             steps=np.array([-2], np.int64)))
    yield "activations", model(
        [node("PRelu", "x w", "p"), node("Mish", "p", "m"), node("Elu", "x", "e", alpha=.75),
         node("Softsign", "x", "s"), node("Softplus", "x", "u"),
         node("Mean", "m e s u", "mean"), node("ReduceLogSumExp", "mean dim", "lse"),
         node("ReduceL2", "mean dim", "norm"), node("Reciprocal", "norm", "inv")],
        dict(x=rand(2,16,64)), dict(lse=(2,16,1),inv=(2,16,1)),
        dict(w=rand(16,1)/8, dim=np.array([-1], np.int64)))


def check(device, repeats=7, tolerance=.001):
    reference = None
    for name, (net, feeds) in cases():
        p = compile_program(net, plan(net), feeds, True)
        before = device.snapshot()
        result, report = p.run(device, repeats)
        errors = verify(net, feeds, result, tolerance)
        if name == "expanded_mqa":
            reference = result["y"]
        if name in ("shared_mqa", "einsum_mqa"):
            require("expand" not in report["resident_ops"], name+" must share K and V")
            np.testing.assert_allclose(result["y"], reference, atol=tolerance, rtol=tolerance,
                                       equal_nan=False)
        upload = report["after_setup"]["host_to_card_bytes"] - before["host_to_card_bytes"]
        print(json.dumps(dict(case=name, setup_upload_bytes=upload, max_abs_error=errors,
                              values=sum(v.size for v in result.values()), **report),
                         allow_nan=False), flush=True)


def save(directory):
    """Write the exact models and input arrays without opening a device."""
    directory.mkdir(parents=True, exist_ok=False)
    for name, (net, feeds) in cases():
        output = directory / name
        output.mkdir()
        onnx.save(net, output / "model.onnx")
        np.savez(output / "in.npz", **feeds)


def main():
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", type=int, choices=(0,1), default=0)
    group.add_argument("--save", type=Path, help="Only generate models and inputs in a new directory")
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    if args.save is not None:
        save(args.save)
        return
    if os.environ.get("K200_GUARDED") != "1":
        parser.error("Use ./run -- python -B -m onnx_backend.bench_extensions")
    if not 1 <= args.repeat <= 100:
        parser.error("Use 1 to 100 repeats")
    from k200.resident import Device
    with Device(args.device) as d:
        check(d, args.repeat)


if __name__ == "__main__":
    main()
