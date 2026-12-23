"""Compare separate and folded ONNX inference on a K200 with unchanged input and weights."""
from argparse import ArgumentParser
import json
import os
from statistics import median

import numpy as np
from onnx.reference import ReferenceEvaluator

from .lower import plan, compile_program
from .workloads import generator, model, node, vision


def conv_bn(*, channels=16, size=16, bias=True, groups=1, dynamic=None, extra=None):
    rand = generator(144)
    shape = (2, channels, size, size)
    data = {"x": rand(*shape)}
    weights = {"w": rand(channels, channels//groups, 3, 3)/np.sqrt(np.float32(channels*9//groups)),
               "shift": rand(channels)/10, "gain": rand(channels)*.75,
               "mean": rand(channels)/8, "var": abs(rand(channels)) + .6}
    if bias:
        weights["b"] = rand(channels)/10
    if dynamic is not None:
        data[dynamic] = weights.pop(dynamic)
    ops = [node("Conv", "x w b" if bias else "x w", "pre", pads=[1]*4, group=groups),
           node("BatchNormalization", "pre gain shift mean var", "y", epsilon=.0002)]
    outputs = {"y": shape}
    if extra == "public":
        outputs["pre"] = shape
    elif extra == "shared":
        ops.append(node("Relu", "pre", "also"))
        outputs["also"] = shape
    return model(ops, data, outputs, weights)


def measure(device, pd, name, fixture, repeat, packed):
    net, data = fixture
    ref = ReferenceEvaluator(net).run(None, data)
    steps = plan(net)
    # Reverse order for the second pair to expose first-use effects.
    for folded in (False, True, True, False):
        program = compile_program(net, steps, data, packed, fold_bn=folded)
        with device(pd) as d:
            values, report = program.run(d, repeat)
            d.sync()
            end = d.snapshot()
            if end["device_failed"] or end["live_bytes"]:
                raise AssertionError(end)
        if report["rewrites"].get("conv_batchnorm", 0) != int(folded):
            raise AssertionError(report["rewrites"])
        errors, absolute = [], []
        for out, expected in zip(values.values(), ref, strict=True):
            if out.shape != expected.shape:
                raise AssertionError(out.shape)
            err = np.linalg.norm(out-expected) / max(1e-10, np.linalg.norm(expected))
            if not 0 <= err < .002:
                raise AssertionError((name, folded, err))
            errors.append(float(err))
            absolute.append(float(np.max(np.abs(out-expected))))
            np.testing.assert_allclose(out, expected, atol=.001, rtol=.001, equal_nan=False)
        print(json.dumps(dict(case=name, fold_bn=folded, pd=pd, packed=packed, repeat=repeat,
                    rewrites=report["rewrites"], inference=report["inference"],
                    setup_s=report["setup_s"], median_s=median(report["inference_s"][1:]),
                    max_relative_l2=max(errors), max_abs_error=max(absolute),
                    released=end["live_bytes"]==0)), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pd", type=int, choices=(0,1), default=0)
    p.add_argument("--repeat", type=int, default=31)
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    if args.repeat < 3 or os.getenv("K200_GUARDED") != "1":
        p.error("Use ./run -- python -m onnx_backend.bench_bn --repeat 31")
    from k200.resident import Device
    for name, make in (("vision", vision), ("conv", lambda: conv_bn(channels=32, size=48)),
                       ("grouped", lambda: conv_bn(channels=32, size=32, groups=2, bias=False))):
        measure(Device, args.pd, name, make(), args.repeat, not args.raw)


if __name__ == "__main__":
    main()
