"""Run a restricted FP32 ONNX graph entirely on K200, without CPU fallback."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import onnx

from .__main__ import signature, validate, write_outputs
from .lower import compile_program, plan
from .program import require
from .promotion import promote_feeds, promote_model


def run(d, model, steps, feeds, repeat, pack):
    program = compile_program(model, steps, feeds, pack)
    return run_program(d, program, steps, repeat)


def run_program(d, program, steps, repeat):
    results, receipt = program.run(d, repeat)
    receipt["nodes"] = dict(Counter(s[0] for s in steps))
    return results, receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inspect", action="store_true", help="Check operator list and tensor signature offline")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", type=int, default=0, help="K200 PD index")
    p.add_argument("--repeat", type=int, default=1, help="Repeat the program with the same resident inputs")
    p.add_argument("--pack", action="store_true", help="Pack constant matrix and convolution weights to INT16")
    p.add_argument("--fold-bn", action="store_true",
                   help="Fold frozen BatchNormalization into an exclusive Conv2D on the device. Can change rounding")
    p.add_argument("--promote", action="store_true",
                   help="Widen original FP16 data to FP32. Feed source dtypes, return FP32, verify the widened graph")
    p.add_argument("--verify", action="store_true", help="Run separate CPU ONNX reference after K200")
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--atol", type=float, default=1e-3)
    args = p.parse_args(argv)
    onnx.checker.check_model(str(args.model))
    model = onnx.load(args.model, load_external_data=args.promote or not args.inspect or args.inputs is not None)
    metadata = {}
    if args.promote:
        model, promotion = promote_model(model)
        metadata["promotion"] = promotion
    steps = plan(model)
    sig = signature(model.graph)
    # Inspection describes the NPZ contract, not internal activation storage.
    interface = dict(sig, **metadata)
    if args.promote:
        interface["inputs"] = promotion["source_inputs"]
    if args.inspect and not args.inputs:
        print(json.dumps(dict(interface, nodes=dict(Counter(s[0] for s in steps))), ensure_ascii=False))
        return
    if not args.inspect and (not args.inputs or not args.output or args.output.suffix.lower() != ".npz" or args.output.exists()):
        p.error("Use --inputs input.npz --output new-file.npz")
    if args.repeat < 1 or args.device < 0 or not all(np.isfinite(t) and t >= 0 for t in (args.atol, args.rtol)):
        p.error("Pass a valid PD, repeat count and nonnegative finite tolerances")
    with np.load(args.inputs, allow_pickle=False) as data:
        feeds = {k: data[k] for k in data.files}
    symbols = {}
    if args.promote:
        feeds = promote_feeds(feeds, interface["inputs"], symbols)
    else:
        validate(feeds, sig["inputs"], symbols)
    program = compile_program(model, steps, feeds, args.pack, fold_bn=args.fold_bn)
    if args.inspect:
        info = program.describe()
        info["output_shapes"] = info.pop("outputs")
        print(json.dumps(dict(interface, nodes=dict(Counter(s[0] for s in steps)), **info), ensure_ascii=False))
        return
    if os.environ.get("K200_GUARDED") != "1":
        p.error("Start via ./run -- python -m onnx_backend.resident")
    from k200.resident import Device
    with Device(args.device) as d:
        results, receipt = run_program(d, program, steps, args.repeat)
    validate(results, sig["outputs"], symbols)
    errors = {}
    if args.verify:
        from onnx.reference import ReferenceEvaluator
        expected = ReferenceEvaluator(model).run(None, feeds)
        for (name, actual), ref in zip(results.items(), expected, strict=True):
            require(actual.shape == ref.shape and actual.dtype == ref.dtype, f"{name}: output signature mismatch")
            np.testing.assert_allclose(actual, ref, rtol=args.rtol, atol=args.atol, equal_nan=False, err_msg=name)
            # Equal infinite logits may legitimately occur in attention debug outputs.
            finite = np.isfinite(ref)
            errors[name] = float(np.max(np.abs(actual[finite] - ref[finite]), initial=0))
    write_outputs(args.output, results)
    print(json.dumps(dict(receipt, output=str(args.output), max_abs_error=errors or None, **metadata),
                     ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, AssertionError, OverflowError, onnx.checker.ValidationError) as exc:
        sys.exit(f"onnx_backend.resident: {exc}")
