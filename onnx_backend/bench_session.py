"""Compare fresh resident programs and a K200 session with changing inputs.

Both runs use the same ordered feeds. CPU ONNX reference evaluation is
independent of inference and is excluded from all measured intervals.
"""
import argparse
import json
import os
from statistics import median
from time import perf_counter

import numpy as np
from onnx.reference import ReferenceEvaluator

from . import session
from .fp16_examples import example
from .lower import compile_program, plan
from .program import require
from .promotion import promote_feeds, promote_model
from .workloads import CASES


FIXTURES = ("decoder", "boolean", "vision", "encoder")


def variant(name, original, index):
    """Vary only IDs, only a Boolean mask, image pixels, or encoder features."""
    feeds = dict(original)
    if name == "decoder":
        feeds["ids"] = (original["ids"] + 13*index) % 256
        feeds["pos"] = (original["pos"] + index) % 32
    elif name == "boolean":
        mask = original["mask"].copy()
        mask[:, :, 0, index % 4] = False
        feeds["mask"] = mask
    else:
        feeds["x"] = np.roll(original["x"], index, axis=-1)
    return feeds


def _compare(got, expected):
    largest = 0.
    for actual, ref in zip(got, expected, strict=True):
        require(actual.shape == ref.shape and actual.dtype == ref.dtype, "Output signature mismatch")
        np.testing.assert_allclose(actual, ref, rtol=.001, atol=.001, equal_nan=False)
        largest = max(largest, float(np.max(np.abs(actual - ref))))
    return largest


def measure(name, *, device, repeat, pack, fold_bn, promote):
    require(name in FIXTURES and repeat >= 2, "Expected a known fixture and two or more measured calls")
    source, original = example(name) if promote else CASES[name]()
    net, info = promote_model(source) if promote else (source, None)
    steps = plan(net)
    reference = ReferenceEvaluator(net)
    requests = [variant(name, original, i) for i in range(repeat + 1)]

    def execution(feeds):
        return promote_feeds(feeds, info["source_inputs"], {}) if promote else feeds

    expected = [reference.run(None, execution(f)) for f in requests]
    require(not np.array_equal(expected[0][0], expected[1][0]), "Fixture did not change the output")
    errors, fresh, reused, kernel = [], [], [], []
    uploads = []
    # Keep the same context and allocator for the entire fresh-program
    # baseline. Include specialization, setup, input and output transfers.
    with session._open_device(device) as d:
        for feeds, ref in zip(requests, expected, strict=True):
            before = d.snapshot()
            start = perf_counter()
            program = compile_program(net, steps, execution(feeds), pack, fold_bn=fold_bn)
            results, _ = program.run(d, 1)
            del program
            fresh.append(perf_counter() - start)
            end = d.snapshot()
            require(not end["device_failed"] and not end["live_bytes"], "Baseline retained K200 tensors")
            uploads.append(end["host_to_card_bytes"] - before["host_to_card_bytes"])
            errors.append(_compare(list(results.values()), ref))

    first = None
    with session.InferenceSession(source.SerializeToString(), device=device, pack=pack,
                                  fold_bn=fold_bn, promote=promote) as runner:
        for i, (feeds, ref) in enumerate(zip(requests, expected, strict=True)):
            start = perf_counter()
            values = runner.run(None, feeds)
            reused.append(perf_counter() - start)
            record = runner.last_run
            if not i:
                first = record
                if pack and name != "boolean":
                    require(record["weight_ops"].get("pack", 0) > 0, "Missing weight packing")
                if fold_bn and name == "vision":
                    require(record["rewrites"].get("conv_batchnorm") == 1, "Missing BN fold")
            require(record["preparations"] == 1 and record["cache_hit"] == bool(i),
                    "Unexpected specialization")
            require(not i or not any(record["setup"].values()), "Repeated static setup")
            require(record["live_bytes"] == first["live_bytes"], "Persistent HBM grew")
            # All four fixtures use FP32 data, 0/1 masks or int32 token
            # buffers on the wire, including explicitly promoted FP16 feeds.
            input_bytes = sum(t.size * 4 for t in feeds.values())
            require(record["inputs"]["host_to_card_bytes"] == input_bytes and
                    uploads[i] == first["setup"]["host_to_card_bytes"] + input_bytes,
                    "Unexpected host upload count")
            kernel.append(record["inference_s"])
            errors.append(_compare(values, ref))
        end = runner.clear_cache()
        require(not end["live_bytes"] and not end["reserved_bytes"] and not end["device_failed"],
                "K200 allocations were not released")
    return dict(workload=name, pd=device, packed=pack, fold_bn=fold_bn, promoted=promote,
                warmups=1, repeat=repeat, fresh_first_s=fresh[0], session_first_s=reused[0],
                fresh_median_s=median(fresh[1:]), session_median_s=median(reused[1:]),
                speedup=median(fresh[1:])/median(reused[1:]), kernel_median_s=median(kernel[1:]),
                fresh_upload_bytes=uploads[0], warm_upload_bytes=input_bytes,
                saved_upload_bytes=uploads[0]-input_bytes, weight_ops=first["weight_ops"],
                input_ops=first["input_ops"], rewrites=first["rewrites"],
                resident_bytes=first["live_bytes"], preparations=record["preparations"],
                inference=record["inference"], max_abs_error=max(errors), released=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("workload", nargs="?", choices=FIXTURES)
    parser.add_argument("--device", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=7, help="Measured calls after one warm-up")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--fold-bn", action="store_true")
    parser.add_argument("--promote", action="store_true", help="Use half-storage fixtures widened to FP32")
    args = parser.parse_args(argv)
    if os.getenv("K200_GUARDED") != "1" or not 2 <= args.repeat <= 1000:
        parser.error("Use ./run -- python -m onnx_backend.bench_session --repeat 2..1000")
    for name in ((args.workload,) if args.workload else FIXTURES):
        report = measure(name, device=args.device, repeat=args.repeat, pack=args.pack,
                         fold_bn=args.fold_bn, promote=args.promote)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
