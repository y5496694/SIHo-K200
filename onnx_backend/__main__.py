"""Run a trusted local ONNX tensor graph through PyTorch and optionally K200."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import helper


def tensor_spec(value):
    if not value.type.HasField("tensor_type"):
        raise ValueError(f"{value.name}: only tensor inputs and outputs are supported")
    t = value.type.tensor_type
    shape = [d.dim_value if d.HasField("dim_value") else d.dim_param or None
             for d in t.shape.dim] if t.HasField("shape") else None
    return dict(name=value.name, dtype=str(helper.tensor_dtype_to_np_dtype(t.elem_type)), shape=shape)


def signature(graph):
    constants = {init.name for init in graph.initializer}
    return dict(inputs=[tensor_spec(v) for v in graph.input if v.name not in constants],
                outputs=[tensor_spec(v) for v in graph.output])


def validate(values, specs, symbols):
    expected = {s["name"] for s in specs}
    if set(values) != expected:
        raise ValueError(f"Tensor names must be {sorted(expected)}, got {sorted(values)}")
    for s in specs:
        name, shape = s["name"], s["shape"]
        v = values[name]
        if str(v.dtype) != s["dtype"] or v.dtype.kind not in "fiubc":
            raise ValueError(f"{name}: expected numeric {s['dtype']}, got {v.dtype}")
        if shape is None:
            continue
        if v.ndim != len(shape):
            raise ValueError(f"{name}: expected {shape}, got {v.shape}")
        for actual, dim in zip(v.shape, shape):
            if isinstance(dim, str):
                dim = symbols.setdefault(dim, actual)
            if dim is not None and dim != actual:
                raise ValueError(f"{name}: expected {shape}, got {v.shape}")


def convert_model(model):
    from onnx2torch import convert
    # onnx2torch groups returned values by producer. Give selected split outputs,
    # constants and direct input outputs independent producers to preserve order.
    graph = model.graph
    direct = {node.output[0] for node in graph.node if len(node.output) == 1}
    names = {key for node in graph.node for key in node.output}
    names.update(v.name for v in [*graph.input, *graph.initializer])
    for index, output in enumerate(graph.output):
        if output.name in direct:
            continue
        name = f"k200_result_{index}"
        while name in names:
            name += "_"
        graph.node.append(helper.make_node("Identity", [output.name], [name]))
        names.add(name)
        output.name = name
    return convert(model).eval()


def write_outputs(path, results):
    # Preserve ONNX keys including 'file', which conflicts with numpy.savez().
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as d:
        staged = Path(d) / "result.npz"
        with ZipFile(staged, "w") as z:
            for key, value in results.items():
                with z.open(key + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, value, allow_pickle=False)
        os.link(staged, path)


def infer(args):
    import torch
    torch.set_num_threads(args.threads)
    onnx.checker.check_model(str(args.model))
    graph = onnx.load(args.model)
    sig = signature(graph.graph)
    with np.load(args.inputs, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    symbols = {}
    validate(values, sig["inputs"], symbols)
    expected = None
    if args.verify:
        from onnx.reference import ReferenceEvaluator
        expected = ReferenceEvaluator(graph).run(None, values)
    module = convert_model(graph)
    xs = [torch.from_numpy(values[s["name"]]) for s in sig["inputs"]]
    if args.device == "k200":
        from k200 import accelerate
        context = accelerate(**({} if args.min_macs is None else {"min_macs": args.min_macs}))
    else:
        context = nullcontext()
    times = []
    with torch.no_grad(), context as stats:
        for _ in range(args.repeat):
            start = perf_counter()
            y = module(*xs)
            times.append(round(perf_counter() - start, 6))
    counters = stats.snapshot() if stats is not None else None
    if args.device == "k200" and (not counters or counters["calls"] < 1):
        raise RuntimeError("No K200 call completed. Check the graph and --min-macs, or use --device cpu.")
    ys = [y] if isinstance(y, torch.Tensor) else y
    results = {s["name"]: t.detach().cpu().numpy() for s, t in zip(sig["outputs"], ys, strict=True)}
    validate(results, sig["outputs"], symbols)
    errors = {}
    if expected is not None:
        for (name, actual), reference in zip(results.items(), expected, strict=True):
            if actual.dtype.kind in "fc":
                np.testing.assert_allclose(actual, reference, rtol=args.rtol, atol=args.atol,
                                           equal_nan=False, err_msg=name)
                errors[name] = float(np.max(np.abs(actual - reference), initial=0))
            else:
                np.testing.assert_array_equal(actual, reference, err_msg=name)
                errors[name] = 0
    write_outputs(args.output, results)
    return dict(device=args.device, output=str(args.output), inference_s=times, k200=counters,
                outputs={k: list(v.shape) for k, v in results.items()}, max_abs_error=errors or None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inspect", action="store_true", help="Show tensor names, dtypes and shapes")
    p.add_argument("--inputs", type=Path, help="NPZ with keys matching model inputs")
    p.add_argument("--output", type=Path, help="New NPZ file")
    p.add_argument("--device", choices=("k200", "cpu"), default="k200")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--min-macs", type=int)
    p.add_argument("--verify", action="store_true", help="Check with ONNX ReferenceEvaluator")
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--atol", type=float, default=1e-3)
    args = p.parse_args(argv)
    if args.inspect:
        info = signature(onnx.load(args.model, load_external_data=False).graph)
    else:
        if not args.inputs or not args.output or args.output.suffix.lower() != ".npz":
            p.error("Use --inputs path.npz --output new-file.npz")
        if args.output.exists():
            p.error("--output already exists")
        if min(args.repeat, args.threads) <= 0 or (args.min_macs is not None and args.min_macs < 0):
            p.error("Use positive threads, repeats and nonnegative --min-macs")
        if not all(np.isfinite(v) and v >= 0 for v in (args.rtol, args.atol)):
            p.error("Pass nonnegative finite tolerances")
        info = infer(args)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
