"""Standalone resident FX transformer checks. Run through ./run on one K200 PD."""
from argparse import ArgumentParser
import json
from statistics import median

import torch
from torch import nn

from k200.solo_torch import bridge


# Per pass, each decoder layer has two attentions (four BMM operations)
# and eight projections. The full transformer adds one encoder layer.
COUNTS = {"decoder_layer": (4, 8), "transformer_decoder": (8, 16), "transformer": (10, 20)}


def models(name):
    common = dict(d_model=128, nhead=4, dim_feedforward=256, dropout=.1)
    if name == "decoder_layer":
        layer = nn.TransformerDecoderLayer(**common, norm_first=True, bias=False)
        return layer, [
            ((torch.randn(17, 2, 128), torch.randn(29, 2, 128)), {}),
            ((torch.randn(23, 128), torch.randn(33, 128)), {
                "tgt_mask": torch.ones(23, 23, dtype=torch.bool).triu(1),
                "memory_mask": torch.ones(23, 33, dtype=torch.bool).triu(1),
                "tgt_is_causal": True, "memory_is_causal": True,
            }),
        ]
    if name == "transformer_decoder":
        layer = nn.TransformerDecoderLayer(**common, batch_first=True, activation="gelu")
        # Per-head additive biases and padding are independent of the boolean
        # target masks. Keep at least one visible key in each row.
        memory_mask = torch.randn(8, 19, 31) * .2
        memory_mask[:, ::2, 5] = -torch.inf
        memory_pad = torch.zeros(2, 31)
        memory_pad[0, 25:] = -torch.inf
        tgt_pad = torch.zeros(2, 19, dtype=torch.bool)
        tgt_pad[1, 16:] = True
        return nn.TransformerDecoder(layer, 2, nn.LayerNorm(128)), [
            ((torch.randn(3, 11, 128), torch.randn(3, 37, 128)), {}),
            ((torch.randn(2, 19, 128), torch.randn(2, 31, 128)), {
                "tgt_mask": torch.ones(19, 19, dtype=torch.bool).triu(1),
                "memory_mask": memory_mask, "tgt_key_padding_mask": tgt_pad,
                "memory_key_padding_mask": memory_pad,
            }),
        ]
    if name == "transformer":
        model = nn.Transformer(**common, batch_first=True, num_encoder_layers=1, num_decoder_layers=2)
        return model, [
            ((torch.randn(2, 32, 128), torch.randn(2, 16, 128)), {}),
            ((torch.randn(3, 27, 128), torch.randn(3, 13, 128)), {
                "src_mask": torch.ones(27, 27, dtype=torch.bool).triu(1),
                "tgt_mask": nn.Transformer.generate_square_subsequent_mask(13),
                "memory_mask": torch.ones(13, 27, dtype=torch.bool).triu(8),
                "src_is_causal": True, "tgt_is_causal": True,
            }),
        ]
    raise ValueError(f"Unknown model {name}")


@torch.no_grad()
def compare(name, device, target, repeat, pack=True):
    torch.manual_seed(302)
    model, batches = models(name)
    model.eval()
    refs = [model(*args, **kwargs) for args, kwargs in batches]
    errors = []
    with bridge(device, pack=pack) as runs:
        if target == "cuda":
            model.cuda()
        else:
            model.to(target)
        for _ in range(repeat):
            for (args, kwargs), ref in zip(batches, refs):
                x = tuple(t.to(target) for t in args)
                kw = {k: v.to(target) if torch.is_tensor(v) else v for k, v in kwargs.items()}
                out = model(*x, **kw)
                if out.shape != ref.shape or not torch.isfinite(out).all():
                    raise AssertionError((name, out.shape, ref.shape))
                err = float(torch.linalg.vector_norm(out-ref) / torch.linalg.vector_norm(ref).clamp_min(1e-7))
                if not err < .02:
                    raise AssertionError((name, err))
                errors.append(err)
                if len(runs) != len(errors):
                    raise AssertionError("Missing resident inference receipt")
                receipt = runs[-1]
                delta = receipt["inference"]
                if delta["calls"] <= 0 or any(delta[k] for k in
                        ("host_to_card_bytes", "card_to_host_bytes", "peer_bytes")):
                    raise AssertionError((name, delta))
                # All data tensors, including bool masks, arrive on the PD as FP32.
                inputs = sum(4*t.numel() for t in (*args, *kwargs.values()) if torch.is_tensor(t))
                if receipt["input_bytes"] != inputs or receipt["output_bytes"] != ref.nbytes:
                    raise AssertionError((name, receipt, inputs, ref.nbytes))
    return dict(model=name, logical_device=target, packed=pack, passes=len(runs),
                max_relative_l2=max(errors), median_s=median(r["inference_s"] for r in runs),
                first=runs[0], last=runs[-1])


def check_stats(result, stats):
    bmm, linear = COUNTS[result["model"]]
    passes = result["passes"]
    ops = stats["ops"]
    packed = result["packed"]
    if (stats["device_failed"] or stats["live_bytes"] or stats["readbacks"] != passes
            or ops.get("bmm") != bmm * passes
            or ops.get("linear_packed" if packed else "linear") != linear * passes
            or ops.get("pack_int16", 0) != (linear if packed else 0)):
        raise AssertionError((result, stats))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=", ".join(COUNTS))
    parser.add_argument("--target", choices=("cuda", "vulkan", "both"), default="both")
    parser.add_argument("--pd", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or any(name not in COUNTS for name in args.names):
        parser.error("Supply a positive repeat count and valid model names")
    torch.set_num_threads(1)
    from k200.resident import Device
    for name in args.names or COUNTS:
        for target in (("cuda", "vulkan") if args.target == "both" else (args.target,)):
            with Device(args.pd) as d:
                result = compare(name, d, target, args.repeat, pack=not args.raw)
                d.sync()
                result["stats"] = d.snapshot()
                check_stats(result, result["stats"])
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
