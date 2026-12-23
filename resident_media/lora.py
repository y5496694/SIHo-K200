"""Load tensor-only SD 1.x LoRA adapters and merge them once on the K200."""
from dataclasses import dataclass
from math import isfinite, prod

from .checkpoint import validate_tensor, weight_file


@dataclass(frozen=True, eq=False)
class Update:
    down: object
    up: object
    factor: float

    def merge(self, device, weight):
        if not self.factor:
            return weight
        # Both projections and the residual remain on the target PD.
        # A [rank, Cin, H, W] Conv2d followed by [Cout, rank, 1, 1]
        # contracts over rank exactly like a flattened linear layer.
        rank = self.down.shape[0]
        columns = prod(weight.shape[1:])
        down = device.tensor(self.down).reshape(rank, columns)
        up = device.tensor(self.up).reshape(weight.shape[0], rank)
        delta = device.linear(up, device.transpose(down, (1,0)))
        if self.factor != 1.:
            delta = device.scale(delta, self.factor)
        return device.add(weight, delta.reshape(*weight.shape))


def _targets(text, unet):
    """Resolve names against existing layers rather than guessing underscore boundaries."""
    from torch import nn
    result = {}
    for network, model, prefixes in (("unet", unet, ("lora_unet_",)),
                                     ("text_encoder", text, ("lora_te_", "lora_te1_"))):
        for name, layer in model.named_modules():
            if (not isinstance(layer, (nn.Linear, nn.Conv2d)) or "motion_modules" in name.split(".")
                    or getattr(layer, "groups", 1) != 1):
                continue
            names = [network+"."+name] + [prefix+name.replace(".", "_") for prefix in prefixes]
            for key in names:
                if key in result:
                    raise ValueError(f"Ambiguous LoRA target {key}")
                result[key] = layer.weight
    return result


def _alpha(data, key, rank):
    info = data.get_slice(key)
    if (info.get_shape() not in ([], [1])
            or info.get_dtype() not in ("F16", "BF16", "F32", "F64", "I32", "I64")):
        raise ValueError(f"Expected a scalar alpha for {key}")
    return float(data.get_tensor(key).item()) / rank


def _shapes(weight, down, up):
    # Some files flatten 1x1 convolutions into 2-D matrices.
    rank = down[0] if down else 0
    if rank <= 0:
        return False
    out_dims = (weight.shape[0], rank)
    in_dims = (rank, *weight.shape[1:])
    if weight.ndim == 2:
        return down == in_dims and up == out_dims
    return ((down == in_dims or (in_dims[2:] == (1,1) and down == in_dims[:2]))
            and up in (out_dims, (*out_dims,1,1)))


def _read(path, gain, targets):
    from safetensors import safe_open
    updates = {}
    if not isfinite(gain):
        raise ValueError("Nonfinite LoRA scale")
    with safe_open(str(weight_file(path)), framework="pt", device="cpu") as data:
        unused = set(data.keys())
        for down_suffix, up_suffix in ((".lora_down.weight", ".lora_up.weight"),
                                       (".lora_A.weight", ".lora_B.weight"),
                                       (".lora.down.weight", ".lora.up.weight")):
            for down_key in sorted(k for k in unused if k.endswith(down_suffix)):
                name = down_key[:-len(down_suffix)]
                up_key, alpha_key = name+up_suffix, name+".alpha"
                param = targets.get(name)
                if param is None or param in updates or up_key not in unused:
                    raise ValueError(f"{path}: missing, duplicate or unsupported LoRA pair for {name}")
                down = tuple(data.get_slice(down_key).get_shape())
                up = tuple(data.get_slice(up_key).get_shape())
                if not _shapes(param, down, up):
                    raise ValueError(f"{path}: LoRA shapes {down}, {up} do not match {name} {tuple(param.shape)}")
                validate_tensor(data, down_key, down, path)
                validate_tensor(data, up_key, up, path)
                factor = gain
                if alpha_key in unused:
                    factor *= _alpha(data, alpha_key, down[0])
                    unused.remove(alpha_key)
                if not isfinite(factor) or abs(factor) > 3.402823466e38:
                    raise ValueError(f"{path}: invalid scaled alpha for {name}")
                updates[param] = Update(data.get_tensor(down_key), data.get_tensor(up_key), factor)
                unused.difference_update((down_key, up_key))
        if unused or not updates:
            raise ValueError(f"{path}: empty or unsupported LoRA, unexpected keys {sorted(unused)[:3]}")
    return updates


def load_adapters(text, unet, files):
    """Every key must resolve. Apply multiple files in command-line order."""
    targets = _targets(text, unet)
    merged, report = {}, []
    for path, gain in files:
        updates = _read(path, gain, targets)
        for param, update in updates.items():
            merged[param] = (*merged.get(param, ()), update)
        report.append(dict(scale=gain, layers=len(updates),
                           max_rank=max(up.down.shape[0] for up in updates.values())))
    return merged, report
