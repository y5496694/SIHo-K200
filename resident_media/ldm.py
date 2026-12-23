"""Strict CompVis SD 1.x single-file weights for the fixed SD 1.5 graph.

Map the expected Diffusers schema back to source names. We never infer a
graph or run source code from a checkpoint. All conversions are views.
"""
from .checkpoint import validate_tensor, weight_file


_UNET = {
    "conv_in": "input_blocks.0.0", "conv_norm_out": "out.0", "conv_out": "out.2",
    "time_embedding.linear_1": "time_embed.0", "time_embedding.linear_2": "time_embed.2",
}
_RESNET = {
    "norm1": "in_layers.0", "conv1": "in_layers.2", "time_emb_proj": "emb_layers.1",
    "norm2": "out_layers.0", "conv2": "out_layers.3", "conv_shortcut": "skip_connection",
}
_VAE_ATTN = {
    "group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out",
}
_CLIP = "cond_stage_model.transformer."
_POSITIONS = _CLIP + "text_model.embeddings.position_ids"


def _unet(name):
    layer, suffix = name.rsplit(".", 1)
    if layer in _UNET:
        return _UNET[layer] + "." + suffix
    if name.startswith("mid_block."):
        _, kind, index, tail = name.split(".", 3)
        target = f"middle_block.{2*int(index) if kind == 'resnets' else 1}"
    else:
        side, block, kind, index, tail = name.split(".", 4)
        # SD 1.5 has two residual layers per down block and three per up
        # block. The first up block lacks spatial attention.
        if side == "down_blocks":
            if kind == "downsamplers":
                return f"input_blocks.{3*int(block)+3}.0.op.{suffix}"
            target = f"input_blocks.{3*int(block)+1+int(index)}"
        elif side == "up_blocks":
            if kind == "upsamplers":
                lane = 1 if block == "0" else 2
                return f"output_blocks.{3*int(block)+2}.{lane}.conv.{suffix}"
            target = f"output_blocks.{3*int(block)+int(index)}"
        else:
            raise ValueError(f"Unexpected SD 1.5 U-Net layer {name}")
        target += ".0" if kind == "resnets" else ".1"
    if kind == "resnets":
        tail = _RESNET[tail.rsplit(".", 1)[0]] + "." + suffix
    elif kind != "attentions":
        raise ValueError(f"Unexpected SD 1.5 U-Net layer {name}")
    return target + "." + tail


def _vae(name):
    # The VAE's output projection, Q, K and V use 1x1 weights in LDM.
    if ".mid_block.attentions." in name:
        side, module = name.split(".mid_block.attentions.0.")
        layer, suffix = module.rsplit(".", 1)
        target = f"{side}.mid.attn_1.{_VAE_ATTN[layer]}.{suffix}"
        return target, (1, 1) if suffix == "weight" and layer != "group_norm" else ()
    if ".mid_block.resnets." in name:
        side, module = name.split(".mid_block.resnets.")
        index, tail = module.split(".", 1)
        name = f"{side}.mid.block_{int(index)+1}.{tail}"
    elif name.startswith(("encoder.down_blocks.", "decoder.up_blocks.")):
        side, _, block, kind, index, tail = name.split(".", 5)
        if side == "encoder":
            target = f"encoder.down.{block}"
        else:
            target = f"decoder.up.{3-int(block)}"
        if kind == "resnets":
            name = f"{target}.block.{index}.{tail}"
        elif kind in ("downsamplers", "upsamplers"):
            name = f"{target}.{kind[:-2]}.{tail}"
        else:
            raise ValueError(f"Unexpected SD 1.5 VAE layer {name}")
    return name.replace(".conv_norm_out.", ".norm_out.").replace(".conv_shortcut.", ".nin_shortcut."), ()


def source_key(component, name):
    """Return the LDM name and additional source dimensions, if any."""
    if component == "text":
        return _CLIP + name, ()
    if component == "unet":
        return "model.diffusion_model." + _unet(name), ()
    if component == "vae":
        key, suffix = _vae(name)
        return "first_stage_model." + key, suffix
    raise ValueError(f"Unknown SD component {component}")


def _check_metadata(data, names, path):
    """Allow only the known non-parameter tensors in pruned SD checkpoints."""
    if _POSITIONS in names:
        entry = data.get_slice(_POSITIONS)
        if (entry.get_shape() != [1, 77] or entry.get_dtype() not in ("I32", "I64", "F16", "BF16", "F32")
                or data.get_tensor(_POSITIONS).tolist() != [list(range(77))]):
            raise ValueError(f"{path}: unsupported CLIP position IDs")
        names.remove(_POSITIONS)
    for key in ("model_ema.decay", "model_ema.num_updates"):
        if key in names:
            info = data.get_slice(key)
            if info.get_shape() not in ([], [1]) or info.get_dtype() not in (
                    "F16", "BF16", "F32", "F64", "I32", "I64"):
                raise ValueError(f"{path}: unsupported {key} metadata")
            names.remove(key)


def load_ldm(text, unet, vae, path):
    from safetensors import safe_open
    models = {"text": text, "unet": unet, "vae": vae}
    expected = {}
    for component, model in models.items():
        for name, tensor in model.state_dict().items():
            key, suffix = source_key(component, name)
            if key in expected:
                raise ValueError(f"Duplicate LDM mapping for {key}")
            expected[key] = component, name, tuple(tensor.shape), suffix
    with safe_open(str(weight_file(path)), framework="pt", device="cpu") as data:
        keys = set(data.keys())
        _check_metadata(data, keys, path)
        if keys != expected.keys():
            missing, extra = expected.keys() - keys, keys - expected.keys()
            raise ValueError(f"{path}: expected a complete SD 1.5 LDM checkpoint. "
                             f"Missing {sorted(missing)[:3]}, unexpected {sorted(extra)[:3]}")
        for key, (_, _, shape, suffix) in expected.items():
            validate_tensor(data, key, shape + suffix, path)
        states = {name: {} for name in models}
        for key, (component, name, shape, _) in expected.items():
            states[component][name] = data.get_tensor(key).view(shape)
    return states
