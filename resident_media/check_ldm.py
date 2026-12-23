"""Offline SD 1.5 checkpoint checks. No K200 imports, model downloads or inference."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers.loaders.single_file_utils import (
    convert_ldm_clip_checkpoint, convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint,
)
from safetensors.torch import save_file

from .ldm import source_key
from .models import load


def components(pipe):
    return {"text": pipe.text_encoder, "unet": pipe.unet, "vae": pipe.vae}


def check_names(models):
    """Ensure the installed Diffusers converter puts every tensor back in place."""
    ldm = {}
    for name, model in models.items():
        for key, tensor in model.state_dict().items():
            src, extra = source_key(name, key)
            if src in ldm:
                raise ValueError(f"Duplicate parameter {src}")
            ldm[src] = tensor.view(tuple(tensor.shape) + extra)
    refs = {"text": convert_ldm_clip_checkpoint(ldm),
            "unet": convert_ldm_unet_checkpoint(ldm, models["unet"].config),
            "vae": convert_ldm_vae_checkpoint(ldm, models["vae"].config)}
    for name, model in models.items():
        state = model.state_dict()
        if state.keys() != refs[name].keys():
            raise ValueError(f"{name} keys differ from Diffusers")
        for key, tensor in state.items():
            ref = refs[name][key]
            if (ref.shape != tensor.shape or ref.data_ptr() != tensor.data_ptr()
                    or ref.stride() != tensor.stride() or ref.dtype != tensor.dtype):
                raise ValueError(f"Diffusers did not restore {name}.{key}")
    return ldm


def fixture(path, tensors, models):
    if path.suffix != ".safetensors" or path.exists() or path.is_symlink():
        raise ValueError("Supply a new local .safetensors path")
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "model.safetensors"
        save_file(tensors, str(candidate))
        candidate.chmod(0o600)
        for name, model in components(load(False, True, checkpoint=candidate)).items():
            state, expected = model.state_dict(), models[name].state_dict()
            if state.keys() != expected.keys():
                raise ValueError(f"Unexpected {name} keys")
            for key, tensor in expected.items():
                if (state[key].dtype != tensor.dtype or state[key].shape != tensor.shape
                        or not torch.equal(state[key].view(torch.uint8), tensor.view(torch.uint8))):
                    raise ValueError(f"Unexpected bytes in {name}.{key}")
        with candidate.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        size = candidate.stat().st_size
        os.link(candidate, path)
    return {"sha256": digest, "bytes": size, "byte_mismatches": 0}


def adapter_fixture(path):
    """A small deterministic projection test, not a trained visual style."""
    if path.suffix != ".safetensors" or path.exists() or path.is_symlink():
        raise ValueError("Supply a new local .safetensors path")
    generator = torch.Generator().manual_seed(1222)
    tensors = {}
    for prefix,width in (("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q",320),
                         ("lora_te_text_model_encoder_layers_0_self_attn_q_proj",768)):
        for suffix,shape in (("down",(64,width)),("up",(width,64))):
            tensors[prefix+".lora_"+suffix+".weight"] = (torch.randn(shape,generator=generator)*.025).half()
        tensors[prefix+".alpha"] = torch.tensor(32.)
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "test.safetensors"
        save_file(tensors, str(candidate))
        candidate.chmod(0o600)
        pipe = load(False, True, adapters=[(candidate,1.)])
        with candidate.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        os.link(candidate, path)
    return {"sha256":digest, "updates":pipe.lora_report}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, help="Also save a verified, local LDM copy of the cached SD 1.5 model")
    cli.add_argument("--adapter-fixture", type=Path, help="Also save small random LoRA test matrices")
    args = cli.parse_args()
    models = components(load(False, True))
    tensors = check_names(models)
    result = {"mapped": {name: len(mod.state_dict()) for name, mod in models.items()},
              "total": len(tensors), "diffusers_mapping_matches": True}
    if args.fixture:
        result["roundtrip"] = fixture(args.fixture.expanduser(), tensors, models)
    if args.adapter_fixture:
        result["adapter"] = adapter_fixture(args.adapter_fixture.expanduser())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
