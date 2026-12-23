"""Build SD 1.5 module layouts and attach memory-mapped tensors directly."""
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import (
    AutoencoderKL, DEISMultistepScheduler, EulerDiscreteScheduler, MotionAdapter,
    UNet2DConditionModel, UNetMotionModel,
)
from safetensors.torch import load_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from media.models import BASE, BASE_REV, weights
from .checkpoint import load_component
from .ldm import load_ldm


def _assets(video, offline, checkpoint, overrides):
    if checkpoint is None and all(path is None for path in overrides.values()):
        return weights(video, offline)
    # An LDM file does not bundle a tokenizer or a scheduler. Keep these
    # pinned while avoiding a download of any supplied component weights.
    from huggingface_hub import snapshot_download
    files = ["tokenizer/*.json", "tokenizer/*.txt", "scheduler/scheduler_config.json",
             "text_encoder/config.json", "unet/config.json", "vae/config.json"]
    if checkpoint is None:
        for name, path in overrides.items():
            if path is None:
                files.append(("text_encoder" if name == "text" else name) + "/*.fp16.safetensors")
    base = Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=files, token=False,
                                  local_files_only=offline, max_workers=4))
    return weights(video, offline, base_dir=base)


def load(video: bool, offline: bool, *, text_weights=None, unet_weights=None, vae_weights=None,
         checkpoint=None, adapters=()):
    overrides = {"text": text_weights, "unet": unet_weights, "vae": vae_weights}
    base, adapter_path = _assets(video, offline, checkpoint, overrides)
    tokenizer = CLIPTokenizer.from_pretrained(base/"tokenizer", local_files_only=True)
    scheduler = DEISMultistepScheduler.from_pretrained(base/"scheduler", local_files_only=True)
    if video:
        scheduler = EulerDiscreteScheduler.from_config(
            scheduler.config, timestep_spacing="trailing", beta_schedule="linear"
        )
    cfg = CLIPTextConfig.from_pretrained(base/"text_encoder", local_files_only=True)
    # Metadata only. Allocating and filling several GB of random CPU weights
    # before copying the checkpoint can otherwise dominate video startup.
    with torch.device("meta"):
        text = CLIPTextModel(cfg)
        vae = AutoencoderKL.from_config(AutoencoderKL.load_config(base/"vae"))
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base/"unet"))

    states = {} if checkpoint is None else load_ldm(text, unet, vae, checkpoint)

    def attach(module, file, name, motion=None):
        if overrides[name] is not None:
            state = load_component(module, overrides[name])
        elif name in states:
            state = states.pop(name)
        else:
            state = load_file(str(file))
        if motion is not None:
            # The local checkpoint must be an ordinary 2-D U-Net. Only
            # the pinned adapter may add parameters for the temporal layers.
            with torch.device("meta"):
                module = UNetMotionModel.from_unet2d(module, MotionAdapter(), load_weights=False)
            state.update(load_file(str(motion)))
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()

    text = attach(text, base/"text_encoder/model.fp16.safetensors", "text")
    vae = attach(vae, base/"vae/diffusion_pytorch_model.fp16.safetensors", "vae")
    unet = attach(unet, base/"unet/diffusion_pytorch_model.fp16.safetensors", "unet", adapter_path)
    updates, report = {}, []
    if adapters:
        from .lora import load_adapters
        updates, report = load_adapters(text, unet, adapters)
    return SimpleNamespace(tokenizer=tokenizer, text_encoder=text, vae=vae, unet=unet, scheduler=scheduler,
                           updates=updates, lora_report=report)
