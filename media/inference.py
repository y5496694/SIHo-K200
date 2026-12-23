
import torch
from diffusers import (
    AnimateDiffPipeline,
    EulerDiscreteScheduler,
    MotionAdapter,
    StableDiffusionPipeline,
)
from safetensors.torch import load_file

from .models import weights


def load_pipeline(video: bool, offline: bool, device: str, base_dir=None):
    base, adapter_path = weights(video, offline, base_dir)
    # Use fp16 on disk and float32 in memory on this AVX2 host.
    variant = "fp16" if any((base / "unet").glob("*.fp16.safetensors")) else None
    kwargs = dict(torch_dtype=torch.float32, variant=variant, local_files_only=True,
                  use_safetensors=True)
    if video:
        adapter = MotionAdapter()
        adapter.load_state_dict(load_file(str(adapter_path)), strict=True)
        pipe = AnimateDiffPipeline.from_pretrained(base, motion_adapter=adapter, **kwargs)
        pipe.scheduler = EulerDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear"
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(base, **kwargs)
    # XDNN consumes contiguous OIHW weights. Avoid repacking on every step.
    # Use channels-last for the standalone CPU path.
    for model in (pipe.unet, pipe.vae):
        model.eval()
        if device == "cpu":
            torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    return pipe
