"""K200 latent diffusion with no host reads until the RGB output."""
from math import log, prod, sqrt
from time import perf_counter

import numpy as np
import torch

from .graph import Graph
from .parallel import Branches, Pair, VideoBranches
from .weights import prepare


def coefficients(scheduler, video):
    """Build scalar integration coefficients on the host, without model data.

    Each row describes input scaling, latent scaling, the current epsilon
    coefficient and the previous epsilon coefficient. The DEIS 2-step formula
    integrates linear interpolation in log noise-to-signal ratio.
    """
    config = scheduler.config
    if config.prediction_type != "epsilon":
        raise ValueError("Expected an epsilon predictor")
    if not video and (config.solver_order != 2 or config.algorithm_type != "deis"
                      or config.thresholding or config.solver_type != "logrho"):
        raise ValueError("Expected second-order log-rho DEIS")
    sigmas = scheduler.sigmas.tolist()
    result = []
    for i, (s, t) in enumerate(zip(sigmas, sigmas[1:])):
        if video:
            row = 1/sqrt(1+s*s), 1., t-s, 0.
        else:
            scale = 1/sqrt(1+t*t)
            first_order = (i == 0 or
                           (config.lower_order_final and i == len(sigmas)-2 and len(sigmas)-1 < 15))
            b = t-s
            if not first_order:
                prev = sigmas[i-1]
                b = (t*(log(t/prev)-1) - s*(log(s/prev)-1)) / log(s/prev)
            row = 1., sqrt(1+s*s)*scale, b*scale, (t-s-b)*scale
        result.append(row)
    return result


def integrate(device, x, eps, old, coeff):
    _, a, b, c = coeff
    y = device.add(x if a == 1 else device.scale(x, a), device.scale(eps, b))
    return device.add(y, device.scale(old, c)) if c else y


@torch.no_grad()
def generate(pipe, *, device, denoiser, prompt, seed, width, height,
             steps, frames, pack=True, guidance=7.5, score_mb=32, parallel_cfg=False,
             second_vae=None, cache=None, bundle=True, parallel_video=False,
             head_tiles=False, negative_prompt="", shared_text=False):
    """Generate one still or one clip. Only the final RGB values leave HBM."""
    video = frames > 1
    cfg = not video and guidance > 1
    if parallel_cfg and (not cfg or denoiser is device):
        raise ValueError("Parallel CFG requires image mode, guidance > 1, and distinct PDs")
    if parallel_video and (not video or denoiser is device):
        raise ValueError("Parallel video requires at least two frames and distinct PDs")
    if negative_prompt and not cfg:
        raise ValueError("A negative prompt requires an image and guidance > 1")
    if shared_text and not video:
        raise ValueError("Shared text keys and values require video mode")
    if second_vae is not None and (not video or second_vae is device):
        raise ValueError("Parallel VAE requires video mode and distinct PDs")
    started = perf_counter()
    scheduler = pipe.scheduler
    scheduler.set_timesteps(steps)
    schedule = coefficients(scheduler, video)
    # Fixed sinusoidal constants for all scheduler indices, no learned weights.
    times = pipe.unet.time_proj(scheduler.timesteps)
    shape = (4, frames, height//8, width//8)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    tok = pipe.tokenizer
    ids = tok([negative_prompt, prompt] if cfg else [prompt], padding="max_length",
              max_length=tok.model_max_length, truncation=True, return_tensors="np").input_ids
    length = ids.shape[-1]
    mask = torch.full((1,length,length), -1e4).triu(1)
    setup = perf_counter()

    updates = getattr(pipe, "updates", None)
    text_graph = Graph(device, score_mb*262144, pack, updates=updates)
    prepare("text", text_graph, pipe.text_encoder.text_model, cache=cache, bundle=bundle)
    text = text_graph.text(pipe.text_encoder.text_model, ids, device.tensor(mask))
    text_graph.clear()
    parallel = parallel_cfg or parallel_video
    d = device if parallel else denoiser
    if d is not device:
        text = d.peer(text)
    local_frames = (frames+1)//2 if parallel_video else frames
    if local_frames > 1 and not shared_text:
        text = d.concat([text]*local_frames, 0)
    d.sync()
    encoded = perf_counter()

    g = Graph(d, score_mb*262144, pack, head_tiles=head_tiles, updates=updates)
    tproj = d.tensor(times)
    x = d.scale(d.transpose(d.tensor(noise), (1,0,2,3)), float(scheduler.init_noise_sigma))
    both = prepare("unet", g, pipe.unet, peer=denoiser if parallel else None,
                   cache=cache, bundle=bundle)
    if parallel:
        # Replicate already packed weights directly, with no host staging.
        branches = VideoBranches(d, denoiser) if parallel_video else Branches(d, denoiser)
        g.weights = both
        g.d = branches
        if parallel_video:
            x = branches.split_frames(x)
            text = branches.replicate(text)
        else:
            text = branches.split(text)
        tproj = branches.replicate(tproj)
    state_device = g.d if parallel_video else d
    ready = perf_counter()
    before_loop = g.d.snapshot()
    old = None
    timings = []
    for i, coeff in enumerate(schedule):
        before = perf_counter()
        a = state_device.scale(x, coeff[0]) if coeff[0] != 1 else x
        if parallel_cfg:
            a = branches.replicate(a)
        elif cfg:
            a = d.concat([a, a], 0)
        eps = g.unet(pipe.unet, a, g.d.slice(tproj, 0, i, i+1), text, frames)
        if cfg:
            if parallel_cfg:
                neg, pos = eps.a, d.peer(eps.b)
            else:
                neg, pos = d.slice(eps, 0, 0, 1), d.slice(eps, 0, 1, 2)
            eps = d.add(d.scale(neg, 1-guidance), d.scale(pos, guidance))
        x = integrate(state_device, x, eps, old, coeff)
        old = eps
        state_device.sync()
        timings.append(round(perf_counter()-before, 4))
    after_loop = g.d.snapshot()
    if any(before_loop[k] != after_loop[k] for k in ("uploads", "readbacks")):
        raise RuntimeError("Host transfer during resident denoising loop")
    if parallel_video:
        x = branches.gather_frames(x, frames)
    x = d.scale(x, 1/pipe.vae.config.scaling_factor)
    # Only cross-attention stores tensors in g.kv. Count both replicas
    # for a split U-Net. This is payload, not a peak allocation counter.
    text_kv_bytes = sum(prod(t.shape)*4 for kv in g.kv.values() for t in kv)*(2 if parallel else 1)
    g.clear()
    del a, old, tproj, text, eps
    if d is not device:
        x = device.peer(x)
    denoised = perf_counter()

    vae = Graph(device, score_mb*262144, pack)
    mirrors = prepare("vae", vae, pipe.vae.post_quant_conv, pipe.vae.decoder,
                      peer=second_vae, cache=cache, bundle=bundle)
    rgb = []

    def decode(graph, latent):
        frame = graph.decode(pipe.vae, latent)
        return graph.d.transpose(graph.d.scale(frame, 127.5, 127.5), (0,2,3,1))

    def emit(frame):
        # The host handles final format conversion and file encoding only.
        data = frame.numpy()[0]
        if not np.isfinite(data).all():
            raise RuntimeError("Nonfinite RGB result")
        rgb.append(np.clip(data.round(), 0, 255).astype(np.uint8))

    if second_vae is not None:
        branches = Branches(device, second_vae)
        paired = Graph(branches, score_mb*262144, pack)
        paired.weights = mirrors
        for i in range(0, frames-1, 2):
            # Only the VAE is frame-independent. Keep all temporal UNet
            # attention above intact, including at the boundaries of pairs.
            left = device.slice(x, 0, i, i+1)
            right = second_vae.peer(device.slice(x, 0, i+1, i+2))
            output = decode(paired, Pair(left,right))
            emit(output.a)
            emit(output.b)
        paired.clear()
    for i in range(len(rgb), frames):
        latent = device.slice(x, 0, i, i+1) if video else x
        emit(decode(vae, latent))
    vae.clear()
    ended = perf_counter()
    return rgb, dict(setup_s=round(setup-started,3), text_s=round(encoded-setup,3),
                     denoiser_setup_s=round(ready-encoded,3), denoising_s=round(denoised-ready,3),
                     loop_calls=after_loop["calls"]-before_loop["calls"],
                     loop_head_blocks=g.head_blocks,
                     loop_text_kv_bytes=text_kv_bytes,
                     loop_peer_bytes=after_loop["peer_bytes"]-before_loop["peer_bytes"],
                     loop_uploads=after_loop["uploads"]-before_loop["uploads"],
                     loop_readbacks=after_loop["readbacks"]-before_loop["readbacks"], step_s=timings,
                     decode_s=round(ended-denoised,3), total_s=round(ended-started,3))
