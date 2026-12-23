# SIHo - K200 setup

The [development archive](../history/README.md) includes Korean notes and CSV measurements from 939 monitored runs. Run `python3 -B history/verify.py` at the project root to check the data and recompute selected results without a card or model.

This is a single-card inference backend for the Baidu Kunlun K200 (KL1). The tested board exposes two processing devices (PDs) with 8,064 MiB of HBM each. The host handles loading, orchestration and I/O. In `solo` mode supported model operators run on the card. Unsupported operations return an error.

The project code and documentation by SIHo are distributed under the [MIT License](../LICENSE). See [third-party notices](../THIRD_PARTY.md) for external components.

## Build the core

Use Ubuntu 24.04 on x86-64 with Python 3.12 and a working Kunlun driver. Obtain the [vendor dependencies](../THIRD_PARTY.md) separately. The repository contains no model weights or driver installer.

```bash
git clone https://github.com/y5496694/SIHo-K200.git
cd SIHo-K200
sudo apt-get install build-essential python3.12-venv python3.12-dev xxd \
  libvulkan-dev mesa-vulkan-drivers glslang-tools
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
export K200_HOME="$HOME/k200"
export SDK=/usr
source scripts/sdk-env.sh
make doctor
make -j2 core
make offline
./k200ctl status
```

The default [SDK environment](../scripts/sdk-env.sh) looks in `$K200_HOME/sdk/xpu-4.33.0` and `$K200_HOME/sdk/xdnn`. Set `XRE` and `XDNN` before sourcing it if needed. A trusted `$K200_HOME/env.sh` takes precedence in the launch scripts when present. Keep these settings consistent. `SDK` points at the Vulkan prefix containing `bin`, `include`, `lib` and `share`. Set it in each shell. Without it, the build expects `.vk/usr`.

`make core` builds the native C and Python bindings plus the CUDA host API and Vulkan compute adapters. CUDA applications must be rebuilt for the supported headers. Only the documented SPIR-V patterns can be imported. Existing GPU binaries cannot run unchanged.

## Try one small model

The first command downloads a pinned Qwen2.5 0.5B snapshot and verifies its hashes. The dry run checks the prompt without opening a device.

```bash
.venv/bin/python -B -m resident_llm.fetch
.venv/bin/python -B -m resident_llm 'What is 13 + 29?' --tokens 12 --dry-run
./k200ctl solo small 'What is 13 + 29?' --tokens 12 --json
```

For another local safetensors model, inspect its architecture first.

```bash
.venv/bin/python -B -m resident_llm.local --model /path/to/model --inspect --context 2048
./k200ctl solo hf --model /path/to/model 'Hello' --tokens 32
```

Image and video generation can download additional models on first use. Use `--offline` after populating the cache. Pick a new filename for each run.

```bash
./k200ctl solo image --prompt 'A sailboat at sunrise' --width 320 --height 320 --output boat.png
./k200ctl solo video --prompt 'Waves on a beach' --width 384 --height 256 \
  --frames 12 --fps 6 --parallel-video --head-tiles --shared-text --output coast.mp4
```

Run a single workload at a time. Stop the local chat server before running another command. With the small model downloaded, `./k200ctl check` and `./k200ctl solo check` run hardware tests sequentially when invoked one after the other.

## Optional engines

The [27B](../dense27/README.md) and [35B](../qwen4_runner/README.md) targets require a matching external stack including model-specific KL1 sources, GGML libraries and startup code. These files are not provided by a generic llama.cpp checkout. The separate `make check-quantize` tests require the GGML shared library documented in [the converter guide](../dense_quantize/README.md). Run `./dense27/check-deps` before `make dense27`. Use `make strict` for the dedicated 35B runner. The 35B path streams expert weights from host memory. The separate [hybrid runner](../llm/README.md) also uses CPU operators.

The 27B runner supports a 4,096-token FP32 context. Q8 KV allows up to 16,384 tokens for a continuing chat. Model-specific MTP weights are required for `--lookup`. For a 16K saved document, use `--mtp 0` and omit `--lookup`. Count chat formatting and generation budget against the limit. Quantized KV and `--fast-prefill` can change generated text. Document snapshots contain unencrypted tokens and state. Keep them in a private directory and only use trusted files you created.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing prerequisites | Run `make doctor`. To test only the launcher and guard use `make check-guard`. CUDA mock tests use `make check-cuda`. Vulkan tests use `make check-vulkan` with Mesa Lavapipe. |
| XDNN checksum mismatch | Verify the exact KL1 library in [third-party notes](../THIRD_PARTY.md). A different ABI can invalidate the results. |
| Device unavailable | Run `python3 scripts/doctor.py --runtime` and `./k200ctl status`. Check `/proc/xpu`, XRE's `xpu_smi`, PCIe root-port AER counters, Intel coretemp and device permissions. |
| Busy or inaccessible lock | Stop other workloads first. Ensure all processes share one writable `K200_HOME`. |
| Guard abort | Inspect the latest local `guard-logs/` entry for link, queue, reset or temperature changes. The project stops at 72°C for die/HBM or 75°C for CPU. |
| Memory exhausted | Reduce model size, context length, frame count or resolution. Stop other card users. |
| Missing model | Run the appropriate fetch step once, or set a supported local model path. Check its license and required disk space first. |

The release omits machine logs and private model fixtures. Hardware figures in the [project overview](../README.md) describe the development machine. Some tests skip when optional files are absent.
