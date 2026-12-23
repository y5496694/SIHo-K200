# Third-party components

The following items have their own terms. The SIHo name identifies this project. Product names refer to their respective owners.

## Runtime and compiler

- Install a working Kunlun Linux K200 driver and XRE 4.33.0 separately. The tested layout includes `XRE/bin/xpu_smi`, `XRE/include/xpu/runtime.h` and `XRE/lib64/libxpurt.so`.
- Use the KL1 XDNN ABI with `XDNN/include/xpu/xdnn.h` and `XDNN/so/libxpuapi.so`. The tested library is 60,728,800 bytes. The native build checks SHA-256 `e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5`.
- Optional KL1 kernel builds use XTDK 2.7.98.2 and additional sources. See [the 27B external file checklist](dense27/check-deps) and [35B requirements](qwen4_runner/README.md).
- See the [KunlunK200 project](https://github.com/UnagiDojyou/kunlunK200_lib) for additional KL1 SDK background. The specialized external launch pack is a separate dependency.
- The SDK, kernel driver, firmware, compiler, model files and prebuilt libraries are excluded.

## Components and notices

- The quantization integration contains patches for the KunlunK200 library. See [KunlunK200 MIT notice](LICENSES/KunlunK200-MIT.txt).
- The GGUF, GGML and llama.cpp integrations target external versions of [llama.cpp](https://github.com/ggml-org/llama.cpp). See [GGML MIT notice](LICENSES/ggml-MIT.txt).
- Python dependencies are listed in [requirements.lock](requirements.lock). Vulkan builds use the Khronos headers and glslang. Reference runs use Mesa Lavapipe. The CUDA-style compatibility headers implement a subset of the interface. No NVIDIA runtime is bundled.

## Models

Model owners set the terms for downloading, using and redistributing their weights. Check those terms separately. Optional examples include [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8) and [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning). Review the origin and permissions of any additional GGUF, checkpoint or LoRA before loading it.
