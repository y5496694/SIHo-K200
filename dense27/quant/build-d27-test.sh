#!/bin/bash
# Build only. Hardware tests must use the guarded launcher.
set -euo pipefail
cd "$(dirname "$0")"
home="${K200_HOME:-$HOME/k200}"
if [[ -f "${K200_HOME:-$HOME/k200}/env.sh" ]]; then
    source "$home/env.sh"
else
    source ../../scripts/sdk-env.sh
fi
run="${K200_LAUNCH_PACK:-${K200_HOME:-$HOME/k200}/k200-launch-pack-v1}"
prefix="$run/install"
fast="$PWD/build-lib"
old="$home/qwen4-4pd/experiments/sdnn-codex-v1"
start="$old/ko-mtp/startup-quality"
ggml="$home/dual"
test -f "$fast/libkunlunk200.so.0"
test -f ../build/startup.cpp
case "${1:-}" in
    '') target=check-d27; images=(quant wide ffn owner2 owner4 silu silu-short);;
    --qrows) target=check-qrows; images=(peak-short quant-short quant-compact);;
    --qcache) target=check-qcache; images=(quant qcache);;
    --qsingle) target=check-qsingle; images=(single-peak single-main single-residual);;
    *) echo "usage: $0 [--qrows|--qcache|--qsingle]" >&2; exit 2;;
esac
for kernel in "${images[@]}"; do
    test -s "$fast/kernels/d27-$kernel.bin"
    test -s "$fast/kernels/d27-$kernel.entry"
done
export TMPDIR="$fast/tmp"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -I. -I../build \
    -isystem "$prefix/include" -isystem "$XRE/include" -isystem "$XDNN/include" \
    -isystem "$ggml/src/llama/ggml/include" -isystem "$start/k8-lifetime-v2" -isystem "$old/expert" \
    -DKL_KERNEL_DIR="\"$prefix/lib/kunlunk200/kernels\"" "$target.cpp" ../build/startup.cpp \
    -Wl,--disable-new-dtags,-rpath,"$fast:$XRE/lib64:$XDNN/so:$ggml/build/llama/bin" \
    -L"$fast" -L"$XRE/lib64" -L"$XDNN/so" -L"$ggml/build/llama/bin" \
    -lkunlunk200 -lxpuapi -lxpurt -lggml-base -pthread -o "$fast/$target.new"
mv "$fast/$target.new" "$fast/$target"
