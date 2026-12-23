# Source from Bash. This only selects paths in the current shell.
export K200_HOME="${K200_HOME:-$HOME/k200}"
export XRE="${XRE:-$K200_HOME/sdk/xpu-4.33.0}"
export XDNN="${XDNN:-$K200_HOME/sdk/xdnn}"
export XTDK_DIR="${XTDK_DIR:-$K200_HOME/sdk/xtdk/xtdk-llvm15-ubuntu1604_x86_64}"
export LD_LIBRARY_PATH="$XRE/lib64:$XDNN/so:$K200_HOME/install/lib:$K200_HOME/build/llama/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$XRE/bin:$K200_HOME/install/bin:$PATH"
