#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f "${K200_HOME:-$HOME/k200}/env.sh" ]]; then
    source "${K200_HOME:-$HOME/k200}/env.sh"
else
    source ../../scripts/sdk-env.sh
fi
run="${K200_LAUNCH_PACK:-${K200_HOME:-$HOME/k200}/k200-launch-pack-v1}"
base="$run/library"
dest="$PWD/build-lib"
case "${1:-}" in
    '') ;;
    candidate) dest="$dest/candidate" ;;
    *) printf 'usage: %s [candidate]\n' "$0" >&2; exit 2 ;;
esac
mkdir -p "$dest/tmp"
export TMPDIR="$dest/tmp"
cp -r "$base/src" "$dest/"
python3 - "$dest/src" "${1:-}" <<'PY'
from pathlib import Path
import sys
src=Path(sys.argv[1])
p=src/'q4-common-pack.h'
s=p.read_text()
key='        for(int c=0;c<n;++c)for(int b=0;b<blocks;++b){'
i=s.index(key,s.index('Pack(const unsigned char* raw'))
p.write_text(s[:i]+Path('fast-pack.inc').read_text()+s[i:])
# Reserve enough for the 2 x 8704 FFN rows up front. L3 can otherwise
# fragment when the first 16384-row QKV precedes the first FFN.
p=src/'q4-common.inc'
s=p.read_text()
if sys.argv[2]!='candidate':
    # Stream both halves of the FFN. The new down shape uses the same
    # 256x128 tiles, reductions and quantization as the original kernel.
    down='(n == 5120 && (k == 4352 || k == 6144)) || dense_output_shard(k, n));'
    assert s.count(down)==1
    s=s.replace(down,down.replace('k == 6144','k == 6144 || k == 8704'))
    # 12 interleaved Q/gate heads plus two K and two V heads on each PD.
    # Like 6144 and 8192 this shape is an exact multiple of 512.
    for token in ('a.n == 6144 || a.n == 8192', 'n == 6144 || n == 8192'):
        assert s.count(token)==1
        s=s.replace(token,token.replace('6144 ||', '6144 || '+('a.' if token.startswith('a.') else '')+'n == 7168 ||'))
    # Keep the five exact M128 projections opt-in. common_execute passes
    # padded dimensions, so require its original-shape check as well.
    guard='        s.gemm_owners_invalid_logged=true;return false;\n    }\n'
    assert s.count(guard)==1 and s.index(guard)>s.index('bool common_gemm_owners_enabled(')
    s=s.replace(guard,guard+'''    if(mode && !std::strcmp(mode,"1") && tiny_eligible && m==128 && mt==128 &&
       ((k==5120 && (n==8704 || n==8192 || n==7168 || n==4096 || n==4352)) ||
        (k==8704 && n==5120) || (k==6144 && n==2560)))return true;
''')
key='s.l3->reserve(partial_bytes)'
assert s.count(key)==1
p.write_text(s.replace(key,'s.l3->reserve(std::getenv("K200_D27_TP") ? std::max(partial_bytes, size_t(2)*8704*160*4) : partial_bytes)'))
if sys.argv[2]!='candidate':
    # The wide GEMM uses the standard activations and one scale row.
    # Only extend the peer copy, leaving the small encoder unchanged.
    p=src/'q4-activation.inc'
    s=p.read_text()
    key='!dense_small_batch(input.m)'
    assert s.count(key)==1
    p.write_text(s.replace(key,'(!dense_small_batch(input.m) && input.m!=64 && input.m!=128)'))
p=src/'q6-k.inc'
s=p.read_text()
i=s.index('std::vector<unsigned char> q6_pack(')
j=s.index('\n}',i)+2
p.write_text(s[:i]+Path('../../dense_fast/fast-q6.inc').read_text()+s[j:])
PY
extra_flags=()
if [[ "${1:-}" == candidate ]]; then
    patch -d "$dest" -p1 -F0 --batch < dense-tiles.patch
else
    python3 -B d27-patch.py "$dest/src"
    python3 -B d27-kernels.py "$base" "$dest"
    extra_flags+=("-DD27_KERNEL_DIR=\"$dest/kernels\"")
fi
g++ -O3 -mssse3 -std=c++17 "${extra_flags[@]}" -I"$dest/src" check-pack.cpp -o "$dest/check-pack"
"$dest/check-pack"
g++ -O3 -mssse3 -include tmmintrin.h -std=c++17 -DNDEBUG -fPIC -shared -Dkunlunk200_EXPORTS "${extra_flags[@]}" \
 -I"$base/include" -I"$XRE/include" -I"$XDNN/include" "$dest/src/k200.cpp" "$dest/src/q4-layout.cpp" \
 -Wl,-soname,libkunlunk200.so.0,-rpath,"$XRE/lib64:$XDNN/so" "$XDNN/so/libxpuapi.so" "$XRE/lib64/libxpurt.so" -ldl -o "$dest/libkunlunk200.so.0.new"
mv "$dest/libkunlunk200.so.0.new" "$dest/libkunlunk200.so.0"
ln -sf libkunlunk200.so.0 "$dest/libkunlunk200.so"
