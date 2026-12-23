#!/usr/bin/env python3
"""Build the additional Dense27 KL1 kernels in this runtime's own build directory."""
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
vendor, dest = (Path(p).resolve() for p in sys.argv[1:])
sdk = Path(os.environ['XTDK_DIR'])
resource = sdk / 'lib/clang/10.0.1'
kernels = vendor / 'kernels'
gen, out = dest / 'generated', dest / 'kernels'
for directory in (gen, out):
    directory.mkdir(exist_ok=True, parents=True)
for name, target in [('common-q4', kernels / 'common-q4'),
                     ('source', kernels / 'common-q4/source'),
                     ('common-feed.h', kernels / 'common-q4/common-feed.h')]:
    link = gen / name
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target)
env = dict(os.environ, LD_LIBRARY_PATH=f'{sdk}/shlib:{sdk}/lib')

def replace(src, before, after, count=1):
    if src.count(before) != count:
        raise RuntimeError('Unexpected KL1 kernel revision at ' + repr(before))
    return src.replace(before, after)

def build(name, source, sd=False):
    if sd:
        # The SDK's xfence_unlock expands to two statements. A bare
        # conditional guards only the fence and can double-unlock an
        # engine. Check generated code before it reaches the compiler.
        code = re.sub(r'/\*.*?\*/|//[^\n]*', ' ', source, flags=re.S)
        for match in re.finditer(r'\bxfence_unlock\s*\(', code):
            before = re.split(r'[;{}]', code[:match.start()])[-1]
            # A for (...) header or an if with an initializer can
            # contain semicolons. Its final ')' still marks a bare body.
            if before.rstrip().endswith(')') or re.search(r'\b(if|else|while|for|do)\b', before):
                raise RuntimeError(f'Use braces around conditional xfence_unlock in {name}')
    path = gen / (name + '.xpu')
    path.write_text(source)
    log = out / (name + '.log')
    with log.open('w') as f:
        cmd = ['bash', vendor / 'cmake/compile-native.sh', path, out]
        if subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(log.read_text()[-2400:])
    cmd = [sdk / 'bin/clang-10', '-std=c++11', '-O2', '-fno-builtin', '-mcpu=xpu',
           '--xpu-device-only', '-resource-dir', resource, '-I'+str(resource / 'include'),
           '-I'+str(out / 'stubs'), '-I'+str(gen), '-S', path, '-o', '-']
    asm = subprocess.check_output(cmd, env=env, text=True)
    (out / (name + '.s')).write_text(asm)
    frames = [int(x) for x in re.findall(r'addi\s+sp,\s*sp,\s*-(\d+)', asm)]
    limit = int(re.search(r'addi\s+sp,\s*zero,\s*(\d+)', asm)[1])
    sym = (out / (name + '.entry')).read_text().strip()
    size = (out / (name + '.bin')).stat().st_size
    padded = (1 + (size + 255) // 256) * 256
    print(f'{name} size={size} padded={padded} stack_sum={sum(frames)} limit={limit} entry={sym}')
    symbol = name.replace('-', '_')
    if (symbol not in sym or (not sd and symbol != sym) or size == 0 or padded > 8192 or
            not frames or sum(frames) >= limit or sum(frames) > 13 * 1024):
        raise RuntimeError(f'KL1 bounds or entry mismatch for {name}')

def ffn():
    # Retain the SDK tile engine and all fences. Concatenate only the
    # logical tile sequence, using each projection's own weights and scales.
    s = (kernels / 'kunlun-dense-tile-stream.xpu').read_text()
    s = replace(s, 'const unsigned short * scales, int rows, int n, int k, int nt, int kt) {',
                '''const unsigned short * scales, int rows,
        _global_ptr_ float *upper, _global_ptr_ const int8_t *other, _global_ptr_ const unsigned short *more) {
    constexpr int n=8704,k=5120,nt=256,kt=128;''')
    s = replace(s, 'const int tiles = (n / nt + stride - 1 - rank) / stride;',
                'const int tiles = 2*n / nt / 4;')
    s = replace(s, 'const int n0 = tile * nt;', '''const bool second=tile>=34;
        const int n0 = (tile-(second?34:0))*nt;''')
    s = replace(s, 'common_w_dma(weights,', 'common_w_dma(second?other:weights,')
    s = replace(s, 'common_s_dma(scales,', 'common_s_dma(second?more:scales,')
    s = replace(s, 'gptr_f32(output,', 'gptr_f32(second?upper:output,')
    i = s.index('__global__ void dense_tile_stream')
    j = s.index('    const int core = core_id();', i)
    s = s[:i] + '''__global__ void d27_ffn(float *out,const int8_t *a,const int8_t *w,
        const unsigned short *scales,const float *row_scale,float *up,const int8_t *uw,
        const unsigned short *us,int rows){
    if(core_num()!=8 || cluster_num()!=4 || rows<2 || rows>8)return;
    constexpr int nt=256,k=5120;
    const int row_base=6*4*rows*16;
''' + s[j:]
    s = replace(s, '(out, w, scales, rows, n, k, nt, kt);', '(out,w,scales,rows,up,uw,us);', 8)
    s = replace(s, '        for (int off = ', '        #pragma clang loop unroll(disable)\n        for (int off = ')
    s = replace(s, '    bool held = false;', '    bool held = false; int index=0, tile=rank, slot=0;')
    s = replace(s, '        const int tile = rank + (tile_segment / groups) * stride;', '')
    s = replace(s, '        const int g = tile_segment % groups;', '        const int g = index;')
    s = replace(s, '        if (Core >= 6 && !last) continue;',
                '        index=last?0:g+1; if(last)tile+=stride; if (Core >= 6 && !last) continue;')
    return replace(s, '        const int scale_slot = tile_segment % scale_faces;',
                   '        const int scale_slot=slot;slot=slot==2?0:slot+1;')

def owner(parts):
    wrapper = (kernels / 'kunlun-common-combo4-owners.xpu').read_text()
    header = (kernels / 'common-q4/gemm-m128-owners.h').read_text()
    s = replace(wrapper, '#include "common-q4/gemm-m128-owners.h"', header)
    s = replace(s, '#define K_PARTS 4', f'#define K_PARTS {parts}')
    s = replace(s, 'common_q4_combo4_owners', f'd27_owner{parts}')
    key = ' const int local_nc='
    s = replace(s, key, ''' if(!((kp==5120 && (np==8704 || np==7168 || np==4096 || np==4352)) ||
       (K_PARTS==4 && kp==8704 && np==5120) || (kp==6144 && np==2560)))return;
''' + key)
    s = replace(s, 'template<int cid>', (root / 'd27-finish.inc').read_text() + 'template<int cid>')
    return replace(s, 'q40_finish(128,32,owners_acc,owners_row_scale,4)', 'd27_finish4()')

def head(two_rows):
    # Specialize only the paired head shapes. Each N128 x K512 scale
    # panel is a single contiguous FP16 transfer into the usual 8 KiB
    # FP32 scale slot. The SDK's engine schedule and all fences stay intact.
    window, pitch, rows = (64, 128, 2) if two_rows else (160, 64, 1)
    name = 'd27_head_duo' if two_rows else 'd27_head_compact'
    s = (kernels / 'kunlun-common-gemv-pair-preaddr-nmajor.xpu').read_text()
    s = replace(s, '#include "common-q4/gemv-pair-preaddr.h"',
                (kernels / 'common-q4/gemv-pair-preaddr.h').read_text())
    s = replace(s, 'common_q4_gemv_pair_preaddr_nmajor', name)
    s = replace(s, '#define COMMON_LAYOUT 1', '#define COMMON_LAYOUT 2')
    s = replace(s, 'const int offset_s=base*n+next_tile*32;',
                'const int offset_s=next_tile*blocks*32+base*128;')
    s = replace(s, 'dma_cfg_2d(count,512,n*2);dma_i_2d((float*)(16384+((t/2)&1)*8192),(void*)scale_low,256);',
                'dma_i((float*)(16384+((t/2)&1)*8192),(void*)scale_low,count*256);')
    s = replace(s, '#define Q4_ACT_CACHE_BLOCKS 128', f'#define Q4_ACT_CACHE_BLOCKS {window}')
    s = replace(s, ' int n,int cl,int nc,int blocks,int tiles,int cache_base,int resident,float a0,float a1,unsigned int* timing){',
                ''' int,int cl,int,int,int,int cache_base,int resident,float a0,float a1,unsigned int* timing){
    constexpr int n=8704,nc=4,blocks=160,tiles=34;''')
    for extent in ('blocks-base', 'resident-local'):
        s = replace(s, 'int count='+extent+';if(count>16)count=16;', 'constexpr int count=16;')
    i = s.index('    if(batch!=1')
    j = s.index('    __local__', i)
    s = s[:i]+'''    if(batch!=1 || fold || !pipelined || cluster_num()!=4 || core_num()!=8 || components!=2 ||
       bits!=8 || n!=8704 || rows!=8704 || k!=5120 || first!=0)return;
''' + s[j:]
    s = replace(s, 'int tiles=2*((rows/128+nc-1-cl)/nc);', 'constexpr int tiles=34;')
    s = replace(s, '__global__ void Q4_STREAM_ENTRY',
                f'''static_assert(Q4_ACT_CACHE_BLOCKS*{pitch}*{rows}*32<=524288,"L1D overflow");
static_assert(Q4_ACT_CACHE_BLOCKS%16==0,"incomplete window");
__global__ void Q4_STREAM_ENTRY''')
    if not two_rows:
        # The main and residual DS shuffles each fill 32 L1D vectors.
        # Store the complete activation in 320 KiB for both projections.
        base = 'common-q4/source/adapt-gemv/experiments/weight-ds/'
        act = base+'activation-stage.h'
        mac = base+'transfers/mac_group-batch16-normal-584ec4a6.h'
        a = (kernels / act).read_text().replace('#pragma once','')
        a = replace(a, '(destination+b)*128+c*64', '(destination+b)*64+c*32')
        m = (kernels / mac).read_text()
        m = replace(m, '(activation_base+b)*128+64', '(activation_base+b)*64+32', 2)
        m = replace(m, '(activation_base+b)*128]', '(activation_base+b)*64]', 2)
        s = replace(s, '#include "'+act+'"', a)
        return replace(s, '#include "'+mac+'"', m)
    # Read one weight twice with independently quantized activations.
    # The second input and its scalar parameters occupy the former
    # second weight and scale arguments. Both L3 regions remain in use.
    s = replace(s, 'template<int cid>', (root / 'd27-head-two.inc').read_text()+'template<int cid>')
    s = replace(s, 'float a0,float a1,unsigned int* timing){',
                'float a0,float a1,float b0,float b1,unsigned int* timing){')
    s = replace(s, 'if(cid==2)mac_group(buf,count,batch,a0,a1,base-cache_base);',
                'if(cid==2){head_mac(buf,base-cache_base,0,a0,a1);head_mac(buf,base-cache_base,1,b0,b1);}')
    s = replace(s, 'if(cid==5)ew_group(buf,count,batch,0,t%3);', 'if(cid==5)head_ew(buf,t%3);')
    s = replace(s, 'if(cid==6)rs_group(buf,count,batch);', 'if(cid==6)head_rs(buf);')
    s = replace(s, 'if(cid==7)output_dma(gptr_f32(partial,((long long)tile*blocks+base)*32),buf,count,batch,blocks);',
                'if(cid==7)head_store(gptr_f32(partial,(tile*blocks+base)*32),buf);')
    s = replace(s, 'const int8_t *weights1,const unsigned short *scales1,float *partial1)',
                'const int8_t *activation1,const float *params1,float *partial1)')
    s = replace(s, 'float act_parameters[16];', 'float act_parameters[16];float b0=0.f,b1=0.f;')
    s = replace(s, 'a0=act_parameters[0];a1=act_parameters[1];}',
                '''a0=act_parameters[0];a1=act_parameters[1];
          GM2LM(params1,act_parameters,64);b0=act_parameters[0];b1=act_parameters[1];}''')
    s = replace(s, 'next_activation_stage(activation,k,cache_base+local,count,local);',
                '''next_activation_stage(activation,k,cache_base+local,count,local);
                next_activation_stage(activation1,k,cache_base+local,count,64+local);''')
    i = s.index('        // The previous projection')
    j = s.index('        if(cid==0)stream_owner<0>', i)
    s = s[:i]+'''        {
        auto target=partial;auto weight=weights;auto scale=scales;
''' + s[j:]
    return replace(s, ',resident,a0,a1,dt);', ',resident,a0,a1,b0,b1,dt);', 8)

for op in ('quant', 'wide'):
    build('d27-'+op, f'#define D27_{op.upper()}\n#include "../../d27-cl.inc"\n')
for op in ('peak-short', 'quant-short', 'quant-compact'):
    define = op.upper().replace('-', '_')
    build('d27-'+op, f'#define D27_{define}\n#include "../../d27-qrows.inc"\n')
build('d27-qcache', '#include "../../d27-qcache.inc"\n')
for op in ('peak', 'main', 'residual'):
    build('d27-single-'+op, f'#define D27_SINGLE_{op.upper()}\n#include "../../d27-qsingle.inc"\n')
build('d27-silu', '#include "../../d27-silu.inc"\n')
build('d27-silu-short', '#define D27_SHORT_GLU\n#include "../../d27-silu.inc"\n')
build('d27-ffn', ffn(), sd=True)
for parts in (4, 2):
    build(f'd27-owner{parts}', owner(parts), sd=True)

build('d27-head-sum', '#include "../../d27-head-sum.inc"\n')
build('d27-head-compact', head(False), sd=True)
build('d27-head-duo', head(True), sd=True)

def ffn_single(symbol):
    # Reuse the compact head's exact GEMV and N128 scale schedule.
    src = replace(head(False), 'd27_head_compact', symbol)
    src = replace(src, '#define COMMON_LAYOUT 2', '#define COMMON_LAYOUT 1')
    return src

def ffn_feed(short):
    # Inline only into the six private images. Leave all SDK includes untouched.
    src = replace((kernels / 'common-q4/common-feed.h').read_text(), '#pragma once', '')
    # For the short NT256 tile read two N128 groups of four K32 rows.
    # NT64 and NT32 both stay in a single group.
    src = replace(src, '#if COMMON_SCALE==1\n', '''#if 1
    _global_ptr_ const unsigned short *src=hptr(scales,(long long)(n0/128)*160*128+kb*128+n0%128);
    dma_cfg(DMA_L2_1|DMA_FP32,DMA_GM|DMA_FP16|highptr(src),0.f);
#if D27_FFN_SHORT
    // Two adjacent N128 panels target alternate halves of the same L2 rows.
    _global_ptr_ const unsigned short *other=hptr(src,160*128);
    dma_cfg_2d(4,1024,256);dma_i_2d((float*)base,lowptr(src),256);
    dma_cfg(DMA_L2_1|DMA_FP32,DMA_GM|DMA_FP16|highptr(other),0.f);
    dma_cfg_2d(4,1024,256);dma_i_2d((float*)(base+512),lowptr(other),256);
#else
    dma_cfg_2d(4,nt*4,128*2);dma_i_2d((float*)base,lowptr(src),nt*2);
#endif
#elif COMMON_SCALE==1
''')
    return f'#define D27_FFN_SHORT {int(short)}\n' + src

def ffn_wide(which, symbol):
    if which in ('two', 'four'):
        parts = 2 if which == 'two' else 4
        src = replace(owner(parts), f'd27_owner{parts}', symbol)
        key = ' const int local_nc='
        src = replace(src, key, ' if(kp!=5120 || np!=8704)return;\n'+key)
        return replace(src, '#include "common-feed.h"', ffn_feed(False))
    rows = 64 if which == 'half' else 128
    kind = 'big' if rows == 64 else 'combo'
    path = kernels / 'common-q4/source/adapt-gemm'
    template = (path / ('rows64.xpu' if rows == 64 else 'combo4.xpu')).read_text()
    body = (path / f'{kind}-kernel.h').read_text()
    body = replace(body, f'#include "{kind}-ops.h"', f'#include "common-q4/source/adapt-gemm/{kind}-ops.h"')
    body = replace(body, '#include "../../common-feed.h"', ffn_feed(False))
    body = replace(body, '__global__ void q40_gemm(', f'__global__ void {symbol}(')
    key = 'int m,int np,int kp,int nt,int kt,unsigned int* stats){'
    body = replace(body, key, key + f'''
    if(cluster_num()!=4 || core_num()!=8 || m!={rows} || np!=8704 || kp!=5120 || nt!={4096//rows} || kt!=128)return;''')
    return '#define COMMON_LAYOUT 1\n#define COMMON_SCALE 1\n' + replace(template, f'#include "{kind}-kernel.h"', body)

for which in ('one', 'batch', 'half', 'combo', 'four', 'two'):
    name = 'd27-panel1-' + which
    symbol = name.replace('-', '_')
    if which == 'one':
        source = ffn_single(symbol)
    elif which == 'batch':
        source = replace(ffn(), '__global__ void d27_ffn(', f'__global__ void {symbol}(')
        source = replace(source, '#include "common-q4/common-feed.h"', ffn_feed(True))
    else:
        source = ffn_wide(which, symbol)
    build(name, source, sd=True)
