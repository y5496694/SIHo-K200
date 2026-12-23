#!/usr/bin/env python3
"""Build the two-PD overlay with the station's reviewed 4-PD KL1 kernel images."""
import os
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
out = here / 'build'
home = Path(os.getenv('K200_HOME', Path.home() / 'k200')).resolve()
station = home / 'qwen4-4pd'
sources = station / 'experiments/sdnn-codex-v1'
src = sources / 'ko-mtp/gdn-align/plugin-v1/backend'
if not (src/'ggml-kunlun.cpp').is_file():
    raise SystemExit(f'External GGML backend missing at {src}. See qwen4_runner/README.md.')
prior = src.parents[1] / 'captured-fixture-review/kernel-155-review/ko-review/lib'
out.mkdir(exist_ok=True)


def overlay(name, changes, *, source=src):
    text = (source / name).read_text()
    for old, new in changes:
        if text.count(old) != 1:
            raise RuntimeError(f'{name}: unexpected number of matches for {old!r}')
        text = text.replace(old, new)
    (out / name).write_text(text)


overlay('ggml-kunlun.cpp', [
    ('struct buffer_context {', '#include "shard-mutation.inc"\nstruct buffer_context {'),
    ('            if(batch_upload && p && p->common && !t->view_src && count) {',
     '            if(batch_upload && p && p->common && !t->view_src && count) {\n                dual_change(b);'),
    ('    GGML_ASSERT(off <= ggml_nbytes(t) && size <= ggml_nbytes(t) - off);', '    if(put)dual_change(buf);\n    GGML_ASSERT(off <= ggml_nbytes(t) && size <= ggml_nbytes(t) - off);'),
    ('            if(s->type->id == d->type->id) { select(d->type->id);', '            dual_change(b);\n            if(s->type->id == d->type->id) { select(d->type->id);'),
    ('        buffer_iface.free_buffer = [](ggml_backend_buffer_t b) {\n            std::lock_guard<std::recursive_mutex> lock(runtime_mutex);', '        buffer_iface.free_buffer = [](ggml_backend_buffer_t b) {\n            std::lock_guard<std::recursive_mutex> lock(runtime_mutex);\n            dual_change(b);'),
    ('        buffer_iface.clear = [](ggml_backend_buffer_t b, uint8_t v) {\n            std::lock_guard<std::recursive_mutex> lock(runtime_mutex);', '        buffer_iface.clear = [](ggml_backend_buffer_t b, uint8_t v) {\n            std::lock_guard<std::recursive_mutex> lock(runtime_mutex);\n            dual_change(b);'),

    ('std::min(n,max_devices)', 'std::min(n,2)'),
    ('GGML_ASSERT(i<max_devices); return &devices[i]', 'GGML_ASSERT(i<2); return &devices[i]'),
    ('if(k200_release::profile()!=k200_release::Profile::hybrid) return strict_compute(b,graph);',
     'if(k200_release::profile()==k200_release::Profile::strict) return strict_compute(b,graph);\n'
     '        return GGML_STATUS_FAILED; // The streaming overlay only supports strict execution.'),
])
overlay('native-receipt-backend.inc', [
    ('out->pd[pd].tracked_allocator_bytes=kunlun::allocated_bytes(pd);',
     'out->pd[pd].tracked_allocator_bytes=pd<2 ? kunlun::allocated_bytes(pd) : 0;'),
])
overlay('paired-dispatch.inc', [('d == &devices[3]', 'd == &devices[1]')])
overlay('k-dot-program.inc', [
    ('struct Program {', '#include "shard.inc"\n#include "dual-q6-route.inc"\nstruct Program {\n    DualRows dual;\n    DualQ6Route dual_q6;'),
    ('        q8_matrix::Arguments a;\n        a.add(t->data);a.add(w->data);a.add(x->data);a.add(ids->data);a.add(receipt.ptr);',
     '        if(vector && !reuse && x->ne[1]==8 && DualQ6Route::enabled(tokens))\n'
     '            return dual_q6.run(pd,t,expert,receipt);\n'
     '        q8_matrix::Arguments a;\n        a.add(t->data);a.add(w->data);a.add(x->data);a.add(ids->data);a.add(receipt.ptr);'),
    ('            q8_matrix::Arguments a;\n            a.add(t->data);a.add(w->data);a.add(x->data);',
     '            if(dma_tile && DualRows::enabled() && DualRows::eligible(t))\n'
     '                return dual.run(pd,t,batch,program,row_lut);\n'
     '            q8_matrix::Arguments a;\n            a.add(t->data);a.add(w->data);a.add(x->data);'),
])
overlay('buffer.inc', [
    ('namespace banked {', 'namespace banked {\n#include "host-banks.inc"'),
    ('struct Weight {','struct Weight {\n    uint64_t serial = 0;'),
    ('resident::Allocation memory;', 'HostArena memory;'),
    ('    select(id);', '    (void)id; w.serial = ++write_serial;'),
    ('check(kunlun::copy((void*)(w.base+off),p.data(),std::min(batch,w.bytes-off),kunlun::host_to_device));\n        check(kunlun::wait());',
     'std::memcpy((void*)(w.base+off),p.data(),std::min(batch,w.bytes-off));'),
    ('select(s.memory.pd);', 'if (put) w->serial = ++write_serial;'),
    ('check(kunlun::copy(device,packed.data(),take,kunlun::host_to_device));check(kunlun::wait());',
     'std::memcpy(device,packed.data(),take);'),
    ('check(kunlun::copy(packed.data(),device,tile,kunlun::device_to_host));check(kunlun::wait());',
     'std::memcpy(packed.data(),device,tile);'),
    ('check(kunlun::copy(device,packed.data(),tile,kunlun::host_to_device));check(kunlun::wait());',
     'std::memcpy(device,packed.data(),tile);'),
])
overlay('program-banks.inc', [
    ('struct Exec {', '#include "window.inc"\nstruct Exec {\n    Windows windows;'),
    ('const int k=w->ne[0],n=w->ne[1],m=ids->ne[1],xs=x->ne[1];',
     'if(!windows.stage(id,t,second,nullptr))return false;\n'
     '        const int k=w->ne[0],n=w->ne[1],m=ids->ne[1],xs=x->ne[1];'),
    ('a.add(w->data);a.add(second?second->src[0]->data:w->data);',
     'a.add(windows.selected[0]);a.add(windows.selected[second ? 1 : 0]);'),
    ('if(!panel.reserve(id,9216+4096)', 'if(!windows.stage(id,first,second,dot))return false;\n    if(!panel.reserve(id,9216+4096)'),
    ('a.add(first->src[0]->data);a.add(second->src[0]->data);',
     'a.add(windows.selected[0]);a.add(windows.selected[1]);'),
    ('if(!prepare(id,t->src[1],16,', 'if(!windows.stage(id,nullptr,nullptr,t))return false;\n        if(!prepare(id,t->src[1],16,'),
    ('a.add(chain.mul->data);a.add(t->src[0]->data);', 'a.add(chain.mul->data);a.add(windows.selected[2]);'),
])

# Keep the F32 router independent of the existing row and GDN overlays.
# Both ordered and direct execution reach the same status-returning path.
overlay('ggml-kunlun.cpp', [
    ('#include "router-program.inc"', '#include "router-program.inc"\n#include "dual-router.inc"'),
    ('    RouterProgram router;', '    RouterProgram router;\n    DualRouter split_router;'),
], source=out)
overlay('paired-dispatch.inc', [
    ('        if (ordered && enqueue_ordered_cl(b,ctx,g,i,t,batch)) continue;',
     '        const bool split_router=DualRouter::eligible(t);\n'
     '        const bool split_dot=t->op==GGML_OP_MUL_MAT && ko_dot::shape(b->device,t) &&\n'
     '            ko_dot::DualRows::enabled() && ko_dot::DualRows::eligible(t);\n'
     '        if (ordered && !split_router && !split_dot && enqueue_ordered_cl(b,ctx,g,i,t,batch)) continue;'),
    ('            ctx->router.run(ctx->id,t);',
     '            if (split_router) {\n'
     '                if(!ctx->split_router.run(ctx->id,t,ctx->router,batch)) return GGML_STATUS_FAILED;\n'
     '            } else ctx->router.run(ctx->id,t);'),
], source=out)

# Preserve the include order of the external KL1 overlay. Repeated search
# paths are omitted. No paths are recovered from local logs at build time.
relative_includes = '''
ko-mtp/gdn-align/plugin-v1/backend
rms-weight/release/selected
nibble-simd/halfword-release/selected
expert-stream
expert-swiglu/verified/selected
expert-swiglu
k32-palette/release/selected
down-fold
down-fold/release/selected
down-queue
paired-sdnn/release/selected
paired-sdnn/release/image
routed-k32/release/image
rms-weight
rms-weight/release/image
routed-down/release/selected
routed-down
routed-down/release/image
routed-pair/word-aligned/selected
routed-pair
routed-pair/word-aligned/image
shared-panel/selected
shared-panel
decode-storage/selected
decode-storage
balanced-rows/build
gate-math
gate-math/build
topk-mask/selected/build
topk-mask
ple-window/build
ple-window
rope-kl1/build
rope-kl1
lightning-index/build
lightning-index
route-norm/build
route-norm
route-rank/selected
route-order
attention-softmax/build
attention-softmax
cache-dot/build
cache-dot
router-f32/build
router-f32
recurrent-gdn/build
recurrent-gdn
state-leaf/build/cumulative
state-leaf
state-leaf/build
resident-dma/build/cumulative
resident-dma
resident-dma/build
strict-dma
strict-dma/build
strict-dma/build/cumulative
strict-dense/build
strict-dense
strict-window/build
strict-window
strict-gates/build
strict-gates
strict-cache/build
strict-cache
strict-matmul/build
strict-matmul
strict-model/build
strict-model
strict-k200/build
strict-k200
'''.split()
includes = []
for folder in [sources / rel for rel in relative_includes] + [station / 'src-kunlun/ggml/src/ggml-kunlun']:
    d = folder.resolve(strict=True)
    if not d.is_relative_to(station) or not d.is_dir():
        raise RuntimeError(f'bad include directory {d}')
    includes += ['-iquote', str(d)]
sdk = Path(os.getenv('XRE', home / 'sdk/xpu-4.33.0')).resolve()
vendor = home / 'dual/install'
ggml = station / 'src-kunlun/ggml'
target = out / 'libggml-kunlun.so'
cmd = ['g++','-std=gnu++17','-O3','-march=native','-DNDEBUG','-fPIC','-shared',
       '-DGGML_BACKEND_BUILD','-DGGML_BACKEND_DL','-DGGML_BACKEND_SHARED',
       '-DGGML_SCHED_MAX_COPIES=4','-DGGML_SHARED','-D_GNU_SOURCE','-D_XOPEN_SOURCE=600',
       '-Dggml_kunlun_EXPORTS', '-iquote', str(here), *includes,
       '-I'+str(ggml/'src'), '-I'+str(sdk/'include'), '-I'+str(ggml/'include'),
       '-isystem', str(vendor/'include'), str(out/'ggml-kunlun.cpp'), str(prior/'libggml-base.so.1'),
       str(vendor/'lib/libkunlunk200.so.0.7.15'), str(sdk/'lib64/libxpurt.so'),
       '-Wl,-z,defs,-rpath,$ORIGIN:'+str(vendor/'lib')+':'+str(sdk/'lib64'),
       '-o',str(target)+'.new']
subprocess.run(cmd, cwd=here, check=True)
os.replace(str(target)+'.new', target)
print(target)
