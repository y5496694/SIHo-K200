"""Add the Dense27 kernel selectors to the private runtime source copy."""
from pathlib import Path
import sys

src = Path(sys.argv[1])
here = Path(__file__).resolve().parent

def insert(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError('Unexpected library revision at ' + repr(before))
    return text.replace(before, after)

def read(name):
    return (here / name).read_text()

# Fully aligned Q4 matrices are overwritten in full by the SSSE3 pack loop.
# Avoid clearing the entire payload before that second write. Preserve the
# original zero padding for every other layout or size.
p = src / 'q4-common-pack.h'
s = insert(p.read_text(), '#include <algorithm>', '#include <algorithm>\n#include <memory>\n#include <immintrin.h>')
if read('fast-pack.inc') not in s:
    raise RuntimeError('Missing Dense27 SSSE3 pack loop')
s = insert(s, 'struct Pack {', '''struct PackedBytes {
    std::unique_ptr<unsigned char[]> storage;
    unsigned char *ptr;
    size_t count;
    explicit PackedBytes(const Info &a):storage(new unsigned char[a.payload_bytes+63]),
        ptr(storage.get()+((0-uintptr_t(storage.get()))&63)),count(a.payload_bytes){
        // The aligned SSSE3 loop writes every weight and scale byte exactly once.
        if(a.k!=a.kp || a.n!=a.np || a.layout!=Layout::Micro32Bank || a.scale_order!=ScaleOrder::KMajor)
            std::memset(ptr,0,count);
    }
    size_t size()const{return count;}
    unsigned char* data(){return ptr;}
    const unsigned char* data()const{return ptr;}
    unsigned char& operator[](size_t i){return ptr[i];}
    unsigned char operator[](size_t i)const{return ptr[i];}
};
struct Pack {''')
s = insert(s, 'Info info;std::vector<unsigned char> bytes;', 'Info info;PackedBytes bytes;')
p.write_text(insert(s, 'bytes(info.payload_bytes,0)', 'bytes(info)'))

# Never change lookup of a vendor image. Dense27 images reside with this
# particular copy of the library, independently of the vendor install.
p = src / 'k200.cpp'
s = insert(p.read_text(), 'std::string path = kernel_directory() + "/" + name;', '''std::string path = !std::strncmp(name,"d27-",4) ?
        std::string(D27_KERNEL_DIR) + "/" + name : kernel_directory() + "/" + name;''')
key = 'struct Kernel::Impl {'
s = insert(s, key, '''static bool d27_reference() {
    const auto *value=std::getenv("D27_REFERENCE");
    return value && !std::strcmp(value,"1");
}

''' + key)
s = insert(s, '    Impl * swiglu = nullptr;', '''    Impl * swiglu = nullptr;
    Impl * d27_silu = nullptr;
    Impl * d27_silu_short = nullptr;''')
s = insert(s, 'impl_->swiglu,impl_->attention_pack_a', 'impl_->swiglu,impl_->d27_silu,impl_->d27_silu_short,impl_->attention_pack_a')
s = insert(s, '''    if(!kernel.impl_->swiglu)kernel.impl_->swiglu=new Kernel::Impl{};
    auto &fn=*kernel.impl_->swiglu;select(id);load_kernel(fn,"kunlun-swiglu",id);''',
           '''    const bool eligible=!type && p.width==8704 && y==gate && up!=gate &&
                        p.gate_stride==34816 && p.up_stride==34816 && p.output_stride==34816 &&
                        !((yp|uptr)&63) && !d27_reference();
    const bool wide=eligible && (p.rows==64 || p.rows==128);
    const bool small=eligible && p.rows>=2 && p.rows<=8;
    auto &slot=wide?kernel.impl_->d27_silu:small?kernel.impl_->d27_silu_short:kernel.impl_->swiglu;
    if(!slot)slot=new Kernel::Impl{};
    auto &fn=*slot;select(id);load_kernel(fn,wide?"d27-silu":small?"d27-silu-short":"kunlun-swiglu",id);''')
p.write_text(s)

p = src / 'q4-common.inc'
s = insert(p.read_text(), 'Kernel::Impl programs[70];', 'Kernel::Impl programs[91];')
s = insert(s, 'if (m >= 64) native_launch(common_program(s,7,"kunlun-common-quant-row-serial-fused"),',
           '''const bool d27_quant=(m==64 || m==128) && !dtype && (k==5120 || k==6144 || k==8704) && !d27_reference();
    const auto *cache_mode=d27_quant ? std::getenv("D27_QCACHE") : nullptr;
    const bool cache=d27_quant && (!cache_mode || !std::strcmp(cache_mode,"1"));
    if (m >= 64) native_launch(common_program(s,cache?87:d27_quant?71:7,
            cache?"d27-qcache":d27_quant?"d27-quant":"kunlun-common-quant-row-serial-fused"),''')
# Small FP32 batches use the existing scratch and launch ABI. Keep
# non-dense workspaces, compact transfers and padded leases distinct.
a = s.index('        static const bool short_quant = [] {')
b = s.index('        if (s.compact_prepare) {', a)
short_selector = s[a:b]
s = insert(s, short_selector, '')
key = '        if (s.dense_glu_up) {'
s = insert(s, key, short_selector + """        const auto *d27_qrows=std::getenv("KUNLUN_DENSE_SHORT_QUANT");
        const bool qrows=(s.compact_prepare || short_quant) && !dtype && m>=2 && m<=8 && dense_small_batch(m) && !s.dense_glu_up &&
                         (k==5120 || k==6144 || k==8704 || (!s.compact_prepare && k==10240)) &&
                         !d27_reference() && d27_qrows && !std::strcmp(d27_qrows,"1");
""" + key)
s = insert(s, 'native_launch(common_program(s,5,"kunlun-common-quant-partial"),',
           'native_launch(common_program(s,qrows?84:5,qrows?"d27-peak-short":"kunlun-common-quant-partial"),')
s = insert(s, 'native_launch(common_program(s,57,"kunlun-dense-quant-transport"),',
           'native_launch(common_program(s,qrows?85:57,qrows?"d27-quant-compact":"kunlun-dense-quant-transport"),')
s = insert(s, 'native_launch(common_program(s,54,"kunlun-dense-quant-short"),',
           'native_launch(common_program(s,qrows?86:54,qrows?"d27-quant-short":"kunlun-dense-quant-short"),')
# M1 activation preparation uses the same three launches and buffers.
# Restrict all three stages together, since their intermediate maxima
# are one per worker instead of one per K64 input chunk.
key = '    native_launch(common_program(s,exact?34:0,exact?"kunlun-common-max-exact":"kunlun-common-max"),'
s = insert(s, key, """    const auto *single_mode=std::getenv("D27_QSINGLE");
    const bool single=!dtype && (k==5120 || k==6144 || k==8704 || k==10240) &&
        !d27_reference() && (!single_mode || !std::strcmp(single_mode,"1"));
    native_launch(common_program(s,single?88:exact?34:0,
            single?"d27-single-peak":exact?"kunlun-common-max-exact":"kunlun-common-max"),""")
for index, packed, exact, generic, op in [(89, 37, 35, 1, 'main'), (90, 38, 36, 2, 'residual')]:
    key = f'native_launch(common_program(s,pack?{packed}:(exact?{exact}:{generic}),pack?"kunlun-common-{op}-pack":'
    s = insert(s, key, f'native_launch(common_program(s,single?{index}:pack?{packed}:(exact?{exact}:{generic}),'
               f'\n            single?"d27-single-{op}":pack?"kunlun-common-{op}-pack":')
# Report the actual image at first load. Testing the old slot forever
# would print once per matrix when only the specialized image is loaded.
s = insert(s, r'''        if(!s.programs[program].fn)std::fprintf(stderr,"Kunlun Q4 GEMM owners PD%d: %s, M128, original FP32 order\n",s.id,name);
''', '')
s = insert(s, 'const int program = panel_span ?', 'int program = panel_span ?')
s = insert(s, '    if(parts>1)common_program(s,14,"kunlun-common-join-slices");', read('d27-select.inc').rstrip())
s = insert(s, 'scale,m,n,parts,ticks,wait_before_finish]()', 'scale,m,n,parts,ticks,wait_before_finish,join_index]()')
s = insert(s, 'native_launch(s.programs[14],', 'native_launch(s.programs[join_index],')
key = '    // The default stream preserves both reads'
s = insert(s, key, read('d27-ffn.inc') + key)

# Only the paired GDN operation can postpone the left projection's wait.
key = 'void common_gemm(CommonQ4Workspace::Impl & s,'
s = insert(s, key, 'static thread_local bool d27_submitting_gdn_left=false;\n\n' + key)
s = insert(s, 'const bool wait_before_finish = !s.dense_ffn_chain || parts > 1;',
           '''const bool chained_gdn=d27_submitting_gdn_left && s.submit_only && prepared &&
        stream && !dtype && !panel && k==5120 && a.k==k && n==4096 && n==a.n &&
        nt==512 && kt==64 && m>=2 && m<=8 && prepared->rows==m && prepared->padded_rows==m;
    const bool wait_before_finish = (!s.dense_ffn_chain && !chained_gdn) || parts > 1;''')
key = 'void common_q4_crop_submit(CommonQ4Workspace & work) {'
s = insert(s, key, read('d27-gdn.inc') + '\n' + key)
p.write_text(s)

# Only explicitly tagged vocabulary matrices use the N128 scale layout.
# This is an in-place replacement at upload time, never a second HBM copy.
p = src / 'q4-common.inc'
s = p.read_text()
key = 'struct CommonQ4Weight::Impl {'
s = insert(s, key, read('d27-head-runtime.inc') + '\n' + key)
key = '    s.stats.pack_ms+='
s = insert(s, key, '''    if(uploading_head==this){
        require(s.skip_panel && !s.panel_only && !s.panel && !s.ready);
        pack_head(packed);
        s.info.layout=head_layout;
        s.info.scale_order=head_scales;
    }
''' + key)
s = insert(s, 'return split_attention || a.n == 1024 || a.n == 4352',
           'return split_attention || a.n == 1024 || a.n == 2304 || a.n == 4352')
p.write_text(s)

# Reuse the validated pair ABI, shared L3 allocation, waits and epilogue.
# An ordinary GEMV/GEMM already rejects layouts other than 1. Only the new
# 8704-column, non-GLU pair dispatch accepts the private layout.
p = src / 'q4-pair.inc'
s = insert(p.read_text(), '    for(const auto &v:{a,b})if(v.abi_version!=1 || v.quant_type!=2 || v.layout!=1 || v.scale_order!=1 ||',
           '''    const bool head=dense && !glu && a.n==8704 && a.np==8704 && b.np==8704 &&
                    a.layout==head_layout && a.scale_order==head_scales;
    if(second_row && !head)return reject(CommonQ4PairStatus::WeightAbi);
    for(const auto &v:{a,b})if(v.abi_version!=1 || v.quant_type!=2 ||
        v.layout!=(head?head_layout:1) || v.scale_order!=(head?head_scales:1) ||''')
key = '    if(overlap(outputs[0],outputs[1]) || w0.storage==w1.storage ||'
s = insert(s, key, read('d27-head-validate.inc') +
           '    if(overlap(outputs[0],outputs[1]) || (!second_row && w0.storage==w1.storage) ||')
s = insert(s, '    const int program=dense?27:', '    int program=dense?27:')
s = insert(s, '    auto & sum=glu ?', '''    if(head){
        program=second_row?77:76;
        name=second_row?"d27-head-duo":"d27-head-compact";
        if(second_row){
            const auto c=second_row->chunk(0);
            u=c.values;
            scale1=c.scales;
        }
    }
    auto & sum=head ? common_program(s,75,"d27-head-sum") : glu ?''')
p.write_text(s)

# Only explicitly tagged gate and up weights may use the FFN layout.
# Write the destination indices directly in the existing SSSE3 pack loop.
p = src / 'q4-common-pack.h'
s = insert(p.read_text(), 'bool verify=true):info', 'bool verify=true,bool panel=false,const D27View *view=nullptr):info')
key = '// Vectorize 32 GGUF values together'
s = insert(s, 'struct Pack {', read('d27-pack-pairs.inc') + '\nstruct Pack {')
s = insert(s, key, '''        if(panel && (verify || k!=5120 || n!=8704 || layout!=Layout::Micro32Bank ||
                     scale!=ScaleOrder::KMajor || info.kp!=k || info.np!=n))
            throw std::runtime_error("invalid Dense27 FFN layout");
        if(view && (verify || panel || !view->valid(k,n) || raw!=view->groups[0] ||
                    layout!=Layout::Micro32Bank || scale!=ScaleOrder::KMajor ||
                    info.kp!=k || info.np!=n || !__builtin_cpu_supports("avx2")))
            throw std::runtime_error("invalid Dense27 upload view");
        // Only complete tiles can bypass zero padding and the original
        // scale strides. Keep SSSE3 for older CPUs and padded matrices.
        if(info.kp==k && info.np==n && layout==Layout::Micro32Bank &&
           scale==ScaleOrder::KMajor && __builtin_cpu_supports("avx2")){
            d27_pack_pairs(bytes.data(),raw,k,n,panel,view);
        } else
''' + key)
s = insert(s, '2*(size_t(b)*info.np+c);',
           '2*(panel ? ((base/128)*160+b)*128+c%128 : size_t(b)*info.np+c);')
p.write_text(s)

p = src / 'q4-common.inc'
key = 'struct CommonQ4Weight::Impl {'
s = insert(p.read_text(), key, read('d27-ffn-runtime.inc') + '\n' + key)
key = '    common_q4::Pack packed('
s = insert(s, key, '''    const bool panel=uploading_ffn==this;
    require(a.scale_order!=ffn_scales);
    if(panel)require(!uploading_head && s.skip_panel && !s.panel && !s.panel_only && !s.ready);
''' + key)
key = 'common_q4::ScaleOrder::KMajor,false);\n    if(uploading_head==this){'
s = insert(s, key, '''common_q4::ScaleOrder::KMajor,false,panel,uploading_view);
    if(panel){
        s.info.scale_order=ffn_scales;
        s.info.layout=ffn_layout;
    }else if(uploading_head==this){''')
key = '    if(owners && !s.programs[program].fn)'
s = insert(s, key, '''    if(ffn_panel(a)){
        // Keep the original split count and epilogue for each prefill path.
        require(!stream && !dtype && prepared && !panel && !d27_reference() &&
                nt==(m==64?64:32) && kt==128 && k==5120 && n==8704);
        const int arm=m==64 && !owners && parts==1 && program==10 ? 2 :
                      m==128 && !owners && parts==4 && program==13 ? 3 :
                      m==128 && owners && parts==4 && program==73 ? 4 :
                      m==128 && owners && parts==2 && program==74 ? 5 : -1;
        require(arm>=2);
        program=78+arm;
        name=ffn_names[arm];
    }
''' + key)
key = '    bool pair = false;'
s = insert(s, key, '''    const bool panel=ffn_panel(g);
    if(panel!=ffn_panel(u) || d.scale_order!=1 || d.layout!=1 ||
       (!panel && (g.layout!=1 || u.layout!=1 || g.scale_order!=1 || u.scale_order!=1)))return drain();
''' + key)
s = insert(s, '        native_launch(common_program(state,70,"d27-ffn",true),',
           '        native_launch(common_program(state,panel?79:70,panel?ffn_names[1]:"d27-ffn",true),')
key = '    // The default stream preserves both reads'
s = insert(s, key, '    if(panel && !pair)return drain();\n' + key)
p.write_text(s)

p = src / 'q4-activation.inc'
key = '    if (a.abi_version!=1 || a.quant_type!=2 || a.layout!=1 || a.scale_order!=1 || a.kp!=e.kp || a.np!=e.np ||'
s = insert(p.read_text(), key, '''    const bool panel=ffn_panel(a);
    if(panel && (d27_reference() || !s.submit_only || s.tp_mode || !w.skip_panel || w.panel || w.panel_only ||
       (l.m!=64 && l.m!=128) || l.type!=InputType::f32 || l.chunks.size()!=1 ||
       l.chunks[0].kp!=a.k || l.chunks[0].first || l.chunks[0].rows!=l.m ||
       l.chunks[0].padded_rows!=l.m || l.chunks[0].components!=1 || (uintptr_t(y)&63)))return reject();
    if (a.abi_version!=1 || a.quant_type!=2 || (!panel && (a.layout!=1 || a.scale_order!=1)) || a.kp!=e.kp || a.np!=e.np ||''')
# The standard M64/M128 encoder accepts independent Q and scale pointers.
# Keep its image and scale stride. Place both fields in one allocation on
# *both* PDs, including the original guard beyond a full 128-row payload.
key = '    size_t qstride=m==1 ? (size_t)4*kp+1024 : (size_t)128*kp+1024;'
s = insert(s, key, '''    const char *compact = std::getenv("K200_D27_WIDE_COMPACT");
    const char *packet = std::getenv("K200_D27_WIDE_PACKET");
    const bool joined = (m==64 || m==128) && !dtype && k==kp && (k==5120 || k==6144) &&
        compact && !std::strcmp(compact,"1") && packet && !std::strcmp(packet,"1") &&
        !s.compact_prepare && !s.compact_host && !d27_reference();
    size_t qstride=m==1 ? (size_t)4*kp+1024 : (size_t)128*(kp+(joined?64:0))+1024;''')
key = 'if (s.compact_prepare) scale = static_cast<char *>(q) + (size_t)rows * kp;'
s = insert(s, key, '''if (s.compact_prepare || joined) {
            require(!joined || (first==0 && count==1 && m==padded && m==rows &&
                                size_t(rows)*(kp+64)+1024<=qstride));
            scale = static_cast<char *>(q) + (size_t)rows * kp;
        }''')
key = 'native_reserve(storage.quant, work.id, (size_t)128 * input.k + 1024);'
s = insert(s, key, '''native_reserve(storage.quant, work.id,
                       (size_t)128 * (input.k + (packed && input.m>=64 ? 64 : 0)) + 1024);''')
p.write_text(s)

p = src / 'q4-pair.inc'
key = '    if(second_row && !head)return reject(CommonQ4PairStatus::WeightAbi);'
s = insert(p.read_text(), key, key + '''
    const bool panel=ffn_panel(a);
    if(panel!=ffn_panel(b) || (panel && (!dense || !glu || gate!=0 || head || second_row ||
                                         d27_reference() || !w0.skip_panel || !w1.skip_panel)))
        return reject(CommonQ4PairStatus::WeightAbi);''')
s = insert(s, 'v.layout!=(head?head_layout:1) || v.scale_order!=(head?head_scales:1)',
           'v.layout!=(head?head_layout:panel?ffn_layout:1) || v.scale_order!=(head?head_scales:panel?ffn_scales:1)')
key = '    if(head){\n        program=second_row?77:76;'
s = insert(s, key, '''    if(panel){
        if(chunk.first || !chunk.values || !chunk.scales || chunk.values_bytes<4*5120+1024 ||
           chunk.scales_bytes<64 || ((uintptr_t(chunk.values)|uintptr_t(chunk.scales))&63))
            return reject(CommonQ4PairStatus::Lease);
        program=78;
        name=ffn_names[0];
    }
''' + key)
p.write_text(s)
