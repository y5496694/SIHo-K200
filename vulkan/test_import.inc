// Edit only descriptor locations and diagnostic names on actual compiled
// modules. These same edited words go to both Lavapipe and the importer.
void relocate(std::vector<uint32_t> &code, const uint32_t *numbers, uint32_t count,
              const uint32_t *sets = nullptr) {
    uint32_t ids[4]{};
    for (size_t i = 5; i < code.size(); i += code[i]>>16) {
        const uint32_t op = code[i] & 0xffff;
        const size_t words = code[i]>>16;
        require(words && words <= code.size()-i, "bad reference module");
        if (op==71 && words==4 && code[i+2]==33) {
            require(code[i+3]<count, "bad descriptor location");
            ids[code[i+3]]=code[i+1];
        }
        if (op==5 || op==6) {
            auto *s = reinterpret_cast<char *>(&code[i+(op==5 ? 2 : 3)]);
            if (*s) *s='U';
        }
    }
    for (uint32_t j=0; j<count; ++j) {
        require(ids[j], "missing descriptor");
        for (size_t i=5; i<code.size(); i+=code[i]>>16) {
            if (code[i] != ((4u<<16)|71) || code[i+1]!=ids[j]) continue;
            if (code[i+2]==33) code[i+3]=numbers[j];
            if (code[i+2]==34) code[i+3]=sets ? sets[j] : 0;
        }
    }
}

#ifdef KL1_VK_MOCK_TEST
namespace catalog_validation {
using kl1vk::catalog;
using kl1vk::Shader;
namespace fixtures {
using kl1vk::Reference;
#include "portable.inc"
}

// CPU-only extended test. Leave push constants missing so a recognized
// module stops at metadata validation without constructing a plan.
void mutations() {
    size_t checked=0;
    for (bool debug : {false,true}) for (const auto &ref : debug ? fixtures::catalog : catalog) {
        std::vector<uint32_t> code(ref.words,ref.words+ref.count);
        Kl1VkShaderStep step{};
        step.spirv=code.data(); step.bytes=code.size()*4;
        auto expect=[&](int status) {
            Kl1VkPlan *plan=nullptr;
            require(kl1_vk_plan_create_spirv(0,1,1,&step,&plan)==status && !plan,
                    "unexpected classification during SPIR-V word sweep");
        };
        expect(KL1_VK_INVALID);
        for (size_t i=5;i<code.size();i+=code[i]>>16) {
            const uint32_t op=code[i]&0xffffu, n=code[i]>>16;
            if ((op>=2 && op<=8) || op==317 || op==330) continue;
            for (uint32_t j=0;j<n;++j) {
                if (op==71 && j==3 && (code[i+2]==33 || code[i+2]==34)) continue;
                const uint32_t old=code[i+j];
                // Use an unknown opcode or toggle the high bit of an
                // operand. IDs go out of range and literal values change.
                code[i+j]=j ? old^0x80000000u : (n<<16)|0xffffu;
                expect(KL1_VK_UNSUPPORTED_SHADER);
                code[i+j]=old;
                ++checked;
            }
        }
    }
    std::printf("SPIR-V %zu modules, %zu single-word changes rejected\n",std::size(catalog)*2,checked);
}

void sweep(bool portable = false) {
    Fixture vk;
    vk.open();
    const VkDeviceSize capacity[]={4096,4096,4096,4096};
    vk.allocate(4,capacity);
    auto ptr=[&](int i){return static_cast<float *>(vk.mapped[i]);};
    fill_values(ptr(0),4096,802); fill_values(ptr(1),4096,803);
    uint32_t checked=0;
    double max_err=0;
    static_assert(std::size(catalog) == std::size(fixtures::catalog));
    for (const auto &ref : portable ? fixtures::catalog : catalog) {
        std::vector<uint32_t> code(ref.words,ref.words+ref.count);
        const uint32_t sets[]={1,0,1,0}, numbers[]={8,8,4,4};
        relocate(code,numbers,ref.descriptors,sets);
        if (portable) portable_import::adapt(code);
        const bool gemm=ref.descriptors==4, gated=ref.flags & KL1_VK_GATE_C;
        const bool scores=ref.kind==Shader::scores, grouped=scores || ref.kind==Shader::grouped;
        const uint32_t inputs=gated ? 3 : 2;
        Kl1VkGroupedGemm params{{13,25,32,1,ref.flags,0,1,0,0,0,0},grouped ? 2u : 1u};
        auto &p=params.op;
        if (grouped) {
            p.batch=4; p.m=7; p.k=15;
            if (scores) p.activation=KL1_VK_SOFTMAX;
        }
        if (gated) {
            p.activation=KL1_VK_SILU; p.beta=-.5f;
            p.c_batch=p.c_rows=1; p.c_cols=p.n;
            fill_values(ptr(2),capacity[2],816);
        }
        Kl1VkShaderStep s{code.data(),code.size()*4,scores ? 1 : 1+(p.n-1)/ref.tile,
            scores ? p.m : 1+(p.m-1)/ref.tile,p.batch,&params,
            grouped ? sizeof(params) : gemm ? sizeof(p) : 12,ref.descriptors,{}};
        for (uint32_t j=0; j<ref.descriptors; ++j)
            s.bindings[ref.descriptors-1-j]={sets[j],numbers[j],j<inputs ? j :
                j==ref.descriptors-1 ? inputs : UINT32_MAX};
        Kl1VkPlan *plan=nullptr;
        require(!kl1_vk_plan_create_spirv(checked%2,inputs,1,&s,&plan),"module import failed");
        std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(plan,kl1_vk_plan_destroy);
        const auto expected=expected_gemm(p,ptr(0),ptr(1),ptr(2),params.b_group);
        std::fill_n(ptr(inputs),1024,12.f);
        require(!kl1_vk_plan_run(plan,inputs+1,vk.ranges,vk.mapped,nullptr),"imported plan run");
        const double err=relative_error(ptr(inputs),expected.data(),expected.size());
        require(err<2.e-6 && ptr(inputs)[expected.size()]==12.f,"bad imported transpose or overrun");
        max_err=std::max(max_err,err);
        if (gemm) {
            Kl1VkPlan *bad=nullptr;
            p.flags^=KL1_VK_GATE_C;
            require(kl1_vk_plan_create_spirv(0,inputs,1,&s,&bad)==KL1_VK_INVALID && !bad,
                    "push constants changed GEMM epilogue");
            p.flags^=KL1_VK_GATE_C;
            s.bindings[1].value=gated ? UINT32_MAX : 0;
            require(kl1_vk_plan_create_spirv(0,inputs,1,&s,&bad)==KL1_VK_INVALID && !bad,
                    "wrong C descriptor");
        }
        ++checked;
    }
    std::printf("SPIR-V %s %u module templates, reordered bindings across sets, max error=%.8g\n",
                portable ? "remapped debug" : "catalog",checked,max_err);
    require(checked==128,"incomplete catalog");
}
} // namespace catalog_validation
#endif

void import_rejections(Kl1VkShaderStep steps[2], const std::vector<uint32_t> &original) {
    Kl1VkShaderStep change[2]{steps[0],steps[1]};
    uint32_t count=0;
    auto reject=[&](int expected) {
        Kl1VkPlan *plan=nullptr;
        require(kl1_vk_plan_create_spirv(0,4,2,change,&plan)==expected && !plan,"bad module accepted");
        change[0]=steps[0]; change[1]=steps[1];
        ++count;
    };
    constexpr int bad=KL1_VK_INVALID, unknown=KL1_VK_UNSUPPORTED_SHADER;
    change[0].groups_x++; reject(bad);
    change[1].groups_y++; reject(bad);
    change[1].groups_z++; reject(bad);
    change[0].push_bytes--; reject(bad);
    change[1].push_constants=nullptr; reject(bad);
    change[1].binding_count=5; reject(bad);
    change[1].bindings[1]=change[1].bindings[0]; reject(bad);
    change[1].bindings[3].descriptor_set++; reject(bad);
    change[0].bindings[0].value=2; reject(bad);
    change[1].bindings[0].value=5; reject(bad);
    auto p=*static_cast<const Kl1VkGemm *>(steps[1].push_constants);
    p.activation=KL1_VK_SOFTMAX;
    change[1].push_constants=&p; reject(bad);
    change[1].spirv=nullptr; reject(unknown);
    change[1].bytes=65540; reject(unknown);
    change[1].bytes--; reject(unknown);
    for (size_t size=0; size<steps[0].bytes; size+=4) {
        change[0].bytes=size;
        reject(unknown);
    }
    auto edit=[&](std::vector<uint32_t> words) {
        change[0].spirv=words.data();
        change[0].bytes=words.size()*4;
        reject(unknown);
    };
    auto altered=original;
    altered[5]=0; edit(altered);
    altered[5]=UINT32_MAX; edit(altered);
    altered=original;
    altered.push_back(0x10000); edit(altered); // trailing OpNop
    bool mul=false;
    for (size_t i=5; i<original.size(); i+=original[i]>>16) {
        altered=original;
        if ((original[i]&0xffff)==133) { // Replace a real OpFMul with OpFAdd.
            altered[i]-=4; edit(altered); mul=true;
        } else if (original[i]==((8u<<16)|12) && original[i+4]==50) {
            // With -Os glslang can fuse the multiply and add into Fma.
            altered[i+6]=altered[i+5]; edit(altered); mul=true;
        } else if (original[i]==((6u<<16)|16)) {
            altered[i+3]=8; edit(altered);
        } else if (original[i]==((4u<<16)|71) && original[i+2]==33 && original[i+3]==7) {
            altered[i+3]=4; edit(altered); // Alias two descriptors.
        }
    }
    require(mul,"missing FP32 multiply mutation test");
    std::printf("SPIR-V %u invalid modules, descriptors, shapes and graph edges rejected\n",count);
}

void import_pair(bool cache_first=false, bool portable=false) {
    auto first=load(portable ? "build/portable_linear.spv" : "build/import_linear.spv");
    auto second=load(portable ? "build/portable_gemm.spv" : "build/import_gemm.spv");
    const uint32_t left[]={7,4,11}, right[]={6,1,9,3};
    relocate(first,left,3); relocate(second,right,4);
    if (portable) {
        portable_import::adapt(first);
        portable_import::adapt(second);
    }
    const Kl1VkGemm a{13,48,32,1,0,0,1,0,0,0,0};
    const Kl1VkGemm b{13,24,48,1,KL1_VK_TRANSPOSE_B,KL1_VK_SILU,.75f,1,1,1,24};
    Kl1VkShaderStep steps[]={
        {first.data(),first.size()*4,3,1,1,&a,12,3,{{0,11,4},{0,7,0},{0,4,1}}},
        {second.data(),second.size()*4,2,1,1,&b,sizeof(b),4,{{0,6,4},{0,9,3},{0,3,5},{0,1,2}}}
    };
    if (portable) portable_import::audit(steps,first);
    else import_rejections(steps,first);
    Fixture x,y,host;
    const auto sa=sizes(a),sb=sizes(b);
    const VkDeviceSize in[]={sa[0],sa[1],sa[3]}, bytes[]={sa[0],sa[1],sb[1],sb[2],sb[3]};
    x.open(); x.allocate(3,in,left);
    y.open(); y.allocate(4,sb.data(),right);
    host.open(); host.allocate(5,bytes);
    for (int i=0; i<4; ++i) fill_values(host.mapped[i],bytes[i],918+i);
    auto ptr=[&](int i){return static_cast<float *>(host.mapped[i]);};
    std::memcpy(x.mapped[0],ptr(0),sa[0]);
    std::memcpy(x.mapped[1],ptr(1),sa[1]);
    x.reference(first,&a,12,3,1);
    std::memcpy(y.mapped[0],x.mapped[2],sa[3]);
    std::memcpy(y.mapped[1],ptr(2),sb[1]);
    std::memcpy(y.mapped[2],ptr(3),sb[2]);
    y.reference(second,&b,sizeof(b),2,1);
    for (uint32_t pd : {0u,1u}) {
        Kl1VkPlan *plan=nullptr;
        require(!kl1_vk_plan_create_spirv(pd,4,2,steps,&plan),"imported graph creation failed");
        std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(plan,kl1_vk_plan_destroy);
        if(cache_first)require(!kl1_vk_plan_cache_steps(plan,1),"cannot cache imported linear result");
        for (uint32_t it=0; it<3; ++it) {
            const uint32_t updates=it==0 ? 4 : it==1 ? 1 : 0;
            if (it==1) fill_values(ptr(0),bytes[0],993);
            auto h=expected_gemm(a,ptr(0),ptr(1),nullptr);
            auto ref=expected_gemm(b,h.data(),ptr(2),ptr(3));
            if (!it) require(relative_error(static_cast<float *>(y.mapped[3]),ref.data(),ref.size())<1.e-5,
                             "import reference mismatch");
            VkMappedMemoryRange ranges[5]{};
            void *mapped[5]{};
            size_t total=0;
            for (uint32_t i=0; i<5; ++i) if (i<updates || i==4) {
                ranges[i]=host.ranges[i]; mapped[i]=host.mapped[i];
                if (i!=4) total+=bytes[i];
            }
            std::fill_n(ptr(4),ref.size(),std::numeric_limits<float>::quiet_NaN());
            Kl1VkStats stats{};
            require(!kl1_vk_plan_run(plan,5,ranges,mapped,&stats),"import execution failed");
            const auto *expected=it ? ref.data() : static_cast<const float *>(y.mapped[3]);
            const double err=relative_error(ptr(4),expected,ref.size());
            require(err<.001 && stats.matrix_calls==(cache_first && it==2 ? 1u : 2u) && stats.uploads==updates &&
                    stats.reused_inputs==4-updates && stats.uploaded_bytes==total &&
                    stats.downloaded_bytes==bytes[4],"import result or transfer counts");
            std::printf("import PD%u run=%u KL1/%s=%.8g calls=%u upload=%llu download=%llu reuse=%u\n",
                pd,it,it ? "CPU" : "Vulkan",err,stats.matrix_calls,(unsigned long long)stats.uploaded_bytes,
                (unsigned long long)stats.downloaded_bytes,stats.reused_inputs);
        }
        fill_values(ptr(0),bytes[0],918);
    }
#ifdef KL1_VK_MOCK_TEST
    if (!cache_first) catalog_validation::sweep(portable);
#endif
}

// Three projections from the actual supplied GLSL variants. On K200 only
// the final tensor crosses the device boundary. Lavapipe reads each result
// back separately so its command order does not depend on graph lowering.
void gated_block() {
    const auto linear=load("build/linear.spv"), gate=load("build/import_gated.spv"),
               residual=load("build/gemm.spv");
    constexpr uint32_t r=15,d=64,h=96;
    constexpr uint32_t tr=KL1_VK_TRANSPOSE_B;
    const Kl1VkGemm up{r,h,d,1,tr,0,1,0,0,0,0};
    const Kl1VkGemm down{r,d,h,1,tr,0,1,1,1,r,d};
    Kl1VkGemm act{r,h,d,1,tr|KL1_VK_GATE_C,KL1_VK_SILU,1,1,1,r,h};
    const Kl1VkShaderStep stages[]={
        {linear.data(),linear.size()*4,h/8,2,1,&up,12,3,{{0,0,0},{0,1,1},{0,2,4}}},
        {gate.data(),gate.size()*4,h/8,2,1,&act,sizeof(act),4,{{0,0,0},{0,1,2},{0,2,4},{0,3,5}}},
        {residual.data(),residual.size()*4,d/8,2,1,&down,sizeof(down),4,
         {{0,0,5},{0,1,3},{0,2,0},{0,3,6}}}
    };
    Fixture host;
    const VkDeviceSize bytes[]={r*d*4,h*d*4,h*d*4,d*h*4,r*d*4};
    host.open();
    host.allocate(5,bytes);
    auto ptr=[&](int i){return static_cast<float *>(host.mapped[i]);};
    for (int i=0; i<4; ++i) fill_values(ptr(i),bytes[i],111+i);
    auto shader=[](const std::vector<uint32_t> &mod,const Kl1VkGemm &p,
                   const float *a,const float *b,const float *c) {
        Fixture vk;
        vk.open();
        const auto sizes4=sizes(p);
        const VkDeviceSize sizes3[]={sizes4[0],sizes4[1],sizes4[3]};
        if (c) vk.allocate(4,sizes4.data()); else vk.allocate(3,sizes3);
        std::memcpy(vk.mapped[0],a,sizes4[0]);
        std::memcpy(vk.mapped[1],b,sizes4[1]);
        if (c) std::memcpy(vk.mapped[2],c,sizes4[2]);
        vk.reference(mod,&p,c ? sizeof(p) : 12,(p.n+7)/8,(p.m+7)/8,p.batch);
        auto y=static_cast<float *>(vk.mapped[c ? 3 : 2]);
        return std::vector<float>(y,y+sizes4[3]/4);
    };
    auto u=shader(linear,up,ptr(0),ptr(1),nullptr);
    auto g=shader(gate,act,ptr(0),ptr(2),u.data());
    auto ref=shader(residual,down,g.data(),ptr(3),ptr(0));
    auto cu=expected_gemm(up,ptr(0),ptr(1),nullptr);
    auto cg=expected_gemm(act,ptr(0),ptr(2),cu.data());
    auto cpu=expected_gemm(down,cg.data(),ptr(3),ptr(0));
    require(relative_error(ref.data(),cpu.data(),ref.size())<1e-5,"SwiGLU shader mismatch");
    Kl1VkPlan *plan=nullptr;
    act.beta=0;
    require(kl1_vk_plan_create_spirv(0,4,3,stages,&plan)==KL1_VK_INVALID && !plan,"missing gate accepted");
    act.beta=1;
    act.flags=tr;
    require(kl1_vk_plan_create_spirv(0,4,3,stages,&plan)==KL1_VK_INVALID && !plan,"add/mul confused");
    act.flags|=KL1_VK_GATE_C;
    require(!kl1_vk_plan_create_spirv(0,4,3,stages,&plan),"SwiGLU plan creation failed");
    {
        std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(plan,kl1_vk_plan_destroy);
        for (int it=0; it<2; ++it) {
            VkMappedMemoryRange cached[5]={{},{},{},{},host.ranges[4]};
            void *mapped[5]={nullptr,nullptr,nullptr,nullptr,ptr(4)};
            std::fill_n(ptr(4),ref.size(),std::numeric_limits<float>::quiet_NaN());
            Kl1VkStats stats{};
            require(!kl1_vk_plan_run(plan,5,it ? cached : host.ranges,it ? mapped : host.mapped,&stats),
                    "SwiGLU plan failed");
            const double err=relative_error(ptr(4),ref.data(),ref.size());
            const uint64_t upload=it ? 0 : bytes[0]+bytes[1]+bytes[2]+bytes[3];
            require(err<.001 && stats.matrix_calls==3 && stats.kernels==6 &&
                    stats.downloaded_bytes==bytes[4] && stats.uploaded_bytes==upload,"SwiGLU result");
            std::printf("SwiGLU residual PD0 run=%d KL1/Vulkan=%.8g calls=%u kernels=%u upload=%llu download=%llu\n",
                it,err,stats.matrix_calls,stats.kernels,(unsigned long long)stats.uploaded_bytes,
                (unsigned long long)stats.downloaded_bytes);
        }
    }

    // Different shape, a broadcast gate and GELU also exercise direct GEMM.
    act.activation=KL1_VK_GELU;
    act.c_rows=1;
    act.beta=-.5f;
    const auto glsl=shader(gate,act,ptr(0),ptr(2),ptr(1));
    Fixture direct;
    direct.open();
    const auto sz=sizes(act);
    direct.allocate(4,sz.data());
    for (int i=0; i<3; ++i) std::memcpy(direct.mapped[i],ptr(i==0 ? 0 : 3-i),sz[i]);
    require(!kl1_vk_gemm(1,&act,direct.ranges,direct.mapped,nullptr),"GeGLU failed");
    const double err=relative_error(static_cast<float *>(direct.mapped[3]),glsl.data(),glsl.size());
    require(err<.002,"GeGLU broadcast mismatch");
    std::printf("GeGLU broadcast PD1 KL1/Vulkan=%.8g\n",err);
    act.activation=KL1_VK_SOFTMAX;
    require(kl1_vk_gemm(1,&act,direct.ranges,direct.mapped,nullptr)==KL1_VK_INVALID,
            "gated softmax accepted");
}

void import_test() {
    import_pair();
    gated_block();
}
