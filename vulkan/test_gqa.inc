// Test imported attention against Lavapipe and an independent CPU calculation.
// Only the benchmark's baseline materializes repeated heads on the host.
namespace grouped_attention {
using Plan = std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)>;
constexpr float blocked = -std::numeric_limits<float>::infinity();

void reject_invalid() {
    auto qk=load("build/scores.spv"), pv=load("build/import_grouped.spv");
    Kl1VkGroupedGemm a{{7,129,37,6,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,.2f,1,1,7,129},3};
    Kl1VkGroupedGemm b{{7,64,129,6,0,0,1,0,0,0,0},3};
    Kl1VkShaderStep steps[]={
        {qk.data(),qk.size()*4,1,7,6,&a,sizeof(a),4,{{0,0,0},{0,1,1},{0,2,3},{0,3,4}}},
        {pv.data(),pv.size()*4,4,1,6,&b,sizeof(b),4,{{0,0,4},{0,1,2},{0,2,UINT32_MAX},{0,3,5}}}
    };
    const auto saved_a=a,saved_b=b;
    const auto first=steps[0],second=steps[1];
    uint32_t count=0;
    auto reject=[&](int expected=KL1_VK_INVALID) {
        Kl1VkPlan *plan=nullptr;
        require(kl1_vk_plan_create_spirv(0,4,2,steps,&plan)==expected && !plan,
                "bad attention shader or metadata accepted");
        a=saved_a; b=saved_b; steps[0]=first; steps[1]=second;
        ++count;
    };
    a.b_group=0; reject();
    b.b_group=4; reject();
    b.b_group=UINT32_MAX; reject();
    a.op.activation=KL1_VK_IDENTITY; reject();
    a.op.flags=0; reject();
    a.op.beta=2; reject();
    b.op.flags=KL1_VK_SHARE_A; reject();
    b.op.flags=KL1_VK_SHARE_B; reject();
    b.op.activation=KL1_VK_SOFTMAX; reject();
    steps[0].groups_x=2; reject();
    steps[0].groups_y=1; reject();
    steps[1].groups_z=2; reject();
    steps[0].push_bytes=sizeof(a.op); reject();
    steps[1].push_bytes=sizeof(b.op); reject();
    steps[0].bindings[2].value=UINT32_MAX; reject();
    steps[1].bindings[2].value=3; reject();
    steps[1].bindings[1].value=1; reject();
    // A modified arithmetic instruction must not reach the plan builder.
    for (auto mod : {&qk,&pv}) {
        bool tested=false;
        for (size_t i=5; i<mod->size(); i+=(*mod)[i]>>16) {
            if (((*mod)[i]&0xffff)!=134) continue; // OpUDiv selects the KV head.
            (*mod)[i]^=1;
            reject(KL1_VK_UNSUPPORTED_SHADER);
            (*mod)[i]^=1;
            tested=true;
            break;
        }
        require(tested,"missing attention head selection");
    }
    Kl1VkStep direct{a.op,0,1,2};
    auto invalid=[&](uint32_t group) {
        Kl1VkPlan *plan=nullptr;
        require(kl1_vk_plan_create_grouped(0,3,1,&direct,&group,&plan)==KL1_VK_INVALID && !plan,
                "invalid direct B group");
        ++count;
    };
    invalid(0); invalid(5);
    direct.op.flags|=KL1_VK_SHARE_A; invalid(3);
    direct.op.flags=KL1_VK_SHARE_B; invalid(3);
    std::printf("GQA %u invalid group factors, bindings, shapes and shader mutations rejected\n",count);
}

void imported(uint32_t heads, uint32_t group, uint32_t rows, uint32_t keys,
              uint32_t width, uint32_t v_width, uint32_t mask_heads) {
    auto qk=load("build/scores.spv"), pv=load("build/import_grouped.spv");
    const uint32_t left[]={7,2,15,9}, right[]={6,1,9,3};
    relocate(qk,left,4);
    relocate(pv,right,4);
    const uint32_t inputs=mask_heads ? 4 : 3;
    const Kl1VkGroupedGemm a{{rows,keys,width,heads,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,
        1.f/std::sqrt(float(width)),mask_heads ? 1.f : 0.f,mask_heads,
        mask_heads ? rows : 0,mask_heads ? keys : 0},group};
    const Kl1VkGroupedGemm b{{rows,v_width,keys,heads,0,0,1,0,0,0,0},group};
    const Kl1VkShaderStep steps[]={
        {qk.data(),qk.size()*4,1,rows,heads,&a,sizeof(a),4,
         {{0,9,inputs},{0,15,mask_heads ? 3u : UINT32_MAX},{0,7,0},{0,2,1}}},
        {pv.data(),pv.size()*4,(v_width+15)/16,(rows+15)/16,heads,&b,sizeof(b),4,
         {{0,1,2},{0,9,UINT32_MAX},{0,6,inputs},{0,3,inputs+1}}}
    };
    const auto sa=sizes(a.op,group),sb=sizes(b.op,group);
    VkDeviceSize bytes[]={sa[0],sa[1],sb[1],sa[2],sb[3]};
    bytes[inputs]=sb[3];
    Fixture host, scores, values;
    host.open(); host.allocate(inputs+1,bytes);
    scores.open(); scores.allocate(4,sa.data(),left);
    values.open(); values.allocate(4,sb.data(),right);
    auto ptr=[&](uint32_t i){return static_cast<float *>(host.mapped[i]);};
    auto update=[&](uint32_t id, uint32_t seed) {
        fill_values(ptr(id),bytes[id],seed);
        if (id==3) for (uint32_t i=0; i<mask_heads*rows; ++i)
            for (uint32_t j=0; j<keys; ++j)
                if ((i+1)%rows==0 || (j && (i+j+seed)%5==0)) ptr(id)[i*keys+j]=blocked;
    };
    for (uint32_t i=0; i<inputs; ++i) update(i,250+i);
    std::memcpy(scores.mapped[0],ptr(0),sa[0]);
    std::memcpy(scores.mapped[1],ptr(1),sa[1]);
    if (mask_heads) std::memcpy(scores.mapped[2],ptr(3),sa[2]);
    scores.reference(qk,&a,sizeof(a),1,rows,heads);
    std::memcpy(values.mapped[0],scores.mapped[3],sb[0]);
    std::memcpy(values.mapped[1],ptr(2),sb[1]);
    values.reference(pv,&b,sizeof(b),(v_width+15)/16,(rows+15)/16,heads);
    auto shader=static_cast<const float *>(values.mapped[3]);
    for (uint32_t pd : {0u,1u}) {
        Kl1VkPlan *raw=nullptr;
        require(!kl1_vk_plan_create_spirv(pd,inputs,2,steps,&raw),"attention SPIR-V import");
        Plan plan(raw,kl1_vk_plan_destroy);
        require(!kl1_vk_plan_cache_steps(raw,1),"cache attention probabilities");
        for (uint32_t i=0; i<inputs; ++i) update(i,250+i);
        // A rejected short K range must leave the plan cold and the output untouched.
        auto y=ptr(inputs);
        y[0]=123;
        host.ranges[1].size-=4;
        require(kl1_vk_plan_run(raw,inputs+1,host.ranges,host.mapped,nullptr)==KL1_VK_INVALID &&
                y[0]==123,"short grouped K range");
        host.ranges[1].size+=4;
        const uint32_t all=(1u<<inputs)-1;
        const uint32_t changes[]={all,4,1,2,8,0}; // All, V only, Q, K, mask, reuse all.
        double worst=0, vk_err=0;
        uint64_t first=0,reserved=0;
        uint32_t runs=0;
        for (auto change : changes) {
            if (change>all) continue;
            VkMappedMemoryRange ranges[5]{};
            void *mapped[5]{};
            uint64_t upload=0;
            for (uint32_t i=0; i<=inputs; ++i) {
                if (i!=inputs) {
                    if (!(change&(1u<<i))) continue;
                    if (change!=all) update(i,370+i);
                    upload+=bytes[i];
                }
                ranges[i]=host.ranges[i]; mapped[i]=ptr(i);
            }
            auto prob=expected_gemm(a.op,ptr(0),ptr(1),mask_heads ? ptr(3) : nullptr,group);
            auto expected=expected_gemm(b.op,prob.data(),ptr(2),nullptr,group);
            if (change==all) {
                require(relative_error(static_cast<const float *>(scores.mapped[3]),prob.data(),
                                       prob.size())<1e-5,"score shader vs CPU");
                require(relative_error(shader,expected.data(),expected.size())<1e-5,"GQA shader vs CPU");
            }
            std::fill_n(y,expected.size(),std::numeric_limits<float>::quiet_NaN());
            Kl1VkStats stats{};
            require(!kl1_vk_plan_run(raw,inputs+1,ranges,mapped,&stats),"GQA run");
            if (change==all) {
                first=stats.uploaded_bytes; reserved=stats.reserved_bytes;
                vk_err=relative_error(y,shader,expected.size());
            }
            const bool hit=change==4 || !change;
            require(stats.matrix_calls==(hit ? 1u : 2u) &&
                    stats.kernels==(hit ? 1u : mask_heads ? 10u : 4u) &&
                    stats.uploaded_bytes==upload && stats.downloaded_bytes==sb[3] &&
                    stats.reserved_bytes==reserved,"GQA cache, transfers or extra kernels");
            worst=std::max(worst,relative_error(y,expected.data(),expected.size()));
            if (mask_heads)
                for (uint32_t h=0; h<heads; ++h)
                    for (uint32_t j=0; j<v_width; ++j)
                        require(y[((h+1)*rows-1)*v_width+j]==0.f,"blocked GQA row");
            ++runs;
        }
        std::printf("GQA PD%u Q_heads=%u KV_heads=%u rows=%u keys=%u K_dim=%u V_dim=%u mask_heads=%u "
                    "runs=%u KL1/Vulkan=%.8g max_relative_L2=%.8g upload=%llu reserved=%llu\n",
                    pd,heads,heads/group,rows,keys,width,v_width,mask_heads,runs,vk_err,worst,
                    (unsigned long long)first,(unsigned long long)reserved);
        require(worst<.001 && vk_err<.001,"GQA relative L2");
    }
}

#ifdef KL1_VK_MOCK_TEST
// The old 44-byte GEMM, a 48-byte scores shader and a grouped product
// share one plan. Pin the old projections and vary one input at a time.
void compatibility() {
    const auto gemm=load("build/gemm.spv"),qk=load("build/scores.spv"),
               pv=load("build/import_grouped.spv");
    for (const auto *module : {&qk,&pv}) {
        require(kl1_vk_dispatch(module->data(),module->size()*4,1,1,1,nullptr,nullptr,nullptr)
                    ==KL1_VK_UNSUPPORTED_SHADER &&
                kl1_vk_dispatch_gemm(module->data(),module->size()*4,1,1,1,nullptr,nullptr,nullptr,nullptr)
                    ==KL1_VK_UNSUPPORTED_SHADER,"legacy dispatch accepted an attention module");
    }
    const Kl1VkGemm project{13,8,16,2,KL1_VK_SHARE_B,0,1,0,0,0,0};
    const Kl1VkGroupedGemm a{{3,13,8,6,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,.35f,0,0,0,0},3};
    const Kl1VkGroupedGemm b{{3,8,13,6,0,0,1,0,0,0,0},3};
    Kl1VkShaderStep steps[]={
        {gemm.data(),gemm.size()*4,1,2,2,&project,sizeof(project),4,
         {{0,0,1},{0,1,2},{0,2,UINT32_MAX},{0,3,4}}},
        {gemm.data(),gemm.size()*4,1,2,2,&project,sizeof(project),4,
         {{0,0,1},{0,1,3},{0,2,UINT32_MAX},{0,3,5}}},
        {qk.data(),qk.size()*4,1,3,6,&a,sizeof(a),4,
         {{0,0,0},{0,1,4},{0,2,UINT32_MAX},{0,3,6}}},
        {pv.data(),pv.size()*4,1,1,6,&b,sizeof(b),4,
         {{0,0,6},{0,1,5},{0,2,UINT32_MAX},{0,3,7}}}
    };
    Kl1VkPlan *raw=nullptr;
    steps[0].push_bytes=sizeof(a);
    require(kl1_vk_plan_create_spirv(0,4,4,steps,&raw)==KL1_VK_INVALID && !raw,
            "legacy GEMM accepted a grouped payload");
    steps[0].push_bytes=sizeof(project);
    require(!kl1_vk_plan_create_spirv(0,4,4,steps,&raw),"mixed projection and attention plan");
    Plan plan(raw,kl1_vk_plan_destroy);
    require(!kl1_vk_plan_cache_steps(raw,3),"mixed projection cache");
    Fixture vk;
    const VkDeviceSize bytes[]={4*6*3*8,4*2*13*16,4*16*8,4*16*8,4*6*3*8};
    vk.open(); vk.allocate(5,bytes);
    auto ptr=[&](int i){return static_cast<float *>(vk.mapped[i]);};
    for (auto change : {15u,1u,2u,4u,8u,0u}) {
        VkMappedMemoryRange ranges[5]{};
        void *mapped[5]{};
        for (int i=0; i<=4; ++i) if (i==4 || (change&(1u<<i))) {
            ranges[i]=vk.ranges[i]; mapped[i]=ptr(i);
            if (i!=4) fill_values(ptr(i),bytes[i],403+change+i);
        }
        const auto k=expected_gemm(project,ptr(1),ptr(2),nullptr);
        const auto v=expected_gemm(project,ptr(1),ptr(3),nullptr);
        const auto p=expected_gemm(a.op,ptr(0),k.data(),nullptr,3);
        const auto y=expected_gemm(b.op,p.data(),v.data(),nullptr,3);
        Kl1VkStats stats{};
        require(!kl1_vk_plan_run(raw,5,ranges,mapped,&stats) &&
                stats.matrix_calls==2u+bool(change&6)+bool(change&10) &&
                relative_error(ptr(4),y.data(),y.size())<2e-6,"mixed projection reuse");
    }
    std::puts("GQA legacy dispatch boundaries and cached mixed SPIR-V projections passed");
}

void sweep() {
    Fixture vk;
    vk.open();
    const VkDeviceSize cap[]={4096,4096,4096,4096};
    vk.allocate(4,cap);
    auto ptr=[&](uint32_t i){return static_cast<float *>(vk.mapped[i]);};
    for (uint32_t i=0; i<3; ++i) fill_values(ptr(i),cap[i],111+i);
    uint32_t count=0;
    double worst=0;
    for (uint32_t group : {1u,2u,3u,6u})
        for (uint32_t gate : {0u,uint32_t(KL1_VK_GATE_C)})
            for (uint32_t tr=0; tr<4; ++tr)
                for (uint32_t act=0; act<=KL1_VK_SOFTMAX; ++act) {
                    if (gate && act==KL1_VK_SOFTMAX) continue;
                    Kl1VkStep step{{5,11,7,6,gate|tr,act,-.75f,.5f,6,5,1},0,1,2};
                    const auto bytes=sizes(step.op,group);
                    for (int i=0; i<4; ++i) vk.ranges[i].size=bytes[i];
                    const auto ref=expected_gemm(step.op,ptr(0),ptr(1),ptr(2),group);
                    std::fill_n(ptr(3),1024,123.f);
                    Kl1VkPlan *raw=nullptr;
                    require(!kl1_vk_plan_create_grouped(1,3,1,&step,&group,&raw),"grouped plan");
                    Plan plan(raw,kl1_vk_plan_destroy);
                    require(!kl1_vk_plan_run(raw,4,vk.ranges,vk.mapped,nullptr),"grouped mock run");
                    worst=std::max(worst,relative_error(ptr(3),ref.data(),ref.size()));
                    require(worst<2e-6 && ptr(3)[ref.size()]==123.f,"grouped output or overrun");
                    ++count;
                }
    std::printf("GQA offline grouped GEMM sweep=%u max_relative_L2=%.8g\n",count,worst);
}
#endif

// Compare identical unmasked attention with B repeated ahead of time vs
// compact B. Same Q, K, V, output sizes, ordering and math on both paths.
// Time upload, ordered device calls and final download. Exclude host setup.
void benchmark(uint32_t pd) {
    constexpr uint32_t heads=8,group=4,rows=1,keys=2048,d=64;
    constexpr VkDeviceSize q=4*heads*rows*d,kv=4*heads*keys*d;
    const Kl1VkStep steps[]={
        {{rows,keys,d,heads,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,1.f/std::sqrt(float(d)),0,0,0,0},0,1,0},
        {{rows,d,keys,heads,0,KL1_VK_IDENTITY,1,0,0,0,0},3,2,0}
    };
    Fixture vk;
    const VkDeviceSize bytes[]={q,kv,kv,q,kv/group,kv/group};
    vk.open(); vk.allocate(6,bytes);
    auto ptr=[&](int i){return static_cast<float *>(vk.mapped[i]);};
    fill_values(ptr(0),q,501);
    for (int id : {1,2}) {
        fill_values(ptr(id+3),kv/group,501+id);
        for (uint32_t h=0; h<heads; ++h)
            std::copy_n(ptr(id+3)+(h/group)*keys*d,keys*d,ptr(id)+h*keys*d);
    }
    Kl1VkPlan *raw=nullptr;
    const uint32_t groups[]={group,group};
    require(!kl1_vk_plan_create(pd,3,2,steps,&raw),"expanded plan");
    Plan expanded(raw,kl1_vk_plan_destroy);
    require(!kl1_vk_plan_create_grouped(pd,3,2,steps,groups,&raw),"compact plan");
    Plan compact(raw,kl1_vk_plan_destroy);
    Kl1VkStats stats[2]{};
    auto measure=[&](int which,bool all) {
        VkMappedMemoryRange ranges[4]={vk.ranges[0],{},{},vk.ranges[3]};
        void *mapped[4]={ptr(0),nullptr,nullptr,ptr(3)};
        if (all) for (int i : {1,2}) {
            ranges[i]=vk.ranges[i+3*which]; mapped[i]=ptr(i+3*which);
        }
        auto plan=which ? compact.get() : expanded.get();
        auto &report=stats[which];
        std::fill_n(ptr(3),q/4,std::numeric_limits<float>::quiet_NaN());
        using clock=std::chrono::steady_clock;
        auto begin=clock::now();
        const int rc=kl1_vk_plan_run(plan,4,ranges,mapped,&report);
        const double ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
        require(!rc && report.matrix_calls==2 && report.kernels==4 &&
                report.uploaded_bytes==q+(all ? 2*kv/(which ? group : 1) : 0) &&
                report.reused_inputs==(all ? 0u : 2u) && report.downloaded_bytes==q,
                "GQA benchmark execution or transfer count");
        return ms;
    };
    measure(0,true); measure(1,true);
    require(stats[0].reserved_bytes==stats[1].reserved_bytes+2*(kv-kv/group),
            "duplicate K/V storage in compact plan");
    constexpr int rounds=9;
    for (bool all : {true,false}) {
        double worst=0;
        std::array<double,rounds> times[2]{};
        for (int i=0; i<rounds; ++i) {
            fill_values(ptr(0),q,590+i);
            const int first=i%2;
            times[first][i]=measure(first,all);
            const std::vector<float> previous(ptr(3),ptr(3)+q/4);
            times[1-first][i]=measure(1-first,all);
            worst=std::max(worst,relative_error(ptr(3),previous.data(),previous.size()));
        }
        require(worst<.001,"expanded vs compact output");
        for (auto &series : times) std::sort(series.begin(),series.end());
        std::printf("GQA bench PD%u %s heads=%u KV_heads=%u rows=%u keys=%u width=%u pairs=%u "
                    "expanded_ms=%.6f compact_ms=%.6f expanded_upload=%llu compact_upload=%llu "
                    "expanded_reserved=%llu compact_reserved=%llu download=%llu max_relative_L2=%.8g\n",
                    pd,all ? "all_inputs" : "query_only",heads,heads/group,rows,keys,d,unsigned(rounds),
                    times[0][rounds/2],times[1][rounds/2],
                    (unsigned long long)stats[0].uploaded_bytes,(unsigned long long)stats[1].uploaded_bytes,
                    (unsigned long long)stats[0].reserved_bytes,(unsigned long long)stats[1].reserved_bytes,
                    (unsigned long long)stats[1].downloaded_bytes,worst);
    }
}

void test_plans(bool bench) {
    reject_invalid();
    imported(6,3,7,129,37,64,6); // GQA with a separate mask per query head.
    imported(4,4,1,513,64,64,0); // MQA with one shared K/V head.
    imported(2,1,5,17,32,32,1);  // Ordinary MHA with a shared mask.
#ifdef KL1_VK_MOCK_TEST
    compatibility();
    sweep();
#endif
    if (bench) for (auto pd : {0u,1u}) benchmark(pd);
}
} // namespace grouped_attention
