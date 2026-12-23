// Retained preparations are separate from retained step outputs. All
// invalidation checks deliberately use the same host addresses after edits.
namespace prepared_plan {
using cached_plan::Plan;

void projections(uint32_t pd) {
    constexpr uint32_t rows=13, cols=24, depth=32, batch=3;
    const Kl1VkGemm projection{rows,cols,depth,batch,KL1_VK_TRANSPOSE_A|KL1_VK_SHARE_A,
                             KL1_VK_IDENTITY,1,-.5f,1,1,cols};
    const Kl1VkGemm join{rows,rows,cols,batch,KL1_VK_TRANSPOSE_B,0,1,0,0,0,0};
    // Share A and bias, change either projection weight independently.
    const auto module=load("build/portable_gemm.spv");
    const Kl1VkShaderStep steps[]={
        {module.data(),module.size()*4,2,1,batch,&projection,sizeof(projection),4,
         {{0,0,0},{0,1,1},{0,2,2},{0,3,4}}},
        {module.data(),module.size()*4,2,1,batch,&projection,sizeof(projection),4,
         {{0,0,0},{0,1,3},{0,2,2},{0,3,5}}},
        {module.data(),module.size()*4,1,1,batch,&join,sizeof(join),4,
         {{0,0,4},{0,1,5},{0,2,UINT32_MAX},{0,3,6}}}
    };
    Kl1VkPlan *raw=nullptr;
    require(!kl1_vk_plan_create_spirv(pd,4,3,steps,&raw),"prepared projection import");
    Plan retained(raw,kl1_vk_plan_destroy);
    require(!kl1_vk_plan_cache_preprocessing(raw,3) && !kl1_vk_plan_cache_steps(raw,1) &&
            kl1_vk_plan_cache_preprocessing(raw,8)==KL1_VK_INVALID,"bad preparation mask handling");
    const auto sizes_p=sizes(projection);
    const VkDeviceSize bytes[]={sizes_p[0],sizes_p[1],sizes_p[2],sizes_p[1],sizes(join)[3]};
    Fixture vk;
    vk.open(); vk.allocate(5,bytes);
    auto ptr=[&](uint32_t i) { return static_cast<float *>(vk.mapped[i]); };
    uint32_t iteration=0;
    uint64_t reserved=0;
    double worst=0;
    for (uint32_t changed : {15u,2u,8u,1u,4u,0u,6u,9u,15u,0u}) {
        VkMappedMemoryRange ranges[5]{};
        void *mapped[5]{};
        uint32_t uploads=0;
        uint64_t uploaded=0;
        for (uint32_t i=0;i<5;++i) {
            if (i<4) {
                if (!(changed & (1u<<i))) continue;
                fill_values(ptr(i),bytes[i],1198+5*iteration+i);
                ++uploads;
                uploaded+=bytes[i];
            }
            ranges[i]=vk.ranges[i]; mapped[i]=ptr(i);
        }
        auto left=expected_gemm(projection,ptr(0),ptr(1),ptr(2));
        auto right=expected_gemm(projection,ptr(0),ptr(3),ptr(2));
        auto expected=expected_gemm(join,left.data(),right.data(),nullptr);
        std::fill_n(ptr(4),expected.size(),std::numeric_limits<float>::quiet_NaN());
        const float old=ptr(0)[0];
        if (!changed) {
            // A failed new upload must not disturb the last valid snapshot.
            ptr(0)[0]=64;
            auto short_range=vk.ranges[0];
            short_range.size-=4;
            ranges[0]=short_range; mapped[0]=ptr(0);
            require(kl1_vk_plan_run(raw,5,ranges,mapped,nullptr)==KL1_VK_INVALID &&
                    std::isnan(ptr(4)[0]),"failed upload changed prepared projection");
            ranges[0]={}; mapped[0]=nullptr;
        }
        Kl1VkStats stats{};
        require(!kl1_vk_plan_run(raw,5,ranges,mapped,&stats),"prepared projections failed");
        ptr(0)[0]=old;
        // Both branches share one transpose, one expansion and one scaled
        // bias. The first projection output is independently retained.
        const uint32_t first=bool(changed & 7);
        const uint32_t calls=3+2*first+2*bool(changed & 1)+bool(changed & 4);
        if (!iteration) reserved=stats.reserved_bytes;
        const auto err=relative_error(ptr(4),expected.data(),expected.size());
        require(err<.001 && stats.kernels==calls && stats.matrix_calls==2+first &&
                stats.uploads==uploads && stats.reused_inputs==4-uploads &&
                stats.uploaded_bytes==uploaded && stats.downloaded_bytes==bytes[4] &&
                stats.reserved_bytes==reserved,"stale preparation or unexpected projection work");
        worst=std::max(worst,err);
        ++iteration;
    }
    require(kl1_vk_plan_cache_preprocessing(raw,0)==KL1_VK_INVALID,"changed a running preparation");
    std::printf("prepared projections PD%u runs=%u full_calls=8 first_weight_calls=5 "
                "second_weight_calls=3 reserved=%llu max_relative_L2=%.8g\n",
                pd,iteration,(unsigned long long)reserved,worst);
}

#ifdef KL1_VK_MOCK_TEST
void boundaries() {
    using cached_plan::make;
    require(kl1_vk_plan_cache_preprocessing(nullptr,0)==KL1_VK_INVALID,"null preparation plan");
    // Eight different 256 MiB transposes would exceed the 4 GiB limit
    // alongside their inputs. This only creates metadata.
    const Kl1VkGemm wide{8192,1,8192,1,KL1_VK_TRANSPOSE_A,0,1,0,0,0,0};
    Kl1VkStep chain[64]{};
    for (uint32_t i=0;i<8;++i) chain[i]={wide,i,i+8,0};
    auto budget=make(0,9,8,chain);
    require(!kl1_vk_plan_cache_preprocessing(budget.get(),1) &&
            kl1_vk_plan_cache_preprocessing(budget.get(),255)==KL1_VK_INVALID &&
            !kl1_vk_plan_cache_steps(budget.get(),1) &&
            !kl1_vk_plan_cache_preprocessing(budget.get(),0),"preparation budget rollback");

    Fixture vk;
    const VkDeviceSize capacity[]={65*sizeof(float)};
    vk.open(); vk.allocate(1,capacity);
    float *v=static_cast<float *>(vk.mapped[0]);
    std::fill_n(v,65,1.f);
    auto run=[&](const Plan &plan,uint32_t inputs,uint64_t update,float expected,uint32_t kernels=0) {
        VkMappedMemoryRange ranges[65]{};
        void *mapped[65]{};
        for (uint32_t i=0;i<=inputs;++i) {
            if (i<inputs && !(update & (uint64_t(1)<<i))) continue;
            const uint32_t slot=i<inputs?i:64;
            ranges[i]=vk.ranges[0];
            ranges[i].size=4; ranges[i].offset=slot*4; mapped[i]=v+slot;
        }
        Kl1VkStats stats{};
        v[64]=std::numeric_limits<float>::quiet_NaN();
        require(!kl1_vk_plan_run(plan.get(),inputs+1,ranges,mapped,&stats) &&
                v[64]==expected && (!kernels || stats.kernels==kernels),"stale prepared work");
    };
    const Kl1VkGemm unit{1,1,1,1,0,0,1,0,0,0,0};
    for (uint32_t i=0;i<63;++i) chain[i]={unit,i?i+63:0,(i+1)%63,0};
    chain[63]={unit,63,126,0};
    chain[63].op.flags=KL1_VK_TRANSPOSE_A;
    const auto high=uint64_t(1)<<63;
    auto long_plan=make(0,64,64,chain);
    require(!kl1_vk_plan_cache_steps(long_plan.get(),high>>1) &&
            !kl1_vk_plan_cache_preprocessing(long_plan.get(),high),"high preparation bits");
    run(long_plan,64,UINT64_MAX,1,65);
    run(long_plan,64,0,1,1);
    v[63]=3; run(long_plan,64,high,3,2);
    v[1]=2; run(long_plan,64,2,6,64);

    // The same input and shape with different beta scales cannot alias.
    // Alpha scales follow a matmul, and must refresh on weight-only updates.
    const Kl1VkGemm a{1,1,1,1,KL1_VK_TRANSPOSE_A,0,2,.5f,1,1,1};
    auto b=a; b.beta=-.5f;
    const Kl1VkStep steps[]={{a,0,1,2},{b,0,3,2}};
    uint32_t checked=0;
    for (uint32_t outputs=0;outputs<2;++outputs) for (uint32_t prep=0;prep<4;++prep) {
        auto p=make(0,3,2,steps);
        require(!kl1_vk_plan_cache_steps(p.get(),outputs) &&
                !kl1_vk_plan_cache_preprocessing(p.get(),prep),"mask combinations");
        std::fill_n(v,3,1.f);
        run(p,3,7,4.5f);
        for (uint32_t changed=0;changed<8;++changed) {
            for (uint32_t i=0;i<3;++i) if (changed & (1u<<i)) v[i]+=1;
            const float first=2*v[0]*v[1]+.5f*v[2];
            run(p,3,changed,2*v[0]*first-.5f*v[2]);
            ++checked;
        }
    }
    std::printf("prepared cache boundaries, %u configuration/update combinations passed\n",checked);
}
#endif

void check_plans(bool benchmark) {
#ifdef KL1_VK_MOCK_TEST
    boundaries();
#endif
    for (uint32_t pd : {0u,1u}) {
        projections(pd);
        cached_plan::cross_attention(pd,false,true);
        if (benchmark) cached_plan::cross_attention(pd,true,true);
    }
}
} // namespace prepared_plan
