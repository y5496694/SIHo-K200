// Explicitly retain K and V projections across independent queries.
// Use the same PD, inputs, updates and output mapping in both plans.
namespace cached_plan {
using Plan=std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)>;
Plan make(uint32_t pd,uint32_t inputs,uint32_t count,const Kl1VkStep *steps) {
    Kl1VkPlan *plan=nullptr;
    require(!kl1_vk_plan_create(pd,inputs,count,steps,&plan),"cannot create cache test plan");
    return Plan(plan,kl1_vk_plan_destroy);
}

void cross_attention(uint32_t pd,bool timed,bool constants=false) {
    constexpr uint32_t h=2;
    const uint32_t d=timed?64:32, q=timed?32:7, length=timed?512:19, width=timed?256:64;
    const Kl1VkGemm project{length,d,width,h,KL1_VK_TRANSPOSE_B|KL1_VK_SHARE_B,0,
                            1.f/std::sqrt(float(width)),0,0,0,0};
    const Kl1VkStep steps[]={
        {project,1,2,0}, // K and V share the context, not the projection weights.
        {project,1,3,0},
        {{q,length,d,h,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,
          1.f/std::sqrt(float(d)),1,1,q,length},0,5,4},
        {{q,d,length,h,0,KL1_VK_IDENTITY,1,0,0,0,0},7,6,0}
    };
    auto plain=make(pd,5,4,steps), pinned=make(pd,5,4,steps);
    require(!kl1_vk_plan_cache_steps(pinned.get(),3),"cannot retain K,V");
    if (constants)
        require(!kl1_vk_plan_cache_steps(plain.get(),3) &&
                !kl1_vk_plan_cache_preprocessing(pinned.get(),4),"cannot retain mask constants");
    require(kl1_vk_plan_cache_steps(pinned.get(),8)==KL1_VK_INVALID &&
            kl1_vk_plan_cache_steps(pinned.get(),16)==KL1_VK_INVALID,"accepted final or unknown stage");
    const VkDeviceSize bytes[]={4*h*q*d,4*h*length*width,4*d*width,4*d*width,4*q*length,4*h*q*d};
    Fixture vk;
    vk.open();vk.allocate(6,bytes);
    auto ptr=[&](uint32_t i){return static_cast<float*>(vk.mapped[i]);};
    std::vector<float> paired(bytes[5]/4);
    std::vector<double> elapsed[2];
    Kl1VkStats reports[2]{};
    double worst=0;
    auto compare=[&](uint32_t iteration,uint32_t update,bool measure) {
        VkMappedMemoryRange ranges[6]{};
        void *mapped[6]{};
        uint64_t total=0;uint32_t uploads=0;
        for (uint32_t i=0;i<5;++i)if (update&(1u<<i)) {
            ranges[i]=vk.ranges[i];mapped[i]=vk.mapped[i];total+=bytes[i];++uploads;
            fill_values(mapped[i],bytes[i],293+7*iteration+i);
            if (i==4) {
                // One fully blocked row and one partially masked row.
                std::fill_n(ptr(i),length,-std::numeric_limits<float>::infinity());
                ptr(i)[length]=-std::numeric_limits<float>::infinity();
            }
        }
        ranges[5]=vk.ranges[5];mapped[5]=vk.mapped[5];
        if (iteration<=1) {
            --ranges[0].size;
            require(kl1_vk_plan_run(pinned.get(),6,ranges,mapped,nullptr)==KL1_VK_INVALID,
                    "accepted truncated upload");
            ++ranges[0].size;
        }
        for(uint32_t turn=0;turn<2;++turn) {
            const uint32_t mode=(iteration&1)^turn;
            std::fill_n(ptr(5),paired.size(),std::numeric_limits<float>::quiet_NaN());
            Kl1VkStats &stats=reports[mode];
            auto start=std::chrono::steady_clock::now();
            int rc=kl1_vk_plan_run(mode?pinned.get():plain.get(),6,ranges,mapped,&stats);
            auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            require(!rc,"cross-attention execution failed");
            if(measure)elapsed[mode].push_back(ms);
            // Context changes refresh both projections. A changed weight only
            // refreshes the corresponding projection, regardless of pointer identity.
            const uint32_t recompute=!mode&&!constants?2:uint32_t(bool(update&6))+uint32_t(bool(update&10));
            const uint32_t retained_fills=mode&&constants&&iteration ? 2 : 0;
            require(stats.uploads==uploads && stats.reused_inputs==5-uploads && stats.uploaded_bytes==total &&
                    stats.downloaded_bytes==bytes[5] && stats.matrix_calls==2+recompute &&
                    stats.kernels==10+2*recompute-retained_fills,"bad cached execution or transfer counts");
            for (uint32_t z=0;z<h;++z)for (uint32_t i=0;i<d;++i)
                require(ptr(5)[z*q*d+i]==0,"blocked query leaked nonzero attention");
            if (!turn)std::copy_n(ptr(5),paired.size(),paired.begin());
            else require(relative_error(ptr(5),paired.data(),paired.size())<1.e-6,
                         "intermediate cache changed the result");
        }
        if(!timed || !iteration) {
            auto key=expected_gemm(project,ptr(1),ptr(2),nullptr);
            auto val=expected_gemm(project,ptr(1),ptr(3),nullptr);
            auto prob=expected_gemm(steps[2].op,ptr(0),key.data(),ptr(4));
            auto ref=expected_gemm(steps[3].op,prob.data(),val.data(),nullptr);
            worst=std::max(worst,relative_error(ptr(5),ref.data(),ref.size()));
            require(worst<.001,"cross-attention reference mismatch");
        }
    };
    compare(0,31,false);
    require(kl1_vk_plan_cache_steps(pinned.get(),0)==KL1_VK_INVALID,"reconfigured a running plan");
    if(!timed) {
        uint32_t i=1;
        for (uint32_t update : {1u,16u,0u,4u,0u,8u,2u,17u,13u,0u,31u,1u})compare(i++,update,false);
    } else {
        compare(1,1,false);
        for(uint32_t i=2;i<=10;++i)compare(i,1,true);
    }
    std::printf("cross-attention pd=%u heads=%u query=%u keys=%u width=%u reference_L2=%.8g\n",
                pd,h,q,length,width,worst);
    if (!timed) return;
    for(uint32_t i=0;i<2;++i){
        auto &t=elapsed[i];
        std::sort(t.begin(),t.end());
        const auto &s=reports[i];
        std::printf("%s PD%u trials=%zu median_ms=%.6f kernels=%u matmuls=%u upload=%llu download=%llu reserved=%llu\n",
            constants ? (i?"retain_kv_and_fills":"retain_kv") : (i?"retain_kv":"inputs_only"),
            pd,t.size(),t[t.size()/2],s.kernels,s.matrix_calls,
            (unsigned long long)s.uploaded_bytes,(unsigned long long)s.downloaded_bytes,
            (unsigned long long)s.reserved_bytes);
    }
}

#ifdef KL1_VK_MOCK_TEST
void boundaries() {
    constexpr auto top=uint64_t(1)<<63;
    const Kl1VkGemm unit{1,1,1,1,0,0,1,0,0,0,0};
    require(kl1_vk_plan_cache_steps(nullptr,0)==KL1_VK_INVALID,"accepted a null plan");

    // Metadata only. Base plan reuses two 512 MiB scratch slots. Retaining
    // eight of those values would exceed the 4 GiB per-plan budget.
    Kl1VkStep large[10]{};
    const Kl1VkGemm wide{32768,4096,4096,1,0,0,1,0,0,0,0};
    for(uint32_t i=0;i<10;++i)large[i]={wide,i?i+1:0,1,UINT32_MAX};
    auto budget=make(0,2,10,large);
    require(!kl1_vk_plan_cache_steps(budget.get(),1) &&
            kl1_vk_plan_cache_steps(budget.get(),255)==KL1_VK_INVALID &&
            !kl1_vk_plan_cache_steps(budget.get(),0),"retention budget not enforced");

    Fixture vk;
    const VkDeviceSize bytes[]={65*4};
    vk.open();vk.allocate(1,bytes);
    auto data=static_cast<float*>(vk.mapped[0]);
    std::fill_n(data,65,1.f);
    auto run=[&](const Plan &plan,uint32_t n,uint64_t changed,uint32_t calls,float expected,
                 int status=KL1_VK_SUCCESS) {
        void *mapped[65]{};
        VkMappedMemoryRange ranges[65]{};
        for(uint32_t i=0;i<=n;++i) {
            if(i<n && !(changed&(uint64_t(1)<<i)))continue;
            uint32_t index=i<n?i:64;
            mapped[i]=data+index;
            ranges[i]=vk.ranges[0];
            ranges[i].offset=4*index;
            ranges[i].size=4;
        }
        Kl1VkStats stats{};
        data[64]=std::numeric_limits<float>::quiet_NaN();
        require(kl1_vk_plan_run(plan.get(),n+1,ranges,mapped,&stats)==status,"cached plan status");
        if(!status)require(stats.matrix_calls==calls && data[64]==expected,
                           "unexpected cached scalar result or recomputation");
    };

    // 64th input and 64th stage. A hit on the last retained stage cuts
    // off the entire chain, including the unretained initial steps.
    Kl1VkStep chain[64]{};
    for(uint32_t i=0;i<63;++i)chain[i]={unit,i?63+i:0,i+1,UINT32_MAX};
    chain[63]={unit,126,0,UINT32_MAX};
    auto longest=make(0,64,64,chain);
    require(!kl1_vk_plan_cache_steps(longest.get(),uint64_t(3)<<61) &&
            kl1_vk_plan_cache_steps(longest.get(),top)==KL1_VK_INVALID,"high bit handling");
    run(longest,64,UINT64_MAX,64,1);
    run(longest,64,0,1,1);
    data[63]=2; run(longest,64,top,2,2);
    data[0]=3; run(longest,64,1,64,18);
    kl1vk::mock_error=true;
    run(longest,64,1,0,0,KL1_VK_DEVICE_ERROR);
    kl1vk::mock_error=false;
    run(longest,64,0,0,0,KL1_VK_DEVICE_ERROR);
    require(kl1_vk_plan_cache_steps(longest.get(),0)==KL1_VK_INVALID,"reset a poisoned plan");

    // Stage 0 needs a scratch slot, which would clobber a reused stage 1
    // if the latter borrowed a slot previously used for that scratch.
    auto scaled=unit;scaled.alpha=2;scaled.activation=KL1_VK_RELU;
    const Kl1VkStep branches[]={{scaled,0,1,0},{unit,2,3,0},{unit,4,5,0}};
    auto disjoint=make(0,4,3,branches);
    require(!kl1_vk_plan_cache_steps(disjoint.get(),2),"pin disjoint branch");
    data[2]=5; run(disjoint,4,15,3,30);
    data[0]=2; run(disjoint,4,1,2,20);

    // A clean retained consumer must not skip an ancestor needed by a
    // second path. The residual C participates in invalidation as well.
    const Kl1VkGemm add{1,1,1,1,0,0,1,1,1,1,1};
    const Kl1VkStep dag[]={{unit,0,1,0},{add,4,1,2},{add,4,3,5}};
    auto shared=make(0,4,3,dag);
    require(!kl1_vk_plan_cache_steps(shared.get(),2),"pin shared branch");
    run(shared,4,15,3,9);
    data[3]=3; run(shared,4,8,2,13);
    data[2]=4; run(shared,4,4,3,12);
    data[1]=2; run(shared,4,2,3,24);

    // All 8 retention policies and 16 update masks on a fork and join.
    // Input 3 reaches the result only through the gate of stage 1.
    const Kl1VkGemm gate{1,1,1,1,KL1_VK_GATE_C,KL1_VK_RELU,2,.5f,1,1,1};
    const Kl1VkStep fork[]={{unit,0,1,0},{gate,4,2,3},{unit,4,2,0},{unit,5,6,0}};
    for (uint32_t mask=0;mask<8;++mask) {
        auto plan=make(0,4,4,fork);
        require(!kl1_vk_plan_cache_steps(plan.get(),mask),"pin fork branches");
        std::fill_n(data,4,1.f);
        run(plan,4,15,4,1);
        for (uint32_t changed=0;changed<16;++changed) {
            for (uint32_t i=0;i<4;++i)
                if (changed&(1u<<i)) data[i]=data[i]==5?1:data[i]+1;
            const bool left=!(mask&2)||changed;
            const bool right=!(mask&4)||(changed&7);
            const bool both=(left||right)&&(!(mask&1)||(changed&3));
            const float x=data[0]*data[1]*data[2];
            run(plan,4,changed,1+left+right+both,x*x*data[3]);
        }
    }
    std::puts("cached plan boundary and failure cases passed");
}
#endif

void check_plans(bool benchmark) {
#ifdef KL1_VK_MOCK_TEST
    boundaries();
#endif
    import_pair(true);
    for (uint32_t pd : {0u,1u}) {
        cross_attention(pd,false);
        if(benchmark)cross_attention(pd,true);
    }
}
} // namespace cached_plan
