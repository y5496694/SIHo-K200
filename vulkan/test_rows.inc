// A packed row interval replaces K and V in place. Compare an unchanged
// SPIR-V plan receiving complete snapshots to one receiving row updates.
namespace row_updates {
using cached_plan::Plan;

void attention(uint32_t pd, bool masked, bool bench) {
    // Same shapes and XDNN calls as the existing GQA and MHA tests.
    const uint32_t heads=masked?2:8, group=masked?1:4, kv_heads=heads/group;
    const uint32_t width=masked?32:64, queries=masked?5:1, keys=masked?17:2048;
    const uint32_t inputs=masked?4:3;
    const auto qk=load("build/scores.spv"), pv=load("build/import_grouped.spv");
    const Kl1VkGroupedGemm a{{queries,keys,width,heads,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,
        1.f/std::sqrt(float(width)),masked?1.f:0.f,masked?1u:0u,
        masked?queries:0u,masked?keys:0u},group};
    const Kl1VkGroupedGemm b{{queries,width,keys,heads,0,KL1_VK_IDENTITY,1,0,0,0,0},group};
    const Kl1VkShaderStep steps[]={
        {qk.data(),qk.size()*4,1,queries,heads,&a,sizeof(a),4,
         {{0,0,0},{0,1,1},{0,2,masked?3u:UINT32_MAX},{0,3,inputs}}},
        {pv.data(),pv.size()*4,(width+15)/16,(queries+15)/16,heads,&b,sizeof(b),4,
         {{0,0,inputs},{0,1,2},{0,2,UINT32_MAX},{0,3,inputs+1}}}
    };
    auto make=[&](){
        Kl1VkPlan *plan=nullptr;
        require(!kl1_vk_plan_create_spirv(pd,inputs,2,steps,&plan),"row attention SPIR-V import");
        Plan result(plan,kl1_vk_plan_destroy);
        require(!kl1_vk_plan_cache_steps(plan,1) && !kl1_vk_plan_cache_preprocessing(plan,1),
                "row attention cache configuration");
        return result;
    };
    auto complete=make(), partial=make();
    const auto sa=sizes(a.op,group), sb=sizes(b.op,group);
    VkDeviceSize bytes[]={sa[0],sa[1],sb[1],sa[2],sb[3]};
    bytes[inputs]=sb[3];
    const VkDeviceSize packed[]={4*kv_heads*width*3,4*kv_heads*width*3};
    Fixture vk, updates;
    vk.open(); vk.allocate(inputs+1,bytes);
    updates.open(); updates.allocate(2,packed);
    auto ptr=[&](uint32_t i){return static_cast<float *>(vk.mapped[i]);};
    auto patch=[&](uint32_t i){return static_cast<float *>(updates.mapped[i-1]);};
    for (uint32_t i=0;i<inputs;++i) fill_values(ptr(i),bytes[i],339+i);
    // The last query is entirely masked. The other queries see different
    // causal prefixes. Uploaded mask values are never computed by the bridge.
    auto mask=[&](uint32_t prefix){
        for (uint32_t i=0; i<queries; ++i)
            for (uint32_t j=0; j<keys; ++j)
                ptr(3)[i*keys+j] = (i==queries-1 || j>=prefix+i) ? grouped_attention::blocked : 0.f;
    };
    if (masked) mask(3);

    // A new plan cannot consume partially initialized device inputs.
    Kl1VkRows cold[4]{};
    cold[1]={1,1};
    ptr(inputs)[0]=42;
    require(kl1_vk_plan_run_rows(partial.get(),inputs+1,vk.ranges,vk.mapped,cold,nullptr)
               ==KL1_VK_INVALID && ptr(inputs)[0]==42,"partial cold start");
    const uint32_t all=(1u<<inputs)-1;
    std::vector<float> result(sb[3]/4);
    Kl1VkStats reports[2]{};
    uint64_t reserved=0;
    std::vector<double> times[2];
    double worst=0, shader_error=0;
    uint32_t runs=0;
    auto run=[&](uint32_t change,uint32_t first,uint32_t rows,bool timed=false){
        const bool initial=!runs;
        const uint64_t slice=uint64_t(rows)*width*4;
        const bool scores=change&(1|2|8);
        if (!initial) {
            if (change&1) fill_values(ptr(0),sa[0],355+runs);
            for (uint32_t i : {1u,2u}) if (change&(1u<<i)) {
                fill_values(patch(i),slice*kv_heads,475+runs*7+i);
                for (uint32_t h=0; h<kv_heads; ++h)
                    std::copy_n(patch(i)+h*rows*width,rows*width,ptr(i)+(h*keys+first)*width);
            }
            if (change&8) mask(8+runs%5);
        }
        for (uint32_t turn=0;turn<2;++turn) {
            const uint32_t update=turn^(runs%2);
            VkMappedMemoryRange ranges[5]{};
            void *mapped[5]{};
            Kl1VkRows spans[4]{};
            uint64_t sent=0;
            uint32_t copies=0,reused=0;
            for (uint32_t i=0;i<=inputs;++i) {
                if (i!=inputs && !(change&(1u<<i))) {
                    ++reused;
                    continue;
                }
                if (update && !initial && (i==1 || i==2)) {
                    ranges[i]=updates.ranges[i-1];
                    ranges[i].size=slice*kv_heads;
                    mapped[i]=patch(i);
                    spans[i]={first,rows};
                    copies+=kv_heads;
                } else {
                    ranges[i]=vk.ranges[i];
                    mapped[i]=ptr(i);
                    if (i!=inputs) ++copies;
                }
                if (i!=inputs) sent+=ranges[i].size;
            }
            auto &s=reports[update];
            std::fill_n(ptr(inputs),result.size(),std::numeric_limits<float>::quiet_NaN());
            const auto start=std::chrono::steady_clock::now();
            const int rc=update ? kl1_vk_plan_run_rows(partial.get(),inputs+1,ranges,mapped,spans,&s)
                                : kl1_vk_plan_run(complete.get(),inputs+1,ranges,mapped,&s);
            const double ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start).count();
            if (timed) times[update].push_back(ms);
            require(!rc,"row attention run failed");
            if (initial && !turn) reserved=s.reserved_bytes;
            const uint32_t calls=!scores?1:!masked?4:initial?10:8;
            require(s.reserved_bytes==reserved && s.uploaded_bytes==sent &&
                    s.downloaded_bytes==sb[3] && s.uploads==copies && s.reused_inputs==reused &&
                    s.matrix_calls==1u+scores && s.kernels==calls,"unexpected row transfers or cache hit");
            if (!turn) std::copy_n(ptr(inputs),result.size(),result.begin());
            else require(!std::memcmp(ptr(inputs),result.data(),sb[3]),"row update changed result bits");
        }
        const auto weights=expected_gemm(a.op,ptr(0),ptr(1),masked?ptr(3):nullptr,group);
        const auto ref=expected_gemm(b.op,weights.data(),ptr(2),nullptr,group);
        worst=std::max(worst,relative_error(result.data(),ref.data(),ref.size()));
        require(worst<.001,"row update vs CPU");
        if (masked)
            for (uint32_t h=0;h<heads;++h)
                for (uint32_t j=0;j<width;++j)
                    require(result[((h+1)*queries-1)*width+j]==0.f,"blocked row not zero");
        if (runs==1) {
            // Only the test builds a separate Lavapipe reference. It sees
            // the first patched K/V content as a complete snapshot.
            Fixture logits, product;
            logits.open(); logits.allocate(4,sa.data());
            product.open(); product.allocate(4,sb.data());
            std::memcpy(logits.mapped[0],ptr(0),sa[0]);
            std::memcpy(logits.mapped[1],ptr(1),sa[1]);
            if (masked) std::memcpy(logits.mapped[2],ptr(3),sa[2]);
            logits.reference(qk,&a,sizeof(a),1,queries,heads);
            std::memcpy(product.mapped[0],logits.mapped[3],sb[0]);
            std::memcpy(product.mapped[1],ptr(2),sb[1]);
            product.reference(pv,&b,sizeof(b),(width+15)/16,(queries+15)/16,heads);
            const auto *shader=static_cast<float *>(product.mapped[3]);
            shader_error=relative_error(result.data(),shader,result.size());
            require(shader_error<.001 && relative_error(shader,ref.data(),ref.size())<1e-5,
                    "patched attention vs shader");
        }
        ++runs;
    };
    run(all,0,0);
    run(all,0,3);
    run(4,1,1);                 // V only. Reuse the cached score matrix.
    run(2,0,2);                 // K only. Scores must refresh.
    run(0,0,0);                 // Retain all snapshots.
    run(all,keys-3,3);          // Exact end boundary in every head.
    run(4,keys-1,1);
    if (masked) run(8,0,0);     // The mask also invalidates probabilities.
    if (bench) {
        // Replace a single slot of each full K/V window, crossing the
        // physical wraparound between calls. No head expansion on either side.
        for (uint32_t j=0;j<9;++j) run(all,(keys-4+j)%keys,1,true);
        for (auto &series:times) std::sort(series.begin(),series.end());
        const auto &before=reports[0], &after=reports[1];
        std::printf("KV window PD%u pairs=%zu heads=%u kv_heads=%u keys=%u width=%u "
                    "full_ms=%.6f patch_ms=%.6f full_upload=%llu patch_upload=%llu "
                    "full_copies=%u patch_copies=%u download=%llu kernels=%u reserved=%llu\n",
                    pd,times[0].size(),heads,kv_heads,keys,width,times[0][4],times[1][4],
                    (unsigned long long)before.uploaded_bytes,(unsigned long long)after.uploaded_bytes,
                    before.uploads,after.uploads,(unsigned long long)after.downloaded_bytes,after.kernels,
                    (unsigned long long)reserved);
    }
    std::printf("KV rows PD%u masked=%d runs=%u bit_mismatches=0 KL1/Vulkan=%.8g "
                "max_relative_L2=%.8g\n",pd,masked,runs,shader_error,worst);
}

#ifdef KL1_VK_MOCK_TEST
// A shared transposed A is expanded on the card. A scaled C is retained
// separately. Both preparations and the first projection are cacheable.
void boundaries() {
    const Kl1VkGemm project{3,2,4,2,KL1_VK_TRANSPOSE_A|KL1_VK_SHARE_A,0,1,.5f,1,3,2};
    const Kl1VkGemm output{3,1,2,2,0,0,1,0,0,0,0};
    const Kl1VkStep graph[]={{project,0,1,2},{output,4,3,0}};
    auto plan=cached_plan::make(0,4,2,graph);
    auto *raw=plan.get();
    require(!kl1_vk_plan_cache_steps(raw,1) && !kl1_vk_plan_cache_preprocessing(raw,1),
            "row cache setup");
    const uint32_t batches[]={1,2,1,2}, rows[]={4,4,3,2}, cols[]={3,2,2,1};
    const VkDeviceSize bytes[]={48,64,24,16,24,68};
    Fixture vk;
    vk.open(); vk.allocate(6,bytes);
    auto ptr=[&](uint32_t i){return static_cast<float *>(vk.mapped[i]);};
    for (uint32_t i=0;i<4;++i) std::fill_n(ptr(i),bytes[i]/4,1.f);
    Kl1VkRows spans[4]={{0,4},{0,4},{0,3},{0,2}};
    Kl1VkStats stats{};
    require(!kl1_vk_plan_run_rows(raw,5,vk.ranges,vk.mapped,spans,&stats) &&
            stats.kernels==6 && stats.uploads==4 && stats.uploaded_bytes==152,
            "explicit full-row initialization");
    auto validate=[&](){
        auto projection=expected_gemm(project,ptr(0),ptr(1),ptr(2));
        auto result=expected_gemm(output,projection.data(),ptr(3),nullptr);
        require(!std::memcmp(ptr(4),result.data(),bytes[4]),"row cache result");
    };
    validate();

    VkMappedMemoryRange ranges[5]={{},{},{},{},vk.ranges[4]};
    void *mapped[5]={nullptr,nullptr,nullptr,nullptr,ptr(4)};
    std::fill_n(spans,4,Kl1VkRows{});
    uint32_t valid=0,invalid=0;
    auto reject=[&](int expected=KL1_VK_INVALID){
        std::fill_n(ptr(4),6,-17.f);
        stats.uploaded_bytes=UINT64_MAX;
        require(kl1_vk_plan_run_rows(raw,5,ranges,mapped,spans,&stats)==expected &&
                stats.uploaded_bytes==UINT64_MAX && std::all_of(ptr(4),ptr(4)+6,[](float v){return v==-17.f;}),
                "invalid row update accepted or wrote output");
        ++invalid;
    };
    // The first upload must stay pending until every binding is validated.
    spans[0]={1,2};
    ranges[0]=vk.ranges[5];
    mapped[0]=ptr(5);
    std::fill_n(ptr(5),17,99.f);
    mapped[1]=ptr(1);
    ranges[1]=vk.ranges[1];
    for (auto bad : {Kl1VkRows{1,0},{4,1},{5,0},{3,2},{UINT32_MAX,2},{1,UINT32_MAX}}) {
        spans[1]=bad;
        reject();
    }
    spans[1]={1,1};
    ranges[1].size=8; reject(); // only one batch supplied
    ranges[1].size=15; reject();
    ranges[1].size=VK_WHOLE_SIZE; reject();
    ranges[1].size=16;
    ranges[1].offset=UINT64_MAX-3; reject();
    ranges[1].offset=0;
    ranges[1].memory=ranges[4].memory; reject();
    ranges[1].memory=vk.ranges[1].memory;
    mapped[1]=ptr(4)+5; reject();
    mapped[1]=reinterpret_cast<void *>(UINTPTR_MAX-3); reject();
    mapped[1]=nullptr; reject();
    ranges[1]={}; reject(); // a patch cannot be a NULL reuse
    spans[1]={0,4}; reject();
    spans[1]={};
    kl1vk::mock_guard=false; reject(KL1_VK_NOT_GUARDED);
    kl1vk::mock_guard=true;
    spans[0]={}; ranges[0]={}; mapped[0]=nullptr;
    require(!kl1_vk_plan_run_rows(raw,5,ranges,mapped,nullptr,&stats) &&
            !stats.uploads && stats.kernels==1,"reuse after rejected patch");
    validate(); // checks the cached result
    mapped[1]=ptr(1); ranges[1]=vk.ranges[1];
    require(!kl1_vk_plan_run(raw,5,ranges,mapped,&stats),"rerun after invalid patch");
    mapped[1]=nullptr; ranges[1]={};
    validate(); // checks the retained A

    // Exhaust every contiguous row range in every physical (untransposed)
    // input, including nonzero Vulkan offsets and the all-rows fast path.
    for (uint32_t i=0;i<4;++i) {
        for (uint32_t first=0;first<rows[i];++first) {
            for (uint32_t n=1;n<=rows[i]-first;++n) {
                const uint32_t elements=n*cols[i]*batches[i], payload=elements*4;
                auto *src=ptr(5)+1;
                for (uint32_t j=0;j<elements;++j) src[j]=float((valid+j)%13+1)/8;
                for (uint32_t b=0;b<batches[i];++b)
                    std::copy_n(src+b*n*cols[i],n*cols[i],ptr(i)+(b*rows[i]+first)*cols[i]);
                spans[i]={first,n};
                ranges[i]=vk.ranges[5]; ranges[i].offset=4; ranges[i].size=payload;
                mapped[i]=src;
                const uint32_t calls[]={5,3,4,1};
                require(!kl1_vk_plan_run_rows(raw,5,ranges,mapped,spans,&stats) &&
                        stats.uploaded_bytes==payload && stats.reused_inputs==3 &&
                        stats.uploads==(n==rows[i]?1:batches[i]) && stats.kernels==calls[i] &&
                        stats.matrix_calls==(i==3?1u:2u),"row shape or invalidation counters");
                validate();
                spans[i]={}; ranges[i]={}; mapped[i]=nullptr;
                ++valid;
            }
        }
    }
    spans[1]={1,1}; mapped[1]=ptr(5); ranges[1]=vk.ranges[5];
    kl1vk::mock_error=true; reject(KL1_VK_DEVICE_ERROR);
    kl1vk::mock_error=false; reject(KL1_VK_DEVICE_ERROR);
    std::printf("KV rows offline intervals=%u invalid_or_failed=%u\n",valid,invalid);
}
#endif

void test_plans(bool bench) {
#ifdef KL1_VK_MOCK_TEST
    boundaries();
#endif
    for (auto pd:{0u,1u}) {
        attention(pd,true,false);
        attention(pd,false,bench);
    }
}
} // namespace row_updates
