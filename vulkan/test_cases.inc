// The reference evaluates row-major tensors directly. It does not use the
// bridge's shape inference, graph lowering, temporary slots or executor.
std::vector<float> expected_gemm(Kl1VkGemm p, const float *a, const float *b, const float *c,
                                 uint32_t b_group=1) {
    std::vector<float> out(p.batch * p.m * p.n);
    for (uint32_t z=0; z<p.batch; ++z) {
        const float *x=a+((p.flags&KL1_VK_SHARE_A) ? 0 : z*p.m*p.k);
        const float *w=b+((p.flags&KL1_VK_SHARE_B) ? 0 : (z/b_group)*p.k*p.n);
        for (uint32_t i=0; i<p.m; ++i) {
            auto y=out.data()+(z*p.m+i)*p.n;
            for (uint32_t j=0; j<p.n; ++j) {
                double sum=0;
                for (uint32_t t=0; t<p.k; ++t) {
                    double left=x[(p.flags&KL1_VK_TRANSPOSE_A) ? t*p.m+i : i*p.k+t];
                    double right=w[(p.flags&KL1_VK_TRANSPOSE_B) ? j*p.k+t : t*p.n+j];
                    sum+=left*right;
                }
                sum*=p.alpha;
                double gate=1.;
                if (p.beta) {
                    size_t index=((z%p.c_batch)*p.c_rows+(i%p.c_rows))*p.c_cols+(j%p.c_cols);
                    if (p.flags&KL1_VK_GATE_C) gate=double(p.beta)*c[index];
                    else sum+=double(p.beta)*c[index];
                }
                if (p.activation==KL1_VK_RELU) sum=std::max(sum,0.);
                if (p.activation==KL1_VK_SILU) sum/=1+std::exp(-sum);
                if (p.activation==KL1_VK_SIGMOID) sum=1/(1+std::exp(-sum));
                if (p.activation==KL1_VK_GELU) sum*=.5*(1+std::erf(sum/std::sqrt(2.)));
                y[j]=float(sum*gate);
            }
            if (p.activation==KL1_VK_SOFTMAX) {
                auto mx=*std::max_element(y,y+p.n);
                if (mx==-std::numeric_limits<float>::infinity()) {
                    std::fill_n(y,p.n,0.f);
                    continue;
                }
                double s=0;
                for (uint32_t j=0; j<p.n; ++j) s+=std::exp(double(y[j])-mx);
                for (uint32_t j=0; j<p.n; ++j) y[j]=float(std::exp(double(y[j])-mx)/s);
            }
        }
    }
    return out;
}

constexpr Kl1VkGemm cases[]={
    {32,64,64,1,0,KL1_VK_IDENTITY,1,0,0,0,0},
    {13,29,32,3,KL1_VK_TRANSPOSE_B|KL1_VK_SHARE_B,KL1_VK_SILU,.75f,1,1,1,29},
    {17,37,32,2,KL1_VK_TRANSPOSE_A,KL1_VK_RELU,-.5f,.25f,2,17,1},
    {7,31,64,2,KL1_VK_TRANSPOSE_A|KL1_VK_TRANSPOSE_B,KL1_VK_SIGMOID,1,1,2,7,31},
    {9,24,32,3,KL1_VK_SHARE_A|KL1_VK_TRANSPOSE_B,KL1_VK_IDENTITY,1,1,1,1,1},
    {15,32,32,2,KL1_VK_SHARE_A|KL1_VK_SHARE_B,KL1_VK_GELU,1,-.5f,2,1,32}
};

std::array<VkDeviceSize,4> sizes(Kl1VkGemm p, uint32_t b_group=1) {
    return {4ull*p.m*p.k*((p.flags&KL1_VK_SHARE_A) ? 1 : p.batch),
            4ull*p.n*p.k*((p.flags&KL1_VK_SHARE_B) ? 1 : p.batch/b_group),
            p.beta ? 4ull*p.c_batch*p.c_rows*p.c_cols : 4ull, // Valid dummy binding in GLSL.
            4ull*p.batch*p.m*p.n};
}

void fill_values(void *ptr, size_t bytes, uint32_t seed) {
    auto *x=static_cast<float *>(ptr);
    std::mt19937 rng(seed);
    std::generate_n(x,bytes/4,[&](){return (int(rng()%1025)-512)/1024.0f;});
}

void test_gemm(const std::vector<uint32_t> &words, Kl1VkGemm p) {
    Fixture vk;
    vk.open();
    const auto size=sizes(p);
    vk.allocate(4,size.data());
    auto a=static_cast<float *>(vk.mapped[0]);
    auto b=static_cast<float *>(vk.mapped[1]);
    auto c=static_cast<float *>(vk.mapped[2]);
    auto y=static_cast<float *>(vk.mapped[3]);
    for (int i=0; i<3; ++i) fill_values(vk.mapped[i],size[i],209+i+p.flags);
    const auto ref=expected_gemm(p,a,b,c);
    const auto rows=(p.m+7)/8, cols=(p.n+7)/8;
    std::fill_n(y,ref.size(),std::numeric_limits<float>::quiet_NaN());
    vk.reference(words,&p,sizeof(p),cols,rows,p.batch);
    const std::vector<float> shader(y,y+ref.size());
    const double ref_err=relative_error(shader.data(),ref.data(),ref.size());
    const double tol=p.activation==KL1_VK_GELU ? .002 : .0005;
    require(ref_err<(p.activation==KL1_VK_GELU ? .002 : .00001),"GEMM shader vs CPU");
    std::fill_n(y,ref.size(),std::numeric_limits<float>::quiet_NaN());
    Kl1VkStats stats{};
    int rc=kl1_vk_dispatch_gemm(words.data(),words.size()*4,cols,rows,p.batch,&p,
                                vk.ranges,vk.mapped,&stats);
    std::printf("gemm M=%u N=%u K=%u batch=%u flags=%u activation=%u status=%d\n",
                p.m,p.n,p.k,p.batch,p.flags,p.activation,rc);
    require(rc==KL1_VK_SUCCESS,"KL1 GEMM dispatch failed");
    double err=relative_error(y,shader.data(),ref.size());
    std::printf("gemm Vulkan/CPU=%.8g KL1/Vulkan=%.8g kernels=%u upload=%llu download=%llu\n",
                ref_err,err,stats.kernels,(unsigned long long)stats.uploaded_bytes,
                (unsigned long long)stats.downloaded_bytes);
    require(err<tol,"GEMM numeric mismatch");
    require(stats.matrix_calls==1 && stats.uploads==(p.beta ? 3u : 2u) &&
            stats.uploaded_bytes==size[0]+size[1]+(p.beta ? size[2] : 0) &&
            stats.downloaded_bytes==size[3],"GEMM transfer counts");
}

void reject_invalid(const std::vector<uint32_t> &code) {
    Fixture vk;
    vk.open();
    auto p=cases[1];
    const auto size=sizes(p);
    vk.allocate(4,size.data());
    auto y=static_cast<float *>(vk.mapped[3]);
    std::fill_n(y,size[3]/4,12.f);
    const auto x=(p.n+7)/8,r=(p.m+7)/8;
    auto dispatch=[&](const uint32_t *words,size_t bytes,uint32_t z) {
        return kl1_vk_dispatch_gemm(words,bytes,x,r,z,&p,vk.ranges,vk.mapped,nullptr);
    };
    auto invalid=[&](){
        require(dispatch(code.data(),code.size()*4,p.batch)==KL1_VK_INVALID,"GEMM accepted invalid input");
    };
    auto changed=code;
    changed[2]^=1;
    require(dispatch(changed.data(),changed.size()*4,p.batch)==KL1_VK_UNSUPPORTED_SHADER &&
            dispatch(code.data(),code.size()*4-4,p.batch)==KL1_VK_UNSUPPORTED_SHADER &&
            dispatch(nullptr,0,p.batch)==KL1_VK_UNSUPPORTED_SHADER,"shader mismatch accepted");
    require(dispatch(code.data(),code.size()*4,1)==KL1_VK_INVALID,"wrong group count");
    p.flags|=16; invalid(); p=cases[1];
    p.activation=KL1_VK_SOFTMAX; invalid(); p=cases[1];
    p.alpha=std::numeric_limits<float>::infinity(); invalid(); p=cases[1];
    p.beta=std::numeric_limits<float>::quiet_NaN(); invalid(); p=cases[1];
    p.c_rows=2; invalid(); p=cases[1];
    p.c_cols=0; invalid(); p=cases[1];
    p.beta=0; invalid(); p=cases[1];
    p.k=UINT32_MAX; invalid(); p=cases[1];
    p.batch=0; invalid(); p=cases[1];
    for (int i=0; i<4; ++i) {
        auto s=vk.ranges[i];
        auto ptr=vk.mapped[i];
        vk.ranges[i].size--; invalid(); vk.ranges[i]=s;
        vk.ranges[i].size=VK_WHOLE_SIZE; invalid(); vk.ranges[i]=s;
        vk.ranges[i].offset=UINT64_MAX-3; invalid(); vk.ranges[i]=s;
        vk.ranges[i].offset=2; invalid(); vk.ranges[i]=s;
        vk.ranges[i].memory=VK_NULL_HANDLE; invalid(); vk.ranges[i]=s;
        vk.mapped[i]=static_cast<char *>(ptr)+1; invalid(); vk.mapped[i]=ptr;
        vk.mapped[i]=nullptr; invalid(); vk.mapped[i]=ptr;
        if (i<3) {
            vk.ranges[i].memory=vk.ranges[3].memory; invalid(); vk.ranges[i]=s;
            vk.mapped[i]=y+1; invalid(); vk.mapped[i]=ptr;
        }
    }
    require(std::all_of(y,y+size[3]/4,[](float v){ return v==12.f; }),"invalid call wrote output");

    Kl1VkPlan *bad=nullptr;
    Kl1VkStep node{p,0,1,2};
    auto reject=[&](uint32_t inputs,uint32_t steps) {
        require(kl1_vk_plan_create(0,inputs,steps,&node,&bad)==KL1_VK_INVALID && !bad,
                "invalid plan accepted");
    };
    reject(0,1); reject(65,1); reject(3,65); reject(3,0); reject(4,1);
    node.a=3; reject(3,1); // forward reference
    node.a=1; reject(3,1); // same storage, incompatible dimensions
    node=Kl1VkStep{p,0,1,2}; node.op.flags=UINT32_MAX; reject(3,1);
    node=Kl1VkStep{p,0,1,2}; node.op.m=UINT32_MAX; node.op.n=UINT32_MAX;
    node.op.batch=UINT32_MAX; reject(3,1);
    node=Kl1VkStep{{16384,1,8192,2,KL1_VK_SHARE_A,0,1,0,0,0,0},0,1,0};
    reject(2,1); // Expanding A would exceed 512 MiB.
    kl1_vk_plan_destroy(nullptr);
    std::puts("gemm modified shader, range, alias, shape, graph and overflow checks passed");
}

// Two operator graphs. A single download follows both matrix calls, even
// when a later residual consumes the first input or an attention mask is used.
void plan_roundtrip(bool attention) {
    const uint32_t b=2, r=7, k=32, n=19;
    const uint32_t share=attention ? 0u : uint32_t(KL1_VK_SHARE_B);
    const Kl1VkStep steps[]={
        {{r,n,k,b,KL1_VK_TRANSPOSE_B|share,attention ? KL1_VK_SOFTMAX : KL1_VK_SILU,
          attention ? float(1/std::sqrt(double(k))) : 1.f,1.f,1,attention ? r : 1,n},0,1,2},
        {{r,k,n,b,share,KL1_VK_IDENTITY,1.f,1.f,b,r,k},4,3,0}
    };
    const auto s=sizes(steps[0].op);
    const VkDeviceSize bytes[]={s[0],s[1],s[2],s[1],s[0]};
    Fixture vk;
    vk.open();
    vk.allocate(5,bytes);
    auto ptr=[&](uint32_t i){return static_cast<float *>(vk.mapped[i]);};
    for (int i=0; i<4; ++i) fill_values(vk.mapped[i],bytes[i],505+i);
    if (attention)
        for (uint32_t i=0; i<r; ++i)
            for (uint32_t j=i+1; j<n; ++j) ptr(2)[i*n+j]=-1000.f;
    auto y=ptr(4);
    Kl1VkPlan *plan=nullptr;
    require(!kl1_vk_plan_create(attention ? 1 : 0,4,2,steps,&plan),"cannot create resident plan");
    std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(plan,kl1_vk_plan_destroy);
    Kl1VkStats report{};
    auto run=[&](uint32_t mask,uint32_t count=5) {
        VkMappedMemoryRange ranges[5]{};
        void *mapped[5]{};
        for (uint32_t i=0; i<5; ++i) if (i==4 || (mask&(1u<<i))) {
            ranges[i]=vk.ranges[i]; mapped[i]=vk.mapped[i];
        }
        return kl1_vk_plan_run(plan,count,ranges,mapped,&report);
    };
    require(run(15,4)==KL1_VK_INVALID && run(7)==KL1_VK_INVALID,"cold plan accepted missing input");
    const uint32_t uploads[]={15,1,2,0};
    uint64_t reserved=0;
    for (uint32_t i=0; i<4; ++i) {
        if (i==1) fill_values(vk.mapped[0],bytes[0],921);
        if (i==2) fill_values(vk.mapped[1],bytes[1],733);
        auto hidden=expected_gemm(steps[0].op,ptr(0),ptr(1),ptr(2));
        auto expected=expected_gemm(steps[1].op,hidden.data(),ptr(3),ptr(0));
        std::fill_n(y,b*r*k,std::numeric_limits<float>::quiet_NaN());
        if (i==1) {
            vk.ranges[4].size-=4;
            require(run(uploads[i])==KL1_VK_INVALID && std::isnan(y[0]),"warm plan accepted short output");
            vk.ranges[4].size+=4;
        }
        int rc=run(uploads[i]);
        require(rc==KL1_VK_SUCCESS,"resident plan execution failed");
        uint64_t uploaded=0;
        uint32_t active=0;
        for (uint32_t t=0; t<4; ++t) if (uploads[i]&(1u<<t)) { uploaded+=bytes[t]; ++active; }
        if (!i) reserved=report.reserved_bytes;
        require(report.matrix_calls==2 && report.downloaded_bytes==bytes[4] &&
                report.uploaded_bytes==uploaded && report.uploads==active &&
                report.reused_inputs==4-active && report.reserved_bytes==reserved &&
                report.kernels==(attention ? 11u : 5u),"resident transfer or launch mismatch");
        double err=relative_error(y,expected.data(),expected.size());
        std::printf("plan %s PD%d run=%u relative_L2=%.8g kernels=%u reuse=%u upload=%llu download=%llu HBM=%llu\n",
                    attention ? "attention" : "MLP",int(attention),i,err,report.kernels,
                    report.reused_inputs,(unsigned long long)report.uploaded_bytes,
                    (unsigned long long)report.downloaded_bytes,(unsigned long long)reserved);
        require(err<.001,"two-step output outside tolerance");
    }
}

#ifdef KL1_VK_MOCK_TEST
void mock_sweep() {
    Fixture vk;
    vk.open();
    const VkDeviceSize bytes[]={4096,4096,4096,4096};
    vk.allocate(4,bytes);
    auto ptr=[&](uint32_t i){return static_cast<float *>(vk.mapped[i]);};
    for (int i=0; i<3; ++i) fill_values(vk.mapped[i],bytes[i],200+i);
    auto y=ptr(3);
    double worst=0;
    uint32_t total=0;
    for (uint32_t f=0; f<32; ++f)
        for (uint32_t mode=0; mode<9; ++mode)
            for (uint32_t activation=0; activation<=KL1_VK_SOFTMAX; ++activation) {
                if ((f&KL1_VK_GATE_C) && (mode==8 || activation==KL1_VK_SOFTMAX)) continue;
                Kl1VkGemm p{7,11,9,3,f,activation,-.75f,mode==8 ? 0.f : .5f,
                            mode&4 ? 3u : 1u,mode&2 ? 7u : 1u,mode&1 ? 11u : 1u};
                if (!p.beta) p.c_batch=p.c_rows=p.c_cols=0;
                auto e=expected_gemm(p,ptr(0),ptr(1),ptr(2));
                auto sizes_now=sizes(p);
                for (int i=0; i<4; ++i) vk.ranges[i].size=sizes_now[i];
                std::fill_n(y,1024,std::numeric_limits<float>::quiet_NaN());
                require(!kl1_vk_gemm(0,&p,vk.ranges,vk.mapped,nullptr),"mock sweep rejected");
                double error=relative_error(y,e.data(),e.size());
                require(error<2e-6 && std::isnan(y[e.size()]),"mock mismatch or overrun");
                worst=std::max(worst,error);
                ++total;
            }

    // Fan-out, a residual referencing an earlier value, and a long chain
    // with a bounded number of live temporaries.
    for (int i=0; i<4; ++i) vk.ranges[i].size=bytes[i];
    const Kl1VkGemm unit{8,8,8,1,0,0,1,0,0,0,0};
    std::fill_n(ptr(1),64,0.f);
    for (int i=0; i<8; ++i) ptr(1)[9*i]=1.f;
    std::vector<Kl1VkStep> steps;
    for (uint32_t i=0; i<64; ++i) {
        Kl1VkStep node{unit,i ? i+1 : 0,1,2};
        if (i==63) {
            node.op.beta=1.f;
            node.op.c_batch=1; node.op.c_rows=8; node.op.c_cols=8;
        }
        steps.push_back(node);
    }
    Kl1VkPlan *plan=nullptr;
    require(!kl1_vk_plan_create(1,2,steps.size(),steps.data(),&plan),"64-step plan rejected");
    std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(plan,kl1_vk_plan_destroy);
    Kl1VkStats stats{};
    auto run=[&]{return kl1_vk_plan_run(plan,3,vk.ranges,vk.mapped,&stats);};
    kl1vk::mock_guard=false;
    require(run()==KL1_VK_NOT_GUARDED,"unguarded call");
    kl1vk::mock_guard=true;
    require(!run() && stats.matrix_calls==64 && stats.reserved_bytes==5*256,
            "resident slot liveness");
    for (int i=0; i<64; ++i) require(ptr(2)[i]==2*ptr(0)[i],"long residual lost");
    kl1vk::mock_error=true;
    require(run()==KL1_VK_DEVICE_ERROR && std::strstr(kl1_vk_last_error(),"simulated"),
            "simulated failure ignored");
    kl1vk::mock_error=false;
    require(run()==KL1_VK_DEVICE_ERROR,"failed plan reused");
    std::printf("offline sweep=%u max_relative_L2=%.9g, 64-step storage and failure checks passed\n",total,worst);
}
#endif

// Two projections on a persistent plan. Alternate the order of the full-upload
// and cached-weight runs, using the same fresh input for both runs of a pair.
void benchmark() {
    constexpr uint32_t rows=64, width=768, hidden=1024;
    const Kl1VkStep steps[]={
        {{rows,hidden,width,1,KL1_VK_TRANSPOSE_B,KL1_VK_SILU,1,1,1,1,hidden},0,1,2},
        {{rows,width,hidden,1,KL1_VK_TRANSPOSE_B,KL1_VK_IDENTITY,1,1,1,rows,width},4,3,0}
    };
    const VkDeviceSize bytes[]={4*rows*width,4*width*hidden,4*hidden,4*width*hidden,4*rows*width};
    Fixture vk;
    vk.open();
    vk.allocate(5,bytes);
    for (int i=0; i<4; ++i) fill_values(vk.mapped[i],bytes[i],200+i);
    const auto y=static_cast<const float *>(vk.mapped[4]);

    Kl1VkPlan *p=nullptr;
    require(!kl1_vk_plan_create(0,4,2,steps,&p),"benchmark plan");
    std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)> cleanup(p,kl1_vk_plan_destroy);
    VkMappedMemoryRange dynamic_only[5]={vk.ranges[0],{},{},{},vk.ranges[4]};
    void *dynamic_ptr[5]={vk.mapped[0],nullptr,nullptr,nullptr,vk.mapped[4]};
    Kl1VkStats s[2]{};
    auto measure=[&](int mode) {
        using clock=std::chrono::steady_clock;
        const auto start=clock::now();
        const int rc=kl1_vk_plan_run(p,5,mode ? dynamic_only : vk.ranges,
                                     mode ? dynamic_ptr : vk.mapped,&s[mode]);
        auto ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        require(!rc,"benchmark dispatch");
        const auto uploaded=bytes[0]+(mode ? 0 : bytes[1]+bytes[2]+bytes[3]);
        require(s[mode].uploaded_bytes==uploaded && s[mode].downloaded_bytes==bytes[4] &&
                s[mode].matrix_calls==2 && s[mode].kernels==5 &&
                s[mode].reused_inputs==(mode ? 3u : 0u),"benchmark transfers");
        return ms;
    };
    double cold=measure(0);
    measure(1);
    constexpr int rounds=9;
    std::array<double,rounds> times[2]{};
    double worst=0;
    for (int i=0; i<rounds; ++i) {
        fill_values(vk.mapped[0],bytes[0],500+i);
        int first=i%2;
        times[first][i]=measure(first);
        const std::vector<float> previous(y,y+rows*width);
        std::fill_n(static_cast<float *>(vk.mapped[4]),rows*width,
                    std::numeric_limits<float>::quiet_NaN());
        times[1-first][i]=measure(1-first);
        worst=std::max(worst,relative_error(y,previous.data(),previous.size()));
    }
    require(worst<1e-6,"cached weights changed benchmark outputs");
    for (auto &list : times) std::sort(list.begin(),list.end());
    std::printf("MLP rows=%u width=%u hidden=%u pairs=%d cold_ms=%.6f max_relative_L2=%.8g\n",
                rows,width,hidden,rounds,cold,worst);
    for (int mode=0; mode<2; ++mode) {
        const auto &g=s[mode];
        std::printf("%s median_ms=%.6f upload=%llu download=%llu reserved_bytes=%llu "
                    "reused=%u kernels=%u matrix_calls=%u\n",
                    mode ? "cached_weights" : "all_inputs",times[mode][rounds/2],
                    (unsigned long long)g.uploaded_bytes,(unsigned long long)g.downloaded_bytes,
                    (unsigned long long)g.reserved_bytes,g.reused_inputs,g.kernels,g.matrix_calls);
    }
}

// Interleave two independent plans so that even the all-cached case must
// reselect the correct PD. Last query rows can have every key blocked.
void stress_attention() {
    const uint32_t cases[][4]={{2,1,1,64},{4,1,128,64},{4,1,1024,64},
                               {3,7,129,37},{2,32,1024,128}};
    constexpr auto blocked=-std::numeric_limits<float>::infinity();
    for (auto &shape : cases) {
        const auto heads=shape[0], q=shape[1], keys=shape[2], d=shape[3];
        std::printf("attention stress heads=%u query=%u keys=%u width=%u\n",heads,q,keys,d);
        const Kl1VkStep steps[]={
            {{q,keys,d,heads,KL1_VK_TRANSPOSE_B,KL1_VK_SOFTMAX,
              1.f/std::sqrt(float(d)),1.f,1,q,keys},0,1,2},
            {{q,d,keys,heads,0,KL1_VK_IDENTITY,1.f,0,0,0,0},4,3,0}
        };
        const VkDeviceSize bytes[]={4ull*heads*q*d,4ull*heads*keys*d,4ull*q*keys,
                                    4ull*heads*keys*d,4ull*heads*q*d};
        Fixture vk;
        vk.open();
        vk.allocate(5,bytes);
        auto ptr=[&](int i){return static_cast<float *>(vk.mapped[i]);};
        for (int i : {0,1,3}) fill_values(ptr(i),bytes[i],800+i);
        auto mask=[&](int pass){
            for (uint32_t i=0; i<q; ++i)
                for (uint32_t j=0; j<keys; ++j)
                    ptr(2)[i*keys+j]=(q>1 && i==q-1) || (j && (i+j+pass)%7==0)
                                        ? blocked : 0.f;
        };
        mask(0);
        std::vector<std::unique_ptr<Kl1VkPlan,decltype(&kl1_vk_plan_destroy)>> plans;
        for (int pd=0; pd<2; ++pd) {
            Kl1VkPlan *p=nullptr;
            require(!kl1_vk_plan_create(pd,4,2,steps,&p),"attention plan creation failed");
            plans.emplace_back(p,kl1_vk_plan_destroy);
        }
        const uint32_t selections[]={15,1,10,4,0};
        double worst=0;
        uint64_t fresh=0,warm=0;
        for (auto selected : selections) {
            if (selected==1) fill_values(ptr(0),bytes[0],924);
            if (selected==10) {
                fill_values(ptr(1),bytes[1],912);
                fill_values(ptr(3),bytes[3],913);
            }
            if (selected==4) mask(3);
            auto scores=expected_gemm(steps[0].op,ptr(0),ptr(1),ptr(2));
            auto expected=expected_gemm(steps[1].op,scores.data(),ptr(3),nullptr);
            VkMappedMemoryRange ranges[5]{};
            void *mapped[5]{};
            uint64_t upload=0;
            for (uint32_t i=0; i<5; ++i) if (i==4 || (selected&(1u<<i))) {
                ranges[i]=vk.ranges[i]; mapped[i]=vk.mapped[i];
                if (i!=4) upload+=bytes[i];
            }
            for (auto &plan : plans) {
                std::fill_n(ptr(4),expected.size(),std::numeric_limits<float>::quiet_NaN());
                Kl1VkStats report{};
                require(!kl1_vk_plan_run(plan.get(),5,ranges,mapped,&report),"attention plan run failed");
                require(report.uploaded_bytes==upload && report.downloaded_bytes==bytes[4] &&
                        report.matrix_calls==2 && report.kernels==10,"attention work or transfers");
                if (selected==15) fresh=report.uploaded_bytes;
                if (selected==1) warm=report.uploaded_bytes;
                const double err=relative_error(ptr(4),expected.data(),expected.size());
                require(err<.001,"attention stress relative L2");
                worst=std::max(worst,err);
                if (q>1)
                    for (uint32_t h=0; h<heads; ++h)
                        for (uint32_t j=0; j<d; ++j)
                            require(ptr(4)[((h+1)*q-1)*d+j]==0.f,"fully blocked row must be zero");
            }
        }
        std::printf("attention stress calls=10 max_relative_L2=%.9g first_upload=%llu query_upload=%llu "
                    "blocked_rows_per_call=%u\n",worst,(unsigned long long)fresh,
                    (unsigned long long)warm,q>1 ? heads : 0);
    }
}
