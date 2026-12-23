// Compare both draft K/V projections and both output owners on actual GGUF tensors.
#define main prior_main
#include "check-wide.cpp"
#undef main
#include <algorithm>
int main(int argc,char **argv) try {
    check_ok(argc==3 && std::getenv("K200_GUARDED") && std::string(std::getenv("K200_GUARDED"))=="1","use guarded launcher with main and MTP GGUF");
    setup();
    k200_prepare_two_pds(sdk_fill);
    ParallelTest t(false);
    File base(argv[1]),draft(argv[2]);
    // Initialize the shared scratch in the same order as model loading.
    {
        auto g=base.get("blk.0.ffn_gate.weight",5120,17408,5120,17408);
        auto u=base.get("blk.0.ffn_up.weight",5120,17408,5120,17408);
        auto d=base.get("blk.0.ffn_down.weight",17408,5120,17408,5120);
        for(int p=0;p<2;++p) {
            auto len=dense_size(5120,8704,false);
            auto *x=t.allocate(p,len),*w=t.allocate(p,len),*z=t.allocate(p,dense_size(8704,5120,false));
            check_ok(dense_ffn_pack(p,x,w,z,g.data(),u.data(),d.data()),"FFN");
        }
    }
    auto all=draft.get("blk.64.attn_q.weight",5120,12288,5120,12288);
    auto k=draft.get("blk.64.attn_k.weight",5120,1024,5120,1024);
    auto v=draft.get("blk.64.attn_v.weight",5120,1024,5120,1024);
    all.insert(all.end(),k.begin(),k.end());all.insert(all.end(),v.begin(),v.end());
    auto pack=[&](int p,int off,int n){
        void *ptr=t.allocate(p,dense_size(5120,n,false));
        check_ok(dense_pack(p,ptr,all.data()+2880*off,5120,n,false),"QKV");
        return ptr;
    };
    void *w0=pack(0,0,6144),*w1=pack(1,6144,8192),*kv=pack(1,12288,2048);
    std::mt19937 rng(986);
    std::normal_distribution<float> dist;
    const auto fill=std::numeric_limits<float>::quiet_NaN();
    const int reps=31;
    for(int m=1;m<=8;++m){
        auto run=[&](int mode){
            if(!mode)return dense_query(1,t.up[1],t.inputs[1],w0,w1,12288,m,t.gate[1]);
            auto *w=mode==1?w1:kv;
            int n=mode==1?8192:2048;
            return m==1?dense_mat(1,t.outputs[1],w,t.inputs[1],5120,n,false):
                dense_many(1,t.outputs[1],w,t.inputs[1],5120,n,m);
        };
        int bad[3]{},count=0;
        for(int it=0;it<5;++it){
            Vec x(m*5120);
            for(auto&f:x)f=dist(rng);
            t.copy(1,t.inputs[1],x.data(),x.size()*4,true);
            check_ok(run(0),"base");
            Vec ref(8192*m);
            t.copy(1,ref.data(),t.gate[1],ref.size()*4,false);
            for(int q:{1,2}){
                int n=q==1?8192:2048;
                Vec y(m*n+2*pad,fill);
                t.copy(1,t.outputs[1]-pad,y.data(),y.size()*4,true);
                check_ok(run(q),"reduced");
                t.copy(1,y.data(),t.outputs[1]-pad,y.size()*4,false);
                for(int i=0;i<pad;++i)check_ok(std::isnan(y[i])&&std::isnan(y[pad+n*m+i]),"guard");
                for(int r=0;r<m;++r)for(int j=0;j<2048;++j){
                    auto fp=ref[(r+1)*8192-2048+j],alt=y[pad+(r+1)*n-2048+j];
                    check_ok(std::isfinite(fp)&&std::isfinite(alt),"nonfinite");
                    bad[q]+=std::memcmp(&fp,&alt,4)!=0;
                }
            }
            count+=2048*m;
        }
        std::vector<double> us[3];
        using C=std::chrono::steady_clock;
        for(int i=0;i<reps;++i)for(int j=0;j<3;++j){
            int q=(i+j)%3;
            auto t1=C::now();
            check_ok(run(q),"benchmark");
            us[q].push_back(std::chrono::duration<double,std::micro>(C::now()-t1).count());
        }
        check_ok(!bad[1]&&!bad[2],"draft K/V mismatch");
        for(auto&v:us)std::sort(v.begin(),v.end());
        printf("{\"rows\":%d,\"values\":%d,\"diffs\":[%d,%d],\"old_us\":%.2f,\"local_us\":%.2f,\"kv_us\":%.2f}\n",
               m,count,bad[1],bad[2],us[0][reps/2],us[1][reps/2],us[2][reps/2]);fflush(stdout);
    }
    auto raw=base.get("blk.3.attn_output.weight",6144,5120,6144,5120);
    void *ow[2];
    for(int i=0;i<2;++i){
        ow[i]=t.allocate(i,dense_size(6144,2560,false));
        check_ok(dense_pack(i,ow[i],raw.data()+i*(raw.size()/2),6144,2560,false),"output pack");
    }
    for(int m=1;m<=8;++m)for(int pd:{0,1}){
        Vec x(m*6144);
        for(auto &v:x)v=dist(rng);
        t.copy(pd,t.inputs[pd],x.data(),x.size()*4,true);
        auto run=[&](bool halves){
            check_ok(dense_projection(pd,t.outputs[pd],t.inputs[pd],ow[0],ow[1],m,halves),"projection");
        };
        Vec ref(m*5120),y(m*5120+2*pad,fill);
        run(false);
        t.copy(pd,ref.data(),t.outputs[pd],ref.size()*4,false);
        t.copy(pd,t.outputs[pd]-pad,y.data(),y.size()*4,true);
        run(true);
        t.copy(pd,y.data(),t.outputs[pd]-pad,y.size()*4,false);
        for(int i=0;i<pad;++i)check_ok(std::isnan(y[i])&&std::isnan(y[pad+m*5120+i]),"output guard");
        for(int j=0;j<2*m;++j){
            int off=(j%2*m+j/2)*2560;
            for(int k=0;k<2560;++k)check_ok(std::isfinite(y[pad+off+k]),"nonfinite output");
            check_ok(!std::memcmp(y.data()+pad+off,ref.data()+j*2560,2560*4),"output shard mismatch");
        }
        std::vector<double> us[2];
        using C=std::chrono::steady_clock;
        for(int i=0;i<reps;++i)for(int j=0;j<2;++j){
            int mode=(i+j+pd)%2;
            auto t1=C::now();
            run(mode);
            us[mode].push_back(std::chrono::duration<double,std::micro>(C::now()-t1).count());
        }
        for(auto &v:us)std::sort(v.begin(),v.end());
        printf("{\"owner\":%d,\"rows\":%d,\"values\":%d,\"diffs\":0,\"joined_us\":%.2f,\"split_us\":%.2f}\n",
               pd,m,m*5120,us[0][reps/2],us[1][reps/2]);
    }
    return 0;
}catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 1;}
