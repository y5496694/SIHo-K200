// Guarded differential test against this library's original SDK path.
// Real Q4_0 projections from the first GDN and first attention blocks.
#define main original_wide_main
#include "check-wide.cpp"
#undef main
#include <array>

namespace {
using Clock=std::chrono::steady_clock;
enum class Op {ffn,gdn,qkv,out};
const float poison=std::numeric_limits<float>::quiet_NaN();

void choose(int mode){
    check_ok(!setenv("D27_REFERENCE",mode==0?"1":"0",1),"reference setting");
    check_ok(!setenv("D27_SHORT_SUM",mode==2?"1":"0",1),"short setting");
}
struct Field {
    int pd,n;
    float *dst;
    Vec ref;
};
double median(std::vector<double> &v){
    std::sort(v.begin(),v.end());
    return .5*(v[v.size()/2]+v[(v.size()-1)/2]);
}
struct Bench:ParallelTest {
    void *right[2]{};
    int repeats;
    bool include_short;
    double weighted[2][3]{};
    Bench(int count,bool short_sum):ParallelTest(false),repeats(count),include_short(short_sum){
        for(int pd=0;pd<2;++pd){
            gate[pd]=static_cast<float *>(allocate(pd,(total*8704+2*pad)*4))+pad;
            up[pd]=static_cast<float *>(allocate(pd,(total*8704+2*pad)*4))+pad;
        }
    }
    void *pack(int pd,int k,int n,const Bytes &raw){
        check_ok(raw.size()==size_t(k/32)*18*n,"weight dimensions");
        void *dst=allocate(pd,dense_size(k,n,false));
        check_ok(dense_pack(pd,dst,raw.data(),k,n,false),"weight packing");
        return dst;
    }
    Vec values(int rows,int k){
        Vec v(rows*k);
        std::mt19937 rng(933+k+rows);
        std::normal_distribution<float> random;
        for(auto &x:v)x=random(rng);
        if(rows>=64){
            std::fill_n(v.data(),k,0.f);
            v[k*2-1]=127.f;
            for(int i=0;i<k-1;++i)v[k+i]=float(i%254)-126.5f;
        }
        return v;
    }
    void glu_check(){
        kl::Kernel kernel;
        for(int rows:{2,3,4,5,6,7,8,64,128}){
            const size_t count=size_t(rows)*8704;
            const size_t bytes=count*4;
            const kl::SwiGLULayout layout{8704,rows,34816,34816,34816,kl::InputType::f32};
            auto g=values(rows,8704),u=values(rows,8704);
            std::reverse(u.begin(),u.end());
            const float inf=std::numeric_limits<float>::infinity();
            const float edge[]={0.f,-0.f,1.f,-1.f,-100.f,100.f,inf,-inf,poison};
            size_t idx=0;
            for(auto a:edge)for(auto b:edge){g[idx]=a;u[idx++]=b;}
            Vec reference,actual(count);
            for(int mode:{0,1}){
                choose(mode);
                copy(0,gate[0],g.data(),bytes,true);
                copy(0,up[0],u.data(),bytes,true);
                check_ok(kl::swiglu(kernel,0,gate[0],bytes,gate[0],bytes,up[0],bytes,layout),"standalone SiLU");
                copy(0,actual.data(),gate[0],bytes,false);
                if(reference.empty())reference=actual;
                check_ok(!std::memcmp(reference.data(),actual.data(),bytes),"standalone SiLU mismatch");
            }
            printf("glu rows=%d floats=%zu diffs=0\n",rows,count);
        }
    }
    void quant(int rows,int k){
        kl::select(0);
        kl::CommonQ4Workspace ws;
        kl::CommonQ4ActivationLease lease;
        const auto v=values(rows,k);
        void *input=allocate(0,v.size()*4);
        copy(0,input,v.data(),v.size()*4,true);
        Bytes ref;
        for(int mode:{0,1}){
            choose(mode);
            check_ok(kl::common_q4_prepare(ws,0,input,k,rows,kl::InputType::f32,mode+1,lease),"quant prepare");
            auto c=lease.chunk(0);
            check_ok(c.components==1 && c.values_bytes==v.size() &&
                     c.scales_bytes==size_t(rows)*64 && c.padded_rows==rows,"quantized layout");
            Bytes b(v.size()+rows*64);
            copy(0,b.data(),c.values,c.values_bytes,false);
            copy(0,b.data()+v.size(),c.scales,c.scales_bytes,false);
            if(!mode)ref=b;
            check_ok(ref==b,"A8 or scale mismatch");
        }
        printf("quant m=%d k=%d bytes=%zu diffs=0\n",rows,k,ref.size());
    }
    void measure(const char *name,int k,int n,int times,Op op){
        for(int rows:{1,2,3,4,5,6,7,8,64,128}){
            if(rows<64 && op!=Op::ffn && op!=Op::gdn)continue;
            const int modes=rows==128 && include_short?3:2;
            for(int owner=0;owner<2;++owner){
                const auto input=values(rows,k);
                auto *x=inputs[owner],*peer=inputs[1-owner];
                copy(owner,x,input.data(),input.size()*4,true);
                std::vector<Field> fields;
                for(int pd=0;pd<2;++pd){
                    if(op==Op::gdn || (op==Op::ffn && rows>=64)){
                        fields.push_back({pd,op==Op::gdn?4096:8704,gate[pd],{}});
                        fields.push_back({pd,op==Op::gdn?4352:8704,up[pd],{}});
                    }
                    if(op!=Op::gdn && (rows>=64 || pd==owner))
                        fields.push_back({pd,n,outputs[pd],{}});
                }
                auto run=[&](){
                    bool ok=false;
                    if(op==Op::ffn){
                        if(rows==1)ok=dense_ffn(owner,outputs[owner],x,key[0],key[1]);
                        else if(rows<64)ok=dense_ffn_many(owner,outputs[owner],x,key[0],key[1],rows);
                        else ok=dense_wide_ffn(owner,x,peer,key[0],key[1],gate[0],gate[1],up[0],up[1],
                                               outputs[0],outputs[1],rows);
                    }else if(op==Op::gdn){
                        ok=dense_gdn_pair(owner,x,peer,key[0],right[0],key[1],right[1],
                                          gate[0],up[0],gate[1],up[1],rows);
                    }else{
                        ok=dense_wide_pair(owner,x,peer,k,n,n,key[0],key[1],outputs[0],outputs[1],rows);
                    }
                    check_ok(ok,"failed TP operation");
                };
                double max_rel=0;
                auto check=[&](int mode){
                    choose(mode);
                    for(auto &f:fields){
                        Vec guard(rows*f.n+2*pad,poison);
                        copy(f.pd,f.dst-pad,guard.data(),guard.size()*4,true);
                    }
                    run();
                    for(auto &f:fields){
                        const size_t count=size_t(rows)*f.n;
                        Vec actual(count+2*pad);
                        copy(f.pd,actual.data(),f.dst-pad,actual.size()*4,false);
                        for(int j=0;j<pad;++j)check_ok(std::isnan(actual[j]) &&
                           std::isnan(actual[pad+count+j]),"output guard overwritten");
                        auto *v=actual.data()+pad;
                        for(size_t i=0;i<count;++i)check_ok(std::isfinite(v[i]),"nonfinite or incomplete output");
                        if(f.ref.empty())f.ref.assign(v,v+count);
                        if(mode<2)check_ok(!std::memcmp(f.ref.data(),v,count*4),"bitwise mismatch");
                        else{
                            double diff=0,base=0;
                            for(size_t i=0;i<count;++i){
                                double a=f.ref[i],e=a-v[i];
                                diff+=e*e;
                                base+=a*a;
                            }
                            max_rel=std::max(max_rel,std::sqrt(diff/std::max(base,1e-20)));
                            check_ok(max_rel<.002,"short sum relative error");
                        }
                    }
                };
                for(int mode=0;mode<modes;++mode)check(mode);
                std::vector<double> samples[3];
                for(int r=0;r<repeats;++r)for(int j=0;j<modes;++j){
                    const int mode=(r+j)%modes;
                    choose(mode);
                    auto begin=Clock::now();
                    run();
                    const auto dur=std::chrono::duration<double,std::micro>(Clock::now()-begin);
                    samples[mode].push_back(dur.count()/rows);
                }
                for(int mode=0;mode<modes;++mode)check(mode);
                printf("mat op=%s owner=%d m=%d ref_us_row=%.4f exact_us_row=%.4f diffs=0",
                       name,owner,rows,median(samples[0]),median(samples[1]));
                if(modes==3)printf(" short_us_row=%.4f max_rel=%.9g",median(samples[2]),max_rel);
                puts("");
                fflush(stdout);
                if(rows>=64)for(int mode=0;mode<modes;++mode)
                    weighted[rows==128][mode]+=median(samples[mode])*times*.0005;
            }
        }
    }
    void test_all(File &f){
        glu_check();
        for(int m:{64,128})for(int k:{5120,6144,8704})quant(m,k);
        {
            auto g=f.get("blk.0.ffn_gate.weight",5120,17408,5120,17408);
            auto u=f.get("blk.0.ffn_up.weight",5120,17408,5120,17408);
            auto d=f.get("blk.0.ffn_down.weight",17408,5120,17408,5120);
            for(int pd=0;pd<2;++pd){
                auto n=dense_size(5120,8704,false);
                key[pd]=allocate(pd,n);
                void *w=allocate(pd,n),*z=allocate(pd,dense_size(8704,5120,false));
                check_ok(dense_ffn_pack(pd,key[pd],w,z,g.data(),u.data(),d.data()),"FFN pack");
            }
            measure("ffn",5120,5120,64,Op::ffn);
        }
        {
            auto raw=f.get("blk.0.attn_qkv_gate.weight",5120,16384,5120,16384);
            auto ba=f.get("blk.0.ssm_beta_alpha.weight",5120,96,5120,96);
            constexpr int pitch=2880,chunk=1024*pitch;
            for(int pd=0;pd<2;++pd){
                Bytes a,b;
                for(int i=0;i<8;++i){
                    auto &dst=i<4?a:b;
                    auto start=raw.begin()+(2*i+pd)*chunk;
                    dst.insert(dst.end(),start,start+chunk);
                }
                b.insert(b.end(),ba.begin(),ba.end());b.resize(4352*pitch,0);
                key[pd]=pack(pd,5120,4096,a);
                right[pd]=pack(pd,5120,4352,b);
            }
            measure("gdn",5120,0,48,Op::gdn);
        }
        {
            Bytes qkv[2];
            for(auto name:{"blk.3.attn_q.weight","blk.3.attn_k.weight","blk.3.attn_v.weight"}){
                int n=!std::strcmp(name,"blk.3.attn_q.weight")?12288:1024;
                auto w=f.get(name,5120,n,5120,n);
                for(int pd=0;pd<2;++pd){
                    auto half=w.size()/2;
                    qkv[pd].insert(qkv[pd].end(),w.begin()+pd*half,w.begin()+(pd+1)*half);
                }
            }
            for(int pd=0;pd<2;++pd)key[pd]=pack(pd,5120,7168,qkv[pd]);
            measure("qkv",5120,7168,16,Op::qkv);
        }
        {
            auto w=f.get("blk.3.attn_output.weight",6144,5120,6144,5120);
            const auto half=w.size()/2;
            for(int pd=0;pd<2;++pd)
                key[pd]=pack(pd,6144,2560,Bytes(w.begin()+pd*half,w.begin()+(pd+1)*half));
            measure("out",6144,2560,64,Op::out);
        }
        for(int i=0;i<2;++i){
            printf("weighted m=%d ref_ms_token=%.5f exact_ms_token=%.5f speedup=%.4f",
                   i?128:64,weighted[i][0],weighted[i][1],weighted[i][0]/weighted[i][1]);
            if(i && include_short)printf(" short_ms_token=%.5f",weighted[i][2]);
            puts("");
        }
    }
};
}
int main(int argc,char **argv)try{
    check_ok(argc>=2 && argc<=4,"usage: check-d27 Q4_0.gguf [iterations [--short]]");
    const auto *guard=std::getenv("K200_GUARDED");
    check_ok(guard && !std::strcmp(guard,"1"),"use ./run --");
    const int repeats=argc>=3?std::stoi(argv[2]):5;
    check_ok(repeats>=1 && repeats<=100,"iterations 1..100");
    check_ok(argc!=4 || !std::strcmp(argv[3],"--short"),"expected --short");
    check_ok(d27_submit_gdn_short!=nullptr,"missing GDN symbol");
    check_ok(!setenv("K200_D27_COMPACT","1",0) && !setenv("K200_D27_WIDE_COMPACT","1",0) &&
             !setenv("K200_D27_GDN_CHAIN","1",1),"test settings");
    File f(argv[1]);
    setup();
    set_owners(true);
    k200_prepare_two_pds(sdk_fill);
    Bench bench(repeats,argc==4);
    bench.test_all(f);
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-d27: %s\n",e.what());return 1;
}
