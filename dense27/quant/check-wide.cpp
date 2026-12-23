// Standalone only. Compare a constant number of input rows at each batch
// size. Standard startup validates both PDs. Default mode measures PD0.
#include "mat.cpp"
#include "wide.inc"
#include "startup.h"
#include "gguf.h"
#include "ggml.h"
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

extern int sdk_fill(int *,int,int) asm("_Z21memset_4_byte_clusterPiii");
namespace {
static unsigned expected_peer_copies() {
    const char *value=std::getenv("K200_D27_WIDE_PACKET");
    return value && !std::strcmp(value,"1") ? 1 : 2;
}
constexpr int total=128, kinds=5, pad=64, samples=128;
using Bytes=std::vector<unsigned char>;
using Vec=std::vector<float>;
void check_ok(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}

struct File {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> f;
    std::ifstream input;
    explicit File(const char *path):f(gguf_init_from_file(path,{true,nullptr}),gguf_free),
        input(path,std::ios::binary){check_ok(f && input,"GGUF open");}
    Bytes get(const char *name,int k,int n,int columns,int rows){
        auto id=gguf_find_tensor(f.get(),name);
        check_ok(id>=0 && gguf_get_tensor_type(f.get(),id)==GGML_TYPE_Q4_0,"missing Q4_0");
        auto d=gguf_get_tensor_ne(f.get(),id);
        const size_t pitch=k/32*18;
        check_ok(d[0]==k && d[1]==n && d[2]==1 && d[3]==1 &&
                 gguf_get_tensor_size(f.get(),id)==pitch*n && columns<=k &&
                 columns%32==0 && rows<=n,"shape mismatch");
        input.seekg(gguf_get_data_offset(f.get())+gguf_get_tensor_offset(f.get(),id));
        Bytes data(pitch*rows);
        check_ok(bool(input.read(reinterpret_cast<char *>(data.data()),data.size())),"GGUF read");
        if(columns<k){
            const size_t keep=columns/32*18;
            for(int i=1;i<rows;++i)std::memmove(data.data()+i*keep,data.data()+i*pitch,keep);
            data.resize(keep*rows);
        }
        return data;
    }
};

// Cover every input row and evenly spaced output columns including the
// first and last. Compare all output elements against the eight-row run.
Vec reference(const Bytes &raw,const Vec &input,int k,int n){
    Vec ref(total*samples),w(k);
    for(int i=0;i<samples;++i){
        const int col=i*(n-1)/(samples-1);
        const auto *q=raw.data()+size_t(col)*(k/32)*18;
        for(int j=0;j<k;j+=32,q+=18){
            _Float16 scale;
            std::memcpy(&scale,q,2);
            for(int b=0;b<16;++b){
                w[j+b]=float(scale)*(int(q[b+2]&15)-8);
                w[j+b+16]=float(scale)*(int(q[b+2]>>4)-8);
            }
        }
        for(int r=0;r<total;++r){
            double sum=0;
            for(int j=0;j<k;++j)sum+=double(w[j])*input[r*k+j];
            ref[r*samples+i]=float(sum);
        }
    }
    return ref;
}

void bench(const Bytes &raw,int k,int n,int repeats){
    check_ok(kl::common_q4_supported(k,n) && k%256==0 && n%256==0 &&
             raw.size()==size_t(k/32)*18*n,"invalid shape");
    kl::select(0);
    kl::CommonQ4Weight weight(0,k,n);
    weight.skip_panel_before_upload();
    weight.upload(raw.data(),raw.size());
    kl::CommonQ4Workspace work;
    std::normal_distribution<float> normal;
    std::mt19937 rng(222);
    Vec input(k*total),output(n*total+2*pad),baseline;
    for(float &f:input)f=normal(rng);
    const Vec ref=reference(raw,input,k,n);
    kl::Buffer in(0,input.size()*4),out(0,output.size()*4);
    auto *x=static_cast<float *>(in.data()),*y=static_cast<float *>(out.data())+pad;
    check_ok(aligned(x)&&aligned(y)&&aligned(weight.data()),"device alignment");
    kl::check(xpu_memcpy(x,input.data(),input.size()*4,XPU_HOST_TO_DEVICE));
    kl::check(kl::wait());
    auto run=[&](int rows){
        for(int i=0;i<total;i+=rows)
            kl::common_q4_matmul(work,0,y+i*n,weight,x+i*k,rows);
    };
    std::vector<double> times[kinds];
    int changed[kinds]={};
    double rel[kinds]={};
    float max_delta[kinds]={};
    for(int t=0;t<kinds;++t){
        const int rows=8<<t;
        std::fill(output.begin(),output.end(),std::numeric_limits<float>::quiet_NaN());
        kl::check(xpu_memcpy(out.data(),output.data(),output.size()*4,XPU_HOST_TO_DEVICE));
        kl::check(kl::wait());
        const int path=rows==8?1:rows<=32?2:rows==128?6:k>8192?5:3;
        const size_t before=work.statistics().paths[path];
        std::fprintf(stderr,"wide PD0 K=%d N=%d M=%d path=%d\n",k,n,rows,path);
        run(rows);
        check_ok(work.statistics().paths[path]==before+total/rows,"unexpected dispatch");
        kl::check(xpu_memcpy(output.data(),out.data(),output.size()*4,XPU_DEVICE_TO_HOST));
        kl::check(kl::wait());
        for(int i=0;i<pad;++i)check_ok(std::isnan(output[i]) &&
            std::isnan(output[pad+n*total+i]),"output guard overwritten");
        auto *v=output.data()+pad;
        if(!t)baseline.assign(v,v+n*total);
        for(int i=0;i<n*total;++i){
            check_ok(std::isfinite(v[i]),"nonfinite or missing output");
            changed[t]+=std::memcmp(v+i,baseline.data()+i,4)!=0;
            max_delta[t]=std::max(max_delta[t],std::abs(v[i]-baseline[i]));
        }
        double err=0,norm=0;
        for(int r=0;r<total;++r)for(int i=0;i<samples;++i){
            double a=ref[r*samples+i],diff=v[r*n+i*(n-1)/(samples-1)]-a;
            err+=diff*diff;norm+=a*a;
        }
        rel[t]=std::sqrt(err/norm);
        check_ok(rel[t]<.04,"CPU relative L2 error");
    }
    using Clock=std::chrono::steady_clock;
    for(int r=0;r<repeats;++r)for(int j=0;j<kinds;++j){
        int t=(j+r)%kinds;
        auto start=Clock::now();
        run(8<<t);
        times[t].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/total);
    }
    double base=0;
    for(int t=0;t<kinds;++t){
        auto &values=times[t];
        std::sort(values.begin(),values.end());
        double median=(values[(repeats-1)/2]+values[repeats/2])*.5;
        if(!t)base=median;
        std::printf("wide k=%d n=%d rows=%d median_us_per_row=%.4f speedup=%.5f repeats=%d "
                    "cpu_samples=%d relL2=%.8g outputs=%d bit_mismatches=%d max_abs_delta=%.8g\n",
                    k,n,8<<t,median,base/median,repeats,total*samples,rel[t],n*total,changed[t],max_delta[t]);
    }
    std::fflush(stdout);
}
// --tp compares both completed shard outputs to the synchronous one-PD
// implementation on the same weights. Check every element, in both ownership
// directions, and use sentinels immediately outside each live output.
void set_owners(bool enabled){
    check_ok(!setenv("KUNLUN_Q4_GEMM_OWNERS",enabled?"1":"0",1),"GEMM owners setting");
}
struct ParallelTest {
    const bool owners;
    size_t mismatches=0;
    std::vector<std::unique_ptr<kl::Buffer>> buffers;
    float *inputs[2],*gate[2],*up[2],*outputs[2];
    void *key[2];
    void *allocate(int pd,size_t bytes){
        buffers.emplace_back(std::make_unique<kl::Buffer>(pd,bytes));
        auto *p=buffers.back()->data();
        check_ok(aligned(p),"buffer alignment");
        return p;
    }
    explicit ParallelTest(bool compare_owners):owners(compare_owners){
        for(int pd=0;pd<2;++pd){
            inputs[pd]=static_cast<float *>(allocate(pd,total*6144*4));
            gate[pd]=static_cast<float *>(allocate(pd,total*8704*4));
            up[pd]=static_cast<float *>(allocate(pd,total*8704*4));
            outputs[pd]=static_cast<float *>(allocate(pd,(total*8704+pad*2)*4))+pad;
        }
    }
    ~ParallelTest(){dense_cleanup();}
    void copy(int pd,void *to,const void *from,size_t len,bool upload){
        kl::select(pd);
        kl::check(xpu_memcpy(to,from,len,upload?XPU_HOST_TO_DEVICE:XPU_DEVICE_TO_HOST));
        kl::check(kl::wait());
    }
    // --owners uses the same compact TP submission in both arms. The initial
    // owners=0 run has already matched the serial reference on both PDs.
    // FFN down consumes a local activation, so include both the post-SwiGLU
    // gate and the up projection in the bitwise comparison.
    template<class Run>
    void schedules(const char *label,int k,int n0,int n1,int owner,int repeats,bool ffn,
                   Run run,const Vec (&ref)[2],Vec (&sentinel)[2]){
        Vec mid[2][2];
        if(ffn)for(int pd=0;pd<2;++pd)for(int i=0;i<2;++i){
            auto &v=mid[pd][i];
            v.resize(total*8704);
            copy(pd,v.data(),i?up[pd]:gate[pd],v.size()*4,false);
            for(float x:v)check_ok(std::isfinite(x),"FFN reference nonfinite");
        }
        const size_t transferred=size_t(total)*(k+64);
        auto checked_run=[&](bool enabled){
            set_owners(enabled);
            const auto before=kl::statistics();
            const size_t calls[]={states[0]->q.statistics().paths[6],states[1]->q.statistics().paths[6]};
            run();
            const auto after=kl::statistics();
            check_ok(after.peer_copies-before.peer_copies==expected_peer_copies() &&
                     after.peer_bytes-before.peer_bytes==transferred,"owners compact byte count");
            for(int pd=0;pd<2;++pd)
                check_ok(states[pd]->q.statistics().paths[6]==calls[pd]+(ffn?3:1),"owners combo4 dispatch");
        };
        checked_run(true); // Load the optional program outside the timed region.
        using Clock=std::chrono::steady_clock;
        std::vector<double> times[2];
        for(int r=0;r<repeats;++r)for(int j=0;j<2;++j){
            const int enabled=(r+j)%2;
            set_owners(enabled);
            auto start=Clock::now();
            run();
            times[enabled].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/total);
        }
        double med[2];
        for(int j=0;j<2;++j){
            auto &v=times[j];
            std::sort(v.begin(),v.end());
            med[j]=(v[(repeats-1)/2]+v[repeats/2])*.5;
        }
        // Rerun from poisoned buffers, so a missing write cannot inherit
        // the reference value from the last timing iteration.
        const float poison=std::numeric_limits<float>::quiet_NaN();
        Vec scratch(ffn?total*8704:0,poison);
        for(int pd=0;pd<2;++pd){
            auto &v=sentinel[pd];
            std::fill(v.begin(),v.end(),poison);
            copy(pd,outputs[pd]-pad,v.data(),v.size()*4,true);
            if(ffn)for(float *ptr:{gate[pd],up[pd]})copy(pd,ptr,scratch.data(),scratch.size()*4,true);
        }
        checked_run(true);
        set_owners(false);
        double peak=0;
        auto diff=[&](const Vec &expected,const float *actual){
            size_t count=0;
            for(size_t j=0;j<expected.size();++j){
                check_ok(std::isfinite(actual[j]),"owners missing or nonfinite output");
                count+=std::memcmp(&expected[j],actual+j,4)!=0;
                peak=std::max(peak,std::abs(double(actual[j])-expected[j]));
            }
            return count;
        };
        size_t final[2]={},intermediate[2]={};
        for(int pd=0;pd<2;++pd){
            auto &v=sentinel[pd];
            copy(pd,v.data(),outputs[pd]-pad,v.size()*4,false);
            for(int j=0;j<pad;++j)check_ok(std::isnan(v[j]) &&
                        std::isnan(v[v.size()-1-j]),"owners guard overwritten");
            final[pd]=diff(ref[pd],v.data()+pad);
            if(ffn)for(int i=0;i<2;++i){
                copy(pd,scratch.data(),i?up[pd]:gate[pd],scratch.size()*4,false);
                intermediate[pd]+=diff(mid[pd][i],scratch.data());
            }
        }
        const size_t changed=final[0]+final[1]+intermediate[0]+intermediate[1];
        mismatches+=changed;
        std::printf("tp-owners op=%s k=%d n0=%d n1=%d rows=%d owner=%d compact=1 peer_bytes=%zu "
                    "owners0_us_per_row=%.4f owners1_us_per_row=%.4f speedup=%.5f repeats=%d "
                    "outputs=%d intermediate_outputs=%zu pd0_mismatches=%zu pd1_mismatches=%zu "
                    "intermediate_mismatches=%zu bit_mismatches=%zu max_abs_delta=%.8g\n",
                    label,k,n0,n1,total,owner,transferred,med[0],med[1],med[0]/med[1],repeats,
                    total*(n0+n1),4*scratch.size(),final[0],final[1],
                    intermediate[0]+intermediate[1],changed,peak);
        std::fflush(stdout);
    }
    void compare(const char *label,int k,int n0,int n1,int repeats,bool ffn=false){
        for(int compact : {0,1}){
            if(owners && !compact)continue;
            check_ok(!setenv("K200_D27_WIDE_COMPACT",compact?"1":"0",1),"mode setting");
            compare_mode(label,k,n0,n1,repeats,ffn,compact);
        }
    }
    void compare_mode(const char *label,int k,int n0,int n1,int repeats,bool ffn,bool compact){
        std::mt19937 rng(19);
        std::normal_distribution<float> random;
        const int n[]={n0,n1};
        for(int rows:{64,128})for(int owner:{0,1}){
            if(owners && rows!=total)continue;
            Vec input(rows*k),zero(rows*k),ref[2],sentinel[2];
            for(float &v:input)v=random(rng);
            for(int pd=0;pd<2;++pd){
                copy(pd,inputs[pd],input.data(),input.size()*4,true);
                auto &s=*states[pd];
                auto mat=[&](float *dst,const void *w,const float *src){
                    kl::common_q4_matmul(s.q,pd,dst,*s.m.at(w).q.at(0),src,rows);
                };
                if(ffn){
                    auto &other=s.blocks.at(key[pd]);
                    mat(gate[pd],key[pd],inputs[pd]);
                    mat(up[pd],other.up,inputs[pd]);
                    const int stride=8704*4;
                    const size_t len=size_t(stride)*rows;
                    kl::SwiGLULayout layout{8704,rows,stride,stride,stride,kl::InputType::f32};
                    check_ok(kl::swiglu(s.glu,pd,gate[pd],len,gate[pd],len,up[pd],len,layout),"serial SwiGLU");
                    mat(outputs[pd],other.down,gate[pd]);
                    copy(pd,gate[pd],Vec(rows*8704).data(),len,true);
                    copy(pd,up[pd],Vec(rows*8704).data(),len,true);
                }else mat(outputs[pd],key[pd],inputs[pd]);
                ref[pd].resize(rows*n[pd]);
                copy(pd,ref[pd].data(),outputs[pd],ref[pd].size()*4,false);
                sentinel[pd].assign(rows*n[pd]+2*pad,std::numeric_limits<float>::quiet_NaN());
                copy(pd,outputs[pd]-pad,sentinel[pd].data(),sentinel[pd].size()*4,true);
                if(pd!=owner)copy(pd,inputs[pd],zero.data(),zero.size()*4,true);
            }
            auto run=[&](){
                bool ok=ffn ?
                    dense_wide_ffn(owner,inputs[owner],inputs[1-owner],key[0],key[1],gate[0],gate[1],
                                   up[0],up[1],outputs[0],outputs[1],rows) :
                    dense_wide_pair(owner,inputs[owner],inputs[1-owner],k,n0,n1,key[0],key[1],
                                    outputs[0],outputs[1],rows);
                check_ok(ok,"TP submission");
            };
            auto verify=[&](){
                for(int pd=0;pd<2;++pd){
                    auto &v=sentinel[pd];
                    copy(pd,v.data(),outputs[pd]-pad,v.size()*4,false);
                    for(int j=0;j<pad;++j)check_ok(std::isnan(v[j]) &&
                        std::isnan(v[v.size()-1-j]),"TP guard overwritten");
                    check_ok(!std::memcmp(v.data()+pad,ref[pd].data(),ref[pd].size()*4),"TP bit mismatch");
                    for(int i=0;i<rows*n[pd];++i)check_ok(std::isfinite(v[i+pad]),"TP nonfinite");
                }
            };
            std::fprintf(stderr,"wide TP %s rows=%d owner=%d compact=%d\n",label,rows,owner,compact);
            const auto before=kl::statistics();
            run();
            verify();
            const auto after=kl::statistics();
            const size_t transferred=size_t(rows)*(compact?k+64:k*4);
            if(compact)check_ok(after.peer_copies-before.peer_copies==expected_peer_copies() &&
                after.peer_bytes-before.peer_bytes==transferred,"compact byte count");
            Vec seen(rows*k);
            copy(1-owner,seen.data(),inputs[1-owner],seen.size()*4,false);
            check_ok(seen==(compact?zero:input),"peer FP32 input changed unexpectedly");
            if(owners){
                schedules(label,k,n0,n1,owner,repeats,ffn,run,ref,sentinel);
                continue;
            }
            std::vector<double> times;
            using Clock=std::chrono::steady_clock;
            for(int r=0;r<repeats;++r){
                auto start=Clock::now();
                run();
                times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/rows);
            }
            verify();
            std::sort(times.begin(),times.end());
            std::printf("tp op=%s k=%d n0=%d n1=%d rows=%d owner=%d median_us_per_row=%.4f "
                        "repeats=%d outputs=%d bit_mismatches=0 compact=%d peer_bytes=%zu\n",
                        label,k,n0,n1,rows,owner,(times[(repeats-1)/2]+times[repeats/2])*.5,
                        repeats,rows*(n0+n1),compact,transferred);
            std::fflush(stdout);
        }
    }
    void pair(const char *label,int k,const Bytes &a,const Bytes &b,int repeats){
        const int pitch=k/32*18;
        auto pack=[&](int pd,const Bytes &w){
            const int n=int(w.size()/pitch);
            check_ok(w.size()==size_t(n)*pitch,"TP weight shape");
            key[pd]=allocate(pd,dense_size(k,n,false));
            check_ok(dense_pack(pd,key[pd],w.data(),k,n,false),"TP pack");
            return n;
        };
        int n0=pack(0,a),n1=pack(1,b);
        compare(label,k,n0,n1,repeats);
    }
    void test(File &f,int repeats){
        auto halves=[](const Bytes &v,int pd){
            return Bytes(v.begin()+pd*(v.size()/2),v.begin()+(pd+1)*(v.size()/2));
        };
        {
            auto g=f.get("blk.0.ffn_gate.weight",5120,17408,5120,17408);
            auto u=f.get("blk.0.ffn_up.weight",5120,17408,5120,17408);
            auto d=f.get("blk.0.ffn_down.weight",17408,5120,17408,5120);
            for(int pd=0;pd<2;++pd){
                const auto len=dense_size(5120,8704,false);
                key[pd]=allocate(pd,len);
                void *w=allocate(pd,len),*z=allocate(pd,dense_size(8704,5120,false));
                check_ok(dense_ffn_pack(pd,key[pd],w,z,g.data(),u.data(),d.data()),"TP FFN pack");
            }
            compare("ffn",5120,5120,5120,repeats,true);
        }
        {
            auto q=f.get("blk.0.attn_qkv_gate.weight",5120,16384,5120,16384);
            auto beta=f.get("blk.0.ssm_beta_alpha.weight",5120,96,5120,96);
            Bytes lower=halves(q,0),upper=halves(q,1);
            upper.insert(upper.end(),beta.begin(),beta.end());
            upper.resize(8704*2880,0);
            pair("gdn01",5120,lower,upper,repeats);
            pair("gdn10",5120,upper,lower,repeats);
        }
        Bytes qkv[2];
        for(auto name:{"blk.3.attn_q.weight","blk.3.attn_k.weight","blk.3.attn_v.weight"}){
            int n=!std::strcmp(name,"blk.3.attn_q.weight")?12288:1024;
            auto v=f.get(name,5120,n,5120,n);
            for(int pd=0;pd<2;++pd){
                auto part=halves(v,pd);
                qkv[pd].insert(qkv[pd].end(),part.begin(),part.end());
            }
        }
        pair("qkv",5120,qkv[0],qkv[1],repeats);
        auto o=f.get("blk.3.attn_output.weight",6144,5120,6144,5120);
        pair("out",6144,halves(o,0),halves(o,1),repeats);
    }
};

}

int main(int argc,char **argv)try{
    const bool owners=argc>1 && !std::strcmp(argv[1],"--owners");
    const bool tp=owners || (argc>1 && !std::strcmp(argv[1],"--tp"));
    if(tp){--argc;++argv;}
    check_ok(argc==2||argc==3,"usage: wide-bench [--tp|--owners] Q4_0.gguf [repeats]");
    const char *guard=std::getenv("K200_GUARDED");
    check_ok(guard && !std::strcmp(guard,"1"),"launch via ./run --");
    const int repeats=argc==3?std::stoi(argv[2]):20;
    check_ok(repeats>0 && repeats<=100,"repeats must be 1..100");
    File f(argv[1]);
    if(owners)set_owners(false);
    setup();
    k200_prepare_two_pds(sdk_fill);
    if(tp){
        ParallelTest test(owners);
        test.test(f,repeats);
        check_ok(!test.mismatches,"GEMM owners bit mismatch");
        return 0;
    }
    bench(f.get("blk.0.ffn_gate.weight",5120,17408,5120,8704),5120,8704,repeats);
    bench(f.get("blk.0.ffn_down.weight",17408,5120,8704,5120),8704,5120,repeats);
    bench(f.get("blk.0.attn_qkv_gate.weight",5120,16384,5120,8192),5120,8192,repeats);
    auto q=f.get("blk.3.attn_q.weight",5120,12288,5120,6144);
    for(auto name:{"blk.3.attn_k.weight","blk.3.attn_v.weight"}){
        auto kv=f.get(name,5120,1024,5120,512);
        q.insert(q.end(),kv.begin(),kv.end());
    }
    bench(q,5120,7168,repeats);
    bench(f.get("blk.3.attn_output.weight",6144,5120,6144,2560),6144,2560,repeats);
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-wide: %s\n",e.what());return 1;
}
