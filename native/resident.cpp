// Eager KL1 tensor execution on one ordered default stream per PD.
// All intermediate arrays, including indices, reductions and packing, stay in HBM.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <limits>
#include <vector>
#include <string>
#include <unistd.h>

namespace py = pybind11;
namespace xd = baidu::xpu::api;
using Dims = std::vector<int>;
using FArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
static void need(bool ok, const char *msg) {
    if (!ok) throw std::invalid_argument(msg);
}
static int count(const Dims &s) {
    int n=1;
    for(int v:s) {
        need(v>0 && n<=(1<<28)/v,"invalid shape or tensor over 1 GiB");
        n*=v;
    }
    return n;
}
static int axis(int a,int rank) {
    if(a<0) a+=rank;
    need(a>=0 && a<rank,"axis out of range");
    return a;
}
static int check(int status,const char *where) {
    if(status) throw std::runtime_error(std::string(where)+" returned "+std::to_string(status));
    return status;
}
#define XR(...) check((__VA_ARGS__), #__VA_ARGS__)
struct Device;
struct Tensor {
    std::shared_ptr<Device> dev;
    Dims s;
    std::shared_ptr<void> buf, mx;
    float *f() const {need(!mx,"packed weights are only for linear or conv");return (float*)buf.get();}
    int num() const {return count(s);}
    Tensor reshape(Dims dims) const {
        need(!mx,"cannot reshape packed weights");
        int unk=-1;
        for(size_t i=0;i<dims.size();i++) if(dims[i]==-1) {
            need(unk<0,"only one inferred dimension"); unk=int(i);dims[i]=1;
        }
        if(unk>=0) dims[unk]=num()/count(dims);
        need(count(dims)==num(),"reshape changes element count");
        return {dev,dims,buf,nullptr};
    }
    py::array_t<float> numpy() const;
};
using T=Tensor;
struct Tokens {
    T data;
    int min_id,max_id;
};
struct Device : std::enable_shared_from_this<Device> {
    int id;
    pid_t owner=getpid();
    xd::Context *c=nullptr;
    bool failed=false,closed=false;
    size_t active=0, reserved=0, peak=0, peak_reserved=0, hits=0, uploads=0, reads=0, h2d=0, d2h=0, p2p=0;
    size_t waits=0, ops=0, views=0, completed=0;
    std::multimap<size_t,void*> free_list;
    std::map<std::string,size_t> counters;
    explicit Device(int index):id(index) {
        const char *g=std::getenv("K200_GUARDED");
        need(g && !std::strcmp(g,"1"),"run with ./run -- python ...");
        int n=0;
        XR(xpu_device_count(&n)); need(id>=0 && id<n,"invalid device index");
        uint64_t model=0; XR(xpu_device_get_attr(&model,XPUATTR_MODEL,id));
        need(model==K200,"expected K200");
        select();
        c=xd::create_context();need(c,"XDNN context creation failed");
        c->set_ncluster(4);c->set_nsdnn(4);
    }
    Device(const Device&)=delete;
    void select() {
        need(!closed && !failed && getpid()==owner,"KL1 device closed/failed or inherited across fork");
        XR(xpu_set_device(id));
    }
    void use(const T &x) {need(x.dev.get()==this,"tensor belongs to another device");}
    void op(int status,const char *name) {
        if(status) {failed=true;check(status,name);}
        ++ops;++counters[name];
        if(ops%512==0 || std::getenv("K200_SYNC_EACH")) sync();
    }
    void sync() {
        select();
        ++waits;
        int rc=xpu_wait();
        if(rc) {failed=true;check(rc,"xpu_wait");}
        completed=ops;
    }
    void trim() {
        sync();
        for(auto &p:free_list) {XR(xpu_free(p.second));reserved-=p.first;}
        free_list.clear();
    }
    void close() {
        if(closed || getpid()!=owner) return;
        XR(xpu_set_device(id));
        int rc=xpu_wait();
        for(auto &p:free_list) {xpu_free(p.second);reserved-=p.first;}
        free_list.clear();
        xd::destroy_context(c);c=nullptr;
        closed=true;
        check(rc,"closing stream");
    }
    ~Device() {try {close();} catch(...) {}}
    std::shared_ptr<void> alloc(size_t bytes) {
        select();
        // Same-PD ordered stream permits immediately reusing retired buffers.
        bytes=(bytes+255)&~size_t(255);
        void *p=nullptr;
        auto it=free_list.lower_bound(bytes);
        if(it!=free_list.end() && it->first<=bytes+bytes/4) {
            ++hits; bytes=it->first; p=it->second; free_list.erase(it);
        } else {
            if(reserved+bytes>size_t(5700)<<20) trim();
            need(reserved+bytes<=(size_t(6656)<<20),"HBM budget exceeded; reduce resolution or sequence");
            XR(xpu_malloc(&p,bytes,XPU_MEM_HBM));
            reserved+=bytes;
            peak_reserved=std::max(peak_reserved,reserved);
        }
        active+=bytes;peak=std::max(peak,active);
        return {p,[d=shared_from_this(),bytes](void *p) {
            if(getpid()!=d->owner) return;
            d->active-=bytes;
            if(d->closed || d->failed) {
                xpu_set_device(d->id); if(!d->closed) xpu_wait();
                xpu_free(p);d->reserved-=bytes;
            } else d->free_list.emplace(bytes,p);
        }};
    }
    T make(Dims s) {return {shared_from_this(),s,alloc(size_t(count(s))*4),nullptr};}
    py::dict stats() const {
        py::dict r;
        r["device"]=id;r["calls"]=ops;r["ops"]=counters;r["pool_hits"]=hits;r["slice_views"]=views;
        r["peak_bytes"]=peak;r["peak_reserved_bytes"]=peak_reserved;r["live_bytes"]=active;
        r["reserved_bytes"]=reserved;r["waits"]=waits;r["uploads"]=uploads;r["readbacks"]=reads;
        r["host_to_card_bytes"]=h2d;r["card_to_host_bytes"]=d2h;r["peer_bytes"]=p2p;
        r["device_failed"]=failed;
        return r;
    }
    void upload(void *p,const void *src,size_t n) {
        // Host DMA bypasses the ordered XDNN queue. A recycled allocation
        // can still be a source for a pending cast or quantization kernel.
        if(completed!=ops) sync();
        select();XR(xpu_memcpy(p,src,n,XPU_HOST_TO_DEVICE));h2d+=n;++uploads;
    }
    void download(void *dst,const void *p,size_t n) {
        sync();XR(xpu_memcpy(dst,p,n,XPU_DEVICE_TO_HOST));d2h+=n;++reads;
    }
    T tensor(FArray a) {
        Dims s;
        for(int i=0;i<a.ndim();++i) s.push_back(int(a.shape(i)));
        T t=make(s);
        need(t.num()==a.size(),"invalid array size");
        upload(t.f(),a.data(),a.nbytes());return t;
    }
    T from_half(py::array_t<uint16_t,py::array::c_style> a) {
        static_assert(sizeof(float16)==2);
        Dims s;
        for(int i=0;i<a.ndim();++i) s.push_back(int(a.shape(i)));
        T t=make(s);
        need(t.num()==a.size(),"invalid half array size");
        auto h=alloc(a.nbytes());
        upload(h.get(),a.data(),a.nbytes());
        op(xd::cast<float16,float>(c,(const float16*)h.get(),t.f(),t.num()),"cast_fp16");
        return t;
    }
    T peer(const T &src) {
        if(src.dev.get()==this) return src;
        need(src.dev->id!=id,"duplicate PD contexts");
        src.dev->sync();
        if(completed!=ops) sync();
        size_t size=size_t(src.num())*(src.mx?sizeof(int16_t):sizeof(float));
        T y{shared_from_this(),src.s,alloc(size),src.mx?alloc(256):nullptr};
        XR(xpu_memcpy_peer(id,y.buf.get(),src.dev->id,src.buf.get(),size));
        if(src.mx) {
            XR(xpu_memcpy_peer(id,y.mx.get(),src.dev->id,src.mx.get(),256));
            p2p+=256;
        }
        sync();p2p+=size;
        return y;
    }
    T pack(const T &w) {
        use(w);
        need(w.s.size()==2 || w.s.size()==4,"pack a matrix or convolution weight");
        T r={shared_from_this(),w.s,alloc(size_t(w.num())*2),alloc(256)};
        auto mx=(float*)r.mx.get();
        op(xd::findmax<float>(c,w.f(),mx,w.num()),"findmax");
        op(xd::quantization<float,int16_t>(c,w.f(),(int16_t*)r.buf.get(),w.num(),mx),"pack_int16");
        return r;
    }
    T binary(const T &a,const T &b,int kind) {
        use(a);use(b);
        int rank=std::max(a.s.size(),b.s.size());
        Dims as(rank,1),bs(rank,1),out(rank);
        std::copy(a.s.begin(),a.s.end(),as.end()-a.s.size());
        std::copy(b.s.begin(),b.s.end(),bs.end()-b.s.size());
        for(int i=0;i<rank;++i) {
            need(as[i]==bs[i] || as[i]==1 || bs[i]==1,"broadcast shape mismatch");
            out[i]=std::max(as[i],bs[i]);
        }
        T y=make(out);
#define BINARY(K,F) case K: if(as==bs) {op(xd::F<float>(c,a.f(),b.f(),y.f(),y.num()),#F);} \
    else {op(xd::broadcast_##F<float>(c,a.f(),b.f(),y.f(),as,bs),"broadcast_" #F);} break
        switch(kind) {
            BINARY(0,add);
            BINARY(1,mul);
            BINARY(2,sub);
            BINARY(3,div);
            default:throw std::invalid_argument("unknown binary operation");
        }
#undef BINARY
        return y;
    }
    T linear(const T &x,const T &w,const T *bias) {
        use(x);use(w);
        need(!x.s.empty() && w.s.size()==2 && x.s.back()==w.s[1],"linear shape mismatch");
        int n=w.s[0],k=w.s[1],m=x.num()/k;
        Dims s=x.s;s.back()=n;
        T y=make(s);
        if(w.mx) op(xd::fc<float,int16_t,float,int16_t>(c,x.f(),(int16_t*)w.buf.get(),y.f(),m,n,k,false,true,nullptr,(float*)w.mx.get(),nullptr),"linear_packed");
        else op(xd::fc<float,float,float,int16_t>(c,x.f(),w.f(),y.f(),m,n,k,false,true,nullptr,nullptr,nullptr),"linear");
        return bias?binary(y,*bias,false):y;
    }
    T conv(const T &x,const T &w,const T *bias,int stride,int padding) {
        return conv2d(x,w,bias,{stride,stride},{padding,padding},{1,1},1);
    }
    T conv2d(const T &x,const T &w,const T *bias,const Dims &st,const Dims &pad,const Dims &dil,int groups) {
        use(x);use(w);
        need(x.s.size()==4 && w.s.size()==4 && groups>0 && x.s[1]%groups==0 &&
             x.s[1]/groups==w.s[1] && w.s[0]%groups==0,"conv shape mismatch");
        int b=x.s[0],ch=x.s[1],h=x.s[2],width=x.s[3],f=w.s[0],kh=w.s[2],kw=w.s[3];
        need(st.size()==2 && pad.size()==2 && dil.size()==2,"conv parameters");
        if(bias){use(*bias);need(bias->s==Dims{f},"conv bias");}
        Dims kernel{kh,kw},shape{b,f,h,width};
        for(int i=0;i<2;++i) {
            need(st[i]>0 && st[i]<64 && dil[i]>0 && dil[i]<64 && pad[i]>=0 &&
                 pad[i]<65536,"conv parameters");
            int64_t effective=1+int64_t(kernel[i]-1)*dil[i];
            int extent=shape[i+2]+2*pad[i];
            need(effective<=extent && pad[i]<effective,"conv kernel size or padding");
            shape[i+2]=(extent-int(effective))/st[i]+1;
        }
        T y=make(shape);
        if(w.mx) op(xd::conv2d<float,int16_t,float,int16_t>(c,x.f(),(int16_t*)w.buf.get(),y.f(),b,ch,h,width,f,kernel,st,pad,dil,groups,nullptr,(float*)w.mx.get(),nullptr,true),"conv_packed");
        else op(xd::conv2d<float,float,float,int16_t>(c,x.f(),w.f(),y.f(),b,ch,h,width,f,kernel,st,pad,dil,groups,nullptr,nullptr,nullptr,true),"conv");
        return bias?binary(y,bias->reshape({1,f,1,1}),false):y;
    }
    T bmm(const T &x,const T &b,bool tr) {
        use(x);use(b);
        need(x.s.size()==3 && b.s.size()==3 && x.s[0]==b.s[0],"bmm requires equal batches");
        int batch=x.s[0],m=x.s[1],k=x.s[2],n=b.s[tr?1:2];
        need(k==b.s[tr?2:1],"bmm contracting dimensions");
        T y=make({batch,m,n});
        op(xd::fc_batched<float,float,float,int16_t>(c,batch,false,tr,m,n,k,1.f,x.f(),m*k,b.f(),n*k,0.f,y.f(),m*n,nullptr,nullptr),"bmm");
        return y;
    }
    T unary(const T &x,int type,float alpha=1,float beta=0) {
        use(x);T y=make(x.s);int n=x.num();
        switch(type) {
        case 0:op(xd::scale<float>(c,x.f(),y.f(),n,true,alpha,beta),"scale");break;
        case 1:op(xd::swish<float>(c,x.f(),y.f(),n),"silu");break;
        case 2:op(xd::gelu<float>(c,x.f(),y.f(),n),"gelu");break;
        case 3:op(xd::sigmoid<float>(c,x.f(),y.f(),n),"sigmoid");break;
        case 4:op(xd::square<float>(c,x.f(),y.f(),n),"square");break;
        case 5:op(xd::rsqrt<float>(c,x.f(),y.f(),n),"rsqrt");break;
        case 6:op(xd::relu<float>(c,x.f(),y.f(),n),"relu");break;
        case 7:op(xd::sqrt<float>(c,x.f(),y.f(),n),"sqrt");break;
        case 8:op(xd::exp<float>(c,x.f(),y.f(),n),"exp");break;
        case 9:op(xd::log<float>(c,x.f(),y.f(),n),"log");break;
        case 10:op(xd::tanh<float>(c,x.f(),y.f(),n),"tanh");break;
        case 11:op(xd::erf<float>(c,x.f(),y.f(),n),"erf");break;
        case 12:op(xd::clip<float>(c,x.f(),y.f(),n,alpha,beta),"clip");break;
        case 13:op(xd::abs<float>(c,x.f(),y.f(),n),"abs");break;
        case 14:op(xd::leaky_relu<float>(c,x.f(),y.f(),n,alpha),"leaky_relu");break;
        case 15:op(xd::cos<float>(c,x.f(),y.f(),n),"cos");break;
        case 16:op(xd::sin<float>(c,x.f(),y.f(),n),"sin");break;
        case 17:op(xd::approximate_gelu<float>(c,x.f(),y.f(),n),"gelu_tanh");break;
        default:throw std::invalid_argument("unknown unary operation");
        }
        return y;
    }
    T softmax(const T &x) {
        use(x);need(!x.s.empty(),"scalar softmax");
        int n=x.s.back();
        T y=make(x.s);
        op(xd::softmax<float>(c,x.f(),y.f(),{x.num()/n,n},1),"softmax");
        return y;
    }
    T norm(const T &x,const T *w,const T *bias,float eps,int groups) {
        use(x);need(!x.s.empty() && eps>0 && groups>=0,"normalization parameters");
        if(groups) need(x.s.size()==4 && x.s[1]%groups==0,"group norm expects NCHW");
        int n=groups?x.s[1]:x.s.back(),m=groups?x.s[0]*groups:x.num()/n;
        for(auto t:{w,bias}) if(t) {use(*t);need(t->num()==n,"normalization weight length");}
        // On KL1, group_norm internally dispatches layernorm_fwd_tiny
        // without its affine vectors for short groups. Avoid that path and
        // compute centered variance and the channel affine on the same PD.
        if(groups) {
            T rows=x.reshape({m,-1});
            T centered=binary(rows,reduce(rows,1,true,0),2);
            T variance=reduce(unary(centered,4),1,true,0);
            T inv=unary(unary(variance,0,1,eps),5);
            T y=binary(centered,inv,1).reshape(x.s);
            if(w)y=binary(y,w->reshape({1,n,1,1}),1);
            if(bias)y=binary(y,bias->reshape({1,n,1,1}),0);
            return y;
        }
        T weight=w?*w:full({n},1.f),offset=bias?*bias:full({n},0.f);
        T y=make(x.s),mean=make({m}),var=make({m});
        op(xd::layer_norm<float>(c,x.f(),y.f(),m,n,eps,weight.f(),offset.f(),mean.f(),var.f()),"layer_norm");
        return y;
    }
    T rms(const T &x,const T &w,float eps) {
        use(x);use(w);need(!x.s.empty() && w.num()==x.s.back() && eps>0,"RMS shape mismatch");
        int n=x.s.back(),m=x.num()/n;
        T sq=unary(x,4),mean=make({m,1});
        op(xd::reduce_mean<float>(c,sq.f(),mean.f(),{m,n},{1}),"reduce_mean");
        T inv=unary(unary(mean,0,1,eps),5);
        T normalized=binary(x.reshape({m,n}),inv,true);
        return binary(normalized,w.reshape({1,n}),true).reshape(x.s);
    }
    T transpose(const T &x,Dims p) {
        use(x);need(x.s.size()==p.size(),"transpose rank");
        Dims s;std::vector<bool> seen(p.size());
        for(int &i:p) {
            i=axis(i,p.size());need(!seen[i],"duplicate dimension");seen[i]=true;s.push_back(x.s[i]);
        }
        T y=make(s);op(xd::transpose<float>(c,x.f(),y.f(),x.s,p),"transpose");
        return y;
    }
    T slice(const T &x,int dim,int start,int end) {
        use(x);dim=axis(dim,x.s.size());
        need(start>=0 && end>start && end<=x.s[dim],"slice bound");
        Dims s=x.s;s[dim]=end-start;
        if(s==x.s) return x;
        int tail=1;for(int i=dim+1;i<int(x.s.size());++i) tail*=x.s[i];
        int outer=x.num()/(tail*x.s[dim]);
        // Contiguous, 256-byte aligned slices need no queue submission.
        // The alias keeps the source allocation alive until its last use.
        if(outer==1 && (start*tail)%64==0 && (end*tail)%64==0) {
            ++views;
            return {shared_from_this(),s,std::shared_ptr<void>(x.buf, x.f()+start*tail),nullptr};
        }
        T y=make(s);
        op(xd::slice<float>(c,x.f(),y.f(),{outer,x.s[dim],tail},{0,start,0},{outer,end,tail}),"slice");
        return y;
    }
    T concat(const std::vector<T> &xs,int dim) {
        need(!xs.empty(),"empty concat");
        auto s=xs[0].s;
        dim=axis(dim,s.size());
        int tail=1;for(int i=dim+1;i<int(s.size());++i) tail*=s[i];
        int outer=xs[0].num()/(tail*s[dim]);s[dim]=0;
        std::vector<Dims> shapes;
        std::vector<const float*> inputs;
        for(const auto &x:xs) {
            use(x);
            need(x.s.size()==s.size(),"concat rank mismatch");
            for(int i=0;i<int(s.size());++i) if(i!=dim) need(s[i]==x.s[i],"concat shape mismatch");
            inputs.push_back(x.f());shapes.push_back({outer,x.s[dim],tail});
            s[dim]+=x.s[dim];count(s);
        }
        T y=make(s);op(xd::concat<float>(c,inputs,y.f(),shapes,1),"concat");
        return y;
    }
    T upsample(const T &x) {
        use(x);need(x.s.size()==4,"upsample expects NCHW");
        auto s=x.s;
        // KL1 XDNN does not implement nearest_resize2d. Duplicate each
        // element and then each row on the same stream, exactly (no rounding).
        count({s[0],s[1],2*s[2],2*s[3]});
        auto a=x.reshape({-1,1});
        auto b=concat({a,a},1).reshape({-1,1,2*s[3]});
        return concat({b,b},1).reshape({s[0],s[1],2*s[2],2*s[3]});
    }
#include "resident_ops.inc"
    T embedding(const T &w,IArray ids) {return lookup(w,token_ids(ids));}
    int64_t argmax(const T &x) {
        use(x);need(!x.s.empty() && x.s.back()==x.num(),"argmax requires a single vector");
        auto out=alloc(8);
        op(xd::argmax<float,int64_t>(c,x.f(),(int64_t*)out.get(),{1,x.num()},1),"argmax");
        int64_t id;download(&id,out.get(),8);
        need(id>=0 && id<x.num(),"invalid KL1 argmax result");return id;
    }
};
py::array_t<float> Tensor::numpy() const {
    py::array_t<float> a(s);dev->download(a.mutable_data(),f(),num()*4ul);return a;
}
PYBIND11_MODULE(_resident,m) {
    py::class_<Tokens>(m,"TokenIds")
        .def_property_readonly("shape",[](const Tokens &x){return py::tuple(py::cast(x.data.s));});
    py::class_<T>(m,"Tensor")
        .def_property_readonly("shape",[](const T &x){return py::tuple(py::cast(x.s));})
        .def("reshape",[](const T &x,py::args dims){
            if(dims.size()==1 && !py::isinstance<py::int_>(dims[0])) return x.reshape(dims[0].cast<Dims>());
            return x.reshape(dims.cast<Dims>());})
        .def("numpy",&T::numpy);
    py::class_<Device,std::shared_ptr<Device>>(m,"Native")
        .def(py::init<int>()).def("tensor",&Device::tensor).def("sync",&Device::sync)
        .def("from_half",&Device::from_half)
        .def("close",&Device::close).def("trim",&Device::trim).def("snapshot",&Device::stats)
        .def("peer",&Device::peer).def("pack",&Device::pack)
        .def("linear",&Device::linear).def("conv",&Device::conv)
        .def("conv2d",&Device::conv2d).def("pool2d",&Device::pool2d).def("adaptive_avg",&Device::adaptive_avg)
        .def("token_ids",&Device::token_ids).def("lookup",&Device::lookup)
        .def("reduce",&Device::reduce).def("expand",&Device::expand).def("full",&Device::full)
        .def("causal_mask",&Device::causal_mask).def("masked_softmax",&Device::masked_softmax)
        .def("mask_bias",&Device::mask_bias)
        .def("bmm",&Device::bmm).def("binary",&Device::binary).def("unary",&Device::unary)
        .def("norm",&Device::norm).def("rms",&Device::rms).def("softmax",&Device::softmax)
        .def("concat",&Device::concat).def("slice",&Device::slice).def("transpose",&Device::transpose)
        .def("upsample",&Device::upsample).def("embedding",&Device::embedding).def("argmax",&Device::argmax);
}
