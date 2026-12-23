// Methods of Device. Only token_ids crosses the host/device boundary.
    Tokens token_ids(IArray ids) {
        need(ids.size()>0 && ids.size()<=(1<<20),"token count");
        Dims dims;
        for(int i=0;i<ids.ndim();++i) dims.push_back(int(ids.shape(i)));
        auto range=std::minmax_element(ids.data(),ids.data()+ids.size());
        need(*range.first>=0,"negative token");
        T data=make(dims);
        static_assert(sizeof(int)==sizeof(float));
        upload(data.buf.get(),ids.data(),ids.nbytes());
        return {data,*range.first,*range.second};
    }
    T lookup(const T &w,const Tokens &ids) {
        use(w);use(ids.data);
        need(w.s.size()==2 && ids.min_id>=0 && ids.max_id<w.s[0],"invalid token or embedding shape");
        Dims shape=ids.data.s;
        shape.push_back(w.s[1]);
        T y=make(shape);
        op(xd::embedding<float,int>(c,w.f(),(int*)ids.data.buf.get(),y.f(),w.s[0],w.s[1],
                                    ids.data.num(),-1,0),"embedding");
        return y;
    }
    T full(Dims dims,float value) {
        T y=make(dims);
        op(xd::constant<float>(c,y.f(),y.num(),value),"fill");
        return y;
    }
    T reduce(const T &x,int dim,bool keep,int kind) {
        use(x);
        dim=axis(dim,x.s.size());
        auto out=x.s;
        if(keep)out[dim]=1;else out.erase(out.begin()+dim);
        int n=x.s[dim],tail=1;
        for(int i=int(x.s.size())-1;i>dim;--i)tail*=x.s[i];
        if(n==1)return x.reshape(out);
        int before=x.num()/n/tail;
        Dims shape=tail==1?Dims{before,n}:Dims{before,n,tail};
        T y=make(out);
        switch(kind) {
        case 0:op(xd::reduce_mean<float>(c,x.f(),y.f(),shape,{1}),"reduce_mean");break;
        case 1:op(xd::reduce_sum<float>(c,x.f(),y.f(),shape,{1}),"reduce_sum");break;
        case 2:op(xd::reduce_max<float>(c,x.f(),y.f(),shape,{1}),"reduce_max");break;
        case 3:op(xd::reduce_min<float>(c,x.f(),y.f(),shape,{1}),"reduce_min");break;
        default:throw std::invalid_argument("unknown reduction");
        }
        return y;
    }
    T expand(const T &x,const Dims &dst) {
        use(x);need(dst.size()>=x.s.size(),"expand rank");
        Dims src(dst.size(),1);
        std::copy(x.s.begin(),x.s.end(),src.end()-x.s.size());
        for(size_t i=0;i<dst.size();++i)need(src[i]==1 || src[i]==dst[i],"expand shape");
        if(src==dst)return x.reshape(dst);
        T y=make(dst);
        op(xd::broadcast<float>(c,x.f(),y.f(),src,dst),"broadcast");
        return y;
    }
    T pool2d(const T &x,const Dims &ks,const Dims &st,const Dims &pad,bool maximum,bool include_pad) {
        use(x);
        need(x.s.size()==4 && ks.size()==2 && st.size()==2 && pad.size()==2,"pool2d parameters");
        Dims shape=x.s;
        for(int i=0;i<2;++i){
            need(ks[i]>0 && ks[i]<65536 && st[i]>0 && st[i]<65536 &&
                 pad[i]>=0 && pad[i]<=ks[i]/2 && x.s[i+2]+2*pad[i]>=ks[i],"pool parameters");
            shape[i+2]=(x.s[i+2]+2*pad[i]-ks[i])/st[i]+1;
        }
        T y=make(shape);
        int batch=x.s[0],channels=x.s[1],height=x.s[2],width=x.s[3];
        if(maximum)op(xd::max_pool2d<float>(c,x.f(),y.f(),nullptr,batch,channels,height,width,
                                              ks,st,pad,true),"max_pool2d");
        else op(xd::avg_pool2d<float>(c,x.f(),y.f(),batch,channels,height,width,
                                     ks,st,pad,include_pad,true),"avg_pool2d");
        return y;
    }
    T adaptive_avg(const T &x,int oh,int ow) {
        use(x);need(x.s.size()==4 && oh>0 && ow>0,"adaptive average pool parameters");
        int n=x.s[0],ch=x.s[1],h=x.s[2],w=x.s[3];
        if(oh==1 && ow==1)
            return reduce(x.reshape({n,ch,h*w}),2,true,0).reshape({n,ch,1,1});
        T y=make({n,ch,oh,ow});
        op(xd::adaptive_avg_pool2d<float>(c,x.f(),y.f(),n,ch,h,w,oh,ow,true),"adaptive_avg_pool2d");
        return y;
    }
    T causal_mask(int q,int k,int past) {
        need(q>0 && k>0 && past>=0 && past<=k,"invalid causal mask");
        if(past>=k-1)return full({q,k},0);
        need(q<=(1<<23) && k<=(1<<23),"attention dimensions");
        T dst=make({q,k}),r=make({q,1}),col=make({1,k});
        op(xd::range<float>(c,r.f(),float(past),1.f,q),"range");
        op(xd::range<float>(c,col.f(),0.f,1.f,k),"range");
        auto condition=alloc(dst.num()*sizeof(bool));
        op(xd::broadcast_less_than<float>(c,r.f(),col.f(),(bool*)condition.get(),r.s,col.s),"causal_mask");
        T zero=full(dst.s,0),blocked=full(dst.s,-std::numeric_limits<float>::infinity());
        op(xd::select<float>(c,(bool*)condition.get(),blocked.f(),zero.f(),dst.f(),
                             {dst.num()},{dst.num()}),"select");
        return dst;
    }
    T choose(const T &mask,float target,const T &positive,const T &negative) {
        use(mask);use(positive);use(negative);
        need(mask.s==positive.s && mask.s==negative.s,"invalid select shapes");
        auto cond=alloc(mask.num()*sizeof(bool));
        T value=full(mask.s,target),y=make(mask.s);
        op(xd::equal<float>(c,mask.f(),value.f(),(bool*)cond.get(),mask.num()),"equal");
        op(xd::select<float>(c,(bool*)cond.get(),positive.f(),negative.f(),y.f(),{y.num()},{y.num()}),"select");
        return y;
    }
    T mask_bias(const T &mask,bool true_allowed) {
        T zero=full(mask.s,0),blocked=full(mask.s,-std::numeric_limits<float>::infinity());
        return true_allowed?choose(mask,0,blocked,zero):choose(mask,0,zero,blocked);
    }
    T masked_softmax(const T &x) {
        use(x);need(!x.s.empty(),"scalar softmax");
        // KL1 softmax returns NaNs even with a single -inf. Replace blocked
        // scores before softmax, then force their probabilities to zero.
        auto blocked=alloc(x.num()*sizeof(bool));
        Dims flat{x.num()};
        T lowest=full(x.s,-std::numeric_limits<float>::max());
        op(xd::less_than<float>(c,x.f(),lowest.f(),(bool*)blocked.get(),x.num()),"masked_scores");
        T finite=make(x.s);
        op(xd::select<float>(c,(bool*)blocked.get(),lowest.f(),x.f(),finite.f(),flat,flat),"select");
        T weights=softmax(finite),zero=full(x.s,0),y=make(x.s);
        op(xd::select<float>(c,(bool*)blocked.get(),zero.f(),weights.f(),y.f(),flat,flat),"select");
        return y;
    }
