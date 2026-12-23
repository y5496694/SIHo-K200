extern "C" bool d27_submit_gdn_short(CommonQ4Workspace &work,int id,float *a,float *b,
        const CommonQ4Weight &left,const CommonQ4Weight &right,const CommonQ4ActivationLease &lease) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if(d27_submitting_gdn_left || !a || !b || lease.chunks()!=1 ||
       ((uintptr_t(a)|uintptr_t(b))&255))return false;
    const auto x=left.info(),y=right.info();
    const auto c=lease.chunk(0);
    if(x.device!=id || y.device!=id || x.k!=5120 || y.k!=5120 ||
       x.n!=4096 || y.n!=4352 || x.kp!=x.k || y.kp!=y.k || x.np!=x.n || y.np!=y.n ||
       c.rows<2 || c.rows>8 || c.padded_rows!=c.rows || c.components!=1 ||
       !lease.matches(id,5120,c.rows,InputType::f32,1))return false;
    // Only this paired operation can defer the wait on the left GEMM.
    // The caller retains the lease and drains both PDs before reuse.
    struct Scoped {
        Scoped(){d27_submitting_gdn_left=true;}
        ~Scoped(){d27_submitting_gdn_left=false;}
    };
    {
        Scoped scope;
        if(!common_q4_submit_shared(work,id,a,left,lease,1))return false;
        common_q4_finish_submit(work);
    }
    if(common_q4_submit_shared(work,id,b,right,lease,1))return true;
    // A failing second arm must never leak a queued first projection.
    select(id);
    check(xpu_wait());
    return false;
}
