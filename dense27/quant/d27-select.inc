    // Wide TP projections have four exact FP32 splits at M128. Reducing
    // that count changes the accumulation order, so it is explicitly opt-in.
    int join_index=14;
    const char *join_name="kunlun-common-join-slices";
    const bool d27_shape=(k==5120 && (n==4096 || n==4352 || n==7168 || n==8704)) ||
                         (k==6144 && n==2560) || (k==8704 && n==5120);
    const bool d27_m128=owners && tiny_eligible && m==128 && mt==128 && parts==4 &&
                        nt==32 && kt==128 && path==6 && d27_shape;
    const bool d27_m64=m==64 && mt==64 && parts==2 && path==5 && k==8704 && n==5120;
    if(!dtype && (d27_m64 || d27_m128) && !d27_reference()){
        join_index=72;
        join_name="d27-wide";
        if(d27_m128){
            const auto *short_sum=std::getenv("D27_SHORT_SUM");
            if((k==5120 || k==6144) && short_sum && !std::strcmp(short_sum,"1")){
                // The allocation above already accommodates four parts.
                // Each of the two partitions fits the 512 KiB L1D.
                require(k%256==0 && (k/2)*128<=524288);
                parts=2;
                program=74;
                name="d27-owner2";
            }else{
                program=73;
                name="d27-owner4";
            }
        }
    }
    if(owners && !s.programs[program].fn)
        std::fprintf(stderr,"Kunlun Q4 GEMM owners PD%d: %s, M128, splits=%d\n",s.id,name,parts);
    if(parts>1)common_program(s,join_index,join_name);
