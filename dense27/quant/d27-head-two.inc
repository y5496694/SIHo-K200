// Two independent M=1 activations reuse the same weights and scales.
// Every component uses the launch's original scalar coefficient, MAC order
// and 32-lane dot product. The first result occupies vectors 0..63 and the
// second 64..127 within each of the two existing 128-vector slots.
static __device__ inline void head_mac(int buf,int base,int row,float a0,float a1) {
    auto *e=&((v16f32*)0)[buf*128+row*64];
    mm_cfg_stride(1);mm_cfg_basic_int8(32,1,16);
#pragma clang loop unroll(disable)
    for(int b=0;b<16;++b){
        auto *w=&((v32i8*)0)[buf*512+b*16];
        auto *a=&((v32i8*)0)[(row*64+base+b)*128];
        mm_cfg_dequant_scale(a0);
        mm_int4(&e[b],a,w,MAC_INT8_D8W4);
        mm_int4(&e[32+b],a,&w[256],MAC_INT8_D8W4);
        mm_cfg_dequant_scale(a1);
        mm_acc_int4(&e[b],&a[64],w,MAC_INT8_D8W4);
        mm_acc_int4(&e[32+b],&a[64],&w[256],MAC_INT8_D8W4);
    }
}
static __device__ inline void head_ew(int buf,int slot) {
    auto *e=&((v16f32*)0)[buf*128],*s=&((v16f32*)0)[256+slot*64];
    ew_cfg_activation_type(EW_NOACT);ew_cfg_coeff_scalar(0.f,0.f,1.f);
    ew_cfg_findmax(0,0.f);ew_cfg_stream_size(64);ew_cfg_col_size(NBANKS);
    ew_dsmul(e,e,s,EW_L2E);
    ew_dsmul(e+64,e+64,s,EW_L2E);
}
static __device__ inline void head_rs(int buf) {
    auto *e=&((v16f32*)0)[buf*128],*r=(v16f32*)(buf*8192);
    rs_row_cfg_stride(1,4);rs_row_cfg_loop(16);
    for(int i=0;i<4;++i)rs_row_batch(&r[i][0],&e[i*16][0],NBANKS);
    for(int i=0;i<4;++i)rs_row_batch(&r[64+i][0],&e[64+i*16][0],NBANKS);
}
static __device__ inline void head_store(_global_ptr_ float *p,int buf) {
    for(int r=0;r<2;++r)for(int h=0;h<2;++h){
        auto *dst=gptr_f32(p,r*(8704*160)+h*5120);
        dma_cfg(DMA_GM|DMA_FP32|highptr(dst),DMA_L2R|DMA_FP32,0.f);
        dma_cfg_2d(16,128,256);
        dma_o_2d(lowptr(dst),(v16f32*)(buf*8192+r*4096+h*128),128);
    }
}
