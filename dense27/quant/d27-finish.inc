// Combo owners with four KT32 lanes per KT128 step. The final two-lane sum goes directly to L2E.
// Keep the original operand order and the fence on the first reduction.
// The original L1E -> L2E copy by (a * 1 + a * 0) is redundant for
// finite outputs. All producer/consumer RUN_ENGINE barriers remain.
static inline __device__ void d27_finish4() {
    v16f32* e=(v16f32*)0;
    ew_cfg_activation_type(EW_NOACT);ew_cfg_findmax(0,0.f);
    ew_cfg_col_size(16);ew_cfg_coeff_scalar(1.f,1.f,0.f);
    ew_cfg_stream_size(512);
    ew_dsmadd(&e[owners_acc],&e[owners_acc],&e[owners_acc+512],EW_L1E);
    xfence();
    ew_cfg_stream_size(256);
    ew_dsmadd((v16f32*)0,&e[owners_acc],&e[owners_acc+256],EW_L2E);
}
