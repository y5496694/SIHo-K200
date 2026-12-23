// Revisions are shared across both strict backend contexts. Weight buffer
// mutation and graph traversal always hold the same recursive runtime lock.
static uint64_t dual_revision=1;
static std::map<ggml_backend_buffer_t,bool> dual_sources;
static bool dual_read_only(ggml_backend_buffer_t b) {
    return b && ggml_backend_buffer_get_usage(b)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
static void dual_change(ggml_backend_buffer_t b) {
    // Usage is mutable. A previously mirrored weight may already have
    // switched to ANY or COMPUTE when the first mutation reaches us.
    if(dual_sources.count(b)) {
        ++dual_revision;
        dual_sources.clear();
    }
}
