// Bind the selected-key stages to inline or device-resident segment tables.

template <class MapArg>
__global__ void norm_rope_multi_kernel(float* __restrict__ values, std::uint64_t row_stride, std::uint32_t head_dim,
    std::uint32_t head_stride, const float* __restrict__ norm, MapArg mapa, const float2* __restrict__ cs, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    norm_rope_kernel_body(values, row_stride, head_dim, head_stride, norm, base_position(map, seg_of(map, blockIdx.y)), cs, tables);
}
template <class MapArg>
__global__ void store_multi_kernel(const float* __restrict__ ik, const float* __restrict__ k, const float* __restrict__ v, MapArg mapa) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.y);
    store_kernel_body(ik, k, v, base_position(map, seg), map.raw_index[seg], map.kv[seg]);
}
// grid-stride over the window's pooled blocks (eager grid = the block count: one pass per CTA)
template <class MapArg>
__global__ void block_pool_multi_kernel(MapArg mapa, const float* __restrict__ key_norm, const float2* __restrict__ cs,
    am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    const unsigned total = map.pool_begin[map.n];
    for (unsigned i = blockIdx.x; i < total; i += gridDim.x) {
        unsigned seg = 0;
        while (seg + 1U < map.n && i >= map.pool_begin[seg + 1U]) ++seg;
        block_pool_kernel_body(map.raw_index[seg], map.pool_first[seg] - map.pool_begin[seg] + i, key_norm, cs, tables, map.pooled[seg]);
        __syncthreads();  // the next block reuses the shared buffers
    }
}
template <class MapArg>
__global__ __launch_bounds__(128) void attention_score_half_multi_kernel(const float* __restrict__ q_gate, MapArg mapa,
    const std::uint32_t* __restrict__ all_selected, float* __restrict__ all_scores) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.z);
    attention_score_half_kernel_body(q_gate, base_position(map, seg), all_selected, map.kv[seg], all_scores);
}
template <class MapArg>
__global__ __launch_bounds__(256) void softmax_multi_kernel(float* __restrict__ all_scores, MapArg mapa, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    softmax_kernel_body(all_scores, base_position(map, seg_of(map, blockIdx.y)), tables);
}
template <class MapArg>
__global__ __launch_bounds__(kOutThreads) void attention_output_multi_kernel(const float* __restrict__ q_gate, MapArg mapa,
    const std::uint32_t* __restrict__ all_selected, const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.y);
    attention_output_kernel_body(q_gate, base_position(map, seg), all_selected, map.kv[seg], all_scores, output, tables);
}
template <class MapArg>
__global__ __launch_bounds__(kOutThreads) void attention_output_head_multi_kernel(const float* __restrict__ q_gate, MapArg mapa,
    const std::uint32_t* __restrict__ all_selected, const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.y);
    attention_output_head_kernel_body(q_gate, base_position(map, seg), all_selected, map.kv[seg], all_scores, output, tables);
}
template <class MapArg>
__global__ __launch_bounds__(kOutThreads) void attention_output_head_multi_pipe_kernel(const float* __restrict__ q_gate, MapArg mapa,
    const std::uint32_t* __restrict__ all_selected, const float* __restrict__ all_scores, float* __restrict__ output, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.y);
    attention_output_head_pipe_body(q_gate, base_position(map, seg), all_selected, map.kv[seg], all_scores, output, tables);
}
template <class MapArg>
__global__ __launch_bounds__(kFusedThreads, 1) void attention_fused_multi_kernel(const float* __restrict__ q_gate, MapArg mapa,
    const std::uint32_t* __restrict__ all_selected, float* __restrict__ output, am::Tables tables) {
    const SegmentMap& map = map_of(mapa);
    const unsigned seg = seg_of(map, blockIdx.y);
    attention_fused_body(q_gate, base_position(map, seg), all_selected, map.kv[seg], output, tables);
}
