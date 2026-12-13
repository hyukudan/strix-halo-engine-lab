// F9 `recur` gated delta decode step, trait `wave` (see gated_delta_step.hpp and gated_delta_lane_tree.hpp). Textual
// fragment with the parameters of gated_delta_step_body.inc and the same launch (grid value_heads * (head_dim /
// kStepValueTile), block kStepThreads, head_dim == kStepThreads); FP32 state only.
// Wave w of the block owns kWaveColumns value columns of the tile; lane = wave_lane(p, c) holds the keys
// k = p + kWaveKeyLanes * j of column c in registers. Both key reductions are the block form's halving tree: the lane's
// own levels in registers, then the residue butterfly over kWaveKeyLanes lanes. No LDS reduction buffer and no barrier;
// every lane of a column computes the delta and output itself (bitwise equal across the column's lanes).
// Every element sees the block form's operations in the same order: the state, core and policy bits are unchanged.
// NOLINTBEGIN
    using ::strix::ops::recur::kStepValueTile;
    using ::strix::ops::recur::kWaveColumns;
    using ::strix::ops::recur::kWaveKeyLanes;
    using ::strix::ops::recur::kWaveLaneKeys;
    using ::strix::ops::recur::kWaveLanes;
    static_assert(S == RecurrentStateType::f32, "the wave trait keeps FP32 state");
    __shared__ unsigned graph_reject;
    if (graph_status != nullptr) {
        if (threadIdx.x == 0) graph_reject = atomicAdd(graph_status, 0U) != 0;
        __syncthreads();
        if (graph_reject) return;
    }
    const auto tile_count = head_dim / kStepValueTile;
    const auto block = static_cast<std::uint32_t>(blockIdx.x);
    auto value_head = block / tile_count;
    if constexpr (requires { policy.local_head(value_head, key_heads); })
        value_head = policy.local_head(value_head, key_heads);
    const auto tile = block % tile_count;
    const auto thread = static_cast<std::uint32_t>(threadIdx.x);
    if (value_head >= value_heads || thread >= head_dim) return;
    const auto wave_lane_id = thread % kWaveLanes;
    const auto residue = wave_lane_id / kWaveColumns;
    const auto value_index = tile * kStepValueTile + (thread / kWaveLanes) * kWaveColumns + wave_lane_id % kWaveColumns;
    const auto key_head = value_head % key_heads;
    const auto q_base = static_cast<std::uint64_t>(key_head) * head_dim;
    const auto k_base = static_cast<std::uint64_t>(key_heads) * head_dim + q_base;
    const auto v_base = static_cast<std::uint64_t>(key_heads) * head_dim * 2ULL +
                        static_cast<std::uint64_t>(value_head) * head_dim;
    const auto head_state = static_cast<std::uint64_t>(value_head) * head_dim;
    float retained[kWaveLaneKeys];
    float terms[kWaveLaneKeys];
#pragma unroll
    for (std::uint32_t j = 0; j < kWaveLaneKeys; ++j) {
        const auto key = residue + kWaveKeyLanes * j;
        retained[j] = state_raw[(head_state + key) * head_dim + value_index] * policy.decay(gate, value_head, head_dim, key);
    }
    // Terms after every decay: the term barriers below must not separate the decays (a key-invariant decay is one exp).
#pragma unroll
    for (std::uint32_t j = 0; j < kWaveLaneKeys; ++j) {
        const auto key = residue + kWaveKeyLanes * j;
        terms[j] = policy.lane_term(retained[j], qkv[k_base + key]);
        asm volatile("" : "+v"(terms[j]));  // the rounded term, as the block form stores it to LDS
    }
    float reduced = ::strix::ops::recur::lane_halving<kWaveLaneKeys>(terms);
#pragma unroll
    for (std::uint32_t h = kWaveKeyLanes / 2U; h > 0U; h >>= 1U)
        reduced = reduced + __shfl_xor(reduced, static_cast<int>(::strix::ops::recur::wave_butterfly_offset(h)),
                                       static_cast<int>(kWaveLanes));
    const auto delta = (qkv[v_base + value_index] - reduced) * beta[value_head];
#pragma unroll
    for (std::uint32_t j = 0; j < kWaveLaneKeys; ++j) {
        const auto key = residue + kWaveKeyLanes * j;
        retained[j] = policy.update(qkv[k_base + key], delta, retained[j]);
        policy.observe(retained[j]);
        terms[j] = policy.lane_term(retained[j], qkv[q_base + key]);
        asm volatile("" : "+v"(terms[j]));
    }
    float output = ::strix::ops::recur::lane_halving<kWaveLaneKeys>(terms);
#pragma unroll
    for (std::uint32_t h = kWaveKeyLanes / 2U; h > 0U; h >>= 1U)
        output = output + __shfl_xor(output, static_cast<int>(::strix::ops::recur::wave_butterfly_offset(h)),
                                     static_cast<int>(kWaveLanes));
    if (residue == 0U) core[head_state + value_index] = output;
#pragma unroll
    for (std::uint32_t j = 0; j < kWaveLaneKeys; ++j)
        state_raw[(head_state + residue + kWaveKeyLanes * j) * head_dim + value_index] = retained[j];
// NOLINTEND
