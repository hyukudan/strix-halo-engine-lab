// Included in the serial launch TU after hip_moe_wave_rows.inc.
template <WeightKind Kind, typename Input>
__device__ __forceinline__ float narrow_dot(const Input* input, const void* bank, unsigned width,
    std::uint64_t row, unsigned lane) {
    const std::uint64_t rows[1] = {row};
    float partial[1][8] = {};
    wave_projection_leaves<Kind, false>(input, bank, width, rows, lane, partial);
    wave_reduce_expert<Kind>(partial[0], lane);
    return partial[0][0];
}

// One CTA owns an entire token. Only this CTA reads its activation tile and
// each output has the same wave owner across slots. No inter-CTA dependency.
template <WeightKind Gate, WeightKind Down>
__global__ __launch_bounds__(256) void narrow_rows_kernel(moe_experts_tu::NarrowRows x,
    unsigned hidden, unsigned intermediate, unsigned top_k, unsigned experts) {
    extern __shared__ float activated[];
    if (*x.status != 0U) return;  // immutable after validation
    const auto r = static_cast<unsigned>(blockIdx.x);
    const auto lane = static_cast<unsigned>(threadIdx.x) % 32U;
    const auto wave = static_cast<unsigned>(threadIdx.x) / 32U;
    const auto* input = x.input + r * x.input_stride;
    auto* out = x.accumulation + r * x.output_stride;
    for (unsigned s = 0; s < top_k; ++s) {
        const auto expert = x.routes[r * x.route_stride + s];
        if (expert >= experts) return;  // uniform for the whole CTA
        const float weight = x.weights[r * x.weight_stride + s];
        for (unsigned i = wave; i < intermediate; i += kThreads / 32U) {
            const std::uint64_t row = std::uint64_t{expert} * intermediate + i;
            const float g = narrow_dot<Gate>(input, x.gate, hidden, row, lane);
            const float u = narrow_dot<Gate>(input, x.up, hidden, row, lane);
            if (!lane) activated[i] = routed_activation_value(g, u);
        }
        __syncthreads();
        for (unsigned h = wave; h < hidden; h += kThreads / 32U) {
            const std::uint64_t row = std::uint64_t{expert} * hidden + h;
            const float dot = narrow_dot<Down>(activated, x.down, intermediate, row, lane);
            if (!lane) out[h] = (s ? out[h] : 0.0F) + dot * weight;
        }
        __syncthreads();  // finish all readers before recycling the tile
    }
}

bool launch_narrow_rows(const moe_experts_tu::NarrowRows& x, WeightKind gate, WeightKind down, unsigned rows,
    unsigned hidden, unsigned intermediate, unsigned top_k, unsigned experts) {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_FUSED_NARROW", false, EnvFlagMatch::exact);
    if (!enabled || !rows || !intermediate || intermediate > 4096U || !hidden || !top_k || !experts) return false;
    const auto launch = [&]<WeightKind Gate, WeightKind Down>() {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(narrow_rows_kernel<Gate, Down>), dim3(rows), dim3(kThreads),
            intermediate * sizeof(float), hip_execution_stream(), x, hidden, intermediate, top_k, experts);
        check_hip(hipGetLastError(), "fused narrow expert projections");
        return true;
    };
    if (gate == WeightKind::q8_0 && down == gate && rows <= 8U)
        return launch.template operator()<WeightKind::q8_0, WeightKind::q8_0>();
    if (rows > 5U) return false;
    const auto launch_k = [&]<WeightKind Gate>() {
        switch (down) {
        case WeightKind::q4_k: return launch.template operator()<Gate, WeightKind::q4_k>();
        case WeightKind::q5_k: return launch.template operator()<Gate, WeightKind::q5_k>();
        case WeightKind::q6_k: return launch.template operator()<Gate, WeightKind::q6_k>();
        case WeightKind::q5_1: return launch.template operator()<Gate, WeightKind::q5_1>();
        default: return false;
        }
    };
    if (gate == WeightKind::q4_k) return launch_k.template operator()<WeightKind::q4_k>();
    if (gate == WeightKind::q5_k) return launch_k.template operator()<WeightKind::q5_k>();
    return false;
}
