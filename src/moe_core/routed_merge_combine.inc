// PF-2 fused MoE combine (strix/moe_routed_merge.hpp, STRIX_QPF2K_MOE_FUSED_INJECT=1, EXACT schedule): the routed
// top-k merge and the combine's shared add in one launch. combined[r][c] = BF16(shared[r][c] + routed[r][c]) with
// routed[r][c] the bits the standalone K-quant prompt merge stores (FP32 fmaf chain over k ascending from 0, the merge
// BF16 rule, the zeroing and status rules of its form), then the combine kernel's operand-pinned add (shared first)
// and its BF16 round. The routed [T, hidden] row is neither written nor read. A MoE prompt pass binds it for a merge
// its HC fold does not take (no fold at this step, or the fold declined the handoff).
//
// Zeroing: H32 experts or BF16 route slots (strix::moe_merge::zeroing_form). Dot: float, or std::uint16_t BF16 route
// words. Grid ((hidden / 2 + 255) / 256, rows), 256 threads: thread p of row r owns elements 2p and 2p + 1, as the
// standalone merge does. The combined row may be the shared row itself (each pair is loaded before its store); the
// launcher refuses any other overlap. Included inside an anonymous namespace of the translation unit that launches it.
__device__ __forceinline__ float moe_merge_combine_add(float shared, float routed) {
    float sum;
    asm volatile("v_add_f32 %0, %1, %2" : "=v"(sum) : "v"(shared), "v"(routed));  // combine_element's operand order
    return sum;
}
template <bool Zeroing, class Dot>
__global__ __launch_bounds__(256) void moe_routed_merge_combine_kernel(const Dot* rawdots, const float* weights,
    std::uint64_t weight_stride, const unsigned char* shared, std::uint64_t shared_stride, unsigned char* combined,
    std::uint64_t combined_stride, unsigned hidden, unsigned top_k, const unsigned* status, unsigned* status_or,
    const unsigned* csr_status) {
    static_assert(Zeroing || !std::is_same_v<Dot, std::uint16_t>, "BF16 route slots are a zeroing form");
    const unsigned r = blockIdx.y, p = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned error = Zeroing ? (status[std::uint64_t{strix::moe_merge::status_words_per_row} * r] | *csr_status) :
        status[std::uint64_t{strix::moe_merge::status_words_per_row} * r];
    if (status_or && p == 0U && error) atomicOr(status_or, error);
    if (2U * p >= hidden) return;
    unsigned routed = 0U;  // the BF16 pair the standalone merge stores at routed[r][2p], routed[r][2p + 1]
    bool merge = true;
    if constexpr (Zeroing) merge = error == 0U;
    if (merge) {
        const auto* w = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(weights) + r * weight_stride);
        const Dot* raw = rawdots + static_cast<std::uint64_t>(r) * top_k * hidden + 2U * p;
        float a = 0.0F, b = 0.0F;
        for (unsigned k = 0; k < top_k; ++k) {
            const auto* slot = raw + static_cast<std::uint64_t>(k) * hidden;
            float2 v;
            if constexpr (std::is_same_v<Dot, std::uint16_t>)
                v = strix::moe_route_bf16_load_pair(slot, 0U);
            else v = *reinterpret_cast<const float2*>(slot);
            a = fmaf(w[k], v.x, a);
            b = fmaf(w[k], v.y, b);
        }
        bool finite = true;
        if constexpr (Zeroing) finite = isfinite(a) && isfinite(b);
        if (finite) routed = strix::moe_merge::merge_bf16_bits(__float_as_uint(a)) |
            (strix::moe_merge::merge_bf16_bits(__float_as_uint(b)) << 16U);
        else if (status_or) atomicOr(status_or, strix::moe_merge::projection_nonfinite);
    }
    const unsigned x = reinterpret_cast<const unsigned*>(shared + r * shared_stride)[p];
    const float lo = moe_merge_combine_add(__uint_as_float(x << 16U), __uint_as_float(routed << 16U));
    const float hi = moe_merge_combine_add(__uint_as_float(x & 0xffff0000U), __uint_as_float(routed & 0xffff0000U));
    reinterpret_cast<unsigned*>(combined + r * combined_stride)[p] =
        static_cast<unsigned>(strix::numeric::bf16_bits::float_to_bf16(lo)) |
        (static_cast<unsigned>(strix::numeric::bf16_bits::float_to_bf16(hi)) << 16U);
}
