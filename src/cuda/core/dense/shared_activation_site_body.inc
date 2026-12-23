// Adapt Qwen's strided, in-place gate/up workspace to the shared chain entries.
__global__ __launch_bounds__(chain::kThreads) void shared_activation_site(
    float* workspace_base, std::uint64_t workspace_stride, const std::uint16_t* input_base, std::uint64_t input_stride,
    const float* scalar, std::uint32_t intermediate, std::uint32_t hidden, amdmath::Tables tables) {
    __shared__ float scratch[chain::kThreads];
    float* workspace = workspace_base + blockIdx.y * workspace_stride;
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    float* up = workspace + intermediate;
    chain::ChainArgs args{};
    if (index < intermediate) {
        const chain::Gfx1151Silu silu{up, tables};
        args.aux[0] = &silu;
        float gate = workspace[index];
        chain::apply_element(SharedSilu{}, gate, index, args, {intermediate, 0});
        workspace[index] = gate;
    }
    if (blockIdx.x != 0) return;
    // Lane zero has consumed up[0]. Store the row sigmoid there for the down projection.
    const chain::Gfx1151FoldedGate folded{input_base + blockIdx.y * input_stride, scalar, input_stride, hidden, tables, up};
    args.aux[0] = &folded;
    chain::RegisterRow<1> empty{};
    chain::apply(SharedScalar{}, empty, args, {0, 0, 0, 0, 0, scratch});
}

// Fused shared_activation + A8 activation quantize (bit-identical to shared_activation_site + encode_activation):
// each warp holds 32 consecutive intermediate elements (one A8 group), eliminates the intermediate FP32 workspace
// write/read round-trip and one kernel launch per layer. Requires intermediate % 32 == 0.
__global__ __launch_bounds__(chain::kThreads) void shared_activation_quantize_site(
    float* workspace_base, std::uint64_t workspace_stride, const std::uint16_t* input_base, std::uint64_t input_stride,
    const float* scalar, std::uint32_t intermediate, std::uint32_t hidden, amdmath::Tables tables,
    std::int8_t* codes, float* deltas, std::uint32_t pitch) {
    __shared__ float scratch[chain::kThreads];
    const std::uint32_t row = blockIdx.y;
    float* workspace = workspace_base + static_cast<std::uint64_t>(row) * workspace_stride;
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    float* up = workspace + intermediate;
    chain::ChainArgs args{};
    if (index < intermediate) {
        const chain::Gfx1151Silu silu{up, tables};
        args.aux[0] = &silu;
        float hv = workspace[index];
        chain::apply_element(SharedSilu{}, hv, index, args, {intermediate, 0});
        int bad = !isfinite(hv);
        float amax = fabsf(hv);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            bad |= __shfl_xor_sync(0xffffffffU, bad, offset);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
        }
        const bool tiny = amax > 0.0F && amax < 0x1p-119F;
        const float delta = bad ? __uint_as_float(kCanonicalNan) : (amax == 0.0F || tiny) ? 1.0F : __fdiv_rn(amax, 127.0F);
        const float rounded = bad || tiny ? 0.0F : rintf(__fdiv_rn(hv, delta));
        const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
        codes[static_cast<std::uint64_t>(row) * intermediate + index] = static_cast<std::int8_t>(code);
        if ((threadIdx.x & 31U) == 0U) deltas[static_cast<std::uint64_t>(index >> 5U) * pitch + row] = delta;
    }
    if (blockIdx.x != 0) return;
    // Lane zero has consumed up[0]. Store the row sigmoid there for the down projection.
    const chain::Gfx1151FoldedGate folded{input_base + static_cast<std::uint64_t>(row) * input_stride, scalar, input_stride, hidden, tables, up};
    args.aux[0] = &folded;
    chain::RegisterRow<1> empty{};
    chain::apply(SharedScalar{}, empty, args, {0, 0, 0, 0, 0, scratch});
}
