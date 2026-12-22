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
