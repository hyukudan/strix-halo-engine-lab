// Elementwise.
// The K10c fixture extracts this incumbent as its independent byte oracle.
// Leave it uninstantiated in the engine.
template <class = void>
__global__ void embedding_kernel(const unsigned char* __restrict__ table, const std::uint32_t* __restrict__ ids,
    std::uint16_t* __restrict__ out) {
    const unsigned row = blockIdx.x;
    const std::size_t token = ids[row];
    for (unsigned f = threadIdx.x; f < kHidden; f += blockDim.x) {
        const unsigned char* block = table + (token * (kHidden / 32U) + f / 32U) * 34U;
        const float scale = half_bits_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8U)));
        out[static_cast<std::size_t>(row) * kHidden + f] =
            float_to_bf16(__fmul_rn(scale, static_cast<float>(weight::Q8Block::code(block, f % 32U))));
    }
}
template <class Stream>
__global__ void expand_kernel(const std::uint16_t* __restrict__ in, Stream* __restrict__ out, std::size_t total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t row = i / kWide, f = i % kHidden;
    out[i] = stream_value<Stream>(bf16_to_float(in[row * kHidden + f]));
}
// Same per-element arithmetic as inject_kernel, 8 elements (16 B) per thread, row = blockIdx.y (lever qwen_hc_inject_vec,
// bitwise: one fma + one BF16 rounding per element as before; 2560 % 8 == 0 so the 8 elements share one stream).
__global__ __launch_bounds__(256) void inject_vec_kernel(const std::uint16_t* __restrict__ hyper, const std::uint16_t* __restrict__ hidden,
    const float* __restrict__ weights, std::uint16_t* __restrict__ out) {
    const std::size_t row = blockIdx.y;
    const unsigned within = (blockIdx.x * 256U + threadIdx.x) * 8U, s = within / kHidden, f = within % kHidden;
    if (within >= kWide) return;
    const uint4 h = *reinterpret_cast<const uint4*>(hyper + row * kWide + within);
    const uint4 v = *reinterpret_cast<const uint4*>(hidden + row * kHidden + f);
    const float w = weights[row * kStreams + s];
    const unsigned hw[4] = {h.x, h.y, h.z, h.w}, vw[4] = {v.x, v.y, v.z, v.w};
    unsigned o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint16_t lo = float_to_bf16(__fmaf_rn(bf16_to_float(static_cast<std::uint16_t>(vw[k])), w, bf16_to_float(static_cast<std::uint16_t>(hw[k]))));
        const std::uint16_t hi = float_to_bf16(__fmaf_rn(bf16_to_float(static_cast<std::uint16_t>(vw[k] >> 16U)), w, bf16_to_float(static_cast<std::uint16_t>(hw[k] >> 16U))));
        o[k] = static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16U);
    }
    *reinterpret_cast<uint4*>(out + row * kWide + within) = make_uint4(o[0], o[1], o[2], o[3]);
}
template <class Stream>
__global__ void inject_kernel(const Stream* __restrict__ hyper, const std::uint16_t* __restrict__ hidden,
    const float* __restrict__ weights, Stream* __restrict__ out, std::size_t total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t row = i / kWide, within = i % kWide, s = within / kHidden, f = within % kHidden;
    out[i] = stream_value<Stream>(__fmaf_rn(bf16_to_float(hidden[row * kHidden + f]), weights[row * kStreams + s],
                                            activation_value(hyper[i])));
}
// The separate draft adapter consumes a BF16 tap. Its rounded copy never feeds the target HC streams.
__global__ void draft_tap_kernel(const float* __restrict__ input, std::uint16_t* __restrict__ output, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = float_to_bf16(input[i]);
}
__global__ void combine_kernel(const std::uint16_t* __restrict__ a, const std::uint16_t* __restrict__ b,
    std::uint16_t* __restrict__ out, std::size_t total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = float_to_bf16(__fadd_rn(bf16_to_float(a[i]), bf16_to_float(b[i])));
}
// Fused combine + inject (bit-identical to combine_kernel followed by inject_vec_kernel/inject_kernel):
// eliminates the intermediate BF16 combined buffer round-trip and one kernel launch per layer / draft step.
__global__ __launch_bounds__(256) void combine_inject_vec_kernel(const std::uint16_t* __restrict__ hyper,
    const std::uint16_t* __restrict__ shared, const std::uint16_t* __restrict__ routed,
    const float* __restrict__ weights, std::uint16_t* __restrict__ out) {
    const std::size_t row = blockIdx.y;
    const unsigned within = (blockIdx.x * 256U + threadIdx.x) * 8U, s = within / kHidden, f = within % kHidden;
    if (within >= kWide) return;
    const uint4 h = *reinterpret_cast<const uint4*>(hyper + row * kWide + within);
    const uint4 sh = *reinterpret_cast<const uint4*>(shared + row * kHidden + f);
    const uint4 rt = *reinterpret_cast<const uint4*>(routed + row * kHidden + f);
    const float w = weights[row * kStreams + s];
    const unsigned hw[4] = {h.x, h.y, h.z, h.w}, sw[4] = {sh.x, sh.y, sh.z, sh.w}, rw[4] = {rt.x, rt.y, rt.z, rt.w};
    unsigned o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint16_t clo = float_to_bf16(__fadd_rn(bf16_to_float(static_cast<std::uint16_t>(sw[k])),
                                                          bf16_to_float(static_cast<std::uint16_t>(rw[k]))));
        const std::uint16_t chi = float_to_bf16(__fadd_rn(bf16_to_float(static_cast<std::uint16_t>(sw[k] >> 16U)),
                                                          bf16_to_float(static_cast<std::uint16_t>(rw[k] >> 16U))));
        const std::uint16_t lo = float_to_bf16(__fmaf_rn(bf16_to_float(clo), w, bf16_to_float(static_cast<std::uint16_t>(hw[k]))));
        const std::uint16_t hi = float_to_bf16(__fmaf_rn(bf16_to_float(chi), w, bf16_to_float(static_cast<std::uint16_t>(hw[k] >> 16U))));
        o[k] = static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16U);
    }
    *reinterpret_cast<uint4*>(out + row * kWide + within) = make_uint4(o[0], o[1], o[2], o[3]);
}
__global__ void combine_inject_kernel(const std::uint16_t* __restrict__ hyper, const std::uint16_t* __restrict__ shared,
    const std::uint16_t* __restrict__ routed, const float* __restrict__ weights, std::uint16_t* __restrict__ out,
    std::size_t total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t row = i / kWide, within = i % kWide, s = within / kHidden, f = within % kHidden;
    const std::uint16_t c = float_to_bf16(__fadd_rn(bf16_to_float(shared[row * kHidden + f]),
                                                    bf16_to_float(routed[row * kHidden + f])));
    out[i] = float_to_bf16(__fmaf_rn(bf16_to_float(c), weights[row * kStreams + s], bf16_to_float(hyper[i])));
}
