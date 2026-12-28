// Register-staged wide low-rank hyper-connection output.

// [O] with the whole 80-word weight chain of a thread loaded into registers before any compute (all loads in flight at
// once), FB features x 4 streams per block. The chain per (row, feature, stream) is unchanged.
template <unsigned R, unsigned RG, unsigned FB, bool Compact = false>
__global__ __launch_bounds__(FB * 4U) void hc_output_rows_reg_kernel(const float* __restrict__ normalized,
    const std::uint32_t* __restrict__ up_codes, const float* __restrict__ up_scales, std::uint16_t* __restrict__ output,
    am::Tables t, const std::uint16_t* __restrict__ xin = nullptr, const float* __restrict__ xnorm = nullptr) {
    __shared__ float lows[kRank][RG];
    const unsigned r0 = blockIdx.y * RG;
    const unsigned s = threadIdx.x % 4U, f = blockIdx.x * FB + threadIdx.x / 4U;
    const float wn = Compact ? xnorm[s * kHidden + f] : 0.0F;
    std::uint32_t words[kRank / 4U];
    float scales[kRank / 32U];
#pragma unroll
    for (unsigned q = 0; q < kRank / 4U; ++q) words[q] = up_codes[(static_cast<std::size_t>(q) * kStreams + s) * kHidden + f];
#pragma unroll
    for (unsigned q = 0; q < kRank / 32U; ++q) scales[q] = up_scales[(static_cast<std::size_t>(q) * kStreams + s) * kHidden + f];
    for (unsigned i = threadIdx.x; i < kRank * RG; i += FB * 4U)
        lows[i / RG][i % RG] =
            r0 + i % RG < R ? normalized[static_cast<std::size_t>(r0 + i % RG) * kNormalizedPitch + kWide + i / RG] : 0.0F;
    __syncthreads();
    float g[RG];
#pragma unroll
    for (unsigned r = 0; r < RG; ++r) g[r] = 0.0F;
#pragma unroll
    for (unsigned q = 0; q < kRank / 4U; ++q) {
        const float scale = scales[q / 8U];
        const std::uint32_t word = words[q];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const float c = __fmul_rn(scale, static_cast<float>(static_cast<signed char>((word >> (8U * j)) & 255U)));
#pragma unroll
            for (unsigned r = 0; r < RG; ++r) g[r] = __fmaf_rn(lows[4U * q + j][r], c, g[r]);
        }
    }
    const unsigned base = (threadIdx.x % 32U) & ~3U;
#pragma unroll
    for (unsigned rr = 0; rr < RG; ++rr) {
        if (r0 + rr >= R) break;
        const unsigned r = r0 + rr;
        const float term = amd_sigmoid(t, g[rr]);
        float n;
        if constexpr (Compact)
            n = norm_value(xin[static_cast<std::size_t>(r) * kWide + s * kHidden + f],
                           normalized[static_cast<std::size_t>(r) * kNormalizedPitch + s], wn);
        else
            n = normalized[static_cast<std::size_t>(r) * kNormalizedPitch + s * kHidden + f];
        float sig[4], nv[4];
#pragma unroll
        for (unsigned k = 0; k < 4U; ++k) {
            sig[k] = __shfl_sync(0xffffffffU, term, base + k);
            nv[k] = __shfl_sync(0xffffffffU, n, base + k);
        }
        if (s == 0U) {
            float mixed = 0.0F;
#pragma unroll
            for (unsigned k = 0; k < 4U; ++k) mixed = __fmaf_rn(nv[k], sig[k], mixed);
            output[static_cast<std::size_t>(r) * kHidden + f] = float_to_bf16(__fmul_rn(mixed, 0.25F));
        }
    }
}
