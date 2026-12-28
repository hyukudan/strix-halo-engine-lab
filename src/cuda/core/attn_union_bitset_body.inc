__global__ __launch_bounds__(256) void union_r8_bitset_kernel(
    std::uint32_t rows, std::uint64_t first_position, std::uint32_t num_blocks,
    const std::uint32_t* __restrict__ selected,
    std::uint32_t* __restrict__ tok_out, std::uint8_t* __restrict__ mask_out, std::uint32_t* __restrict__ count_out) {
    extern __shared__ __align__(16) std::uint8_t bmask[];
    __shared__ unsigned wsum[8];
    __shared__ unsigned out_base;
    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5U, tile = blockIdx.x;
    const unsigned row0 = tile * kRows8;
    const unsigned nr = row0 < rows ? min(kRows8, rows - row0) : 0U;
    if (nr == 0U) { if (tid == 0U) count_out[tile] = 0U; return; }
    const unsigned words = (num_blocks + 3U) >> 2U;
    auto* bm32 = reinterpret_cast<unsigned*>(bmask);
    for (unsigned i = tid; i < words; i += 256U) bm32[i] = 0U;
    if (tid == 0U) out_base = 0U;
    __syncthreads();
    // Populate block membership bitmask (1 byte per 4-token block, bit r = row r selected this block).
    for (unsigned r = 0; r < nr; ++r) {
        const std::uint64_t pos = first_position + row0 + r;
        const unsigned groups = static_cast<unsigned>((pos + 1ULL) / kRatio);
        const unsigned kept = min(groups, kTopK);
        const std::uint32_t* sel = selected + static_cast<std::size_t>(row0 + r) * kMaxSelected;
        for (unsigned slot = tid; slot < kept; slot += 256U) {
            const unsigned b = sel[slot * kRatio] >> 2U;
            if (b < num_blocks) atomicOr(&bm32[b >> 2U], (1U << r) << ((b & 3U) * 8U));
        }
    }
    __syncthreads();
    std::uint32_t* const tok = tok_out + std::size_t{tile} * kUnionCap8;
    std::uint8_t* const mask = mask_out + std::size_t{tile} * kUnionCap8;
    const std::uint64_t first_pos = first_position + row0;
    const std::uint64_t last_pos = first_position + row0 + nr - 1U;
    const unsigned tail_g0 = static_cast<unsigned>((first_pos + 1ULL) / kRatio);
    const unsigned scan_blocks = min(num_blocks, tail_g0);
    // Stream blocks [0, scan_blocks) in strictly ascending order with warp ballots + 4-token coalesced emit.
    for (unsigned b0 = 0U; b0 < scan_blocks; b0 += 256U) {
        const unsigned b = b0 + tid;
        const std::uint8_t m = b < scan_blocks ? bmask[b] : 0U;
        const unsigned bm = __ballot_sync(kFull, m != 0U);
        if (lane == 31U) wsum[warp] = static_cast<unsigned>(__popc(bm));
        __syncthreads();
        const unsigned base = out_base;
        unsigned woff = 0U, wtot = 0U;
#pragma unroll
        for (unsigned w = 0; w < 8U; ++w) {
            if (w < warp) woff += wsum[w];
            wtot += wsum[w];
        }
        if (m != 0U) {
            const unsigned idx = base + (woff + static_cast<unsigned>(__popc(bm & ((1U << lane) - 1U)))) * kRatio;
            const unsigned t0 = b * kRatio;
            *reinterpret_cast<uint4*>(tok + idx) = make_uint4(t0, t0 + 1U, t0 + 2U, t0 + 3U);
            const unsigned m4 = static_cast<unsigned>(m) * 0x01010101U;
            *reinterpret_cast<unsigned*>(mask + idx) = m4;
        }
        __syncthreads();
        if (tid == 0U) out_base = base + wtot * kRatio;
        __syncthreads();
    }
    // Emit trailing tokens in [tail_g0 * 4, last_pos] (at most 11 tokens!) with exact mask.
    if (tid == 0U) {
        unsigned pos_out = out_base;
        const std::uint64_t t_start = static_cast<std::uint64_t>(tail_g0) * kRatio;
        for (std::uint64_t tk = t_start; tk <= last_pos; ++tk) {
            const unsigned blk = static_cast<unsigned>(tk >> 2U);
            unsigned m = blk < num_blocks ? static_cast<unsigned>(bmask[blk]) : 0U;
            for (unsigned r = 0; r < nr; ++r) {
                const std::uint64_t pr = first_position + row0 + r;
                const std::uint64_t gr4 = ((pr + 1ULL) / kRatio) * kRatio;
                if (tk >= gr4 && tk <= pr) m |= (1U << r);
            }
            if (m != 0U) {
                tok[pos_out] = static_cast<std::uint32_t>(tk);
                mask[pos_out] = static_cast<std::uint8_t>(m);
                ++pos_out;
            }
        }
        count_out[tile] = pos_out;
    }
}
