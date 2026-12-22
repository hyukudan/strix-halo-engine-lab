// One warp per 32-element sub-block of Q4_K. Grid: (cdiv(total_blocks32, 8), 1), 256 threads.
__global__ __launch_bounds__(256) void transcode_q4k_kernel(
    const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_codes,
    std::uint8_t* __restrict__ dst_scales, std::uint64_t total_blocks32) {
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
    if (blk >= total_blocks32) return;
    const std::uint64_t super = blk >> 3U;
    const unsigned sub = static_cast<unsigned>(blk & 7U);
    const std::uint8_t* x = src + super * 144ULL;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(x[0]) | (static_cast<unsigned short>(x[1]) << 8U)));
    const float min = __half2float(__ushort_as_half(static_cast<unsigned short>(x[2]) | (static_cast<unsigned short>(x[3]) << 8U)));
    std::uint8_t sc, m;
    q4k_scale_min(static_cast<int>(sub), x + 4, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = min * static_cast<float>(m);
    const std::uint8_t qb = x[16U + 32U * (sub >> 1U) + lane];
    const float val = d1 * static_cast<float>((sub & 1U) ? (qb >> 4U) : (qb & 0x0FU)) - m1;
    float amax = fabsf(val);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
    const std::uint8_t e = ue8m0_from_amax(amax);
    const float inv = ue8m0_inv(e);
    dst_codes[blk * 32ULL + lane] = e4m3_rn_satfinite(val * inv);
    if (lane == 0U) dst_scales[blk] = e;
}

// One warp per 32-element block of Q5_1. Grid: (cdiv(total_blocks32, 8), 1), 256 threads.
__global__ __launch_bounds__(256) void transcode_q51_kernel(
    const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_codes,
    std::uint8_t* __restrict__ dst_scales, std::uint64_t total_blocks32) {
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
    if (blk >= total_blocks32) return;
    const std::uint8_t* x = src + blk * 24ULL;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(x[0]) | (static_cast<unsigned short>(x[1]) << 8U)));
    const float m = __half2float(__ushort_as_half(static_cast<unsigned short>(x[2]) | (static_cast<unsigned short>(x[3]) << 8U)));
    const std::uint32_t qh = *reinterpret_cast<const std::uint32_t*>(x + 4);
    const std::uint8_t* qs = x + 8;
    int q;
    if (lane < 16U) q = static_cast<int>((qs[lane] & 0x0FU) | (((qh >> lane) << 4U) & 0x10U));
    else {
        const unsigned j = lane - 16U;
        q = static_cast<int>((qs[j] >> 4U) | ((qh >> (j + 12U)) & 0x10U));
    }
    const float val = d * static_cast<float>(q) + m;
    float amax = fabsf(val);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
    const std::uint8_t e = ue8m0_from_amax(amax);
    const float inv = ue8m0_inv(e);
    dst_codes[blk * 32ULL + lane] = e4m3_rn_satfinite(val * inv);
    if (lane == 0U) dst_scales[blk] = e;
}

// Clear accumulation, validate routes, quantize BF16 input -> E4M3 + UE8M0. One CTA per row (256 threads = 8 warps).
// Vectorized float4 clear overlapped with route validation before a single barrier.
__global__ __launch_bounds__(256, 4) void prologue_kernel(
    Rows v, std::uint32_t clear_words, std::uint8_t* __restrict__ act_codes,
    std::uint8_t* __restrict__ act_scales) {
    const std::uint32_t row = blockIdx.x, t = threadIdx.x, lane = t & 31U, wave = t >> 5U;
    __shared__ unsigned route_bits, bad;
    if (t == 0U) { route_bits = 0U; bad = 0U; }
    float* clear = at(v.accumulation, row);
    if ((clear_words & 3U) == 0U && ((reinterpret_cast<std::uintptr_t>(clear) & 15U) == 0U)) {
        const std::uint32_t w4 = clear_words >> 2U;
        float4* c4 = reinterpret_cast<float4*>(clear);
        const float4 z = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (std::uint32_t i = t; i < w4; i += 256U) c4[i] = z;
    } else {
        for (std::uint32_t i = t; i < clear_words; i += 256U) clear[i] = 0.0F;
    }
    if (t < top_k && (at(v.routes, row)[t] >= experts || !finite(at(v.route_weights, row)[t])))
        atomicOr(&route_bits, invalid_route);
    __syncthreads();
    if (route_bits == 0U) {
        const std::uint16_t* input = at(v.input, row);
        std::uint8_t* dst_c = act_codes + static_cast<std::size_t>(row) * hidden;
        std::uint8_t* dst_s = act_scales + static_cast<std::size_t>(row) * (hidden / kBlock);
        for (std::uint32_t grp = wave; grp < hidden / kBlock; grp += 8U) {
            const std::uint32_t col = grp * kBlock + lane;
            float x = __uint_as_float(static_cast<unsigned>(input[col]) << 16U);
            if (!finite(x)) { atomicOr(&bad, nonfinite_activation); x = 0.0F; }
            float amax = fabsf(x);
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
            const std::uint8_t e = ue8m0_from_amax(amax);
            const float inv = ue8m0_inv(e);
            dst_c[col] = e4m3_rn_satfinite(x * inv);
            if (lane == 0U) dst_s[grp] = e;
        }
    }
    __syncthreads();
    if (t == 0U) *at(v.status, row) = route_bits | bad;
}

// Multi-CTA parallel CSR builder for moe_mxfp8 (eliminates the single-SM csr_kernel<128> bottleneck).
constexpr unsigned kCsrBlocks = 64U;

__global__ __launch_bounds__(256) void csr_count_kernel(
    Rows v, std::uint32_t rows, unsigned* __restrict__ block_counts, unsigned* __restrict__ fail_status) {
    __shared__ unsigned hist[experts];
    __shared__ unsigned fail_s, stat_s;
    const unsigned t = threadIdx.x;
    hist[t] = 0U;
    if (t == 0U) { fail_s = 0U; stat_s = 0U; }
    __syncthreads();
    const unsigned count = rows * top_k;
    const unsigned per_blk = (count + gridDim.x - 1U) / gridDim.x;
    const unsigned a0 = blockIdx.x * per_blk;
    const unsigned a1 = min(count, a0 + per_blk);
    for (unsigned a = a0 + t; a < a1; a += 256U) {
        const unsigned r = a / top_k, s = a % top_k;
        const unsigned e = at(v.routes, r)[s];
        if (e >= experts || !finite(at(v.route_weights, r)[s])) atomicOr(&fail_s, invalid_route);
        else atomicAdd(&hist[e], 1U);
    }
    const unsigned r_per = (rows + gridDim.x - 1U) / gridDim.x;
    const unsigned r0 = blockIdx.x * r_per;
    const unsigned r1 = min(rows, r0 + r_per);
    for (unsigned r = r0 + t; r < r1; r += 256U) {
        const unsigned st = *at(v.status, r);
        if (st) atomicOr(&stat_s, st);
    }
    __syncthreads();
    block_counts[static_cast<std::size_t>(blockIdx.x) * experts + t] = hist[t];
    if (t == 0U && (fail_s || stat_s)) {
        if (fail_s) atomicOr(&fail_status[0], fail_s);
        if (stat_s) atomicOr(&fail_status[1], stat_s);
    }
}

__global__ __launch_bounds__(256) void csr_scan_kernel(
    Rows v, std::uint32_t rows, unsigned num_blocks,
    const unsigned* __restrict__ block_counts, unsigned* __restrict__ block_offsets,
    unsigned* __restrict__ fail_status) {
    if constexpr (experts == 256U) {
    const unsigned e = threadIdx.x, lane = e & 31U, warp = e >> 5U;
    const Csr& csr = v.csr;
    const unsigned count = rows * top_k;
    unsigned sum = 0U;
    for (unsigned b = 0; b < num_blocks; ++b) {
        const std::size_t idx = static_cast<std::size_t>(b) * experts + e;
        block_offsets[idx] = sum;
        sum += block_counts[idx];
    }
    const unsigned nt = (sum + kBM - 1U) / kBM;
    // Warp-inclusive scan of (sum, nt)
    unsigned w_sum = sum, w_nt = nt;
#pragma unroll
    for (unsigned d = 1; d < 32U; d <<= 1U) {
        const unsigned s_up = __shfl_up_sync(0xFFFFFFFFU, w_sum, d);
        const unsigned t_up = __shfl_up_sync(0xFFFFFFFFU, w_nt, d);
        if (lane >= d) { w_sum += s_up; w_nt += t_up; }
    }
    __shared__ unsigned ws_arr[8], wt_arr[8];
    if (lane == 31U) { ws_arr[warp] = w_sum; wt_arr[warp] = w_nt; }
    __syncthreads();
    if (warp == 0U) {
        unsigned bs = lane < 8U ? ws_arr[lane] : 0U;
        unsigned bt = lane < 8U ? wt_arr[lane] : 0U;
#pragma unroll
        for (unsigned d = 1; d < 8U; d <<= 1U) {
            const unsigned s_up = __shfl_up_sync(0xFFFFFFFFU, bs, d);
            const unsigned t_up = __shfl_up_sync(0xFFFFFFFFU, bt, d);
            if (lane >= d) { bs += s_up; bt += t_up; }
        }
        if (lane < 8U) { ws_arr[lane] = bs; wt_arr[lane] = bt; }
    }
    __syncthreads();
    const unsigned prev_ws = warp > 0U ? ws_arr[warp - 1U] : 0U;
    const unsigned prev_wt = warp > 0U ? wt_arr[warp - 1U] : 0U;
    const unsigned off = prev_ws + w_sum - sum;
    const unsigned tbase = prev_wt + w_nt - nt;
    const unsigned total_tiles = wt_arr[7];
    csr.offsets[e] = off;
    if (e == 0U) {
        const unsigned fail = fail_status[0];
        const unsigned stat = fail_status[1];
        csr.offsets[experts] = count;
        csr.summary[0] = fail | stat;
        csr.summary[3] = count;
        csr.summary[6] = rows;
        csr.summary[7] = 1U;
        *csr.tile_count = fail ? 0U : total_tiles;
        csr.tile_begins[total_tiles] = count;
        fail_status[0] = 0U;
        fail_status[1] = 0U;
    }
    for (unsigned b = 0; b < num_blocks; ++b) {
        block_offsets[static_cast<std::size_t>(b) * experts + e] += off;
    }
    for (unsigned j = 0; j < nt; ++j) {
        csr.tile_experts[tbase + j] = e;
        csr.tile_begins[tbase + j] = off + j * kBM;
    }
    }
}

__global__ __launch_bounds__(256) void csr_scatter_kernel(
    Rows v, std::uint32_t rows, const unsigned* __restrict__ block_offsets) {
    if (v.csr.summary[0] & invalid_route) return;
    __shared__ unsigned pos[experts];
    const unsigned t = threadIdx.x, lane = t & 31U;
    pos[t] = block_offsets[static_cast<std::size_t>(blockIdx.x) * experts + t];
    __syncthreads();
    const unsigned count = rows * top_k;
    const unsigned per_blk = (count + gridDim.x - 1U) / gridDim.x;
    const unsigned a0 = blockIdx.x * per_blk;
    const unsigned a1 = min(count, a0 + per_blk);
    const unsigned aligned_end = a0 + ((a1 - a0 + 31U) & ~31U);
    for (unsigned step = a0; step < aligned_end; step += 256U) {
        const unsigned a = step + t;
        const bool valid = a < a1;
        const unsigned e = valid ? at(v.routes, a / top_k)[a % top_k] : 0xFFFFFFFFU;
        const unsigned vm = __ballot_sync(0xFFFFFFFFU, valid);
        const unsigned peers = __match_any_sync(0xFFFFFFFFU, e) & vm;
        const unsigned below = peers & ((1U << lane) - 1U);
        unsigned base_p = 0U;
        if (valid && below == 0U) base_p = atomicAdd(&pos[e], static_cast<unsigned>(__popc(peers)));
        if (valid) {
            const unsigned leader = __ffs(peers) - 1U;
            const unsigned slot_p = __shfl_sync(0xFFFFFFFFU, base_p, static_cast<int>(leader)) + static_cast<unsigned>(__popc(below));
            v.csr.rows[slot_p] = a / top_k;
            v.csr.slots[slot_p] = a % top_k;
        }
    }
}
