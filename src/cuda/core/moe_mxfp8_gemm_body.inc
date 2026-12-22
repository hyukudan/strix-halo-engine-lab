// Grid: (ffn / 64, max_tiles). Each CTA computes 64 gate + 64 up outputs for <= 128 rows in one CSR tile
// (2 x 64-row subtiles sharing every weight load from GDDR7 and registers),
// fuses SwiGLU and quantizes the 64 outputs directly to E4M3 + UE8M0 for the down projection.
__global__ __launch_bounds__(kThreads, 2) void gate_up_kernel(
    const std::uint8_t* __restrict__ gate_codes, const std::uint8_t* __restrict__ gate_scales,
    const std::uint8_t* __restrict__ up_codes, const std::uint8_t* __restrict__ up_scales,
    const std::uint8_t* __restrict__ act_codes, const std::uint8_t* __restrict__ act_scales,
    std::uint8_t* __restrict__ down_codes, std::uint8_t* __restrict__ down_scales,
    Csr csr) {
    if ((csr.summary[0] & ~projection_nonfinite) || blockIdx.y >= *csr.tile_count) return;
    const unsigned tile = blockIdx.y;
    const unsigned begin = csr.tile_begins[tile];
    const unsigned count = csr.tile_begins[tile + 1U] - begin;
    const unsigned expert = csr.tile_experts[tile];
    const unsigned out0 = blockIdx.x * 64U;
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned wg = warp >> 1U;  // 0..3 row warp (16 rows per subtile)
    const unsigned wc = warp & 1U;   // 0..1 col warp (32 gate + 32 up outputs)
    const unsigned row_base0 = wg * 16U;
    const unsigned row_base1 = kBMSub + wg * 16U;
    const unsigned live_n0 = count > row_base0 ? min(2U, (count - row_base0 + 7U) / 8U) : 0U;
    const unsigned live_n1 = count > row_base1 ? min(2U, (count - row_base1 + 7U) / 8U) : 0U;
    const bool has_sub1 = count > kBMSub;

    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    constexpr unsigned kCodeChunks = (8U * kStageRows + kThreads - 1U) / kThreads;  // 8
    constexpr unsigned kScaleChunks = (kStageRows + kThreads - 1U) / kThreads;      // 1
    constexpr std::size_t kScaleRow = hidden / kBlock;
    constexpr std::size_t kExpMatBytes = static_cast<std::size_t>(ffn) * hidden;
    constexpr std::size_t kExpScaleBytes = static_cast<std::size_t>(ffn) * kScaleRow;
    const std::uint8_t* eg_c = gate_codes + static_cast<std::size_t>(expert) * kExpMatBytes;
    const std::uint8_t* eg_s = gate_scales + static_cast<std::size_t>(expert) * kExpScaleBytes;
    const std::uint8_t* eu_c = up_codes + static_cast<std::size_t>(expert) * kExpMatBytes;
    const std::uint8_t* eu_s = up_scales + static_cast<std::size_t>(expert) * kExpScaleBytes;

    const std::uint8_t* code_src[kCodeChunks];
    std::uint32_t code_dst[kCodeChunks];
    unsigned code_issue_mask = 0U, code_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kCodeChunks; ++j) {
        const unsigned c = thread + kThreads * j, r = c >> 3U, part = c & 7U;
        const bool ci = c < 8U * kStageRows;
        bool co = ci;
        code_src[j] = eg_c;
        code_dst[j] = base + r * kRowBytes + 16U * part;
        if (!ci) continue;
        bool keep = true;
        if (r < kBN) {
            const unsigned cgrp = r >> 6U;
            const unsigned sub = r & 63U;
            const bool is_up = sub >= 32U;
            const unsigned o = out0 + cgrp * 32U + (is_up ? sub - 32U : sub);
            code_src[j] = (is_up ? eu_c : eg_c) + static_cast<std::size_t>(o) * hidden + 16U * part;
        } else {
            const unsigned ar = r - kBN;
            co = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const unsigned orig_r = csr.rows[begin + (co ? ar : 0U)];
            code_src[j] = act_codes + static_cast<std::size_t>(orig_r) * hidden + 16U * part;
        }
        if (keep) code_issue_mask |= (1U << j);
        if (co) code_ok_mask |= (1U << j);
    }
    const std::uint8_t* scale_src[kScaleChunks];
    std::uint32_t scale_dst[kScaleChunks];
    unsigned scale_issue_mask = 0U, scale_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kScaleChunks; ++j) {
        const unsigned r = thread + kThreads * j;
        const bool si = r < kStageRows;
        bool so = si, keep = si;
        scale_src[j] = eg_s;
        scale_dst[j] = base + r * kRowBytes + kScaleOffset;
        if (!si) continue;
        if (r < kBN) {
            const unsigned cgrp = r >> 6U;
            const unsigned sub = r & 63U;
            const bool is_up = sub >= 32U;
            const unsigned o = out0 + cgrp * 32U + (is_up ? sub - 32U : sub);
            scale_src[j] = (is_up ? eu_s : eg_s) + static_cast<std::size_t>(o) * kScaleRow;
        } else {
            const unsigned ar = r - kBN;
            so = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const unsigned orig_r = csr.rows[begin + (so ? ar : 0U)];
            scale_src[j] = act_scales + static_cast<std::size_t>(orig_r) * kScaleRow;
        }
        if (keep) scale_issue_mask |= (1U << j);
        if (so) scale_ok_mask |= (1U << j);
    }
    const auto load = [&](unsigned stage, unsigned slot) {
        const unsigned offset = slot * kStageBytes;
#pragma unroll
        for (unsigned j = 0; j < kCodeChunks; ++j)
            if (code_issue_mask & (1U << j)) cp_async16_zfill(code_dst[j] + offset, code_src[j] + static_cast<std::size_t>(kBK) * stage, (code_ok_mask & (1U << j)) != 0U);
#pragma unroll
        for (unsigned j = 0; j < kScaleChunks; ++j)
            if (scale_issue_mask & (1U << j)) cp_async4_zfill(scale_dst[j] + offset, scale_src[j] + static_cast<std::size_t>(kBlocksPerStage) * stage, (scale_ok_mask & (1U << j)) != 0U);
    };

    const unsigned g = lane >> 2U, t = lane & 3U;
    unsigned a_off[4], sa_off[4], b_off[2][2], sb_off[2][2];
#pragma unroll
    for (unsigned mt = 0; mt < 4U; ++mt) {
        const unsigned wr = wc * 64U + mt * 16U + g;
        a_off[mt] = wr * kRowBytes + 4U * t;
        sa_off[mt] = (wc * 64U + mt * 16U + g + 8U * (lane & 1U)) * kRowBytes + kScaleOffset;
    }
#pragma unroll
    for (unsigned ms = 0; ms < 2U; ++ms) {
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            const unsigned br = kBN + ms * kBMSub + wg * 16U + 8U * nt + g;
            b_off[ms][nt] = br * kRowBytes + 4U * t;
            sb_off[ms][nt] = br * kRowBytes + kScaleOffset;
        }
    }

    constexpr unsigned kNumStages = hidden / kBK;
    float acc0[4][2][4]{}, acc1[4][2][4]{};
    load(0U, 0U);
    cp_async_commit();
    for (unsigned s = 0; s < kNumStages; ++s) {
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1U < kNumStages) { load(s + 1U, (s + 1U) & 1U); cp_async_commit(); }
        if (live_n0 == 0U && live_n1 == 0U) continue;
        const std::uint8_t* st = smem + (s & 1U) * kStageBytes;
        unsigned sa_w[4], sb_w0[2], sb_w1[2];
#pragma unroll
        for (unsigned mt = 0; mt < 4U; ++mt) sa_w[mt] = *reinterpret_cast<const unsigned*>(st + sa_off[mt]);
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt < live_n0) sb_w0[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[0][nt]);
            if (nt < live_n1) sb_w1[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[1][nt]);
        }
#pragma unroll
        for (unsigned kb = 0; kb < kBlocksPerStage; ++kb) {
            unsigned af[4][4];
#pragma unroll
            for (unsigned mt = 0; mt < 4U; ++mt) {
                const std::uint8_t* p = st + a_off[mt] + 32U * kb;
                af[mt][0] = *reinterpret_cast<const unsigned*>(p);
                af[mt][1] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes);
                af[mt][2] = *reinterpret_cast<const unsigned*>(p + 16U);
                af[mt][3] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes + 16U);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 2U; ++nt) {
                if (nt < live_n0) {
                    const std::uint8_t* p = st + b_off[0][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w0[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc0[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
                if (has_sub1 && nt < live_n1) {
                    const std::uint8_t* p = st + b_off[1][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w1[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc1[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();  // reuse smem for coalesced uint4 down_codes staging

    std::uint8_t* sc_out = smem;  // [128][64] bytes
    const auto stage_sub = [&](const float (&acc)[4][2][4], unsigned rbase, unsigned live_n) {
        if (live_n == 0U) return;
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt >= live_n) continue;
#pragma unroll
            for (unsigned z = 0; z < 2U; ++z) {
                const unsigned local_r = rbase + 8U * nt + 2U * t + z;
                float vals[2][2];
                float amax = 0.0F;
#pragma unroll
                for (unsigned mt = 0; mt < 2U; ++mt) {
#pragma unroll
                    for (unsigned h = 0; h < 2U; ++h) {
                        const unsigned j = z + 2U * h;
                        const float gv = acc[mt][nt][j];
                        const float uv = acc[mt + 2U][nt][j];
                        const float v = (gv / (1.0F + __expf(-gv))) * uv;
                        vals[mt][h] = v;
                        amax = fmaxf(amax, fabsf(v));
                    }
                }
#pragma unroll
                for (int delta = 4; delta <= 16; delta <<= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
                if (local_r >= count) continue;
                const std::uint8_t e = ue8m0_from_amax(amax);
                const float inv = ue8m0_inv(e);
                std::uint8_t* sr = sc_out + local_r * 64U + wc * 32U;
#pragma unroll
                for (unsigned mt = 0; mt < 2U; ++mt) {
#pragma unroll
                    for (unsigned h = 0; h < 2U; ++h) {
                        sr[mt * 16U + h * 8U + g] = e4m3_rn_satfinite(vals[mt][h] * inv);
                    }
                }
                if (g == 0U) {
                    const std::size_t sidx = static_cast<std::size_t>(begin + local_r);
                    down_scales[sidx * (ffn / kBlock) + (out0 + wc * 32U) / kBlock] = e;
                }
            }
        }
    };
    stage_sub(acc0, row_base0, live_n0);
    if (has_sub1) stage_sub(acc1, row_base1, live_n1);
    __syncthreads();
    // 4 uint4 (64B) per row -> 2 rows per iteration with 256 threads
    for (unsigned idx = thread; idx < count * 4U; idx += kThreads) {
        const unsigned lr = idx >> 2U, p = idx & 3U;
        const std::size_t sidx = static_cast<std::size_t>(begin + lr);
        *reinterpret_cast<uint4*>(down_codes + sidx * ffn + out0 + p * 16U) =
            *reinterpret_cast<const uint4*>(sc_out + lr * 64U + p * 16U);
    }
}

// Grid: (hidden / 128, max_tiles). Computes 128 hidden outputs for <= 128 rows in one CSR tile
// (2 x 64-row subtiles sharing every weight load!) and uses non-returning red.relaxed.gpu.global.add.f32.
__global__ __launch_bounds__(kThreads, 2) void down_kernel(
    const std::uint8_t* __restrict__ w_codes, const std::uint8_t* __restrict__ w_scales,
    const std::uint8_t* __restrict__ act_codes, const std::uint8_t* __restrict__ act_scales,
    Rows v) {
    const Csr& csr = v.csr;
    if ((csr.summary[0] & ~projection_nonfinite) || blockIdx.y >= *csr.tile_count) return;
    const unsigned tile = blockIdx.y;
    const unsigned begin = csr.tile_begins[tile];
    const unsigned count = csr.tile_begins[tile + 1U] - begin;
    const unsigned expert = csr.tile_experts[tile];
    const unsigned out0 = blockIdx.x * kBN;
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned wg = warp >> 1U;
    const unsigned wc = warp & 1U;
    const unsigned row_base0 = wg * 16U;
    const unsigned row_base1 = kBMSub + wg * 16U;
    const unsigned live_n0 = count > row_base0 ? min(2U, (count - row_base0 + 7U) / 8U) : 0U;
    const unsigned live_n1 = count > row_base1 ? min(2U, (count - row_base1 + 7U) / 8U) : 0U;
    const bool has_sub1 = count > kBMSub;

    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    constexpr unsigned kCodeChunks = (8U * kStageRows + kThreads - 1U) / kThreads;
    constexpr unsigned kScaleChunks = (kStageRows + kThreads - 1U) / kThreads;
    constexpr std::size_t kScaleRow = ffn / kBlock;
    const std::uint8_t* ew_c = w_codes + static_cast<std::size_t>(expert) * hidden * ffn;
    const std::uint8_t* ew_s = w_scales + static_cast<std::size_t>(expert) * hidden * kScaleRow;

    const std::uint8_t* code_src[kCodeChunks];
    std::uint32_t code_dst[kCodeChunks];
    unsigned code_issue_mask = 0U, code_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kCodeChunks; ++j) {
        const unsigned c = thread + kThreads * j, r = c >> 3U, part = c & 7U;
        const bool ci = c < 8U * kStageRows;
        bool co = ci, keep = ci;
        code_src[j] = ew_c;
        code_dst[j] = base + r * kRowBytes + 16U * part;
        if (!ci) continue;
        if (r < kBN) {
            code_src[j] = ew_c + static_cast<std::size_t>(out0 + r) * ffn + 16U * part;
        } else {
            const unsigned ar = r - kBN;
            co = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const std::size_t arow = static_cast<std::size_t>(begin + (co ? ar : 0U));
            code_src[j] = act_codes + arow * ffn + 16U * part;
        }
        if (keep) code_issue_mask |= (1U << j);
        if (co) code_ok_mask |= (1U << j);
    }
    const std::uint8_t* scale_src[kScaleChunks];
    std::uint32_t scale_dst[kScaleChunks];
    unsigned scale_issue_mask = 0U, scale_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kScaleChunks; ++j) {
        const unsigned r = thread + kThreads * j;
        const bool si = r < kStageRows;
        bool so = si, keep = si;
        scale_src[j] = ew_s;
        scale_dst[j] = base + r * kRowBytes + kScaleOffset;
        if (!si) continue;
        if (r < kBN) {
            scale_src[j] = ew_s + static_cast<std::size_t>(out0 + r) * kScaleRow;
        } else {
            const unsigned ar = r - kBN;
            so = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const std::size_t arow = static_cast<std::size_t>(begin + (so ? ar : 0U));
            scale_src[j] = act_scales + arow * kScaleRow;
        }
        if (keep) scale_issue_mask |= (1U << j);
        if (so) scale_ok_mask |= (1U << j);
    }
    const auto load = [&](unsigned stage, unsigned slot) {
        const unsigned offset = slot * kStageBytes;
#pragma unroll
        for (unsigned j = 0; j < kCodeChunks; ++j)
            if (code_issue_mask & (1U << j)) cp_async16_zfill(code_dst[j] + offset, code_src[j] + static_cast<std::size_t>(kBK) * stage, (code_ok_mask & (1U << j)) != 0U);
#pragma unroll
        for (unsigned j = 0; j < kScaleChunks; ++j)
            if (scale_issue_mask & (1U << j)) cp_async4_zfill(scale_dst[j] + offset, scale_src[j] + static_cast<std::size_t>(kBlocksPerStage) * stage, (scale_ok_mask & (1U << j)) != 0U);
    };

    const unsigned g = lane >> 2U, t = lane & 3U;
    unsigned a_off[4], sa_off[4], b_off[2][2], sb_off[2][2];
#pragma unroll
    for (unsigned mt = 0; mt < 4U; ++mt) {
        const unsigned wr = wc * 64U + mt * 16U + g;
        a_off[mt] = wr * kRowBytes + 4U * t;
        sa_off[mt] = (wc * 64U + mt * 16U + g + 8U * (lane & 1U)) * kRowBytes + kScaleOffset;
    }
#pragma unroll
    for (unsigned ms = 0; ms < 2U; ++ms) {
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            const unsigned br = kBN + ms * kBMSub + wg * 16U + 8U * nt + g;
            b_off[ms][nt] = br * kRowBytes + 4U * t;
            sb_off[ms][nt] = br * kRowBytes + kScaleOffset;
        }
    }

    constexpr unsigned kNumStages = ffn / kBK;
    float acc0[4][2][4]{}, acc1[4][2][4]{};
    load(0U, 0U);
    cp_async_commit();
    for (unsigned s = 0; s < kNumStages; ++s) {
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1U < kNumStages) { load(s + 1U, (s + 1U) & 1U); cp_async_commit(); }
        if (live_n0 == 0U && live_n1 == 0U) continue;
        const std::uint8_t* st = smem + (s & 1U) * kStageBytes;
        unsigned sa_w[4], sb_w0[2], sb_w1[2];
#pragma unroll
        for (unsigned mt = 0; mt < 4U; ++mt) sa_w[mt] = *reinterpret_cast<const unsigned*>(st + sa_off[mt]);
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt < live_n0) sb_w0[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[0][nt]);
            if (nt < live_n1) sb_w1[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[1][nt]);
        }
#pragma unroll
        for (unsigned kb = 0; kb < kBlocksPerStage; ++kb) {
            unsigned af[4][4];
#pragma unroll
            for (unsigned mt = 0; mt < 4U; ++mt) {
                const std::uint8_t* p = st + a_off[mt] + 32U * kb;
                af[mt][0] = *reinterpret_cast<const unsigned*>(p);
                af[mt][1] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes);
                af[mt][2] = *reinterpret_cast<const unsigned*>(p + 16U);
                af[mt][3] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes + 16U);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 2U; ++nt) {
                if (nt < live_n0) {
                    const std::uint8_t* p = st + b_off[0][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w0[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc0[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
                if (has_sub1 && nt < live_n1) {
                    const std::uint8_t* p = st + b_off[1][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w1[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc1[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
            }
        }
    }
    cp_async_wait<0>();

    const unsigned col0 = out0 + wc * 64U;
    const auto store_sub = [&](const float (&acc)[4][2][4], unsigned rbase, unsigned live_n) {
        if (live_n == 0U) return;
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt >= live_n) continue;
#pragma unroll
            for (unsigned z = 0; z < 4U; ++z) {
                const unsigned local_r = rbase + 8U * nt + 2U * t + (z & 1U);
                if (local_r >= count) continue;
                const unsigned orig_r = csr.rows[begin + local_r];
                const unsigned slot = csr.slots[begin + local_r];
                const float rw = at(v.route_weights, orig_r)[slot];
                float* dst = at(v.accumulation, orig_r) + col0 + (z >> 1U) * 8U + g;
#pragma unroll
                for (unsigned mt = 0; mt < 4U; ++mt) {
                    red_add_f32(dst + mt * 16U, acc[mt][nt][z] * rw);
                }
            }
        }
    };
    store_sub(acc0, row_base0, live_n0);
    if (has_sub1) store_sub(acc1, row_base1, live_n1);
}
