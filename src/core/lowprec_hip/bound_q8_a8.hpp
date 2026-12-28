#pragma once

// Included in the row-projection adapter after its Q8_0 operand and site traits.
// Keep the interleaved weight scales, slot layout and FP32 reduction order.

// 16/32/64 rows. A wave owns TM x TN 16x16 tiles (rows x outputs); the 4 waves of a block
// share the row tiles and consecutive blocks share the output tiles. Per Q8_0 block pair
// (68 bytes, dword aligned) each lane loads 17 dwords of its output row; the even block's
// codes are realigned by two bytes, the odd block's are aligned. Per block: two
// v_wmma_i32_16x16x16_iu8 (K = 16 + 16) on a zero accumulator, then the chain step per D
// element. Layouts (wave32): A lane i%16 = row i, B lane i%16 = output i, D element e of
// lane l = (row 2e + l/16, output l%16); the upper half wave repeats A/B.
using dense_a8_v4i = ::strix::core::iu8_wmma::Fragment;
using dense_a8_v8i = ::strix::core::iu8_wmma::Accumulator;
template <class Site, unsigned TM, unsigned TN>
__global__ __launch_bounds__(128) void project_rows_dense_a8_wmma_kernel(Site site, const std::int8_t* codes, const float* deltas) {
#pragma clang fp contract(off)
    constexpr unsigned Rows = Site::rows;
    // Partial tile (2..15 rows, TM = 1): the tile's unused A rows repeat the last real row and are never stored,
    // so a real row's products, chain and bits are those of the full tile.
    constexpr bool Partial = Rows < 16U;
    static_assert((Partial ? Rows >= 2U && TM == 1U : Rows % (16U * TM) == 0U) && Rows <= kDenseA8WideRows);
    constexpr std::uint32_t pitch = dense_a8_pitch<Rows>();
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U, i = lane & 15U, h = lane >> 4U;
    constexpr std::uint32_t row_tiles = Partial ? 1U : Rows / (16U * TM);
    const std::uint32_t width = site.width, outputs = site.outputs, pairs = width / 64U;
    const std::uint32_t m0 = blockIdx.x % row_tiles * 16U * TM, n0 = (blockIdx.x / row_tiles * 4U + wave) * 16U * TN;
    if (n0 >= outputs) return;
    const unsigned char* w[TN];
#pragma unroll
    for (unsigned t = 0; t < TN; ++t) {
        unsigned m; std::uint32_t row;
        w[t] = segment_row(site.segments, min(n0 + 16U * t + i, outputs - 1U), width, m, row);
    }
    // A lane i carries row 8 (i % 2) + i / 2 of its tile, so D element e of lane l (A row 2e + l/16)
    // is row 8 h + e: a lane's eight epilogue rows (and their deltas) are consecutive.
    const std::int8_t* a[TM];
#pragma unroll
    for (unsigned t = 0; t < TM; ++t) {
        const std::uint32_t row = m0 + 16U * t + 8U * (i & 1U) + (i >> 1U);
        a[t] = codes + static_cast<std::uint64_t>(Partial ? min(row, Rows - 1U) : row) * width;
    }
    // A partial tile of at most 8 rows sits in an 8-row-pitch slot: the upper half wave's rows are never stored, so
    // it reads the real rows' deltas instead of the next block's (in bounds at the slot's last block).
    const std::uint32_t erow = Partial && Rows <= 8U ? m0 : m0 + 8U * h;
    float acc[TM][TN][8];
#pragma unroll
    for (unsigned t = 0; t < TM; ++t)
#pragma unroll
        for (unsigned u = 0; u < TN; ++u)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[t][u][e] = 0.0F;
    // The block dot accumulates onto 0x4B400000 (1.5 * 2^23): |dot| <= 32 * 127 * 127 < 2^22, so the
    // sum's bits are the float 1.5 * 2^23 + dot and subtracting 1.5 * 2^23 gives float(dot) exactly
    // (one v_sub_f32, which dual-issues; v_cvt_f32_i32 does not).
    constexpr int kMagic = 0x4B400000;
    constexpr float kMagicF = 12582912.0F;
    const dense_a8_v8i magic{kMagic, kMagic, kMagic, kMagic, kMagic, kMagic, kMagic, kMagic};
    // Weights stream one block pair ahead (the next pair's 17 dwords per output tile are in flight
    // during this pair's WMMAs and epilogue); the last pair reloads itself.
    unsigned next[TN][17];
    const auto fetch = [&](std::uint32_t pair) {
#pragma unroll
        for (unsigned u = 0; u < TN; ++u) {
            const auto* q4 = ::strix::weight::hip::Q8SignedSource::paired_blocks(w[u],pair);
            const DenseA8Dword4 c0 = q4[0], c1 = q4[1], c2 = q4[2], c3 = q4[3];
            const unsigned last = ::strix::weight::hip::Q8SignedSource::paired_last(w[u],pair);
            const unsigned q[17]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w, last};
#pragma unroll
            for (unsigned k = 0; k < 17U; ++k) next[u][k] = q[k];
        }
    };
    // 4 x 2 tiles have no VGPRs left for a second set (256 with spills): they load in place.
    constexpr bool ahead = TM * TN <= 4U;
    if constexpr (ahead) fetch(0U);
    for (std::uint32_t p = 0; p < pairs; ++p) {
        dense_a8_v4i wb[2][TN][2];
        float dw[2][TN];
        unsigned cur[TN][17];
        if constexpr (!ahead) fetch(p);
#pragma unroll
        for (unsigned u = 0; u < TN; ++u)
#pragma unroll
            for (unsigned k = 0; k < 17U; ++k) cur[u][k] = next[u][k];
        if constexpr (ahead) fetch(p + 1U < pairs ? p + 1U : p);
#pragma unroll
        for (unsigned u = 0; u < TN; ++u) {
            const unsigned (&q)[17] = cur[u];
            dw[0][u] = static_cast<float>(__ushort_as_half(static_cast<unsigned short>(q[0] & 0xffffU)));
            dw[1][u] = static_cast<float>(__ushort_as_half(static_cast<unsigned short>(q[8] >> 16U)));
            // Opaque FP32 scales: the products stay v_mul_f32 (dual-issuable) instead of folding
            // the f16 conversion into v_fma_mix_f32 (same value: the conversion is exact).
            asm volatile("" : "+v"(dw[0][u]), "+v"(dw[1][u]));
#pragma unroll
            for (unsigned k = 0; k < 4U; ++k) {
                wb[0][u][0][k] = static_cast<int>(__builtin_amdgcn_alignbyte(q[k + 1U], q[k], 2U));
                wb[0][u][1][k] = static_cast<int>(__builtin_amdgcn_alignbyte(q[k + 5U], q[k + 4U], 2U));
                wb[1][u][0][k] = static_cast<int>(q[9U + k]);
                wb[1][u][1][k] = static_cast<int>(q[13U + k]);
            }
        }
        dense_a8_v4i ab[2][TM][2];
#pragma unroll
        for (unsigned t = 0; t < TM; ++t) {
            const auto* x = reinterpret_cast<const dense_a8_v4i*>(a[t] + 64U * p);
            ab[0][t][0] = x[0]; ab[0][t][1] = x[1]; ab[1][t][0] = x[2]; ab[1][t][1] = x[3];
        }
#pragma unroll
        for (unsigned s = 0; s < 2U; ++s) {
            const float* d = deltas + ((2U * p + s) * pitch + erow);
            float da[TM][8];
#pragma unroll
            for (unsigned t = 0; t < TM; ++t) {
                const float4 lo = reinterpret_cast<const float4*>(d + 16U * t)[0], hi = reinterpret_cast<const float4*>(d + 16U * t)[1];
                da[t][0] = lo.x; da[t][1] = lo.y; da[t][2] = lo.z; da[t][3] = lo.w;
                da[t][4] = hi.x; da[t][5] = hi.y; da[t][6] = hi.z; da[t][7] = hi.w;
            }
            // All tiles' first K halves, then all second halves, then the epilogues: no WMMA waits
            // on the one just issued, and no epilogue on a WMMA still in flight.
            dense_a8_v8i c[TM][TN];
#pragma unroll
            for (unsigned t = 0; t < TM; ++t)
#pragma unroll
                for (unsigned u = 0; u < TN; ++u)
                    c[t][u] = ::strix::core::iu8_wmma::signed_k16(ab[s][t][0], wb[s][u][0], magic);
#pragma unroll
            for (unsigned t = 0; t < TM; ++t)
#pragma unroll
                for (unsigned u = 0; u < TN; ++u)
                    c[t][u] = ::strix::core::iu8_wmma::signed_k16(ab[s][t][1], wb[s][u][1], c[t][u]);
#pragma unroll
            for (unsigned t = 0; t < TM; ++t)
#pragma unroll
                for (unsigned u = 0; u < TN; ++u)
#pragma unroll
                    for (unsigned e = 0; e < 8U; ++e) {
                        acc[t][u][e] = __builtin_fmaf(dw[s][u] * da[t][e], __int_as_float(c[t][u][e]) - kMagicF, acc[t][u][e]);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                        if constexpr (requires { site.capture_partial(acc[t][u][e]); }) site.capture_partial(acc[t][u][e]);
#endif
                    }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < TM; ++t)
#pragma unroll
        for (unsigned u = 0; u < TN; ++u) {
            const std::uint32_t n = n0 + 16U * u + i;
            if (n < outputs)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e)
                    if (!Partial || 8U * h + e < Rows) site.store(n, m0 + 16U * t + 8U * h + e, dense_a8_canonical(acc[t][u][e]));
        }
}

// Staged rows for the 4 x 2 WMMA form below: a block's 64 rows (codes of one block pair, plane-major
// [K quarter q][A slot][16 bytes], A slot 16 t + i = the row lane i of tile t carries, so a tile's
// operand is one conflict-free ds_load_b128 per K half) and their deltas, double-buffered.
template <unsigned Buffers> struct DenseA8Stage {
    dense_a8_v4i codes[Buffers][4][64];
    float deltas[Buffers][2][64];
};
// 64 rows x 32 outputs per wave (4 x 2 tiles), rows staged in LDS. The Waves waves of a block share the
// row tiles: each block pair's codes (64 rows x 64 bytes) and deltas (2 x 64) are loaded from memory
// once per block, not once per wave (with per-wave loads the operand reads kept the memory and LDS
// paths as busy as the WMMAs), and each row tile's codes and deltas are read from LDS once for two
// output tiles. The row tiles run one after another (scheduling barriers keep the compiler from
// hoisting every tile's operands, which spills): per row tile, 2 x 2 WMMAs, then its 2 x 8 chain steps.
// Weights stream one block pair ahead per wave. Same WMMAs, epilogue expressions and block order as
// project_rows_dense_a8_wmma_kernel; one barrier per block pair.
template <class Site, unsigned Waves, bool SingleLds = false>
__global__ __launch_bounds__(32U * Waves) void project_rows_dense_a8_wmma_lds2_kernel(Site site, const std::int8_t* codes,
    const float* deltas) {
#pragma clang fp contract(off)
    constexpr unsigned Rows = Site::rows, TM = 4U, TN = 2U, Threads = 32U * Waves;
    static_assert(Rows % 64U == 0U && Rows <= kDenseA8WideRows && Threads >= 128U);
    constexpr std::uint32_t pitch = dense_a8_pitch<Rows>();
    __shared__ DenseA8Stage<SingleLds ? 1U : 2U> stage;
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U, i = lane & 15U, h = lane >> 4U;
    constexpr std::uint32_t row_tiles = Rows / 64U;
    const std::uint32_t width = site.width, outputs = site.outputs, pairs = width / 64U;
    const std::uint32_t m0 = blockIdx.x % row_tiles * 64U, n0 = (blockIdx.x / row_tiles * Waves + wave) * 16U * TN;
    const bool active = n0 < outputs;
    const unsigned char* w[TN];
#pragma unroll
    for (unsigned t = 0; t < TN; ++t) {
        unsigned m; std::uint32_t row;
        w[t] = segment_row(site.segments, min(min(n0, outputs - 1U) + 16U * t + i, outputs - 1U), width, m, row);
    }
    const unsigned slot = (threadIdx.x / 2U) % 64U, half = threadIdx.x % 2U;
    const std::uint32_t slot_row = m0 + 16U * (slot / 16U) + 8U * (slot % 2U) + (slot % 16U) / 2U;
    const auto* code_src = codes + static_cast<std::uint64_t>(slot_row) * width + 32U * half;
    const unsigned dq = threadIdx.x % 32U;
    const float* delta_src = deltas + (dq / 16U) * pitch + m0 + 4U * (dq % 16U);
    const bool stage_codes = threadIdx.x < 128U, stage_deltas = Waves == 4U ? threadIdx.x < 32U : threadIdx.x >= 128U && threadIdx.x < 160U;
    dense_a8_v4i sc[2];
    float4 sd;
    const auto load = [&](std::uint32_t p) {
        if (stage_codes) {
            const auto* x = reinterpret_cast<const dense_a8_v4i*>(code_src + 64U * p);
            sc[0] = x[0]; sc[1] = x[1];
        }
        if (stage_deltas) sd = *reinterpret_cast<const float4*>(delta_src + 2U * p * pitch);
    };
    const auto store = [&](unsigned buffer) {
        if (stage_codes) { stage.codes[buffer][2U * half][slot] = sc[0]; stage.codes[buffer][2U * half + 1U][slot] = sc[1]; }
        if (stage_deltas) *reinterpret_cast<float4*>(&stage.deltas[buffer][dq / 16U][4U * (dq % 16U)]) = sd;
    };
    float acc[TM][TN][8];
#pragma unroll
    for (unsigned t = 0; t < TM; ++t)
#pragma unroll
        for (unsigned u = 0; u < TN; ++u)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[t][u][e] = 0.0F;
    constexpr int kMagic = 0x4B400000;
    constexpr float kMagicF = 12582912.0F;
    const dense_a8_v8i magic{kMagic, kMagic, kMagic, kMagic, kMagic, kMagic, kMagic, kMagic};
    unsigned next[TN][17];
    const auto fetch = [&](std::uint32_t pair) {
#pragma unroll
        for (unsigned u = 0; u < TN; ++u) {
            const auto* q4 = ::strix::weight::hip::Q8SignedSource::paired_blocks(w[u],pair);
            const DenseA8Dword4 c0 = q4[0], c1 = q4[1], c2 = q4[2], c3 = q4[3];
            const unsigned last = ::strix::weight::hip::Q8SignedSource::paired_last(w[u],pair);
            const unsigned q[17]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w, last};
#pragma unroll
            for (unsigned k = 0; k < 17U; ++k) next[u][k] = q[k];
        }
    };
    load(0U);
    store(0U);
    if (active) fetch(0U);
    if (pairs > 1U) load(1U);
    __syncthreads();
    for (std::uint32_t p = 0; p < pairs; ++p) {
        const unsigned buffer = SingleLds ? 0U : p & 1U;
        if (active) {
            dense_a8_v4i wb[2][TN][2];
            float dw[2][TN];
#pragma unroll
            for (unsigned u = 0; u < TN; ++u) {
                const unsigned (&q)[17] = next[u];
                dw[0][u] = static_cast<float>(__ushort_as_half(static_cast<unsigned short>(q[0] & 0xffffU)));
                dw[1][u] = static_cast<float>(__ushort_as_half(static_cast<unsigned short>(q[8] >> 16U)));
                asm volatile("" : "+v"(dw[0][u]), "+v"(dw[1][u]));
#pragma unroll
                for (unsigned k = 0; k < 4U; ++k) {
                    wb[0][u][0][k] = static_cast<int>(__builtin_amdgcn_alignbyte(q[k + 1U], q[k], 2U));
                    wb[0][u][1][k] = static_cast<int>(__builtin_amdgcn_alignbyte(q[k + 5U], q[k + 4U], 2U));
                    wb[1][u][0][k] = static_cast<int>(q[9U + k]);
                    wb[1][u][1][k] = static_cast<int>(q[13U + k]);
                }
            }
            fetch(p + 1U < pairs ? p + 1U : p);
#pragma unroll
            for (unsigned s = 0; s < 2U; ++s)
#pragma unroll
                for (unsigned t = 0; t < TM; ++t) {
                    const dense_a8_v4i a0 = stage.codes[buffer][2U * s][16U * t + i], a1 = stage.codes[buffer][2U * s + 1U][16U * t + i];
                    const float4 lo = *reinterpret_cast<const float4*>(&stage.deltas[buffer][s][16U * t + 8U * h]);
                    const float4 hi = *reinterpret_cast<const float4*>(&stage.deltas[buffer][s][16U * t + 8U * h + 4U]);
                    const float da[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    dense_a8_v8i c[TN];
#pragma unroll
                    for (unsigned u = 0; u < TN; ++u) c[u] = ::strix::core::iu8_wmma::signed_k16(a0, wb[s][u][0], magic);
#pragma unroll
                    for (unsigned u = 0; u < TN; ++u) c[u] = ::strix::core::iu8_wmma::signed_k16(a1, wb[s][u][1], c[u]);
#pragma unroll
                    for (unsigned u = 0; u < TN; ++u)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            acc[t][u][e] = __builtin_fmaf(dw[s][u] * da[e], __int_as_float(c[u][e]) - kMagicF, acc[t][u][e]);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                            if constexpr (requires { site.capture_partial(acc[t][u][e]); }) site.capture_partial(acc[t][u][e]);
#endif
                        }
                    __builtin_amdgcn_sched_barrier(0);
                }
        }
        // A single LDS image must not be overwritten until every wave has read it.
        // Register prefetch and the ascending per-Q8-block FMA chain are unchanged.
        if constexpr (SingleLds) __syncthreads();
        if (p + 1U < pairs) {
            store(SingleLds ? 0U : buffer ^ 1U);
            if (p + 2U < pairs) load(p + 2U);
        }
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (unsigned t = 0; t < TM; ++t)
#pragma unroll
        for (unsigned u = 0; u < TN; ++u) {
            const std::uint32_t n = n0 + 16U * u + i;
            if (n < outputs)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) site.store(n, m0 + 16U * t + 8U * h + e, dense_a8_canonical(acc[t][u][e]));
        }
}

template <class Site> void launch_dense_a8_projection(const Site& site, const DenseA8Slot& slot, hipStream_t stream) {
    static_assert((Site::rows >= 2U && Site::rows < 16U) || (Site::rows % 16U == 0U && Site::rows <= kDenseA8WideRows));
    // Tiles measured in prefill on gfx1151 (T = 1032, 64- and 256-row launches): 4 x 1 is the
    // fastest for every site (GDN/QSA in and out, shared gate/up and down).
    const auto tiled = [&]<unsigned TM, unsigned TN>() {
        constexpr unsigned row_tiles = Site::rows < 16U ? 1U : Site::rows / (16U * TM);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_rows_dense_a8_wmma_kernel<Site, TM, TN>), dim3(row_tiles * ((site.outputs + 64U * TN - 1U) / (64U * TN))),
            dim3(128U), 0, stream, site, slot.codes, slot.deltas);
    };
    constexpr unsigned TM = Site::rows >= 64U ? 4U : Site::rows < 16U ? 1U : Site::rows / 16U;
    // STRIX_DENSE_A8_TILE=11/12/21/22/41/42 (TM TN) forces one tile shape for every site (tuning).
    static const unsigned forced = strix::env_number<unsigned>("STRIX_DENSE_A8_TILE", 0U);
    // Launches of 64k rows take the LDS-staged 4 x 2 form when it still has at least 40 blocks of 8
    // waves (one per CU): GDN/QSA input and the 256-row output launches; narrower launches (shared
    // expert gate/up, 64-row QSA output) keep the 4 x 1 form.
    // STRIX_DENSE_A8_LDS=0 never stages, =2 stages every 64k-row launch; STRIX_DENSE_A8_LDS_WAVES=4|8.
    static const unsigned lds = strix::env_number<unsigned>("STRIX_DENSE_A8_LDS", 1U);
    if constexpr (Site::rows % 64U == 0U) {
        const auto lds_blocks = Site::rows / 64U * ((site.outputs + 255U) / 256U);
        if (forced == 42U || (!forced && (lds == 2U || (lds == 1U && lds_blocks >= 40U)))) {
            static const unsigned lds_waves = strix::env_number<unsigned>("STRIX_DENSE_A8_LDS_WAVES", 8U);
            const auto staged = [&]<unsigned Waves>() {
                static const unsigned single = strix::env_number<unsigned>("STRIX_INTPREFILL_DENSE_A8_SINGLE_LDS", 0U);
                const auto launch = [&]<bool Single>() {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_rows_dense_a8_wmma_lds2_kernel<Site, Waves, Single>),
                        dim3(Site::rows / 64U * ((site.outputs + 32U * Waves - 1U) / (32U * Waves))), dim3(32U * Waves), 0, stream,
                        site, slot.codes, slot.deltas);
                };
                if (single == 1U) launch.template operator()<true>();
                else launch.template operator()<false>();
            };
            if (lds_waves == 4U) staged.template operator()<4U>(); else staged.template operator()<8U>();
            return;
        }
    }
    const auto pick = [&]<unsigned M, unsigned N>() {
        if constexpr (Site::rows % (16U * M) == 0U || (Site::rows < 16U && M == 1U)) { tiled.template operator()<M, N>(); return true; }
        else return false;
    };
    if (forced == 11U && pick.template operator()<1U, 1U>()) return;
    if (forced == 12U && pick.template operator()<1U, 2U>()) return;
    if (forced == 21U && pick.template operator()<2U, 1U>()) return;
    if (forced == 22U && pick.template operator()<2U, 2U>()) return;
    if (forced == 41U && pick.template operator()<4U, 1U>()) return;
    tiled.template operator()<TM, 1U>();
}
