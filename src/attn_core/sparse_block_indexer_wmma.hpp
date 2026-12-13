#pragma once
// BF16 QSA scorer. Included after the QSA views and K16 score contract.
// Keys are shared between the query heads. Sum K16 panels in order, then ReLU
// each head before the ascending FP32 head sum. Native C feedback is a different identity.
// That identity is score_form::Accumulate::k16_sum (idxscore16). Accumulate::chained feeds the head's running sum back
// as the WMMA C operand (idxscore16c-v1, a FAST/TURBO candidate with its own identity). The schedules
// (strix/qsa_index_score_form.hpp) only move loads; they never change the bits of their Accumulate form.
namespace qsa_flash {
namespace score_form = ::strix::attn_core::qsa_index_score;
#if STRIX_HAS_WMMA_BF16_W32
template <bool Packed>
__device__ __forceinline__ void load_score_wmma_keys(std::uint16_t (&keys)[64][136],
    const void* pooled_keys, unsigned base, unsigned scored_blocks, unsigned tid) {
    if constexpr (Packed) {
        // The 128-component pool rows and 136-component LDS rows have 16-byte aligned spans.
        // Move eight BF16 words per lane load/store, including zeros for the last strip's tail.
        constexpr unsigned span = sizeof(uint4) / sizeof(std::uint16_t);
        static_assert(kDim % span == 0U && 136U % span == 0U);
        const auto* source = static_cast<const std::uint16_t*>(pooled_keys);
        for (unsigned z = tid * span; z < 64U * kDim; z += 128U * span) {
            const unsigned b = base + z / kDim, f = z % kDim;
            uint4 values{};
            if (b < scored_blocks)
                values = *reinterpret_cast<const uint4*>(source + static_cast<std::uint64_t>(b) * kDim + f);
            *reinterpret_cast<uint4*>(&keys[z / kDim][f]) = values;
        }
    } else {
        for (unsigned z = tid; z < 64U * kDim; z += 128U) {
            const unsigned b = base + z / kDim, f = z % kDim;
            std::uint16_t value = 0U;
            if (b < scored_blocks) {
                const auto at = static_cast<std::uint64_t>(b) * kDim + f;
                value = static_cast<std::uint16_t>(__float_as_uint(static_cast<const float*>(pooled_keys)[at]) >> 16U);
            }
            keys[z / kDim][f] = value;
        }
    }
}

// KUnroll bounds the live K16 fragments (the tall kernel's loop state needs the headroom);
// the K16 panels are summed in the same ascending order for every KUnroll.
template <unsigned Rows, unsigned KUnroll = kDim / 16U, score_form::Accumulate Acc = score_form::Accumulate::k16_sum>
__device__ __forceinline__ void score_wmma_panel(const QsaRowsScoreViews<Rows>& views,
    const std::uint16_t (&keys)[64][136], std::uint16_t (&query)[16][136],
    unsigned base, unsigned r0, float* maxima, unsigned maxima_stride, unsigned tid) {
    using bf16x16 = unsigned short __attribute__((ext_vector_type(16)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    const unsigned lane = tid % 32U, wave = tid / 32U;
    const auto fragment = [](const std::uint16_t* p) {
        bf16x16 v;
        const uint4 lo = reinterpret_cast<const uint4*>(p)[0], hi = reinterpret_cast<const uint4*>(p)[1];
        __builtin_memcpy(&v, &lo, 16U);
        __builtin_memcpy(reinterpret_cast<char*>(&v) + 16U, &hi, 16U);
        return v;
    };
    f32x8 total{};
#pragma unroll
    for (unsigned h = 0U; h < kHeads; ++h) {
        for (unsigned z = tid; z < 16U * kDim; z += 128U) {
            const unsigned r = r0 + z / kDim, f = z % kDim;
            // Dense-prefix rows may have no query projection; do not read it.
            query[z / kDim][f] = views.blocks[r] ? static_cast<std::uint16_t>(
                __float_as_uint(views.index_query[r][h * kDim + f]) >> 16U) : 0U;
        }
        __syncthreads();
        f32x8 dot{};
#pragma unroll KUnroll
        for (unsigned k = 0U; k < kDim; k += 16U) {
            const auto a = fragment(&query[lane % 16U][k]);
            const auto b = fragment(&keys[wave * 16U + lane % 16U][k]);
            if constexpr (Acc == score_form::Accumulate::chained) {
                dot = STRIX_HIP_WMMA_BF16(a, b, dot);
            } else {
                const f32x8 panel = STRIX_HIP_WMMA_BF16(a, b, f32x8{});
                dot += panel;
            }
        }
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) total[e] += fmaxf(dot[e], 0.0F);
        __syncthreads(); // every wave has finished reading this head's query
    }
    const unsigned b = base + wave * 16U + lane % 16U;
#pragma unroll
    for (unsigned e = 0U; e < 8U; ++e) {
        const unsigned r = r0 + 2U * e + lane / 16U;
        const float score = total[e] / sqrtf(static_cast<float>(kDim));
        if (b < views.blocks[r]) views.block_scores[r][b] = score;
        if (maxima) {
            float m = b < views.blocks[r] ? score : -INFINITY;
            m = fmaxf(m, __shfl_xor(m, 1, 32));
            m = fmaxf(m, __shfl_xor(m, 2, 32));
            if ((lane & 3U) == 0U && b < views.blocks[r])
                maxima[static_cast<std::uint64_t>(r) * maxima_stride + b / kGroup] = m;
        }
    }
}
#endif

// One CTA per QsaPanelScoreTile span: score_form::panels_per_cta 16-row query panels of one descriptor (grid.x, span
// fastest so the CTAs sharing a key chunk run together) by `strips` 64-block key strips (grid.y). The span's BF16
// query for every head is staged once; each wave of four reads its 16 keys' B fragments from the pool into registers
// once per strip and scores every panel of the span with them (paired: two panels, half the key reads per score).
// Tiles, the K16 panel order, the per-head ReLU and the ascending head sum are those of score_wmma_panel (same bits
// for the same Accumulate form, any Schedule).
namespace threshold_plan = ::strix::attn_core::qsa_threshold;

enum class PanelScoreOutput { dense, sample, candidates, fallback };

struct ThresholdScoreState {
    unsigned prefix, count;
};

template <unsigned Rows, bool Batch, bool Packed, PanelScoreOutput Output,
    score_form::Schedule Schedule = score_form::Schedule::single, score_form::Accumulate Acc = score_form::Accumulate::k16_sum>
__device__ __forceinline__ void index_score_wmma_panel(
    QsaRowsScoreViews<Rows> single, const void* pooled_keys, std::uint32_t scored_blocks,
    float* maxima, std::uint32_t maxima_stride, const ScoreGroup<Rows>* groups, std::uint32_t strips,
    ThresholdScoreState* states, unsigned topk) {
#if STRIX_HAS_WMMA_BF16_W32
    using Tile = QsaPanelScoreTile;
    static_assert(Tile::panel_rows == 16U && Tile::strip_blocks == 64U && Rows % Tile::panel_rows == 0U);
    static_assert(score_form::panel_rows == Tile::panel_rows);
    // P panels per CTA: rows r0 .. r0 + span_rows - 1 of the group (span_rows <= 32: one wave ballot covers them).
    constexpr unsigned P = score_form::panels_per_cta(Rows, Schedule), span_rows = P * Tile::panel_rows;
    constexpr unsigned ctas = score_form::ctas_per_group(Rows, Schedule);
    static_assert(span_rows <= 32U && ctas * span_rows == Rows);
    const unsigned group = blockIdx.x / ctas, r0 = blockIdx.x % ctas * span_rows;
    const auto& views = [&]() -> const QsaRowsScoreViews<Rows>& {
        if constexpr (Batch) return groups[group].views;
        else return single;
    }();
    if constexpr (Batch) {
        const auto& g = groups[group];
        scored_blocks = g.blocks; maxima = g.maxima; maxima_stride = g.maxima_stride;
    }
    unsigned extent = scored_blocks;
    if constexpr (Output == PanelScoreOutput::sample) extent = threshold_plan::sample_count(scored_blocks);
    if constexpr (Output == PanelScoreOutput::candidates) {
        const unsigned sampled = threshold_plan::sample_count(scored_blocks);
        extent = (threshold_plan::strips(scored_blocks) - threshold_plan::strips(sampled)) * Tile::strip_blocks;
    }
    const unsigned first = blockIdx.y * strips * Tile::strip_blocks;
    if (first >= extent) return; // uniform, before the barrier
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    if constexpr (Output == PanelScoreOutput::candidates || Output == PanelScoreOutput::fallback) states += group * Rows;
    [[maybe_unused]] unsigned failed = 0U;
    if constexpr (Output == PanelScoreOutput::fallback) {
        const bool retry = lane < span_rows && !threshold_plan::accepted(states[r0 + lane].count, topk);
        failed = static_cast<unsigned>(__ballot(retry));
        if (!failed) return; // all waves see the same span rows
    }
    // Rows open to the sampled threshold (bit i: row r0 + i). A slice whose rows are all admitted (qsa-threshold-v1)
    // opens every row; a mixed slice (qsa-threshold-mixed-v1) leaves the other rows to the fallback pass. The dense
    // and fallback outputs open every row (the mask folds away).
    [[maybe_unused]] unsigned open_rows = ~0U;
    if constexpr (Output == PanelScoreOutput::sample || Output == PanelScoreOutput::candidates) {
        const bool admit = lane < span_rows && threshold_plan::admitted(views.blocks[r0 + lane], topk);
        open_rows = static_cast<unsigned>(__ballot(admit));
        if (!open_rows) return; // uniform: every wave reads the same span rows
    }
    using bf16x16 = unsigned short __attribute__((ext_vector_type(16)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(32) std::uint16_t query[P][kHeads][16][136];
    [[maybe_unused]] __shared__ unsigned cutoff[span_rows];
    if constexpr (Output == PanelScoreOutput::candidates) {
        if (tid < span_rows) cutoff[tid] = states[r0 + tid].prefix;
    }
    // Threshold outputs: the span's row descriptors (visible blocks, score row) are read once per CTA into LDS
    // instead of two dependent global loads per output row in every strip epilogue. Same values, same bits.
    // Measured on gfx1151 (no model, P=65792 / 245760): threshold path -4 % / -1 %; the dense output measured
    // +4 % / +0.6 % slower with it and keeps its global reads (unchanged machine code).
    constexpr bool staged_rows = Output != PanelScoreOutput::dense;
    [[maybe_unused]] __shared__ std::uint32_t row_blocks[span_rows];
    [[maybe_unused]] __shared__ float* row_scores[span_rows];
    if constexpr (staged_rows) {
        if (tid < span_rows) {
            row_blocks[tid] = views.blocks[r0 + tid];
            row_scores[tid] = views.block_scores[r0 + tid];
        }
    }
    // Eight FP32 values -> eight truncated BF16 values, in order (x holds values 0-3, y 4-7).
    const auto pack = [](uint4 x, uint4 y) {
        return uint4{(x.x >> 16U) | (x.y & 0xffff0000U), (x.z >> 16U) | (x.w & 0xffff0000U),
            (y.x >> 16U) | (y.y & 0xffff0000U), (y.z >> 16U) | (y.w & 0xffff0000U)};
    };
    // Two lanes per (panel, head, row) half-row segment: one pointer hop, then independent 16-byte loads.
    constexpr unsigned half = kDim / 2U, words = half / 8U;
    static_assert(kDim % 16U == 0U && 136U % 8U == 0U);
    for (unsigned seg = tid; seg < P * kHeads * 16U * 2U; seg += 128U) {
        // P == 1 keeps the incumbent index arithmetic (h = seg / 32, row = r).
        const unsigned h = P == 1U ? seg / 32U : seg / 32U % kHeads, r = seg / 2U % 16U, part = seg % 2U;
        const unsigned p = P == 1U ? 0U : seg / (32U * kHeads), row = p * 16U + r;
        uint4 w[words]{};
        // Dense-prefix rows may have no query projection; do not read it.
        if (views.blocks[r0 + row]) {
            const float* src = views.index_query[r0 + row] + h * kDim + part * half;
            if ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) {
                const auto* q = reinterpret_cast<const uint4*>(src);
#pragma unroll
                for (unsigned j = 0U; j < words; ++j) w[j] = pack(q[2U * j], q[2U * j + 1U]);
            } else {
#pragma unroll
                for (unsigned j = 0U; j < words; ++j) {
                    const float* x = src + 8U * j;
                    w[j] = pack(uint4{__float_as_uint(x[0]), __float_as_uint(x[1]), __float_as_uint(x[2]), __float_as_uint(x[3])},
                        uint4{__float_as_uint(x[4]), __float_as_uint(x[5]), __float_as_uint(x[6]), __float_as_uint(x[7])});
                }
            }
        }
        auto* dst = reinterpret_cast<uint4*>(&query[p][h][r][part * half]);
#pragma unroll
        for (unsigned j = 0U; j < words; ++j) dst[j] = w[j];
    }
    __syncthreads(); // the only barrier: the staged span is read-only below
    const auto fragment = [](const std::uint16_t* q) {
        bf16x16 v;
        const uint4 lo = reinterpret_cast<const uint4*>(q)[0], hi = reinterpret_cast<const uint4*>(q)[1];
        __builtin_memcpy(&v, &lo, 16U);
        __builtin_memcpy(reinterpret_cast<char*>(&v) + 16U, &hi, 16U);
        return v;
    };
    const unsigned end = first + min(strips * Tile::strip_blocks, extent - first);
    for (unsigned logical = first; logical < end; logical += Tile::strip_blocks) {
        unsigned base = logical;
        if constexpr (Output == PanelScoreOutput::sample) base = threshold_plan::sample_block(logical);
        if constexpr (Output == PanelScoreOutput::candidates) base = threshold_plan::bulk_block(logical / Tile::strip_blocks);
        // Keep the span's A fragments in LDS: hoisting all heads x K16 of them out of the strip
        // loop would need 256 VGPRs on top of the B fragments and spill.
        asm volatile("" ::: "memory");
        const unsigned b = base + wave * 16U + lane % 16U;
        // B fragments as load_score_wmma_keys stages them: truncated BF16, zeros past the scored blocks.
        bf16x16 key[kDim / 16U];
#pragma unroll
        for (unsigned k = 0U; k < kDim / 16U; ++k) {
            uint4 lo{}, hi{};
            if (b < scored_blocks) {
                if constexpr (Packed) {
                    const auto* q = reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(pooled_keys) +
                        static_cast<std::uint64_t>(b) * kDim + k * 16U);
                    lo = q[0]; hi = q[1];
                } else {
                    const auto* q = reinterpret_cast<const uint4*>(static_cast<const float*>(pooled_keys) +
                        static_cast<std::uint64_t>(b) * kDim + k * 16U);
                    lo = pack(q[0], q[1]); hi = pack(q[2], q[3]);
                }
            }
            __builtin_memcpy(&key[k], &lo, 16U);
            __builtin_memcpy(reinterpret_cast<char*>(&key[k]) + 16U, &hi, 16U);
        }
        // The span's panels reuse the registers of this strip's B fragments.
#pragma unroll 1
        for (unsigned p = 0U; p < P; ++p) {
            f32x8 total{};
            if constexpr (Schedule == score_form::Schedule::single) {
#pragma unroll 1 // one head's eight A fragments live at a time
                for (unsigned h = 0U; h < kHeads; ++h) {
                    f32x8 dot{};
#pragma unroll
                    for (unsigned k = 0U; k < kDim / 16U; ++k) {
                        const auto a = fragment(&query[p][h][lane % 16U][k * 16U]);
                        if constexpr (Acc == score_form::Accumulate::chained) {
                            dot = STRIX_HIP_WMMA_BF16(a, key[k], dot);
                        } else {
                            const f32x8 panel = STRIX_HIP_WMMA_BF16(a, key[k], f32x8{});
                            dot += panel;
                        }
                    }
#pragma unroll
                    for (unsigned e = 0U; e < 8U; ++e) total[e] += fmaxf(dot[e], 0.0F);
                }
            } else {
                constexpr unsigned K = kDim / 16U, H = K / 2U;
                static_assert(kHeads % 2U == 0U && K % 2U == 0U);
                const auto read = [&](bf16x16 (&a)[H], unsigned h, unsigned k0) {
#pragma unroll
                    for (unsigned k = 0U; k < H; ++k) a[k] = fragment(&query[p][h][lane % 16U][(k0 + k) * 16U]);
                };
                const auto issue = [&](f32x8& dot, const bf16x16 (&a)[H], unsigned k0) {
#pragma unroll
                    for (unsigned k = 0U; k < H; ++k) {
                        if constexpr (Acc == score_form::Accumulate::chained) {
                            dot = STRIX_HIP_WMMA_BF16(a[k], key[k0 + k], dot);
                        } else {
                            const f32x8 panel = STRIX_HIP_WMMA_BF16(a[k], key[k0 + k], f32x8{});
                            dot += panel;
                        }
                    }
                };
                const auto close = [&](const f32x8& dot) {
#pragma unroll
                    for (unsigned e = 0U; e < 8U; ++e) total[e] += fmaxf(dot[e], 0.0F);
                };
                if constexpr (Acc == score_form::Accumulate::chained) {
                    // Double-buffered A fragments (half-head lookahead): the first K/2 fragments of head h + 1 are read
                    // from LDS while head h's second half issues. Only the chained form has the registers for it: k16_sum
                    // keeps its eight zero-C panel results live, and the lookahead then spills (gfx1151 ISA: 256 VGPR and
                    // 44-260 bytes of scratch) where this form stays at 234-241 VGPR without scratch.
                    bf16x16 lo_even[H], lo_odd[H], hi[H];
                    read(lo_even, 0U, 0U);
#pragma unroll 1
                    for (unsigned h = 0U; h < kHeads; h += 2U) {
                        f32x8 dot{};
                        read(hi, h, H);
                        issue(dot, lo_even, 0U);
                        read(lo_odd, h + 1U, 0U);
                        issue(dot, hi, H);
                        close(dot);
                        dot = f32x8{};
                        read(hi, h + 1U, H);
                        issue(dot, lo_odd, 0U);
                        if (h + 2U < kHeads) read(lo_even, h + 2U, 0U);
                        issue(dot, hi, H);
                        close(dot);
                    }
                } else {
#pragma unroll 1 // one head's eight A fragments live at a time (as single)
                    for (unsigned h = 0U; h < kHeads; ++h) {
                        bf16x16 lo[H], hi[H];
                        f32x8 dot{};
                        read(lo, h, 0U); read(hi, h, H);
                        issue(dot, lo, 0U); issue(dot, hi, H);
                        close(dot);
                    }
                }
            }
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const unsigned i = p * 16U + 2U * e + lane / 16U, r = r0 + i;
                const float score = total[e] / sqrtf(static_cast<float>(kDim));
                const bool visible = staged_rows && b < row_blocks[i] && ((open_rows >> i) & 1U) != 0U;
                float* const row = staged_rows ? row_scores[i] : nullptr;
                if constexpr (Output == PanelScoreOutput::sample) {
                    if (visible) row[2U * threshold_plan::capacity + logical + b - base] = score;
                } else if constexpr (Output == PanelScoreOutput::candidates) {
                    auto& state = states[r];
                    const bool keep = visible && threshold_plan::keep(score, radix3::order_key(score), cutoff[i]);
                    const unsigned lane_half = lane & 16U;
                    const unsigned votes = static_cast<unsigned>(__ballot(keep)) & (0xffffU << lane_half);
                    if (votes) {
                        const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(votes))) - 1U;
                        unsigned start = 0U;
                        if (lane == leader) start = atomicAdd(&state.count, static_cast<unsigned>(__popc(votes)));
                        start = __shfl(start, static_cast<int>(leader), 32);
                        const unsigned slot = start + static_cast<unsigned>(__popc(votes & ((1U << lane) - 1U)));
                        if (keep && slot < threshold_plan::capacity) {
                            row[slot] = score;
                            row[threshold_plan::capacity + slot] = static_cast<float>(b);
                        }
                    }
                } else if constexpr (Output == PanelScoreOutput::fallback) {
                    if ((failed & (1U << i)) && visible) row[b] = score;
                } else {
                    if (b < views.blocks[r]) views.block_scores[r][b] = score;
                    if (maxima) {
                        float m = b < views.blocks[r] ? score : -INFINITY;
                        m = fmaxf(m, __shfl_xor(m, 1, 32));
                        m = fmaxf(m, __shfl_xor(m, 2, 32));
                        if ((lane & 3U) == 0U && b < views.blocks[r])
                            maxima[static_cast<std::uint64_t>(r) * maxima_stride + b / kGroup] = m;
                    }
                }
            }
        }
    }
#else
    (void)single; (void)pooled_keys; (void)scored_blocks; (void)maxima; (void)maxima_stride; (void)groups; (void)strips;
    (void)states; (void)topk;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}
template <unsigned Rows, bool Batch, bool Packed,
    score_form::Schedule Schedule = score_form::Schedule::single, score_form::Accumulate Acc = score_form::Accumulate::k16_sum>
__global__ __launch_bounds__(128) void index_score_wmma_kernel(
    QsaRowsScoreViews<Rows> single, const void* pooled_keys, std::uint32_t scored_blocks,
    float* maxima, std::uint32_t maxima_stride, const ScoreGroup<Rows>* groups, std::uint32_t strips) {
    index_score_wmma_panel<Rows, Batch, Packed, PanelScoreOutput::dense, Schedule, Acc>(
        single, pooled_keys, scored_blocks, maxima, maxima_stride, groups, strips, nullptr, 0U);
}

template <unsigned Rows, bool Packed, PanelScoreOutput Output,
    score_form::Schedule Schedule = score_form::Schedule::single, score_form::Accumulate Acc = score_form::Accumulate::k16_sum>
__global__ __launch_bounds__(128) void index_score_wmma_threshold_kernel(const void* keys,
    const ScoreGroup<Rows>* groups, unsigned strips, ThresholdScoreState* states, unsigned topk) {
    index_score_wmma_panel<Rows, true, Packed, Output, Schedule, Acc>({}, keys, 0U, nullptr, 0U, groups, strips, states, topk);
}

// Instantiates launch.template operator()<Packed, Schedule, Accumulate>() for one resolved form.
template <class Launch>
void with_index_score_form(score_form::Form form, bool packed, Launch&& launch) {
    using S = score_form::Schedule;
    using A = score_form::Accumulate;
    const auto by_accumulate = [&]<bool Packed, S Sched>() {
        if (form.accumulate == A::chained) launch.template operator()<Packed, Sched, A::chained>();
        else launch.template operator()<Packed, Sched, A::k16_sum>();
    };
    const auto by_schedule = [&]<bool Packed>() {
        if (form.schedule == S::paired) by_accumulate.template operator()<Packed, S::paired>();
        else by_accumulate.template operator()<Packed, S::single>();
    };
    if (packed) by_schedule.template operator()<true>();
    else by_schedule.template operator()<false>();
}

template <unsigned Rows, bool Batch>
void launch_index_score_wmma(QsaRowsScoreViews<Rows> views, const void* keys, bool packed,
    unsigned max_blocks, float* maxima, unsigned maxima_stride, const ScoreGroup<Rows>* groups,
    unsigned count, hipStream_t stream, score_form::Form form = {}) {
    using Tile = QsaPanelScoreTile;
    with_index_score_form(form, packed, [&]<bool Packed, score_form::Schedule S, score_form::Accumulate A>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_score_wmma_kernel<Rows, Batch, Packed, S, A>),
            dim3(score_form::ctas_per_group(Rows, S) * count, Tile::chunks(max_blocks, packed)), dim3(128), 0, stream,
            views, keys, max_blocks, maxima, maxima_stride, groups, Tile::strips(max_blocks, packed));
    });
}

// One CTA owns 256 rows by 256 keys. Keep each 64-key strip in LDS while
// visiting up to 16 query panels. This bounds LDS and the live FP32 accumulator
// tile independently of the size of the ring slice.
template <score_form::Accumulate Acc = score_form::Accumulate::k16_sum>
__global__ __launch_bounds__(128) void index_score_wmma_tall_kernel(
    const ScoreGroup<QsaTallScoreTile::group_rows>* groups, unsigned count,
    const std::uint16_t* pooled_keys) {
#if STRIX_HAS_WMMA_BF16_W32
    using Tile = QsaTallScoreTile;
    const unsigned first = blockIdx.y * Tile::groups;
    const unsigned n = min(count - first, Tile::groups);
    unsigned scored_blocks = 0U;
    for (unsigned g = 0U; g < n; ++g) scored_blocks = max(scored_blocks, groups[first + g].blocks);
    const unsigned first_block = blockIdx.x * Tile::blocks;
    __shared__ __align__(32) std::uint16_t keys[64][136], query[16][136];
    for (unsigned strip = 0U; strip < Tile::blocks; strip += Tile::strip_blocks) {
        const unsigned base = first_block + strip;
        if (base >= scored_blocks) break;
        load_score_wmma_keys<true>(keys, pooled_keys, base, scored_blocks, threadIdx.x);
        for (unsigned g = 0U; g < n; ++g) {
            const auto& group = groups[first + g];
            if (base >= group.blocks) continue;
            for (unsigned r = 0U; r < Tile::group_rows; r += 16U)
                score_wmma_panel<Tile::group_rows, Tile::k_unroll, Acc>(group.views, keys, query, base, r, group.maxima,
                    group.maxima_stride, threadIdx.x);
        }
        __syncthreads(); // every wave has finished reading this key strip
    }
#else
    (void)groups; (void)count; (void)pooled_keys;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

inline void launch_index_score_wmma_tall(const ScoreGroup<QsaTallScoreTile::group_rows>* groups,
    unsigned count, const std::uint16_t* keys, unsigned max_blocks, hipStream_t stream,
    score_form::Accumulate accumulate = score_form::Accumulate::k16_sum) {
    using Tile = QsaTallScoreTile;
    const auto launch = [&]<score_form::Accumulate Acc>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_score_wmma_tall_kernel<Acc>),
            dim3(Tile::block_tiles(max_blocks), Tile::group_tiles(count)), dim3(128), 0, stream, groups, count, keys);
    };
    if (accumulate == score_form::Accumulate::chained) launch.template operator()<score_form::Accumulate::chained>();
    else launch.template operator()<score_form::Accumulate::k16_sum>();
}
} // namespace qsa_flash
