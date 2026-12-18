// Prefill option hc_output_wmma (strix/prefill_identity.hpp; on by default, STRIX_PREFILL_HC_OUTPUT_WMMA=0 or
// STRIX_PREFILL_EXACT_FP16=1 restores the ordered FP32 output chains): the HCW_OUTPUT=2 arithmetic inside the fused qpf2k HC route.
// CTA = 32 rows x 128 features, four waves (32 features each), Band16 row-group order.
// One stream at a time: two row tiles x two feature tiles of FP32 WMMA accumulators,
// then sigmoid and the FP32 stream mix. Each accumulator visits K16 in ascending order exactly
// as hcw_output_kernel; neither K32 staging nor stream scheduling reassociates it.
// Q8 scale * signed code is rounded to FP16 exactly as hcw_pack_up_kernel. The low
// image is the projection's existing RNE FP16 copy, never reconstructed from low_t.
// LDS: two 128 x 40 coefficient buffers + 32 x 40 lows = 23040 bytes. Target 128..160
// VGPRs (compiler resource report / native speed gate still required).
// Every instantiation is held to 0 bytes of scratch and 0 spills on gfx1151 (CI: Kernel scratch budget). The 64-row
// form has 64 accumulator + 64 mixed registers per lane, so its epilogues work one row tile at a time.
// Schedule forms of this arithmetic (core/hc_out16_form.hpp): LDS-only stage barriers, the packed FP16 up operand
// of the residency bank and a 64-row CTA. They are traits of the one body below; the incumbent kernel is form 0.
bool qpf2k_hc_out16() {
    return strix::prefill_option_enabled(strix::PrefillOption::hc_output_wmma) && qpf2k_hc_mask() != 0U;
}

// STRIX_QPF2K_HC_OUT16_VEC8 (default OFF, opt-in with =1; the baseline, STRIX_QPF2K_DEFAULTS=0 and a GSQ owner keep
// the scalar 2-byte recompute stream loads whatever it says): coalesced 16-byte (8 x BF16) uint4 loads staged through
// the dead bs[0] LDS buffer. Written to be bit-identical to the scalar loads (same uint16_t bits, same pinned FP32
// multiply order); it stays opt-in until a same-build device receipt shows that identity and an ABAB shows a win.
bool qpf2k_hc_out16_vec8() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_OUT16_VEC8", false);
    return on && strix::qpf2k::long_context_item_enabled("STRIX_QPF2K_HC_OUT16_VEC8");
}

// STRIX_QPF2K_HC_OUT16_FORM (unset = auto: form 4 where it applies, else 0; 0 = the incumbent kernel; the baseline, STRIX_QPF2K_DEFAULTS=0 and a GSQ owner
// keep 0 whatever it says): 1 = LDS-only stage barriers, 2 = 1 + the packed FP16 up operand when the residency weight
// bank holds it (else the Q8 decode), 3 = 2 on a 64-row CTA, 4 = 3 + the recompute input preload (one 16-byte stream
// load per thread and stage issued during the K loop into an LDS stage the epilogue reads). 4 needs the packed image and
// a recompute call with 16-byte aligned stream rows, else it runs 3. Written to be bit-identical to form 0 (same
// operands, each accumulator's ascending K16 chain, the same stream bits into the same pinned FP32 multiplies).
// Unset runs form 4 where all its conditions hold (packed image, admitted preload, no fixed-layout epilogue) and the
// incumbent elsewhere (core/hc_out16_form.hpp, kOut16ScheduleAuto). On gfx1151 form 4 builds with 0 B scratch,
// 0 spills, 249..253 VGPRs and 31,744 B LDS, and the Qwen4 32K ABBA against form 3 gave the same logits and state
// hash at -103.9 ms (1x) and -97.4 ms (2x). 0..4 stay as explicit overrides.
unsigned qpf2k_hc_out16_form() {
    static const unsigned form = strix::envcfg::number<unsigned>("STRIX_QPF2K_HC_OUT16_FORM",
        ::strix::core::hc::kOut16ScheduleAuto, 0U,
        ::strix::core::hc::kOut16ScheduleMax);
    return form != 0U && strix::qpf2k::long_context_item_enabled("STRIX_QPF2K_HC_OUT16_FORM") ? form : 0U;
}

// The lane index the out16 epilogues derive their output rows from. On the 64-row CTA (Opaque) it is an opaque copy
// (no device instruction): from the lane index itself the row pointers of every view are invariants of the stream loop,
// and the compiler then holds all of them across the WMMA loop beside the 64 accumulator and 64 mixed registers, which
// does not fit the 256 VGPRs (gfx1151 ISA: 224..752 bytes of scratch). The 32-row CTA keeps the lane index.
template <bool Opaque>
__device__ __forceinline__ unsigned qpf2k_hc_out16_row_lane(unsigned lane) {
    if constexpr (Opaque) asm volatile("" : "+v"(lane));
    return lane;
}

// The input stage of the preload form (Out16PreloadForm). Declared here and not in the kernel, so the plain forms'
// kernels hold no stage (their LDS and statements stay the incumbent's); only a preload instantiation calls this.
template <unsigned Halves>
__device__ __forceinline__ std::uint16_t* qpf2k_hc_out16_input_stage() {
    __shared__ __align__(16) std::uint16_t stage[Halves];
    return stage;
}

// Vec8 is a trait of the recompute epilogue, not a launch argument: as a runtime branch it sat inside the default
// kernel too and cost that kernel 80 bytes of scratch (gfx1151 ISA). Vec8 = false is the scalar-load kernel alone.
// Form (core/hc_out16_form.hpp) is the schedule trait: row tiles per CTA, the up operand's storage and the barrier
// kind. `up` is the Q8_0 blocks, or with Form::packed_up the FP16 image of hcw_pack_up_kernel.
// The default Form is the incumbent kernel: 32-row CTA, in-loop Q8 decode, full stage barriers (form 0).
template <typename Storage, bool Recompute = false, class G = HcwGeometry, bool Vec8 = false,
          class Form = ::strix::core::hc::Out16Form<2U, false, false>>
__global__ __launch_bounds__(128) void qpf2k_hc_out16_kernel(HyperWideRows rows, const unsigned char* __restrict__ up,
    const _Float16* __restrict__ low16, unsigned hidden) {
    static_assert(Recompute || !Vec8, "vec8 is a form of the recompute epilogue");
    static_assert(!Vec8 || Form::row_tiles == 2U, "the vec8 staging tile is 32 rows");
    static_assert(!Form::preload || (Recompute && !Vec8 && Form::packed_up), "the input preload is a form of the "
                  "packed 64-row recompute epilogue");
    using H = HcwShape<G>;
    if constexpr (Form::preload) {
        static_assert(Form::admits_rank_blocks(H::rank_blocks), "one input vector per thread and stage");
    }
    constexpr unsigned Pitch = G::stage_pitch, Band = Form::band, RT = Form::row_tiles, Rows = Form::rows;
    // Two B buffers, or one for the preload form (Form::b_buffers; its two barriers per stage order every reuse).
    __shared__ __align__(16) _Float16 bs[Form::b_buffers][128U * Pitch];
    __shared__ __align__(16) _Float16 as[Rows * Pitch];
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    const unsigned groups = gridDim.x, features = gridDim.y, cta = blockIdx.x + groups * blockIdx.y;
    const unsigned base = cta / (Band * features) * Band, count = min(Band, groups - base), local = cta - base * features;
    const unsigned row0 = (base + local % count) * Rows, fb = local / count;
    const unsigned feature0 = fb * 128U + wave * 32U + lane % 16U;
    if constexpr (Recompute) qpf2k_hc_load_padded_inverse<Rows, 128U>(rows, as, Pitch, row0);
    float mixed[RT][2][8]{};
    for (unsigned s = 0; s < G::streams; ++s) {
        float norm_weight[2]{};
        if constexpr (Recompute) {
#pragma unroll
            for (unsigned c = 0; c < 2U; ++c) norm_weight[c] = rows.recompute_norm[s * hidden + feature0 + c * 16U];
        }
        hcw_v8f acc[RT][2]{};
        // Each thread stages one feature's K32 operand: decoded from its Q8 block, or loaded from the packed image.
        // Prefetch next K32 before consuming this stage's LDS fragments; all global bytes remain read-only.
        _Float16 weights[32];
        // The 64-row CTA holds two low vectors per thread across the stage barrier. As uint4 structs that array stays
        // a stack object (48 bytes of scratch, gfx1151 ISA); as vector values it is two registers. The 32-row CTA's
        // single uint4 is the incumbent's statement.
        typedef unsigned LowValue __attribute__((ext_vector_type(4)));
        // The preload form holds the four packed up vectors as vector values too: as `uint4 packed[4]` (a 64-byte
        // struct array carried across the stage barrier) it was the kernel's 80 bytes of scratch (gfx1151 ISA,
        // scr=80 B with 0 spills); forms 2 and 3 keep the incumbent's uint4 statement.
        using UpVector = std::conditional_t<Form::preload, LowValue, uint4>;
        UpVector packed[Form::up_vectors];
        using LowVector = std::conditional_t<(Form::low_loads > 1U), LowValue, uint4>;
        LowVector lows[Form::low_loads];
        const auto load = [&](unsigned j) {
            if constexpr (Form::packed_up) {
                // The two K16 chunks of the stage: four aligned 16-byte loads, no conversion.
#pragma unroll
                for (unsigned h = 0; h < 2U; ++h) {
                    const auto* p = reinterpret_cast<const UpVector*>(reinterpret_cast<const _Float16*>(up) +
                        Form::packed_up_half(s, fb * 128U + tid, 2U * j + h, H::k16, G::streams));
                    packed[2U * h] = p[0];
                    packed[2U * h + 1U] = p[1];
                }
            } else {
                const auto* b = up + (static_cast<std::uint64_t>(s * hidden + fb * 128U + tid) * H::rank_blocks + j) * 34U;
#pragma unroll
                for (unsigned k = 0; k < 32U; ++k) weights[k] = static_cast<_Float16>(hcw_q8_value(b, k));
            }
#pragma unroll
            for (unsigned q = 0; q < Form::low_loads; ++q) {
                const unsigned at = row0 + Form::low_row(tid, q);
                const unsigned r = at < rows.count ? at : rows.count - 1U;
                lows[q] = *reinterpret_cast<const LowVector*>(low16 + static_cast<std::uint64_t>(r) * H::rank + j * 32U +
                    Form::low_chunk(tid) * 8U);
            }
        };
        // Preload form: stage j's one 16-byte stream-input vector (CTA vector j of this thread), issued after the stage's
        // up and low loads and held as one vector value until the next stage's LDS writes. One value, not an array: an
        // array of them was a second stack object beside `packed` (the 80 bytes above).
        [[maybe_unused]] LowValue input_vector;
        [[maybe_unused]] const auto load_input = [&](unsigned j) {
            if constexpr (Form::preload) {
                const unsigned at = row0 + Form::input_row(tid, j);
                const auto* input = wide_row(rows.recompute_input, rows.recompute_stride, at < rows.count ? at : rows.count - 1U);
                input_vector = *reinterpret_cast<const LowValue*>(input + s * hidden + fb * 128U +
                    Form::input_chunk(tid) * Form::input_vector_halves);
            }
        };
        load(0U);
        if constexpr (Form::preload) load_input(0U);
        for (unsigned j = 0; j < H::rank_blocks; ++j) {
            const unsigned buffer = Form::b_buffers == 2U ? j & 1U : 0U;
            // Previous stage's readers must finish before overwriting the lows.
            if constexpr (Form::lds_barrier) ::strix::core::lds_barrier();
            else __syncthreads();
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                if constexpr (Form::preload) {
                    *reinterpret_cast<UpVector*>(bs[buffer] + tid * Pitch + q * 8U) = packed[q];
                } else {
                    uint4 word;
                    if constexpr (Form::packed_up) word = packed[q];
                    else __builtin_memcpy(&word, weights + q * 8U, 16U);
                    *reinterpret_cast<uint4*>(bs[buffer] + tid * Pitch + q * 8U) = word;
                }
            }
#pragma unroll
            for (unsigned q = 0; q < Form::low_loads; ++q)
                *reinterpret_cast<LowVector*>(as + Form::low_row(tid, q) * Pitch + Form::low_chunk(tid) * 8U) = lows[q];
            if constexpr (Form::preload) {
                // Last of the stage's LDS writes (its load was issued last), so the up and low writes need not wait
                // for it. Every stage slot is written once per stream, before the stream's last stage barrier.
                if (Form::input_due(j, H::rank_blocks)) {
                    std::uint16_t* const input_stage = qpf2k_hc_out16_input_stage<Form::input_halves>();
                    *reinterpret_cast<LowValue*>(input_stage + Form::input_half(Form::input_row(tid, j),
                        Form::input_chunk(tid) * Form::input_vector_halves)) = input_vector;
                }
            }
            if constexpr (Form::lds_barrier) ::strix::core::lds_barrier();
            else __syncthreads();
            if (j + 1U < H::rank_blocks) load(j + 1U);
            if constexpr (Form::preload) {
                if (j + 1U < H::rank_blocks && Form::input_due(j + 1U, H::rank_blocks)) load_input(j + 1U);
            }
#pragma unroll
            for (unsigned h = 0; h < 2U; ++h) {
                // Row tiles 0 and 1 keep the incumbent's own statements (its register allocation follows them).
                const hcw_v16h a0 = hcw_lds_fragment(as + (lane % 16U) * Pitch + h * 16U);
                const hcw_v16h a1 = hcw_lds_fragment(as + (16U + lane % 16U) * Pitch + h * 16U);
                hcw_v16h a[RT > 2U ? RT - 2U : 1U];
#pragma unroll
                for (unsigned t = 2U; t < RT; ++t) a[t - 2U] = hcw_lds_fragment(as + (t * 16U + lane % 16U) * Pitch + h * 16U);
#pragma unroll
                for (unsigned c = 0; c < 2U; ++c) {
                    const hcw_v16h b = hcw_lds_fragment(bs[buffer] + (wave * 32U + c * 16U + lane % 16U) * Pitch + h * 16U);
                    acc[0][c] = hcw_wmma(a0, b, acc[0][c]);
                    acc[1][c] = hcw_wmma(a1, b, acc[1][c]);
#pragma unroll
                    for (unsigned t = 2U; t < RT; ++t) acc[t][c] = hcw_wmma(a[t - 2U], b, acc[t][c]);
                    // Bound live LDS fragments; this emits no device instruction
                    // and leaves each accumulator's ascending K16 chain intact.
                    if constexpr (RT == 2U) asm volatile("" : "+v"(acc[0][c]), "+v"(acc[1][c]) :: "memory");
                    else asm volatile("" : "+v"(acc[0][c]), "+v"(acc[1][c]), "+v"(acc[2][c]), "+v"(acc[3][c]) :: "memory");
                }
            }
        }
        if constexpr (Recompute) {
            using Stage = ::strix::core::hc::Out16Vec8Stage;
            static_assert(sizeof(bs[0]) >= Stage::bytes, "bs[0] LDS must hold the 32 x 144 BF16 vec8 staging tile");
            if constexpr (RT == 2U) {
                // Every stream load and inverse read is issued before the first pinned multiply. The pinned operations
                // are ordering points: loads interleaved with them were each waited for alone (one memory latency per
                // value).
                unsigned raw[RT][2][8];
                float inverse[RT][8];
                const bool staged = Vec8 && Stage::aligned_for_vec8(reinterpret_cast<std::uintptr_t>(rows.recompute_input),
                                                                    rows.recompute_stride, hidden);
                if (staged) {
                    const unsigned vec_feat0 = fb * Stage::features + Stage::load_feature0(tid);
#pragma unroll
                    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e)
                            inverse[t][e] = qpf2k_hc_padded_inverse(as, Pitch, Stage::read_row(t, e, lane), s);
                    // All waves must finish reading bs[] from the WMMA loop before reusing bs[0] for staging.
                    __syncthreads();
                    auto* stage_u16 = reinterpret_cast<std::uint16_t*>(bs[0]);
                    const unsigned stage_feat0 = Stage::load_feature0(tid);
                    // Each vector goes from its global load to its LDS slot. Holding the four of them in an array
                    // across the barrier put them in scratch (80 bytes, gfx1151 ISA); the loads are still independent.
#pragma unroll
                    for (unsigned q = 0; q < Stage::iters; ++q) {
                        const unsigned r_local = Stage::load_row(tid, q);
                        const auto* input = wide_row(rows.recompute_input, rows.recompute_stride, min(row0 + r_local, rows.count - 1U));
                        *reinterpret_cast<uint4*>(stage_u16 + r_local * Stage::pitch + stage_feat0) =
                            *reinterpret_cast<const uint4*>(input + s * hidden + vec_feat0);
                    }
                    __syncthreads();
#pragma unroll
                    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const unsigned at = Stage::read_row(t, e, lane);
#pragma unroll
                            for (unsigned c = 0; c < 2U; ++c)
                                raw[t][c][e] = stage_u16[at * Stage::pitch + Stage::read_feature(wave, c, lane)];
                        }
                } else {
#pragma unroll
                    for (unsigned t = 0; t < RT; ++t)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const unsigned at = Stage::read_row(t, e, lane);
                            inverse[t][e] = qpf2k_hc_padded_inverse(as, Pitch, at, s);
                            const auto* input = wide_row(rows.recompute_input, rows.recompute_stride, min(row0 + at, rows.count - 1U));
#pragma unroll
                            for (unsigned c = 0; c < 2U; ++c) raw[t][c][e] = input[s * hidden + feature0 + c * 16U];
                        }
                }
#pragma unroll
                for (unsigned t = 0; t < RT; ++t)
#pragma unroll
                    for (unsigned c = 0; c < 2U; ++c)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const float nv = qpf2k_mul(qpf2k_mul(inverse[t][e], __uint_as_float(raw[t][c][e] << 16U)), norm_weight[c]);
                            mixed[t][c][e] += nv * sigmoid(acc[t][c][e]);
                        }
            } else {
                // The 64-row CTA: one row tile at a time, through an opaque lane (qpf2k_hc_out16_row_lane). Its 64
                // accumulator and 64 mixed registers leave room for one tile's 16 raw values, 8 inverses and 8 row
                // pointers; all four tiles in flight took 688..752 bytes of scratch (gfx1151 ISA). Within a tile the
                // loads are still issued before the first pinned multiply. Vec8 is a 32-row form (static_assert above).
#pragma unroll
                for (unsigned t = 0; t < RT; ++t) {
                    const unsigned ln = qpf2k_hc_out16_row_lane<(RT > 2U)>(lane);
                    unsigned raw[2][8];
                    float inverse[8];
                    if constexpr (Form::preload) {
                        // The stream's rows are already in the input stage (written by this stream's K loop and
                        // ordered by its last stage barrier): the same uint16 bits, read from LDS.
                        const std::uint16_t* const input_stage = qpf2k_hc_out16_input_stage<Form::input_halves>();
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const unsigned at = Stage::read_row(t, e, ln);
                            inverse[e] = qpf2k_hc_padded_inverse(as, Pitch, at, s);
#pragma unroll
                            for (unsigned c = 0; c < 2U; ++c) raw[c][e] = input_stage[Form::input_half(at, Form::acc_feature(wave, c, ln))];
                        }
                    } else {
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const unsigned at = Stage::read_row(t, e, ln);
                            inverse[e] = qpf2k_hc_padded_inverse(as, Pitch, at, s);
                            const auto* input = wide_row(rows.recompute_input, rows.recompute_stride, min(row0 + at, rows.count - 1U));
#pragma unroll
                            for (unsigned c = 0; c < 2U; ++c) raw[c][e] = input[s * hidden + feature0 + c * 16U];
                        }
                    }
#pragma unroll
                    for (unsigned c = 0; c < 2U; ++c)
#pragma unroll
                        for (unsigned e = 0; e < 8U; ++e) {
                            const float nv = qpf2k_mul(qpf2k_mul(inverse[e], __uint_as_float(raw[c][e] << 16U)), norm_weight[c]);
                            mixed[t][c][e] += nv * sigmoid(acc[t][c][e]);
                        }
                }
            }
        } else
#pragma unroll
        for (unsigned t = 0; t < RT; ++t) {
            const unsigned ln = qpf2k_hc_out16_row_lane<(RT > 2U)>(lane);
#pragma unroll
            for (unsigned c = 0; c < 2U; ++c)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const unsigned r = row0 + t * 16U + 2U * e + ln / 16U;
                    const unsigned index = s * hidden + feature0 + c * 16U;
                    const float nv = qpf2k_hc_normalized<Recompute>(rows,
                        r < rows.count ? r : (Recompute ? rows.count - 1U : 0U), index,
                        Recompute ? qpf2k_hc_padded_inverse(as, Pitch, t * 16U + 2U * e + ln / 16U, s) : 0.0F,
                        norm_weight[c]);
                    mixed[t][c][e] += nv * sigmoid(acc[t][c][e]);
                }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < RT; ++t) {
        const unsigned ln = qpf2k_hc_out16_row_lane<(RT > 2U)>(lane);
#pragma unroll
        for (unsigned c = 0; c < 2U; ++c)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = row0 + t * 16U + 2U * e + ln / 16U;
                if (r < rows.count)
                    store_activation(&wide_row(static_cast<Storage*>(rows.output), rows.output_stride, r)[feature0 + c * 16U], mixed[t][c][e] / static_cast<float>(G::streams));
            }
    }
}
