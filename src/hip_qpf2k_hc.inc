// STRIX_QPF2K_HC=1 (fast prefill profile, default off): faster forms of the prefill HC row kernels, bitwise equal
// to the ones they replace (same FP32 operations on the same values in the same order).
//
// Parts (STRIX_QPF2K_HC_MASK, default all):
//  bit 0  lane-chain output: the coefficients scale * code of the up weights are formed once per call by a pack kernel
//         (the same FP32 product the output kernel forms in the loop) and read as one float4 per rank step and lane;
//         the rows' low values (SGPR operands) are double-buffered so a scalar-load wait covers the previous step only.
//         Same chains (k ascending, gate = fma(low, coefficient, gate) via hc_wide2_output_step) and the same epilogue.
//  bit 1  inject + HC norm: an inject rows step followed by the HC step that reads its streams runs as one kernel that
//         writes the streams and the normalized rows (no second read of the streams).
//  bit 2  MoE combine + inject + HC norm: the same with the combine before the inject (combined row also written).
//  bit 3  low projection (WMMA): the same kernel with the next-but-one stage's global loads in a second register set.
//  bit 8  in the combine + inject + recompute fold, wave 0 shares the combined BF16 row through LDS.
// STRIX_QPF2K_HC_OUTPUT3=1 (with STRIX_QPF2K_HC=1, any mask; wins over bit 0): lane-chain output v3, the base kernel's
//         arithmetic with the low values prefetched by vector loads, a 16-step rank loop and a pipelined epilogue.
// STRIX_QPF2K_HC_CHECK=1: every replaced launch also runs the original kernels and compares every written byte.

unsigned qpf2k_hc_mask() {
    static const unsigned mask = [] {
        const char* on = ::strix::qpf2k::raw("STRIX_QPF2K_HC");
        if (!on || on[0] != '1') return 0U;
        const char* m = ::strix::qpf2k::raw("STRIX_QPF2K_HC_MASK");
        return m ? static_cast<unsigned>(std::strtoul(m, nullptr, 0)) : 0xffU;
    }();
    return qpf2k::suppressed(qpf2k::Item::hc) ? 0U : mask;
}
bool qpf2k_hc_check() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_CHECK", false);
    return on;
}

// Recompute route (the norm stores only the stream inverses; the projection and the output rebuild the normalized
// values, byte-identical): STRIX_QPF2K_HC_RECOMPUTE_NORM=0 restores the FP32 normalized image, =1 admits the route on
// every eligible output form. Unset: on with the WMMA output (out16), where the HC step of 8,192 rows measured
// 8.29 -> 7.19 ms with the mirrored 20480-byte stream pitch (8.33 -> 6.12 ms with a non-aliasing pitch); the lane-chain
// output forms keep the image (not measured there).
unsigned qpf2k_hc_recompute_norm_mode() {
    static const unsigned mode =
        qpf2k::hc_recompute_norm_mode(strix::envcfg::text("STRIX_QPF2K_HC_RECOMPUTE_NORM"));
    return mode;
}
// Stream rows whose pitch is a multiple of 4096 bytes alias when a block reads many rows at the same column (what the
// recompute consumers do): measured 6.1 -> 10.5 ms per 8,192-row HC step at pitch 20480 / 24576 / 32768 against 20608.
// For such rows the folded inject + norm also stores the stream row it forms into the first 20480 bytes of the row in
// the normalized workspace (pitch 42240, unused by this route below the low values) and the consumers read that copy.

void qpf2k_hc_recompute_witness() {
    static std::once_flag once;
    std::call_once(once, [] { std::fprintf(stderr, "HC normalized recompute: ON (byte-identical)\n"); });
}

// Each (row, stream) inverse is fetched once per CTA, including clamped tail rows.
// Output3 needs 512 bytes. The matrix kernels use their existing K32/Pitch40
// staging padding: four FP32 inverses fit exactly in each row's eight spare halves.
template <unsigned R, unsigned Threads>
__device__ __forceinline__ void qpf2k_hc_load_inverse(const HyperWideRows& rows, float* inverse, unsigned row0) {
    for (unsigned i = threadIdx.x; i < R * 4U; i += Threads)
        inverse[i] = rows.recompute_inverse[4ULL * min(row0 + i / 4U, rows.count - 1U) + i % 4U];
    __syncthreads();
}

template <unsigned R, unsigned Threads>
__device__ __forceinline__ void qpf2k_hc_load_padded_inverse(const HyperWideRows& rows,
    _Float16* staging, unsigned pitch, unsigned row0) {
    for (unsigned i = threadIdx.x; i < R * 4U; i += Threads)
        *reinterpret_cast<float*>(staging + (i / 4U) * pitch + 32U + 2U * (i % 4U)) =
            rows.recompute_inverse[4ULL * min(row0 + i / 4U, rows.count - 1U) + i % 4U];
    __syncthreads();
}

__device__ __forceinline__ float qpf2k_hc_padded_inverse(const _Float16* staging, unsigned pitch, unsigned row, unsigned s) {
    return *reinterpret_cast<const float*>(staging + row * pitch + 32U + 2U * s);
}

template <bool Recompute>
__device__ __forceinline__ float qpf2k_hc_normalized(const HyperWideRows& rows, unsigned row, std::uint64_t index,
    float inverse, float weight) {
    if constexpr (Recompute) {
        const auto* input = wide_row(rows.recompute_input, rows.recompute_stride, row);
        const float value = __uint_as_float(static_cast<unsigned>(input[index]) << 16U);
        return qpf2k_mul(qpf2k_mul(inverse, value), weight);
    } else return wide_row(rows.normalized, rows.normalized_stride, row)[index];
}

// Check mode: `rows` rows of `bytes` bytes, one `stride` apart, copied to the host after the stream drains.
std::vector<unsigned char> qpf2k_snapshot_rows(const void* base, std::uint64_t stride, std::uint64_t bytes, std::uint32_t rows,
    hipStream_t stream) {
    std::vector<unsigned char> out(bytes * rows);
    check_hip(hipStreamSynchronize(stream), "qpf2k HC check synchronize");
    check_hip(hipMemcpy2D(out.data(), bytes, base, stride, bytes, rows, hipMemcpyDeviceToHost), "qpf2k HC check copy");
    return out;
}
void qpf2k_compare(const char* what, const std::vector<unsigned char>& reference, const std::vector<unsigned char>& candidate,
    std::uint32_t rows) {
    std::uint64_t differ = 0, first = UINT64_MAX;
    for (std::uint64_t i = 0; i < reference.size(); ++i)
        if (reference[i] != candidate[i]) { ++differ; if (first == UINT64_MAX) first = i; }
    std::fprintf(stderr, "qpf2k HC check %s: rows %u bytes %llu differ %llu first %lld\n", what, rows,
        static_cast<unsigned long long>(reference.size()), static_cast<unsigned long long>(differ),
        first == UINT64_MAX ? -1LL : static_cast<long long>(first));
    if (differ || reference.size() != candidate.size()) throw std::runtime_error(std::string("qpf2k HC check: ") + what + " differs");
}

// ---- bit 0: lane-chain output over packed coefficients ----
// coef[k * hidden + f] = (c_0, c_1, c_2, c_3), c_s = scale_s * float(code_s): stream s's up row s * hidden + f, Q8_0
// block k / 32, code k % 32. The output kernel forms scale[s] * (float(code ^ 0x80) - 128.0F), the same exact integer
// value times the same scale, rounded once: equal bits.
__global__ __launch_bounds__(256) void qpf2k_hc_pack_coef_kernel(const unsigned char* __restrict__ up, float4* __restrict__ coef,
    std::uint32_t hidden) {
    const unsigned index = blockIdx.x * 256U + threadIdx.x;
    constexpr unsigned kBlocks = HcwGeometry::rank_blocks;  // fast-path geometry only (packed-coefficient output)
    if (index >= hidden * kBlocks) return;
    const unsigned f = index % hidden, b = index / hidden;
    const unsigned char* block[4];
    float scale[4];
#pragma unroll
    for (unsigned s = 0; s < 4U; ++s) {
        block[s] = up + (static_cast<std::uint64_t>(s) * hidden + f) * (kBlocks * 34U) + b * 34U;
        scale[s] = __half2float(__ushort_as_half(static_cast<unsigned short>(block[s][0] | (block[s][1] << 8U))));
    }
#pragma unroll 4
    for (unsigned k = 0; k < 32U; ++k) {
        float c[4];
#pragma unroll
        for (unsigned s = 0; s < 4U; ++s) c[s] = scale[s] * static_cast<float>(static_cast<signed char>(block[s][2U + k]));
        coef[static_cast<std::uint64_t>(b * 32U + k) * hidden + f] = make_float4(c[0], c[1], c[2], c[3]);
    }
}
// One coefficient buffer per stream (13.1 MB; launches on one stream are ordered).
float4* qpf2k_hc_coef_scratch(hipStream_t stream) {
    static std::mutex mutex;
    static std::map<hipStream_t, float4*> pools;
    const std::lock_guard lock(mutex);
    auto& p = pools[stream];
    if (!p) {
        void* q = nullptr;
        if (hipMalloc(&q, std::uint64_t{HcwGeometry::rank} * HcwGeometry::hidden * sizeof(float4)) != hipSuccess)
            throw std::runtime_error("qpf2k HC: coefficient scratch allocation failed");
        p = static_cast<float4*>(q);
    }
    return p;
}

// 32 rows per wave, lane = feature; block = 4 waves (128 features) of one 32-row group (row groups fastest in the grid,
// as wide2_hyper_output_kernel<Storage, 32, true>). Each rank step: wait for its 32 low values (requested one step
// earlier), request the next step's, run the step on the coefficients loaded A steps earlier.
// Blocked (v2, the engine's form): the coefficients of a block of A rank steps are loaded together into one register
// buffer (ext_vector_type, not float4 structs) at the start of the previous block and copied to the working buffer at
// the block boundary: one vmcnt wait per A steps for loads issued A steps earlier (the base kernel's structure for its
// Q8 codes). v1 (Blocked false: a ring of A per-step look-ahead loads, skipped past the end) and the clamped ring made
// the compiler rotate the ring through copies behind a full vmcnt drain every iteration (t2c: v1 6.98 ms vs 4.60 ms;
// a clamped ring of 8 also spilled SGPRs). The chains, operands and epilogue are the same in every form.
constexpr unsigned kQpf2kCoefAhead = 8U;
template <typename Storage, unsigned A = kQpf2kCoefAhead, bool Blocked = true>
__global__ __launch_bounds__(128) void qpf2k_hc_output_kernel(HyperWideRows rows, const float4* __restrict__ coef, std::uint32_t hidden) {
    constexpr unsigned R = 32U, S = kWideStreams, K = HcwGeometry::rank;
    static_assert(K % A == 0U && A % 2U == 0U);
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, row0 = blockIdx.x * R;
    const std::uint64_t feature = (static_cast<std::uint64_t>(blockIdx.y) * 4U + wave) * 32U + lane;
    using ConstantFloat = const __attribute__((address_space(4))) float;
    auto* low_t = reinterpret_cast<ConstantFloat*>(reinterpret_cast<std::uintptr_t>(rows.low_t + row0));
    const std::uint32_t pitch = rows.low_t_pitch;
    const float4* cp = coef + feature;
    float g[S * R];
#pragma unroll
    for (unsigned i = 0; i < S * R; ++i) g[i] = 0.0F;
    typedef float qf4 __attribute__((ext_vector_type(4)));
    const auto gload = [&](unsigned k) {
        return *reinterpret_cast<const __attribute__((address_space(1))) qf4*>(
            reinterpret_cast<std::uintptr_t>(cp + static_cast<std::uint64_t>(k) * hidden));
    };
    if constexpr (Blocked) {
        float la[R], lb[R];
#pragma unroll
        for (unsigned t = 0; t < R; ++t) la[t] = low_t[t];
        qf4 nx[A];
#pragma unroll
        for (unsigned j = 0; j < A; ++j) nx[j] = gload(j);
        for (unsigned k0 = 0; k0 < K; k0 += A) {
            qf4 cu[A];
#pragma unroll
            for (unsigned j = 0; j < A; ++j) cu[j] = nx[j];
            // Unconditional: the last block reloads itself (never used), so the loop body has no branch.
            const unsigned kn = k0 + A < K ? k0 + A : K - A;
#pragma unroll
            for (unsigned j = 0; j < A; ++j) nx[j] = gload(kn + j);
#pragma unroll
            for (unsigned j = 0; j < A; j += 2U) {
#pragma unroll
                for (unsigned h = 0; h < 2U; ++h) {
                    const unsigned k = k0 + j + h;
                    float (&cur)[R] = h ? lb : la;
                    float (&next)[R] = h ? la : lb;
                    // lgkmcnt(0): the current step's low values (the only scalar loads in flight).
                    __builtin_amdgcn_s_waitcnt(0xfc07);
                    const unsigned kl = k + 1U < K ? k + 1U : K - 1U;
#pragma unroll
                    for (unsigned t = 0; t < R; ++t) next[t] = low_t[static_cast<std::uint64_t>(kl) * pitch + t];
                    const qf4 v = cu[j + h];
                    hc_wide2_output_step(g, v.x, v.y, v.z, v.w, cur);
                }
            }
        }
    } else {
    float4 c[A];
#pragma unroll
    for (unsigned a = 0; a < A; ++a) c[a] = cp[static_cast<std::uint64_t>(a) * hidden];
    float la[R], lb[R];
#pragma unroll
    for (unsigned t = 0; t < R; ++t) la[t] = low_t[t];
    const auto step = [&](unsigned k, float (&cur)[R], float (&next)[R], unsigned slot) {
        // lgkmcnt(0): the current step's low values (the only scalar loads in flight).
        __builtin_amdgcn_s_waitcnt(0xfc07);
        if (k + 1U < K) {
#pragma unroll
            for (unsigned t = 0; t < R; ++t) next[t] = low_t[static_cast<std::uint64_t>(k + 1U) * pitch + t];
        }
        const float4 v = c[slot];
        if (k + A < K) c[slot] = cp[static_cast<std::uint64_t>(k + A) * hidden];
        hc_wide2_output_step(g, v.x, v.y, v.z, v.w, cur);
    };
    for (unsigned k = 0; k < K; k += A) {
#pragma unroll
        for (unsigned j = 0; j < A; j += 2U) {
            step(k + j, la, lb, j);
            step(k + j + 1U, lb, la, j + 1U);
        }
    }
    }
#pragma unroll
    for (unsigned t = 0; t < R; ++t) {
        if (row0 + t >= rows.count) break;
        float mixed = 0.0F;
        const auto* normalized = wide_row(rows.normalized, rows.normalized_stride, row0 + t);
#pragma unroll
        for (unsigned s = 0; s < S; ++s)
            mixed += normalized[static_cast<std::uint64_t>(s) * hidden + feature] * sigmoid(g[4U * t + s]);
        store_activation(&wide_row(static_cast<Storage*>(rows.output), rows.output_stride, row0 + t)[feature],
            mixed / static_cast<float>(S));
    }
}

// ---- output v3 (STRIX_QPF2K_HC=1 + STRIX_QPF2K_HC_OUTPUT3=1, opt-in, independent of the mask) ----
// wide2_hyper_output_kernel<Storage, 32, true> with the same value for everything it computes: the Q8 code words (same
// 36-byte fetch one block ahead, same alignbyte / xor), the coefficient RN(scale * (float(byte) - 128)), the low values as
// SGPR operands (two rank steps per scalar-load wait, same addresses), hc_wide2_output_step (k ascending), and the
// epilogue's expression on the same normalized values. Only the schedule and the instruction selection change:
//  (1) low values prefetched A blocks (of 32 rank steps) ahead by vector loads: at the start of block b, two global loads
//      per wave touch the 32 x 128 bytes the scalar loads of block b + A will read (lane i: step 32 (b + A) + i / 2 (+16 for
//      the second load), byte 64 (i % 2) of the row group's 128-byte segment), so those scalar loads find the lines in
//      the shader array's cache / L2 instead of MALL/DRAM. t1 (base): 64 % of wave time in s_waitcnt, ~800-1,100 cycles
//      per two-step scalar round trip at 5 waves/SIMD. The prefetch registers are consumed (empty asm use) A blocks after
//      their load, so the compiler's in-order vmcnt waits for them are free and no load is unaccounted. (Rev 2's per-step
//      ring cost two VALU address adds per step and made the block-end vmcnt(0) wait for a one-step-old load.)
//  (2) the rank loop runs U (16 or 32) steps per iteration with static code-word indices (no per-4-step rotation), and the
//      byte goes to FP32 with v_cvt_f32_ubyteN (asm: the compiler otherwise forms int(byte) - 128 and v_cvt_f32_i32, four
//      issue slots per coefficient; float(byte) - 128 is the same exact integer, then the same single-rounding multiply).
//  (3) epilogue: the normalized values of rows t + P are loaded (global, clamped row index, unconditional) while row t is
//      mixed; the base issued each row's four loads after the previous row's store (32 serialized round trips per wave).
// A = 0: no prefetch, P = 0: the base epilogue (attribution forms).
template <unsigned B> __device__ __forceinline__ float qpf2k_cvt_ubyte(unsigned w) {
    float f;
    if constexpr (B == 0U) STRIX_HIP_RDNA3_ASM(asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(f) : "v"(w)));
    else if constexpr (B == 1U) STRIX_HIP_RDNA3_ASM(asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(f) : "v"(w)));
    else if constexpr (B == 2U) STRIX_HIP_RDNA3_ASM(asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(f) : "v"(w)));
    else STRIX_HIP_RDNA3_ASM(asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(f) : "v"(w)));
    return f;
}
__device__ __forceinline__ float qpf2k_cvt_ubyte(unsigned w, unsigned b) {
    switch (b) {  // b is a constant after unrolling
    case 0U: return qpf2k_cvt_ubyte<0U>(w);
    case 1U: return qpf2k_cvt_ubyte<1U>(w);
    case 2U: return qpf2k_cvt_ubyte<2U>(w);
    default: return qpf2k_cvt_ubyte<3U>(w);
    }
}
bool qpf2k_hc_output3() {
    static const bool on = ::strix::qpf2k::flag("STRIX_QPF2K_HC_OUTPUT3", false);
    return on && !qpf2k::suppressed(qpf2k::Item::hc_output3) && qpf2k_hc_mask() != 0U;
}
// STRIX_QPF2K_HC_OUTPUT3_BAND (0 default, 1..8, 12, 16, 24, 32, 48, 64): CTA permutation only; identical chains/epilogue.
constexpr bool qpf2k_hc_output3_band_valid(unsigned band) {
    return band <= 8U || band == 12U || band == 16U || band == 24U || band == 32U || band == 48U || band == 64U;
}
unsigned qpf2k_hc_output3_band() {
    static const unsigned band = [] {
        const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_HC_OUTPUT3_BAND");
        if (!v || !*v) return 0U;
        unsigned value = 0U;
        for (; *v; ++v) {
            if (*v < '0' || *v > '9') return 0U;
            value = value * 10U + static_cast<unsigned>(*v - '0');
            if (value > 64U) return 0U;  // Bound every step, including arbitrarily long inputs.
        }
        return qpf2k_hc_output3_band_valid(value) ? value : 0U;
    }();
    return qpf2k::suppressed(qpf2k::Item::hc_output3_band) ? 0U : band;
}
// STRIX_QPF2K_HC_LOWBAND (decoder default 3 through qpf2k defaults; decimal 0..3, anything else = 0), with the qpf2k projection (mask bit 3) and output v3
// band 16 (the defaults); same values, same chains, only where the low values are stored:
//  bit 0  the projection writes low_t in 512-row bands, low_t[(r / 512) * 320 * 512 + k * 512 + r % 512]: the output's rank
//         stride is 2 KiB instead of the padded row count times 4 bytes (32 KiB at 8192 rows). A band-16 CTA's 32 rows lie in
//         one 512-row band (row0 % 32 == 0), so each step's 32 values stay contiguous (one 128-byte segment) as before.
//  bit 1  the projection skips the FP16 low copy (low16), read only by the WMMA output (STRIX_HCW_OUTPUT=2) and check mode.
// Declines (old layout and stores) under STRIX_QPF2K_HC_CHECK, FP16 normalized rows, norm-free rows, other projection or
// output forms. Calls of at most 512 padded rows keep the old low_t layout (bit 0 only: one band, the layouts coincide up to
// the pitch); bit 1 still applies to them.
constexpr std::uint32_t kQpf2kLowBandRows = 512U;
unsigned qpf2k_hc_lowband() {
    static const unsigned mode = [] {
        const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_HC_LOWBAND");
        if (!v || !v[0] || v[1] || v[0] < '0' || v[0] > '3') return 0U;
        return static_cast<unsigned>(v[0] - '0');
    }();
    return !qpf2k::suppressed(qpf2k::Item::hc_lowband) && qpf2k_hc_mask() != 0U ? mode : 0U;
}
template <class G = HcwGeometry>
__device__ __forceinline__ std::uint64_t qpf2k_low_band_index(std::uint32_t k, std::uint32_t r) {
    return static_cast<std::uint64_t>(r / kQpf2kLowBandRows) * (G::rank * kQpf2kLowBandRows) + k * kQpf2kLowBandRows +
        r % kQpf2kLowBandRows;
}
// Bulk scalar-cache prefetch (Q > 0): one s_load_b32 per 64-byte line of the low values of Q rank steps, into a dummy SGPR
// that is consumed only after the next compiler-inserted lgkmcnt(0) (which waits for every scalar load in flight); s[100:101]
// is a clobbered scratch pair for the running step address. The values are never used.
#define QPF2K_SQC_STEP "s_load_b32 %0, s[100:101], 0x0\n\t" "s_load_b32 %0, s[100:101], 0x40\n\t" "s_add_u32 s100, s100, %3\n\t" "s_addc_u32 s101, s101, 0\n\t"

// In the engine the HC up weights sit in the fine-grained registered model range (MTYPE UC, hip_model_residency.cpp D-028), so
// each of the 256 row groups of an 8192-row call re-reads its feature block's weights from DRAM (943 MB per call) instead of
// L2 (t2 trace: base 5,346 us vs v3 5,292 us per 8192-row call in-engine, while the cached-weight bench gives 4.4 vs 4.1 ms).
// STRIX_QPF2K_HC_UPCOPY (default on with STRIX_QPF2K_HC_OUTPUT3): one device byte copy of the site's 3.5 MB of up weights per
// call into a cached per-stream scratch, read by the output kernel; the bytes are identical.
// STRIX_QPF2K_HC_UPCOPY_BASE=1 (with STRIX_QPF2K_HC=1): the base lane-chain output reads the copy too (attribution arm).
// STRIX_QPF2K_HC_LOW32 (default 0 = skip): an out16 projection without low_t or the check mode stops writing the 1,280-byte
// FP32 low tail of each row (LowMode bit 2), which nothing in that call reads (97 sites x 1.25 KiB per row: 1.02 GB per
// 8192-row block). =1 keeps the store (rollback). STRIX_QPF2K_HC_LOW32_POISON=1 (census seam): the out16 call fills the
// tail with NaN after the projection, so any later reader would change the final hash.
bool qpf2k_hc_low32_skip() {
    static const bool keep = strix::envcfg::flag("STRIX_QPF2K_HC_LOW32", false);
    return !keep;
}
bool qpf2k_hc_low32_poison() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_LOW32_POISON", false);
    return on;
}
bool qpf2k_hc_upcopy() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_UPCOPY", true);
    return on;
}
bool qpf2k_hc_upcopy_base() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_UPCOPY_BASE", false);
    return on && qpf2k_hc_mask() != 0U;
}
__global__ __launch_bounds__(256) void qpf2k_hc_up_copy_kernel(const uint4* __restrict__ from, uint4* __restrict__ to, std::uint64_t n) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i < n) to[i] = from[i];
}
// The copy is a kernel on the call's stream (no copy-engine path or host staging). Declines (returns the original
// pointer, same bytes read): during stream capture, for unaligned sizes/pointers, below kQpf2kUpCopyMinRows rows (t2
// trace: at 32 rows v3 alone already beats the base, 55 vs 79 us, and a 3.5 MB copy would cost about as much as the
// call), and when no scratch fits.
constexpr std::uint32_t kQpf2kUpCopyMinRows = 256U;
// One scratch image of the largest up weight an HC output site reads (streams x hidden Q8_0 rows of rank codes, over
// the prompt WMMA geometries and the default HC geometry). It is a prefill pool like the other HC scratch: reserved at
// owner setup (reserve_hyper_mix_prefill_pools) so the first prompt of at least kQpf2kUpCopyMinRows rows does not
// allocate inside its timed prefill, and shared under the pool contract (one scheduler orders its launches: a site's
// copy is consumed by its output kernel before the next site rewrites it).
template <class... Gs>
constexpr std::uint64_t qpf2k_hc_up_copy_capacity(::strix::core::hc::GeometryList<Gs...>) {
    const auto bytes = [](std::uint64_t streams, std::uint64_t hidden, std::uint64_t rank_blocks) {
        return streams * hidden * rank_blocks * 34U;
    };
    std::uint64_t m = bytes(HcwGeometry::streams, HcwGeometry::hidden, HcwGeometry::rank_blocks);
    ((m = bytes(Gs::streams, Gs::hidden, Gs::rank_blocks) > m ? bytes(Gs::streams, Gs::hidden, Gs::rank_blocks) : m), ...);
    return m;
}
// STRIX_QPF2K_HC_UPCOPY_SETUP=0 restores the first-use allocation (the comparison arm of the cold-start probe).
bool qpf2k_hc_up_copy_setup() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_HC_UPCOPY_SETUP", true);
    return on;
}
HipPrefillPool& qpf2k_hc_up_copy_pool() {
    static HipPrefillPool pool;
    return pool;
}
std::atomic<std::uint64_t> qpf2k_hc_up_copy_counters[4]{};  // setup bytes, first-use allocations, their host us, declines
void qpf2k_hc_up_copy_reserve() {
    if (!qpf2k_hc_upcopy() || !qpf2k_hc_up_copy_setup()) return;
    const auto bytes = qpf2k_hc_up_copy_capacity(HcPromptGeometries{});
    if (!qpf2k_hc_up_copy_pool().get(bytes, "HC up-weight copy scratch", true, false, true)) {
        strix::profile::record_decline({"STRIX_QPF2K_HC_UPCOPY_SETUP", "1", "0", strix::profile::DeclineOrigin::memory, {},
                                        "HC up copy scratch: setup reservation of " + std::to_string(bytes) +
                                            " bytes (out of memory)"},
                                       std::cerr);
        return;
    }
    if (qpf2k_hc_up_copy_counters[0].exchange(bytes) != bytes)
        std::fprintf(stderr, "qpf2k HC up copy scratch: %llu bytes reserved at setup\n", static_cast<unsigned long long>(bytes));
}
const void* qpf2k_hc_up_copy(const void* up, std::uint64_t bytes, std::uint32_t rows, hipStream_t stream) {
    if (rows < kQpf2kUpCopyMinRows || bytes % 16U || reinterpret_cast<std::uintptr_t>(up) % 16U) return up;
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone) return up;
    auto& pool = qpf2k_hc_up_copy_pool();
    void* copy = pool.reserved(bytes);
    if (!copy) {
        // No setup reservation (setup off, or an owner without HC setup): allocate once at first use, at the full
        // capacity so every site fits, and report the host time it took. A failed allocation is not retried.
        static std::mutex mutex;
        static bool attempted = false;
        const std::lock_guard lock(mutex);
        if (!attempted && pool.empty()) {
            attempted = true;
            const auto capacity = std::max(bytes, qpf2k_hc_up_copy_capacity(HcPromptGeometries{}));
            const auto start = std::chrono::steady_clock::now();
            const bool ok = pool.get(capacity, "HC up-weight copy scratch", true, false, true) != nullptr;
            const auto us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count());
            qpf2k_hc_up_copy_counters[1].fetch_add(1U);
            qpf2k_hc_up_copy_counters[2].fetch_add(us);
            std::fprintf(stderr, "qpf2k HC up copy scratch: first-use allocation of %llu bytes %s in %llu us (rows %u)\n",
                static_cast<unsigned long long>(capacity), ok ? "done" : "declined", static_cast<unsigned long long>(us), rows);
            if (!ok)
                strix::profile::record_decline({"STRIX_QPF2K_HC_UPCOPY", "1", "0", strix::profile::DeclineOrigin::memory, {},
                                                "HC up copy scratch: first-use allocation of " + std::to_string(capacity) +
                                                    " bytes failed"},
                                               std::cerr);
        }
        copy = pool.reserved(bytes);
        if (!copy) {
            qpf2k_hc_up_copy_counters[3].fetch_add(1U);
            return up;
        }
    }
    const std::uint64_t n = bytes / 16U;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qpf2k_hc_up_copy_kernel, dim3(static_cast<unsigned>((n + 255U) / 256U)), dim3(256U), 0, stream,
        static_cast<const uint4*>(up), static_cast<uint4*>(copy), n);
    check_hip(hipGetLastError(), "qpf2k HC up weight copy launch");
    return copy;
}
// Shared literal body preserves the default kernel signature and launch; only the banded instances remap CTAs.
template <typename Storage, unsigned U = 16U, unsigned A = 1U, unsigned P = 8U, unsigned Q = 0U, bool Recompute = false>
__global__ __launch_bounds__(128) void qpf2k_hc_output3_kernel(HyperWideRows rows, const void* __restrict__ up, std::uint32_t hidden) {
    constexpr unsigned R = 32U, S = kWideStreams, kBlocks = HcwGeometry::rank_blocks, kRowBytes = kBlocks * 34U, Steps = 2U;
    static_assert(U == 16U || U == 32U);
    static_assert(A <= 2U);
    static_assert(P <= R);
    static_assert(Q == 0U || Q == 8U || Q == 16U);
    static_assert(Q == 0U || U % Q == 0U);
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, row0 = blockIdx.x * R;
    const std::uint64_t feature = (static_cast<std::uint64_t>(blockIdx.y) * kWide2OutputWaves + wave) * 32U + lane;
    const unsigned low0 = row0;
#include "strix/env_flags.hpp"
#include "hip_qpf2k_hc_output3_body.inc"
}

// LowBand (STRIX_QPF2K_HC_LOWBAND bit 0): the CTA's low values start at its row group's offset in the banded table (rank
// pitch rows.low_t_pitch = 512); the body's loads are otherwise unchanged.
template <typename Storage, unsigned Band, bool LowBand = false, bool Recompute = false>
__global__ __launch_bounds__(128) void qpf2k_hc_output3_band_kernel(HyperWideRows rows, const void* __restrict__ up, std::uint32_t hidden) {
    constexpr unsigned U = 16U, A = 1U, P = 8U, Q = 0U;
    constexpr unsigned R = 32U, S = kWideStreams, kBlocks = HcwGeometry::rank_blocks, kRowBytes = kBlocks * 34U, Steps = 2U;
    static_assert(Band != 0U && qpf2k_hc_output3_band_valid(Band));
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const unsigned groups = gridDim.x, features = gridDim.y, cta = blockIdx.x + groups * blockIdx.y;
    const unsigned base = cta / (Band * features) * Band, count = min(Band, groups - base), local = cta - base * features;
    // Within each band, visit its row groups for one feature tile, then the next feature tile (tail uses count).
    const unsigned row0 = (base + local % count) * R;
    const std::uint64_t feature = (static_cast<std::uint64_t>(local / count) * kWide2OutputWaves + wave) * 32U + lane;
    const unsigned low0 = LowBand ? static_cast<unsigned>(qpf2k_low_band_index(0U, row0)) : row0;
#include "hip_qpf2k_hc_output3_body.inc"
}


// ---- bit 3: HC low projection with the injection weights in the register prefetch ----
// hcw_projection_kernel<false, false> (FP32 normalized rows) with the same block shape (256 rows x 64 low outputs,
// 8 waves of 32 rows x 64 outputs = 2 x 4 WMMA tiles), the same operands (FP16 RNE of the FP32 normalized values, the
// packed FP16 down weights), the same per-accumulator WMMA order (stage ascending, h = 0, 1, tiles c = 0..3), the same
// injection chains (per row, 8 partials over k = 32 stage + 4 sub .. + 3 ascending, then the xor tree) and the same
// epilogue. Only the schedule changes: the global loads of stage s + Depth (rows, weights, injection weights) are
// issued right after stage s's barrier, so the injection weights no longer stall each stage.
// Depth (v2 = 1): the stage's loads (rows, weights AND injection weights) are issued one stage ahead, after the
// barrier, as the base kernel does for rows and weights; the base kernel loaded the injection weights inside the stage
// and waited for them at once (global_load_b128 + s_waitcnt vmcnt(0) per stage). Depth 2 (v1) kept two stages in
// registers; its 80 VGPRs made the compiler serialize the LDS fragment loads (ds_load pair, lgkmcnt(0), 2 WMMA)
// (t2c: 3.67 ms vs 2.94 ms).
// LowMode (STRIX_QPF2K_HC_LOWBAND): bit 0 low_t in 512-row bands, bit 1 no low16 stores; the stored values are unchanged.
// Bit 2 (qpf2k_hc_low32_skip(), out16 calls only): no FP32 low tail normalized[kHcwWidth + col]. Its readers are the FP32
// outputs (lane-chain / tiled / persist) and the check snapshot, none of which an out16 call runs; low16 is unchanged.
template <unsigned Depth, unsigned LowMode = 0U, bool Recompute = false, class G = HcwGeometry>
__global__ __launch_bounds__(256) void qpf2k_hc_projection_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16) {
    using H = HcwShape<G>;
    static_assert(kHcwPitch == 40U, "recompute inverses occupy the eight K32 padding halves");
    __shared__ __align__(16) _Float16 bs[2][kHcwProjCols * kHcwPitch];
    __shared__ __align__(16) _Float16 as[8][32U * kHcwPitch];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U, cb = blockIdx.x, sub = lane % 8U, rq = lane / 8U;
    const unsigned row0 = blockIdx.y * kHcwProjRows + wave * 32U;
    if constexpr (Recompute) qpf2k_hc_load_padded_inverse<kHcwProjRows, 256U>(rows, &as[0][0], kHcwPitch, blockIdx.y * kHcwProjRows);
    const float* xq[8];
    const std::uint16_t* raw[8];
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) {
        const unsigned r = min(row0 + 4U * q + rq, rows.count - 1U);
        if constexpr (Recompute) raw[q] = wide_row(rows.recompute_input, rows.recompute_stride, r) + 4U * sub;
        else xq[q] = wide_row(rows.normalized, rows.normalized_stride, r) + 4U * sub;
    }
    unsigned valid = 0U;
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) valid |= (row0 + 4U * q + rq < rows.count ? 1U : 0U) << q;
    const bool injecting = inject && cb < streams;
    const float* w = injecting ? inject + static_cast<std::uint64_t>(cb) * H::width + 4U * sub : inject;
    const auto* bsrc = reinterpret_cast<const uint4*>(pack + static_cast<std::uint64_t>(cb) * H::stages * kHcwProjCols * 32U) + threadIdx.x;
    const unsigned bdst = (threadIdx.x / 4U) * kHcwPitch + (threadIdx.x % 4U) * 8U;
    struct ImageStage { float4 xa[8]; uint4 bw; float4 c; };
    struct RecomputeStage { uint2 xa[8]; uint4 bw; float4 c, nw; };
    using Stage = std::conditional_t<Recompute, RecomputeStage, ImageStage>;
    // Global (not flat) loads: flat loads also count in LGKM, so every LDS fragment wait would drain them.
    typedef float qf4 __attribute__((ext_vector_type(4)));
    typedef unsigned qu4 __attribute__((ext_vector_type(4)));
    typedef unsigned qu2 __attribute__((ext_vector_type(2)));
    const auto gf4 = [](const void* p) {
        const qf4 v = *reinterpret_cast<const __attribute__((address_space(1))) qf4*>(reinterpret_cast<std::uintptr_t>(p));
        return make_float4(v.x, v.y, v.z, v.w);
    };
    const auto load = [&](Stage& d, unsigned stage) {
        const qu4 b = *reinterpret_cast<const __attribute__((address_space(1))) qu4*>(
            reinterpret_cast<std::uintptr_t>(bsrc + stage * (kHcwProjCols * 32U / 8U)));
        d.bw = make_uint4(b.x, b.y, b.z, b.w);
        // Unconditional loads (a row past the end reads the last row; its WMMA rows and injection are never stored), so
        // the waits before the stores can count the newer stage's loads still in flight.
        if constexpr (Recompute) d.nw = gf4(rows.recompute_norm + stage * 32U + 4U * sub);
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            if constexpr (Recompute) {
                // Load an ext vector, not the HIP uint2 struct: its operator= does not bind a global-address-space lvalue.
                const qu2 v = *reinterpret_cast<const __attribute__((address_space(1))) qu2*>(
                    reinterpret_cast<std::uintptr_t>(raw[q] + stage * 32U));
                d.xa[q] = make_uint2(v.x, v.y);
            } else d.xa[q] = gf4(xq[q] + stage * 32U);
        }
        if (injecting) d.c = gf4(w + stage * 32U);
    };
    hcw_v8f acc[2][4];
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c) acc[t][c] = hcw_v8f{};
    float injection[8];
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) injection[q] = 0.0F;
    static_assert(Depth == 1U || Depth == 2U);
    Stage sa, sb;
    load(sa, 0U);
    if constexpr (Depth == 2U) load(sb, 1U);
    const auto body = [&](Stage& cur, unsigned stage) {
        const unsigned buffer = stage & 1U;
        // Normalize only the stage being consumed. The next stage retains raw
        // BF16/weight loads in registers, so its vmcnt wait is not pulled ahead
        // of the current stage's WMMA work by the pinned multiply instructions.
        float4 xa[8];
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            if constexpr (Recompute) {
                const float weights[4] = {cur.nw.x, cur.nw.y, cur.nw.z, cur.nw.w};
                const unsigned words[2] = {cur.xa[q].x, cur.xa[q].y};
                const float inv = qpf2k_hc_padded_inverse(&as[0][0], kHcwPitch, wave * 32U + 4U * q + rq, stage / H::stream_stages);
                float n[4];
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) {
                    const unsigned b = j % 2U ? words[j / 2U] & 0xffff0000U : words[j / 2U] << 16U;
                    n[j] = qpf2k_mul(qpf2k_mul(inv, __uint_as_float(b)), weights[j]);
                }
                xa[q] = make_float4(n[0], n[1], n[2], n[3]);
            } else xa[q] = cur.xa[q];
        }
        *reinterpret_cast<uint4*>(&bs[buffer][bdst]) = cur.bw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            _Float16 h[4] = {static_cast<_Float16>(xa[q].x), static_cast<_Float16>(xa[q].y), static_cast<_Float16>(xa[q].z),
                static_cast<_Float16>(xa[q].w)};
            uint2 word;
            __builtin_memcpy(&word, h, 8U);
            *reinterpret_cast<uint2*>(as[wave] + (4U * q + rq) * kHcwPitch + 4U * sub) = word;
        }
        if (injecting) {
#pragma unroll
            for (unsigned q = 0; q < 8U; ++q) {
                injection[q] = fmaf(xa[q].x, cur.c.x, injection[q]);
                injection[q] = fmaf(xa[q].y, cur.c.y, injection[q]);
                injection[q] = fmaf(xa[q].z, cur.c.z, injection[q]);
                injection[q] = fmaf(xa[q].w, cur.c.w, injection[q]);
            }
        }
        // LDS-scoped barrier (release / acquire on the local address space only): __syncthreads()'s full workgroup fence
        // would also wait for every global load in flight, i.e. for the prefetched stages.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        // Unconditional (the last Depth stages reload the final stage, never used): the waits stay countable.
        load(cur, stage + Depth < H::stages ? stage + Depth : H::stages - 1U);
#pragma unroll
        for (unsigned h = 0; h < 2U; ++h) {
            const hcw_v16h a0 = hcw_lds_fragment(as[wave] + (lane % 16U) * kHcwPitch + 16U * h);
            const hcw_v16h a1 = hcw_lds_fragment(as[wave] + (16U + lane % 16U) * kHcwPitch + 16U * h);
#pragma unroll
            for (unsigned c = 0; c < 4U; ++c) {
                const hcw_v16h b = hcw_lds_fragment(&bs[buffer][(16U * c + lane % 16U) * kHcwPitch + 16U * h]);
                acc[0][c] = hcw_wmma(a0, b, acc[0][c]);
                acc[1][c] = hcw_wmma(a1, b, acc[1][c]);
            }
        }
    };
    if constexpr (Depth == 2U) {
        for (unsigned stage = 0; stage < H::stages; stage += 2U) {
            body(sa, stage);
            body(sb, stage + 1U);
        }
    } else {
        for (unsigned stage = 0; stage < H::stages; ++stage) body(sa, stage);
    }
    const float divisor = static_cast<float>(streams);
#pragma unroll
    for (unsigned t = 0; t < 2U; ++t)
#pragma unroll
        for (unsigned c = 0; c < 4U; ++c)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = row0 + 16U * t + 2U * e + lane / 16U, col = cb * kHcwProjCols + 16U * c + lane % 16U;
                if (r >= rows.count) continue;
                const float scaled = acc[t][c][e] / divisor, low = scaled * sigmoid(scaled);
                if constexpr (!(LowMode & 4U)) wide_row(rows.normalized, rows.normalized_stride, r)[H::width + col] = low;
                if constexpr (!(LowMode & 2U)) low16[static_cast<std::uint64_t>(r) * H::rank + col] = static_cast<_Float16>(low);
                if constexpr ((LowMode & 1U) != 0U) rows.low_t[qpf2k_low_band_index<G>(col, r)] = low;
                else if (rows.low_t) rows.low_t[static_cast<std::uint64_t>(col) * rows.low_t_pitch + r] = low;
            }
    if (!injecting) return;
#pragma unroll
    for (unsigned q = 0; q < 8U; ++q) {
        float v = injection[q];
        v = v + wide2_partner<1U>(v);
        v = v + wide2_partner<2U>(v);
        v = v + wide2_partner<4U>(v);
        if (sub == 0U && (valid >> q & 1U))
            wide_row(rows.injection, rows.injection_stride, row0 + 4U * q + rq)[cb] = 2.0F * sigmoid(v / divisor);
    }
}

// ---- full-width recompute projection (recompute route only; STRIX_QPF2K_HC_PROJ_TILE = 128 (default where admitted; 64 under
// the baseline / STRIX_QPF2K_DEFAULTS=0 / GSQ and on rank 320) | 64 | 32 | 16
// rows per block, 0 = the five-column-block form above) ----
// The recompute form of qpf2k_hc_projection_kernel rebuilds every normalized value in each of its five 64-output
// column blocks. Here one block owns R = 16 RT rows and ALL kHcwRank low outputs, so each normalized value is formed once
// (the same qpf2k_mul(qpf2k_mul(inverse, stream), weight)), staged once as FP16 and never stored: the stream rows are
// read once per HC step and the 40 KB/row FP32 image has no reader or writer left.
// Same operands and chains as the base kernel: per (16-row, 16-output) accumulator the stages ascend with h = 0, 1;
// per row and stream the injection keeps its eight partials (k = 32 stage + 4 sub .. + 3 ascending, fmaf) and the
// xor tree over sub; the epilogue is the base kernel's. Only the block shape differs.
// Block: W waves; wave w owns row tile w / WR and output tiles (w % WR) * CT .. + CT - 1. Thread (wave, rq, sub) forms
// rows (wave * 4 + rq) * Q .. + Q - 1, values 4 sub .. 4 sub + 3 of the stage, and stages NB weight vectors.
// LDS: weights 2 x kHcwRank x 40 halves (51.2 KB at rank 320), rows 2 x R x 40 halves, R x streams inverses.
// 128 rows (default, RecomputeProjectionTile<G, 8>): 16 waves, each with the 64-row CTA's accumulators, so the weight
// pack is read once per 128 rows; on a rank that does not split over 512 threads (320) it runs the 64-row CTA.
// Default (unset): 128 rows while the exact long-context defaults are on, 64 under the baseline,
// STRIX_QPF2K_DEFAULTS=0 and a GSQ owner (core/hc_recompute.hpp, recompute_projection_tile_rows); =64 is the rollback.
unsigned qpf2k_hc_proj_tile() {
    static const bool set = strix::envcfg::lookup_unrecorded("STRIX_QPF2K_HC_PROJ_TILE") != nullptr;
    static const int value = strix::envcfg::integer("STRIX_QPF2K_HC_PROJ_TILE",
        static_cast<int>(::strix::core::hc::kRecomputeProjectionTileDefault));
    return ::strix::core::hc::recompute_projection_tile_rows(set, value,
        !set && strix::qpf2k::long_context_item_enabled("STRIX_QPF2K_HC_PROJ_TILE"));
}
#include "core/lowprec_hip/hc_recompute_projection.inc"

// ---- bits 1, 2: inject (+ MoE combine) + HC norm over uniformly strided prefill rows ----
// Row r of every view at base + r * stride. Block = one row, wave s = stream s. Lane t owns the norm leaves (chains)
// 8 t .. 8 t + 7 of rows_prepare_hyper_norm_kernel (its thread l sums features l, l + 256, ... in order): chunk c of
// 256 features is one 16-byte load per lane (features 256 c + 8 t .. + 7), so lane t's eight chains run in the
// original feature order. The leaf tree (r[l] += r[l + stride], stride 128 .. 1) pairs lanes t, t + 16 / 8 / 4 / 2 / 1
// at the same slot, then slots j, j + 4 / 2 / 1 inside lane 0. Inverse and normalized values as the norm kernel.
// Inject: stored = bf16(fma(hidden, gate, hyper)) (the inject kernel's v_fmac); the norm reads the stored value.
// Combine: hidden = bf16(shared + routed) (the combine kernel's value). Wave 0 stores it when the row is published.
struct Qpf2kInjectNormRows {
    const std::uint16_t* hyper; std::uint64_t hyper_stride;
    const std::uint16_t* hidden; std::uint64_t hidden_stride;   // inject hidden row, or the combine's shared input
    const std::uint16_t* routed; std::uint64_t routed_stride;   // combine only
    const float* gates; std::uint64_t gates_stride;
    std::uint16_t* combined; std::uint64_t combined_stride;     // null when the combined row stays in the epilogue
    std::uint16_t* streams; std::uint64_t streams_stride;       // inject output = HC input
    float* normalized; std::uint64_t normalized_stride;
    float* recompute_inverse = nullptr; // [row][4], written by the existing norm reduction
    std::uint16_t* mirror = nullptr; std::uint64_t mirror_stride = 0; // recompute route: second copy of the stream rows
    const float* norm;  // FP32 norm weights [streams][hidden] (other types decline the fold)
    std::uint32_t count, hidden_size;
    float epsilon;
    std::int8_t* down_codes = nullptr;
    float* down_deltas = nullptr;
    const float* next_inject = nullptr;
    float* next_gates = nullptr;
    std::uint64_t next_gates_stride = 0;
};
// PF-2 routed operand of the fused prologue (strix/moe_routed_merge.hpp): the route slots and weights of the inject
// rows, row r at the same r as Qpf2kInjectNormRows (the caller offsets both to one MoE pass's rows).
struct Qpf2kRoutedMergeRows {
    const void* rawdots = nullptr;   // [row][top_k][hidden]: FP32, or BF16 route words (bf16_slots)
    const float* weights = nullptr; std::uint64_t weight_stride = 0; // route weights, row r at weights + r * stride bytes
    const unsigned* status = nullptr;     // envelope status words, row r at status + 64 r (null: no status)
    const unsigned* csr_status = nullptr; // CSR summary word, zeroing forms only (null: none)
    unsigned* status_or = nullptr;        // OR of every row's status and projection_nonfinite (null: not reported)
    std::uint32_t top_k = 0;
    bool bf16_slots = false, h32 = false;
};
template <typename T> __device__ __forceinline__ T* qpf2k_row(T* base, std::uint64_t stride, std::uint32_t row) {
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(base) + static_cast<std::uint64_t>(row) * stride);
}
__device__ __forceinline__ float qpf2k_bf16(std::uint32_t word, unsigned half) {
    return __uint_as_float(half ? word & 0xffff0000U : word << 16U);
}
__device__ __forceinline__ std::uint32_t qpf2k_round_bf16(float value) {
    const auto bits = __float_as_uint(value);
    return (bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U;
}
// Operand-pinned FP32 operations: qpf2k_add / qpf2k_mul / qpf2k_fmac (hip_qpf2k_pinned.inc, with the measured
// operand order of each base kernel).
template <unsigned D> __device__ __forceinline__ float qpf2k_from_lane(float value) {
    return __shfl_down(value, D, 32);
}
#include "core/lowprec_hip/hc_inject_norm.inc"

void qpf2k_launch_inject_norm(const Qpf2kInjectNormRows& a, bool combine,
    const HipHyperMixLauncherConfig& config, hipStream_t stream) {
    constexpr unsigned shared_combine_bit = 1U << 8U;
    const bool shared_combine = combine && a.recompute_inverse && (qpf2k_hc_mask() & shared_combine_bit);
    const auto launch = [&]<class G>() {
        if (shared_combine) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_inject_norm_kernel<true, true, G, false, false, true>),
                dim3(a.count), dim3(32U * G::streams), 0, stream, a);
            return;
        }
        const auto form = [&]<bool Recompute, bool DownI8 = false, bool NextInject = false>() {
            if (combine) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_inject_norm_kernel<true, Recompute, G, DownI8, NextInject>),
                dim3(a.count), dim3(32U * G::streams), 0, stream, a);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_inject_norm_kernel<false, Recompute, G, DownI8, NextInject>),
                dim3(a.count), dim3(32U * G::streams), 0, stream, a);
        };
        if (a.recompute_inverse) form.template operator()<true>();
        else if (a.next_inject) form.template operator()<false, true, true>();
        else if (a.down_codes) form.template operator()<false, true>();
        else form.template operator()<false>();
    };
    if (!strix::core::hc::with_geometry(HcPromptGeometries{}, config.hidden_size, config.hc_count, config.lowrank, launch))
        throw std::invalid_argument("HC inject norm geometry not compiled");
}

// PF-2 integration hook (EXACT): one launch of routed top-k merge + shared add + HC inject + inverse RMS with the
// normalized / recompute / INT8-down / next-inject epilogue that qpf2k_launch_inject_norm(a, combine = true, ...) would
// run after the standalone merge wrote a.routed. Same bits as that pair of launches (a.routed is ignored); the MoE
// prompt route binds it where its pass covers the inject rows (strix::moe_merge::fused_inject_admitted) and then skips
// its own merge launch. The recompute form uses the per-chunk owner tile instead of SharedCombine's wave-0 form (same
// packets, same bits).
void qpf2k_launch_inject_merge_norm(const Qpf2kInjectNormRows& a, const Qpf2kRoutedMergeRows& m,
    const HipHyperMixLauncherConfig& config, hipStream_t stream) {
    if (!m.rawdots || !m.weights || !m.top_k)
        throw std::invalid_argument("HC inject merge operands invalid");
    const auto launch = [&]<class G>() {
        const auto form = [&]<class Merge>() {
            const auto go = [&]<bool Recompute, bool DownI8 = false, bool NextInject = false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
                    HIP_KERNEL_NAME(qpf2k_inject_norm_kernel<true, Recompute, G, DownI8, NextInject, false, Qpf2kRoutedMerge<Merge>>),
                    dim3(a.count), dim3(32U * G::streams), 0, stream, a, Qpf2kRoutedMerge<Merge>{m});
            };
            if (a.recompute_inverse) go.template operator()<true>();
            else if (a.next_inject) go.template operator()<false, true, true>();
            else if (a.down_codes) go.template operator()<false, true>();
            else go.template operator()<false>();
        };
        // BF16 route slots (with or without H32 experts): H32 only selects the zeroing rules, which BF16 slots already
        // imply, so the standalone merge<true, uint16_t> and merge<false, uint16_t> store the same bits.
        if (m.bf16_slots) form.template operator()<Qpf2kMergeForm<std::uint16_t, false>>();
        else if (m.h32) form.template operator()<Qpf2kMergeForm<float, true>>();
        else form.template operator()<Qpf2kMergeForm<float, false>>();
    };
    if (!strix::core::hc::with_geometry(HcPromptGeometries{}, config.hidden_size, config.hc_count, config.lowrank, launch))
        throw std::invalid_argument("HC inject merge norm geometry not compiled");
}
