#pragma once

// Included in the HIP GDN chunk namespace after the projection/prep definitions.

// scan: one CTA (8 waves) per value head; wave w owns value columns 16 w .. 16 w + 15 and holds S^T for them
// (8 tiles, 64 FP32 per lane). C32 prefetches into registers. C64 stages Q/K on demand and
// reuses their LDS for T/P and finally O, with V and Z consumed from global memory where used.
// Occupancy target per schedule: the C32 CTA holds ~40.8 KiB of LDS (three CTAs per 128 KiB WGP = 6 waves per SIMD); the
// C64 CTA holds ~52.5 KiB (two CTAs = 4 waves per SIMD), so its target is 4. An unreachable target of 6 is reported as
// "failed to meet occupancy target" (an error under -Werror with ROCm 7.2.4). C32 keeps 6: same attribute, same code.
// Chunk span of one launch. A span epilogue (RawCoreSpan: members chunk_first / chunk_count) runs chunks
// [chunk_first, chunk_first + chunk_count) of the call and stores its raw rows in its own dense buffer; every other
// epilogue runs every chunk into rows.core (these fold to the constants 0, n and the rows.core address).
template <class E> __device__ __forceinline__ std::uint32_t span_first_chunk(const E& epilogue) {
    if constexpr (requires { epilogue.chunk_first; }) return epilogue.chunk_first;
    else return 0U;
}
template <class E> __device__ __forceinline__ std::uint32_t span_end_chunk(const E& epilogue, std::uint32_t n) {
    if constexpr (requires { epilogue.chunk_count; }) return min(n, epilogue.chunk_first + epilogue.chunk_count);
    else return n;
}
struct RawRowBase { float* row; std::uint64_t stride; };  // the chunk's first raw row and the floats between rows
template <class E, unsigned C> __device__ __forceinline__ RawRowBase raw_row_base(const E& epilogue, const GdnPrefillRows& rows,
    std::uint32_t first) {
    if constexpr (requires { epilogue.raw; })
        return {epilogue.raw + chunk_plan::Geometry<C>::span_offset(first, epilogue.chunk_first, epilogue.raw_stride), epilogue.raw_stride};
    else return {rows.core + static_cast<std::uint64_t>(first) * rows.stride, rows.stride};
}
template <GdnRecurrentStorage Storage, bool B16, class Epilogue = RawCore,
    strix::RecurrentStateType State = strix::RecurrentStateType::f32, unsigned C = kC>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(C == kWideC ? 4 : 6))) void scan_kernel(GdnPrefillRows rows, std::uint32_t count,
    typename strix::attn_core::rstate::Codec<State>::Elem* state,
    std::uint32_t key_heads, Conv conv, Scratch in, Epilogue epilogue = {}) {
    using Codec = strix::attn_core::rstate::Codec<State>;
    using Tile = chunk_plan::Geometry<C>;
    constexpr bool Wide = C == kWideC;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__) && __clang_major__ >= 23
    constexpr bool ScheduleSpan = B16 && State == strix::RecurrentStateType::f32 && std::is_same_v<Epilogue, RawCoreSpan>;
#else
    constexpr bool ScheduleSpan = false;
#endif
    constexpr unsigned ST = C + 8U, EpilogueRows = C / 8U;
    constexpr unsigned PanelStride = 24U, PackedPlane = Tile::causal_panels * 16U * PanelStride;
    __shared__ __attribute__((aligned(16))) unsigned char qk_raw[2U * C * kSQ * 2U];
    __shared__ __attribute__((aligned(16))) _Float16 KTs[kD * ST];
    __shared__ __attribute__((aligned(16))) _Float16 Ts32[Wide ? 1U : C * ST];
    __shared__ __attribute__((aligned(16))) _Float16 Ps32[Wide ? 1U : C * ST];
    __shared__ __attribute__((aligned(16))) std::uint16_t Vs[Wide ? 1U : C * kSQ];
    __shared__ float2 Gs[C];
    static_assert(C * kSQ * sizeof(float) <= sizeof(qk_raw));
    // Residency is the plan's (gated_delta_chunk_plan.hpp, scan_grid): its LDS bytes are these arrays and its waves per
    // SIMD target is the attribute above. One CTA per value head is the admitted grid: the row epilogue's norm needs
    // all 128 columns in one CTA, and a column split would exceed the WGPs' LDS residency (see scan_grid).
    static_assert(sizeof(qk_raw) + sizeof(KTs) + sizeof(Ts32) + sizeof(Ps32) + sizeof(Vs) + sizeof(Gs) ==
        chunk_plan::scan_lds_bytes<C>());
    static_assert(chunk_plan::scan_waves_per_simd_target<C>() == (Wide ? 4U : 6U));
    static_assert(chunk_plan::scan_threads == 256U && chunk_plan::scan_head_dim == kD && chunk_plan::scan_q_stride == kSQ);
    static_assert(!Wide || 2U * PackedPlane * sizeof(_Float16) <= sizeof(qk_raw));
    auto* Qs = reinterpret_cast<_Float16*>(qk_raw);
    auto* Ks = Qs + C * kSQ;
    auto* Ts = Wide ? Qs : Ts32;
    auto* Ps = Wide ? Ts + PackedPlane : Ps32;
    auto* Os = reinterpret_cast<float*>(qk_raw);
    const unsigned head = blockIdx.x, tid = threadIdx.x, lane = tid % 32U, w = tid / 32U, l16 = lane % 16U, rh = lane / 16U;
    if constexpr (requires { epilogue.commit_history(rows, count, head, key_heads, tid); })
        epilogue.commit_history(rows, count, head, key_heads, tid);
    const unsigned col = 16U * w + l16;
    // Row policy of the epilogue: with kWaveRows the wave's row index is a scalar, so z and epilogue rows w + 8 i get
    // scalar address bases (core/wave_uniform.hpp) and no per-lane row pointers stay live across the chunk loop beside
    // the 64-register state.
    const unsigned wrow = kEpilogueWaveRows<Epilogue> ? strix::core::wave_index(tid) : w;
    const std::uint32_t n = Tile::chunks(count);
    const std::uint64_t rows_p = static_cast<std::uint64_t>(n) * C, kh = head % key_heads;
    const _Float16* q16 = in.q16 + kh * rows_p * kD;
    const _Float16* k16 = in.k16 + kh * rows_p * kD;
    const std::uint16_t* v16 = in.v16 + static_cast<std::uint64_t>(head) * rows_p * kD;
    float wn[4];
    epilogue.weights(lane, wn);

    u32x2 pq[4], pk[4];
    u32x4 ptp;
    float2 pg;
    u32x4 pv[2];      // v rows (BF16 bits)
    float zr[4][4];   // z of rows w + 8 i, channels p * 32 + lane (loaded late in the chunk)
    const auto prefetch = [&](std::uint32_t c) {
        const std::uint64_t r0 = static_cast<std::uint64_t>(c) * kC;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 32U, i = (idx % 32U) * 4U;
            pq[j] = *reinterpret_cast<const u32x2*>(q16 + (r0 + r) * kD + i);
            pk[j] = *reinterpret_cast<const u32x2*>(k16 + (r0 + r) * kD + i);
        }
        ptp = *reinterpret_cast<const u32x4*>(in.tp16 + ((static_cast<std::uint64_t>(head) * n + c) * 2U + tid / 128U) * kC * kC +
            (tid % 128U) * 8U);
        pg = in.ef[(static_cast<std::uint64_t>(head) * n + c) * kC + tid % kC];
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 16U, i = (idx % 16U) * 8U;
            pv[j] = *reinterpret_cast<const u32x4*>(v16 + (r0 + r) * kD + i);
        }
    };
    const auto prefetch_z = [&](std::uint32_t c) {
        if constexpr (Epilogue::kRows) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const std::uint32_t row = c * kC + wrow + 8U * i, t = row < count ? row : count - 1U;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) zr[i][p] = in_z<B16>(rows, conv, t, static_cast<std::uint64_t>(head) * kD + 32U * p + lane);
            }
        }
    };
    const auto causal_fragment = [](const _Float16* plane, unsigned rt, unsigned s, unsigned row) {
        if constexpr (Wide) return frag(plane + (Tile::panel(rt, s) * 16U + row) * PanelStride);
        else return frag(plane + (16U * rt + row) * ST + 16U * s);
    };
    // Incoming state: S^T tile kt, element e = S[col][16 kt + 2 e + rh].
    f32x8 st[8];
#pragma unroll
    for (unsigned kt = 0; kt < 8U; ++kt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e)
            st[kt][e] = Codec::load(state[gwin::state_index<Storage>(head, 16U * kt + 2U * e + rh, col, kD)]);
    const std::uint32_t c_first = span_first_chunk(epilogue), c_end = span_end_chunk(epilogue, n);
    if constexpr (!Wide) prefetch(c_first);
    for (std::uint32_t c = c_first; c < c_end; ++c) {
        const std::uint32_t first = c * C, m = min(C, count - first);
        if constexpr (Wide) {
            // Avoid keeping a second chunk's fragments live beside the FP32 state tiles.
#pragma unroll
            for (unsigned j = 0; j < C / 8U; ++j) {
                // In the span scan, make the constant row displacement explicit.
                // This lets all eight Q/K loads share a single wave address.
                const unsigned idx = tid + 256U * j;
                const unsigned r = ScheduleSpan ? w + 8U * j : idx / 32U;
                const unsigned i = ScheduleSpan ? lane * 4U : (idx % 32U) * 4U;
                const auto offset = static_cast<std::uint64_t>(first + r) * kD + i;
                const auto k = *reinterpret_cast<const u32x2*>(k16 + offset);
                *reinterpret_cast<u32x2*>(Qs + r * kSQ + i) = *reinterpret_cast<const u32x2*>(q16 + offset);
                *reinterpret_cast<u32x2*>(Ks + r * kSQ + i) = k;
                _Float16 k4[4];
                __builtin_memcpy(k4, &k, sizeof(k4));
#pragma unroll
                for (unsigned q = 0; q < 4U; ++q) KTs[(i + q) * ST + r] = k4[q];
                __builtin_amdgcn_sched_barrier(0);
            }
            if (tid < C) Gs[tid] = in.ef[(static_cast<std::uint64_t>(head) * n + c) * C + tid];
            __syncthreads();
        } else {
            // Stage the prefetched C32 chunk.
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned idx = tid + 256U * j, r = idx / 32U, i = (idx % 32U) * 4U;
                *reinterpret_cast<u32x2*>(Qs + r * kSQ + i) = pq[j];
                *reinterpret_cast<u32x2*>(Ks + r * kSQ + i) = pk[j];
                _Float16 k4[4];
                __builtin_memcpy(k4, &pk[j], sizeof(k4));
#pragma unroll
                for (unsigned q = 0; q < 4U; ++q) KTs[(i + q) * ST + r] = k4[q];
            }
            {
                const unsigned x = tid % 128U, r = x / 4U, c8 = (x % 4U) * 8U;
                *reinterpret_cast<u32x4*>((tid < 128U ? Ts : Ps) + r * ST + c8) = ptp;
            }
            if (tid < kC) Gs[tid] = pg;
#pragma unroll
            for (unsigned j = 0; j < 2U; ++j) {
                const unsigned idx = tid + 256U * j, r = idx / 16U, i = (idx % 16U) * 8U;
                *reinterpret_cast<u32x4*>(Vs + r * kSQ + i) = pv[j];
            }
            __syncthreads();
            // Next chunk's operands (clamped: an unconditional issue keeps the loads in flight across the compute).
            prefetch(min(c + 1U, n - 1U));
        }

        // KS = W(K16, X16^T), QS = W(Q16, X16^T).
        f32x8 ks[Tile::panels] = {}, qs[Tile::panels] = {};
#pragma unroll
        for (unsigned kt = 0; kt < 8U; ++kt) {
            const h16x16 xb = acc_frag(st[kt]);
#pragma unroll
            for (unsigned rt = 0; rt < Tile::panels; ++rt) {
                ks[rt] = wmma(frag(Ks + (16U * rt + l16) * kSQ + 16U * kt), xb, ks[rt]);
                qs[rt] = wmma(frag(Qs + (16U * rt + l16) * kSQ + 16U * kt), xb, qs[rt]);
            }
            __builtin_amdgcn_sched_barrier(0);   // keeps each panel's fragment loads next to their use
        }
        // Y = v - e KS; U = W(T', Y); U16, U2_16 = fp16(U f).
        h16x16 yb[Tile::panels], ub[Tile::panels], ub2[Tile::panels];
#pragma unroll
        for (unsigned rt = 0; rt < Tile::panels; ++rt) {
            f32x8 y;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = 16U * rt + 2U * e + rh;
                const auto v = Wide ? v16[static_cast<std::uint64_t>(first + r) * kD + col] : Vs[r * kSQ + col];
                y[e] = fmaf(-Gs[r].x, ks[rt][e], bf16_to_float(v));
            }
            yb[rt] = acc_frag(y);
            // Finish packing this panel before scheduling the next panel's Y temporaries.
            if constexpr (ScheduleSpan) __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (Wide) {
            __syncthreads();  // Every wave has finished reading Q/K before their LDS is reused.
            const auto matrix = (static_cast<std::uint64_t>(head) * n + c) * 2U * Tile::matrix_elements;
            for (unsigned i = tid; i < 2U * Tile::matrix_elements / 8U; i += 256U) {
                const unsigned offset = (i / 2U) * PanelStride + (i % 2U) * 8U;
                *reinterpret_cast<u32x4*>(Ts + offset) = *reinterpret_cast<const u32x4*>(in.tp16 + matrix + i * 8U);
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned rt = 0; rt < Tile::panels; ++rt) {
            f32x8 u = {};
#pragma unroll
            for (unsigned s = 0; s <= rt; ++s) u = wmma(causal_fragment(Ts, rt, s, l16), yb[s], u);
            ub[rt] = acc_frag(u);
            f32x8 u2;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) u2[e] = u[e] * Gs[16U * rt + 2U * e + rh].y;
            ub2[rt] = acc_frag(u2);
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (!Wide) prefetch_z(c);   // in flight across the state update and O
        __builtin_amdgcn_sched_barrier(0);
        // S^T <- W(K16^T, U2_16, seed eL S^T).
        const float el = Gs[C - 1U].x;
#pragma unroll
        for (unsigned kt = 0; kt < 8U; ++kt) {
            f32x8 acc;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[e] = st[kt][e] * el;
#pragma unroll
            for (unsigned s = 0; s < Tile::panels; ++s) acc = wmma(frag(KTs + (16U * kt + l16) * ST + 16U * s), ub2[s], acc);
            if constexpr (State != strix::RecurrentStateType::f32) {
                // Every complete block has the same rounding boundary as an aligned call split. Branch-free: the
                // store round trip is idempotent (store(load(store(x))) == store(x), NaN included), so rounding the
                // final block here too leaves the stored bits unchanged and keeps the update loop one basic block.
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) acc[e] = strix::attn_core::rstate::stored_value<State>(acc[e]);
            }
            st[kt] = acc;
        }
        // O = W(P16, U16, seed e QS).
        if constexpr (Epilogue::kRows && !Wide) __syncthreads();   // O aliases Q/K
        unsigned output_half = rh;
        RawRowBase raw{};
        if constexpr (!Epilogue::kRows) {
            raw = raw_row_base<Epilogue, C>(epilogue, rows, first);
            // Materialize the row offsets here. C32 pins the uniform stride;
            // the wider scan keeps the stride available and pins its lane term.
            if constexpr (ScheduleSpan && Wide) asm volatile("" : "+v"(output_half));
            else if constexpr (ScheduleSpan) asm volatile("" : "+s"(raw.stride));
        }
#pragma unroll
        for (unsigned rt = 0; rt < Tile::panels; ++rt) {
            f32x8 o;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) o[e] = qs[rt][e] * Gs[16U * rt + 2U * e + rh].x;
#pragma unroll
            for (unsigned s = 0; s <= rt; ++s) o = wmma(causal_fragment(Ps, rt, s, l16), ub[s], o);
            if constexpr (Epilogue::kRows) {
                if constexpr (Wide) qs[rt] = o;
                else {
#pragma unroll
                    for (unsigned e = 0; e < 8U; ++e) Os[(16U * rt + 2U * e + rh) * kSQ + col] = o[e];
                }
            } else {
                float* core = raw.row + head * kD + col;
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const unsigned r = Tile::output_row(rt, e, output_half);
                    if (r < m) core[static_cast<std::uint64_t>(r) * raw.stride] = o[e];
                }
            }
        }
        if constexpr (Epilogue::kRows) {
            if constexpr (Wide) {
                __syncthreads();  // O now aliases T/P. Keep all O panels live until every wave is done.
#pragma unroll
                for (unsigned rt = 0; rt < Tile::panels; ++rt)
#pragma unroll
                    for (unsigned e = 0; e < 8U; ++e) Os[(16U * rt + 2U * e + rh) * kSQ + col] = qs[rt][e];
            }
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < EpilogueRows; ++i) {
                const unsigned r = wrow + 8U * i;
                if (r < m) {
                    const float value[4] = {Os[r * kSQ + lane], Os[r * kSQ + 32U + lane], Os[r * kSQ + 64U + lane], Os[r * kSQ + 96U + lane]};
                    if constexpr (Wide) {
                        float z[4];
#pragma unroll
                        for (unsigned p = 0; p < 4U; ++p)
                            z[p] = in_z<B16>(rows, conv, first + r, static_cast<std::uint64_t>(head) * kD + 32U * p + lane);
                        epilogue(first + r, head, value, z, wn);
                    } else epilogue(first + r, head, value, zr[i], wn);
                }
            }
        }
        __syncthreads();   // the next stage overwrites every LDS buffer
    }
    // The store rebuilds its element addresses from a base pinned after the loop. Otherwise LLVM reuses the 64
    // per-element 64-bit addresses of the incoming-state load, live across the whole chunk loop beside the 64-register
    // state (128 VGPRs): for 16-bit state elements they spilled to scratch (allin56 g31: 436-476 B, 108-118 spills).
    // store_select == Codec::store without a per-element NaN branch next to the loop-carried tile.
    auto* out = state;
    unsigned out_col = col, out_half = rh;
    // The strided state layout can also carry lane byte offsets around the
    // loop. Rebuild them from the two indices already used by the scan.
    if constexpr (ScheduleSpan && Wide && Storage == GdnRecurrentStorage::key_value)
        asm volatile("" : "+s"(out), "+v"(out_col), "+v"(out_half));
    else asm volatile("" : "+s"(out));
#pragma unroll
    for (unsigned kt = 0; kt < 8U; ++kt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e)
            out[gwin::state_index<Storage>(head, 16U * kt + 2U * e + out_half, out_col, kD)] =
                strix::attn_core::rstate::store_select<State>(st[kt][e]);
}
