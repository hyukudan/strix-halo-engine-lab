// RT 8 (128 rows, 512 threads) is the RT 4 CTA twice over: each wave's row tile, column tiles and rows per lane are
// RT 4's, the stage's weight vectors split over twice the threads, and one staged K step serves 128 rows.
template <unsigned RT, unsigned LowMode, class G>
__global__ __launch_bounds__(RT == 8U ? 512 : 256) void qpf2k_hc_projection_tile_kernel(HyperWideRows rows, const _Float16* __restrict__ pack,
    const float* __restrict__ inject, unsigned streams, _Float16* __restrict__ low16) {
    using Tile = ::strix::core::hc::RecomputeProjectionTile<G, RT>;
    constexpr unsigned T = Tile::threads, R = Tile::rows, WR = Tile::waves_per_row_tile,
        CT = Tile::column_tiles, Q = Tile::rows_per_lane, NB = Tile::weight_vectors_per_thread;
    static_assert(Tile::weight_vectors_per_block == kHcwProjCols * 4U, "same weight pack as the split-column projection");
    __shared__ __align__(16) _Float16 bs[2][G::rank * G::stage_pitch];
    __shared__ __align__(16) _Float16 as[2][R * G::stage_pitch];
    // Per-row stream RMS inverses: stage / stream_stages is the stream of a staged K step.
    __shared__ float inv[R * G::streams];
    static_assert(sizeof(bs) + sizeof(as) + sizeof(inv) == Tile::lds_bytes, "the tile's shared-memory contract");
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U, sub = lane % 8U, rq = lane / 8U;
    const unsigned base = blockIdx.x * R, slot = (wave * 4U + rq) * Q, rt = wave / WR, cw = wave % WR;
    if (tid < R * G::streams)
        inv[tid] = rows.recompute_inverse[std::uint64_t{G::streams} * min(base + tid / G::streams, rows.count - 1U) +
            tid % G::streams];
    __syncthreads();
    const std::uint16_t* raw[Q];
#pragma unroll
    for (unsigned i = 0; i < Q; ++i)
        raw[i] = wide_row(rows.recompute_input, rows.recompute_stride, min(base + slot + i, rows.count - 1U)) + 4U * sub;
    const bool injecting = inject != nullptr;
    const float* w = injecting ? inject + 4U * sub : nullptr;
    const auto* bsrc = reinterpret_cast<const uint4*>(pack);
    struct Stage { uint2 xa[Q]; uint4 bw[NB]; float4 c[G::streams]; float4 nw; };
    typedef float qf4 __attribute__((ext_vector_type(4)));
    typedef unsigned qu4 __attribute__((ext_vector_type(4)));
    typedef unsigned qu2 __attribute__((ext_vector_type(2)));
    const auto gf4 = [](const void* p) {
        const qf4 v = *reinterpret_cast<const __attribute__((address_space(1))) qf4*>(reinterpret_cast<std::uintptr_t>(p));
        return make_float4(v.x, v.y, v.z, v.w);
    };
    const auto load = [&](Stage& d, unsigned stage) {
#pragma unroll
        for (unsigned n = 0; n < NB; ++n) {
            const unsigned g = n * T + tid;
            const qu4 b = *reinterpret_cast<const __attribute__((address_space(1))) qu4*>(reinterpret_cast<std::uintptr_t>(
                bsrc + Tile::weight_vector(g, stage)));
            d.bw[n] = make_uint4(b.x, b.y, b.z, b.w);
        }
        d.nw = gf4(rows.recompute_norm + stage * 32U + 4U * sub);
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            const qu2 v = *reinterpret_cast<const __attribute__((address_space(1))) qu2*>(
                reinterpret_cast<std::uintptr_t>(raw[i] + stage * 32U));
            d.xa[i] = make_uint2(v.x, v.y);
        }
        if (injecting) {
#pragma unroll
            for (unsigned cb = 0; cb < G::streams; ++cb) d.c[cb] = gf4(w + static_cast<std::uint64_t>(cb) * G::width + stage * 32U);
        }
    };
    hcw_v8f acc[CT];
#pragma unroll
    for (unsigned c = 0; c < CT; ++c) acc[c] = hcw_v8f{};
    float injection[Q][G::streams];
#pragma unroll
    for (unsigned i = 0; i < Q; ++i)
#pragma unroll
        for (unsigned cb = 0; cb < G::streams; ++cb) injection[i][cb] = 0.0F;
    Stage cur;
    load(cur, 0U);
    for (unsigned stage = 0; stage < G::stages; ++stage) {
        const unsigned buffer = stage & 1U;
        const float weights[4] = {cur.nw.x, cur.nw.y, cur.nw.z, cur.nw.w};
        float n[Q][4];
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            const unsigned words[2] = {cur.xa[i].x, cur.xa[i].y};
            const float inverse = inv[(slot + i) * G::streams + stage / G::stream_stages];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned b = j % 2U ? words[j / 2U] & 0xffff0000U : words[j / 2U] << 16U;
                n[i][j] = qpf2k_mul(qpf2k_mul(inverse, __uint_as_float(b)), weights[j]);
            }
            _Float16 h[4] = {static_cast<_Float16>(n[i][0]), static_cast<_Float16>(n[i][1]), static_cast<_Float16>(n[i][2]),
                static_cast<_Float16>(n[i][3])};
            uint2 word;
            __builtin_memcpy(&word, h, 8U);
            *reinterpret_cast<uint2*>(as[buffer] + (slot + i) * G::stage_pitch + 4U * sub) = word;
        }
#pragma unroll
        for (unsigned b = 0; b < NB; ++b) {
            const unsigned g = b * T + tid;
            *reinterpret_cast<uint4*>(&bs[buffer][(g / 4U) * G::stage_pitch + (g % 4U) * 8U]) = cur.bw[b];
        }
        if (injecting) {
#pragma unroll
            for (unsigned i = 0; i < Q; ++i)
#pragma unroll
                for (unsigned cb = 0; cb < G::streams; ++cb) {
                    injection[i][cb] = fmaf(n[i][0], cur.c[cb].x, injection[i][cb]);
                    injection[i][cb] = fmaf(n[i][1], cur.c[cb].y, injection[i][cb]);
                    injection[i][cb] = fmaf(n[i][2], cur.c[cb].z, injection[i][cb]);
                    injection[i][cb] = fmaf(n[i][3], cur.c[cb].w, injection[i][cb]);
                }
        }
        // LDS-scoped barrier, as the base kernel: the prefetched stage's global loads stay in flight.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        load(cur, stage + 1U < G::stages ? stage + 1U : G::stages - 1U);
#pragma unroll
        for (unsigned h = 0; h < 2U; ++h) {
            const hcw_v16h a = hcw_lds_fragment(as[buffer] + (16U * rt + lane % 16U) * G::stage_pitch + 16U * h);
#pragma unroll
            for (unsigned c = 0; c < CT; ++c) {
                const hcw_v16h b = hcw_lds_fragment(&bs[buffer][(16U * (cw * CT + c) + lane % 16U) * G::stage_pitch + 16U * h]);
                acc[c] = hcw_wmma(a, b, acc[c]);
            }
        }
    }
    const float divisor = static_cast<float>(streams);
#pragma unroll
    for (unsigned c = 0; c < CT; ++c)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r = base + 16U * rt + 2U * e + lane / 16U, col = 16U * (cw * CT + c) + lane % 16U;
            if (r >= rows.count) continue;
            const float scaled = acc[c][e] / divisor, low = scaled * sigmoid(scaled);
            if constexpr (!(LowMode & 4U)) wide_row(rows.normalized, rows.normalized_stride, r)[G::width + col] = low;
            if constexpr (!(LowMode & 2U)) low16[static_cast<std::uint64_t>(r) * G::rank + col] = static_cast<_Float16>(low);
            if constexpr ((LowMode & 1U) != 0U) rows.low_t[qpf2k_low_band_index(col, r)] = low;
            else if (rows.low_t) rows.low_t[static_cast<std::uint64_t>(col) * rows.low_t_pitch + r] = low;
        }
    if (!injecting) return;
#pragma unroll
    for (unsigned i = 0; i < Q; ++i)
#pragma unroll
        for (unsigned cb = 0; cb < G::streams; ++cb) {
            float v = injection[i][cb];
            v = v + wide2_partner<1U>(v);
            v = v + wide2_partner<2U>(v);
            v = v + wide2_partner<4U>(v);
            if (sub == 0U && base + slot + i < rows.count)
                wide_row(rows.injection, rows.injection_stride, base + slot + i)[cb] = 2.0F * sigmoid(v / divisor);
        }
}
