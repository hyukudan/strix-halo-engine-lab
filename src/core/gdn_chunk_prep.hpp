#pragma once

// Included inside the shared HIP GDN chunk namespace.

// prep: one CTA per (key head, chunk) for its value_heads / key_heads value heads.
template <bool B16, unsigned ConvSchedule = 8U, bool FactorDecay = false, unsigned C = kC>
__global__ __launch_bounds__(256) void prep_kernel(GdnPrefillRows rows, std::uint32_t count, Conv conv,
    std::uint32_t key_heads, std::uint32_t value_heads, float epsilon, Scratch out) {
    __shared__ __attribute__((aligned(16))) unsigned char qk_raw[2U * C * kSQ * 2U];  // Ks | Qs, then A
    using Tile = chunk_plan::Geometry<C>;
    constexpr bool Wide = C == kWideC;
    constexpr unsigned Dots = Wide ? Tile::causal_panels * 16U * 17U : C * (C + 1U);
    __shared__ float KK[Dots], QK[Dots];
    constexpr bool Projected = (ConvSchedule & kProjectedConv) != 0U;
    constexpr unsigned ConvRows = ConvSchedule & ~kProjectedConv;
    static_assert(ConvRows == 8U || ConvRows == 16U);
    constexpr unsigned ConvJobs = C / ConvRows;
    __shared__ float Gs[kMaxGroup][C], Bs[kMaxGroup][C];
    // Empty in rev 2 after specialization; no scratch/scan layout change.
    __shared__ float decay[FactorDecay ? kMaxGroup : 1U][FactorDecay ? C : 1U];
    __shared__ float inverse[FactorDecay ? kMaxGroup : 1U][FactorDecay ? C : 1U];
    // After both dot products, reuse Q/K LDS for two A matrices at a time in C64.
    constexpr unsigned SolveBatch = Wide ? 2U : kMaxGroup;
    static_assert(SolveBatch * C * (C + 1U) * sizeof(float) <= sizeof(qk_raw));
    auto* Ks = reinterpret_cast<_Float16*>(qk_raw);
    auto* Qs = Ks + C * kSQ;
    auto* A = reinterpret_cast<float(*)[C][C + 1U]>(qk_raw);
    const unsigned kh = blockIdx.x, chunk = blockIdx.y, n = gridDim.y, tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    const unsigned l16 = lane % 16U, rh = lane / 16U;
    const std::uint32_t first = chunk * C, m = min(C, count - first), group = value_heads / key_heads;
    const std::uint64_t rows_p = static_cast<std::uint64_t>(n) * C;
    // Chunks divide a projection tile. The first chunk supplies the three
    // rows that depend on the preceding tile (or on the saved history).
    const unsigned conv_rows = Projected ? projection_tile::prep_conv_rows(first, m) : m;
    // Conv jobs (block, ConvRows-row segment): block 0 = q, 1 = k, 2 + j = v of value head kh + j * key_heads. A wave walks
    // its rows with a sliding window (each input row loaded once), lane channels p * 32 + lane.
    for (unsigned job = wave; job < (2U + group) * ConvJobs; job += 8U) {
        const unsigned block = job / ConvJobs, r0 = ConvRows * (job % ConvJobs);
        const bool is_v = block >= 2U;
        if constexpr (Projected) {
            if (is_v && projection_tile::prep_skips_segment(r0, ConvRows, conv_rows, m)) continue;
        }
        const unsigned h = kh + (block - 2U) * key_heads;
        const std::uint64_t base = (block == 0U ? static_cast<std::uint64_t>(kh)
            : block == 1U ? static_cast<std::uint64_t>(key_heads) + kh : 2U * static_cast<std::uint64_t>(key_heads) + h) * kD;
        float w4[4][kGdnRowSpanKernel], x[3][4];
        if (!Projected || r0 < conv_rows) {
#pragma unroll
            for (unsigned p = 0; p < 4U; ++p) {
#pragma unroll
                for (unsigned j = 0; j < kGdnRowSpanKernel; ++j)
                    w4[p][j] = load_small(conv.weights, conv.kind, (base + p * 32U + lane) * kGdnRowSpanKernel + j);
#pragma unroll
                for (unsigned i = 0; i < 3U; ++i) {
                    const auto u = static_cast<std::int64_t>(first + r0) - 3 + i;
                    const std::uint64_t ch = base + p * 32U + lane;
                    x[i][p] = r0 >= m ? 0.0F : u < 0 ? bf16_to_float(conv.history[ch * kGdnRowSpanKernel + 1U + static_cast<unsigned>(u + 3)])
                        : in_qkv<B16, Projected>(rows, conv, static_cast<std::uint32_t>(u), ch, count);
                }
            }
        }
        for (unsigned rr = 0; rr < ConvRows; ++rr) {
            const unsigned r = r0 + rr;
            float v[4] = {};
            if (r < conv_rows) {
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const float now = in_qkv<B16, Projected>(rows, conv, first + r, base + p * 32U + lane, count);
                    v[p] = conv_channel(x[0][p], x[1][p], x[2][p], now, w4[p]);
                    x[0][p] = x[1][p]; x[1][p] = x[2][p]; x[2][p] = now;
                }
                if (!is_v) normalize_qk(v, epsilon, block == 0U);
            }
            const bool projected_row = Projected && r >= conv_rows && r < m;
            if (is_v) {
                if (projected_row) continue;
                std::uint16_t* v16 = out.v16 + (h * rows_p + first + r) * kD;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) v16[p * 32U + lane] = r < m ? float_to_bf16(v[p]) : std::uint16_t{0};
            } else {
                _Float16* lds = (block == 0U ? Qs : Ks) + r * kSQ;
                _Float16* glob = (block == 0U ? out.q16 : out.k16) + (kh * rows_p + first + r) * kD;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const auto hv = projected_row ? glob[p * 32U + lane] : static_cast<_Float16>(v[p]);
                    lds[p * 32U + lane] = hv;
                    if (!projected_row) glob[p * 32U + lane] = hv;
                }
            }
        }
    }
    const auto prepare_gate = [&](unsigned j, unsigned half_index) {
        const unsigned r = half_index * 32U + lane;
        const unsigned h = kh + j * key_heads;
        float g = 0.0F, b = 0.0F;
        if (r < m) {
            const std::uint64_t o = static_cast<std::uint64_t>(first + r) * rows.stride + h;
            g = floor_gate(rows.gate[o]);
            b = rows.beta[o];
        }
#pragma unroll
        for (unsigned d = 1U; d < 32U; d *= 2U) {
            const float u = __shfl_up(g, d, 32);
            if (lane >= d) g += u;
        }
        if constexpr (!Wide) {
            const float last = __shfl(g, static_cast<int>(m - 1U), 32);
            if (lane >= m) g = last;
            const float eg = expf(g);
            out.ef[(static_cast<std::uint64_t>(h) * n + chunk) * C + r] = make_float2(eg, expf(last - g));
            if constexpr (FactorDecay) {
                decay[j][r] = eg;
                inverse[j][r] = last >= -60.0F && last <= 0.0F ? expf(-g) : 0.0F;
            }
        }
        Gs[j][r] = g;
        Bs[j][r] = b;
    };
    if constexpr (Wide) {
        // The group is at most four, so both wave32 halves have their own wave.
        if (wave < group * 2U) prepare_gate(wave % group, wave / group);
        __syncthreads();
        if (wave < group * 2U) {
            const unsigned j = wave % group, r = (wave / group) * 32U + lane;
            const unsigned h = kh + j * key_heads;
            const float carry = Gs[j][31U];
            const unsigned last_row = m - 1U;
            const float last = last_row < 32U ? Gs[j][last_row] : carry + Gs[j][last_row];
            const float g = r >= m ? last : (r < 32U ? Gs[j][r] : carry + Gs[j][r]);
            out.ef[(static_cast<std::uint64_t>(h) * n + chunk) * C + r] = make_float2(expf(g), expf(last - g));
        }
        // Gs still holds the original wave32 prefixes. The dot epilogue joins them on use.
    } else if (wave < group) prepare_gate(wave, 0U);
    __syncthreads();
    const auto dot_index = [](unsigned r, unsigned s) {
        if constexpr (Wide) return Tile::panel(r / 16U, s / 16U) * 16U * 17U + (r % 16U) * 17U + s % 16U;
        else return r * (C + 1U) + s;
    };
    // Both dot products visit only the causal panels, with the same ascending K16 chain as C32.
    for (unsigned task = wave; task < 2U * Tile::causal_panels; task += 8U) {
        const bool isq = task >= Tile::causal_panels;
        const unsigned tile = task % Tile::causal_panels;
        unsigned rt = 0U;
        if constexpr (Wide) {
            while (tile >= Tile::panel(rt + 1U, 0U)) ++rt;
        } else rt = tile == 0U ? 0U : 1U;
        const unsigned st = tile - Tile::panel(rt, 0U);
        const _Float16* lhs = isq ? Qs : Ks;
        f32x8 acc = {};
#pragma unroll
        for (unsigned p = 0; p < kD / 16U; ++p)
            acc = wmma(frag(lhs + (16U * rt + l16) * kSQ + 16U * p), frag(Ks + (16U * st + l16) * kSQ + 16U * p), acc);
        float* dst = isq ? QK : KK;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) dst[dot_index(16U * rt + 2U * e + rh, 16U * st + l16)] = acc[e];
    }
    __syncthreads();
    const auto prefix = [&](unsigned j, unsigned r) {
        if constexpr (Wide) {
            r = r < m - 1U ? r : m - 1U;
            return r < 32U ? Gs[j][r] : Gs[j][31U] + Gs[j][r];
        } else return Gs[j][r];
    };
    for (unsigned jb = 0; jb < group; jb += SolveBatch) {
        const unsigned batch = min(SolveBatch, group - jb);
        for (unsigned idx = tid; idx < batch * C * C; idx += 256U) {
            const unsigned local = idx / (C * C), j = jb + local, rs = idx % (C * C), r = rs / C, s = rs % C;
            const unsigned h = kh + j * key_heads;
            float d = 0.0F;
            if (s <= r) {
                if constexpr (FactorDecay) {
                    // Use the product only for normal bounded factors. Accept arbitrary fixture gates.
                    const bool bounded = Gs[j][C - 1U] >= -60.0F && Gs[j][C - 1U] <= 0.0F &&
                        Gs[j][r] >= -60.0F && Gs[j][r] <= 0.0F && Gs[j][s] >= -60.0F && Gs[j][s] <= 0.0F;
                    d = bounded ? (s == r ? 1.0F : decay[j][r] * inverse[j][s]) : expf(Gs[j][r] - Gs[j][s]);
                } else d = expf(prefix(j, r) - prefix(j, s));
            }
            A[local][r][s] = s < r ? Bs[j][r] * KK[dot_index(r, s)] * d : 0.0F;
            if (!Wide || s / 16U <= r / 16U)
                out.tp16[((static_cast<std::uint64_t>(h) * n + chunk) * 2U + 1U) * Tile::matrix_elements + Tile::index(r, s)] =
                    static_cast<_Float16>(s <= r ? QK[dot_index(r, s)] * d : 0.0F);
        }
        __syncthreads();
        // T = (I + A)^-1, pivot order ascending. A wave owns four (C32) or eight (C64)
        // columns; C64 gives each lane one row from each half of the solve.
        constexpr unsigned Cols = C / 8U;
        for (unsigned local = 0; local < batch; ++local) {
            const unsigned j = jb + local, h = kh + j * key_heads, j0 = Cols * wave;
            const auto matrix = (static_cast<std::uint64_t>(h) * n + chunk) * 2U * Tile::matrix_elements;
            float x[Cols];
            [[maybe_unused]] float hi[Cols];
#pragma unroll
            for (unsigned c = 0; c < Cols; ++c) {
                x[c] = lane == j0 + c ? 1.0F : 0.0F;
                if constexpr (Wide) hi[c] = lane + 32U == j0 + c ? 1.0F : 0.0F;
            }
#pragma unroll
            for (unsigned p = 0; p < (Wide ? 32U : 31U); ++p) {
                if (p < j0) continue;
                const float a = A[local][lane][p];
#pragma unroll
                for (unsigned c = 0; c < Cols; ++c) {
                    const float xp = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[c]), static_cast<int>(p)));
                    x[c] = fmaf(-a, xp, x[c]);
                    if constexpr (Wide) hi[c] = fmaf(-A[local][lane + 32U][p], xp, hi[c]);
                }
            }
            if constexpr (Wide) {
#pragma unroll
                for (unsigned p = 0; p < 31U; ++p) {
                    if (p + 32U < j0) continue;
                    const float a = A[local][lane + 32U][p + 32U];
#pragma unroll
                    for (unsigned c = 0; c < Cols; ++c) {
                        const float xp = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(hi[c]), static_cast<int>(p)));
                        hi[c] = fmaf(-a, xp, hi[c]);
                    }
                }
            }
            const auto store = [&](unsigned row, const float (&values)[Cols]) {
                if (Wide && j0 / 16U > row / 16U) return;
                _Float16 t[Cols];
#pragma unroll
                for (unsigned c = 0; c < Cols; ++c) t[c] = static_cast<_Float16>(values[c] * Bs[j][j0 + c]);
                using Packed = std::conditional_t<Wide, u32x4, u32x2>;
                Packed packed;
                __builtin_memcpy(&packed, t, sizeof(packed));
                *reinterpret_cast<Packed*>(out.tp16 + matrix + Tile::index(row, j0)) = packed;
            };
            store(lane, x);
            if constexpr (Wide) store(lane + 32U, hi);
        }
        if constexpr (Wide) __syncthreads();
    }
}
