// prologue: prefill_prologue<true> (probe.hip:159-173) with quantize_row<true> (probe.hip:41-73). One CTA per row; the
// group -> warp mapping differs from HIP (1024 threads) but each group is computed by one warp exactly as in HIP and the
// flags are an OR, so every byte is the same.
__global__ __launch_bounds__(256) void prologue_kernel(Rows v, std::uint32_t clear_words) {
    const std::uint32_t row = blockIdx.x, t = threadIdx.x, lane = t & 31U, wave = t >> 5;
    __shared__ __align__(16) signed char local_codes[hidden];
    __shared__ float local_deltas[hidden / 32U];
    __shared__ int local_sums[hidden / 32U];
    __shared__ unsigned route_bits, bad;
    if (t == 0) { route_bits = 0U; bad = 0U; }
    float* clear = at(v.accumulation, row);
    for (std::uint32_t i = t; i < clear_words; i += blockDim.x) clear[i] = 0.0F;
    __syncthreads();
    if (t < top_k && (at(v.routes, row)[t] >= experts || !finite(at(v.route_weights, row)[t]))) atomicOr(&route_bits, invalid_route);
    __syncthreads();
    if (route_bits == 0U) {
        const std::uint16_t* input = at(v.input, row);
        for (std::uint32_t group = wave; group < hidden / 32U; group += blockDim.x / 32U) {
            const std::uint32_t i = group * 32U + lane;
            float x = __uint_as_float(static_cast<unsigned>(input[i]) << 16U);
            if (!finite(x)) { atomicOr(&bad, nonfinite_activation); x = 0.0F; }
            float a = fabsf(x);
            for (int s = 16; s != 0; s /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffU, a, s));
            float delta = a == 0.0F ? 1.0F : __fdiv_rn(a, 127.0F);
            if (!(delta > 0.0F) || !finite(delta)) { atomicOr(&bad, invalid_delta); delta = 1.0F; }
            const float rounded = rintf(__fdiv_rn(x, delta));
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            local_codes[i] = static_cast<signed char>(code);
            int sum = code;
            for (int s = 16; s != 0; s /= 2) sum += __shfl_xor_sync(0xffffffffU, sum, s);
            if (lane == 0) { local_deltas[group] = delta; local_sums[group] = sum; }
        }
    }
    __syncthreads();
    const unsigned failure = route_bits | bad;
    if (route_bits == 0U && bad == 0U) {
        std::int8_t* codes = at(v.codes, row);
        for (std::uint32_t i = t; i < hidden / 16U; i += blockDim.x)
            reinterpret_cast<int4*>(codes)[i] = reinterpret_cast<const int4*>(local_codes)[i];
        for (std::uint32_t i = t; i < hidden / 32U; i += blockDim.x) { at(v.deltas, row)[i] = local_deltas[i]; at(v.sums, row)[i] = local_sums[i]; }
    }
    if (t == 0) *at(v.status, row) = failure;
}

// ---------------------------------------------------------------------------------------------------------------------
// csr: assemble_prefill_row_offsets_waves (known_rows.hip:460-532) with cap 16, transcribed (32 waves of 32 lanes; the AMD
// ballot/shfl peer loop becomes __match_any_sync, and a __syncwarp separates the position reads from the leader updates,
// which the AMD wave executes in lockstep). Also emits this port's tiles (runs of <= tcap assignments of one expert, cut at
// multiples of tcap of the expert's run). tcap is a compile-time trait: tile_rows (64) for every route, kWideRows (128) for
// the wide tensor-core form, so the tile arithmetic stays folded constants.
template <unsigned tcap, bool parallel_duplicates> __global__ __launch_bounds__(1024) void csr_kernel(Rows v, std::uint32_t rows) {
    constexpr unsigned Waves = 32U, cap = hip_batch;
    const Csr& csr = v.csr;
    const unsigned t = threadIdx.x, lane = t & 31U, wave = t / 32U, count = rows * top_k, span = (count + Waves - 1U) / Waves;
    const unsigned first = wave * span, last = min(count, first + span);
    __shared__ unsigned position[Waves][256], n_of[512], scan[4][512], hist[16], failure, status, duplicates, maximum;
    if (t == 0) { failure = 0U; status = 0U; duplicates = 0U; maximum = 0U; }
    if (t < 16U) hist[t] = 0U;
    for (unsigned k = t; k < Waves * 256U; k += 1024U) position[k / 256U][k % 256U] = 0U;
    __syncthreads();
    const auto expert_at = [&](unsigned a) { return at(v.routes, a / top_k)[a % top_k]; };
    for (unsigned a = first + lane; a < last; a += 32U) {
        const unsigned e = expert_at(a);
        if (e >= experts || !finite(at(v.route_weights, a / top_k)[a % top_k])) atomicOr(&failure, invalid_route);
        else atomicAdd(&position[wave][e / 2U], 1U << (16U * (e & 1U)));
    }
    for (unsigned r = t; r < rows; r += 1024U) { const unsigned s = *at(v.status, r); if (s) atomicOr(&status, s); }
    __syncthreads();
    const auto fail_summary = [&] {
        if (t < 32U) csr.summary[t] = t == 0U ? failure | status : t == 3U ? count : t == 6U ? rows : t == 7U ? 1U : 0U;
        if (t == 0U) *csr.tile_count = 0U;
    };
    if (failure) { fail_summary(); return; }
    if (t < 256U) {
        unsigned lo = 0U, hi = 0U;
        for (unsigned w = 0; w < Waves; ++w) { const unsigned c = position[w][t]; position[w][t] = lo | hi << 16U; lo += c & 65535U; hi += c >> 16U; }
        if (lo > 65535U || hi > 65535U) atomicOr(&failure, invalid_route);
        n_of[2U * t] = lo; n_of[2U * t + 1U] = hi;
    }
    __syncthreads();
    if (failure) { fail_summary(); return; }
    const unsigned n = t < 512U ? n_of[t] : 0U, nb = (n + cap - 1U) / cap, nt = (n + tcap - 1U) / tcap;
    if (t < 512U) { scan[0][t] = n; scan[1][t] = n != 0U; scan[2][t] = nb; scan[3][t] = nt; }
    __syncthreads();
    for (unsigned d = 1U; d < 512U; d <<= 1U) {
        unsigned x[4] = {};
        if (t >= d && t < 512U) for (unsigned k = 0; k < 4U; ++k) x[k] = scan[k][t - d];
        __syncthreads();
        if (t >= d && t < 512U) for (unsigned k = 0; k < 4U; ++k) scan[k][t] += x[k];
        __syncthreads();
    }
    for (unsigned step = first; step < last; step += 32U) {
        const unsigned a = step + lane;
        const bool valid = a < last;
        const unsigned e = valid ? expert_at(a) : 0xffffffffU;
        const unsigned vm = __ballot_sync(0xffffffffU, valid);
        const unsigned peers = __match_any_sync(0xffffffffU, e) & vm;
        unsigned slot = 0U;
        if (valid) slot = scan[0][e] - n_of[e] + ((position[wave][e / 2U] >> (16U * (e & 1U))) & 65535U);
        __syncwarp();
        if (valid) {
            const unsigned below = peers & ((1U << lane) - 1U);
            const unsigned at_pos = slot + static_cast<unsigned>(__popc(below));
            csr.rows[at_pos] = a / top_k; csr.slots[at_pos] = a % top_k;
            if (below == 0U) atomicAdd(&position[wave][e / 2U], static_cast<unsigned>(__popc(peers)) << (16U * (e & 1U)));
        }
        __syncwarp();
    }
    __syncthreads();
    if (t < experts) {
        const unsigned off = scan[0][t] - n, touched = scan[1][t] - (n != 0U), batch = scan[2][t] - nb, tile = scan[3][t] - nt;
        csr.offsets[t] = off;
        if (t == experts - 1U) csr.offsets[experts] = off + n;
        if (n) {
            csr.touched[touched] = t; atomicMax(&maximum, n);
            for (unsigned b = 0; b < nb; ++b) {
                csr.batch_experts[batch + b] = t; csr.batch_begins[batch + b] = off + b * cap;
                atomicAdd(&hist[8U + min(8U, min(cap, n - b * cap)) - 1U], 1U);
            }
            for (unsigned b = 0; b < nt; ++b) { csr.tile_experts[tile + b] = t; csr.tile_begins[tile + b] = off + b * tcap; }
            if constexpr (!parallel_duplicates) {
                unsigned unique = 0U, previous = 0xffffffffU;
                for (unsigned k = 0; k < n; ++k) { const unsigned r = csr.rows[off + k]; unique += r != previous; previous = r; }
                atomicAdd(&hist[min(8U, unique) - 1U], 1U); atomicAdd(&duplicates, n - unique);
            }
        }
    }
    if constexpr (parallel_duplicates) {
        // Stable scatter groups equal rows. Compare across chunk boundaries too,
        // but never across experts. Every lane participates in every ballot.
        for (unsigned e = wave; e < experts; e += Waves) {
            const unsigned size = n_of[e];
            if (!size) continue;
            const unsigned off = scan[0][e] - size;
            unsigned unique = 0U;
            for (unsigned base = 0U; base < size; base += 32U) {
                const unsigned k = base + lane;
                const bool start = k < size && (k == 0U || csr.rows[off + k] != csr.rows[off + k - 1U]);
                unique += static_cast<unsigned>(__popc(__ballot_sync(0xffffffffU, start)));
            }
            if (lane == 0U) {
                atomicAdd(&hist[min(8U, unique) - 1U], 1U);
                atomicAdd(&duplicates, size - unique);
            }
        }
    }
    __syncthreads();
    if (t == 0U) { csr.batch_begins[scan[2][511]] = count; csr.tile_begins[scan[3][511]] = count; *csr.tile_count = scan[3][511]; }
    if (t < 32U)
        csr.summary[t] = t == 0U ? status : t == 1U ? scan[1][511] : t == 2U ? scan[2][511] : t == 3U ? count : t == 4U ? duplicates
            : t == 5U ? maximum : t == 6U ? rows : t == 7U ? 1U : t >= 8U && t < 24U ? hist[t - 8U] : 0U;
}

inline bool parallel_csr_duplicates() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_CSR_SKIP_DUP_SCAN", false, EnvFlagMatch::exact);
    return enabled;
}

template <unsigned tcap> void launch_csr(const Rows& v, std::uint32_t rows, cudaStream_t stream) {
    if (parallel_csr_duplicates()) csr_kernel<tcap, true><<<1, 1024, 0, stream>>>(v, rows);
    else csr_kernel<tcap, false><<<1, 1024, 0, stream>>>(v, rows);
}
