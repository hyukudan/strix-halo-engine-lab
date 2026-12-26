// Each block owns one expert. Its slot is leased through both projections,
// and the readiness mask is frozen before either pass. Share the volatile
// guard and slot lookup in the table word that MXFP4 leaves unused.
template <WeightFormat Format, class View>
__device__ __forceinline__ unsigned long long projection_offset(const View& view, unsigned expert,
                                                                unsigned long long* grid) {
    if constexpr (Format == WeightFormat::mxfp4) {
        if (view.resident.slot_of) {
            if (threadIdx.x == 0U)
                grid[0] = view.resident.template offset<Format>(expert, view.expert_stride_bytes);
            __syncthreads();
            return grid[0];
        }
    }
    return view.resident.template offset<Format>(expert, view.expert_stride_bytes);
}

// Included beside the staged A8 helpers. Four logical wave32 lanes per
// physical lane preserve the b17 chain and both high butterfly stages.
template<unsigned Rows>
__device__ __forceinline__ void down_octet(const unsigned char* row, const signed char* codes,
                                           const float* scales, unsigned count, float (&out)[Rows]) {
    const unsigned lane = threadIdx.x % 8U;
    float partial[4][Rows]{};
#pragma unroll
    for (unsigned i = 0; i < 9; ++i) {
        const unsigned g = lane + 8U * i;
        const auto q = decode_raw(load_raw<WeightFormat::mxfp4>(row, g), nullptr);
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            if (r >= count) continue;
            const unsigned at = r * 72U + g;
            const auto* x = reinterpret_cast<const int4*>(codes + at * 32U);
            partial[i % 4][r] += static_cast<float>(signed_dot(q.w, x[0], x[1])) * (q.scale * scales[at]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        if (r >= count) continue;
        float v = (partial[0][r] + partial[2][r]) + (partial[1][r] + partial[3][r]);
#pragma unroll
        for (int d = 4; d; d /= 2) v += __shfl_xor(v, d, 8);
        out[r] = v;
    }
}

// out[output(entry) * outputs + o] for the W outputs of each wave; Waves waves per block. Early: the first
// group of every weight row is issued before the activations are staged.
template <WeightFormat Format, unsigned MaxRows, unsigned W, unsigned Waves, bool Early, bool Tail = false, bool Octets = false, bool MallNt = false>
__global__ __launch_bounds__(32U * Waves) void routes_product_kernel(RoutesProductView view, unsigned dense_rows,
                                                                            unsigned dense_experts) {
    extern __shared__ int4 staged[];
    __shared__ unsigned long long grid[grid_words<Format>];
    if constexpr (Format == WeightFormat::iq2_xxs) load_grid(grid);
    if constexpr (Format == WeightFormat::cb4) load_table(grid, view.table);
    const auto range = entry_range(view.routes, dense_rows);
    if (range.count == 0U) return; // padded union slot without entries (routes built on the device)
    if constexpr (Format == WeightFormat::mxfp4)
        if (view.resident.ready && (view.resident.ready[range.expert] != 0) != view.resident.hits) return;
    auto* lds_codes = reinterpret_cast<signed char*>(staged);
    auto* lds_deltas = reinterpret_cast<float*>(lds_codes + static_cast<unsigned long long>(MaxRows) * view.width);
    constexpr unsigned lanes = Octets ? 8U : 32U;
    const unsigned first = (blockIdx.x * Waves * (32U / lanes) + threadIdx.x / lanes) * W;
    const bool active = first < view.outputs;
    const auto* base = static_cast<const unsigned char*>(view.weights) + projection_offset<Format>(view, range.expert, grid);
    const unsigned char* rows[W];
#pragma unroll
    for (unsigned w = 0; w < W; ++w) rows[w] = base + static_cast<unsigned long long>(min(first + w, view.outputs - 1U)) * view.row_bytes;
    RawGroup<Format> first_groups[W];
    if constexpr (Early) load_first<Format, W, Tail, MallNt>(rows, view.width, first_groups);
    // Entries are staged MaxRows at a time; an entry's result does not depend on the others.
    for (unsigned chunk = 0; chunk < range.count; chunk += MaxRows) {
        const EntryRange part{range.begin + chunk, min(MaxRows, range.count - chunk), range.expert};
        if (chunk) __syncthreads();
        stage_rows(view.routes, part, view.codes, view.deltas, view.width, lds_codes, lds_deltas);
        if (!active) continue;
        float acc[W][MaxRows];
        if constexpr (Octets) {
            static_assert(Format == WeightFormat::mxfp4 && W == 1 && !Early && !Tail);
            down_octet<MaxRows>(rows[0], lds_codes, lds_deltas, part.count, acc[0]);
        } else accumulate_rows<Format, MaxRows, W, Tail, MallNt>(rows, lds_codes, lds_deltas, part.count, view.width, grid, acc, first_groups,
                                                  Early && chunk == 0U);
        if (threadIdx.x % lanes != 0U) continue;
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (r < part.count) {
                const unsigned long long output = entry_output(view.routes, part.begin + r, dense_experts);
#pragma unroll
                for (unsigned w = 0; w < W; ++w)
                    if (first + w < view.outputs) view.out[output * view.outputs + first + w] = acc[w][r];
            }
    }
}

// Fused gate/up: each wave owns 32 / waves outputs of both matrices (32 outputs per block); the block
// then applies the clamped SwiGLU to its 32 outputs of every entry and A8-quantizes them as one group.
// Waves: waves per block (32 / Waves outputs each). Early: every wave issues the first group of its
// weight rows before the activations are staged.
template <WeightFormat Format, unsigned MaxRows, unsigned Waves, bool Early>
__global__ __launch_bounds__(32U * Waves) void gate_up_kernel(GateUpView view) {
    constexpr unsigned outs = 32U / Waves;
    extern __shared__ int4 staged[];
    __shared__ unsigned long long grid[grid_words<Format>];
    __shared__ float tile[2][MaxRows][32];
    if constexpr (Format == WeightFormat::iq2_xxs) load_grid(grid);
    if constexpr (Format == WeightFormat::cb4) load_table(grid, view.table);
    const auto range = entry_range(view.routes, 0U);
    if (range.count == 0U) return; // padded union slot without entries (routes built on the device)
    if constexpr (Format == WeightFormat::mxfp4)
        if (view.resident.ready && (view.resident.ready[range.expert] != 0) != view.resident.hits) return;
    auto* lds_codes = reinterpret_cast<signed char*>(staged);
    auto* lds_deltas = reinterpret_cast<float*>(lds_codes + static_cast<unsigned long long>(MaxRows) * view.hidden);
    const unsigned wave = threadIdx.x / 32U, lane = threadIdx.x % 32U, first = blockIdx.x * 32U + wave * outs;
    const unsigned long long expert_base = projection_offset<Format>(view, range.expert, grid);
    const unsigned char* rows[2U * outs];
#pragma unroll
    for (unsigned w = 0; w < outs; ++w) {
        rows[w] = static_cast<const unsigned char*>(view.gate) + expert_base + static_cast<unsigned long long>(first + w) * view.row_bytes;
        rows[w + outs] = static_cast<const unsigned char*>(view.up) + expert_base + static_cast<unsigned long long>(first + w) * view.row_bytes;
    }
    RawGroup<Format> first_groups[2U * outs];
    if constexpr (Early) load_first<Format, 2U * outs>(rows, view.hidden, first_groups);
    // Entries are staged MaxRows at a time; an entry's result does not depend on the others.
    for (unsigned chunk = 0; chunk < range.count; chunk += MaxRows) {
        const EntryRange part{range.begin + chunk, min(MaxRows, range.count - chunk), range.expert};
        if (chunk) __syncthreads();
        stage_rows(view.routes, part, view.codes, view.deltas, view.hidden, lds_codes, lds_deltas);
        float acc[2U * outs][MaxRows];
        accumulate_rows<Format, MaxRows, 2U * outs>(rows, lds_codes, lds_deltas, part.count, view.hidden, grid, acc, first_groups,
                                                    Early && chunk == 0U);
        if (lane == 0U)
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < part.count)
#pragma unroll
                    for (unsigned w = 0; w < outs; ++w) {
                        tile[0][r][wave * outs + w] = acc[w][r];
                        tile[1][r][wave * outs + w] = acc[w + outs][r];
                    }
        __syncthreads();
        for (unsigned e = wave; e < part.count; e += Waves) {
            const unsigned long long slot = view.routes.outputs[part.begin + e];
            const unsigned at = blockIdx.x * 32U + lane, groups = view.inter / 32U;
            const float g = tile[0][e][lane], u = tile[1][e][lane];
            if (view.gate_out) { view.gate_out[slot * view.inter + at] = g; view.up_out[slot * view.inter + at] = u; }
            const float act = swiglu_clamped(g, u, view.limit);
            float amax = fabsf(act);
            for (int stride = 16; stride; stride /= 2) amax = fmaxf(amax, __shfl_xor(amax, stride, 32));
            const bool tiny = amax > 0.0F && amax < 0x1p-119F;
            const float delta = amax == 0.0F || tiny ? 1.0F : amax / 127.0F;
            const float rounded = tiny ? 0.0F : rintf(act / delta);
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            int sum = code;
            for (int stride = 16; stride; stride /= 2) sum += __shfl_xor(sum, stride, 32);
            view.act_codes[slot * view.inter + at] = static_cast<signed char>(code);
            if (lane == 0U) { view.act_deltas[slot * groups + blockIdx.x] = delta; view.act_sums[slot * groups + blockIdx.x] = sum; }
        }
    }
}
