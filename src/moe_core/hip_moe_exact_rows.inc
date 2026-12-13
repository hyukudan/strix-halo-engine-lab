// Shared MoE core: the exact window routed-rows kernels (union summary, grouped gate/up on the wave-rows chunk and
// tree helpers, commit). Textual fragment included inside the launcher's namespace; the including file provides
// ExactAddr, WeightKind, q51_known_rows::Summary, the q4k / q51 wave chunks, virtual256_tree and the load / store
// helpers. Model launchers only bind and launch.
// The completion Summary of the union (hip_known_prefix_window check_completion): batches are each expert's pairs in
// chunks of at most min(rows, 8); unique rows per expert from the pair lists.
static_assert(kCohortOperatorMaxRows <= 128U);
template <bool Wide>
__global__ void exact_rows_summary_kernel(const std::uint32_t* offsets, const std::uint32_t* pairs, std::uint32_t experts,
    std::uint32_t top_k, std::uint32_t rows, std::uint32_t active, const std::uint32_t* status, q51_known_rows::Summary* s,
    std::uint32_t* touched_list) {
    // Fields in place (the header was cleared with the lists): no private copy of the histograms. touched_list (the
    // fill cursor, dead after the fill) receives the touched experts in ascending order; s->touched is their count.
    if (threadIdx.x != 0U || blockIdx.x != 0U) return;
    const auto bad = *status;
    s->status = bad; s->version = 1U; s->logical_rows = active; s->assignments = active * top_k;
    const auto cap = rows < 8U ? rows : 8U;
    std::uint32_t touched = 0, maximum = 0, duplicates = 0, batches = 0;
    for (std::uint32_t e = 0; e < experts && bad == 0U; ++e) {
        const auto n = offsets[e + 1U] - offsets[e];
        if (!n) continue;
        touched_list[touched++] = e;
        if (n > maximum) maximum = n;
        std::uint64_t seen_lo = 0, seen_hi = 0;
        for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) {
            const auto row = pairs[i] / top_k;
            const auto bit = UINT64_C(1) << (row % 64U);
            if (row < 64U) seen_lo |= bit;
            else seen_hi |= bit;
        }
        const auto unique = static_cast<std::uint32_t>(__popcll(seen_lo) + __popcll(seen_hi));
        const auto bucket = Wide && unique > 8U ? 8U : unique;
        ++s->rows_per_expert_histogram[bucket - 1U];
        duplicates += n - unique;
        batches += n / cap + (n % cap ? 1U : 0U);
        s->batch_size_histogram[cap - 1U] += n / cap;
        if (n % cap) ++s->batch_size_histogram[n % cap - 1U];
    }
    s->touched = touched; s->maximum_assignments = maximum; s->duplicate_assignments = duplicates; s->batches = batches;
}
// The plan of the window union in one block (strix/moe/exact_rows_plan.hpp): it replaces the clear of [0, offsets),
// exact_grouped_count_kernel, exact_grouped_scan_kernel, exact_grouped_fill_kernel and exact_rows_summary_kernel above.
// rows / routes / weights: the rows whose pairs are listed; summary_rows / active: the Summary's rows and logical rows.
// Every word the sequence leaves in [0, offsets + E + 1) is written with the sequence's value: the Summary, the status
// word, the zero gap up to the counts, the counts region (the fill cursor, its first `touched` words then the touched
// experts ascending) and the offsets. When no route is invalid each expert's list holds its pairs in ascending order
// (one order of the atomics fill); an invalid route or a nonfinite weight sets status 1 and no list is written (the
// fill stands down on the status word). Integer counts, prefix sums and histogram sums: any grouping is exact.
template <template <class> class Addr, bool Wide>
__global__ __launch_bounds__(moe_core::exact_plan_threads) void exact_rows_plan_kernel(Addr<const std::uint32_t> routes,
    Addr<const float> weights, std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts, std::uint32_t summary_rows,
    std::uint32_t active, q51_known_rows::Summary* s, std::uint32_t* status, std::uint32_t* counts, std::uint32_t* offsets,
    std::uint32_t* pairs) {
    constexpr std::uint32_t threads = moe_core::exact_plan_threads, invalid = 0xffffffffU;
    __shared__ std::uint32_t count[moe_core::exact_plan_max_experts], first[moe_core::exact_plan_max_experts];
    __shared__ std::uint32_t listed[moe_core::exact_plan_max_experts], route[moe_core::exact_plan_max_pairs];
    // 0 bad, 1 total pairs, 2 touched, 3 maximum, 4 duplicates, 5 batches, 8..15 rows histogram, 16..23 batch histogram.
    __shared__ std::uint32_t acc[24];
    const auto t = static_cast<std::uint32_t>(threadIdx.x);
    for (auto e = t; e < experts; e += threads) count[e] = 0U;
    if (t < 24U) acc[t] = 0U;
    __syncthreads();
    const auto assignments = rows * top_k;
    for (auto p = t; p < assignments; p += threads) {
        const auto e = *routes.at(p / top_k, p % top_k);
        const bool valid = e < experts && isfinite(*weights.at(p / top_k, p % top_k));
        route[p] = valid ? e : invalid;
        if (valid) atomicAdd(&count[e], 1U);
        else atomicOr(&acc[0], 1U);
    }
    __syncthreads();
    // Exclusive prefix sums of the counts and of the touched flags: wave 0, lane l owns the contiguous experts of
    // exact_grouped_scan_range (the scan kernel's partition).
    if (t < 32U) {
        const auto [lo, hi] = moe_core::exact_grouped_scan_range(experts, t);
        std::uint32_t local = 0, flags = 0;
        for (auto e = lo; e < hi; ++e) { local += count[e]; flags += count[e] != 0U ? 1U : 0U; }
        std::uint32_t inclusive = local, inclusive_flags = flags;
#pragma unroll
        for (unsigned d = 1U; d < 32U; d *= 2U) {
            const auto up = static_cast<std::uint32_t>(__shfl_up(static_cast<int>(inclusive), d, 32));
            const auto up_flags = static_cast<std::uint32_t>(__shfl_up(static_cast<int>(inclusive_flags), d, 32));
            if (t >= d) { inclusive += up; inclusive_flags += up_flags; }
        }
        auto sum = inclusive - local, touched = inclusive_flags - flags;
        for (auto e = lo; e < hi; ++e) {
            first[e] = sum; sum += count[e];
            if (count[e] != 0U) listed[touched++] = e;
        }
        if (t == 31U) { acc[1] = inclusive; acc[2] = inclusive_flags; }
    }
    __syncthreads();
    const bool ok = acc[0] == 0U;
    const auto cap = moe_core::exact_plan_batch_cap(summary_rows);
    for (auto e = t; e <= experts; e += threads) offsets[e] = e < experts ? first[e] : acc[1];
    for (auto e = t; ok && e < experts; e += threads) {
        const auto n = count[e];
        if (n == 0U) continue;
        auto k = first[e];
        const auto end = k + n;
        std::uint32_t unique = 0, last = invalid;
        for (std::uint32_t p = 0; p < assignments && k < end; ++p) {
            if (route[p] != e) continue;
            pairs[k++] = p;
            const auto row = p / top_k;
            if (row != last) { ++unique; last = row; }
        }
        const auto c = moe_core::exact_plan_expert(n, unique, cap, Wide);
        atomicMax(&acc[3], n);
        atomicAdd(&acc[4], c.duplicates);
        atomicAdd(&acc[5], c.batches);
        atomicAdd(&acc[8U + c.row_bucket], 1U);
        if (c.full_batches) atomicAdd(&acc[16U + cap - 1U], c.full_batches);
        if (c.tail) atomicAdd(&acc[16U + c.tail - 1U], 1U);
    }
    // The counts region as the sequence leaves it: the fill cursor (offsets[e + 1] after a fill, offsets[e] without
    // one), its first `touched` words overwritten by the touched experts.
    const auto touched = ok ? acc[2] : 0U;
    for (auto e = t; e < experts; e += threads) counts[e] = e < touched ? listed[e] : first[e] + (ok ? count[e] : 0U);
    // The zero words between the status word and the counts.
    for (auto* w = status + 1U + t; w < counts; w += threads) *w = 0U;
    __syncthreads();
    if (t == 0U) {
        *status = acc[0];
        q51_known_rows::Summary out{};
        out.status = acc[0]; out.touched = touched; out.batches = acc[5]; out.assignments = active * top_k;
        out.duplicate_assignments = acc[4]; out.maximum_assignments = acc[3]; out.logical_rows = active; out.version = 1U;
        for (std::uint32_t i = 0; i < 8U; ++i) {
            out.rows_per_expert_histogram[i] = acc[8U + i];
            out.batch_size_histogram[i] = acc[16U + i];
        }
        *s = out;
    }
}
// Gate/up of the window's (row, slot) pairs grouped by touched expert: blockIdx.y = touched expert index, z = role
// (gate, up), one output row per wave; the expert's pairs in list order through the wave-rows leaf chains + virtual256_tree, the serial per-row
// arithmetic, so each weight row is read from DRAM once per window and the later pairs hit the cache.
// Leaf.ahead > 0: the loads-ahead trait of the wave-rows leaves (hip_moe_wave_rows.inc) per pair: Leaf.ahead chunks
// issued, then applied in order (same bits); the launch admits it for whole 256-feature chunks of a wave_ahead_kind.
template <WeightKind Kind>
__host__ __device__ constexpr unsigned exact_packed_weight_row_bytes(unsigned width) {
    static_assert(wave_ahead_kind<Kind>);
    if (width % 256U != 0U) return 0U;
    if constexpr (Kind == WeightKind::q4_k) return (width / 256U) * static_cast<unsigned>(sizeof(Q4KBlock));
    else return (width / 32U) * static_cast<unsigned>(sizeof(Q51Block));
}

// Whole output tiles and their native 4-byte alignment are checked by the launcher. Every
// thread participates, and the original wave leaf reads the same bytes from the staged row.
__device__ __forceinline__ void stage_exact_weight_tile(std::uint32_t* tile, const void* weights,
    std::uint64_t first_row, unsigned row_bytes) {
    const auto row_words = row_bytes / sizeof(std::uint32_t);
    const auto* source = static_cast<const unsigned char*>(weights) + first_row * row_bytes;
    const auto* aligned = static_cast<const unsigned char*>(__builtin_assume_aligned(source, alignof(std::uint32_t)));
    for (auto i = threadIdx.x; i < 8U * row_words; i += blockDim.x) {
        __builtin_memcpy(tile + i, aligned + i * sizeof(std::uint32_t), sizeof(std::uint32_t));
    }
    __syncthreads();
}

template <WeightKind Kind, template <class> class Addr, WaveLeaf Leaf = kWaveLeafIncumbent, bool StageWeights = false>
__global__ __launch_bounds__(256) void exact_rows_gate_up_kernel(
    Addr<const std::conditional_t<Leaf.stage_h32, float, std::uint16_t>> input, std::uint32_t top_k,
    const void* gate, const void* up, std::uint32_t input_width, std::uint32_t output_width, const std::uint32_t* touched_list,
    const q51_known_rows::Summary* summary, const std::uint32_t* offsets, const std::uint32_t* pairs, Addr<float> slots,
    const std::uint32_t* status) {
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (out >= output_width) return;  // wave-uniform
    const auto expert = touched_list[blockIdx.y];
    const auto role = static_cast<std::uint32_t>(blockIdx.z);
    const void* weights = role == 0U ? gate : up;
    auto row = static_cast<std::uint64_t>(expert) * output_width + out;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    if constexpr (StageWeights) {
        extern __shared__ std::uint32_t weight_tile[];
        if (end - begin > 1U) {
            stage_exact_weight_tile(weight_tile, weights, row - out % 8U, exact_packed_weight_row_bytes<Kind>(input_width));
            weights = weight_tile;
            row = out % 8U;
        }
    }
    for (auto i = begin; i < end; ++i) {
        const auto p = pairs[i];
        const auto* in = input.at(p / top_k, 0U);
        const std::uint64_t rows[1] = {row};
        float partial[1][8] = {};
        if constexpr (Leaf.ahead > 0U) {
            static_assert(!Leaf.stage_h32 && wave_ahead_kind<Kind>);
            const auto chunks = input_width / 256U;
            for (std::uint32_t base = 0; base < chunks; base += Leaf.ahead) {
                WaveRawChunk<Kind, std::uint16_t> raw[Leaf.ahead];
#pragma unroll
                for (unsigned c = 0; c < Leaf.ahead; ++c)
                    wave_raw_load<Kind>(in, weights, input_width, row, 256U * min(base + c, chunks - 1U), lane, raw[c]);
                __builtin_amdgcn_sched_barrier(0);  // every load of the group before the first FMA
#pragma unroll
                for (unsigned c = 0; c < Leaf.ahead; ++c)
                    if (base + c < chunks) wave_raw_apply<Kind>(raw[c], lane, partial[0]);
            }
            wave_reduce_expert<Kind>(partial[0], lane);
            if (lane == 0U) slots.at(p / top_k, p % top_k)[role * output_width + out] = partial[0][0];
            continue;
        }
        // wave_rows_gate_up_kernel's leaf loop at Rows = 1 (wave_block_chunk / load_weight, the same chains).
        for (std::uint32_t chunk = 0; chunk < input_width; chunk += 256U) {
            if (wave_block_chunk<Kind, Leaf.stage_h32>(in, weights, input_width, rows, chunk, lane, partial)) continue;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const auto feature = wave_feature<Kind>(chunk, lane, j);
                if (feature < input_width)
                    partial[0][j] += load_expert_activation<Kind>(in, feature) * load_weight<Kind>(weights, input_width, row, feature);
            }
        }
        wave_reduce_expert<Kind>(partial[0], lane);
        if (lane == 0U) slots.at(p / top_k, p % top_k)[role * output_width + out] = partial[0][0];
    }
}
// Keep the narrow plan within 4 KiB of LDS. Wide windows can
// use 16 KiB per block, covering all 64 rows for top-8 in one band.
constexpr std::uint32_t kExactDownPairs = 512U;
constexpr std::uint32_t exact_down_band_rows(std::uint32_t active, std::uint32_t top_k) noexcept {
    return std::min(active, kExactDownPairs / top_k);
}
// Down of the window's (row, slot) pairs grouped by touched expert, on the same lists as the gate/up: one output row
// per wave, the touched experts ascending and each expert's pairs in list order through
// wave_rows_down_accumulate_kernel<1>'s leaf chains + tree. In the staged form, repeated pairs for an expert
// share the packed weight tile in LDS. The dots wait in LDS; then each row's chain current = current + dot_s * w_s runs
// over its slots in slot order from +0 and is stored once: the serial kernel's per-row values, one launch per window.
template <WeightKind Kind, template <class> class Addr, WaveLeaf Leaf = kWaveLeafIncumbent, bool StageWeights = false>
__global__ __launch_bounds__(256) void exact_rows_down_kernel(Addr<const float> slots,
    Addr<const float> route_weights, std::uint32_t top_k, const void* weights, std::uint32_t intermediate_size,
    std::uint32_t hidden_size, const std::uint32_t* touched_list, const q51_known_rows::Summary* summary,
    const std::uint32_t* offsets, const std::uint32_t* pairs, std::uint32_t active, std::uint32_t band_rows, Addr<float> accumulation,
    const std::uint32_t* status) {
    extern __shared__ float band_dots[];
    if (*status != 0U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= hidden_size) return;  // wave-uniform
    const auto band_begin = static_cast<std::uint32_t>(blockIdx.y) * band_rows;
    const auto band_end = band_begin + band_rows < active ? band_begin + band_rows : active;
    const auto pair_begin = band_begin * top_k, pair_end = band_end * top_k;
    auto* const dots = band_dots + wave * band_rows * top_k;  // only lane 0 reads and writes this slice
    constexpr bool distributed = requires { accumulation.publish(0U, 0U, 0U, 0.0F); };
    const auto publish = [&](unsigned p, float value) {
        if (lane != 0U) return;
        if constexpr (distributed) accumulation.publish(p, hidden_size, out, value);
        else dots[p - pair_begin] = value;
    };
    const auto touched = summary->touched;
    for (std::uint32_t t = 0; t < touched; ++t) {
        const auto expert = touched_list[t];
        const auto begin = offsets[expert], end = offsets[expert + 1U];
        auto row = static_cast<std::uint64_t>(expert) * hidden_size + out;
        if constexpr (requires { slots.first_column; }) row += slots.first_column;
        const void* selected_weights = weights;
        if constexpr (StageWeights) {
            // Staging is selected only when the band covers every active row.
            if (end - begin > 1U) {
                auto* tile = reinterpret_cast<std::uint32_t*>(band_dots + 8U * band_rows * top_k);
                stage_exact_weight_tile(tile, weights, row - out % 8U, exact_packed_weight_row_bytes<Kind>(intermediate_size));
                selected_weights = tile;
                row = out % 8U;
            }
        }
        const std::uint64_t rows[1] = {row};
        for (auto i = begin; i < end; ++i) {
            const auto p = pairs[i];
            if (p < pair_begin || p >= pair_end) continue;
            const auto* intermediate = [&] {
                if constexpr (requires { slots.activation(p, intermediate_size); })
                    return slots.activation(p, intermediate_size);
                else return slots.at(p / top_k, 0U) + 2ULL * (p % top_k) * intermediate_size;
            }();
            float partial[1][8] = {};
            if constexpr (Leaf.ahead > 0U) {  // loads-ahead trait (exact_rows_gate_up_kernel), same bits
                static_assert(!Leaf.stage_h32 && wave_ahead_kind<Kind>);
                const auto chunks = intermediate_size / 256U;
                for (std::uint32_t base = 0; base < chunks; base += Leaf.ahead) {
                    WaveRawChunk<Kind, float> raw[Leaf.ahead];
#pragma unroll
                    for (unsigned c = 0; c < Leaf.ahead; ++c)
                        wave_raw_load<Kind>(intermediate, selected_weights, intermediate_size, rows[0], 256U * min(base + c, chunks - 1U), lane, raw[c]);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (unsigned c = 0; c < Leaf.ahead; ++c)
                        if (base + c < chunks) wave_raw_apply<Kind>(raw[c], lane, partial[0]);
                }
                wave_reduce_expert<Kind>(partial[0], lane);
                publish(p, partial[0][0]);
                continue;
            }
            for (std::uint32_t chunk = 0; chunk < intermediate_size; chunk += 256U) {
                if (wave_block_chunk<Kind, Leaf.stage_h32>(intermediate, selected_weights, intermediate_size, rows, chunk, lane, partial)) continue;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const auto feature = wave_feature<Kind>(chunk, lane, j);
                    if (feature < intermediate_size)
                        partial[0][j] += load_expert_activation<Kind>(intermediate, feature) *
                            load_weight<Kind>(selected_weights, intermediate_size, rows[0], feature);
                }
            }
            wave_reduce_expert<Kind>(partial[0], lane);
            publish(p, partial[0][0]);
        }
        // All waves finish reading this expert before the next expert reuses the tile.
        if constexpr (StageWeights) {
            if (end - begin > 1U) __syncthreads();
        }
    }
    if constexpr (distributed) return;
    if (lane != 0U) return;
    for (std::uint32_t r = band_begin; r < band_end; ++r) {
        const float* w = route_weights.at(r, 0U);
        float current = 0.0F;
        for (std::uint32_t s = 0; s < top_k; ++s) current = current + dots[(r - band_begin) * top_k + s] * w[s];
        if constexpr (requires { accumulation.check(current); }) accumulation.check(current);
        accumulation.at(r, 0U)[out] = current;
    }
}
// Rows from active on are left out of the union: their routed output is zero (the caller never accepts them).
template <template <class> class Addr>
__global__ void exact_rows_commit_kernel(Addr<const float> accumulation, Addr<std::uint16_t> output,
    std::uint32_t hidden_size, std::uint32_t active, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (index < hidden_size) store_activation(&output.at(r, 0U)[index], r < active ? accumulation.at(r, 0U)[index] : 0.0F);
}
