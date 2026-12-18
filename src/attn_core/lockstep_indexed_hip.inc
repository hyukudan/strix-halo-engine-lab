// The all-visible specialization of indexed attention. Index keys stay in the
// native state and journal. The selector would return [0, visible), so the
// index query and block scores have no consumers here. Keep the native KV row
// stride, but append and attend only the rank's heads.
namespace retained_qsa {
struct View {
    const std::uint64_t* position;
    unsigned* status;
    unsigned capacity, maximum, first_kv, kv_width, heads;
    EagerGeometry geometry;

    __device__ unsigned visible(unsigned r) const {
        const auto token = *position + r;
        if (token >= capacity) {
            if (status) atomicOr(status, 2U);
            return 0;
        }
        return static_cast<unsigned>(token) + 1U;
    }
};

template <class... Source>
__global__ void normalize(View view, QsaRowsNormSetViews<8> sets, float epsilon, unsigned rotary, float theta,
                          Source... source) {
    const auto r = blockIdx.y;
    const auto n = view.visible(r);
    if (!n) return;
    const unsigned set = blockIdx.x < view.heads ? 0U : 1U;
    norm_rope_head_body<SmallWeightKind::f32, Source...>(blockIdx.x - sets.first[set],
        {sets.values[set][r], false}, sets.first[set + 1U] - sets.first[set], view.geometry.head_dim,
        sets.stride[set], sets.weights[set], epsilon, rotary, theta, n - 1U, {nullptr, view.capacity, view.status}, source...);
}

__global__ void append(View view, QsaRowsStoreViews<8> rows, std::uint16_t* raw, std::uint16_t* kv,
                       unsigned index_dim, QsaRowsSelectViews<8> chosen) {
    const auto r = blockIdx.y;
    const auto n = view.visible(r);
    if (!n) return;
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) chosen.selected[r][i] = i;
    if (i < index_dim) qsa_store_raw_key<8>(rows.index_key[r], raw, rows.journal, n - 1U, r, index_dim, i);
    if (i < view.kv_width) {
        const auto width = view.geometry.kv_width();
        const auto offset = strix::attn::norm_rope_append::kv_row_offset(n - 1U, width) + view.first_kv + i;
        kv[offset] = float_to_bf16(rows.k[r][i]);
        kv[offset + width] = float_to_bf16(rows.v[r][i]);
    }
}

// One wave uses the same queries and score tree as the native window. Only
// the number of visible slots comes from the live device frontier.
__global__ __launch_bounds__(256)
void scores(View view, QsaRowsAttentionViews<8> rows, const std::uint16_t* keys) {
#pragma clang fp contract(off)
    constexpr unsigned per_wave = 2U;
    const auto r = blockIdx.z, head = blockIdx.y;
    const auto first = (blockIdx.x * 8U + threadIdx.x / 32U) * per_wave;
    const auto n = view.visible(r);
    if (first >= n) return;
    const QsaEagerOperands<false> operands{rows.query<false>(r), keys + view.first_kv};
    float query[8];
    strix::attn_core::eager_selected::wave_query(view.geometry, head, operands, query);
    auto* out = rows.scores[r] + std::size_t{head} * view.maximum + first;
    strix::attn_core::eager_selected::wave_scores<per_wave>(rows.selected[r], first, n, view.geometry, head,
        operands, query, [&](unsigned i, float s) { out[i] = s; });
}

template<bool Value>
__global__ __launch_bounds__(256)
void tail(View view, QsaRowsAttentionViews<8> rows, const std::uint16_t* keys) {
    const auto r = blockIdx.y, n = view.visible(r);
    if (!n) return;
    const GraphSelectionArguments control{{nullptr, view.capacity, view.status}, 0U, 0U};
    if constexpr (Value)
        attention_output_body(rows.query<false>(r), keys + view.first_kv, rows.selected[r], rows.scores[r],
            n, view.maximum, view.geometry.attention_heads, view.geometry.kv_heads, view.geometry.head_dim,
            rows.image(r), control);
    else attention_softmax_body(rows.scores[r], n, view.maximum, control);
}

template<unsigned Rows>
void enqueue(const QsaKnownRows<Rows>& inputs, const HipIndexedAttentionLauncherConfig& config,
             dist::lockstep::Execution& binding, const std::uint64_t* position) {
    static_assert(Rows == 1U || Rows == 2U || Rows == 4U || Rows == 8U);
    const auto& a = inputs.row[0];
    const auto& t = a.tensors;
    const auto& model = config.model;
    if (!position || model.attention_kv_storage != AttentionKvStorage::bf16 ||
        a.head_dim != kThreads || a.kv_heads % 2U || a.attention_heads % a.kv_heads ||
        a.workspace.compact_qsa_inputs || a.workspace.compact_attention_output ||
        config.dense_a8_projections || config.dense_trellis_projections ||
        t.q.manifest->ggml_type != 8U || t.k.manifest->ggml_type != 8U || t.v.manifest->ggml_type != 8U ||
        t.out.manifest->ggml_type != 8U || t.index_k.manifest->ggml_type != 30U ||
        t.q_norm.manifest->ggml_type != 0U || t.k_norm.manifest->ggml_type != 0U)
        throw std::invalid_argument("unadmitted indexed attention head partition");
    const auto stream = binding.stream;
    const auto rank = binding.routed.rank;
    const auto heads = dist::lockstep::split_heads(a.attention_heads, rank);
    const auto kv = dist::lockstep::split_heads(a.kv_width, rank);
    const unsigned first = heads.first * a.head_dim;
    const auto maximum = checked_u32(a.workspace_layout.maximum_selected_tokens, "maximum_selected_tokens");
    const auto capacity = checked_u32(std::min<std::uint64_t>({a.session_layout->context_tokens, model.indexer_budget,
        maximum}), "indexed attention replay capacity");
    if (!capacity || inputs.position[Rows - 1U] >= capacity)
        throw std::invalid_argument("indexed attention partition exceeds all-visible budget");
    const View view{position, a.dynamic_position.status, capacity, maximum, kv.first, kv.count, heads.count,
                    {a.attention_heads, a.kv_heads, a.head_dim}};
    QsaInputRowsSite<Rows> full{}, local{};
    full.width = a.hidden;
    full.segments = q8_rows::segments({{reinterpret_cast<const void*>(t.q.runtime->address), a.q_gate_width},
        {reinterpret_cast<const void*>(t.k.runtime->address), a.kv_width},
        {reinterpret_cast<const void*>(t.v.runtime->address), a.kv_width}});
    QsaRowsInputViews<Rows> index{};
    index.weights[0] = reinterpret_cast<const void*>(t.index_k.runtime->address);
    index.first[1] = a.index_dim;
    index.count = 1U;
    QsaRowsNormSetViews<8> sets{};
    sets.first[1] = heads.count; sets.first[2] = heads.count + a.kv_heads / 2U;
    sets.stride[0] = 2U * a.head_dim; sets.stride[1] = a.head_dim;
    sets.weights[0] = reinterpret_cast<const void*>(t.q_norm.runtime->address);
    sets.weights[1] = reinterpret_cast<const void*>(t.k_norm.runtime->address);
    QsaRowsStoreViews<8> store{};
    store.journal = inputs.journal;
    QsaRowsSelectViews<8> selected{};
    QsaRowsAttentionViews<8> attention{};
    std::array<float*, Rows> complete{};
    for (unsigned r = 0; r < Rows; ++r) {
        const auto& w = inputs.row[r].workspace;
        full.input[r] = index.input[r] = reinterpret_cast<const std::uint16_t*>(inputs.row[r].input.address);
        index.output[0][r] = w.current_index_key;
        full.output[0][r] = w.q_gate; full.output[1][r] = w.current_k; full.output[2][r] = w.current_v;
        sets.values[0][r] = w.q_gate + first * 2U;
        sets.values[1][r] = w.current_k + kv.first;
        store.index_key[r] = w.current_index_key;
        store.k[r] = sets.values[1][r]; store.v[r] = w.current_v + kv.first;
        selected.selected[r] = w.selected_indices;
        attention.selected[r] = w.selected_indices; attention.q_gate[r] = sets.values[0][r];
        attention.scores[r] = w.attention_scores; attention.output[r] = w.attention_output + first;
        complete[r] = w.attention_output;
    }
    dist::lockstep::append_q8_range(local, full, 0U, first * 2U, heads.count * a.head_dim * 2U);
    for (unsigned i = 1; i < 3U; ++i) dist::lockstep::append_q8_range(local, full, i, kv.first, kv.count);
    q8_rows::launch(local, false, stream);
    if constexpr (Rows == 1U) launch_linear_to_float(t.index_k, a.input, a.hidden, a.index_dim,
        a.workspace.current_index_key, config.prefetch_q8_input, config.prefetch_stats.get());
    else launch_qsa_rows_input<WeightKind::bf16, Rows>(false, false, index, a.hidden, stream);
    with_qwen_rotary(model, stream, [&](auto... source) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(normalize<decltype(source)...>),
            dim3(sets.first[2], Rows), dim3(a.head_dim), 2ULL * a.head_dim * sizeof(float), stream,
            view, sets, model.rms_norm_epsilon, checked_u32(model.rotary_dim(), "rotary_dim"),
            model.rope_theta, source...);
    });
    check_hip(hipGetLastError(), "normalize partitioned attention");
    auto* state = reinterpret_cast<std::uint16_t*>(a.kv_state.address);
    const auto items = std::max({a.index_dim, capacity, kv.count});
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, append, dim3((items + kThreads - 1U) / kThreads, Rows), dim3(kThreads),
        0, stream, view, store, reinterpret_cast<std::uint16_t*>(a.raw_state.address), state, a.index_dim, selected);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, scores, dim3((capacity + 15U) / 16U, heads.count, Rows),
        dim3(kThreads), 0, stream, view, attention, state);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tail<false>), dim3(heads.count, Rows), dim3(kThreads),
        0, stream, view, attention, state);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(tail<true>), dim3(heads.count, Rows), dim3(a.head_dim),
        0, stream, view, attention, state);
    check_hip(hipGetLastError(), "partitioned attention rows");
    if (binding.project_output) {
        dist::lockstep::OutputProjection projection{reinterpret_cast<const void*>(t.out.runtime->address),
            Rows, 1U, a.attention_width, a.hidden};
        for (unsigned r = 0; r < Rows; ++r) {
            projection.input[r] = complete[r];
            projection.output[r] = reinterpret_cast<std::uint16_t*>(inputs.row[r].output.address);
        }
        binding.project_output(projection);
        return;
    }
    dist::lockstep::gather_heads(binding, complete, 1U, a.attention_width);
    QsaRowsOutputViews<Rows> out{};
    for (unsigned r = 0; r < Rows; ++r) {
        out.input[r] = complete[r];
        out.output[r] = reinterpret_cast<std::uint16_t*>(inputs.row[r].output.address);
    }
    if constexpr (Rows == 1U) launch_linear_float_to_bf16(t.out, complete[0], a.attention_width, a.hidden,
        a.output, config.wave8_q8_output);
    else launch_qsa_rows_output<WeightKind::q8_0, Rows>(config.wave8_q8_output, false, out,
        reinterpret_cast<const void*>(t.out.runtime->address), a.attention_width, a.hidden, stream);
    check_hip(hipGetLastError(), "partitioned attention output");
}
} // namespace retained_qsa

void launch_partitioned_indexed_step(const PreparedIndexedLaunch& a, const HipIndexedAttentionLauncherConfig& config,
                                     dist::lockstep::Execution& binding) {
    QsaKnownRows<1U> rows{};
    rows.row[0] = a;
    retained_qsa::enqueue(rows, config, binding, a.dynamic_position.position);
}
