// The native union is also the global witness. Keep it intact and project
// only the local touched-list view. Independent of the atomic fill order,
// a slot's wire address is its expert prefix plus its ordered pair rank.
namespace routed_pair {
namespace ls = dist::lockstep;
using Summary = q51_known_rows::Summary;
struct LocalPlan {
    Summary local;
    unsigned left;
};
static_assert(sizeof(LocalPlan) <= 256U);

__global__ void partition(const Summary* summary, const unsigned* counts, const unsigned* offsets,
                          const unsigned* pairs, LocalPlan* plan, unsigned* local, unsigned* map,
                          unsigned rank, unsigned cap, unsigned* status, const unsigned* upstream, unsigned* header,
                          bool balance_tiles) {
    const unsigned i = threadIdx.x;
    const auto n = summary->assignments;
    __shared__ unsigned boundary;
    if (!i) boundary = 0U;
    __syncthreads();
    const auto touched = summary->touched;
    const bool admitted = !summary->status && !summary->duplicate_assignments && (!upstream || !*upstream);
    if (admitted && i < touched) {
        const auto e = counts[i], begin = offsets[e], end = offsets[e + 1U];
        if (balance_tiles) {
            const auto offer = ls::TileCut::offer(end, i + 1U, n, touched, cap);
            if (offer) atomicMax(&boundary, offer);
        } else if (ls::left_of_cut(begin, end - begin, n, 0U)) {
            atomicMax(&boundary, ((i + 1U) << 16U) | end);
        }
    }
    __syncthreads();
    const auto left = balance_tiles ? ls::TileCut::left(boundary) : boundary & 65535U;
    const auto cut = balance_tiles ? ls::TileCut::cut(boundary) : boundary >> 16U;
    const auto size = rank ? n - left : left;
    const bool ok = admitted && left <= cap && n - left <= cap;
    if (!i) {
        if (!ok) *status = 1U;
        plan->local.touched = ok ? (rank ? touched - cut : cut) : 0U;
        plan->left = left;
        if (header) *header = ok ? size : 0x80000000U;
    }
    if (!ok || i >= touched) return;
    const auto e = counts[i], begin = offsets[e], end = offsets[e + 1U];
    if ((i < cut) == (rank == 0U)) local[rank ? i - cut : i] = e;
    for (unsigned j = begin; j < end; ++j) {
        const unsigned p = pairs[j];
        unsigned index = begin;
        for (auto k = begin; k < end; ++k) index += pairs[k] < p;
        map[p] = ls::owner_slot(index, left);
    }
}

// The native plan still owns the global completion record. Only replace
// the private pair lists after that record has been published.
__global__ __launch_bounds__(256) void partition_rows(const Summary* summary, ExactAddr<const unsigned> routes,
    ExactAddr<const float> weights, unsigned rows, unsigned k, unsigned experts, unsigned rank,
    LocalPlan* plan, unsigned* local, unsigned* map, unsigned* status, const unsigned* upstream,
    unsigned* offsets, unsigned* pairs) {
    __shared__ moe_core::lockstep_ep::RowPartition<256U> split;
    const auto id = [=](unsigned p) { return *routes.at(p / k, p % k); };
    const auto item = split.build(rows, k, rank, id, [=](unsigned p) {
        return id(p) < experts && isfinite(*weights.at(p / k, p % k));
    });
    const unsigned i = threadIdx.x;
    const bool bad = split.invalid || summary->status || summary->duplicate_assignments || (upstream && *upstream);
    if (!i) {
        if (bad) *status = 1U;
        plan->local.touched = bad ? 0U : split.touched();
        plan->left = rows * (k / 2U);
        offsets[experts] = split.size();
    }
    if (bad) return;
    if (i < experts) offsets[i] = split.base(i);
    if (item.row < rows) {
        const auto code = split.code(item, rank);
        map[i] = code;
        if (item.owner == rank) {
            pairs[code & 65535U] = i;
            if (!split.offset(item)) local[split.tile(item.expert)] = item.expert;
        }
    }
}

// One extra address policy on the incumbent activation and down kernels.
// The activation skips peer slots and down stores its unweighted FP32 dot
// directly in the local image instead of materialising all dots in LDS.
template<class T>
struct Shard : ExactAddr<T> {
    const unsigned* map;
    unsigned rank;
    __device__ bool owns(unsigned p) const { return (map[p] >> 16U) == rank; }
    __device__ void publish(unsigned p, unsigned width, unsigned col, float value) const {
        this->base[(map[p] & 65535U) * width + col] = value;
    }
};

// In the narrow-intermediate form activation and output are the two
// wire images. Keep the 64-byte header clear so every activation row
// still has the alignment needed by the wave loads.
template<class T>
struct ActivationImage : Shard<T> {
    float* destination;
    __device__ void send(unsigned p, unsigned c, unsigned width, float value) const {
        destination[16U + (this->map[p] & 65535U) * width + c] = value;
    }
};

template<class T>
struct DownColumns : ExactAddr<T> {
    const unsigned* map = nullptr;
    const float* local[2]{};
    unsigned first_column = 0;
    const LocalPlan* plan = nullptr;
    unsigned assignments = 0;
    unsigned *status = nullptr, *aggregate = nullptr;

    __device__ const float* activation(unsigned p, unsigned width) const {
        const auto code = map[p];
        return local[code >> 16U] + 16U + (code & 65535U) * width;
    }
    __device__ void check(float value) const {
        if (__float_as_uint(local[0][0]) != plan->left ||
            __float_as_uint(local[1][0]) != assignments - plan->left || !isfinite(value)) {
            atomicOr(status, 1U);
            if (aggregate) atomicOr(aggregate, moe_core::graph_invalid_route);
        }
    }
};

template<class Wire>
__global__ void reduce_local(const float* slots, ExactAddr<const float> weights, const unsigned* map, unsigned rank,
                             unsigned width, unsigned k, const unsigned* status, Wire* tx) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= width) return;
    float sum = 0.0F;
    if (*status) sum = __uint_as_float(0x7fc00000U);
    else for (unsigned s = 0; s < k; ++s) {
        const unsigned code = map[r * k + s];
        if ((code >> 16U) == rank) sum = sum + slots[(code & 65535U) * width + c] * *weights.at(r, s);
    }
    store_activation(tx + r * width + c, sum);
}

template<class Wire, bool Exact>
__global__ void combine(const Wire* rank0, const Wire* rank1, ExactAddr<const float> weights, const unsigned* map,
                        unsigned width, unsigned k, unsigned rows, const LocalPlan* plan, ExactAddr<float> dst,
                        unsigned* status, unsigned* aggregate) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= width) return;
    bool bad = *status != 0U;
    if constexpr (Exact) {
        bad |= __float_as_uint(rank0[0]) != plan->left || __float_as_uint(rank1[0]) != rows * k - plan->left;
    }
    float sum = 0.0F;
    if (!bad) {
        if constexpr (Exact) {
            for (unsigned s = 0; s < k; ++s) {
                const auto code = map[r * k + s];
                const auto* part = code >> 16U ? rank1 : rank0;
                sum = sum + part[1U + (code & 65535U) * width + c] * *weights.at(r, s);
            }
        } else {
            const auto idx = r * width + c;
            sum = load_activation(rank0 + idx) + load_activation(rank1 + idx);
        }
    }
    if (bad || !isfinite(sum)) {
        atomicOr(status, 1U);
        if (aggregate) atomicOr(aggregate, moe_core::graph_invalid_route);
    } else dst.at(r, 0U)[c] = sum;
}

struct Visit {
    ls::RoutedWork& w;
    LocalPlan* plan;
    unsigned* list;
    unsigned* status;
    unsigned rows;
    hipStream_t stream;

    Visit(ls::RoutedWork& work, const ExactKnownRows<>& x, unsigned active, unsigned width, unsigned k, unsigned experts,
          unsigned* failure, hipStream_t queue)
        : w(work), plan(static_cast<LocalPlan*>(w.local_plan)), list(static_cast<unsigned*>(w.local_plan) + 64U),
          status(failure), rows(active), stream(queue) {
        if (!rows || rows > w.max_rows || w.width != width || w.top_k != k || w.experts != experts ||
            x.gate_kind != WeightKind::q4_k || x.up_kind != WeightKind::q4_k || x.down_kind != WeightKind::q5_1)
            throw std::invalid_argument("unsupported lockstep expert union");
        const auto at = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(x.arena + off); };
        const auto* summary = reinterpret_cast<const Summary*>(x.arena);
        if (w.mode == ls::WireMode::exact_slots) {
            if (rows > 16U || rows * k > 256U) throw std::invalid_argument("unsupported expert partition");
            STRIX_HIP_LAUNCH_GGL(Wave32, partition, dim3(1), dim3(256), 0, stream,
                summary, at(x.layout.counts), at(x.layout.offsets), at(x.layout.pairs),
                plan, list, w.owner, w.rank, ls::exact_slot_cap(rows, k), status, x.upstream,
                static_cast<unsigned*>(w.tx), w.balance_tiles);
        } else {
            if (experts > 256U || rows * k > 256U) throw std::invalid_argument("unsupported row partition");
            STRIX_HIP_LAUNCH_GGL(Wave32, partition_rows, dim3(1), dim3(256), 0, stream,
                summary, x.routes, x.weights, rows, k, experts, w.rank, plan, list, w.owner, status,
                x.upstream, at(x.layout.offsets), at(x.layout.pairs));
        }
        check_hip(hipGetLastError(), "partition lockstep expert union");
    }
    unsigned touched_cap() const {
        // Each touched expert owns at least one slot. The whole-window
        // bound also covers the reduced wires' narrower per-row cuts.
        return std::min(w.experts, ls::exact_slot_cap(rows, w.top_k));
    }
    template<class T>
    Shard<T> shard(ExactAddr<T> base) const { return {base, w.owner, w.rank}; }

    template<class Wire, bool Exact>
    void finish(const ExactKnownRows<>& x) const {
        const dim3 grid((w.width + kThreads - 1U) / kThreads, rows);
        auto* tx = static_cast<Wire*>(w.tx);
        auto* rx = static_cast<Wire*>(w.rx);
        if constexpr (!Exact) {
            STRIX_HIP_LAUNCH_GGL(Wave32, reduce_local<Wire>, grid, dim3(kThreads), 0, stream,
                w.slots, x.weights, w.owner, w.rank, w.width, w.top_k, status, tx);
            check_hip(hipGetLastError(), "compress lockstep expert union");
        }
        w.exchange(ls::wire_bytes(w.mode, rows, w.width, w.top_k), rows);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(combine<Wire, Exact>), grid, dim3(kThreads), 0, stream,
            ls::rank_part(0, w.rank, tx, rx), ls::rank_part(1, w.rank, tx, rx), x.weights, w.owner,
            w.width, w.top_k, rows, plan, x.accumulation, status, hip_graph_status());
        check_hip(hipGetLastError(), "commit lockstep expert union");
    }
    // Keep the entire dot tree and the serial chain over top-k slots.
    // The global summary and touched list still name both ranks' experts.
    void project_columns(const ExactKnownRows<>& x, unsigned intermediate, bool ahead, ls::Execution& binding) const {
        if (!binding.columns || !binding.gather || rows > ls::ColumnGroup::limit ||
            w.mode != ls::WireMode::exact_slots || w.width % 16U || intermediate > w.width || intermediate % 16U)
            throw std::invalid_argument("unsupported column-parallel expert down");
        auto* tx = static_cast<float*>(w.tx);
        auto* rx = static_cast<float*>(w.rx);
        const auto* a = ls::rank_part(0, w.rank, tx, rx);
        const auto* b = ls::rank_part(1, w.rank, tx, rx);
        const dim3 grid((intermediate + kThreads - 1U) / kThreads, rows * w.top_k);
        const ActivationImage<float> image{shard(x.slots), tx};
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<ActivationImage>, grid,
            dim3(kThreads), 0, stream, image, w.top_k, intermediate, status);
        check_hip(hipGetLastError(), "publish expert activations");
        w.exchange(ls::wire_bytes(w.mode, rows, intermediate, w.top_k), rows);

        const auto half = w.width / 2U;
        ls::ColumnGroup group;
        for (unsigned r = 0; r < rows; ++r) group.append(x.accumulation.at(r, 0U), 1U, half);
        auto* result = binding.columns(group.bytes());
        const auto at = [&](std::uint64_t off) { return reinterpret_cast<const unsigned*>(x.arena + off); };
        const DownColumns<const float> inputs{{}, w.owner, {a, b}, w.rank * half};
        const DownColumns<const float> weights{x.weights};
        const DownColumns<float> outputs{{result, half, 0U}, nullptr, {a, b}, 0U, plan, rows * w.top_k,
                                         status, hip_graph_status()};
        const auto project = [&]<unsigned Ahead>() {
            STRIX_HIP_LAUNCH_GGL(Wave32,
                HIP_KERNEL_NAME(exact_rows_down_kernel<WeightKind::q5_1, DownColumns, WaveLeaf{false, Ahead}>),
                dim3(half / 8U), dim3(kThreads), 8U * rows * w.top_k * sizeof(float), stream,
                inputs, weights, w.top_k, x.down, intermediate, w.width, at(x.layout.counts),
                reinterpret_cast<const Summary*>(x.arena), at(x.layout.offsets), at(x.layout.pairs), rows, rows,
                outputs, status);
        };
        if (ahead) project.template operator()<2U>();
        else project.template operator()<0U>();
        check_hip(hipGetLastError(), "column-parallel expert down");
        binding.gather(group, {});
    }
    void down(const ExactKnownRows<>& x, unsigned intermediate, bool ahead) const {
        const auto at = [&](std::uint64_t off) { return reinterpret_cast<const unsigned*>(x.arena + off); };
        const auto project = [&]<unsigned Ahead>() {
            STRIX_HIP_LAUNCH_GGL(Wave32,
                HIP_KERNEL_NAME(exact_rows_down_kernel<WeightKind::q5_1, Shard, WaveLeaf{false, Ahead}>),
                dim3((w.width + 7U) / 8U), dim3(kThreads), 0, stream, shard(exact_read_view(x.slots)),
                shard(x.weights), w.top_k, x.down, intermediate, w.width, list, &plan->local,
                at(x.layout.offsets), at(x.layout.pairs), rows, rows, shard(ExactAddr<float>{w.slots}), status);
        };
        if (ahead) project.template operator()<2U>();
        else project.template operator()<0U>();
        check_hip(hipGetLastError(), "lockstep raw expert dots");
        switch (w.mode) {
        case ls::WireMode::exact_slots: finish<float, true>(x); break;
        case ls::WireMode::int8_g256:
        case ls::WireMode::fast_fp32_reduce: finish<float, false>(x); break;
        case ls::WireMode::fast_bf16_reduce: finish<std::uint16_t, false>(x); break;
        }
    }
};
} // namespace routed_pair
