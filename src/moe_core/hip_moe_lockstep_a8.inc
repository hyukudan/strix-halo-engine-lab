// A private CSR over a subset of the native gate/up union. The batch
// tables of the prologue stay intact, including their global status and
// histograms. Both projections still use the native kernels.
namespace quantized_pair {
namespace ls = dist::lockstep;
using Batch = moe_q4k_a8::known_rows::CsrRows;
struct Local {
    static constexpr unsigned capacity = dist::coop::max_rows * 10U / 2U;
    unsigned header[32], rows[capacity], slots[capacity], experts[capacity], begins[capacity + 1U];
};
static_assert(sizeof(Local) <= ls::RoutedWork::plan_bytes(0));

__global__ __launch_bounds__(256) void partition(KnownMoeRowsDevice view, const unsigned* header, Local* local,
    unsigned* map, unsigned rows, unsigned k, unsigned experts, unsigned rank) {
    __shared__ moe_core::lockstep_ep::RowPartition<256U> split;
    // Never capture the by-value window table in a device lambda. Stage
    // only the active ids and validate each weight once.
    __shared__ unsigned selected[2U * Local::capacity];
    const unsigned i = threadIdx.x;
    if (i < rows * k) {
        const auto row = i / k, slot = i % k;
        selected[i] = isfinite(view.route_weights[row][slot]) ? view.routes[row][slot] : experts;
    }
    __syncthreads();
    const auto item = split.build(rows, k, rank, [](unsigned p) { return selected[p]; },
        [=](unsigned p) { return selected[p] < experts; });
    const auto bad = header[0] | split.invalid;
    if (!i) {
        local->header[0] = bad;
        local->header[2] = bad ? 0U : split.touched();
        if (bad) atomicOr(view.status[0], bad);
        else local->begins[split.touched()] = split.size();
    }
    if (bad || item.row >= rows) return;
    // The local batch order need not match the other owner's. Use the
    // sorted position *within the row* as the stable wire address.
    map[i] = (item.owner << 16U) | (item.row * (k / 2U) + item.position % (k / 2U));
    if (item.owner != rank) return;
    const auto index = split.base(item.expert) + split.offset(item);
    local->rows[index] = item.row;
    local->slots[index] = i % k;
    if (!split.offset(item)) {
        const auto batch = split.tile(item.expert);
        local->experts[batch] = item.expert;
        local->begins[batch] = index;
    }
}

template<class Wire, bool Exact>
__global__ void send_rows(KnownMoeRowsDevice view, const unsigned* header, const unsigned* map, unsigned rank,
    unsigned rows, unsigned k, unsigned width, Wire* tx) {
    const unsigned r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const bool bad = header[0] != 0U;
    if constexpr (Exact) {
        if (!r && !c && !blockIdx.z) tx[0] = __uint_as_float(bad ? 0x80000000U : rows * k / 2U);
        if (bad) return;
        const auto s = blockIdx.z, code = map[r * k + s];
        if ((code >> 16U) == rank)
            tx[1U + (code & 65535U) * width + c] = view.rawdots[r][s * width + c];
    } else {
        float sum = 0.0F;
        if (bad) sum = __uint_as_float(0x7fc00000U);
        else for (unsigned s = 0; s < k; ++s) {
            if ((map[r * k + s] >> 16U) != rank) continue;
            const float dot = view.rawdots[r][s * width + c], weight = view.route_weights[r][s];
            asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(sum) : "s"(weight), "v"(dot));
        }
        store_activation(tx + r * width + c, sum);
    }
}

struct SlotView : KnownMoeRowsDevice {
    const unsigned* map;
    const float *left, *right;
    unsigned rows;
    __device__ bool valid(unsigned k) const {
        return __float_as_uint(left[0]) == rows * k / 2U && __float_as_uint(right[0]) == rows * k / 2U;
    }
    __device__ float dot(unsigned row, unsigned k, unsigned slot, unsigned width, unsigned col) const {
        const auto code = map[row * k + slot];
        return (code >> 16U ? right : left)[1U + (code & 65535U) * width + col];
    }
};

template<class Wire>
struct ReducedView : KnownMoeRowsDevice {
    const Wire *left, *right;
    __device__ float sum(unsigned index) const {
        return load_activation(left + index) + load_activation(right + index);
    }
};

struct Visit {
    ls::RoutedWork& w;
    KnownMoeRowsDevice view;
    unsigned active;
    hipStream_t stream;
    KnownMoeCsrDevice local;

    Visit(ls::RoutedWork& work, const HipMoeExpertsLauncherConfig& cfg, const KnownMoeRowsDevice& bindings,
          unsigned rows, hipStream_t queue) : w(work), view(bindings), active(rows), stream(queue) {
        if (!active || active > w.max_rows || w.experts > 256U || w.width != cfg.hidden_size ||
            w.experts != cfg.expert_count || w.top_k != cfg.top_k || !w.top_k || w.top_k > 10U ||
            w.top_k % 2U || active * w.top_k > 2U * Local::capacity)
            throw std::invalid_argument("unsupported lockstep A8 gate/up union");
        auto* part = static_cast<Local*>(w.local_plan);
        local = {part->header, nullptr, nullptr, part->rows, part->slots, part->experts, part->begins};
    }

    Batch select(const Batch& all) const {
        STRIX_HIP_LAUNCH_GGL(Wave32, partition, dim3(1), dim3(256), 0, stream,
            view, all.summary, static_cast<Local*>(w.local_plan), w.owner, active, w.top_k, w.experts, w.rank);
        check_hip(hipGetLastError(), "partition lockstep A8 batches");
        return {local.header, all.offsets, all.touched, local.rows, local.slots, local.batch_experts, local.batch_begins};
    }

    template<class Wire, bool Exact, class Merge>
    void finish(const Merge& merge) const {
        auto* tx = static_cast<Wire*>(w.tx);
        auto* rx = static_cast<Wire*>(w.rx);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(send_rows<Wire, Exact>),
            dim3((w.width + 255U) / 256U, active, Exact ? w.top_k : 1U), dim3(256), 0, stream,
            view, local.header, w.owner, w.rank, active, w.top_k, w.width, tx);
        check_hip(hipGetLastError(), "pack lockstep A8 routed rows");
        // Even top-k splits into equal per-row halves. No midpoint slack.
        w.exchange(Exact ? ls::aligned_bytes(4U + static_cast<std::size_t>(active * w.top_k / 2U) * w.width * 4U)
                         : ls::wire_bytes(w.mode, active, w.width, w.top_k), active);
        const auto* left = ls::rank_part(0, w.rank, tx, rx);
        const auto* right = ls::rank_part(1, w.rank, tx, rx);
        if constexpr (Exact) merge(SlotView{view, w.owner, left, right, active});
        else merge(ReducedView<Wire>{view, left, right});
    }
    template<class Merge>
    void exchange(const Merge& merge) const {
        switch (w.mode) {
        case ls::WireMode::exact_slots: finish<float, true>(merge); break;
        case ls::WireMode::int8_g256:
        case ls::WireMode::fast_fp32_reduce: finish<float, false>(merge); break;
        case ls::WireMode::fast_bf16_reduce: finish<std::uint16_t, false>(merge); break;
        }
    }
};
} // namespace quantized_pair
