#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/dist/lockstep_hybrid_hip.hpp"
#include "core/dense_linear.hpp"
#include "hip_q8_rows_sites.hpp"
#include "moe_core/lockstep_ep_hip.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip_check.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::dist::lockstep {
namespace {
__device__ __forceinline__ ColumnGroup::Segment locate(const ColumnGroup& group, unsigned i) {
    return locate_column_segment(group, i);
}

template <bool Rounded>
__global__ void hybrid_pack_columns(ColumnGroup group, unsigned rank, unsigned* part) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= group.words) return;
    const auto segment = locate(group, i);
    const unsigned at = i - segment.begin;
    if constexpr (Rounded) {
        const auto offset = group.resident ? resident_column_offset(at, segment.columns, rank) : at;
        const auto pair = static_cast<const float2*>(segment.output)[offset];
        if (group.encode_status) {
            const unsigned lo = weight::scalar_float::bf16_encode(pair.x);
            const unsigned hi = weight::scalar_float::bf16_encode(pair.y);
            part[i] = lo | (hi << 16U);
        } else part[i] = (__float_as_uint(pair.x) >> 16U) | (__float_as_uint(pair.y) & 0xffff0000U);
    } else {
        const auto offset = resident_column_offset(at, segment.columns, rank);
        part[i] = static_cast<const unsigned*>(segment.output)[offset];
    }
}

__device__ __forceinline__ float2 expand_pair(unsigned word) {
    return {__uint_as_float(word << 16U), __uint_as_float(word & 0xffff0000U)};
}

template <bool Rounded>
__global__ void hybrid_join_columns(ColumnGroup group, const unsigned* part0, const unsigned* part1) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= group.words) return;
    const auto segment = locate(group, i);
    const unsigned at = i - segment.begin;
    const auto offset = joined_column_offset(at, segment.columns);
    if constexpr (Rounded) {
        auto* out = static_cast<float2*>(segment.output) + offset;
        const auto a = expand_pair(part0[i]), b = expand_pair(part1[i]);
        if (group.encode_status && !(isfinite(a.x) && isfinite(a.y) && isfinite(b.x) && isfinite(b.y)))
            atomicOr(group.encode_status, 1U);
        out[0] = a;
        out[segment.columns] = b;
    } else {
        auto* out = static_cast<unsigned*>(segment.output) + offset;
        out[0] = part0[i];
        out[segment.columns] = part1[i];
    }
}
// The standard direct projection with an address policy for whole local
// head groups. The weights and activations retain their full row strides.
// Keep the same FP32 leaf order at every window height.
template<unsigned Rows>
struct LocalQ8 : q8_rows::LinearRowsF32<Rows> {
    unsigned resident_width, first, band;
    __device__ unsigned feature_offset(unsigned column) const {
        return first + column + (column >= band ? band : 0U);
    }
};

// The full-K column schedule retains the stock Q8_0 chain and tree,
// and puts the final BF16 store directly in the outgoing plane.
template<unsigned Rows>
struct Q8ColumnImage : q8_rows::StockQ8Arithmetic {
    using Input = float;
    static constexpr unsigned rows = Rows;
    static constexpr bool tree_upper_src0 = false;
    const void* input[Rows];
    q8_rows::Segments segments;
    unsigned width, outputs;
    std::uint16_t* out;
    unsigned* failure;

    __device__ void store(unsigned column, unsigned r, float value) const {
        const auto bits = weight::scalar_float::bf16_encode(value);
        if ((bits & 0x7f80U) == 0x7f80U) atomicOr(failure, 1U);
        out[r * outputs + column] = bits;
    }
};

__global__ void finish_output_sum(OutputProjection projection, const float* rank0, const float* rank1,
                                   unsigned* failure) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= projection.outputs) return;
    const auto at = r * projection.outputs + c;
    const auto bits = weight::scalar_float::bf16_encode(__fadd_rn(rank0[at], rank1[at]));
    if ((bits & 0x7f80U) == 0x7f80U) atomicOr(failure, 1U);
    projection.output[r][c] = bits;
}
} // namespace

struct HybridJoin::State {
    LockstepLink& link;
    device::native::Buffer<float> tx, rx;
    device::native::Buffer<unsigned> status{1U};

    State(LockstepLink& owner, std::size_t bytes) : link(owner), tx(bytes / 4U), rx(bytes / 4U) {
        hip_check(hipMemsetAsync(tx.data(), 0, bytes, link.stream()));
        hip_check(hipMemsetAsync(status.data(), 0, sizeof(unsigned), link.stream()));
    }
    void exchange(std::size_t bytes, TagKind tag, const std::function<void()>& independent, Payload payload = Payload::join) {
        link.exchange(link.stream(), tx.data(), rx.data(), bytes, 0,
            {static_cast<unsigned>(tag), 0, link.exchanges() + 1U}, payload, independent);
    }
};
HybridJoin::HybridJoin(LockstepLink& link, std::size_t bytes, ColumnPolicy p) : Bf16Columns(p) {
    if (!bytes || bytes % 64U) throw std::invalid_argument("unaligned lockstep join storage");
    if (p.partial && (!p.heads || p.output || p.rounded))
        throw std::invalid_argument("partial output requires unrounded local heads");
    state_ = std::make_unique<State>(link, bytes);
}
HybridJoin::~HybridJoin() = default;
unsigned HybridJoin::rank() const noexcept { return state_->link.rank(); }
float* HybridJoin::local(std::size_t bytes) const {
    if (!bytes || bytes > state_->tx.span().size_bytes()) throw std::invalid_argument("lockstep join exceeds arena");
    return state_->tx.data();
}
void HybridJoin::gather(const ColumnGroup& group, const std::function<void()>& independent,
                        LockstepGraph* draft_replay) {
    auto& s = *state_;
    auto* tx = reinterpret_cast<unsigned*>(local(group.bytes()));
    if (group.resident) {
        hybrid_pack_columns<false><<<(group.words + 255U) / 256U, 256, 0, s.link.stream()>>>(group, rank(), tx);
        hip_check(hipGetLastError());
    }
    const auto* rx = reinterpret_cast<const unsigned*>(s.rx.data());
    if (draft_replay) {
        // Only the stable transport buffers enter replay. The proposal owner
        // and its projection workspaces may change between requests.
        if (independent) throw std::invalid_argument("draft replay needs a dedicated exchange");
        draft_replay->run(group.bytes(), 1U, 1U, [&] {
            s.exchange(group.bytes(), TagKind::raw_slots, {}, Payload::trunk);
        });
    } else s.exchange(group.bytes(), TagKind::raw_slots, independent);
    hybrid_join_columns<false><<<(group.words + 255U) / 256U, 256, 0, s.link.stream()>>>(
        group, rank_part(0, rank(), tx, rx), rank_part(1, rank(), tx, rx));
    hip_check(hipGetLastError());
}
void HybridJoin::gather_rounded(const ColumnGroup& group, Payload payload, const std::function<void()>& independent) {
    for (unsigned j = 0; j < group.count; ++j)
        if (reinterpret_cast<std::uintptr_t>(group.segment[j].output) % alignof(float2))
            throw std::invalid_argument("unaligned rounded join buffer");
    auto& s = *state_;
    auto* tx = reinterpret_cast<unsigned*>(local(group.bytes()));
    const auto* rx = reinterpret_cast<const unsigned*>(s.rx.data());
    const unsigned blocks = (group.words + 255U) / 256U;
    hybrid_pack_columns<true><<<blocks, 256, 0, s.link.stream()>>>(group, rank(), tx);
    hip_check(hipGetLastError());
    s.exchange(group.bytes(), TagKind::raw_slots, independent, payload);
    hybrid_join_columns<true><<<blocks, 256, 0, s.link.stream()>>>(
        group, rank_part(0, rank(), tx, rx), rank_part(1, rank(), tx, rx));
    hip_check(hipGetLastError());
}
void HybridJoin::sum(float* output, unsigned elements, unsigned* failure, const std::function<void()>& independent) {
    if (!output || !failure) throw std::invalid_argument("missing lockstep result or status");
    auto& s = *state_;
    const auto bytes = aligned_bytes(std::size_t{elements} * sizeof(float));
    const auto* tx = local(bytes);
    const auto* rx = s.rx.data();
    s.exchange(bytes, TagKind::half_sum, independent);
    moe_core::lockstep_ep::lockstep_combine_reduce_kernel<float, false>
        <<<(elements + 255U) / 256U, 256, 0, s.link.stream()>>>(
            rank_part(0, rank(), tx, rx), rank_part(1, rank(), tx, rx), output, elements, failure);
    hip_check(hipGetLastError());
}

void HybridJoin::project_sum(const OutputProjection& projection) {
    if (!projection.valid() || reinterpret_cast<std::uintptr_t>(projection.weights) % 4U)
        throw std::invalid_argument("invalid Q8 output shard");
    auto& s = *state_;
    const auto bytes = aligned_bytes(std::size_t{projection.rows} * projection.outputs * sizeof(float));
    auto* tx = local(bytes);
    auto* rx = s.rx.data();
    const auto stream = s.link.stream();
    const auto launch = [&]<unsigned Rows>() {
        LocalQ8<Rows> p{};
        p.width = projection.width / 2U;
        p.outputs = projection.outputs;
        p.resident_width = projection.width;
        p.band = p.width / projection.groups;
        p.first = rank() * p.band;
        p.out = tx;
        p.segments = q8_rows::segments({{projection.weights, p.outputs}});
        for (unsigned r = 0; r < Rows; ++r) p.input[r] = projection.input[r];
        constexpr unsigned outputs = Rows == 1U ? 4U : Rows <= 4U ? 2U : 1U;
        constexpr unsigned block = q8_rows::kWaves * outputs;
        const dim3 grid((p.outputs + block - 1U) / block);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(q8_rows::project_rows_kernel<LocalQ8<Rows>, outputs, false>),
            grid, dim3(q8_rows::kThreads), 0, stream, p);
    };
    switch (projection.rows) {
    case 1U: launch.template operator()<1U>(); break;
    case 2U: launch.template operator()<2U>(); break;
    case 4U: launch.template operator()<4U>(); break;
    case 8U: launch.template operator()<8U>(); break;
    case 16U: launch.template operator()<16U>(); break;
    default: throw std::invalid_argument("unsupported output projection height");
    }
    hip_check(hipGetLastError());
    s.exchange(bytes, TagKind::half_sum, {});
    finish_output_sum<<<dim3((projection.outputs + 255U) / 256U, projection.rows), 256, 0, stream>>>(
        projection, rank_part(0, rank(), tx, rx), rank_part(1, rank(), tx, rx), s.status.data());
    hip_check(hipGetLastError());
}
void HybridJoin::project_columns(const OutputProjection& projection) {
    if (!projection.valid() || projection.outputs % 8U || reinterpret_cast<std::uintptr_t>(projection.weights) % 4U)
        throw std::invalid_argument("invalid Q8 output columns");
    auto& s = *state_;
    const unsigned half = projection.outputs / 2U;
    const auto* bank = static_cast<const std::byte*>(projection.weights) +
        std::size_t{rank()} * half * (projection.width / 32U) * 34U;
    ColumnGroup heads, results;
    heads.resident = true;
    for (unsigned r = 0; r < projection.rows; ++r) {
        if (reinterpret_cast<std::uintptr_t>(projection.output[r]) % 4U)
            throw std::invalid_argument("unaligned Q8 output columns");
        heads.append(projection.input[r], projection.groups, projection.width / (2U * projection.groups));
        results.append(projection.output[r], 1U, half / 2U);
    }
    const auto stream = s.link.stream();
    auto* out = reinterpret_cast<std::uint16_t*>(local(results.bytes()));
    const auto launch = [&]<unsigned Rows>() {
        Q8ColumnImage<Rows> p{};
        p.width = projection.width;
        p.outputs = half;
        p.segments = q8_rows::segments({{bank, half}});
        p.out = out;
        p.failure = s.status.data();
        for (unsigned r = 0; r < Rows; ++r) p.input[r] = projection.input[r];
        gather(heads);
        if constexpr (Rows == 4U || Rows == 8U || Rows == 16U) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(
                q8_rows::project_wide_rows_coef_kernel<Q8ColumnImage<Rows>, 4U, 4U, 4U, true>),
                dim3(half / 4U), dim3(32U * (Rows / 4U)), 0, stream, p);
        } else {
            // One or two outputs per wave keeps narrow output grids populated.
            constexpr unsigned outputs = Rows == 1U ? 2U : 1U;
            constexpr unsigned block = q8_rows::kWaves * outputs;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(
                q8_rows::project_rows_kernel<Q8ColumnImage<Rows>, outputs, false>),
                dim3((half + block - 1U) / block), dim3(q8_rows::kThreads), 0, stream, p);
        }
        hip_check(hipGetLastError());
        gather(results);
    };
    switch (projection.rows) {
    case 1U: launch.template operator()<1U>(); break;
    case 2U: launch.template operator()<2U>(); break;
    case 4U: launch.template operator()<4U>(); break;
    case 8U: launch.template operator()<8U>(); break;
    case 16U: launch.template operator()<16U>(); break;
    default: throw std::invalid_argument("unsupported output projection height");
    }
}
unsigned HybridJoin::failures() const {
    unsigned result = 0;
    hip_check(hipMemcpy(&result, state_->status.data(), sizeof(result), hipMemcpyDeviceToHost));
    return result;
}

void HybridJoin::project(unsigned width, unsigned rows, std::span<const ColumnProjection> members, bool keep_local) {
    namespace dense = core::dense_linear;
    static_assert(ColumnGroup::limit <= dense::kWideTightGroupMax);
    if (!width || width % 16U || !rows || rows > 16U || members.size() > ColumnGroup::limit)
        throw std::invalid_argument("unsupported lockstep projection shape");
    dense::WideTightGroup shard{}, replicated{};
    unsigned split_count = 0, local_count = 0;
    ColumnGroup group;
    for (const auto& m : members) {
        if (!m.input || !m.output || !m.weights || !m.outputs) throw std::invalid_argument("empty column projection");
        const auto slice = m.replicated ? HeadPartition{0, m.outputs} : split_heads(m.outputs, rank());
        auto& batch = m.replicated ? replicated : shard;
        const auto i = m.replicated ? local_count++ : split_count++;
        batch.in[i] = m.input;
        const auto natural = std::size_t{width} * sizeof(*m.weights);
        const auto stride = m.row_bytes ? m.row_bytes : natural;
        if (stride < natural || stride % 16U || stride > SIZE_MAX / m.outputs)
            throw std::invalid_argument("invalid column projection pitch");
        batch.w[i] = {reinterpret_cast<const std::uint8_t*>(m.weights) + stride * slice.first,
                      width, slice.count, stride};
        if (m.replicated) batch.out[i] = m.output;
        else if (policy.rounded && !keep_local) {
            if (slice.count % 2U || reinterpret_cast<std::uintptr_t>(m.output) % alignof(float2))
                throw std::invalid_argument("rounded column projection requires aligned pairs");
            // Half-stride scratch until both halves are in the wire buffers.
            group.append(m.output, rows, slice.count / 2U);
            group.encode_status = state_->status.data();
            batch.out[i] = m.output;
        } else {
            const auto offset = group.append(m.output, rows, slice.count);
            batch.out[i] = local(group.bytes()) + offset;
        }
    }
    const auto enqueue = [&](const dense::WideTightGroup& batch, unsigned count) {
        hip_check(dense::enqueue_wide_tight_rows_group<core::weight_decode::Format::bf16>(
            batch, count, rows, state_->link.stream()));
    };
    if (!split_count) throw std::invalid_argument("missing sharded projection");
    (void)local(group.bytes());
    enqueue(shard, split_count);
    const auto rest = [&] { if (local_count) enqueue(replicated, local_count); };
    if (keep_local) {
        // Preserve the full strides in the shared glue. The unused half
        // is defined for finite checks but never consumed by a join.
        const auto* tx = reinterpret_cast<const unsigned*>(local(group.bytes()));
        hybrid_join_columns<false><<<(group.words + 255U) / 256U, 256, 0, state_->link.stream()>>>(group, tx, tx);
        hip_check(hipGetLastError());
        rest();
    } else if (policy.rounded) gather_rounded(group, Payload::join, rest);
    else gather(group, rest);
}

void HybridJoin::join_heads(unsigned width, unsigned rows, float* gated, const ColumnProjection& m) {
    if (!policy.heads || !width || width % 32U || !rows || rows > 16U || !gated || gated != m.input)
        throw std::invalid_argument("invalid local attention heads");
    ColumnGroup group;
    group.resident = true;
    if (policy.rounded) {
        group.append(gated, rows, width / 4U);
        group.encode_status = state_->status.data();
        gather_rounded(group);
        return;
    }
    group.append(gated, rows, width / 2U);
    if (!policy.partial) {
        gather(group);
        return;
    }

    // Only the K extent is local. The BF16 weight stride remains the
    // original (possibly padded) row. Pack into RX until the projection
    // consumes it. The subsequent exchange writes RX on the same stream.
    const std::size_t natural = std::size_t{width} * sizeof(*m.weights);
    const auto stride = m.row_bytes ? m.row_bytes : natural;
    if (!m.output || !m.weights || !m.outputs || m.outputs > UINT32_MAX / rows ||
        stride < natural || stride % 16U || stride > SIZE_MAX / m.outputs)
        throw std::invalid_argument("invalid local output projection");
    (void)local(group.bytes());
    auto& s = *state_;
    auto* packed = s.rx.data();
    hybrid_pack_columns<false><<<(group.words + 255U) / 256U, 256, 0, s.link.stream()>>>(
        group, rank(), reinterpret_cast<unsigned*>(packed));
    hip_check(hipGetLastError());
    const auto slice = split_heads(width, rank());
    core::dense_linear::WideTightGroup batch{};
    batch.in[0] = packed;
    batch.w[0] = {reinterpret_cast<const std::uint8_t*>(m.weights + slice.first), slice.count, m.outputs, stride};
    batch.out[0] = local(aligned_bytes(std::size_t{rows} * m.outputs * sizeof(float)));
    hip_check(core::dense_linear::enqueue_wide_tight_rows_group<core::weight_decode::Format::bf16>(
        batch, 1U, rows, s.link.stream()));
    sum(m.output, rows * m.outputs, s.status.data());
}
} // namespace strix::dist::lockstep
