#pragma once
#include "strix/dist/lockstep_ep.hpp"
#include "strix/dist/lockstep_head_tp.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <functional>
#include <span>
#include <stdexcept>

namespace strix {
struct HipGreedyRowsReply;
}

namespace strix::dist::lockstep {
// Bind one fixed set of buffers to the host launch thread. No allocation,
// device query or process-global session is needed in a captured operation.
// The serial decode and the verify window share these same views.
struct RoutedWork {
    static constexpr std::size_t plan_bytes(unsigned experts) noexcept {
        // Exact touched list, or a narrow local CSR for quantized rows.
        const auto bytes = 256U + sizeof(unsigned) * experts;
        constexpr auto csr = (33U + 4U * (coop::max_rows * 10U / 2U)) * sizeof(unsigned);
        return std::max(bytes, csr);
    }
    unsigned rank = 0, width = 0, top_k = 0, experts = 0, max_rows = 0;
    WireMode mode{};
    void* serial_plan = nullptr;
    void* local_plan = nullptr;
    unsigned* owner = nullptr;
    float* slots = nullptr;
    void *tx = nullptr, *rx = nullptr;
    std::function<void(std::size_t, unsigned)> exchange;
    bool balance_tiles = false;
};

// Packed Q4_K gate/up and Q5_1 down. The device workspace is caller owned.
// Slots have rows * top_k * 2 * intermediate floats, accumulation has
// rows * width floats, plan uses exact_union_layout(max(rows, 2), ...).
struct PackedExpertRows {
    unsigned width, intermediate, experts, top_k, rows;
    const void *gate, *up, *down;
    const std::uint16_t* input;
    const unsigned* routes;
    const float* weights;
    std::uint16_t* output;
    float *slots, *accumulation;
    void* plan;
    const unsigned* upstream = nullptr;
};
void enqueue_packed_experts(const PackedExpertRows& rows);

struct Execution {
    using Work = std::function<void()>;
    hipStream_t stream = nullptr;
    RoutedWork routed;
    // Whole-expert gate/up plus a column-parallel down projection sends
    // the activated rows, then joins the complete local output columns.
    bool down_columns = false, output_columns = false;
    [[nodiscard]] unsigned attention_messages() const noexcept {
        return head_tp_messages(static_cast<bool>(columns), output_columns);
    }
    [[nodiscard]] unsigned routed_messages() const noexcept { return down_columns ? 2U : 1U; }
    // One independent step consumed between publication and the peer read.
    Work during_routed;
    // The serial shared expert may borrow the head staging plane. This
    // disjoint lifetime ends before the next stage consumes either result.
    std::span<std::byte> shared_temporary;
    std::function<void(std::span<const void* const>, HipGreedyRowsReply*)> greedy;
    std::function<void(std::uint64_t, unsigned, std::size_t, const Work&)> replay;
    std::function<float*(std::size_t)> columns;
    std::function<void(const OutputProjection&)> project_output;
    std::function<void(const ColumnGroup&, const Work&)> gather;
};

class ExecutionScope {
public:
    explicit ExecutionScope(Execution& binding) {
        if (bound_ || !binding.stream) throw std::invalid_argument("invalid lockstep execution scope");
        bound_ = &binding;
    }
    ExecutionScope(const ExecutionScope&) = delete;
    ExecutionScope& operator=(const ExecutionScope&) = delete;
    ~ExecutionScope() { bound_ = nullptr; }
    [[nodiscard]] static Execution* current() noexcept { return bound_; }
    [[nodiscard]] static Execution* checked(hipStream_t stream) {
        if (bound_ && bound_->stream != stream) throw std::logic_error("lockstep requires one ordered stream");
        return bound_;
    }
private:
    inline static thread_local Execution* bound_ = nullptr;
};
} // namespace strix::dist::lockstep
