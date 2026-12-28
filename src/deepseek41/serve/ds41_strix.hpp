#pragma once
#include "strix/tier/runtime_tier_plan.hpp"
#include "strix/exec/layer_span_prefill.hpp"
#include "strix/exec/prefill_lookahead_policy.hpp"
#include "strix/serve/json.hpp"
#include <algorithm>
#include <array>
#include <limits>

namespace strix::deepseek41 {
// Reduce residency inside the recipe budget so the shared UMA check sees
// landing space and 512 MiB of transient headroom in addition to deferred
// allocations. On EP2, moe_tiers already puts reset, landing and control
// inside its margin; only the 1 MiB UMA reader bounce buffers remain.
constexpr std::uint64_t native_buffer_slots(unsigned world, std::uint64_t stride,
                                            unsigned landings, unsigned queue) {
    constexpr std::uint64_t mib = 1ULL << 20;
    const auto extra = world == 2 ? (1ULL + queue) * mib : 0ULL;
    return landings + (extra + 512 * mib + stride - 1) / stride;
}

// make_resident can lease billed spares, but bank and guard slots
// remain reserved for decode. Never subtract prompt holds from residency.
struct NativeSlotBudget {
    std::uint64_t residents;
    unsigned prompt_experts;
};
constexpr NativeSlotBudget native_slot_budget(std::uint64_t planned, std::uint64_t readers,
                                               bool transient, unsigned spares) {
    return {planned > readers ? planned - readers : 0,
            transient ? spares : 0U};
}

// Only resize a full single-rank transient pool. Both banks are charged
// to the same aperture, keeping fixed keys and reader reserves intact.
// Decode LRU relies on keeping the repeated turn resident. Widening
// the prompt banks would take 176 slots from that working set.
constexpr NativeSlotBudget native_prompt_pool(NativeSlotBudget budget, unsigned world, bool fixed,
                                               bool decode_lru = false) {
    if (decode_lru) return budget;
    constexpr unsigned target = 2U * 128U;
    if (world == 1 && !fixed && budget.prompt_experts == 80U && budget.residents >= 4096U + target - 80U) {
        budget.residents -= target - budget.prompt_experts;
        budget.prompt_experts = target;
    }
    return budget;
}

using ::strix::exec::native_prompt_bank;
using ::strix::exec::native_prompt_width;

// Budget speculative misses by the live output rows, not the original
// prompt length. A 128-miss read takes about 440 ms, the attention time
// of a full encoder layer. Measured demand can still use the whole bank.
constexpr unsigned native_prefix_budget(unsigned spares, unsigned rows, unsigned count) {
    return ::strix::exec::PrefillLookahead{spares, 0}.prefix(rows, count == 384U, 8192U, 0U, 64U);
}

// Each rank visits every active expert once across both input views. Preserve
// slot indices: out-of-range ids are ignored by route_count and route_fill.
// Even an empty rank must run the final reduction to produce zero half sums.
template<class Pass>
void native_prompt_groups(std::span<const unsigned> ids, unsigned experts, unsigned first,
                          unsigned count, unsigned capacity, unsigned staged, Pass pass) {
    if (!capacity || first > experts || count > experts - first || staged > count)
        throw std::invalid_argument("invalid transient expert range");
    const auto hits = ::strix::exec::LayerSpanPrefill::counts(ids, experts);
    bool dense = false;
    auto active = ::strix::exec::LayerSpanPrefill::requests(std::span(hits).subspan(first, count), 1.0, dense);
    for (auto& id : active) id += first;
    std::vector<unsigned> masked(ids.size());
    std::span<const unsigned> remaining(active);
    std::size_t next = capacity;
    do {
        // The asynchronous prefix already owns all of its resident hits.
        const auto width = staged ? static_cast<std::size_t>(std::lower_bound(remaining.begin(), remaining.end(),
            first + staged) - remaining.begin()) : std::min(next, remaining.size());
        const auto group = remaining.first(width);
        remaining = remaining.subspan(group.size());
        for (std::size_t i = 0; i < ids.size(); ++i)
            masked[i] = !group.empty() && ids[i] >= group.front() && ids[i] <= group.back() ? ids[i] : experts;
        next = pass(group, masked, remaining, staged != 0U);
        if (!remaining.empty() && (!next || next > remaining.size()))
            throw std::logic_error("invalid prompt lookahead");
        staged = 0;
    } while (!remaining.empty());
}
// First window lives in the MoE arena. Bound the following whole
// windows by the idle residual, restarting the grid at the peer cut.
constexpr std::size_t native_residual_end(unsigned first, unsigned rows, unsigned window,
                                          std::size_t capacity) {
    const auto head = std::min(window, first ? first : rows);
    const auto limit = head + std::min<std::size_t>(capacity, rows - head);
    const auto base = limit < first ? 0U : first;
    return limit == rows ? rows : base + (limit - base) / window * window;
}

constexpr std::uint64_t uma_floor = 23ULL << 29;

// One previous local row per layer. Empty EP unions invalidate stale advice.
struct NativeRouteHistory {
    struct Row {
        std::array<std::uint32_t, 6> ids{};
        unsigned count = 0;
    };
    std::array<Row, 40> rows{};
    template<class Submit>
    void suggest(unsigned layer, Submit submit) const {
        for (unsigned next = layer + 1; next <= layer + 2 && next < rows.size(); ++next)
            if (rows[next].count) submit(next, rows[next]);
    }
};

// disk_read_ns sums concurrent readers. Only service wait is exposed to
// verification. Bytes per nanosecond are decimal GB/s for ExpertWindow.
inline double native_exposed_gbps(std::uint64_t bytes, std::uint64_t wait_ns) {
    return wait_ns ? static_cast<double>(bytes) / static_cast<double>(wait_ns) : 0.0;
}

struct NativeLookahead {
    unsigned min_rows = 0;
    std::string prior;
};

struct NativeExpertSlice {
    unsigned world, rank, first, count;

    void validate() const {
        if ((world != 1 && world != 2) || rank >= world || count != 384 / world || first != rank * count)
            throw std::invalid_argument("invalid native expert partition");
    }

    [[nodiscard]] NativeLookahead lookahead(const serve::Json& descriptor) const {
        validate();
        const auto* config = descriptor.find("x-lookahead");
        if (!config) return {};
        const auto* minimum = config->find("min_rows");
        if (!minimum || (minimum->as_int() != 3 && minimum->as_int() != 4))
            throw std::invalid_argument("lookahead min_rows must be 3 or 4");
        NativeLookahead result{static_cast<unsigned>(minimum->as_int()), {}};
        if (const auto* files = config->find("priors")) {
            if (files->as_array().size() != world)
                throw std::invalid_argument("lookahead requires one prior per rank");
            result.prior = files->as_array().at(rank).as_string();
            if (result.prior.empty()) throw std::invalid_argument("empty lookahead prior path");
        }
        return result;
    }

    // The global descriptor has already passed TierStream validation. Keep
    // the original source and physical stride, including any file padding.
    void slice_layer(serve::Json& bank) const {
        if (world == 1) return;
        bank.set("n_units", static_cast<int>(count));
        for (auto& [key, value] : bank.as_object()) {
            if (key == "parts") {
                auto& part = value.as_array().at(0);
                const auto offset = part.find("offset")->as_int();
                const auto stride = part.find("stride") ? part.find("stride")->as_int() : part.find("bytes")->as_int();
                if (offset < 0 || stride <= 0 || first > (std::numeric_limits<std::int64_t>::max() - offset) / stride)
                    throw std::invalid_argument("native expert offset overflow");
                part.set("offset", offset + first * stride);
            } else if ((key == "hash" || key == "benefit") && value.size()) {
                const auto& entries = value.as_array();
                if (entries.size() != 384) throw std::invalid_argument("invalid native expert metadata");
                value = serve::Json::Array(entries.begin() + first, entries.begin() + first + count);
            } else if (key == "router" && value.find("rows") && value.find("rows")->as_int()) {
                value.set("rows", static_cast<int>(count));
            }
        }
    }
};
}

#ifdef STRIX_HAVE_TIERSTREAM_HIP
#include "strix/hip_ds41_prefill.hpp"
#include "strix/spec/expert_window.hpp"
#include <filesystem>
#include <memory>
#include <mutex>

namespace strix::deepseek41 {
// One context per target. Prefill borrows the target's slot arena.
class HipTierSite {
public:
    HipTierSite(const std::filesystem::path& descriptor, NativeExpertSlice slice, unsigned row_capacity,
                const ::strix::tier::Options& options, const std::string& sha, bool ooo_subset = false,
                bool hit_graphs = false, std::uint64_t reserve = uma_floor);
    ~HipTierSite();
    static std::string slim_identity(const std::filesystem::path& descriptor);
    ds41::PrefillMoeWeights weights(unsigned layer, float limit) const;
    std::unique_lock<std::mutex> prepare_pass(unsigned rows, bool speculative = false);
    void begin_pass();
    void enqueue_begin(void* stream);
    unsigned last_misses(unsigned layer) const;
    void export_routes(unsigned layer, const ds41::BuildRoutesView& routes, void* stream, bool predict);
    unsigned live_probe(unsigned layer, unsigned planned, void* stream);
    void predict(unsigned layer, unsigned* ids, const float* weights, unsigned count, void* stream);
    void enqueue_end(void* stream);
    void retire_pass(unsigned rows, bool graphed);
    bool commit_deferred_admit(unsigned accepted_rows);
    bool commit_deferred_admit_mask(std::uint64_t accepted_mask);
    void discard_deferred_admit();
    void decode(unsigned layer, const std::uint32_t* ids, unsigned rows,
                ds41::GateUpView gate, ds41::RoutesProductView down, void* stream, bool pass = false, bool hits_only = false, bool misses_only = false);
    void bind_warm(const ::strix::exec::SpanPolicy& policy);
    void hold(unsigned layer, unsigned end, bool lookahead);
    unsigned prompt_experts() const;
    bool begin_prefill_banks();
    bool can_borrow_prompt_bytes() const noexcept;
    void* borrow_prompt_bytes(std::uint64_t bytes);
    void return_prompt_bytes() noexcept;
    using BankPass = std::function<void(const ds41::PrefillMoeWeights&, std::span<const unsigned>,
                                        std::shared_future<void>, bool)>;
    void prefill_banks(unsigned layer, std::span<const unsigned> ids, const ds41::PrefillMoeWeights& weights,
                       std::int32_t* slots, void* stream, const BankPass& pass);
    void stage_prompt(unsigned layer, unsigned rows);
    unsigned join_prompt(unsigned layer);
    unsigned stage_chunk(unsigned layer, std::span<const unsigned> remaining, void* stream);
    void join_chunk(void* stream);
    void lookahead_prompt(unsigned layer, unsigned end, unsigned rows, void* stream);
    void hold_union(unsigned layer, std::span<const unsigned> ids, unsigned k, double coverage, unsigned warm,
                    std::span<const unsigned> predictions);
    void hint_window(std::span<const std::uint32_t> tokens);
    void advance(unsigned layer, void* stream, bool partial = false);
    void drain(void* stream) noexcept;
    spec::ExpertWindow price() const;
    const std::string& identity() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};
}
#endif
