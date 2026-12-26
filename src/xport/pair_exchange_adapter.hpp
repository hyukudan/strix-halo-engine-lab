#pragma once
// Pair exchange adapter, host half (shared by every pair engine): the decisions an engine binding makes when its
// decode joins (the two TP2 partial sums per layer that cross the link through xport::Channel) may run in a wire
// format of xport/exchange_format.hpp, and when its recorded rounds may be retired late.
//
//   wire format   resolve_pair_wire(): one switch per engine (STRIX_<ENGINE>_XPORT_FMT), default f32. f32 is the
//                 engine's incumbent path, untouched (EXACT). A packed format changes bits: it is an explicit opt-in,
//                 refused under the EXACT profile, under a baseline and below the tier its row declares. The resolved
//                 value has a versioned identity that is empty at f32, so no identity or fingerprint moves while the
//                 switch is at its default.
//   join plan     plan_pair_join(): the format of one message. A message the format does not admit (shape, slot
//                 capacity) travels as f32 on both ranks: the plan is a function of the message shape only, so the two
//                 ranks always choose alike.
//   invalid gate  PackedInvalidGate: a packed format substitutes what it cannot carry; the device counter of those
//                 values is the only signal. The gate turns a nonzero count into a discarded step.
//   run-ahead     resolve_pair_run_ahead(): late retirement of recorded rounds (serve/pair_forward_graph.hpp
//                 run_pair_forward_ahead). An EXACT schedule: same messages, same bits; default off.
//
// The device half is xport/pair_exchange_adapter_hip.hpp. Home: shared (transport core, host).
#include "exchange_format.hpp"
#include "row_fold.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::xport {

// One format a binding's producer and consumer can run on its decode joins, the lowest tier that may select it, and
// the versioned implementation identity of the join in that format.
struct PairWireCapability {
    ExchangeFormat format;
    profile::Name minimum;
    std::string_view identity;
};

// The formats of this binding generation. bf16 is the FAST class (the same RNE operands as the prefill exchange);
// the block-scaled integers stay TURBO until a gate v2 run admits one of them to FAST.
inline constexpr PairWireCapability kPairJoinFormats[] = {
    {ExchangeFormat::bf16, profile::Name::fast, "bf16-rne-v1"},
    {ExchangeFormat::i8b64, profile::Name::turbo, "i8b64-maxabs-v1"},
    {ExchangeFormat::i4b64, profile::Name::turbo, "i4b64-maxabs-v1"},
};

struct PairWireBinding {
    std::string_view engine;                      // identity prefix: "glm", "minimax"
    std::string_view env;                         // the engine's switch
    std::span<const PairWireCapability> formats;  // what its joins can run besides f32
};

struct PairWire {
    ExchangeFormat format = ExchangeFormat::f32;
    std::string identity;  // empty at f32; "<engine>-xjoin-<format identity>" otherwise
    std::string reason;    // effective-config / receipt text
    [[nodiscard]] bool packed() const noexcept { return format != ExchangeFormat::f32; }
    [[nodiscard]] const char* name() const noexcept { return exchange_format_name(format); }
};

[[nodiscard]] inline std::string pair_wire_choices(const PairWireBinding& binding) {
    std::string out = "f32";
    for (const auto& cap : binding.formats) out += std::string("|") + exchange_format_name(cap.format);
    return out;
}

// True when `tier` may run a format whose row declares `minimum`. TURBO contains FAST; the EXACT profile and the
// quality profile (a base tier plus depth, judged by its own gate) admit no bit-changing wire.
[[nodiscard]] constexpr bool pair_wire_tier_admits(profile::Name tier, profile::Name minimum) noexcept {
    return tier == profile::Name::turbo || (tier == profile::Name::fast && minimum == profile::Name::fast);
}

// The one resolution of an engine's decode-join format. `raw`: the value of binding.env (nullptr / empty = default).
// Throws std::invalid_argument for a value the binding does not run, and for a packed format the tier or a baseline
// does not admit: a bit-changing wire never degrades silently, and never runs where EXACT was asked for.
[[nodiscard]] inline PairWire resolve_pair_wire(const PairWireBinding& binding, const char* raw, profile::Name tier,
                                                bool baseline) {
    PairWire wire;
    const std::string env(binding.env);
    if (raw == nullptr || *raw == '\0') {
        wire.reason = "default (exact FP32 partials)";
        return wire;
    }
    const std::string_view value(raw);
    if (value == "f32") {
        wire.reason = "explicit f32";
        return wire;
    }
    const PairWireCapability* found = nullptr;
    for (const auto& cap : binding.formats)
        if (value == exchange_format_name(cap.format)) found = &cap;
    if (found == nullptr)
        throw std::invalid_argument(env + " must be " + pair_wire_choices(binding) + " (got '" + std::string(value) + "')");
    if (baseline || !pair_wire_tier_admits(tier, found->minimum))
        throw std::invalid_argument(env + "=" + std::string(value) + " changes bits: it requires --profile " +
                                    profile::name(found->minimum) + (found->minimum == profile::Name::fast ? " or turbo" : "") +
                                    " with the baseline off (profile " + profile::name(tier) +
                                    (baseline ? ", baseline on)" : ")"));
    wire.format = found->format;
    wire.identity = std::string(binding.engine) + "-xjoin-" + std::string(found->identity);
    wire.reason = "explicit " + std::string(value) + " under " + profile::name(tier) + " (bit-changing, gate required)";
    return wire;
}

// The format of one join message of rows x width values in a TX slot of `capacity` bytes.
struct PairJoinPlan {
    ExchangeFormat format = ExchangeFormat::f32;
    std::size_t elems = 0;
    std::size_t bytes = 0;           // wire bytes of the message in `format`
    const char* fallback = nullptr;  // why the message travels as f32 although the wire is packed; nullptr = no fallback
    [[nodiscard]] bool packed() const noexcept { return format != ExchangeFormat::f32; }
};

// Depends on the message shape and the resolved wire only, so both ranks compute the same plan. An f32 plan of a
// packed wire is the exact FP32 message: the fallback never changes more bits than the format would.
[[nodiscard]] constexpr PairJoinPlan plan_pair_join(ExchangeFormat wire, std::size_t rows, std::size_t width,
                                                    std::size_t capacity) {
    PairJoinPlan plan;
    plan.elems = rows * width;
    plan.bytes = exchange_payload_bytes(ExchangeFormat::f32, rows, width);
    if (wire == ExchangeFormat::f32) return plan;
    if (!exchange_elems_admitted(wire, plan.elems)) {
        plan.fallback = "element count outside the format";
        return plan;
    }
    const std::size_t packed = exchange_payload_bytes(wire, 1, plan.elems);
    if (packed > capacity) {
        plan.fallback = "packed message above the slot capacity";
        return plan;
    }
    plan.format = wire;
    plan.bytes = packed;
    return plan;
}

// Split a row-major partial between complete rows. Each segment starts a fresh pack, so
// the cut must preserve scale groups and the concatenation must match the ordinary frame.
[[nodiscard]] inline std::size_t packed_row_head(const PairJoinPlan& plan, std::size_t rows) noexcept {
    if (!plan.packed() || rows < 2 || plan.elems % rows != 0) return 0;
    const auto head = (plan.elems / rows) * (rows / 2);
    if (!exchange_split_aligned(plan.elems, head)) return 0;
    const auto bytes = exchange_segment_bytes(plan.format, head) + exchange_segment_bytes(plan.format, plan.elems - head);
    return bytes == plan.bytes ? head : 0;
}

// The fold request of a planned message for the progress thread (row_fold.hpp), when the binding folds it.
[[nodiscard]] constexpr RowFold pair_join_fold(const PairJoinPlan& plan) noexcept { return row_fold_for(plan.format); }

// The verdict on the invalid-value counter of the pack kernels. The device only adds to the counter; the owner reads
// it when the stream work of the step is complete. A nonzero count means at least one exchange of the step carried a
// substitute (0 for a nonfinite block value, an infinity for a finite 16-bit overflow): the step is discarded.
class PackedInvalidGate {
public:
    PackedInvalidGate() = default;
    PackedInvalidGate(std::string engine, ExchangeFormat format) : engine_(std::move(engine)), format_(format) {}

    // `counter`: the host view of the device counter. Clears it and throws when it is nonzero.
    void settle(std::uint32_t& counter, std::uint64_t step) {
        ++checks_;
        const std::uint32_t lanes = counter;
        if (lanes == 0) return;
        counter = 0;
        ++discarded_;
        throw std::runtime_error(engine_ + " exchange " + exchange_format_name(format_) + ": " + std::to_string(lanes) +
                                 " pack lane(s) held a value the format cannot carry at step " + std::to_string(step) +
                                 "; the step is discarded (rerun with the f32 wire)");
    }
    [[nodiscard]] std::uint64_t checks() const noexcept { return checks_; }
    [[nodiscard]] std::uint64_t discarded() const noexcept { return discarded_; }
    [[nodiscard]] ExchangeFormat format() const noexcept { return format_; }

private:
    std::string engine_;
    ExchangeFormat format_ = ExchangeFormat::f32;
    std::uint64_t checks_ = 0, discarded_ = 0;
};

// Late retirement of recorded rounds. `raw`: the engine's switch (0 | 1, default off). The route conditions are the
// binding's: a round can only be retired late when it is a recorded round of a channel that replays.
struct PairRunAheadRoute {
    bool recorded_rounds = true;   // the engine launches its steps as recorded rounds (pair forward graph on)
    bool replay = true;            // the channel replays rounds (host-coherent slots, device wait budget)
    bool replicated_check = false; // a per-boundary replicated-state check needs every round complete
};
struct PairRunAhead {
    bool on = false;
    std::string reason;
};
struct PairRunAheadBinding {
    std::string_view env;  // the engine's switch
};
[[nodiscard]] inline PairRunAhead resolve_pair_run_ahead(const PairRunAheadBinding& binding, const char* raw,
                                                         const PairRunAheadRoute& route) {
    const std::string_view env = binding.env;
    PairRunAhead out;
    if (raw == nullptr || *raw == '\0') {
        out.reason = "default (every round retired before its result)";
        return out;
    }
    const std::string_view value(raw);
    if (value != "0" && value != "1") throw std::invalid_argument(std::string(env) + " must be 0 or 1 (got '" + std::string(value) + "')");
    if (value == "0") {
        out.reason = "explicit 0";
        return out;
    }
    if (!route.recorded_rounds) out.reason = "declined: steps are not recorded rounds (pair forward graph off)";
    else if (!route.replay) out.reason = "declined: the channel does not replay rounds";
    else if (route.replicated_check) out.reason = "declined: the replicated-state check completes every round";
    else {
        out.on = true;
        out.reason = "explicit 1 (exact schedule: a round is verified while the next one runs)";
    }
    return out;
}

}  // namespace strix::xport
