// Pair exchange adapter, host half (xport/pair_exchange_adapter.hpp): the decisions every engine binding shares.
//   - resolve_pair_wire: unset and "f32" are the incumbent path with an empty identity; a packed format is admitted
//     only by the tier its row declares and never under a baseline; nothing degrades silently (every refusal throws).
//   - plan_pair_join: a function of the message shape only; a message the format or the slot does not admit travels
//     as the exact FP32 message, and a packed plan's bytes are the format's wire bytes.
//   - the join a plan describes gives rank 0 and rank 1 the same bits (host reference of the device kernels).
//   - PackedInvalidGate: a zero counter passes, a nonzero one is cleared, counted and thrown.
//   - resolve_pair_run_ahead: default and "0" off, "1" on only for recorded rounds of a replaying channel without
//     the replicated-state check; a decline is reported, never an error.
#include "xport/pair_exchange_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace x = strix::xport;
using Format = x::ExchangeFormat;
using Tier = strix::profile::Name;

int checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("pair exchange adapter: ") + what);
}
template<class F>
bool refuses(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

constexpr x::PairWireBinding kWire{.engine = "unit", .env = "STRIX_UNIT_XPORT_FMT", .formats = x::kPairJoinFormats};

void wire() {
    require(x::pair_wire_choices(kWire) == "f32|bf16|i8b64|i4b64", "choices list the binding's formats");
    for (const Tier tier : {Tier::standard, Tier::fast, Tier::quality, Tier::turbo}) {
        for (const bool baseline : {false, true}) {
            for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
                const auto w = x::resolve_pair_wire(kWire, unset, tier, baseline);
                require(!w.packed() && w.identity.empty() && w.reason == "default (exact FP32 partials)", "default is f32");
            }
            const auto f32 = x::resolve_pair_wire(kWire, "f32", tier, baseline);
            require(!f32.packed() && f32.identity.empty() && f32.reason == "explicit f32", "explicit f32 has no identity");
        }
    }
    struct Row {
        const char* value;
        Format format;
        Tier minimum;
        const char* identity;
    };
    for (const Row& row : {Row{"bf16", Format::bf16, Tier::fast, "unit-xjoin-bf16-rne-v1"},
                           Row{"i8b64", Format::i8b64, Tier::turbo, "unit-xjoin-i8b64-maxabs-v1"},
                           Row{"i4b64", Format::i4b64, Tier::turbo, "unit-xjoin-i4b64-maxabs-v1"}}) {
        for (const Tier tier : {Tier::standard, Tier::fast, Tier::quality, Tier::turbo}) {
            const bool admitted = tier == Tier::turbo || (tier == Tier::fast && row.minimum == Tier::fast);
            require(x::pair_wire_tier_admits(tier, row.minimum) == admitted, "tier rule");
            if (!admitted) {
                require(refuses([&] { (void)x::resolve_pair_wire(kWire, row.value, tier, false); }), "tier below the row refuses");
                continue;
            }
            const auto w = x::resolve_pair_wire(kWire, row.value, tier, false);
            require(w.packed() && w.format == row.format && w.identity == row.identity, "packed format and identity");
            require(std::string(w.name()) == row.value && w.reason.find("bit-changing") != std::string::npos, "packed reason");
            require(refuses([&] { (void)x::resolve_pair_wire(kWire, row.value, tier, true); }), "a baseline refuses a packed wire");
        }
    }
    // Formats the binding does not list, and anything else, are refused in every tier.
    for (const char* bad : {"f16", "i6b64", "BF16", "1", "auto", " bf16"})
        require(refuses([&] { (void)x::resolve_pair_wire(kWire, bad, Tier::turbo, false); }), "unknown value refuses");
    // The refusal names the switch and the tier it needs.
    try {
        (void)x::resolve_pair_wire(kWire, "i8b64", Tier::fast, false);
        require(false, "i8b64 under fast must throw");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        require(what.find("STRIX_UNIT_XPORT_FMT=i8b64") != std::string::npos && what.find("turbo") != std::string::npos,
                "refusal text");
    }
    // A binding with no packed capability runs f32 only.
    constexpr x::PairWireBinding none{.engine = "unit", .env = "STRIX_UNIT_XPORT_FMT", .formats = {}};
    require(x::pair_wire_choices(none) == "f32" && !x::resolve_pair_wire(none, "f32", Tier::turbo, false).packed() &&
                refuses([&] { (void)x::resolve_pair_wire(none, "bf16", Tier::turbo, false); }),
            "a binding without formats");
}

void plan() {
    constexpr std::size_t width = 4096, big = std::size_t{1} << 30U;
    for (const std::size_t rows : {std::size_t{1}, std::size_t{2}, std::size_t{8}}) {
        const auto f = x::plan_pair_join(Format::f32, rows, width, big);
        require(!f.packed() && f.fallback == nullptr && f.elems == rows * width && f.bytes == rows * width * 4U, "f32 plan");
        const auto b = x::plan_pair_join(Format::bf16, rows, width, big);
        require(b.packed() && b.bytes == rows * width * 2U && b.fallback == nullptr, "bf16 plan: 2 bytes per value");
        const auto i8 = x::plan_pair_join(Format::i8b64, rows, width, big);
        require(i8.packed() && i8.bytes == rows * width / 64U * 68U, "i8b64 plan: 68 bytes per 64 values");
        const auto i4 = x::plan_pair_join(Format::i4b64, rows, width, big);
        require(i4.packed() && i4.bytes == rows * width / 64U * 36U, "i4b64 plan: 36 bytes per 64 values");
        require(x::pair_join_fold(f) == x::row_fold_for(Format::f32) && x::pair_join_fold(i8) == x::row_fold_for(Format::i8b64),
                "fold request follows the planned format");
    }
    // A packed message above the slot capacity, or a shape outside the format, travels as the exact FP32 message.
    const auto tight = x::plan_pair_join(Format::bf16, 1, width, width * 2U - 1U);
    require(!tight.packed() && tight.fallback != nullptr && tight.bytes == width * 4U, "capacity fallback is f32");
    require(x::plan_pair_join(Format::bf16, 1, width, width * 2U).packed(), "exact capacity is admitted");
    const auto odd = x::plan_pair_join(Format::bf16, 1, 6, big);
    require(!odd.packed() && odd.fallback != nullptr && odd.bytes == 24U, "16-bit formats move whole 4-value packets");
    require(x::plan_pair_join(Format::i8b64, 1, 65, big).packed() && x::plan_pair_join(Format::i8b64, 1, 65, big).bytes == 136U,
            "a block format pads its last scale group");
    require(!x::plan_pair_join(Format::i4b64, 0, width, big).packed(), "an empty message is not packed");
    static_assert(x::plan_pair_join(Format::i8b64, 8, 4096, std::size_t{1} << 20U).bytes == 8U * 64U * 68U);
}

// The join a packed plan describes: each rank packs its own partial, both sum the two wire payloads rank 0 first.
void parity(std::size_t width) {
    std::uint32_t seed = 0x9e3779b9U;
    const auto next = [&] {
        seed ^= seed << 13U;
        seed ^= seed >> 17U;
        seed ^= seed << 5U;
        return static_cast<float>(static_cast<std::int32_t>(seed)) * (1.0F / 1073741824.0F);
    };
    for (const Format wire : {Format::f32, Format::bf16, Format::i8b64, Format::i4b64}) {
        for (const std::size_t rows : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
            const auto p = x::plan_pair_join(wire, rows, width, std::size_t{1} << 20U);
            require(p.format == wire, "plan keeps the wire");
            std::vector<float> part0(p.elems), part1(p.elems);
            for (auto& v : part0) v = next();
            for (auto& v : part1) v = next() * 3.0F;
            std::vector<std::byte> wire0(p.bytes), wire1(p.bytes);
            require(x::pack_exchange(p.format, part0, wire0) && x::pack_exchange(p.format, part1, wire1), "finite partials pack");
            const auto head = x::packed_row_head(p, rows);
            require(head == (p.packed() && rows >= 2 ? width * (rows / 2) : 0), "packed row split admission");
            if (head != 0) {
                std::vector<std::byte> split(p.bytes);
                const auto bytes = x::exchange_segment_bytes(wire, head);
                const std::span<const float> input(part0);
                const std::span<std::byte> output(split);
                require(x::pack_exchange(wire, input.first(head), output.first(bytes)) &&
                        x::pack_exchange(wire, input.subspan(head), output.subspan(bytes)) && split == wire0,
                        "split packs reproduce the full frame byte for byte");
            }
            // Rank 0 holds (own wire, peer wire); rank 1 holds (peer wire, own wire): peer_order gives both the same operands.
            const auto order0 = x::peer_order<const std::vector<std::byte>*>(&wire0, &wire1, 0);
            const auto order1 = x::peer_order<const std::vector<std::byte>*>(&wire1, &wire0, 1);
            std::vector<float> sum0(p.elems), sum1(p.elems);
            x::exchange_peer_sum(p.format, *order0.rank0, *order0.rank1, sum0);
            x::exchange_peer_sum(p.format, *order1.rank0, *order1.rank1, sum1);
            require(std::memcmp(sum0.data(), sum1.data(), p.elems * sizeof(float)) == 0, "rank 0 and rank 1 hold the same sum");
            if (wire == Format::f32) {
                for (std::size_t i = 0; i < p.elems; ++i)
                    require(sum0[i] == x::rank_order_sum(part0[i], part1[i]), "f32 is the plain FP32 sum");
            }
        }
    }
}

void gate() {
    x::PackedInvalidGate g("unit", Format::i8b64);
    std::uint32_t counter = 0;
    g.settle(counter, 7);
    require(g.checks() == 1 && g.discarded() == 0 && counter == 0 && g.format() == Format::i8b64, "a clean step passes");
    counter = 3;
    bool threw = false;
    try {
        g.settle(counter, 8);
    } catch (const std::runtime_error& e) {
        threw = true;
        const std::string what = e.what();
        require(what.find("unit exchange i8b64") != std::string::npos && what.find("3 pack lane") != std::string::npos &&
                    what.find("step 8") != std::string::npos,
                "verdict text");
    }
    require(threw && counter == 0 && g.checks() == 2 && g.discarded() == 1, "a counted value discards the step and clears");
    g.settle(counter, 9);
    require(g.checks() == 3 && g.discarded() == 1, "the next step starts clean");
}

void run_ahead() {
    constexpr x::PairRunAheadBinding binding{.env = "STRIX_UNIT_PAIR_RUN_AHEAD"};
    const x::PairRunAheadRoute route;
    for (const char* unset : {static_cast<const char*>(nullptr), ""})
        require(!x::resolve_pair_run_ahead(binding, unset, route).on, "default off");
    const auto off = x::resolve_pair_run_ahead(binding, "0", route);
    require(!off.on && off.reason == "explicit 0", "explicit 0");
    const auto on = x::resolve_pair_run_ahead(binding, "1", route);
    require(on.on && on.reason.find("exact schedule") != std::string::npos, "explicit 1 on a recorded, replaying route");
    x::PairRunAheadRoute eager = route;
    eager.recorded_rounds = false;
    x::PairRunAheadRoute fixed = route;
    fixed.replay = false;
    x::PairRunAheadRoute checked = route;
    checked.replicated_check = true;
    for (const auto& declined : {eager, fixed, checked}) {
        const auto d = x::resolve_pair_run_ahead(binding, "1", declined);
        require(!d.on && d.reason.rfind("declined: ", 0) == 0, "a route that cannot retire late declines with a reason");
        require(!x::resolve_pair_run_ahead(binding, "0", declined).on, "0 stays off");
    }
    for (const char* bad : {"2", "on", "true", "01"}) {
        try {
            (void)x::resolve_pair_run_ahead(binding, bad, route);
            require(false, "an unknown value must throw");
        } catch (const std::invalid_argument& e) {
            require(std::string(e.what()).find("STRIX_UNIT_PAIR_RUN_AHEAD must be 0 or 1") != std::string::npos, "names the switch");
        }
    }
}
}  // namespace

int main() {
    try {
        wire();
        plan();
        require(x::packed_row_head(x::plan_pair_join(Format::i8b64, 2, 65, 1024), 2) == 0, "no partial group cut");
        for (const auto width : {256U, 4096U, 6144U}) parity(width);
        gate();
        run_ahead();
        std::printf("PASS pair exchange adapter: wire resolution, join plans, rank parity, invalid gate, run-ahead (%d checks)\n",
                    checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
