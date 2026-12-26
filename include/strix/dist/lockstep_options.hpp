#pragma once
#include "strix/dist/lockstep_ep.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include <algorithm>
#include <charconv>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::dist::lockstep {
inline spec::DraftTrunk draft_trunk(std::string_view text) {
    if (text == "off") return spec::DraftTrunk::replicated;
    if (text == "ffn") return spec::DraftTrunk::ffn;
    if (text == "all") return spec::DraftTrunk::all;
    throw std::invalid_argument("expected off, ffn or all for the lockstep draft trunk");
}
inline WireMode wire_mode(std::string_view text) {
    if (text == "exact_slots") return WireMode::exact_slots;
    if (text == "fast_fp32_reduce") return WireMode::fast_fp32_reduce;
    if (text == "fast_bf16_reduce") return WireMode::fast_bf16_reduce;
    if (text == "int8_g256") return WireMode::int8_g256;
    throw std::invalid_argument("expected exact_slots, fast_fp32_reduce, fast_bf16_reduce or int8_g256");
}
inline std::string_view wire_name(WireMode mode) {
    switch (mode) {
    case WireMode::int8_g256: return "int8_g256";
    case WireMode::exact_slots: return "exact_slots";
    case WireMode::fast_fp32_reduce: return "fast_fp32_reduce";
    case WireMode::fast_bf16_reduce: return "fast_bf16_reduce";
    }
    throw std::invalid_argument("invalid lockstep wire mode");
}

// Private to the explicit lockstep route. Other pair options belong to
// their existing resolvers and are never consumed here.
struct Options {
    std::optional<unsigned> rank;
    std::string transport = "usb4gpu";
    WireMode wire = WireMode::exact_slots;
    spec::DraftTrunk trunk = spec::DraftTrunk::replicated;
    unsigned repeats = 1U, pulse_us = 0U;
    bool parallel_draft = false;
    bool down_columns = false, output_columns = false;
    bool graph = true, columns = false, output_sum = false, mtp_head = false, balance_tiles = false, logit_witness = false;
    // A paired target always splits its greedy head by vocabulary halves.
    // --lockstep-head states that explicitly, the same spelling as the
    // Inkling2 pair route. It never changes the plan or the handshake.
    bool head = false;
    // The routed union of the Qwen target cuts every reduced wire by row
    // (@2). The explicit switch states that identity, as the paired
    // drafter binding spells it, and refuses an exact or unpaired wire.
    bool row_cuts = false;

    [[nodiscard]] bool row_cut_wire() const noexcept { return wire != WireMode::exact_slots; }
    [[nodiscard]] const char* identity() const noexcept { return wire_identity(wire, row_cut_wire()); }

    [[nodiscard]] bool paired() const noexcept { return rank && *rank < 2U; }
    [[nodiscard]] std::string_view head_identity() const noexcept {
        return paired() ? "split_greedy@1" : "single";
    }
    // EXACT admits only bit-exact levers. The reduced wires reorder the
    // routed expert sum, so they need --profile fast or turbo.
    void admit_tier(bool exact) const {
        if (exact && paired() && wire != WireMode::exact_slots)
            throw std::invalid_argument("--profile exact admits only --lockstep-wire exact_slots; " +
                std::string(wire_name(wire)) + " changes the routed reduction (use --profile fast or turbo)");
    }
    // Resolve only after drafter discovery. Block speculation already splits
    // the head on both peers. A native chain exchanges ordered partials instead.
    void bind_draft(bool block, bool chain, bool teacher) {
        if (mtp_head && block)
            throw std::invalid_argument("--lockstep-mtp-head needs the native MTP chain");
        if (block || !(parallel_draft || mtp_head || trunk != spec::DraftTrunk::replicated)) return;
        if (!chain) throw std::invalid_argument("parallel drafting needs a native MTP chain or block drafter");
        if (teacher && trunk != spec::DraftTrunk::replicated)
            throw std::invalid_argument("--lockstep-draft-tp ffn/all excludes --mtp-draft-exact");
        mtp_head = true;
    }
    [[nodiscard]] static Options take(int& argc, char** argv) {
        Options o;
        bool transport_set = false, wire_set = false, repeat_set = false, pulse_set = false, trunk_set = false;
        bool graph_set = false, attention_set = false, attention_output = false;
        int out = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            const auto next = [&]() -> std::string_view {
                if (++i == argc) throw std::invalid_argument("missing value for " + std::string(arg));
                return argv[i];
            };
            if (arg == "--lockstep-rank") {
                const auto value = next();
                if (o.rank || (value != "0" && value != "1" && value != "local"))
                    throw std::invalid_argument("expected one --lockstep-rank 0|1|local");
                o.rank = value == "local" ? 2U : value == "1" ? 1U : 0U;
            } else if (arg == "--lockstep-transport") {
                o.transport = next();
                if (transport_set || (o.transport != "usb4gpu" && o.transport != "usb4auto"))
                    throw std::invalid_argument("expected one --lockstep-transport usb4gpu|usb4auto");
                transport_set = true;
            } else if (arg == "--lockstep-wire") {
                if (wire_set) throw std::invalid_argument("duplicate --lockstep-wire");
                o.wire = wire_mode(next());
                wire_set = true;
            } else if (arg == "--lockstep-repeat") {
                const auto v = next();
                const auto result = std::from_chars(v.data(), v.data() + v.size(), o.repeats);
                if (repeat_set || result.ec != std::errc{} || result.ptr != v.data() + v.size() || !o.repeats)
                    throw std::invalid_argument("expected one positive --lockstep-repeat");
                repeat_set = true;
            } else if (arg == "--lockstep-draft-tp") {
                if (trunk_set) throw std::invalid_argument("duplicate --lockstep-draft-tp");
                o.trunk = draft_trunk(next());
                trunk_set = true;
            } else if (arg == "--lockstep-pulse-us") {
                const auto v = next();
                const auto result = std::from_chars(v.data(), v.data() + v.size(), o.pulse_us);
                if (pulse_set || result.ec != std::errc{} || result.ptr != v.data() + v.size())
                    throw std::invalid_argument("expected one unsigned --lockstep-pulse-us");
                pulse_set = true;
            } else if (arg == "--attention-tp") {
                // Same spelling as the paired drafter binding. Only whole-head
                // partitions are bound here; projection-only splits are not.
                const auto value = next();
                if (attention_set || (value != "heads" && value != "sum"))
                    throw std::invalid_argument("expected one --attention-tp heads|sum");
                o.columns = attention_set = true;
                o.output_sum |= value == "sum";
            } else if (arg == "--attention-output") attention_output = true;
            else if (arg == "--pair-graph") graph_set = true;
            else if (arg == "--lockstep-row-cuts") o.row_cuts = true;
            else if (arg == "--lockstep-eager") o.graph = false;
            else if (arg == "--lockstep-tp") o.columns = true;
            else if (arg == "--lockstep-output-columns") o.output_columns = true;
            else if (arg == "--lockstep-down-tp") o.down_columns = true;
            else if (arg == "--lockstep-logits") o.logit_witness = true;
            else if (arg == "--lockstep-head") o.head = true;
            else if (arg == "--lockstep-balance") o.balance_tiles = true;
            else if (arg == "--parallel-draft") {
                if (o.parallel_draft) throw std::invalid_argument("duplicate --parallel-draft");
                o.parallel_draft = true;
            } else if (arg == "--lockstep-mtp-head") o.mtp_head = true;
            else if (arg == "--lockstep-output-sum") o.output_sum = true;
            else argv[out++] = argv[i];
        }
        argv[out] = nullptr;
        argc = out;
        if (graph_set && (!o.paired() || !o.graph))
            throw std::invalid_argument("--pair-graph requires a paired rank and excludes --lockstep-eager");
        if (attention_output) {
            if (!attention_set || o.output_sum)
                throw std::invalid_argument("--attention-output requires --attention-tp heads");
            o.output_columns = true;
        }
        if (o.row_cuts && (!o.paired() || !o.row_cut_wire()))
            throw std::invalid_argument("--lockstep-row-cuts requires a paired reduced lockstep wire");
        if ((!o.paired() && (transport_set || wire_set || !o.graph || o.columns || o.head)) || (repeat_set && !o.rank))
            throw std::invalid_argument("lockstep options require a compatible --lockstep-rank");
        if (o.logit_witness && (!o.rank || o.repeats != 1U))
            throw std::invalid_argument("--lockstep-logits requires one local or paired pass");
        if (o.output_columns && (!o.columns || o.output_sum))
            throw std::invalid_argument("--lockstep-output-columns requires TP and excludes a partial output sum");
        if (o.down_columns && (!o.columns || o.wire != WireMode::exact_slots))
            throw std::invalid_argument("--lockstep-down-tp requires --lockstep-tp and exact slots");
        if (o.balance_tiles && (!o.paired() || o.wire != WireMode::exact_slots))
            throw std::invalid_argument("--lockstep-balance requires paired exact slots");
        if (o.output_sum && (!o.columns || o.wire == WireMode::exact_slots))
            throw std::invalid_argument("--lockstep-output-sum requires --lockstep-tp and a FAST wire");
        if ((o.parallel_draft || o.mtp_head) && (!o.paired() || !o.graph))
            throw std::invalid_argument("parallel draft heads require paired graphs");
        if (trunk_set && (!o.paired() || !o.graph))
            throw std::invalid_argument("--lockstep-draft-tp requires paired graphs");
        if (pulse_set && (!o.paired() || !o.graph || o.transport != "usb4gpu"))
            throw std::invalid_argument("--lockstep-pulse-us requires paired GPU-direct graphs");
        return o;
    }
};
} // namespace strix::dist::lockstep
