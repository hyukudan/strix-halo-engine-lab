// Recurrent state rounding cadence (strix/recurrent_state_type.hpp, strix/recurrent_state_policy.hpp and the window
// forms of src/ops/recur/gated_delta_window.hpp / gated_delta_window_accum.hpp): host oracle.
// 1. Policy: STRIX_RECURRENT_STATE_ACCUM parses row | window, rejects anything else, resolves to row for an f32 state,
//    is TURBO only, keeps the incumbent contract tags under row and has its own tags under window; a route without a
//    window-accumulate form refuses it by name.
// 2. Numerics (a host model of recurrence<..., S, C>: registers loaded once, pending rows, one store, window rows):
//    - row cadence: the window form is the serial typed run (store and reload after every row) bit for bit;
//    - window cadence: the pending rows accumulate in FP32 and the stored state is ONE narrowing of that trajectory;
//      a commit done by the next window (pending pass, then round_stored) and a standalone commit followed by a fresh
//      window give the same stored bits and the same window outputs; the verify outputs of a window are the outputs
//      of the commit's own trajectory;
//    - windows that always commit one row are the row cadence bit for bit; f32 is the same bits under both cadences;
//    - on longer windows the two cadences differ (the cadence is its own numerical identity).
// Build: -ffp-contract=off -fno-fast-math.
#include "attn_core/recurrent_state.hpp"
#include "ops/recur/gated_delta_policy.hpp"
#include "strix/recurrent_state_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace recur = strix::ops::recur;
namespace rstate = strix::attn_core::rstate;
using strix::RecurrentStateCadence;
using strix::RecurrentStateType;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
template <class F> bool throws(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void check_policy() {
    using namespace strix;
    check(recurrent_state_policy_from("bf16", "window").cadence == RecurrentStateCadence::window &&
        recurrent_state_policy_from("f16", "window").cadence == RecurrentStateCadence::window, "16-bit state admits window");
    check(recurrent_state_policy_from("bf16", "row").cadence == RecurrentStateCadence::row &&
        recurrent_state_policy_from("bf16", "").cadence == RecurrentStateCadence::row &&
        recurrent_state_policy_from("bf16", nullptr).cadence == RecurrentStateCadence::row &&
        recurrent_state_policy_from("bf16").cadence == RecurrentStateCadence::row, "row is the default cadence");
    check(recurrent_state_policy_from("f32", "window").cadence == RecurrentStateCadence::row &&
        recurrent_state_policy_from(nullptr, "window").cadence == RecurrentStateCadence::row, "an f32 state resolves to row");
    check(throws([] { (void)recurrent_state_policy_from("bf16", "rows"); }) &&
        throws([] { (void)recurrent_state_policy_from(nullptr, "1"); }), "unknown cadence values are rejected");
    const auto type_only = recurrent_state_policy_from("bf16", "window");
    check(type_only.type == RecurrentStateType::bf16 && type_only.fast && std::string(type_only.origin) == "explicit",
        "the cadence does not change the resolved type");

    bool tiers = true;
    for (const auto type : {RecurrentStateType::f16, RecurrentStateType::bf16}) {
        const auto window = RecurrentStateCadence::window, row = RecurrentStateCadence::row;
        tiers = tiers && !throws([&] { require_recurrent_state_tier(type, window, profile::Name::turbo, false); });
        tiers = tiers && throws([&] { require_recurrent_state_tier(type, window, profile::Name::fast, false); });
        tiers = tiers && throws([&] { require_recurrent_state_tier(type, window, profile::Name::standard, false); });
        tiers = tiers && throws([&] { require_recurrent_state_tier(type, window, profile::Name::turbo, true); });
        tiers = tiers && !throws([&] { require_recurrent_state_tier(type, row, profile::Name::fast, false); });
        tiers = tiers && throws([&] { require_recurrent_state_tier(type, row, profile::Name::standard, false); });
    }
    tiers = tiers && !throws([] {
        require_recurrent_state_tier(RecurrentStateType::f32, RecurrentStateCadence::row, profile::Name::standard, true);
    });
    check(tiers, "window is TURBO only; row keeps the type's tier rule");

    check(recurrent_state_cadence_route_refusal(RecurrentStateCadence::row, false, "r").empty() &&
        recurrent_state_cadence_route_refusal(RecurrentStateCadence::window, true, "r").empty(), "admitted routes");
    const auto refusal = recurrent_state_cadence_route_refusal(RecurrentStateCadence::window, false, "prefill-scan");
    check(refusal.find(kRecurrentStateAccumEnv) != std::string::npos && refusal.find("prefill-scan") != std::string::npos,
        "a route without the window form refuses by name");

    bool tags = true;
    for (const auto type : {RecurrentStateType::f32, RecurrentStateType::f16, RecurrentStateType::bf16})
        tags = tags && std::string(recurrent_state_contract(type, RecurrentStateCadence::row)) == recurrent_state_contract(type);
    tags = tags && std::string(recurrent_state_contract(RecurrentStateType::f32, RecurrentStateCadence::window)) == "recurrent-state-f32";
    tags = tags && std::string(recurrent_state_contract(RecurrentStateType::bf16, RecurrentStateCadence::window)) == "recurrent-state-bf16-window-rne-v1";
    tags = tags && std::string(recurrent_state_contract(RecurrentStateType::f16, RecurrentStateCadence::window)) == "recurrent-state-f16-window-rne-v1";
    tags = tags && std::string(recurrent_state_cadence_name(RecurrentStateCadence::row)) == "row" &&
        std::string(recurrent_state_cadence_name(RecurrentStateCadence::window)) == "window";
    check(tags, "row keeps the incumbent contract tags; window has its own");

    // Tier-aware promotion: EXACT / quality / baseline stay f32 + row; FAST promotes to bf16 + row;
    // TURBO promotes to bf16 + window. Explicit overrides win (subject to tier admission) and unknown values throw.
    const auto exact_p = recurrent_state_policy_for_tier(profile::Name::standard, false, nullptr, nullptr);
    const auto quality_p = recurrent_state_policy_for_tier(profile::Name::quality, false, nullptr, nullptr);
    const auto base_fast = recurrent_state_policy_for_tier(profile::Name::fast, true, nullptr, nullptr);
    const auto base_turbo = recurrent_state_policy_for_tier(profile::Name::turbo, true, nullptr, nullptr);
    for (const auto& p : {exact_p, quality_p, base_fast, base_turbo})
        check(p.type == RecurrentStateType::f32 && p.cadence == RecurrentStateCadence::row && !p.fast &&
                  std::string(p.origin) == "default" && !recurrent_state_rounds_each_row(p),
              "EXACT / quality / baseline stay f32 + row");
    const auto fast_p = recurrent_state_policy_for_tier(profile::Name::fast, false, nullptr, nullptr);
    check(fast_p.type == RecurrentStateType::bf16 && fast_p.cadence == RecurrentStateCadence::row && fast_p.fast &&
              std::string(fast_p.origin) == "profile" && recurrent_state_rounds_each_row(fast_p),
          "FAST promotes unset state to bf16 + row (route-invariant)");
    const auto turbo_p = recurrent_state_policy_for_tier(profile::Name::turbo, false, nullptr, nullptr);
    check(turbo_p.type == RecurrentStateType::bf16 && turbo_p.cadence == RecurrentStateCadence::window && turbo_p.fast &&
              std::string(turbo_p.origin) == "profile" && !recurrent_state_rounds_each_row(turbo_p),
          "TURBO promotes unset state to bf16 + window (register carry)");
    const auto turbo_f32 = recurrent_state_policy_for_tier(profile::Name::turbo, false, "f32", "window");
    check(turbo_f32.type == RecurrentStateType::f32 && turbo_f32.cadence == RecurrentStateCadence::row && !turbo_f32.fast &&
              std::string(turbo_f32.origin) == "explicit",
          "explicit f32 opts out in TURBO and resolves window to row");
    const auto turbo_row = recurrent_state_policy_for_tier(profile::Name::turbo, false, nullptr, "row");
    check(turbo_row.type == RecurrentStateType::bf16 && turbo_row.cadence == RecurrentStateCadence::row &&
              recurrent_state_rounds_each_row(turbo_row),
          "explicit row cadence overrides TURBO window default");
    const auto turbo_f16 = recurrent_state_policy_for_tier(profile::Name::turbo, false, "f16", nullptr);
    check(turbo_f16.type == RecurrentStateType::f16 && turbo_f16.cadence == RecurrentStateCadence::window &&
              !recurrent_state_rounds_each_row(turbo_f16),
          "explicit 16-bit type in TURBO inherits window cadence");
    const auto fast_f32 = recurrent_state_policy_for_tier(profile::Name::fast, false, "f32", nullptr);
    check(fast_f32.type == RecurrentStateType::f32 && fast_f32.cadence == RecurrentStateCadence::row && !fast_f32.fast,
          "explicit f32 opts out in FAST");
    check(throws([] { (void)recurrent_state_policy_for_tier(profile::Name::standard, false, "bf16", nullptr); }) &&
              throws([] { (void)recurrent_state_policy_for_tier(profile::Name::fast, false, nullptr, "window"); }) &&
              throws([] { (void)recurrent_state_policy_for_tier(profile::Name::fast, false, "bf16", "window"); }) &&
              throws([] { (void)recurrent_state_policy_for_tier(profile::Name::turbo, true, "bf16", "window"); }) &&
              throws([] { (void)recurrent_state_policy_for_tier(profile::Name::turbo, false, "fp16", nullptr); }) &&
              throws([] { (void)recurrent_state_policy_for_tier(profile::Name::turbo, false, nullptr, "rows"); }),
          "tier-aware resolver fails closed on disallowed tiers and invalid values");
}

// ---- numerics --------------------------------------------------------------------------------------------------
constexpr std::uint32_t kD = 128, kHeads = 2;
struct Row { std::vector<float> q, k, v; float beta[kHeads], gate[kHeads]; };
using State = std::vector<float>;  // [head][key][value], FP32 view of the stored bits
using Out = std::vector<float>;    // [head][value]

template <RecurrentStateType S> void narrow(State& s) {
    for (auto& x : s) x = rstate::Codec<S>::load(rstate::Codec<S>::store(x));
}
void step(const Row& row, State& reg, Out* out) {
    const recur::ScalarGate policy{};
    Out scratch(static_cast<std::size_t>(kHeads) * kD);
    for (std::uint32_t h = 0; h < kHeads; ++h)
        recur::gated_delta_step_ref(policy, row.q.data() + static_cast<std::size_t>(h) * kD,
            row.k.data() + static_cast<std::size_t>(h) * kD, row.v.data() + static_cast<std::size_t>(h) * kD, row.beta[h],
            row.gate, h, kD, reg.data() + static_cast<std::size_t>(h) * kD * kD, scratch.data() + static_cast<std::size_t>(h) * kD);
    if (out) *out = scratch;
}
// recurrence<..., S, C>: pending rows on registers loaded once, one store, then the window rows.
template <RecurrentStateType S>
std::vector<Out> window(State& stored, const std::vector<Row>& pending, const std::vector<Row>& rows, RecurrentStateCadence c) {
    State reg = stored;
    for (const auto& row : pending) {
        step(row, reg, nullptr);
        if (c == RecurrentStateCadence::row) narrow<S>(reg);   // round_row
    }
    if (!pending.empty()) {
        stored = reg;
        narrow<S>(stored);                                       // the store
        if (c == RecurrentStateCadence::window) narrow<S>(reg); // round_stored
    }
    std::vector<Out> outs(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        step(rows[r], reg, &outs[r]);
        if (c == RecurrentStateCadence::row) narrow<S>(reg);
    }
    return outs;
}
std::vector<Row> make_rows(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    std::vector<Row> rows(count);
    for (auto& row : rows) {
        row.q.resize(static_cast<std::size_t>(kHeads) * kD);
        row.k.resize(row.q.size());
        row.v.resize(row.q.size());
        for (auto& x : row.q) x = unit(rng) * 0.09F;
        for (auto& x : row.k) x = unit(rng) * 0.09F;
        for (auto& x : row.v) x = unit(rng);
        for (std::uint32_t h = 0; h < kHeads; ++h) {
            row.beta[h] = 0.5F + unit(rng) * 0.45F;
            row.gate[h] = -std::fabs(unit(rng)) * 0.3F;
        }
    }
    return rows;
}
bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
std::vector<Row> slice(const std::vector<Row>& rows, std::size_t first, std::size_t count) {
    return {rows.begin() + static_cast<std::ptrdiff_t>(first), rows.begin() + static_cast<std::ptrdiff_t>(first + count)};
}

struct Run { State stored; std::vector<Out> accepted; };
// A speculative session: every window verifies `width` rows from the committed position and accepts accepts[i] of
// them; the accepted rows are committed by the next window's pending pass (in_window) or by a standalone commit.
template <RecurrentStateType S>
Run session(const State& initial, const std::vector<Row>& tokens, const std::vector<std::size_t>& accepts, std::size_t width,
    RecurrentStateCadence c, bool in_window) {
    Run run{initial, {}};
    std::vector<Row> pending;
    std::size_t at = 0;
    for (const auto accept : accepts) {
        if (!in_window && !pending.empty()) {
            (void)window<S>(run.stored, pending, {}, c);  // commit_kernel / commit_spans_kernel
            pending.clear();
        }
        const auto outs = window<S>(run.stored, pending, slice(tokens, at, width), c);
        for (std::size_t r = 0; r < accept; ++r) run.accepted.push_back(outs[r]);
        pending = slice(tokens, at, accept);
        at += accept;
    }
    if (!pending.empty()) (void)window<S>(run.stored, pending, {}, c);  // flush
    return run;
}
bool same(const Run& a, const Run& b) {
    if (!same(a.stored, b.stored) || a.accepted.size() != b.accepted.size()) return false;
    for (std::size_t i = 0; i < a.accepted.size(); ++i)
        if (!same(a.accepted[i], b.accepted[i])) return false;
    return true;
}

template <RecurrentStateType S> void check_numerics(const char* name) {
    std::mt19937 rng(0x0badc0deU + static_cast<unsigned>(S));
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    State initial(static_cast<std::size_t>(kHeads) * kD * kD);
    for (auto& x : initial) x = unit(rng) * 0.25F;
    narrow<S>(initial);
    const std::size_t width = 8;
    const std::vector<std::size_t> accepts{3, 8, 1, 5, 8, 2, 7, 4};
    std::size_t total = 0;
    for (const auto a : accepts) total += a;
    const auto tokens = make_rows(total + width, rng);
    const auto row = RecurrentStateCadence::row, win = RecurrentStateCadence::window;
    const bool f32 = S == RecurrentStateType::f32;
    char what[160];
    const auto say = [&](const char* text) { std::snprintf(what, sizeof what, "%s: %s", name, text); return what; };

    // Serial typed run: load, one row, store.
    Run serial{initial, {}};
    for (std::size_t t = 0; t < total; ++t) {
        Out out;
        step(tokens[t], serial.stored, &out);
        narrow<S>(serial.stored);
        serial.accepted.push_back(out);
    }
    const auto row_in = session<S>(initial, tokens, accepts, width, row, true);
    const auto row_out = session<S>(initial, tokens, accepts, width, row, false);
    check(same(serial, row_in) && same(serial, row_out), say("row cadence windows are the serial run bit for bit"));

    const auto win_in = session<S>(initial, tokens, accepts, width, win, true);
    const auto win_out = session<S>(initial, tokens, accepts, width, win, false);
    check(same(win_in, win_out), say("window cadence: in-window commit equals standalone commit then window"));
    check(same(win_in, row_in) == f32, say("window cadence differs from row on long windows (same bits for f32)"));

    const std::vector<std::size_t> ones(total, 1U);
    check(same(session<S>(initial, tokens, ones, width, win, true), session<S>(initial, tokens, ones, width, row, true)) &&
        same(session<S>(initial, tokens, ones, width, win, false), serial),
        say("one-row commits under the window cadence are the row cadence"));

    // One commit of a full window: the stored state is one narrowing of the FP32 trajectory, and the window's verify
    // outputs are that trajectory's outputs.
    State stored = initial, reg = initial;
    const auto block = slice(tokens, 0, width);
    const auto verify = window<S>(stored, {}, block, win);
    check(same(stored, initial), say("a verify window stores nothing"));
    bool outputs = true;
    for (std::size_t r = 0; r < width; ++r) {
        Out out;
        step(block[r], reg, &out);
        outputs = outputs && same(out, verify[r]);
    }
    narrow<S>(reg);
    (void)window<S>(stored, block, {}, win);
    check(outputs, say("window cadence verify outputs are the commit trajectory's outputs"));
    check(same(stored, reg), say("window cadence commit is one narrowing of the FP32 trajectory"));
}

}  // namespace

int main() {
    check_policy();
    check_numerics<RecurrentStateType::f32>("f32");
    check_numerics<RecurrentStateType::bf16>("bf16");
    check_numerics<RecurrentStateType::f16>("f16");
    if (failures) return 1;
    std::printf("recur_gdn_state_cadence_tests: ok\n");
    return 0;
}
