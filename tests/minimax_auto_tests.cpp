#include "minimax/dspark/minimax_auto.hpp"
#include "minimax/dspark/markov_form.hpp"
#include "minimax/serve/minimax_dspark_policy.hpp"
#include "minimax/serve/minimax_control.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <iostream>

namespace ds = strix::minimax::dspark;
namespace ms = strix::minimax::serve;
namespace sv = strix::serve;
struct Peer {
    unsigned corrupt = 0, aborts = 0;
    strix::minimax::engine::PfProgress prefill_progress(bool = false) const { return {}; }
    void abort(const char*) { ++aborts; }
    unsigned rank() const { return 0; }
    void exchange_bytes(const void* out, void* in, std::size_t bytes) const {
        std::memcpy(in, out, bytes);
        ms::Control c; std::memcpy(&c, in, sizeof c);
        c.rank = 1U - c.rank;  // the echo answers as the other rank
        if (corrupt == 1) ++c.version;
        if (corrupt == 2) ++c.magic;
        if (corrupt == 3) ++c.active.generation;
        if (corrupt == 4) { c.command = 0; c.ack_round = 999; }
        if (corrupt == 5) ++c.round;            // peer a round ahead (duplicated / dropped control)
        if (corrupt == 6) c.rank = 0;           // both hosts started as rank 0
        if (corrupt == 7) c.rows = 9;
        std::memcpy(in, &c, sizeof c);
        if (corrupt == 8) {
            constexpr auto open = offsetof(ms::Control, active) + offsetof(strix::minimax::engine::PfProgress, open);
            static_cast<std::byte*>(in)[open] = std::byte{2};
        }
    }
};
int main() {
    unsigned failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { ++failures; std::cerr << "FAIL " << name << '\n'; }
    };
    for (const auto& value : {"off", "0", "on", "1", "auto"})
        check(ds::parse_mode(ds::mode_name(ds::parse_mode(value))) == ds::parse_mode(value), "mode round trip");
    for (const auto& value : {"", "AUTO", "true", "false", "2", " auto", "auto ", "nan"}) {
        bool rejected = false;
        try { (void)ds::parse_mode(value); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "strict mode parser");
    }
    check(ds::parse_inflight(nullptr) == 8 && ds::parse_inflight("8") == 8 && ds::parse_inflight("0") == 0 &&
              ds::parse_inflight("1") == 1, "inflight guard (model default 8; 1 and 0 stay explicit)");
    {
        // probe-v1: the serving default; prose gets a context only where the route gates drafts on live acceptance.
        check(ds::serve_prior(nullptr, false) == ds::Prior::probe_v1 && ds::serve_prior(nullptr, true) == ds::Prior::structural_v1 &&
                  ds::serve_prior("structural-v1", false) == ds::Prior::structural_v1 &&
                  ds::serve_prior("unqualified-v1", false) == ds::Prior::unqualified_v1 &&
                  ds::parse_prior("probe-v1") == ds::Prior::probe_v1 && ds::parse_prior(nullptr) == ds::Prior::structural_v1 &&
                  std::string_view(ds::prior_name(ds::Prior::probe_v1)) == "probe-v1",
              "probe prior: serving default, baseline and explicit versions");
        const auto prose = ds::features("An ordinary paragraph of prose without any structure at all.");
        for (const bool gate : {false, true})
            for (const auto prior : {ds::Prior::structural_v1, ds::Prior::probe_v1, ds::Prior::unqualified_v1}) {
                ds::AutoRequest request;
                request.admit({ds::Mode::automatic, true, 0U, false, 100U, 4096U, 64U, true, prior, prose, gate});
                const bool probes = prior == ds::Prior::probe_v1 && gate;
                check((request.state == ds::AutoRequest::State::active) == probes &&
                          std::string_view(request.reason) == (probes ? "auto:probe_v1" :
                              prior == ds::Prior::unqualified_v1 ? "plain:prior_unqualified" : "plain:structural_v1_prose"),
                      "probe prior: prose is promoted only with a live acceptance gate");
            }
        ds::AutoRequest code;
        code.admit({ds::Mode::automatic, true, 0U, false, 100U, 4096U, 64U, true, ds::Prior::probe_v1,
                    ds::features("```\nint main() { return 0; }\n```"), false});
        check(code.state == ds::AutoRequest::State::active && std::string_view(code.reason) == "auto:structural_v1_code",
              "probe prior: structural cells keep their reasons");
        ds::AutoRequest busy;
        busy.admit({ds::Mode::automatic, true, 1U, false, 100U, 4096U, 64U, true, ds::Prior::probe_v1, prose, true});
        check(busy.state == ds::AutoRequest::State::plain_final && std::string_view(busy.reason) == "plain:concurrency",
              "probe prior: the safety guards come first");
    }
    for (const auto& value : {"", "-1", "9", "1.5", "nan", "4294967296", "1x"}) {
        bool rejected = false;
        try { (void)ds::parse_inflight(value); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "strict inflight parser");
    }
    check(ms::dspark_mode_update(ds::Mode::automatic, sv::parse_json("{}")) == ds::Mode::automatic, "absent admin mode retains policy");
    for (const auto& value : {"true", "false"})
        check(ms::dspark_mode_update(ds::Mode::automatic, sv::parse_json(std::string("{\"dspark\":") + value + "}")) ==
              (std::string_view(value) == "true" ? ds::Mode::on : ds::Mode::off), "legacy boolean admin mode");
    for (const auto& value : {"off", "auto", "on"})
        check(ms::dspark_mode_update(ds::Mode::off, sv::parse_json(std::string("{\"dspark_mode\":\"") + value + "\"}")) == ds::parse_mode(value), "admin mode");
    for (const auto& body : {"{\"dspark\":true,\"dspark_mode\":\"on\"}", "{\"dspark\":0}", "{\"dspark_mode\":false}",
                             "{\"dspark_mode\":\"invalid\"}", "{\"dspark_mode\":\"1\"}"}) {
        bool rejected = false;
        try { (void)ms::dspark_mode_update(ds::Mode::automatic, sv::parse_json(body)); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "invalid/conflicting admin mode rejected");
    }
    for (unsigned corrupt = 0; corrupt <= 8; ++corrupt) {
        Peer peer; peer.corrupt = corrupt;
        ms::Control c; c.command = 8;
        strix::pair::Lockstep lock(0U, 1U);
        bool rejected = false;
        try { (void)ms::exchange(peer, c, lock); } catch (const std::runtime_error&) { rejected = true; }
        check(rejected == (corrupt != 0) && peer.aborts == (corrupt != 0 ? 1U : 0U) && lock.round() == (corrupt != 0 ? 1U : 2U),
              "control rejects malformed envelopes before acknowledging");
    }
    ds::AutoAdmission a{ds::Mode::automatic, true, 0, false, 100, 4096, 256, true, ds::Prior::structural_v1, {}};
    const auto reason = [&](const char* expected) {
        ds::AutoRequest r; r.admit(a);
        check(r.state == ds::AutoRequest::State::plain_final && std::string_view(r.reason) == expected, expected);
    };
    reason("plain:structural_v1_prose");
    check(ds::parse_prior(nullptr) == ds::Prior::structural_v1 &&
          ds::parse_prior("unqualified-v1") == ds::Prior::unqualified_v1, "prior defaults and fallback");
    for (const char* v : {"", "structural-v2", "STRUCTURAL-V1"}) {
        bool bad = false; try { (void)ds::parse_prior(v); } catch (const std::invalid_argument&) { bad = true; }
        check(bad, "strict prior parser");
    }
    a.prior = ds::Prior::unqualified_v1; reason("plain:prior_unqualified"); a.prior = ds::Prior::structural_v1;
    const auto route = [&](std::string_view text, const char* expected, bool active = true) {
        a.structure = ds::features(text); ds::AutoRequest r; r.admit(a);
        check(std::string_view(r.reason) == expected && (r.state == ds::AutoRequest::State::active) == active, expected);
    };
    route(R"({"nombre":"José","valores":[1,2,3]})", "auto:structural_v1_json");
    a.prior = ds::Prior::unqualified_v1; reason("plain:prior_unqualified"); a.prior = ds::Prior::structural_v1;
    a.live = 1; reason("plain:concurrency"); a.live = 0;
    check(a.structure.keys == 2 && a.structure.pairs == 2 && a.structure.balanced, "JSON byte features");
    route("```rust\nfn main() {}\n```", "auto:structural_v1_code");
    route("int x=0; if(x==0){x=(x+1);}", "auto:structural_v1_code");
    route("def f(x):\n    if x:\n        return x\n    return 0\n", "auto:structural_v1_code");
    route("Once upon a time a traveler told a quiet story about the sea.", "plain:structural_v1_prose", false);
    route("Érase una vez una viajera que contaba una historia tranquila junto al mar.", "plain:structural_v1_prose", false);
    route(R"({"a": [1,2})", "plain:structural_v1_prose", false);
    route(R"({"a":"[{}]", "b":"\"x"})", "plain:structural_v1_prose", false);
    a.structure = {}; a.prompt = ds::long_prompt_tokens - 1; a.max_rows = ds::long_prompt_tokens;
    reason("plain:structural_v1_prose");
    a.prompt = ds::long_prompt_tokens;
    { ds::AutoRequest r; r.admit(a); check(r.state == ds::AutoRequest::State::active &&
        std::string_view(r.reason) == "auto:structural_v1_long", "long token boundary"); }
    a.prior = ds::Prior::unqualified_v1; reason("plain:prior_unqualified");
    a.prior = ds::Prior::structural_v1; a.prompt = 100; a.max_rows = 4096;
    a.live = 1; reason("plain:concurrency"); a.live = 0;
    a.competing = true; reason("plain:concurrency"); a.competing = false;
    a.prompt = 6551; reason("plain:grouped_taps_unqualified"); a.prompt = 100;
    a.room = false; reason("plain:capacity"); a.room = true;
    a.remaining = 1; reason("plain:short_request"); a.remaining = 256;
    a.assets = false; reason("plain:assets_missing"); a.assets = true;
    a.mode = ds::Mode::off; reason("plain:off"); a.mode = ds::Mode::automatic;
    ds::AutoRequest first, second;
    first.admit(a); first.retire("plain:concurrency");
    second.admit(a); first.admit(a);
    check(std::string_view(first.reason) == "plain:concurrency" && std::string_view(second.reason) == "plain:structural_v1_prose",
          "request isolation and no burst-drain reactivation");
    {   // The served Markov chain form: the same resolver as the rank CLI (markov_form.hpp).
        std::map<std::string, std::string> vars;
        const auto env = [&](const char* name) -> const char* {
            const auto it = vars.find(name);
            return it == vars.end() ? nullptr : it->second.c_str();
        };
        const auto throws = [&](bool baseline, bool ab) {
            try { (void)ds::resolve_markov(env, baseline, ab); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        auto c = ds::resolve_markov(env, false, false);
        check(c.form == ds::MarkovForm::cand && c.candidates == 4096U && c.high_norm == 8192U && c.device_exchange && c.check,
              "markov default: cand C4096 |H|8192 device exchange, chain check");
        check(ds::resolve_markov(env, true, false).form == ds::MarkovForm::full, "markov baseline: full chain");
        vars["STRIX_MM_MARKOV"] = "";
        check(ds::resolve_markov(env, false, false).form == ds::MarkovForm::cand, "markov empty = unset");
        vars["STRIX_MM_MARKOV"] = "full";
        check(ds::resolve_markov(env, false, false).form == ds::MarkovForm::full, "markov explicit full");
        vars["STRIX_MM_MARKOV"] = "cand";
        check(ds::resolve_markov(env, true, false).form == ds::MarkovForm::cand, "markov explicit cand wins over baseline");
        vars["STRIX_MM_MARKOV"] = "ab";
        check(throws(false, false) && ds::resolve_markov(env, false, true).form == ds::MarkovForm::ab,
              "markov ab: rank CLI only");
        for (const char* bad : {"FULL", "cand ", "1", "on"}) {
            vars["STRIX_MM_MARKOV"] = bad;
            check(throws(false, true), "markov form rejects other spellings");
        }
        vars.erase("STRIX_MM_MARKOV");
        vars["STRIX_MM_MARKOV_C"] = "1024"; vars["STRIX_MM_MARKOV_H"] = "2048";
        vars["STRIX_MM_MARKOV_XCHG"] = "host"; vars["STRIX_MM_MARKOV_CHECK"] = "0";
        c = ds::resolve_markov(env, false, false);
        check(c.candidates == 1024U && c.high_norm == 2048U && !c.device_exchange && !c.check, "markov explicit settings");
        for (const char* bad : {"0", "-1", "1048577", "12x", " 12", "4096 ", "+4", "nan"}) {
            vars["STRIX_MM_MARKOV_C"] = bad;
            check(throws(false, false), "markov C: positive integer up to 2^20");
        }
        vars["STRIX_MM_MARKOV_C"] = "1048576";
        check(ds::resolve_markov(env, false, false).candidates == ds::kMarkovSetLimit, "markov C limit inclusive");
        vars["STRIX_MM_MARKOV_XCHG"] = "gpu";
        check(throws(false, false), "markov exchange: device or host");
        vars.clear();
        // Agreement words: exact for every C / |H| in range, the full chain independent of its unused settings.
        ds::MarkovConfig a1, a2;
        check(ds::markov_agreement_word(a1) == 0xe0001000U && ds::markov_agreement_sets(a1) == 8192U, "markov agreement default");
        a2.candidates = 4097U;
        check(ds::markov_agreement_word(a1) != ds::markov_agreement_word(a2), "markov agreement: C");
        a2 = a1; a2.high_norm = 8193U;
        check(ds::markov_agreement_sets(a1) != ds::markov_agreement_sets(a2), "markov agreement: |H|");
        a2 = a1; a2.device_exchange = false;
        check(ds::markov_agreement_word(a1) != ds::markov_agreement_word(a2), "markov agreement: exchange form");
        a2 = a1; a2.check = false;
        check(ds::markov_agreement_word(a1) != ds::markov_agreement_word(a2), "markov agreement: chain check");
        a2 = a1; a2.candidates = ds::kMarkovSetLimit;
        check((ds::markov_agreement_word(a2) & 0x1fffffU) == ds::kMarkovSetLimit, "markov agreement: C 2^20 encoded exactly");
        ds::MarkovConfig f1, f2;
        f1.form = f2.form = ds::MarkovForm::full;
        f2.candidates = 1U; f2.high_norm = 1U; f2.device_exchange = false;
        check(ds::markov_agreement_word(f1) == 0U && ds::markov_agreement_sets(f1) == 0U &&
              ds::markov_agreement_word(f1) == ds::markov_agreement_word(f2) &&
              ds::markov_agreement_sets(f1) == ds::markov_agreement_sets(f2), "markov agreement: full chain");
        check(ds::markov_agreement_word(f1) != ds::markov_agreement_word(a1), "markov agreement: cand vs full");
        // Chain hash: FNV-1a 64 reference values, order sensitive.
        constexpr std::array<std::uint32_t, 2> ab{1U, 2U}, ba{2U, 1U};
        std::uint64_t ref = 14695981039346656037ULL;
        for (const auto id : ab) ref = (ref ^ id) * 1099511628211ULL;
        check(ds::chain_hash(ds::kChainHashSeed, ab) == ref && ds::chain_hash(ds::kChainHashSeed, ab) != ds::chain_hash(ds::kChainHashSeed, ba),
              "markov chain hash");
        check(ds::chain_hash(ds::kChainHashSeed, std::span<const std::uint32_t>{}) == ds::kChainHashSeed, "markov chain hash: empty");
    }
    std::cout << "auto policy: " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
