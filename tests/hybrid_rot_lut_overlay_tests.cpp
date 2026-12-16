// Hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the switches, the tier rule, the evaluation of
// each pass, and the pack admission of the three large families (DeepSeek-V4.1, GLM-5.3, MiniMax-M3.1) on synthetic
// checked packs: a partial pack (head + dense + drafter, routed experts left on their resident storage) is admitted
// site by site, a pack that codes a routed bank is refused as a whole, and every refusal is one strix-decline/v1 record.
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "minimax/engine/mm_hybrid_rot_lut.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/ds41_prefill.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_auto_plan.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace hy = strix::weight::hybrid_rot_lut;
namespace profile = strix::profile;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

template <class Fn>
bool throws_invalid(const Fn& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// ---- environment fake ----------------------------------------------------------------------------------------------------
using Env = std::map<std::string, std::string>;
hy::Lookup lookup(const Env& env) {
    return [&env](const char* name) -> const char* {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}

// ---- synthetic packs -------------------------------------------------------------------------------------------------------
struct SourceMatrix {
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;
    wei::PackMatrixSource source{};
    wei::Digest256 digest{};
    std::vector<float> values;
};

SourceMatrix make_source(std::size_t rows, std::size_t columns, std::uint32_t seed) {
    SourceMatrix m{};  // value-initialised: the unused scale ranges of the source are zero
    m.rows = rows;
    m.columns = columns;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    m.bf16.resize(rows * columns * 2U);
    for (std::size_t i = 0; i < rows * columns; ++i) {
        const float v = dist(rng);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        const auto top = static_cast<std::uint16_t>(bits >> 16U);
        m.bf16[2U * i] = static_cast<std::uint8_t>(top & 0xffU);
        m.bf16[2U * i + 1U] = static_cast<std::uint8_t>(top >> 8U);
    }
    m.source.encoding = wei::PackMatrixSource::Encoding::bf16;
    m.source.rows = rows;
    m.source.columns = columns;
    m.source.codes = {wei::memory_source(std::as_bytes(std::span(m.bf16))), {0, m.bf16.size()}};
    const auto status = m.source.decode(m.values, &m.digest);
    check(static_cast<bool>(status), "source decode: " + status.detail);
    return m;
}

wei::Digest256 digest_of(std::string_view text) { return wei::digest_bytes(std::as_bytes(std::span(text.data(), text.size()))); }

std::string hex(const wei::Digest256& d) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (const auto byte : d.bytes) {
        s.push_back(digits[byte >> 4U]);
        s.push_back(digits[byte & 15U]);
    }
    return s;
}

struct Entry {
    std::string tensor, role;
    unsigned bits;
    std::size_t rows = 8, columns = 256;
};

// Writes a checked pack bound to `checkpoint` and returns its content identity.
wei::Digest256 write_pack(const std::string& path, const wei::Digest256& checkpoint, const std::vector<Entry>& entries) {
    std::vector<std::string_view> names;
    for (const auto& e : entries) names.push_back(e.tensor);
    wei::LowbitPackWriter writer(checkpoint, path, names, wei::PackVersion::checked);
    std::uint32_t seed = 11U;
    for (const auto& e : entries) {
        const SourceMatrix m = make_source(e.rows, e.columns, seed++);
        std::vector<float> w = m.values;
        if (e.bits == rl::kPairBits) {  // a routed expert matrix as rot-lut325 tiles
            rl::build::add_matrix(writer, e.tensor, e.role, m.digest, {}, rl::build::code_pair_matrix(w, m.rows, m.columns));
            continue;
        }
        if (e.bits == rl::kPair275Bits) {  // the same as rot-lut275 tiles
            rl::build::add_matrix(writer, e.tensor, e.role, m.digest, {},
                                  rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(w, m.rows, m.columns));
            continue;
        }
        if (e.bits == rl::kPair225Bits) {  // the same as rot-lut225 tiles
            rl::build::add_matrix(writer, e.tensor, e.role, m.digest, {},
                                  rl::build::code_plain_pair_matrix<rl::build::PairFormat225>(w, m.rows, m.columns));
            continue;
        }
        rl::build::Recipe recipe;
        recipe.bits = e.bits;
        recipe.threads = 1;
        rl::build::add_matrix(writer, e.tensor, e.role, m.digest, {}, rl::build::code_matrix(w, m.rows, m.columns, {}, recipe));
    }
    const auto status = writer.finish();
    check(static_cast<bool>(status), "pack written: " + status.detail);
    wei::LowbitPack pack;
    check(static_cast<bool>(wei::LowbitPack::inspect(path, pack)), "pack inspected");
    return pack.identity();
}

hy::Request request_for(const std::string& pack, const wei::Digest256& checkpoint, hy::Tier tier) {
    hy::Request r;
    r.pack = pack;
    r.checkpoint = checkpoint;
    r.tier = tier;
    return r;
}

// Opens and returns (overlay, the records written to the stream).
struct Opened {
    hy::Overlay overlay;
    std::string log;
};
Opened open(const hy::Family& family, const hy::Request& request, std::string_view regime = "phase=load") {
    std::ostringstream log;
    Opened out{hy::Overlay::open(family, request, regime, log), {}};
    out.log = log.str();
    return out;
}
bool declined(const Opened& o, std::string_view needle) {
    return !o.overlay.on() && o.log.find("strix-decline/v1 lever=hybrid_rot_lut") != std::string::npos &&
           o.log.find("effective=incumbent") != std::string::npos && o.log.find(needle) != std::string::npos;
}

// ---- tests -------------------------------------------------------------------------------------------------------------------
void test_request() {
    check(!hy::request_from(lookup({})).on(), "unset: off");
    check(!hy::request_from(lookup({{hy::kPackEnv, ""}})).on() && !hy::request_from(lookup({{hy::kPackEnv, "0"}})).on(),
          "empty and 0: off");
    for (const char* parameter : {hy::kCheckpointEnv, hy::kPackIdEnv, hy::kRolesEnv, hy::kWideEnv, hy::kExactOptInEnv})
        check(throws_invalid([&] { (void)hy::request_from(lookup({{parameter, "1"}})); }),
              std::string(parameter) + " without the pack is refused by name");
    check(hy::request_from(lookup({{hy::kTierEnv, "turbo"}})).tier == hy::Tier::turbo && !hy::request_from(lookup({{hy::kTierEnv, "fast"}})).on(),
          "the tier word alone leaves the overlay off");
    const std::string digest = hex(digest_of("checkpoint"));
    const Env full{{hy::kPackEnv, "p.rotlut-pack"}, {hy::kCheckpointEnv, digest}, {hy::kPackIdEnv, digest},
                   {hy::kRolesEnv, "head,drafter"}, {hy::kWideEnv, "f16"}, {hy::kExactOptInEnv, "1"}, {hy::kTierEnv, "fast"}};
    const hy::Request r = hy::request_from(lookup(full));
    check(r.on() && r.pack == "p.rotlut-pack" && r.checkpoint && r.checkpoint->bytes == digest_of("checkpoint").bytes && r.pin &&
              r.roles == (hy::mask(hy::Role::head) | hy::mask(hy::Role::drafter)) && r.wide == hy::WideRoute::f16 &&
              r.exact_opt_in && r.tier == hy::Tier::fast,
          "every switch parsed");
    const hy::Request plain = hy::request_from(lookup({{hy::kPackEnv, "p"}}));
    check(plain.trust_local_trailer &&
              hy::request_from(lookup({{hy::kPackEnv, "p"}, {hy::kVerifyEnv, "0"}})).trust_local_trailer &&
              !hy::request_from(lookup({{hy::kPackEnv, "p"}, {hy::kVerifyEnv, "1"}})).trust_local_trailer &&
              throws_invalid([] { (void)hy::request_from(lookup({{hy::kPackEnv, "p"}, {hy::kVerifyEnv, "2"}})); }),
          "local trailer by default, full verification on request");
    check(plain.roles == hy::kOverlayRoles && plain.wide == hy::WideRoute::off && !plain.exact_opt_in && !plain.checkpoint &&
              plain.tier == hy::Tier::exact,
          "defaults: all four roles, wide off, no opt-in, tier exact");
    const auto bad = [&](const char* name, const char* value) {
        Env env = full;
        env[name] = value;
        return throws_invalid([&] { (void)hy::request_from(lookup(env)); });
    };
    check(bad(hy::kCheckpointEnv, "abc") && bad(hy::kPackIdEnv, std::string(64, 'g').c_str()), "malformed digests refused");
    check(bad(hy::kRolesEnv, "head,routed-expert") && bad(hy::kRolesEnv, "expert") && bad(hy::kRolesEnv, "head,,dense") &&
              bad(hy::kRolesEnv, "lm"),
          "routed experts and unknown roles are not selectable");
    check(bad(hy::kWideEnv, "on") && bad(hy::kExactOptInEnv, "yes") && bad(hy::kTierEnv, "quality"), "unknown values refused");
    {
        // The routed replacement is its own explicit switch: off by default, one admitted word.
        Env env = full;
        check(!hy::request_from(lookup(env)).routed, "routed replacement is off by default");
        env[hy::kRoutedEnv] = "rot-lut325";
        check(hy::request_from(lookup(env)).routed, "routed replacement selected");
        env[hy::kRoutedEnv] = "off";
        check(!hy::request_from(lookup(env)).routed, "routed replacement off by word");
        check(bad(hy::kRoutedEnv, "rot-lut4") && bad(hy::kRoutedEnv, "1"), "unknown routed forms refused");
        env[hy::kRoutedEnv] = "rot-lut275";
        check(hy::request_from(lookup(env)).routed275 && !hy::request_from(lookup(env)).routed &&
                  !hy::request_from(lookup(env)).routed225,
              "the 2.75-bit routed replacement is its own word");
        env[hy::kRoutedEnv] = "rot-lut225";
        check(hy::request_from(lookup(env)).routed225 && !hy::request_from(lookup(env)).routed &&
                  !hy::request_from(lookup(env)).routed275,
              "the 2.25-bit routed replacement is its own word");
        for (const char* mixed_word : {"rot-lut275+325", "rot-lut325+275"}) {
            env[hy::kRoutedEnv] = mixed_word;
            const hy::Request mr = hy::request_from(lookup(env));
            check(mr.routed && mr.routed275 && !mr.routed225 && hy::routed_word(mr) == "rot-lut275+325",
                  std::string("mixed routed selector word: ") + mixed_word);
        }
        for (const char* all_word : {"rot-lut225+275+325", "rot-lut325+275+225", "auto"}) {
            env[hy::kRoutedEnv] = all_word;
            const hy::Request mr = hy::request_from(lookup(env));
            check(mr.routed && mr.routed275 && mr.routed225 && hy::routed_word(mr) == "rot-lut225+275+325",
                  std::string("all-widths routed selector word: ") + all_word);
        }
        check(hy::routed_word(false, false, false) == "off" && hy::routed_word(true, false, false) == "rot-lut325" &&
                  hy::routed_word(false, true, false) == "rot-lut275" && hy::routed_word(false, false, true) == "rot-lut225" &&
                  hy::routed_word(true, true, false) == "rot-lut275+325" &&
                  hy::routed_word(false, true, true) == "rot-lut225+275" &&
                  hy::routed_word(true, false, true) == "rot-lut225+325" &&
                  hy::routed_word(true, true, true) == "rot-lut225+275+325",
              "routed_word covers all eight routed combinations");
        const Env alone{{hy::kRoutedEnv, "rot-lut325"}};
        check(throws_invalid([&] { (void)hy::request_from(lookup(alone)); }), "the routed switch without the pack is refused by name");
    }
    check(hy::roles_text(hy::kOverlayRoles) == "head,dense,shared-expert,drafter" && hy::roles_text(0) == "none", "roles text");
    check(hy::parse_role("expert") == hy::Role::routed_expert && hy::parse_role("shared-expert") == hy::Role::shared_expert &&
              hy::parse_role("x") == hy::Role::unknown && hy::mask(hy::Role::routed_expert) == 0U,
          "role labels");
}

void test_route() {
    using hy::Evaluation, hy::Pass, hy::Role, hy::WideRoute;
    for (const Role role : {Role::head, Role::dense, Role::shared_expert}) {
        for (const Pass pass : {Pass::decode, Pass::verify, Pass::draft, Pass::prefill})
            for (const unsigned rows : {1U, 4U, 5U, 16U, 17U, 64U, 65U, 4096U})
                check(hy::route(role, pass, rows, WideRoute::off) == Evaluation::integer, "wide off: integer at every row count");
        check(hy::route(role, Pass::decode, 64U, WideRoute::f16) == Evaluation::integer &&
                  hy::route(role, Pass::verify, 4096U, WideRoute::f16) == Evaluation::integer,
              "decode and verify keep the integer identity under the wide route");
        check(hy::route(role, Pass::prefill, 16U, WideRoute::f16) == Evaluation::integer &&
                  hy::route(role, Pass::prefill, 17U, WideRoute::f16) == Evaluation::f16 &&
                  hy::route(role, Pass::draft, 128U, WideRoute::f16) == Evaluation::f16,
              "wide route: draft and prefill passes of 17 rows or more");
        check(hy::route(role, Pass::decode, 0U, WideRoute::off) == Evaluation::incumbent, "no rows: nothing to launch");
    }
    check(hy::route(Role::drafter, Pass::draft, 8U, WideRoute::off) == Evaluation::integer &&
              hy::route(Role::drafter, Pass::draft, 32U, WideRoute::f16) == Evaluation::f16,
          "a drafter matrix serves draft passes");
    for (const Pass pass : {Pass::decode, Pass::verify, Pass::prefill})
        check(hy::route(Role::drafter, pass, 8U, WideRoute::f16) == Evaluation::incumbent,
              "a drafter matrix leaves every target pass on the incumbent");
    check(hy::route(Role::routed_expert, Pass::decode, 1U, WideRoute::off) == Evaluation::incumbent &&
              hy::route(Role::unknown, Pass::prefill, 64U, WideRoute::f16) == Evaluation::incumbent,
          "routed experts never route to the overlay");
}

void test_classify() {
    using hy::Role;
    namespace ds = strix::ds41::hybrid_rot_lut;
    namespace glm = strix::glm::hybrid_rot_lut;
    namespace mm = strix::minimax::hybrid_rot_lut;
    const auto role = [](const hy::Family& f, std::string_view tensor) { return f.classify(tensor).role; };
    // DeepSeek-V4.1 (GGUF names)
    check(role(ds::kFamily, "output.weight") == Role::head, "ds41 head");
    check(role(ds::kFamily, "blk.3.attn_q_b.weight") == Role::dense && role(ds::kFamily, "blk.40.attn_output_a.weight") == Role::dense &&
              role(ds::kFamily, "blk.1.engram_kv.weight") == Role::dense,
          "ds41 attention and engram_kv projections are dense");
    check(role(ds::kFamily, "blk.7.indexer.attn_q_b.weight") == Role::unknown &&
              role(ds::kFamily, "blk.2.indexer.proj.weight") == Role::unknown &&
              role(ds::kFamily, "blk.2.attn_compressor_kv.weight") == Role::unknown &&
              role(ds::kFamily, "blk.2.attn_compressor_gate.weight") == Role::unknown &&
              role(ds::kFamily, "blk.1.engram_gate.weight") == Role::unknown,
          "ds41 indexer, attn_compressor and engram_gate stay protected outside the overlay");
    check(role(ds::kFamily, "blk.3.ffn_gate_shexp.weight") == Role::shared_expert && role(ds::kFamily, "blk.3.ffn_down_shexp.weight") == Role::shared_expert,
          "ds41 shared expert");
    for (const char* bank : {"blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"})
        check(role(ds::kFamily, bank) == Role::routed_expert, std::string("ds41 routed bank ") + bank);
    check(role(ds::kFamily, "blk.3.ffn_gate_inp.weight") == Role::unknown && role(ds::kFamily, "blk.3.attn_norm.weight") == Role::unknown &&
              role(ds::kFamily, "output_norm.weight") == Role::unknown && role(ds::kFamily, "token_embd.weight") == Role::unknown,
          "ds41 router, norms and embedding are not overlay matrices");
    // GLM-5.3 (module names, MTP layer 45)
    check(role(glm::kFamily, "lm_head") == Role::head && role(glm::kFamily, "lm_head.weight") == Role::head, "glm head");
    check(role(glm::kFamily, "model.language_model.layers.3.self_attn.q_proj.weight") == Role::dense &&
              role(glm::kFamily, "model.language_model.layers.1.mlp.down_proj.weight") == Role::dense,
          "glm attention and dense FFN");
    check(role(glm::kFamily, "model.language_model.layers.9.mlp.shared_experts.gate_proj.weight") == Role::shared_expert, "glm shared expert");
    check(role(glm::kFamily, "model.language_model.layers.9.mlp.experts.17.down_proj.weight") == Role::routed_expert &&
              role(glm::kFamily, "model.language_model.layers.45.mlp.experts.3.up_proj.weight") == Role::routed_expert,
          "glm routed experts, the MTP layer's included");
    check(role(glm::kFamily, "model.language_model.layers.45.self_attn.q_proj.weight") == Role::drafter &&
              role(glm::kFamily, "model.language_model.layers.45.mlp.shared_experts.up_proj.weight") == Role::drafter,
          "glm MTP layer matrices are drafter matrices");
    check(role(glm::kFamily, "model.language_model.layers.3.input_layernorm.weight") == Role::unknown &&
              role(glm::kFamily, "model.language_model.embed_tokens.weight") == Role::unknown,
          "glm norms and embedding");
    // MiniMax-M3.1 (module names)
    check(role(mm::kFamily, "language_model.lm_head.weight") == Role::head && role(mm::kFamily, "language_model.lm_head") == Role::head, "minimax head");
    check(role(mm::kFamily, "language_model.model.layers.2.self_attn.o_proj.weight") == Role::dense, "minimax attention");
    check(role(mm::kFamily, "language_model.model.layers.5.mlp.shared_experts.down_proj.weight") == Role::shared_expert, "minimax shared expert");
    check(role(mm::kFamily, "language_model.model.layers.5.mlp.experts.200.gate_proj.weight") == Role::routed_expert, "minimax routed expert");
    for (const hy::Family* f : {&ds::kFamily, &glm::kFamily, &mm::kFamily}) {
        check((f->head_serves & hy::mask(Role::head)) != 0U && f->launches(Role::head, Role::head) && !f->launches(Role::dense, Role::dense), std::string(f->name) + ": the head has a launch site");
        check(!f->launches(Role::routed_expert, Role::routed_expert) && !f->routed_storage.empty(), std::string(f->name) + ": routed banks keep their storage");
    }
}

void test_tier(const std::string& pack6, const std::string& pack46, const wei::Digest256& checkpoint) {
    namespace glm = strix::glm::hybrid_rot_lut;
    // Before the pack is known.
    hy::Request r = request_for(pack6, checkpoint, hy::Tier::exact);
    check(!hy::tier_refusal(r).empty(), "EXACT refuses");
    r.exact_opt_in = true;
    check(hy::tier_refusal(r).empty(), "EXACT with the explicit opt-in admits");
    r.tier = hy::Tier::baseline;
    check(!hy::tier_refusal(r).empty(), "a baseline run refuses, opt-in or not");
    r.exact_opt_in = false;
    r.tier = hy::Tier::fast;
    check(hy::tier_refusal(r).empty() && hy::tier_refusal(r, "fast").empty() && !hy::tier_refusal(r, "turbo").empty(),
          "FAST admits a 6-bit pack and refuses a pack with a 4-bit entry");
    r.tier = hy::Tier::turbo;
    check(hy::tier_refusal(r, "fast").empty() && hy::tier_refusal(r, "turbo").empty(), "TURBO admits both");
    check(hy::tier_refusal(hy::Request{}).empty() && hy::tier_refusal(hy::Request{}, "turbo").empty(), "off: nothing to refuse");
    check(hy::tier_of(profile::Name::standard, false) == hy::Tier::exact && hy::tier_of(profile::Name::quality, false) == hy::Tier::exact &&
              hy::tier_of(profile::Name::fast, false) == hy::Tier::fast && hy::tier_of(profile::Name::turbo, false) == hy::Tier::turbo &&
              hy::tier_of(profile::Name::turbo, true) == hy::Tier::baseline,
          "tier of a profile");
    // Through the open pack.
    check(open(glm::kFamily, request_for(pack6, checkpoint, hy::Tier::fast)).overlay.on(), "FAST opens the 6-bit pack");
    check(declined(open(glm::kFamily, request_for(pack46, checkpoint, hy::Tier::fast)), "requires the TURBO profile"),
          "FAST declines the mixed pack");
    const auto turbo = open(glm::kFamily, request_for(pack46, checkpoint, hy::Tier::turbo));
    check(turbo.overlay.on() && turbo.overlay.summary().identity == rl::kMixedIdentity && turbo.overlay.summary().first_gate == "turbo",
          "TURBO opens the mixed pack");
    check(declined(open(glm::kFamily, request_for(pack46, checkpoint, hy::Tier::exact)), "EXACT profile admits bit-exact levers only"),
          "EXACT declines");
    check(declined(open(glm::kFamily, request_for(pack6, checkpoint, hy::Tier::baseline)), "baseline"), "baseline declines");
    hy::Request opted = request_for(pack46, checkpoint, hy::Tier::exact);
    opted.exact_opt_in = true;
    check(open(glm::kFamily, opted).overlay.on(), "EXACT with the opt-in opens the candidate arm");
}

void test_resolver() {
    namespace ds = strix::ds41::hybrid_rot_lut;
    namespace glm = strix::glm::hybrid_rot_lut;
    namespace mm = strix::minimax::hybrid_rot_lut;
    const std::string digest = hex(digest_of("checkpoint"));
    for (const hy::Family* family : {&ds::kFamily, &glm::kFamily, &mm::kFamily}) {
        const std::string who(family->name);
        const hy::Resolution off = hy::resolve(*family, lookup({}), profile::Name::fast, false);
        check(!off.request.on() && !off.decline && off.tier_export.empty(), who + ": unset resolves to nothing (no export, no record)");
        check(hy::describe(*family, off) == "hybrid_rot_lut family=" + who + " off", who + ": effective config when off");
        const Env on{{hy::kPackEnv, "m.rotlut-pack"}, {hy::kCheckpointEnv, digest}};
        const hy::Resolution fast = hy::resolve(*family, lookup(on), profile::Name::fast, false);
        check(fast.request.on() && !fast.decline && fast.tier_export == "fast" && fast.request.tier == hy::Tier::fast,
              who + ": FAST admits and exports its tier");
        check(hy::describe(*family, fast).find("bound_roles=head") != std::string::npos &&
                  hy::describe(*family, fast).find("routed=" + std::string(family->routed_storage)) != std::string::npos,
              who + ": effective config names the bound roles and the routed storage");
        const hy::Resolution exact = hy::resolve(*family, lookup(on), profile::Name::standard, false);
        check(!exact.request.on() && exact.decline && exact.decline->lever == hy::kLever && exact.decline->requested == "m.rotlut-pack" &&
                  exact.decline->effective == "incumbent" && exact.decline->origin == profile::DeclineOrigin::resolver &&
                  exact.tier_export == "exact",
              who + ": EXACT declines with a recordable decline");
        check(exact.decline && (profile::require_recordable(*exact.decline), true), who + ": the decline has a lever and a reason");
        check(hy::describe(*family, exact).find("effective=incumbent") != std::string::npos, who + ": effective config states the decline");
        const hy::Resolution quality = hy::resolve(*family, lookup(on), profile::Name::quality, false);
        check(quality.decline.has_value(), who + ": quality is a base tier plus depth and declines like EXACT");
        Env opt = on;
        opt[hy::kExactOptInEnv] = "1";
        const hy::Resolution opted = hy::resolve(*family, lookup(opt), profile::Name::standard, false);
        check(opted.request.on() && !opted.decline && opted.request.exact_opt_in, who + ": EXACT with the explicit opt-in admits");
        const hy::Resolution base = hy::resolve(*family, lookup(opt), profile::Name::turbo, true);
        check(!base.request.on() && base.decline && base.tier_export == "baseline", who + ": baseline declines even with the opt-in");
        Env preset = on;
        preset[hy::kTierEnv] = "turbo";
        check(throws_invalid([&] { (void)hy::resolve(*family, lookup(preset), profile::Name::fast, false); }),
              who + ": a preset tier that is not the resolved one is refused");
        check(hy::resolve(*family, lookup(preset), profile::Name::turbo, false).request.on(), who + ": a preset tier equal to the resolved one passes");
        // Single rank and pair: the same resolution (the request does not depend on the world).
        const hy::Resolution turbo = hy::resolve(*family, lookup(on), profile::Name::turbo, false);
        check(turbo.request.on() && turbo.tier_export == "turbo", who + ": TURBO admits");
    }
}

struct FamilyCase {
    const hy::Family* family;
    std::string head, dense, shared, drafter, routed, router;
};

void test_family(const FamilyCase& c, const std::string& dir, const wei::Digest256& checkpoint) {
    const std::string who(c.family->name);
    // The hybrid pack: head and dense at 6 bits, a shared expert and a drafter matrix. No routed bank.
    const std::string path = dir + "/" + who + ".rotlut-pack";
    std::vector<Entry> entries{{c.head, "head", 6U, 16U, 512U}, {c.dense, "dense", 6U}, {c.shared, "shared-expert", 6U}};
    const bool family_drafter = !c.drafter.empty();
    if (family_drafter) entries.push_back({c.drafter, "drafter", 6U});
    const wei::Digest256 identity = write_pack(path, checkpoint, entries);

    profile::process_declines().clear();
    const Opened o = open(*c.family, request_for(path, checkpoint, hy::Tier::fast));
    check(o.overlay.on() && o.overlay.sites().size() == entries.size(), who + ": the partial pack is admitted");
    check(o.overlay.summary().identity == rl::kLut6Identity && o.overlay.summary().first_gate == "fast", who + ": pack identity and first gate");
    const hy::AdmittedSite* head = o.overlay.head();
    check(head && head->tensor == c.head && head->role == hy::Role::head && head->family_role == hy::Role::head && head->bound &&
              head->rows == 16U && head->columns == 512U && head->bits == 6U,
          who + ": the head is bound");
    const hy::AdmittedSite* dense = o.overlay.find(c.dense);
    const hy::AdmittedSite* shared = o.overlay.find(c.shared);
    check(dense && dense->role == hy::Role::dense && !dense->bound && shared && shared->role == hy::Role::shared_expert && !shared->bound,
          who + ": dense and shared-expert are admitted and stay incumbent (no launch site yet)");
    check(o.overlay.find(c.routed) == nullptr, who + ": no routed expert is in the overlay");
    // One record per selected role without a launch site, none for the bound head.
    const auto rows = profile::process_declines().snapshot();
    std::size_t role_records = 0;
    for (const auto& row : rows) {
        check(row.lever == hy::kLever && row.effective == "incumbent" && !row.reason.empty(), who + ": decline rows are complete");
        if (row.reason.find("no " + who + " launch site") != std::string::npos) ++role_records;
        check(row.requested.rfind("head@", 0) != 0, who + ": no record for the bound head");
    }
    const hy::AdmittedSite* drafter = family_drafter ? o.overlay.find(c.drafter) : nullptr;
    check(!family_drafter || (drafter && drafter->role == hy::Role::drafter && !drafter->bound), who + ": a drafter-layer matrix is admitted and stays incumbent");
    check(role_records == (family_drafter ? 3U : 2U) && o.log.find("role dense has no") != std::string::npos && o.log.find("role shared-expert has no") != std::string::npos,
          who + ": dense and shared-expert each decline once to the incumbent");
    check(o.overlay.describe().find("family=" + who) != std::string::npos && o.overlay.describe().find("head:" + c.head + "(6b,bound)") != std::string::npos &&
              o.overlay.describe().find("dense:" + c.dense + "(6b,incumbent)") != std::string::npos,
          who + ": receipt line");
    // The bound head maps and verifies.
    rl::PackMatrix matrix;
    check(head && static_cast<bool>(o.overlay.bind(*head, matrix)) && matrix.rows == 16U && matrix.columns == 512U && matrix.bits == 6U &&
              matrix.role == "head" && matrix.columns % 256U == 0U,
          who + ": the head binds from the pack (K is a multiple of 256)");
    // Role selection: head only leaves the other roles without a record (they were not asked for).
    {
        profile::process_declines().clear();
        hy::Request r = request_for(path, checkpoint, hy::Tier::fast);
        r.roles = hy::mask(hy::Role::head);
        const Opened only = open(*c.family, r);
        check(only.overlay.on() && only.log.empty() && only.overlay.head() && only.overlay.head()->bound &&
                  !only.overlay.find(c.dense)->bound,
              who + ": roles=head binds the head and records nothing");
        r.roles = hy::mask(hy::Role::dense);
        const Opened none = open(*c.family, r);
        check(none.overlay.on() && none.overlay.head() && !none.overlay.head()->bound && none.log.find("role dense has no") != std::string::npos,
              who + ": roles=dense leaves the head on the incumbent");
    }
    // Binding: checkpoint, pinned identity, missing digest, missing file.
    check(declined(open(*c.family, request_for(path, digest_of("another checkpoint"), hy::Tier::fast)), "not bound to this checkpoint"),
          who + ": a pack coded from another checkpoint declines");
    {
        hy::Request r = request_for(path, checkpoint, hy::Tier::fast);
        r.pin = identity;
        check(open(*c.family, r).overlay.on(), who + ": the pinned content identity admits");
        r.pin = digest_of("another pack");
        check(declined(open(*c.family, r), "pinned identity"), who + ": another pinned identity declines");
        r.pin.reset();
        r.checkpoint.reset();
        check(declined(open(*c.family, r), "no checkpoint digest"), who + ": no checkpoint digest declines");
    }
    check(declined(open(*c.family, request_for(dir + "/absent.rotlut-pack", checkpoint, hy::Tier::fast)), "not an admissible rot-lut pack"),
          who + ": a missing pack declines");
    check(!open(*c.family, hy::Request{}).overlay.on() && open(*c.family, hy::Request{}).log.empty(), who + ": off opens nothing and records nothing");
    // Exact role admission: a routed bank, a router, a wrong label, a second head.
    {
        const std::string bad = dir + "/" + who + "-routed.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{c.head, "head", 6U, 16U, 512U}, {c.routed, "expert", 6U}});
        const Opened refused = open(*c.family, request_for(bad, checkpoint, hy::Tier::turbo));
        check(declined(refused, "routed experts keep their") && refused.overlay.head() == nullptr && refused.overlay.sites().empty(),
              who + ": a pack that codes a routed bank is refused as a whole (experts stay on their storage)");
    }
    {
        const std::string bad = dir + "/" + who + "-routed-as-dense.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{c.routed, "dense", 6U}});
        check(declined(open(*c.family, request_for(bad, checkpoint, hy::Tier::turbo)), "routed experts keep their"),
              who + ": a routed bank under another label is still refused");
    }
    {
        const std::string bad = dir + "/" + who + "-router.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{c.router, "dense", 6U}});
        check(declined(open(*c.family, request_for(bad, checkpoint, hy::Tier::turbo)), "not a matrix of " + who), who + ": a router is not an overlay matrix");
    }
    {
        const std::string bad = dir + "/" + who + "-label.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{c.dense, "head", 6U}});
        check(declined(open(*c.family, request_for(bad, checkpoint, hy::Tier::turbo)), "is not the family role 'dense'"), who + ": a wrong role label declines");
    }
    {
        const std::string bad = dir + "/" + who + "-heads.rotlut-pack";
        const std::string second = c.head == "output.weight" ? std::string("lm_head.weight") : c.head + ".copy";
        if (c.family->classify(second).role == hy::Role::head) {
            (void)write_pack(bad, checkpoint, {{c.head, "head", 6U}, {second, "head", 6U}});
            check(declined(open(*c.family, request_for(bad, checkpoint, hy::Tier::turbo)), "more than one vocabulary head"), who + ": two heads decline");
        }
    }
    // A head coded for the drafter only: admitted under the drafter label, bound where the family has a draft pass.
    {
        const std::string draft = dir + "/" + who + "-draft-head.rotlut-pack";
        (void)write_pack(draft, checkpoint, {{c.head, "drafter", 4U, 16U, 512U}});
        profile::process_declines().clear();
        const Opened d = open(*c.family, request_for(draft, checkpoint, hy::Tier::turbo));
        const bool has_draft_site = c.family->launches(hy::Role::head, hy::Role::drafter);
        check(d.overlay.on() && d.overlay.head() && d.overlay.head()->role == hy::Role::drafter && d.overlay.head()->family_role == hy::Role::head &&
                  d.overlay.head()->bits == 4U && d.overlay.head()->bound == has_draft_site,
              who + ": a drafter-labelled head is admitted for the draft pass");
        check(has_draft_site ? d.log.empty() : d.log.find("role drafter has no " + who + " launch site") != std::string::npos,
              who + ": a family without a draft head site records the drafter decline");
        check(hy::route(d.overlay.head()->role, hy::Pass::decode, 1U, hy::WideRoute::off) == hy::Evaluation::incumbent &&
                  hy::route(d.overlay.head()->role, hy::Pass::draft, 8U, hy::WideRoute::off) == hy::Evaluation::integer,
              who + ": the target passes keep the incumbent head");
    }
}

// The declared-shape rule, on a family that declares its head shape.
hy::Site shaped(std::string_view tensor) {
    hy::Site site = hy::classify_gguf_names(tensor);
    if (site.role == hy::Role::head) site.rows = 32U, site.columns = 512U;
    return site;
}
void test_shape(const std::string& dir, const wei::Digest256& checkpoint) {
    const hy::Family family{"shaped", "native routed banks", shaped, hy::mask(hy::Role::head), 0};
    const std::string bad = dir + "/shape-bad.rotlut-pack", good = dir + "/shape-good.rotlut-pack";
    (void)write_pack(bad, checkpoint, {{"output.weight", "head", 6U, 16U, 512U}});
    (void)write_pack(good, checkpoint, {{"output.weight", "head", 6U, 32U, 512U}});
    check(declined(open(family, request_for(bad, checkpoint, hy::Tier::fast)), "is not the checkpoint's 32 x 512"), "a head of another shape declines");
    check(open(family, request_for(good, checkpoint, hy::Tier::fast)).overlay.on(), "the declared shape admits");
    const hy::Family none{"none", "native", nullptr, 0, 0};
    check(declined(open(none, request_for(good, checkpoint, hy::Tier::fast)), "declares no tensor roles"), "a family without a naming map declines");
}

void test_decline_log(const std::string& pack6, const wei::Digest256& checkpoint) {
    namespace mm = strix::minimax::hybrid_rot_lut;
    profile::process_declines().clear();
    // The resolver's tier record and the load's tier record are the same record: the process declines once.
    const Env env{{hy::kPackEnv, pack6}, {hy::kCheckpointEnv, hex(checkpoint)}};
    const hy::Resolution resolved = hy::resolve(mm::kFamily, lookup(env), profile::Name::standard, false);
    std::ostringstream first, second;
    check(resolved.decline && profile::record_decline(*resolved.decline, first), "the resolver's decline is recorded");
    const hy::Overlay again = hy::Overlay::open(mm::kFamily, request_for(pack6, checkpoint, hy::Tier::exact), "phase=load rank=1", second);
    check(!again.on() && second.str().empty() && profile::process_declines().snapshot().size() == 1U,
          "the load meets the same refusal and does not record it twice");
    check(first.str().rfind("strix-decline/v1 lever=hybrid_rot_lut requested=" + pack6 + " effective=incumbent origin=resolver", 0) == 0,
          "strix-decline/v1 form");
    profile::process_declines().clear();
}

// ---- residency: the overlay replaces the matrices it serves -------------------------------------------------------------
// The incumbent allocations a family makes for its matrices, given the overlay's admitted sites (keeps_incumbent is the
// plan-time rule; a family that loads first and binds after releases exactly the tensors this skips).
struct Incumbent {
    std::string tensor;
    std::uint64_t bytes;
};
std::uint64_t allocate_incumbents(std::span<const hy::AdmittedSite> sites, const std::vector<Incumbent>& incumbents,
                                  std::map<std::string, std::uint64_t>& allocated) {
    std::uint64_t total = 0;
    for (const auto& m : incumbents) {
        const std::uint64_t bytes = hy::keeps_incumbent(sites, m.tensor) ? m.bytes : 0U;
        allocated[m.tensor] = bytes;
        total += bytes;
    }
    return total;
}

void test_resident_bytes() {
    // lut4: 132 B per 256 weights, lut6: 196 B; FP32 row scale; FP16 table of 16 << bits halves at a 64-byte boundary.
    const std::uint64_t glm_head4 = 154880ULL * 4U + 154880ULL * 16U * 132U;  // 4096 columns = 16 tiles
    check(rl::resident_bytes(4U, 4096U, 154880U) == (glm_head4 + 63U) / 64U * 64U + 512U, "resident bytes: GLM head lut4");
    const std::uint64_t half4 = 77440ULL * 4U + 77440ULL * 16U * 132U;
    check(rl::resident_bytes(4U, 4096U, 77440U) == (half4 + 63U) / 64U * 64U + 512U, "resident bytes: GLM TP2 head slice lut4");
    check(rl::resident_bytes(6U, 512U, 3U) == (3U * 4U + 3U * 2U * 196U + 63U) / 64U * 64U + 2048U, "resident bytes: lut6 with padding");
    check(rl::resident_bytes(5U, 512U, 3U) == 0U && rl::resident_bytes(4U, 512U, 0U) == 512U, "resident bytes: other width / no rows");
    // Two TP2 halves hold the whole payload once (plus one table and padding each), never twice.
    const std::uint64_t whole = rl::resident_bytes(4U, 4096U, 154880U), halves = 2U * rl::resident_bytes(4U, 4096U, 77440U);
    check(halves >= whole && halves - whole <= 64U + 512U, "resident bytes: two halves cost one head plus one table");
}

void test_row_windows() {
    // GLM-5.3 TP2 head: 154880 rows, rank r owns [r * 77440, +77440), the trellis head's out-slice.
    constexpr std::uint32_t vocab = 154880U;
    for (const unsigned world : {1U, 2U, 4U}) {
        std::vector<unsigned> owners(vocab, 0U);
        for (unsigned rank = 0; rank < world; ++rank) {
            const hy::RowWindow w = hy::even_rows(vocab, rank, world);
            check(!w.whole() && w.count == vocab / world && w.first == rank * (vocab / world) && hy::inside(w, vocab),
                  "even rows: rank " + std::to_string(rank) + " of " + std::to_string(world));
            for (std::uint32_t r = w.first; r < w.first + w.count; ++r) ++owners[r];
            // Exact row mapping: device row i of the window is vocabulary row first + i.
            check(w.first + (w.count - 1U) == (rank + 1U) * (vocab / world) - 1U, "even rows: last row of the window");
        }
        check(std::all_of(owners.begin(), owners.end(), [](unsigned n) { return n == 1U; }),
              "even rows: every vocabulary row is resident on exactly one rank (world " + std::to_string(world) + ")");
    }
    check(hy::even_rows(vocab + 1U, 0U, 2U).whole() && hy::even_rows(vocab, 2U, 2U).whole() && hy::even_rows(vocab, 0U, 0U).whole() &&
              hy::even_rows(0U, 0U, 1U).whole(),
          "even rows: an uneven split, a rank outside the world, no world, no rows");
    check(!hy::inside({}, vocab) && !hy::inside({vocab - 10U, 11U}, vocab) && hy::inside({vocab - 10U, 10U}, vocab) &&
              !hy::inside({vocab + 1U, 1U}, vocab),
          "inside: empty, past the end, flush, beyond");
}

void test_residency(const std::string& dir, const wei::Digest256& checkpoint) {
    namespace glm = strix::glm::hybrid_rot_lut;
    check(hy::supersedes(hy::Role::head) && hy::supersedes(hy::Role::dense) && hy::supersedes(hy::Role::shared_expert) &&
              !hy::supersedes(hy::Role::drafter) && hy::supersedes(hy::Role::routed_expert) && !hy::supersedes(hy::Role::unknown),
          "supersedes: head, dense, shared-expert and a bound routed bank serve every pass; drafter and unknown do not");
    // supersedes() agrees with route(): a superseding label never answers incumbent for a non-empty pass.
    for (const hy::Role role : {hy::Role::head, hy::Role::dense, hy::Role::shared_expert, hy::Role::drafter})
        for (const hy::Pass pass : {hy::Pass::decode, hy::Pass::verify, hy::Pass::draft, hy::Pass::prefill})
            for (const unsigned rows : {1U, 4U, 17U, 64U, 65U, 512U})
                for (const hy::WideRoute wide : {hy::WideRoute::off, hy::WideRoute::f16})
                    if (hy::supersedes(role))
                        check(hy::route(role, pass, rows, wide) != hy::Evaluation::incumbent,
                              "supersedes: " + std::string(hy::role_name(role)) + " serves every pass");
    check(hy::route(hy::Role::drafter, hy::Pass::decode, 1U, hy::WideRoute::off) == hy::Evaluation::incumbent,
          "supersedes: a drafter matrix leaves a target pass to the incumbent (so it keeps the incumbent)");

    // GLM-5.3 tensor names at a small scale (the pack coder runs in the test): head + a dense matrix + a shared expert.
    const std::string head = "lm_head.weight", dense = "model.language_model.layers.3.self_attn.q_proj.weight",
                      shared = "model.language_model.layers.9.mlp.shared_experts.gate_proj.weight",
                      routed = "model.language_model.layers.9.mlp.experts.17.down_proj.weight",
                      embed = "model.language_model.embed_tokens.weight";
    const std::vector<Incumbent> incumbents{{head, 200000U}, {dense, 30000U}, {shared, 20000U}, {routed, 900000U}, {embed, 100000U}};
    const std::uint64_t all = 200000U + 30000U + 20000U + 900000U + 100000U;
    const std::string path = dir + "/glm-residency.rotlut-pack";
    (void)write_pack(path, checkpoint, {{head, "head", 4U, 32U, 512U}, {dense, "dense", 6U}, {shared, "shared-expert", 6U}});
    profile::process_declines().clear();
    const Opened o = open(glm::kFamily, request_for(path, checkpoint, hy::Tier::turbo));
    check(o.overlay.on() && o.overlay.head() && o.overlay.head()->bound, "residency: the GLM head is bound");
    {
        std::map<std::string, std::uint64_t> allocated;
        const std::uint64_t total = allocate_incumbents(o.overlay.sites(), incumbents, allocated);
        check(allocated[head] == 0U, "residency: zero incumbent allocation for the covered head");
        check(allocated[dense] == 30000U && allocated[shared] == 20000U,
              "residency: dense / shared-expert entries without a GLM launch site keep their incumbent");
        check(allocated[routed] == 900000U && allocated[embed] == 100000U, "residency: tensors the pack does not cover keep theirs");
        check(total == all - 200000U, "residency: the load allocates everything but the replaced head");
    }
    {
        std::map<std::string, std::uint64_t> allocated;
        const hy::Overlay off;
        check(allocate_incumbents(off.sites(), incumbents, allocated) == all, "residency: no overlay allocates every incumbent (default load)");
        hy::Request heads_off = request_for(path, checkpoint, hy::Tier::turbo);
        heads_off.roles = hy::mask(hy::Role::dense);
        const Opened no_head = open(glm::kFamily, heads_off);
        check(allocate_incumbents(no_head.overlay.sites(), incumbents, allocated) == all && allocated[head] == 200000U,
              "residency: a head the request does not select keeps the incumbent");
        const Opened declined_tier = open(glm::kFamily, request_for(path, checkpoint, hy::Tier::fast));  // 4-bit entry: TURBO only
        check(!declined_tier.overlay.on() && allocate_incumbents(declined_tier.overlay.sites(), incumbents, allocated) == all,
              "residency: a declined overlay allocates every incumbent");
    }
    {
        const std::string draft_pack = dir + "/glm-residency-draft.rotlut-pack";
        (void)write_pack(draft_pack, checkpoint, {{head, "drafter", 4U, 32U, 512U}});
        const Opened d = open(glm::kFamily, request_for(draft_pack, checkpoint, hy::Tier::turbo));
        std::map<std::string, std::uint64_t> allocated;
        check(d.overlay.on() && d.overlay.head() && d.overlay.head()->bound &&
                  allocate_incumbents(d.overlay.sites(), incumbents, allocated) == all && allocated[head] == 200000U,
              "residency: a drafter-labelled head keeps the trellis head for the target passes");
    }

    // The receipt of the GLM TP2 head at lut4 on one rank: the trellis head slice is replaced by the window.
    const std::uint64_t trellis_slice = 77440ULL * 4096U * 6U / 8U;  // a 6-bit EXL3 slice (prepared bytes differ by alignment only)
    const std::uint64_t window = rl::resident_bytes(4U, 4096U, 77440U), whole_head = rl::resident_bytes(4U, 4096U, 154880U);
    hy::Residency r;
    r.add(hy::Role::head, trellis_slice, window, whole_head, true);
    check(r.replaced_base_bytes == trellis_slice && r.overlay_bytes == window && r.kept_base_bytes == 0U && !r.double_resident(),
          "receipt: replaced, overlay, nothing kept or doubled");
    check(r.net_saved_bytes() == static_cast<std::int64_t>(trellis_slice) - static_cast<std::int64_t>(window) && r.net_saved_bytes() > 0,
          "receipt: net_saved_bytes > 0 when a lut4 head replaces the EXL3 head");
    check(r.trimmed_overlay_bytes == whole_head - window && r.saved_vs_additive_bytes() == trellis_slice + whole_head - window,
          "receipt: the other rank's rows are not uploaded");
    const std::string text = r.describe();
    check(text.find("replaced_base_bytes=" + std::to_string(trellis_slice)) != std::string::npos &&
              text.find("overlay_bytes=" + std::to_string(window)) != std::string::npos &&
              text.find("net_saved_bytes=" + std::to_string(r.net_saved_bytes())) != std::string::npos &&
              text.find("double_resident_bytes=0") != std::string::npos,
          "receipt: describe names every count");
    // Negative control: the previous additive load (incumbent kept, whole head on every rank) is caught.
    hy::Residency additive;
    additive.add(hy::Role::head, trellis_slice, whole_head, whole_head, false);
    check(additive.double_resident() && additive.double_resident_bytes == trellis_slice && additive.replaced_base_bytes == 0U &&
              additive.net_saved_bytes() == -static_cast<std::int64_t>(whole_head) && additive.trimmed_overlay_bytes == 0U,
          "negative control: an overlay kept next to its superseded incumbent is reported as double-resident");
    check(additive.describe().find("double_resident_bytes=" + std::to_string(trellis_slice)) != std::string::npos,
          "negative control: the receipt names the double-resident bytes");
    // A drafter head keeps its incumbent by design: that is not a double residency.
    hy::Residency drafted;
    drafted.add(hy::Role::drafter, trellis_slice, window, whole_head, false);
    check(!drafted.double_resident() && drafted.kept_base_bytes == trellis_slice && drafted.replaced_base_bytes == 0U,
          "receipt: a drafter head's kept incumbent is kept, not doubled");
    profile::process_declines().clear();
}

}  // namespace

// The routed replacement: rot-lut325 routed-expert entries, bound only by the explicit switch on a family with a routed
// launch site, replacing the routed bank at plan time (no incumbent byte allocated, double_resident_bytes == 0).
void test_routed(const std::string& dir, const wei::Digest256& checkpoint) {
    namespace pair = strix::core::rot_lut325;
    const hy::Family routed_family{"routed", "native routed banks", hy::classify_module_names, hy::mask(hy::Role::head), 0, true};
    const hy::Family plain_family{"plain", "native routed banks", hy::classify_module_names, hy::mask(hy::Role::head), 0};
    const std::string head = "lm_head.weight", gate = "model.layers.9.mlp.experts.17.gate_proj.weight",
                      down = "model.layers.9.mlp.experts.17.down_proj.weight", other = "model.layers.9.mlp.experts.18.gate_proj.weight";
    const std::string path = dir + "/routed.rotlut-pack";
    (void)write_pack(path, checkpoint,
                     {{head, "head", 6U, 16U, 512U}, {gate, "routed-expert", rl::kPairBits, 16U, 256U}, {down, "expert", rl::kPairBits, 16U, 128U}});

    // Off (the default): the pack is admitted, its routed entries are known and unbound, and every routed bank is kept.
    hy::Request off = request_for(path, checkpoint, hy::Tier::turbo);
    const Opened unselected = open(routed_family, off);
    check(unselected.overlay.on() && unselected.overlay.routed_sites() == 2U && unselected.overlay.routed_bound() == 0U,
          "routed: entries are admitted unbound without the switch");
    check(unselected.overlay.summary().lut325_entries == 2U && unselected.overlay.summary().first_gate == "turbo" &&
              unselected.overlay.summary().identity == std::string(rl::kPairMixedPrefix) + std::string(rl::kLut6Identity),
          "routed: a pack with a 3.25-bit entry names both identities and has first gate turbo");
    check(hy::keeps_incumbent(unselected.overlay.sites(), gate) && hy::keeps_incumbent(unselected.overlay.sites(), down),
          "routed: unselected routed banks keep their incumbent storage");
    check(unselected.overlay.head() != nullptr && unselected.overlay.head()->bound, "routed: the head of the same pack still binds");

    // Selected: bound, superseding, and the incumbent is skipped at plan time.
    hy::Request on = off;
    on.routed = true;
    const Opened selected = open(routed_family, on);
    check(selected.overlay.on() && selected.overlay.routed_bound() == 2U, "routed: the switch binds the rot-lut325 routed entries");
    const hy::AdmittedSite* site = selected.overlay.find(gate);
    check(site && site->bound && site->role == hy::Role::routed_expert && site->bits == hy::kRoutedBits && site->rows == 16U &&
              site->columns == 256U,
          "routed: site record");
    check(!hy::keeps_incumbent(selected.overlay.sites(), gate) && !hy::keeps_incumbent(selected.overlay.sites(), down) &&
              hy::keeps_incumbent(selected.overlay.sites(), other),
          "routed: a bound routed matrix skips its incumbent; an expert the pack does not code keeps it");
    check(selected.overlay.describe().find("routed-expert:2 matrices(rot-lut325,2 bound)") != std::string::npos,
          "routed: describe counts the routed sites instead of listing them");
    if (site) {
        rl::PackTiles tiles;
        const auto status = selected.overlay.bind_tiles(*site, tiles);
        check(static_cast<bool>(status) && tiles.shape == pair::Shape{16U, 256U, 1U} && tiles.tiles.size() == tiles.shape.bytes() &&
                  (reinterpret_cast<std::uintptr_t>(tiles.tiles.data()) % pair::kAlignment) == 0U,
              "routed: the tiles of an entry bind, aligned, with the entry's shape: " + status.detail);
        rl::PackMatrix matrix;
        check(!selected.overlay.bind(*site, matrix), "routed: the row-scale loader refuses a rot-lut325 entry");
        const hy::AdmittedSite* bound_head = selected.overlay.head();
        check(bound_head && !selected.overlay.bind_tiles(*bound_head, tiles), "routed: the tile loader refuses a G32 entry");
        // A rank's window of the entry (half of the input groups) holds the source's codes: the bank a rank uploads.
        check(static_cast<bool>(selected.overlay.bind_tiles(*site, tiles)), "routed: rebind");
        const pair::Shape half{16U, 128U, 1U};
        std::vector<std::uint8_t> window(half.bytes());
        pair::window(tiles.view(), 0U, 0U, 16U, 2U, 2U, half, window);
        const auto part = pair::View::open(window);
        bool same = true;
        for (unsigned r = 0; r < 16U; ++r)
            for (unsigned g = 0; g < 2U; ++g) {
                const auto a = tiles.view().group(0U, r, 2U + g), b = part.group(0U, r, g);
                same = same && a.words == b.words && a.scale == b.scale;
            }
        check(same, "routed: a rank window keeps every code and scale of its groups");
    }

    // Residency receipt of a replaced bank, and its negative control (the additive defect must be counted).
    const std::uint64_t base = 900000U, resident = pair::Shape{16U, 128U, 1U}.bytes(), whole = pair::Shape{16U, 256U, 1U}.bytes();
    hy::Residency replaced;
    replaced.add(hy::Role::routed_expert, base, resident, whole, !hy::keeps_incumbent(selected.overlay.sites(), gate));
    check(replaced.double_resident_bytes == 0U && !replaced.double_resident() && replaced.replaced_base_bytes == base &&
              replaced.overlay_bytes == resident && replaced.trimmed_overlay_bytes == whole - resident &&
              replaced.net_saved_bytes() == static_cast<std::int64_t>(base) - static_cast<std::int64_t>(resident),
          "routed residency: a bank skipped at plan time leaves double_resident_bytes == 0");
    hy::Residency additive;
    additive.add(hy::Role::routed_expert, base, resident, whole, !hy::keeps_incumbent(unselected.overlay.sites(), gate));
    check(additive.double_resident_bytes == base && additive.double_resident(),
          "routed residency (negative control): an incumbent bank kept next to its replacement is counted");

    // Tier: 3.25 bit needs TURBO; EXACT needs the explicit opt-in; baseline refuses.
    hy::Request fast = on;
    fast.tier = hy::Tier::fast;
    check(declined(open(routed_family, fast), "requires the TURBO profile"), "routed: FAST refuses a pack with a 3.25-bit entry");
    hy::Request exact = on;
    exact.tier = hy::Tier::exact;
    check(!open(routed_family, exact).overlay.on(), "routed: EXACT refuses the routed replacement");

    // Admission: a family without a routed site, another label, another width, a non-routed matrix coded rot-lut325.
    check(declined(open(plain_family, on), "routed experts keep their") && !open(plain_family, on).overlay.on(),
          "routed: a family without a routed launch site refuses the pack as a whole");
    {
        const std::string bad = dir + "/routed-as-dense.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{gate, "dense", rl::kPairBits, 8U, 256U}});
        check(declined(open(routed_family, request_for(bad, checkpoint, hy::Tier::turbo)), "routed experts keep their"),
              "routed: a routed matrix under another label is refused");
    }
    {
        const std::string bad = dir + "/routed-g32.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{gate, "routed-expert", 4U}});
        check(declined(open(routed_family, request_for(bad, checkpoint, hy::Tier::turbo)), "rot-lut325 entries only"),
              "routed: a routed bank coded in a G32 width is refused");
    }
    {
        const std::string bad = dir + "/head-325.rotlut-pack";
        (void)write_pack(bad, checkpoint, {{head, "head", rl::kPairBits, 8U, 256U}});
        check(declined(open(routed_family, request_for(bad, checkpoint, hy::Tier::turbo)), "has no rot-lut325 launch"),
              "routed: a non-routed matrix coded rot-lut325 is refused");
    }
    {
        // The switch on a pack without routed entries: one record, and the pack's other sites still bind.
        const std::string none = dir + "/no-routed.rotlut-pack";
        (void)write_pack(none, checkpoint, {{head, "head", 6U, 16U, 512U}});
        hy::Request r = request_for(none, checkpoint, hy::Tier::turbo);
        r.routed = true;
        const Opened o = open(routed_family, r);
        check(o.overlay.on() && o.log.find("codes no routed-expert rot-lut325 entry") != std::string::npos,
              "routed: the switch on a pack without routed entries is one decline record");
        r.routed275 = true;
        const Opened o_mixed = open(routed_family, r);
        check(o_mixed.overlay.on() && o_mixed.log.find("codes no routed-expert rot-lut275+325 entry") != std::string::npos,
              "routed: mixed selector on a pack without routed entries names rot-lut275+325");
    }
}

// GLM routed plan: which layers a pack replaces, and the rank bank geometry (host rule of the engine's plan-time skip).
// DeepSeek-V4.1 routed binding (strix/ds41_hybrid_rot_lut.hpp): names, plan and host reference on both pair widths.
// The serving family (kFamily) declares no routed site and refuses the same pack.
void test_ds41_routed(const std::string& dir, const wei::Digest256& checkpoint) {
    namespace ds = strix::ds41::hybrid_rot_lut;
    check(!ds::kFamily.routed_site && !ds::kFamily.routed275_site && !ds::kFamily.routed225_site,
          "ds41: the serving family declares no routed site");
    check(ds::kRoutedFamily.routed_site && ds::kRoutedFamily.routed275_site && ds::kRoutedFamily.routed225_site &&
              ds::kRoutedFamily.head_serves == ds::kFamily.head_serves,
          "ds41: the routed family reads all three pair widths and serves the same head");
    const auto a = ds::parse_routed("blk.7.ffn_up_exps.weight#19");
    const auto b = ds::parse_routed("layers.42.ffn.experts.255.w2.weight");
    const auto c = ds::parse_routed("layers.0.ffn.experts.3.w3");
    check(a && a->layer == 7U && a->expert == 19U && a->matrix == 1U, "ds41 routed name: a member of a GGUF bank");
    check(b && b->layer == 42U && b->expert == 255U && b->matrix == 2U && c && c->expert == 3U && c->matrix == 1U,
          "ds41 routed name: released tensors (w1 gate, w3 up, w2 down)");
    check(!ds::parse_routed("blk.7.ffn_up_exps.weight") && !ds::parse_routed("blk.7.ffn_up_shexp.weight#1") &&
              !ds::parse_routed("layers.0.ffn.shared_experts.w1.weight") && !ds::parse_routed("layers.0.ffn.experts.x.w1.weight") &&
              !ds::parse_routed("layers.0.ffn.experts.3.w4.weight") && !ds::parse_routed("layers.0.attn.wq_a.weight") &&
              !ds::parse_routed("output.weight"),
          "ds41 routed name: other tensors are not routed matrices");
    using Role = hy::Role;
    check(ds::classify("blk.7.ffn_gate_exps.weight#0").role == Role::routed_expert && ds::classify("layers.1.ffn.experts.0.w1.weight").role == Role::routed_expert &&
              ds::classify("layers.1.ffn.shared_experts.w2.weight").role == Role::shared_expert && ds::classify("layers.1.attn.wkv.weight").role == Role::dense &&
              ds::classify("output.weight").role == Role::head && ds::classify("lm_head.weight").role == Role::head &&
              ds::classify("head.weight").role == Role::head && ds::classify("blk.3.attn_q.weight").role == Role::dense &&
              ds::classify("blk.1.engram_kv.weight").role == Role::dense &&
              ds::classify("layers.1.engram_kv.weight").role == Role::dense &&
              ds::classify("blk.7.indexer.attn_q_b.weight").role == Role::unknown &&
              ds::classify("blk.2.attn_compressor_kv.weight").role == Role::unknown &&
              ds::classify("blk.2.attn_compressor_gate.weight").role == Role::unknown &&
              ds::classify("layers.2.indexer.wq_b.weight").role == Role::unknown &&
              ds::classify("layers.2.attn.indexer.wk.weight").role == Role::unknown &&
              ds::classify("layers.2.indexer.weights_proj.weight").role == Role::unknown &&
              ds::classify("layers.2.attn.compressor_kv.weight").role == Role::unknown &&
              ds::classify("layers.1.attn_norm.weight").role == Role::unknown &&
              ds::classify("layers.2.indexer.k_norm.weight").role == Role::unknown &&
              ds::classify("layers.2.indexer.index_kpool_compress_ape.weight").role == Role::unknown &&
              ds::classify("layers.2.attn.sinks.weight").role == Role::unknown &&
              ds::classify("layers.1.ffn.gate.weight").role == Role::unknown &&
              ds::classify("blk.3.attn_q.weight#1").role == Role::unknown,
          "ds41 classify: both namings (engram_kv dense; indexer and attn_compressor protected in BF16)");
    check(ds::routed_identity(hy::kRoutedBits) == ds::kRoutedIdentity325 && ds::routed_identity(hy::kRouted275Bits) == ds::kRoutedIdentity275 &&
              ds::routed_identity(6U).empty() &&
              ds::routed_identity(hy::LayerPairWidths{hy::kRouted275Bits, hy::kRoutedBits}) == ds::kRoutedIdentity275_325 &&
              ds::routed_identity(hy::LayerPairWidths{hy::kRoutedBits, hy::kRouted275Bits}) == ds::kRoutedIdentity325_275 &&
              ds::routed_identity(hy::LayerPairWidths{hy::kRoutedBits, hy::kRoutedBits}) == ds::kRoutedIdentity325 &&
              ds::routed_identity(hy::LayerPairWidths{hy::kRouted275Bits, hy::kRouted275Bits}) == ds::kRoutedIdentity275 &&
              ds::routed_identity(hy::LayerPairWidths{}).empty(),
          "ds41 routed identities by uniform and mixed gate/up vs down widths");

    // A rank's banks: whole experts of its range. 2048 weights per tile: 832 bytes at 3.25 bit, 704 at 2.75.
    const auto g325 = ds::routed_geometry<strix::core::rot_lut325::Shape>(4096U, 2048U, 128U, 256U);
    const auto g275 = ds::routed_geometry<strix::core::rot_lut275::Shape>(4096U, 2048U, 128U, 256U);
    const std::uint64_t weights = 3ULL * 4096U * 2048U * 128U;
    check(g325.valid() && g275.valid() && g325.bank_bytes() == weights / 2048U * 832U && g275.bank_bytes() == weights / 2048U * 704U &&
              g275.wide == strix::core::rot_lut275::Shape{2048U, 4096U, 128U} && g275.down == strix::core::rot_lut275::Shape{4096U, 2048U, 128U},
          "ds41 routed geometry: exact bytes of a rank's banks");
    check(!ds::routed_geometry<strix::core::rot_lut275::Shape>(4096U, 2048U, 8U, 8U).valid(), "ds41 routed geometry: an empty range is no bank");
    // Expert-TP2 (STRIX_DS41_EXPERT_TP=1): DS41 full dimensions H = 5120, I = 2304, E = 384 -> I/2 = 1152 = 18 * 64.
    const auto tp325_r0 = ds::routed_geometry_tp<strix::core::rot_lut325::Shape>(5120U, 2304U, 384U, 2U, 0U);
    const auto tp325_r1 = ds::routed_geometry_tp<strix::core::rot_lut325::Shape>(5120U, 2304U, 384U, 2U, 1U);
    const auto tp275_r0 = ds::routed_geometry<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true);
    const auto tp275_r1 = ds::routed_geometry<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 0U, 384U, 2U, 1U, true);
    const auto ep275_r0 = ds::routed_geometry<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 0U, 192U, 2U, 0U, false);
    const std::uint64_t tp_weights = 3ULL * 5120U * 1152U * 384U;
    check(tp325_r0.valid() && tp325_r1.valid() && tp325_r0.is_expert_tp() && tp325_r1.is_expert_tp() &&
              tp325_r0.wide == strix::core::rot_lut325::Shape{1152U, 5120U, 384U} &&
              tp325_r0.down == strix::core::rot_lut325::Shape{5120U, 1152U, 384U} &&
              tp325_r0.inter_first == 0U && tp325_r1.inter_first == 1152U && tp325_r0.inter_width == 1152U &&
              tp325_r0.inter_first_group() == 0U && tp325_r1.inter_first_group() == 18U && tp325_r0.inter_groups() == 18U &&
              tp325_r0.experts() == 384U && tp325_r0.bank_bytes() == tp_weights / 2048U * 832U,
          "ds41 routed geometry: Expert-TP2 rot-lut325 exact slice (I/2 = 1152 = 18 * 64)");
    check(tp275_r0.valid() && tp275_r1.valid() && tp275_r0.is_expert_tp() && !ep275_r0.is_expert_tp() &&
              tp275_r0.wide == strix::core::rot_lut275::Shape{1152U, 5120U, 384U} &&
              tp275_r0.down == strix::core::rot_lut275::Shape{5120U, 1152U, 384U} &&
              tp275_r0.bank_bytes() == tp_weights / 2048U * 704U && tp275_r0.bank_bytes() == ep275_r0.bank_bytes(),
          "ds41 routed geometry: Expert-TP2 rot-lut275 matches EP per-rank residency");
    check(!ds::routed_geometry_tp<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 0U, 0U).valid() &&
              !ds::routed_geometry_tp<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 2U, 2U).valid() &&
              !ds::routed_geometry_tp<strix::core::rot_lut275::Shape>(5120U, 64U, 384U, 2U, 0U).valid() &&
              !ds::routed_geometry<strix::core::rot_lut275::Shape>(5120U, 2304U, 384U, 0U, 385U, 2U, 0U, false).valid(),
          "ds41 routed geometry: invalid TP2 / EP partitions are refused");

    // Small scale: 2 experts, hidden 128, expert width 64. Layer 0 at 2.75 bit, layer 1 at 3.25, layer 2 mixes widths.
    const unsigned experts = 2U, hidden = 128U, width = 64U, layers = 3U;
    const auto name = [](unsigned layer, unsigned expert, unsigned matrix) {
        return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + std::string(ds::kRoutedTensorNames[matrix]) + ".weight";
    };
    std::vector<Entry> entries{{"output.weight", "head", 6U, 16U, 512U}};
    for (unsigned l = 0; l < layers; ++l)
        for (unsigned e = 0; e < experts; ++e)
            for (unsigned m = 0; m < 3U; ++m) {
                const unsigned bits = l == 0U || (l == 2U && e == 1U) ? rl::kPair275Bits : rl::kPairBits;
                entries.push_back({name(l, e, m), "routed-expert", bits, m != 2U ? width : hidden, m != 2U ? hidden : width});
            }
    const std::string path = dir + "/ds41-routed.rotlut-pack";
    (void)write_pack(path, checkpoint, entries);
    const hy::Request off = request_for(path, checkpoint, hy::Tier::turbo);
    check(declined(open(ds::kFamily, off), "routed experts keep their") && !open(ds::kFamily, off).overlay.on(),
          "ds41: the serving family refuses a pack that codes a routed bank");
    const Opened unselected = open(ds::kRoutedFamily, off);
    check(unselected.overlay.on() && unselected.overlay.routed_sites() == 18U && unselected.overlay.routed_bound() == 0U &&
              unselected.overlay.summary().lut275_entries == 9U && unselected.overlay.summary().lut325_entries == 9U &&
              unselected.overlay.summary().first_gate == "turbo",
          "ds41 routed: both widths are admitted unbound without the switch");
    check(ds::plan_routed(unselected.overlay.sites(), layers, experts, hidden, width).replaced == 0U, "ds41 routed: nothing is replaced without the switch");
    check(unselected.overlay.describe().find("routed-expert:18 matrices(rot-lut275+325,0 bound)") != std::string::npos, "ds41 routed: describe names both widths");

    hy::Request narrow = off;
    narrow.routed275 = true;
    const Opened n = open(ds::kRoutedFamily, narrow);
    const auto plan275 = ds::plan_routed(n.overlay.sites(), layers, experts, hidden, width);
    check(n.overlay.routed_bound() == 9U && plan275.replaced == 1U && plan275.replaces(0U) && plan275.width(0U) == hy::kRouted275Bits &&
              !plan275.replaces(1U) && !plan275.replaces(2U) && plan275.declines.size() == 2U,
          "ds41 routed: rot-lut275 binds the 2.75-bit layer only");
    hy::Request wide = off;
    wide.routed = true;
    const Opened w = open(ds::kRoutedFamily, wide);
    const auto plan325 = ds::plan_routed(w.overlay.sites(), layers, experts, hidden, width);
    check(w.overlay.routed_bound() == 9U && plan325.replaced == 1U && plan325.replaces(1U) && plan325.width(1U) == hy::kRoutedBits &&
              !plan325.replaces(0U) && plan325.width(0U) == 0U,
          "ds41 routed: rot-lut325 binds the 3.25-bit layer only");
    {
        // Both widths bound at once through the runtime selector (rot-lut275+325 / auto): layer 0 binds 275, layer 1
        // binds 325, and layer 2 mixes widths within a single layer so it keeps its incumbent bank.
        for (const char* word : {"rot-lut275+325", "auto"}) {
            const Env env{{hy::kPackEnv, path}, {hy::kCheckpointEnv, hex(checkpoint)}, {hy::kRoutedEnv, word}, {hy::kTierEnv, "turbo"}};
            const hy::Resolution res = hy::resolve(ds::kRoutedFamily, lookup(env), profile::Name::turbo, false);
            const std::string want_word = std::string_view(word) == "auto" ? "rot-lut225+275+325" : "rot-lut275+325";
            check(res.request.routed && res.request.routed275 &&
                      hy::describe(ds::kRoutedFamily, res).find("routed=" + want_word + " (requested; in place of ") != std::string::npos,
                  std::string("ds41 routed describe names ") + want_word + " for " + word);
            const hy::Resolution glm_res = hy::resolve(strix::glm::hybrid_rot_lut::kFamily, lookup(env), profile::Name::turbo, false);
            check(hy::describe(strix::glm::hybrid_rot_lut::kFamily, glm_res).find("routed=rot-lut325 (requested; in place of ") != std::string::npos,
                  std::string("glm routed describe caps to supported rot-lut325 for ") + word);
            const Opened mixed = open(ds::kRoutedFamily, res.request);
            const auto both = ds::plan_routed(mixed.overlay.sites(), layers, experts, hidden, width);
            check(mixed.overlay.on() && mixed.overlay.routed_bound() == 18U &&
                      mixed.overlay.describe().find("routed-expert:18 matrices(rot-lut275+325,18 bound)") != std::string::npos &&
                      both.replaced == 2U && both.replaces(0U) && both.width(0U) == hy::kRouted275Bits &&
                      both.replaces(1U) && both.width(1U) == hy::kRoutedBits && !both.replaces(2U) && both.declines.size() == 1U &&
                      both.declines[0].find("mixes the gate/up pair widths") != std::string::npos,
                  std::string("ds41 routed (") + word + "): mixed pack replaces 275 and 325 layers cleanly and declines mixed-within-bank");
            check(ds::plan_routed(mixed.overlay.sites(), 1U, experts, hidden, width).replaced == 1U &&
                      ds::plan_routed(mixed.overlay.sites(), layers, experts + 1U, hidden, width).replaced == 0U,
                  "ds41 routed: layers outside the target and incomplete banks are not replaced");
        }
    }
    hy::Request exact = narrow;
    exact.tier = hy::Tier::exact;
    hy::Request fast = narrow;
    fast.tier = hy::Tier::fast;
    check(!open(ds::kRoutedFamily, exact).overlay.on() && !open(ds::kRoutedFamily, fast).overlay.on(), "ds41 routed: EXACT and FAST refuse the pack");

    // Host reference on the layer-0 (2.75 bit) and layer-1 (3.25 bit) banks, assembled from the pack as a rank would.
    const auto run = [&]<class Tiles, class Pair>(const Opened& opened, const hy::RoutedPlan& plan, unsigned layer, Pair, const char* what) {
        using Shape = decltype(Tiles{}.shape);
        const Shape wide_shape{width, hidden, experts}, down_shape{hidden, width, experts};
        std::array<std::vector<std::uint8_t>, 3> bank;
        std::array<std::vector<float>, 3> dense;  // decoded weights [experts][rows][columns]
        bool bound = plan.replaces(layer);
        for (unsigned m = 0; m < 3U && bound; ++m) {
            const Shape shape = m != 2U ? wide_shape : down_shape;
            bank[m].resize(shape.bytes());
            dense[m].resize(shape.weights());
            for (unsigned e = 0; e < experts; ++e) {
                Tiles tiles;
                bound = bound && static_cast<bool>(opened.overlay.bind_tiles(*plan.layers[layer][e * 3U + m], tiles));
                if (!bound) break;
                Pair::window(tiles.view(), 0U, 0U, shape.rows, 0U, shape.groups(), shape,
                             std::span(bank[m]).subspan(e * (shape.bytes() / experts), shape.bytes() / experts));
            }
        }
        check(bound, std::string(what) + ": the banks of a replaced layer bind");
        if (!bound) return;
        const auto gate = Pair::open(bank[0]), up = Pair::open(bank[1]), down = Pair::open(bank[2]);
        const unsigned rows = 3U, top = 2U;
        std::mt19937 rng(77U + layer);
        std::normal_distribution<float> dist(0.0F, 60.0F);
        std::vector<float> x(std::size_t{rows} * hidden);
        for (auto& v : x) v = dist(rng);
        const std::vector<std::uint32_t> ids{0U, 1U, 1U, 0U, 1U, 1U};
        std::vector<float> raw(ids.size() * hidden), loose(raw.size()), one(hidden);
        ds::routed_reference(gate, up, down, x, rows, ids, top, 10.0F, raw);
        // Every slot depends on its own row and expert only.
        bool independent = true;
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            const std::uint32_t id[1] = {ids[slot]};
            ds::routed_reference(gate, up, down, std::span<const float>(x).subspan((slot / top) * hidden, hidden), 1U, id, 1U, 10.0F, one);
            independent = independent && std::memcmp(one.data(), raw.data() + slot * hidden, hidden * sizeof(float)) == 0;
        }
        check(independent, std::string(what) + ": a slot is the single-row statement of its row and expert, bit for bit");
        // The clamp is the family's: a looser limit changes the window on inputs that reach it.
        ds::routed_reference(gate, up, down, x, rows, ids, top, 1.0e30F, loose);
        check(std::memcmp(loose.data(), raw.data(), raw.size() * sizeof(float)) != 0, std::string(what) + ": the SwiGLU clamp acts");
        // Against the FP32 products of the decoded weights (the integer walk codes the inputs to 8 bits per group).
        double num = 0.0, den = 0.0;
        std::vector<float> g(width), u(width), y(hidden);
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            const auto row = std::span<const float>(x).subspan((slot / top) * hidden, hidden);
            Pair::gemv(gate, row, g, ids[slot]);
            Pair::gemv(up, row, u, ids[slot]);
            for (unsigned i = 0; i < width; ++i) g[i] = strix::moe::declared_math::swiglu_clamped(g[i], u[i], 10.0F);
            Pair::gemv(down, g, y, ids[slot]);
            for (unsigned i = 0; i < hidden; ++i) {
                const double d = static_cast<double>(raw[slot * hidden + i]) - static_cast<double>(y[i]);
                num += d * d;
                den += static_cast<double>(y[i]) * static_cast<double>(y[i]);
            }
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
        check(rel < 0.08, std::string(what) + ": integer window against the FP32 products, relative error " + std::to_string(rel));
        std::vector<std::uint32_t> bad = ids;
        bad[3] = experts;
        bool threw = false;
        try {
            ds::routed_reference(gate, up, down, x, rows, bad, top, 10.0F, raw);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        check(threw, std::string(what) + ": an expert outside the bank is refused");
    };
    struct P325 {
        static auto open(std::span<const std::uint8_t> b) { return strix::core::rot_lut325::View::open(b); }
        static void window(strix::core::rot_lut325::View v, unsigned e, unsigned r0, unsigned r, unsigned g0, unsigned g,
                           strix::core::rot_lut325::Shape bank, std::span<std::uint8_t> out) {
            strix::core::rot_lut325::window(v, e, r0, r, g0, g, bank, out);
        }
        static void gemv(strix::core::rot_lut325::View m, std::span<const float> x, std::span<float> y, unsigned e) {
            strix::core::rot_lut325::gemv(m, x, 1U, y, e);
        }
    };
    struct P275 {
        static auto open(std::span<const std::uint8_t> b) { return strix::core::rot_lut275::View::open(b); }
        static void window(strix::core::rot_lut275::View v, unsigned e, unsigned r0, unsigned r, unsigned g0, unsigned g,
                           strix::core::rot_lut275::Shape bank, std::span<std::uint8_t> out) {
            strix::core::rot_lut275::window(v, e, r0, r, g0, g, bank, out);
        }
        static void gemv(strix::core::rot_lut275::View m, std::span<const float> x, std::span<float> y, unsigned e) {
            strix::core::rot_lut275::gemv(m, x, 1U, y, e);
        }
    };
    run.template operator()<rl::PackTiles275, P275>(n, plan275, 0U, P275{}, "ds41 routed rot-lut275");
    run.template operator()<rl::PackTiles, P325>(w, plan325, 1U, P325{}, "ds41 routed rot-lut325");

    // Expert-TP2 slicing + host reference check on both pair widths: rank 0 + rank 1 partials sum bit-identically
    // to full-width evaluation when each rank holds one 64-group slice (down lanes = 2 -> lane0 + lane1).
    const auto check_tp2_slice = [&]<class Pair>(Pair, const char* what) {
        using Shape = decltype(Pair::shape(0U, 0U, 0U));
        constexpr unsigned kH = 128U, kI = 128U, kE = 2U, kRows = 2U, kTop = 2U;
        const auto g_full = ds::routed_geometry<Shape>(kH, kI, 0U, kE);
        const auto g_r0 = ds::routed_geometry_tp<Shape>(kH, kI, kE, 2U, 0U);
        const auto g_r1 = ds::routed_geometry_tp<Shape>(kH, kI, kE, 2U, 1U);
        check(g_full.valid() && g_r0.valid() && g_r1.valid(), std::string(what) + ": TP2 test geometry");
        std::mt19937 rng(313U);
        std::normal_distribution<float> dist(0.0F, 1.0F);
        std::array<std::vector<std::uint8_t>, 3> full_bank, r0_bank, r1_bank;
        for (unsigned m = 0; m < 3U; ++m) {
            const bool is_wide = m != 2U;
            const Shape sf = is_wide ? g_full.wide : g_full.down;
            const Shape s0 = is_wide ? g_r0.wide : g_r0.down;
            full_bank[m].resize(sf.bytes());
            r0_bank[m].resize(s0.bytes());
            r1_bank[m].resize(s0.bytes());
            for (unsigned e = 0; e < kE; ++e) {
                std::vector<float> mat_w(std::size_t{sf.rows} * sf.columns);
                for (auto& v : mat_w) v = dist(rng);
                const auto img = Pair::pack(Shape{sf.rows, sf.columns, 1U}, mat_w);
                const auto view = Pair::open(Pair::bytes(img));
                ds::slice_routed_matrix(view, g_full, m, std::span(full_bank[m]).subspan(e * (sf.bytes() / kE), sf.bytes() / kE));
                ds::slice_routed_matrix(view, g_r0, m, std::span(r0_bank[m]).subspan(e * (s0.bytes() / kE), s0.bytes() / kE));
                ds::slice_routed_matrix(view, g_r1, m, std::span(r1_bank[m]).subspan(e * (s0.bytes() / kE), s0.bytes() / kE));
            }
        }
        std::vector<float> x(std::size_t{kRows} * kH);
        for (auto& v : x) v = dist(rng) * 8.0F;
        const std::vector<std::uint32_t> ids{0U, 1U, 1U, 0U};
        std::vector<float> y_full(ids.size() * kH), y_r0(ids.size() * kH), y_r1(ids.size() * kH);
        ds::routed_reference(Pair::open(full_bank[0]), Pair::open(full_bank[1]), Pair::open(full_bank[2]), x, kRows, ids, kTop, 10.0F, y_full);
        ds::routed_reference(Pair::open(r0_bank[0]), Pair::open(r0_bank[1]), Pair::open(r0_bank[2]), x, kRows, ids, kTop, 10.0F, y_r0);
        ds::routed_reference(Pair::open(r1_bank[0]), Pair::open(r1_bank[1]), Pair::open(r1_bank[2]), x, kRows, ids, kTop, 10.0F, y_r1);
        std::vector<float> y_sum(ids.size() * kH);
        for (std::size_t i = 0; i < y_sum.size(); ++i) y_sum[i] = y_r0[i] + y_r1[i];
        check(std::memcmp(y_full.data(), y_sum.data(), y_full.size() * sizeof(float)) == 0,
              std::string(what) + ": Expert-TP2 rank0 + rank1 partials match full-width routed_reference bit for bit");
    };
    struct S325 {
        static auto shape(unsigned r, unsigned c, unsigned e) { return strix::core::rot_lut325::Shape{r, c, e}; }
        static auto pack(strix::core::rot_lut325::Shape s, std::span<const float> w) { return strix::core::rot_lut325::pack(s, w); }
        static auto bytes(const strix::core::rot_lut325::Image& i) { return strix::core::rot_lut325::bytes(i); }
        static auto open(std::span<const std::uint8_t> b) { return strix::core::rot_lut325::View::open(b); }
    };
    struct S275 {
        static auto shape(unsigned r, unsigned c, unsigned e) { return strix::core::rot_lut275::Shape{r, c, e}; }
        static auto pack(strix::core::rot_lut275::Shape s, std::span<const float> w) { return strix::core::rot_lut275::pack(s, w); }
        static auto bytes(const strix::core::rot_lut275::Image& i) { return strix::core::rot_lut275::bytes(i); }
        static auto open(std::span<const std::uint8_t> b) { return strix::core::rot_lut275::View::open(b); }
    };
    struct S225 {
        static auto shape(unsigned r, unsigned c, unsigned e) { return strix::core::rot_lut225::Shape{r, c, e}; }
        static auto pack(strix::core::rot_lut225::Shape s, std::span<const float> w) { return strix::core::rot_lut225::pack(s, w); }
        static auto bytes(const strix::core::rot_lut225::Image& i) { return strix::core::rot_lut225::bytes(i); }
        static auto open(std::span<const std::uint8_t> b) { return strix::core::rot_lut225::View::open(b); }
    };
    check_tp2_slice(S225{}, "ds41 tp2 rot-lut225");
    check_tp2_slice(S275{}, "ds41 tp2 rot-lut275");
    check_tp2_slice(S325{}, "ds41 tp2 rot-lut325");

    // Three-width routed pack (225 + 275 + 325) and intra-layer 225+275 / 225+325 mix.
    {
        constexpr unsigned kTriLayers = 3U;
        std::vector<Entry> tri_entries{{"output.weight", "head", 6U, 16U, 512U}};
        for (unsigned l = 0; l < kTriLayers; ++l)
            for (unsigned e = 0; e < experts; ++e)
                for (unsigned m = 0; m < 3U; ++m) {
                    const unsigned bits = l == 0U ? rl::kPair225Bits
                                        : l == 1U ? (m != 2U ? rl::kPair225Bits : rl::kPair275Bits)
                                                  : (m != 2U ? rl::kPair225Bits : rl::kPairBits);
                    tri_entries.push_back(
                        {name(l, e, m), "routed-expert", bits, m != 2U ? width : hidden, m != 2U ? hidden : width});
                }
        const std::string tri_path = dir + "/ds41-routed-225-275-325.rotlut-pack";
        (void)write_pack(tri_path, checkpoint, tri_entries);
        hy::Request req = request_for(tri_path, checkpoint, hy::Tier::turbo);
        req.routed = req.routed275 = req.routed225 = true;
        const Opened to = open(ds::kRoutedFamily, req);
        const auto tplan = ds::plan_routed(to.overlay.sites(), kTriLayers, experts, hidden, width);
        check(to.overlay.on() && to.overlay.summary().lut225_entries == 14U && to.overlay.summary().lut275_entries == 2U &&
                  to.overlay.summary().lut325_entries == 2U &&
                  to.overlay.summary().identity == "rot-lut225+275+325+rot-lut6-g32-v1" &&
                  to.overlay.describe().find("routed-expert:18 matrices(rot-lut225+275+325,18 bound)") != std::string::npos &&
                  tplan.replaced == 3U && tplan.width(0U) == hy::kRouted225Bits &&
                  tplan.gate_up_width(1U) == hy::kRouted225Bits && tplan.down_width(1U) == hy::kRouted275Bits &&
                  tplan.gate_up_width(2U) == hy::kRouted225Bits && tplan.down_width(2U) == hy::kRoutedBits,
              "ds41 225+275+325: three-width pack summary, describe, uniform 225 and intra-layer 225+275/325 admitted");
        const auto b225 = ds::routed_layer_bytes(hy::LayerPairWidths{hy::kRouted225Bits, hy::kRouted225Bits},
                                                 5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true);
        const std::uint64_t mat_w = 5120ULL * 1152U * 384U;
        check(b225.valid() && b225.gate == mat_w / 2048U * 576U && b225.down == b225.gate &&
                  ds::routed_identity(hy::kRouted225Bits) == ds::kRoutedIdentity225 &&
                  ds::routed_identity(hy::LayerPairWidths{hy::kRouted225Bits, hy::kRouted275Bits}) == ds::kRoutedIdentity225_275 &&
                  ds::routed_identity(hy::LayerPairWidths{hy::kRouted225Bits, hy::kRoutedBits}) == ds::kRoutedIdentity225_325,
              "ds41 225: routed_layer_bytes (576 B/tile) and identities");
        // Verify PackTiles225 bind_tiles on layer 0.
        rl::PackTiles225 tiles225;
        check(static_cast<bool>(to.overlay.bind_tiles(*tplan.layers[0U][0U], tiles225)) &&
                  tiles225.shape == strix::core::rot_lut225::Shape{width, hidden, 1U},
              "ds41 225: overlay.bind_tiles(PackTiles225)");
    }

    // Intra-layer asymmetric pair widths (P0.2):
    //   layer 0: gate/up @ 275 + down @ 325 (admitted)
    //   layer 1: gate/up @ 325 + down @ 275 (admitted)
    //   layer 2: gate @ 275, up @ 325, down @ 325 (rejected: w1 != w3)
    //   layer 3: gate/up @ 275, expert 0 down @ 275, expert 1 down @ 325 (rejected: mixed down bank)
    {
        constexpr unsigned kMixLayers = 4U;
        std::vector<Entry> mix_entries{{"output.weight", "head", 6U, 16U, 512U}};
        for (unsigned l = 0; l < kMixLayers; ++l)
            for (unsigned e = 0; e < experts; ++e)
                for (unsigned m = 0; m < 3U; ++m) {
                    unsigned bits = rl::kPairBits;
                    if (l == 0U) bits = (m != 2U) ? rl::kPair275Bits : rl::kPairBits;
                    else if (l == 1U) bits = (m != 2U) ? rl::kPairBits : rl::kPair275Bits;
                    else if (l == 2U) bits = (m == 0U) ? rl::kPair275Bits : rl::kPairBits;
                    else bits = (m != 2U || e == 0U) ? rl::kPair275Bits : rl::kPairBits;
                    mix_entries.push_back(
                        {name(l, e, m), "routed-expert", bits, m != 2U ? width : hidden, m != 2U ? hidden : width});
                }
        const std::string mix_path = dir + "/ds41-routed-intralayer-mix.rotlut-pack";
        (void)write_pack(mix_path, checkpoint, mix_entries);
        hy::Request req = request_for(mix_path, checkpoint, hy::Tier::turbo);
        req.routed = true;
        req.routed275 = true;
        const Opened mo = open(ds::kRoutedFamily, req);
        const auto mplan = ds::plan_routed(mo.overlay.sites(), kMixLayers, experts, hidden, width);
        check(mo.overlay.on() && mplan.replaced == 2U && mplan.replaces(0U) && mplan.replaces(1U) &&
                  !mplan.replaces(2U) && !mplan.replaces(3U),
              "ds41 intra-layer mix: w2@325+w1/w3@275 and w2@275+w1/w3@325 admitted; w1!=w3 and mixed down rejected");
        check(mplan.gate_up_width(0U) == hy::kRouted275Bits && mplan.down_width(0U) == hy::kRoutedBits &&
                  mplan.width(0U) == 0U && mplan.layer_widths(0U).mixed() &&
                  mplan.gate_up_width(1U) == hy::kRoutedBits && mplan.down_width(1U) == hy::kRouted275Bits &&
                  mplan.width(1U) == 0U && mplan.layer_widths(1U).mixed(),
              "ds41 intra-layer mix: gate_up_width / down_width / layer_widths accurately reflect per-bank formats");
        check(mplan.declines.size() == 2U &&
                  mplan.declines[0].find("layer 2:") != std::string::npos &&
                  mplan.declines[0].find("mixes the gate/up pair widths") != std::string::npos &&
                  mplan.declines[1].find("layer 3:") != std::string::npos &&
                  mplan.declines[1].find("mixes the down pair widths") != std::string::npos,
              "ds41 intra-layer mix: distinct decline messages for gate/up mismatch vs down mismatch");
        // Single-width requests reject mixed layers (because the other width is unbound).
        hy::Request only275 = request_for(mix_path, checkpoint, hy::Tier::turbo);
        only275.routed275 = true;
        const Opened mo275 = open(ds::kRoutedFamily, only275);
        check(ds::plan_routed(mo275.overlay.sites(), kMixLayers, experts, hidden, width).replaced == 0U,
              "ds41 intra-layer mix: single-width rot-lut275 request declines mixed layers");
        // Verify exact bank byte calculation for DS41 TP2 mixed w1/w3@275 + w2@325.
        const auto mix_bytes = ds::routed_layer_bytes(hy::LayerPairWidths{hy::kRouted275Bits, hy::kRoutedBits},
                                                      5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true);
        const std::uint64_t one_mat_weights = 5120ULL * 1152U * 384U;
        check(mix_bytes.valid() && mix_bytes.gate == one_mat_weights / 2048U * 704U &&
                  mix_bytes.up == mix_bytes.gate && mix_bytes.down == one_mat_weights / 2048U * 832U &&
                  mix_bytes.total() == 2U * mix_bytes.gate + mix_bytes.down,
              "ds41 intra-layer mix: routed_layer_bytes computes exact mixed TP2 bytes");
        // Mixed-width host routed_reference + TP2 bit-exactness check (w1/w3@275 + w2@325).
        constexpr unsigned kH = 128U, kI = 128U, kE = 2U, kRows = 2U, kTop = 2U;
        const auto gf275 = ds::routed_geometry<strix::core::rot_lut275::Shape>(kH, kI, 0U, kE);
        const auto gf325 = ds::routed_geometry<strix::core::rot_lut325::Shape>(kH, kI, 0U, kE);
        const auto gr0_275 = ds::routed_geometry_tp<strix::core::rot_lut275::Shape>(kH, kI, kE, 2U, 0U);
        const auto gr1_275 = ds::routed_geometry_tp<strix::core::rot_lut275::Shape>(kH, kI, kE, 2U, 1U);
        const auto gr0_325 = ds::routed_geometry_tp<strix::core::rot_lut325::Shape>(kH, kI, kE, 2U, 0U);
        const auto gr1_325 = ds::routed_geometry_tp<strix::core::rot_lut325::Shape>(kH, kI, kE, 2U, 1U);
        std::mt19937 rng(909U);
        std::normal_distribution<float> dist(0.0F, 1.0F);
        std::vector<std::uint8_t> g_full(gf275.wide.bytes()), u_full(gf275.wide.bytes()), d_full(gf325.down.bytes());
        std::vector<std::uint8_t> g_r0(gr0_275.wide.bytes()), u_r0(gr0_275.wide.bytes()), d_r0(gr0_325.down.bytes());
        std::vector<std::uint8_t> g_r1(gr1_275.wide.bytes()), u_r1(gr1_275.wide.bytes()), d_r1(gr1_325.down.bytes());
        for (unsigned e = 0; e < kE; ++e) {
            for (unsigned m = 0; m < 2U; ++m) {
                std::vector<float> mat_w(std::size_t{kI} * kH);
                for (auto& v : mat_w) v = dist(rng);
                const auto img = S275::pack(S275::shape(kI, kH, 1U), mat_w);
                const auto view = S275::open(S275::bytes(img));
                auto& bf = (m == 0U ? g_full : u_full);
                auto& b0 = (m == 0U ? g_r0 : u_r0);
                auto& b1 = (m == 0U ? g_r1 : u_r1);
                ds::slice_routed_matrix(view, gf275, m, std::span(bf).subspan(e * (gf275.wide.bytes() / kE), gf275.wide.bytes() / kE));
                ds::slice_routed_matrix(view, gr0_275, m, std::span(b0).subspan(e * (gr0_275.wide.bytes() / kE), gr0_275.wide.bytes() / kE));
                ds::slice_routed_matrix(view, gr1_275, m, std::span(b1).subspan(e * (gr1_275.wide.bytes() / kE), gr1_275.wide.bytes() / kE));
            }
            std::vector<float> mat_d(std::size_t{kH} * kI);
            for (auto& v : mat_d) v = dist(rng);
            const auto img = S325::pack(S325::shape(kH, kI, 1U), mat_d);
            const auto view = S325::open(S325::bytes(img));
            ds::slice_routed_matrix(view, gf325, 2U, std::span(d_full).subspan(e * (gf325.down.bytes() / kE), gf325.down.bytes() / kE));
            ds::slice_routed_matrix(view, gr0_325, 2U, std::span(d_r0).subspan(e * (gr0_325.down.bytes() / kE), gr0_325.down.bytes() / kE));
            ds::slice_routed_matrix(view, gr1_325, 2U, std::span(d_r1).subspan(e * (gr1_325.down.bytes() / kE), gr1_325.down.bytes() / kE));
        }
        std::vector<float> x(std::size_t{kRows} * kH);
        for (auto& v : x) v = dist(rng) * 8.0F;
        const std::vector<std::uint32_t> ids{0U, 1U, 1U, 0U};
        std::vector<float> y_full(ids.size() * kH), y_r0(ids.size() * kH), y_r1(ids.size() * kH), y_sum(ids.size() * kH);
        ds::routed_reference(S275::open(g_full), S275::open(u_full), S325::open(d_full), x, kRows, ids, kTop, 10.0F, y_full);
        ds::routed_reference(S275::open(g_r0), S275::open(u_r0), S325::open(d_r0), x, kRows, ids, kTop, 10.0F, y_r0);
        ds::routed_reference(S275::open(g_r1), S275::open(u_r1), S325::open(d_r1), x, kRows, ids, kTop, 10.0F, y_r1);
        for (std::size_t i = 0; i < y_sum.size(); ++i) y_sum[i] = y_r0[i] + y_r1[i];
        check(std::memcmp(y_full.data(), y_sum.data(), y_full.size() * sizeof(float)) == 0,
              "ds41 intra-layer mix (w1/w3@275 + w2@325): Expert-TP2 rank0 + rank1 partials match full-width bit for bit");

        // Plan-time skip, planned device bytes and identity suffix for DS41 HIP routed wiring (P0.1).
        check(ds::parse_gguf_routed_bank_layer("blk.0.ffn_gate_exps.weight") == 0U &&
                  ds::parse_gguf_routed_bank_layer("blk.39.ffn_up_exps.weight") == 39U &&
                  ds::parse_gguf_routed_bank_layer("blk.14.ffn_down_exps.weight") == 14U &&
                  !ds::parse_gguf_routed_bank_layer("blk.14.ffn_down_shexp.weight").has_value() &&
                  !ds::parse_gguf_routed_bank_layer("blk.14.ffn_gate_exps.weight#0").has_value() &&
                  !ds::parse_gguf_routed_bank_layer("output.weight").has_value(),
              "ds41 plan-time skip: parse_gguf_routed_bank_layer matches rank-3 GGUF routed banks only");
        check(ds::routed_plan_skips_gguf_bank(mplan, "blk.0.ffn_gate_exps.weight") &&
                  ds::routed_plan_skips_gguf_bank(mplan, "blk.0.ffn_down_exps.weight") &&
                  ds::routed_plan_skips_gguf_bank(mplan, "blk.1.ffn_up_exps.weight") &&
                  !ds::routed_plan_skips_gguf_bank(mplan, "blk.2.ffn_gate_exps.weight") &&
                  !ds::routed_plan_skips_gguf_bank(mplan, "blk.3.ffn_down_exps.weight") &&
                  !ds::routed_plan_skips_gguf_bank(mplan, "blk.0.ffn_gate_shexp.weight"),
              "ds41 plan-time skip: replaced layers skip incumbent GGUF _exps.weight; unreplaced and shared stay loaded");
        std::vector<bool> mask(40U, true);
        unsigned loaded = 0;
        for (unsigned l = 0; l < mask.size(); ++l) {
            for (const auto* kind : {"gate", "up", "down"}) {
                const auto bank_name = "blk." + std::to_string(l) + ".ffn_" + kind + "_exps.weight";
                if (!ds::skip_prefill_weight(mask, false, bank_name)) ++loaded;
            }
        }
        check(loaded == 0U, "all 120 GGUF expert banks omitted for a fully covered prefill");
        mask[3] = false;
        check(!ds::skip_prefill_weight(mask, true, "blk.3.ffn_down_exps.weight") &&
              !ds::skip_prefill_weight(mask, true, "blk.2.ffn_up_shexp.weight") &&
              !ds::skip_prefill_weight({}, false, "blk.0.ffn_gate_exps.weight") &&
              !ds::skip_prefill_weight(mask, false, "output.weight") &&
              ds::skip_prefill_weight(mask, true, "output.weight"), "prefill falls back only for unbound sites");
        const std::uint64_t ws_ep = ds::routed_workspace_bytes(16U, 6U, hidden, width, experts);
        // Full external EP coverage, including the optional joint staging reservation.
        static_assert(ds::routed_workspace_bytes(2048, 6, 5120, 2304, 192) +
                      strix::ds41::prefill_external_layout(2048, 6, 5120).bytes +
                      strix::ds41::prefill_joint_layout(2048, 6, 5120).bytes == 304936212U);
        const std::uint64_t l0_ep = ds::routed_layer_bytes(mplan.layer_widths(0U), hidden, width, experts, 0U, experts, 1U, 0U, false).total();
        const std::uint64_t l1_ep = ds::routed_layer_bytes(mplan.layer_widths(1U), hidden, width, experts, 0U, experts, 1U, 0U, false).total();
        check(ws_ep > 0U &&
                  ds::routed_planned_device_bytes(mplan, 0U, kMixLayers, hidden, width, experts, 0U, experts, 1U, 0U, false, 16U, 6U) ==
                      l0_ep + l1_ep + ws_ep &&
                  ds::routed_planned_device_bytes(mplan, 2U, kMixLayers, hidden, width, experts, 0U, experts, 1U, 0U, false, 16U, 6U) == 0U,
              "ds41 plan-time skip: routed_planned_device_bytes accounts exact mixed banks + workspace for active layer window");
        const std::uint64_t ws_tp = ds::routed_workspace_bytes(16U, 6U, 5120U, 1152U, 384U);
        check(ds::routed_max_plan_groups(256U, 6U, 384U) == 433U &&
              ds::routed_max_plan_groups(256U, 6U, 192U) == 241U &&
              ds::routed_max_plan_groups(15U, 6U, 384U) == 91U,
              "wide prefill CSR covers tiled TP, EP and untiled tails including sentinel");
        const std::uint64_t l0_tp = ds::routed_layer_bytes(mplan.layer_widths(0U), 5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true).total();
        const std::uint64_t l1_tp = ds::routed_layer_bytes(mplan.layer_widths(1U), 5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true).total();
        check(ws_tp > 0U &&
                  ds::routed_planned_device_bytes(mplan, 0U, kMixLayers, 5120U, 2304U, 384U, 0U, 384U, 2U, 0U, true, 16U, 6U) ==
                      l0_tp + l1_tp + ws_tp,
              "ds41 plan-time skip: full DS41 TP2 dimensions exact mixed banks + workspace");
        const std::string id_tp = ds::routed_identity_suffix(mplan, 0U, kMixLayers, mo.overlay.content_hex(), true);
        const std::string id_ep = ds::routed_identity_suffix(mplan, 0U, kMixLayers, mo.overlay.content_hex(), false);
        const std::string id_none = ds::routed_identity_suffix(mplan, 2U, kMixLayers, mo.overlay.content_hex(), true);
        check(!id_tp.empty() && !id_ep.empty() && id_tp != id_ep && id_none.empty(),
              "ds41 routed identity suffix: distinct between TP and EP, empty when no active layer is replaced");
    }
}

void test_glm_routed_plan() {
    namespace glm = strix::glm::hybrid_rot_lut;
    check(glm::kFamily.routed_site, "glm: the family has a routed launch site");
    const auto name = glm::parse_routed("model.language_model.layers.9.mlp.experts.17.down_proj.weight");
    check(name && name->layer == 9U && name->expert == 17U && name->matrix == 2U, "glm routed name: layer, expert, matrix");
    const auto bare = glm::parse_routed("model.layers.44.mlp.experts.0.gate_proj");
    check(bare && bare->layer == 44U && bare->expert == 0U && bare->matrix == 0U, "glm routed name without .weight");
    check(!glm::parse_routed("model.layers.9.mlp.shared_experts.gate_proj.weight") && !glm::parse_routed("model.layers.9.mlp.experts.x.up_proj") &&
              !glm::parse_routed("model.layers.9.mlp.experts.3.q_proj.weight") && !glm::parse_routed("lm_head.weight"),
          "glm routed name: other tensors are not routed matrices");

    // GLM-5.3 TP2: 1.371 GiB per layer and rank, 57.6 GiB for the 42 routed layers (3.25 bit per weight, no padding).
    const auto g = glm::routed_geometry(4096U, 2048U, 288U, 2U);
    check(g.valid() && g.wide == strix::core::rot_lut325::Shape{1024U, 4096U, 288U} &&
              g.down == strix::core::rot_lut325::Shape{4096U, 1024U, 288U} && g.bank_bytes() == 1472200704ULL &&
              42ULL * g.bank_bytes() == 61832429568ULL,
          "glm routed geometry: rank banks and exact bytes");
    check(!glm::routed_geometry(4096U, 2048U, 288U, 0U).valid() && !glm::routed_geometry(4096U, 2048U, 288U, 3U).valid() &&
              glm::routed_geometry(4096U, 2048U, 288U, 1U).bank_bytes() == 2ULL * g.bank_bytes(),
          "glm routed geometry: world 1 holds whole experts; an uneven split is no bank");

    // Small scale: 2 experts, hidden 256, expert width 128. Layer 3 complete, 4 partial, 5 wrong shape, 45 (MTP) complete.
    const unsigned experts = 2U, hidden = 256U, width = 128U;
    std::vector<hy::AdmittedSite> sites;
    const auto add = [&](unsigned layer, unsigned expert, unsigned matrix, bool bound = true, std::uint32_t rows = 0U) {
        hy::AdmittedSite s;
        s.tensor = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + "." +
                   std::string(glm::kRoutedMatrixNames[matrix]) + ".weight";
        s.role = s.family_role = hy::Role::routed_expert;
        s.bits = hy::kRoutedBits;
        s.rows = rows != 0U ? rows : matrix != 2U ? width : hidden;
        s.columns = matrix != 2U ? hidden : width;
        s.bound = bound;
        sites.push_back(std::move(s));
    };
    for (const unsigned layer : {3U, 45U})
        for (unsigned e = 0; e < experts; ++e)
            for (unsigned m = 0; m < 3U; ++m) add(layer, e, m);
    for (unsigned m = 0; m < 3U; ++m) add(4U, 0U, m);
    add(4U, 1U, 0U);
    add(4U, 1U, 1U);  // layer 4 lacks expert 1's down
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned m = 0; m < 3U; ++m) add(5U, e, m, true, m == 0U && e == 1U ? 64U : 0U);
    hy::AdmittedSite head;
    head.tensor = "lm_head.weight";
    head.role = head.family_role = hy::Role::head;
    head.bound = true;
    sites.push_back(head);
    const auto plan = glm::plan_routed(sites, 3U, 45U, 45U, experts, hidden, width);
    check(plan.replaced == 1U && plan.replaces(3U) && !plan.replaces(4U) && !plan.replaces(5U) && !plan.replaces(45U) && !plan.replaces(6U) &&
              !plan.replaces(1000U),
          "glm routed plan: only a completely coded resident MoE layer is replaced");
    check(plan.declines.size() == 3U, "glm routed plan: one decline line per layer the pack codes but cannot replace");
    bool complete = plan.replaces(3U) && plan.layers[3].size() == std::size_t{experts} * 3U;
    for (unsigned e = 0; complete && e < experts; ++e)
        for (unsigned m = 0; m < 3U; ++m) {
            const hy::AdmittedSite* s = plan.layers[3][e * 3U + m];
            const auto parsed = s ? glm::parse_routed(s->tensor) : std::nullopt;
            complete = parsed && parsed->layer == 3U && parsed->expert == e && parsed->matrix == m;
        }
    check(complete, "glm routed plan: a replaced layer lists its sites by (expert, matrix)");
    // Every site the plan replaces is one the shared rule skips at plan time; the unreplaced layers keep theirs by plan.
    bool skipped = true;
    if (plan.replaces(3U))
        for (const hy::AdmittedSite* s : plan.layers[3]) skipped = skipped && !hy::keeps_incumbent(sites, s->tensor);
    check(skipped, "glm routed plan: a replaced matrix is not kept by keeps_incumbent");
    // The switch off: the same sites unbound replace nothing.
    for (auto& s : sites) s.bound = false;
    const auto off = glm::plan_routed(sites, 3U, 45U, 45U, experts, hidden, width);
    check(off.replaced == 0U && !off.replaces(3U), "glm routed plan: unbound routed sites replace no layer");
    // A layer outside the resident range of the run is not replaced.
    for (auto& s : sites) s.bound = true;
    check(!glm::plan_routed(sites, 3U, 3U, 45U, experts, hidden, width).replaces(3U), "glm routed plan: a layer the run does not hold");
}

// Auto-planned packs for DS41, GLM and MiniMax preserve exact overlay roles (shared-expert, drafter, routed-expert)
// so Overlay::open admits them without declining on role mismatch.
void test_auto_plan_hybrid_roles(const std::string& dir) {
    namespace ap = strix::weight::rot_lut::auto_plan;
    namespace ds = strix::ds41::hybrid_rot_lut;
    namespace glm = strix::glm::hybrid_rot_lut;
    namespace mm = strix::minimax::hybrid_rot_lut;

    const auto write_st = [&](const std::string& path, const std::vector<std::pair<std::string, const SourceMatrix*>>& tensors) {
        std::string header = "{";
        std::size_t offset = 0;
        for (const auto& [name, m] : tensors) {
            if (header.size() > 1U) header += ",";
            header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(m->rows) + "," +
                      std::to_string(m->columns) + "],\"data_offsets\":[" + std::to_string(offset) + "," +
                      std::to_string(offset + m->bf16.size()) + "]}";
            offset += m->bf16.size();
        }
        header += "}";
        while (header.size() % 8U != 0U) header += ' ';
        std::FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr, "auto plan fixture open");
        if (!f) return;
        const std::uint64_t len = header.size();
        unsigned char pre[8];
        for (unsigned i = 0; i < 8U; ++i) pre[i] = static_cast<unsigned char>((len >> (8U * i)) & 0xffU);
        bool ok = std::fwrite(pre, 1, 8, f) == 8U && std::fwrite(header.data(), 1, header.size(), f) == header.size();
        for (const auto& [name, m] : tensors)
            ok = ok && std::fwrite(m->bf16.data(), 1, m->bf16.size(), f) == m->bf16.size();
        ok = std::fclose(f) == 0 && ok;
        check(ok, "auto plan fixture write");
    };

    const SourceMatrix m = make_source(16U, 256U, 91U);
    const auto check_family = [&](const std::string& tag, const hy::Family& family, const std::vector<std::string>& tensors,
                                  ap::Mix mix, bool include_routed) {
        std::vector<std::pair<std::string, const SourceMatrix*>> items;
        for (const auto& t : tensors) items.emplace_back(t, &m);
        const std::string ckpt_path = dir + "/auto-" + tag + ".safetensors";
        write_st(ckpt_path, items);
        wei::PackCheckpoint ckpt;
        check(static_cast<bool>(wei::PackCheckpoint::open(ckpt_path, ckpt)), tag + ": open fixture");
        wei::Digest256 ckpt_digest{};
        check(static_cast<bool>(ckpt.digest(ckpt_digest)), tag + ": digest fixture");

        ap::Options opts;
        opts.mix = mix;
        const ap::Plan plan = ap::make(ckpt,
                                       ap::RoleClassifier([&](std::string_view tensor) {
                                           return ap::hybrid_classification(family.classify(tensor).role);
                                       }),
                                       opts);
        check(plan.lines.size() == tensors.size() && plan.skipped.empty(), tag + ": every tensor planned");

        std::vector<Entry> entries;
        for (const auto& line : plan.lines) {
            const hy::Role expected = family.classify(line.tensor).role;
            check(line.role == hy::role_name(expected),
                  tag + ": plan role for " + line.tensor + " is '" + line.role + "', expected '" +
                      std::string(hy::role_name(expected)) + "'");
            if (!include_routed && expected == hy::Role::routed_expert) continue;
            entries.push_back({line.tensor, line.role, line.bits, static_cast<std::size_t>(line.rows),
                               static_cast<std::size_t>(line.columns)});
        }
        const std::string pack_path = dir + "/auto-" + tag + ".rotlut-pack";
        (void)write_pack(pack_path, ckpt_digest, entries);
        hy::Request req = request_for(pack_path, ckpt_digest, hy::Tier::turbo);
        if (include_routed) {
            req.routed = (mix == ap::Mix::lut325_6);
            req.routed275 = (mix == ap::Mix::lut275_6);
            req.routed225 = (mix == ap::Mix::lut225_6);
        }
        const Opened opened = open(family, req);
        check(opened.overlay.on() && opened.overlay.sites().size() == entries.size(),
              tag + ": Overlay::open admits the auto-planned pack without role mismatch: " + opened.log);
        for (const auto& e : entries) {
            const hy::AdmittedSite* site = opened.overlay.find(e.tensor);
            check(site != nullptr && site->role == family.classify(e.tensor).role,
                  tag + ": admitted site keeps family role for " + e.tensor);
        }
    };

    // DS41 (GGUF names: head, dense, shared-expert).
    check_family("ds41-gguf", ds::kFamily,
                 {"output.weight", "blk.0.attn_q_a.weight", "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_down_shexp.weight"},
                 ap::Mix::lut6, false);
    // DS41 (released safetensors names: lm_head, attn, engram_kv, shared_experts, routed experts 275; indexer/compressor excluded).
    check_family("ds41-safetensors", ds::kRoutedFamily,
                 {"lm_head.weight", "layers.0.attn.wq_a.weight", "layers.1.engram_kv.weight",
                  "layers.0.ffn.shared_experts.w1.weight", "layers.0.ffn.experts.0.w1.weight"},
                 ap::Mix::lut275_6, true);
    check_family("ds41-safetensors-225", ds::kRoutedFamily,
                 {"lm_head.weight", "layers.0.attn.wq_a.weight", "layers.1.engram_kv.weight",
                  "layers.0.ffn.shared_experts.w1.weight", "layers.0.ffn.experts.0.w1.weight"},
                 ap::Mix::lut225_6, true);
    // Verify auto_plan leaves indexer and attn_compressor untouched (protected in BF16).
    {
        const std::vector<std::pair<std::string, const SourceMatrix*>> items{
            {"lm_head.weight", &m},
            {"layers.2.indexer.wq_b.weight", &m},
            {"blk.2.indexer.attn_q_b.weight", &m},
            {"blk.2.attn_compressor_kv.weight", &m},
            {"blk.2.attn_compressor_gate.weight", &m},
        };
        const std::string ckpt_path = dir + "/auto-ds41-protected.safetensors";
        write_st(ckpt_path, items);
        wei::PackCheckpoint ckpt;
        check(static_cast<bool>(wei::PackCheckpoint::open(ckpt_path, ckpt)), "ds41 protected: open fixture");
        ap::Options opts;
        opts.mix = ap::Mix::lut275_6;
        const ap::Plan plan = ap::make(ckpt,
                                       ap::RoleClassifier([&](std::string_view tensor) {
                                           return ap::hybrid_classification(ds::kRoutedFamily.classify(tensor).role);
                                       }),
                                       opts);
        check(plan.lines.size() == 1U && plan.lines[0].tensor == "lm_head.weight" && plan.skipped.empty(),
              "ds41 auto_plan protects indexer and attn_compressor in BF16");
    }
    // GLM (module names: head, dense, shared-expert, MTP layer-45 drafter, routed-expert 325).
    check_family("glm", glm::kFamily,
                 {"lm_head.weight", "model.language_model.layers.3.self_attn.q_proj.weight",
                  "model.language_model.layers.9.mlp.shared_experts.gate_proj.weight",
                  "model.language_model.layers.45.self_attn.q_proj.weight",
                  "model.language_model.layers.45.mlp.shared_experts.up_proj.weight",
                  "model.language_model.layers.9.mlp.experts.0.gate_proj.weight"},
                 ap::Mix::lut325_6, true);
    // MiniMax (module names: head, dense, shared-expert).
    check_family("minimax", mm::kFamily,
                 {"language_model.lm_head.weight", "language_model.model.layers.2.self_attn.o_proj.weight",
                  "language_model.model.layers.5.mlp.shared_experts.down_proj.weight"},
                 ap::Mix::lut6, false);
}

void test_head_agreement(const std::string& dir, const wei::Digest256& checkpoint) {
    namespace fs = std::filesystem;
    namespace glm = strix::glm::hybrid_rot_lut;
    const std::string path_a = (fs::path(dir) / "agree_a.rotlut-pack").string();
    const std::string path_b = (fs::path(dir) / "agree_b.rotlut-pack").string();
    const std::string path_c = (fs::path(dir) / "agree_c.rotlut-pack").string();
    (void)write_pack(path_a, checkpoint, {{"lm_head.weight", "head", 6U}});
    fs::copy_file(path_a, path_b, fs::copy_options::overwrite_existing);  // identical bytes at a different mount path
    (void)write_pack(path_c, checkpoint, {{"lm_head.weight", "head", 4U}});  // different content

    const auto open_for = [&](const std::string& path, hy::Tier tier, hy::WideRoute wide = hy::WideRoute::off) {
        hy::Request req;
        req.pack = path;
        req.checkpoint = checkpoint;
        req.tier = tier;
        req.wide = wide;
        std::ostringstream log;
        return hy::Overlay::open(glm::kFamily, req, "phase=load", log);
    };
    const hy::Overlay ov_a = open_for(path_a, hy::Tier::fast);
    const hy::Overlay ov_b = open_for(path_b, hy::Tier::fast);
    const hy::Overlay ov_c = open_for(path_c, hy::Tier::turbo);
    check(ov_a.on() && ov_b.on() && ov_c.on(), "head agreement: test packs open");
    check(ov_a.content_hex().size() == 64U && ov_a.content_hex() == ov_b.content_hex(),
          "head agreement: identical bytes at different paths share the same 64-hex content digest");
    check(ov_a.content_hex() != ov_c.content_hex(), "head agreement: different pack contents yield different digests");

    // Path-independent describe() for pair hashing vs full describe() for --print-effective-config.
    const auto res_a = hy::resolve(glm::kFamily,
        [&](const char* k) -> const char* { return std::string_view(k) == hy::kPackEnv ? path_a.c_str() : nullptr; },
        strix::profile::Name::fast, false);
    const auto res_b = hy::resolve(glm::kFamily,
        [&](const char* k) -> const char* { return std::string_view(k) == hy::kPackEnv ? path_b.c_str() : nullptr; },
        strix::profile::Name::fast, false);
    check(hy::describe(glm::kFamily, res_a, true) != hy::describe(glm::kFamily, res_b, true),
          "head agreement: default describe includes mount path");
    check(hy::describe(glm::kFamily, res_a, false) == hy::describe(glm::kFamily, res_b, false),
          "head agreement: include_path=false omits mount path");

    // Canonical post-load effective head identities.
    const std::string id_a = hy::effective_head_identity(
        true, true, ov_a.summary().tag, ov_a.content_hex(), hy::Role::head, hy::WideRoute::off, false);
    const std::string id_b = hy::effective_head_identity(
        true, true, ov_b.summary().tag, ov_b.content_hex(), hy::Role::head, hy::WideRoute::off, false);
    const std::string id_c = hy::effective_head_identity(
        true, true, ov_c.summary().tag, ov_c.content_hex(), hy::Role::head, hy::WideRoute::off, false);
    const std::string id_draft = hy::effective_head_identity(
        true, true, ov_a.summary().tag, ov_a.content_hex(), hy::Role::drafter, hy::WideRoute::off, false);
    const std::string id_f16 = hy::effective_head_identity(
        true, true, ov_a.summary().tag, ov_a.content_hex(), hy::Role::head, hy::WideRoute::f16, true);
    const std::string id_f16_degraded = hy::effective_head_identity(
        true, true, ov_a.summary().tag, ov_a.content_hex(), hy::Role::head, hy::WideRoute::f16, false);
    const std::string id_declined = hy::effective_head_identity(
        true, false, "", "", hy::Role::unknown, hy::WideRoute::off, false);
    const std::string id_none = hy::effective_head_identity(
        false, false, "", "", hy::Role::unknown, hy::WideRoute::off, false);

    check(id_a == id_b, "head agreement: identical bytes at different paths have identical effective head identity");
    check(id_a != id_c, "head agreement: different pack content produces distinct effective head identity");
    check(id_a != id_draft, "head agreement: head vs drafter role produces distinct identity");
    check(id_a != id_f16, "head agreement: resident wide=f16 differs from wide=off");
    check(id_a == id_f16_degraded, "head agreement: wide=f16 without fp16 scratch reports effective wide=off");
    check(id_declined == "declined" && id_none == "none", "head agreement: declined vs unrequested sentinel forms");

    // Simulate two-rank exchange helper.
    const auto run_pair = [](std::string_view r0, std::string_view r1) {
        const auto d0 = hy::effective_head_digest(r0);
        const auto d1 = hy::effective_head_digest(r1);
        hy::agree_head_identity("test-engine", 0U, r0, [&](std::span<const std::byte>, std::span<std::byte> in) {
            std::memcpy(in.data(), d1.bytes.data(), 32U);
        });
        hy::agree_head_identity("test-engine", 1U, r1, [&](std::span<const std::byte>, std::span<std::byte> in) {
            std::memcpy(in.data(), d0.bytes.data(), 32U);
        });
    };
    const auto refuses = [&](std::string_view r0, std::string_view r1, const std::string& label) {
        bool threw = false;
        try {
            run_pair(r0, r1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, label);
    };
    run_pair(id_none, id_none);
    run_pair(id_a, id_b);  // same bytes at different mount paths: agrees
    run_pair(id_declined, id_declined);  // both declined to incumbent: agrees
    refuses(id_a, id_declined, "head agreement: refuses when rank 1 declines locally (OOM / SP4 / shape)");
    refuses(id_declined, id_a, "head agreement: refuses when rank 0 declines locally");
    refuses(id_a, id_none, "head agreement: refuses when only one rank requests a pack");
    refuses(id_declined, id_none, "head agreement: refuses asymmetric request/decline vs unrequested");
    refuses(id_a, id_c, "head agreement: refuses different pack content");
    refuses(id_a, id_draft, "head agreement: refuses head vs drafter role mismatch");
    refuses(id_a, id_f16, "head agreement: refuses wide=off vs wide=f16 mismatch");
}

void test_planned_device_bytes(const std::string& dir, const wei::Digest256& checkpoint) {
    namespace fs = std::filesystem;
    namespace ds = strix::ds41::hybrid_rot_lut;
    const std::string path = (fs::path(dir) / "ds41_planned.rotlut-pack").string();
    (void)write_pack(path, checkpoint, {{"output.weight", "head", 6U}});

    // Probe must NOT mutate process_declines() when a pack declines (wrong checkpoint / missing file).
    strix::profile::process_declines().clear();
    {
        hy::Request bad;
        bad.pack = path;
        bad.checkpoint = digest_of("wrong checkpoint for probe");
        bad.tier = hy::Tier::fast;
        const hy::Overlay declined = hy::Overlay::probe(ds::kFamily, bad);
        check(!declined.on(), "planned device bytes: probe declines wrong checkpoint");
        check(strix::profile::process_declines().snapshot().empty(),
              "planned device bytes: probe leaves process_declines empty");
        check(hy::planned_device_bytes(declined, 64U) == 0U,
              "planned device bytes: declined overlay plans 0 device bytes");
        check(!hy::head_shape_admitted(declined, 64U, 256U),
              "planned device bytes: declined overlay does not admit head shape");
    }

    // Valid DS41 head pack: verify exact HybridDevice::device_bytes() formula (matrix + A8 codes/scales + optional FP16).
    hy::Request req;
    req.pack = path;
    req.checkpoint = checkpoint;
    req.tier = hy::Tier::fast;
    const hy::Overlay ov = hy::Overlay::probe(ds::kFamily, req);
    check(ov.on(), "planned device bytes: probe admits valid DS41 head pack");
    const hy::AdmittedSite* head = ov.head();
    check(head != nullptr && head->bound, "planned device bytes: head is bound");
    if (head != nullptr) {
        check(hy::head_shape_admitted(ov, head->rows, head->columns),
              "planned device bytes: matching (vocab, hidden) admitted");
        check(!hy::head_shape_admitted(ov, head->rows + 1U, head->columns),
              "planned device bytes: mismatched vocab refused");
        check(!hy::head_shape_admitted(ov, head->rows, head->columns + 256U),
              "planned device bytes: mismatched hidden refused");

        const std::uint64_t mat_whole = wei::rot_lut::resident_bytes(head->bits, head->columns, head->rows);
        const std::uint64_t mat_half = wei::rot_lut::resident_bytes(head->bits, head->columns, head->rows / 2U);
        const std::uint64_t a8_16 = 16ULL * (head->columns / 4U) * 4U + 16ULL * (head->columns / 256U) * 4U;
        const std::uint64_t a8_64 = 64ULL * (head->columns / 4U) * 4U + 64ULL * (head->columns / 256U) * 4U;
        check(hy::planned_device_bytes(ov, 16U) == mat_whole + a8_16,
              "planned device bytes: whole head + A8 scratch (16 rows)");
        check(hy::planned_device_bytes(ov, 64U) == mat_whole + a8_64,
              "planned device bytes: whole head + A8 scratch (64 rows)");
        check(hy::planned_device_bytes(ov, 128U) == mat_whole + a8_64,
              "planned device bytes: A8 scratch caps at kIntegerRows (64)");
        check(hy::planned_device_bytes(ov, 64U, hy::RowWindow{0U, head->rows / 2U}) == mat_half + a8_64,
              "planned device bytes: windowed head counts window rows only");
        check(hy::planned_device_bytes(ov, 64U, hy::RowWindow{head->rows, 1U}) == 0U,
              "planned device bytes: out-of-range head window returns 0");
        const hy::RowWindowMap site_half{{head->tensor, hy::RowWindow{0U, head->rows / 2U}}};
        check(hy::planned_device_bytes(ov, 64U, {}, &site_half) == mat_half + a8_64,
              "planned device bytes: per-site window overrides matrix rows");
        const hy::RowWindowMap site_bad{{head->tensor, hy::RowWindow{head->rows, 1U}}};
        check(hy::planned_device_bytes(ov, 64U, {}, &site_bad) == 0U,
              "planned device bytes: out-of-range per-site window returns 0");
        check(hy::planned_device_bytes(ov, 0U) == 0U, "planned device bytes: 0 max_rows returns 0");

        // Wide FP16 input pack included only for wide == f16 && max_rows >= kWideFromRows.
        hy::Request req_f16 = req;
        req_f16.wide = hy::WideRoute::f16;
        const hy::Overlay ov_f16 = hy::Overlay::probe(ds::kFamily, req_f16);
        check(hy::planned_device_bytes(ov_f16, 16U) == mat_whole + a8_16,
              "planned device bytes: wide=f16 below kWideFromRows omits FP16 scratch");
        check(hy::planned_device_bytes(ov_f16, 64U) == mat_whole + a8_64 + 64ULL * head->columns * 2U,
              "planned device bytes: wide=f16 at 64 rows includes FP16 scratch");
    }

    // Exact DS41 production geometry check (V=129280, K=5120, 6-bit G32 = 507,296,768 B resident matrix).
    check(wei::rot_lut::resident_bytes(6U, 5120U, 129280U) == 507296768ULL,
          "planned device bytes: DS41 6-bit whole head resident_bytes == 507,296,768 B");
}

void test_batch_linear6() {
    namespace ds = strix::ds41::hybrid_rot_lut;
    using enum hy::Role;
    static_assert(!ds::batch_family(true, hy::Tier::exact).launches(dense, dense));
    static_assert(!ds::batch_family(false, hy::Tier::fast).launches(shared_expert, shared_expert));
    static_assert(ds::batch_family(true, hy::Tier::fast).launches(shared_expert, shared_expert));
    std::vector<hy::AdmittedSite> sites{
        {"blk.1.attn_q_a.weight", dense, dense, 6, 1280, 5120, true},
        {"blk.1.attn_kv.weight", dense, dense, 6, 512, 5120, true},
        {"blk.1.attn_output_b.weight", dense, dense, 6, 5120, 5120, true},
        {"blk.1.ffn_gate_shexp.weight", shared_expert, shared_expert, 6, 2304, 5120, true},
        {"blk.1.ffn_up_shexp.weight", shared_expert, shared_expert, 6, 2304, 5120, true},
        {"blk.1.ffn_down_shexp.weight", shared_expert, shared_expert, 6, 5120, 2304, true}};
    const auto select = [&](bool split) { return ds::batch_sites(sites, 1, 2, 5120, 2304, 1280, 512, split); };
    check(select(false).size() == 5 && !select(false).contains(sites[2].tensor), "replicated sites only");
    check(select(true).size() == 2 && !select(true).contains(sites[2].tensor), "split keeps native shared K slices");
    check(ds::batch_sites(sites, 1, 2, 5120, 2305, 1280, 512, true).size() == 2, "odd split inter keeps shared incumbent");
    check(ds::batch_dense6_max_rows(nullptr) == 8U && ds::batch_dense6_max_rows("") == 8U &&
              ds::batch_dense6_max_rows("0") == 8U && ds::batch_dense6_max_rows("16") == 8U && ds::batch_dense6_max_rows("4") == 4U,
          "dense6 max_rows parser");
    check(ds::batch_dense6_admits_rows(8U, 0U) && ds::batch_dense6_admits_rows(4U, 4U) &&
              !ds::batch_dense6_admits_rows(9U, 0U) && !ds::batch_dense6_admits_rows(16U, 32U) &&
              !ds::batch_dense6_admits_rows(48U, 0U) && !ds::batch_dense6_admits_rows(2977U, 0U) &&
              !ds::batch_dense6_admits_rows(8U, 4U) && !ds::batch_dense6_admits_rows(0U, 0U),
          "dense6 row threshold policy");
    bool bad_max_rows = false;
    try {
        (void)ds::batch_dense6_max_rows("abc");
    } catch (const std::invalid_argument&) {
        bad_max_rows = true;
    }
    check(bad_max_rows, "dense6 max_rows rejects non-integer");
    sites[0].bits = 4;
    sites.back().columns = 1152;
    check(select(false).empty(), "wrong width and partial down decline whole groups");
    sites[0].bits = 6;
    sites[1].bound = false;
    sites.pop_back();
    check(select(false).empty(), "unselected kv and missing down");
}

int main() {
    test_batch_linear6();
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strix-hybrid-rot-lut-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const wei::Digest256 checkpoint = digest_of("hybrid rot-lut checkpoint");
    try {
        test_request();
        test_route();
        test_classify();
        const std::string pack6 = (dir / "six.rotlut-pack").string(), pack46 = (dir / "mixed.rotlut-pack").string();
        (void)write_pack(pack6, checkpoint, {{"lm_head.weight", "head", 6U}});
        (void)write_pack(pack46, checkpoint, {{"lm_head.weight", "head", 6U}, {"model.language_model.layers.3.self_attn.q_proj.weight", "dense", 4U}});
        test_tier(pack6, pack46, checkpoint);
        test_resolver();
        test_family({&strix::ds41::hybrid_rot_lut::kFamily, "output.weight", "blk.3.attn_q_b.weight", "blk.3.ffn_gate_shexp.weight", "",
                     "blk.3.ffn_gate_exps.weight", "blk.3.ffn_gate_inp.weight"},
                    dir.string(), checkpoint);
        test_family({&strix::glm::hybrid_rot_lut::kFamily, "lm_head.weight", "model.language_model.layers.3.self_attn.q_proj.weight",
                     "model.language_model.layers.9.mlp.shared_experts.gate_proj.weight",
                     "model.language_model.layers.45.self_attn.q_proj.weight", "model.language_model.layers.9.mlp.experts.17.down_proj.weight",
                     "model.language_model.layers.9.mlp.router.weight"},
                    dir.string(), checkpoint);
        test_family({&strix::minimax::hybrid_rot_lut::kFamily, "language_model.lm_head.weight",
                     "language_model.model.layers.2.self_attn.o_proj.weight", "language_model.model.layers.5.mlp.shared_experts.down_proj.weight",
                     "", "language_model.model.layers.5.mlp.experts.200.gate_proj.weight", "language_model.model.layers.5.mlp.router.weight"},
                    dir.string(), checkpoint);
        test_shape(dir.string(), checkpoint);
        test_decline_log(pack6, checkpoint);
        test_resident_bytes();
        test_row_windows();
        test_residency(dir.string(), checkpoint);
        test_routed(dir.string(), checkpoint);
        test_glm_routed_plan();
        test_ds41_routed(dir.string(), checkpoint);
        test_auto_plan_hybrid_roles(dir.string());
        test_head_agreement(dir.string(), checkpoint);
        test_planned_device_bytes(dir.string(), checkpoint);
    } catch (const std::exception& e) {
        ++failures;
        std::cerr << "FAIL: exception: " << e.what() << '\n';
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "hybrid rot-lut overlay: PASS\n";
    return 0;
}
