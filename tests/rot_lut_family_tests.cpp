// Host suite of the model-family rot-lut binding (strix/weight/rot_lut_family.hpp) and of the three families that bind
// it: Hy4 (src/hy4/hy4_rot_lut.hpp), ERNIE (strix/ernie/rot_lut.hpp) and Inkling 2 Mini
// (src/inkling2/inkling2_mini_multipliers.hpp).
//   contract   default off, the baseline / tier / stale-checkpoint / undeclared-tensor / wrong-source refusals by name,
//              the per-stage declines (strix-decline/v1), the receipt and the stage accounting
//   families   each naming map on its own checkpoint names, and one real pack bound through each family's request
// Packs are coded here from in-memory BF16 matrices with the pack builder's own coding hook.
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "hy4/hy4_rot_lut.hpp"
#include "inkling2/inkling2_mini_multipliers.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/weight/rot_lut_auto_plan.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace fam = strix::weight::rot_lut::family;
using strix::profile::Name;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}
template <class Call> std::string refusal_of(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}
bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }
std::size_t declines() { return strix::profile::process_declines().snapshot().size(); }

// A BF16 source matrix held in memory, as the pack tools see a checkpoint tensor.
struct SourceMatrix {
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;
    wei::PackMatrixSource source{};
    wei::Digest256 digest{};
    std::vector<float> values;
};

SourceMatrix make_source(std::size_t rows, std::size_t columns, std::uint32_t seed) {
    SourceMatrix m;
    m.rows = rows;
    m.columns = columns;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    m.bf16.resize(rows * columns * 2U);
    for (std::size_t i = 0; i < rows * columns; ++i) {
        const float v = dist(rng) * (1.0F + static_cast<float>(i % 7U));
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
    if (!status) std::fprintf(stderr, "source: %s\n", status.detail.c_str());
    check(static_cast<bool>(status), "source decode");
    return m;
}

wei::Digest256 checkpoint_identity(std::string_view seed) {
    return wei::digest_bytes(std::as_bytes(std::span(seed.data(), seed.size())));
}

struct Planned {
    std::string name, role;
    const SourceMatrix* source;
    unsigned bits;
};

// A checkpoint held in memory: its identity and its matrices by name.
struct Checkpoint {
    wei::Digest256 digest{};
    std::map<std::string, const SourceMatrix*, std::less<>> matrices;
    [[nodiscard]] fam::SourceResolver resolver() const {
        return [this](std::string_view tensor, wei::PackMatrixSource& out) {
            const auto found = matrices.find(tensor);
            if (found == matrices.end()) return wei::Status{wei::Error::malformed, "no such tensor in the checkpoint"};
            out = found->second->source;
            return wei::Status{wei::Error::ok, {}};
        };
    }
};

// Publishes a checked pack bound to `checkpoint` and registers the matrices in it.
bool write_pack(const std::string& path, Checkpoint& checkpoint, const std::vector<Planned>& items) {
    try {
        std::vector<std::string_view> names;
        for (const auto& item : items) names.push_back(item.name);
        wei::LowbitPackWriter writer(checkpoint.digest, path, names, wei::PackVersion::checked);
        for (const auto& item : items) {
            std::vector<float> w = item.source->values;
            rl::build::Recipe recipe;
            recipe.bits = item.bits;
            recipe.threads = 2U;
            auto coded = item.bits == rl::kPair225Bits
                ? rl::build::code_plain_pair_matrix<rl::build::PairFormat225>(w, item.source->rows, item.source->columns)
                : rl::build::code_matrix(w, item.source->rows, item.source->columns, {}, recipe);
            rl::build::add_matrix(writer, item.name, item.role, item.source->digest, {}, std::move(coded));
            checkpoint.matrices[item.name] = item.source;
        }
        const auto status = writer.finish();
        if (!status) std::fprintf(stderr, "pack: %s\n", status.detail.c_str());
        return static_cast<bool>(status);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "pack: %s\n", error.what());
        return false;
    }
}

fam::Request request_of(std::string_view family, std::string pack, Name tier, unsigned forms, fam::Classifier classify) {
    fam::Request request;
    request.family = family;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = forms;
    request.classify = std::move(classify);
    return request;
}

// ---- names and stage classes ------------------------------------------------------------------------------------------
void test_names() {
    check(fam::bank_of("blk.3.ffn_gate_exps.weight#17") == "blk.3.ffn_gate_exps.weight" &&
              fam::expert_of("blk.3.ffn_gate_exps.weight#17") == 17U && fam::bank_of("output.weight") == "output.weight" &&
              !fam::expert_of("output.weight") && fam::bank_of("a#b") == "a#b" && !fam::expert_of("a#") &&
              fam::bank_of("a#") == "a#",
        "BANK#EXPERT entry names");
    using wei::Role;
    check(fam::stage_of(Role::head) == fam::Stage::head && fam::stage_of(Role::attention_o) == fam::Stage::dense &&
              fam::stage_of(Role::dense_up) == fam::Stage::dense && fam::stage_of(Role::expert_down) == fam::Stage::moe &&
              !fam::stage_of(Role::norm) && !fam::stage_of(Role::embedding) && !fam::stage_of(Role::router),
        "shared tensor roles by stage class");
    check(fam::tier_refusal("fast", "t", Name::fast, false).empty() && fam::tier_refusal("fast", "t", Name::turbo, false).empty() &&
              fam::tier_refusal("turbo", "t", Name::turbo, false).empty() &&
              contains(fam::tier_refusal("fast", "t", Name::standard, false), "FAST or TURBO") &&
              contains(fam::tier_refusal("fast", "t", Name::quality, false), "FAST or TURBO") &&
              contains(fam::tier_refusal("turbo", "t", Name::fast, false), "requires a TURBO") &&
              contains(fam::tier_refusal("fast", "t", Name::turbo, true), "baseline"),
        "the tier admits the pack's first gate");
    check(fam::pack_from_environment().empty(), "STRIX_ROT_LUT_PACK is unset by default");
}

void test_family_maps() {
    using fam::Stage;
    // Hy4 (GGUF names).
    namespace hy4 = strix::hy4;
    check(hy4::rot_lut_stage("output.weight") == Stage::head && hy4::rot_lut_stage("blk.12.attn_output.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.0.ffn_down.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.7.ffn_up_shexp.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.7.ffn_routed_down.weight") == Stage::dense &&
              hy4::rot_lut_stage("blk.41.ffn_gate_exps.weight") == Stage::moe &&
              hy4::rot_lut_stage("blk.41.ffn_down_exps.weight") == Stage::moe,
        "Hy4 naming map");
    check(!hy4::rot_lut_stage("output_norm.weight") && !hy4::rot_lut_stage("blk.3.ffn_gate_inp.weight") &&
              !hy4::rot_lut_stage("blk.x.ffn_up.weight") && !hy4::rot_lut_stage("blk..ffn_up.weight") &&
              !hy4::rot_lut_stage("per_layer_token_embd.weight") && !hy4::rot_lut_stage("blk.3.attn_q_a.weight"),
        "Hy4: norms, the router, the embedding and undeclared projections have no stage");
    check(hy4::kRotLutStageForms ==
              (fam::stage_bit(Stage::head) | fam::stage_bit(Stage::dense) | fam::stage_bit(Stage::moe)),
        "Hy4 binds head, dense, and moe stage forms");
    {
        const auto parsed = hy4::parse_hy4_routed_entry("blk.17.ffn_down_exps.weight#42");
        check(parsed && parsed->layer == 17U && parsed->expert == 42U && parsed->matrix == 2U,
              "Hy4 routed entry parser decodes layer, expert, and matrix");
        check(!hy4::parse_hy4_routed_entry("blk.17.ffn_down.weight#42") &&
                  !hy4::parse_hy4_routed_entry("blk.17.ffn_gate_exps.weight"),
              "Hy4 routed entry parser rejects non-expert names");
        const auto request = hy4::rot_lut_request(strix::profile::Name::fast, "pack");
        check(request.stage_forms == hy4::kRotLutStageForms && request.family == hy4::kRotLutFamily &&
                  (request.stage_forms & fam::stage_bit(Stage::dense)) != 0U &&
                  (request.stage_forms & fam::stage_bit(Stage::moe)) != 0U,
            "Hy4 request carries head, dense, and moe forms");
        fam::Binding binding;
        check(hy4::rot_lut_route(nullptr).empty() && hy4::rot_lut_route(&binding).empty(),
            "Hy4: no pack adds nothing to an execution identity");
    }

    // Inkling 2 Mini (safetensors names).
    namespace ink = strix::inkling2;
    check(ink::mini_rot_lut_stage("model.llm.unembed.weight") == Stage::head &&
              ink::mini_rot_lut_stage("model.llm.layers.5.attn.wq_du.weight") == Stage::dense &&
              ink::mini_rot_lut_stage("model.llm.layers.5.attn.wo_ud.weight") == Stage::dense &&
              ink::mini_rot_lut_stage("model.llm.layers.19.mlp.experts.w13_weight") == Stage::moe &&
              ink::mini_rot_lut_stage("model.llm.layers.19.mlp.experts.w2_weight") == Stage::moe,
        "Inkling2 naming map");
    check(!ink::mini_rot_lut_stage("unembed.weight") && !ink::mini_rot_lut_stage("model.llm.embed.weight") &&
              !ink::mini_rot_lut_stage("model.llm.layers.5.mlp.gate.weight") &&
              !ink::mini_rot_lut_stage("model.llm.layers.5.mlp.experts.w2_weight_scale") &&
              !ink::mini_rot_lut_stage("model.llm.layers.a.attn.wq_du.weight") && !ink::mini_rot_lut_stage("model.llm.norm.weight"),
        "Inkling2: the embedding, the router, scale planes and norms have no stage");
    check(ink::kMiniRotLutStageForms == fam::stage_bit(Stage::head) && ink::kMiniRotLutStageForms != 0U,
        "Inkling2 declares the head stage form and no other");
    check(ink::mini_rot_lut_stage_forms(true) == ink::kMiniRotLutStageForms && ink::mini_rot_lut_stage_forms(false) == 0U,
        "Inkling2: the stage forms are the HIP forward's");
    check(ink::mini_rot_lut_stage(ink::kMiniRotLutHeadTensor) == Stage::head, "Inkling2: the head tensor is a head stage");
    {
        const auto policy = ink::mini_shortlist_policy();
        check(policy.default_on && policy.geometry.valid() && policy.geometry.static_rows == 98304U &&
                  policy.geometry.vocab == 200058U && policy.pressure.window != 0U,
            "Inkling2 declares its shortlist head rows");
    }

    // ERNIE (the checkpoint schema classifies every tensor).
    namespace ernie = strix::ernie;
    const auto schema = ernie::checkpoint_schema_inventory();
    std::size_t head = 0, dense = 0, moe = 0, none = 0;
    bool matrices_only = true;
    for (const auto& [name, tensor] : schema.tensors) {
        const auto stage = ernie::rot_lut_stage(schema, name);
        if (!stage) {
            ++none;
            continue;
        }
        matrices_only = matrices_only && tensor.shape.size() == 2U && !tensor.drafter && tensor.wire_dtype != "F32" &&
                        tensor.wire_dtype != "F8_E8M0";
        if (*stage == Stage::head) {
            ++head;
            matrices_only = matrices_only && tensor.module == ernie::Module::lm_head;
        } else if (*stage == Stage::dense) {
            ++dense;
        } else {
            ++moe;
            matrices_only = matrices_only && tensor.module == ernie::Module::routed_expert;
        }
    }
    check(head == 1U && dense != 0U && moe != 0U && none != 0U && matrices_only,
        "ERNIE naming map: one head, dense and routed matrices only, no scale plane");
    check(moe % (3U * ernie::kExpertCount) == 0U, "ERNIE: three projections per routed expert");
    check(!ernie::rot_lut_stage(schema, "no.such.tensor"), "ERNIE: an unknown name has no stage");
    static_assert(ernie::kRotLutStageForms == fam::stage_bit(fam::Stage::head));
    const auto request = ernie::rot_lut_request(strix::profile::Name::turbo, "unused.pack");
    check(request.family == "ernie" && request.stage_forms == fam::stage_bit(fam::Stage::head) &&
              (request.stage_forms & (fam::stage_bit(fam::Stage::dense) | fam::stage_bit(fam::Stage::moe))) == 0U,
        "ERNIE binds the head stage form; dense and routed matrices stay declined");
    check(request.classify("lm_head.weight") == fam::Stage::head && !request.classify("no.such.tensor"),
        "ERNIE: the request classifies the vocabulary matrix as the head");
}

// ---- the contract -------------------------------------------------------------------------------------------------------
void test_contract(const std::string& dir) {
    const auto head = make_source(24U, 256U, 21U), dense = make_source(16U, 512U, 22U), expert0 = make_source(8U, 256U, 23U),
               expert1 = make_source(8U, 256U, 24U), other = make_source(16U, 512U, 25U);
    Checkpoint checkpoint;
    checkpoint.digest = checkpoint_identity("family-contract");
    const auto classify = [](std::string_view tensor) -> std::optional<fam::Stage> {
        if (tensor == "output.weight") return fam::Stage::head;
        if (tensor == "blk.0.ffn_up.weight") return fam::Stage::dense;
        if (tensor == "blk.0.ffn_gate_exps.weight") return fam::Stage::moe;
        return std::nullopt;
    };
    const auto lut6 = dir + "/lut6.pack", mixed = dir + "/mixed.pack", stray = dir + "/stray.pack", misfiled = dir + "/misfiled.pack";
    check(write_pack(lut6, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.0.ffn_up.weight", "dense", &dense, 6U},
              {"blk.0.ffn_gate_exps.weight#0", "moe", &expert0, 6U}, {"blk.0.ffn_gate_exps.weight#1", "moe", &expert1, 6U}}),
        "write the 6-bit pack");
    check(write_pack(mixed, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.0.ffn_up.weight", "dense", &dense, 4U}}),
        "write the mixed pack");
    std::ostringstream log;

    {
        const auto path = dir + "/lut225.pack";
        const std::string tensor = "blk.0.ffn_gate_exps.weight#0";
        check(write_pack(path, checkpoint, {{tensor, "moe", &expert0, rl::kPair225Bits}}), "write the 225 pack");
        const auto bound = fam::bind_pack(request_of("pair-family", path, Name::turbo, fam::stage_bit(fam::Stage::moe), classify),
                                          checkpoint.digest, checkpoint.resolver(), log);
        check(bound.matrices.size() == 1U && bound.matrices.front().bits == rl::kPair225Bits &&
                  bound.matrices.front().tensor_name() == tensor &&
                  bound.matrices.front().tiles225.tiles.size() == rl::pair_payload_bytes(rl::kPair225Bits, expert0.rows, expert0.columns),
            "225 binds the routed tensor and its 225 tile payload");
    }

    // Off: nothing is opened, nothing is recorded.
    {
        const auto before = declines();
        const auto off = fam::bind_pack(request_of("test-family", {}, Name::turbo, 0U, classify), checkpoint.digest,
            checkpoint.resolver(), log);
        check(!off.enabled() && off.matrices.empty() && !off.consumes(fam::Stage::head) && log.str().empty() &&
                  declines() == before && off.receipt("test-family") == "strix-rot-lut-pack/v1 family=test-family effective=off",
            "no pack: off, nothing read, nothing recorded");
        check(!fam::bind_pack(request_of("test-family", {}, Name::turbo, 0U, classify), "/no/such/checkpoint", log).enabled(),
            "no pack: the checkpoint is not even opened");
    }
    // Tier and baseline refusals.
    {
        const auto exact = refusal_of([&] {
            static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::standard, 0U, classify), checkpoint.digest,
                checkpoint.resolver(), log));
        });
        check(contains(exact, "STRIX_ROT_LUT_PACK") && contains(exact, "rot-lut6-g32-v1@") && contains(exact, "FAST or TURBO"),
            "EXACT refuses a pack with its identity");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::quality, 0U, classify), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "FAST or TURBO"),
            "quality refuses a pack");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", mixed, Name::fast, 0U, classify), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "requires a TURBO"),
            "a pack with a 4-bit entry needs TURBO");
        auto baseline = request_of("test-family", lut6, Name::turbo, 0U, classify);
        baseline.baseline = true;
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(baseline, checkpoint.digest, checkpoint.resolver(), log));
              }), "baseline"),
            "a baseline run refuses a pack");
        check(log.str().empty(), "a refusal records no decline");
    }
    // Stale checkpoint, pinned identity, missing naming map.
    {
        check(!refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify),
                      checkpoint_identity("another checkpoint"), checkpoint.resolver(), log));
              }).empty(),
            "a pack coded from another checkpoint is refused");
        check(!refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", dir + "/absent.pack", Name::fast, 0U, classify),
                      checkpoint.digest, checkpoint.resolver(), log));
              }).empty(),
            "a missing pack is refused");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, {}), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "naming map"),
            "a family without a naming map is refused");
        auto pinned = request_of("test-family", lut6, Name::fast, 0U, classify);
        const auto wrong = checkpoint_identity("not this pack");
        pinned.pinned = &wrong;
        check(!refusal_of([&] { static_cast<void>(fam::bind_pack(pinned, checkpoint.digest, checkpoint.resolver(), log)); }).empty(),
            "a pinned identity refuses another pack");
    }
    // Bound, no stage form: every stage class is declined by name and nothing is consumed.
    {
        const auto before = declines();
        std::ostringstream out;
        const auto bound = fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), checkpoint.digest,
            checkpoint.resolver(), out);
        check(bound.enabled() && bound.matrices.size() == 4U && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 2U &&
                  bound.summary.identity == rl::kLut6Identity && bound.summary.first_gate == "fast",
            "a FAST run binds every entry of a 6-bit pack");
        check(!bound.consumes(fam::Stage::head) && !bound.consumes(fam::Stage::dense) && !bound.consumes(fam::Stage::moe),
            "without a stage form nothing is consumed");
        check(declines() == before + 3U && contains(out.str(), "strix-decline/v1 lever=STRIX_ROT_LUT_PACK:head") &&
                  contains(out.str(), "lever=STRIX_ROT_LUT_PACK:dense") && contains(out.str(), "lever=STRIX_ROT_LUT_PACK:moe") &&
                  contains(out.str(), "origin=backend") && contains(out.str(), "test-family has no rot-lut moe stage form bound (2 pack"),
            "each bound stage class without a form is declined in the strix-decline/v1 form");
        const auto receipt = bound.receipt("test-family");
        check(contains(receipt, "effective=bound identity=rot-lut6-g32-v1@") && contains(receipt, "head=1:declined") &&
                  contains(receipt, "moe=2:declined"),
            "the receipt names the identity and each stage class");
        // The matrices are the pack's, verified against their sources.
        const auto* h = bound.find("output.weight");
        const auto* e1 = bound.find_expert("blk.0.ffn_gate_exps.weight", 1U);
        check(h != nullptr && h->stage == fam::Stage::head && h->matrix.rows == 24U && h->matrix.columns == 256U && h->matrix.bits == 6U &&
                  h->matrix.source.bytes == head.digest.bytes && !h->expert,
            "the head matrix binds against its checkpoint source");
        check(e1 != nullptr && e1->stage == fam::Stage::moe && e1->expert == 1U && e1->bank == "blk.0.ffn_gate_exps.weight" &&
                  e1->matrix.source.bytes == expert1.digest.bytes && bound.find_expert("blk.0.ffn_gate_exps.weight", 2U) == nullptr &&
                  bound.find("no.such") == nullptr,
            "expert entries bind by bank and index");
    }
    // Stage forms: a declared class is consumed, the others still decline.
    {
        const auto before = declines();
        std::ostringstream out;
        const auto bound = fam::bind_pack(request_of("forms-family", lut6, Name::turbo, fam::stage_bit(fam::Stage::head), classify),
            checkpoint.digest, checkpoint.resolver(), out);
        check(bound.consumes(fam::Stage::head) && !bound.consumes(fam::Stage::dense) && declines() == before + 2U &&
                  !contains(out.str(), "STRIX_ROT_LUT_PACK:head") && contains(bound.receipt("forms-family"), "head=1:consumed"),
            "a family with a head form consumes the head and declines the rest");
        const auto all = fam::bind_pack(request_of("all-forms", mixed, Name::turbo,
                fam::stage_bit(fam::Stage::head) | fam::stage_bit(fam::Stage::dense) | fam::stage_bit(fam::Stage::moe), classify),
            checkpoint.digest, checkpoint.resolver(), out);
        check(all.consumes(fam::Stage::head) && all.consumes(fam::Stage::dense) && !all.consumes(fam::Stage::moe) &&
                  all.summary.identity == rl::kMixedIdentity && contains(all.receipt("all-forms"), "moe=0"),
            "TURBO binds a mixed pack; a class the pack does not cover is not consumed and not declined");
    }
    // An entry the family does not declare, an expert entry of a dense tensor, a source that is not the entry's.
    {
        Checkpoint with_stray = checkpoint;
        check(write_pack(stray, with_stray, {{"output.weight", "head", &head, 6U}, {"blk.0.attn_q_a.weight", "dense", &other, 6U}}),
            "write a pack with an undeclared tensor");
        const auto undeclared = refusal_of([&] {
            static_cast<void>(fam::bind_pack(request_of("test-family", stray, Name::fast, 0U, classify), with_stray.digest,
                with_stray.resolver(), log));
        });
        check(contains(undeclared, "declares no matrix stage for tensor blk.0.attn_q_a.weight"), "an undeclared tensor is refused by name");
        Checkpoint with_misfiled = checkpoint;
        check(write_pack(misfiled, with_misfiled, {{"blk.0.ffn_up.weight#3", "dense", &expert0, 6U}}), "write a misfiled expert entry");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", misfiled, Name::fast, 0U, classify),
                      with_misfiled.digest, with_misfiled.resolver(), log));
              }), "not a routed bank"),
            "an expert entry of a tensor that is not a bank is refused");
        Checkpoint swapped = checkpoint;
        swapped.matrices["blk.0.ffn_up.weight"] = &other;  // same shape, other bytes
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), swapped.digest,
                      swapped.resolver(), log));
              }), "blk.0.ffn_up.weight"),
            "an entry whose checkpoint source differs is refused by name");
        Checkpoint missing = checkpoint;
        missing.matrices.erase("output.weight");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test-family", lut6, Name::fast, 0U, classify), missing.digest,
                      missing.resolver(), log));
              }), "output.weight"),
            "an entry the checkpoint does not hold is refused by name");
    }
}

// ---- one real pack through each family's request ------------------------------------------------------------------------
void test_families(const std::string& dir) {
    const auto head = make_source(24U, 256U, 31U), dense = make_source(16U, 512U, 32U), bank = make_source(8U, 256U, 33U);

    // Hy4.
    {
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("hy4");
        const auto path = dir + "/hy4.pack";
        check(write_pack(path, checkpoint, {{"output.weight", "head", &head, 6U}, {"blk.4.ffn_down.weight", "dense", &dense, 6U},
                  {"blk.4.ffn_up_exps.weight#9", "moe", &bank, 6U}}),
            "write the Hy4 pack");
        std::ostringstream out;
        const auto bound = fam::bind_pack(strix::hy4::rot_lut_request(Name::fast, path), checkpoint.digest, checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find_expert("blk.4.ffn_up_exps.weight", 9U) != nullptr,
            "Hy4 binds head, dense and expert entries");
        check(bound.consumes(fam::Stage::head) && bound.consumes(fam::Stage::dense) && bound.consumes(fam::Stage::moe) &&
                  !contains(out.str(), "hy4-flash has no rot-lut"),
            "Hy4 consumes head, dense, and routed classes without declines");
        check(contains(bound.receipt(strix::hy4::kRotLutFamily), "head=1:consumed") &&
                  contains(bound.receipt(strix::hy4::kRotLutFamily), "dense=1:consumed") &&
                  contains(bound.receipt(strix::hy4::kRotLutFamily), "moe=1:consumed"),
            "Hy4 receipt states all consumed classes");
        check(strix::hy4::rot_lut_route(&bound) == "|rot-lut-head+dense+moe=" + bound.summary.tag,
            "Hy4: all consumed stages are part of the execution identity");
        {
            // A pack covering only dense: consumed and recorded in execution identity.
            const auto dense_path = dir + "/hy4-dense.pack";
            check(write_pack(dense_path, checkpoint, {{"blk.4.ffn_down.weight", "dense", &dense, 6U}}), "write the Hy4 dense pack");
            std::ostringstream quiet;
            const auto dense_only = fam::bind_pack(strix::hy4::rot_lut_request(Name::fast, dense_path), checkpoint.digest,
                checkpoint.resolver(), quiet);
            check(dense_only.enabled() && !dense_only.consumes(fam::Stage::head) && dense_only.consumes(fam::Stage::dense) &&
                      strix::hy4::rot_lut_route(&dense_only) == "|rot-lut-dense=" + dense_only.summary.tag,
                "Hy4: a dense-only pack is consumed and reflected in route identity");
        }
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(strix::hy4::rot_lut_request(Name::standard, path), checkpoint.digest,
                      checkpoint.resolver(), out));
              }), "FAST or TURBO"),
            "Hy4: EXACT refuses the pack");
        // The launch hook: off without the switch; off spellings bind nothing on any part count.
        const std::vector<std::filesystem::path> one{"model.gguf"}, two{"a.gguf", "b.gguf"};
        check(!strix::hy4::bind_rot_lut_pack(one, Name::fast, out).enabled(), "Hy4 launch hook: off by default");
        check(strix::hy4::forward_rot_lut_pack(one, Name::fast, out) == nullptr,
            "Hy4 forward hook: no binding object without the switch (the incumbent forward)");
        for (const char* off : {"0", "off", "OFF", "false", "no", "none"})
            check(!strix::hy4::bind_rot_lut_pack(two, Name::fast, out, off).enabled() &&
                      !strix::hy4::bind_rot_lut_pack(one, Name::fast, out, off).enabled(),
                "Hy4 launch hook: an off spelling binds nothing");
        std::ostringstream quiet;
        check(!strix::hy4::bind_rot_lut_pack(two, Name::standard, quiet, "auto").enabled() && quiet.str().empty(),
            "Hy4 launch hook: auto on a split checkpoint is silent on a tier discovery does not look at");
    }
    // ERNIE: real schema names.
    {
        namespace ernie = strix::ernie;
        const auto schema = ernie::checkpoint_schema_inventory();
        std::string head_name, dense_name, expert_name;
        for (const auto& [name, tensor] : schema.tensors) {
            const auto stage = ernie::rot_lut_stage(schema, name);
            if (!stage) continue;
            if (*stage == fam::Stage::head && head_name.empty()) head_name = name;
            if (*stage == fam::Stage::dense && dense_name.empty()) dense_name = name;
            if (*stage == fam::Stage::moe && expert_name.empty()) expert_name = name;
        }
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("ernie");
        const auto path = dir + "/ernie.pack";
        const std::vector<Planned> ernie_items{
            {head_name, "head", &head, 6U},
            {dense_name, "dense", &dense, 6U},
            {expert_name, "moe", &bank, 6U},
        };
        check(!head_name.empty() && !dense_name.empty() && !expert_name.empty() &&
                  write_pack(path, checkpoint, ernie_items),
            "write the ERNIE pack");
        std::ostringstream out;
        const auto bound = fam::bind_pack(ernie::rot_lut_request(Name::turbo, path), checkpoint.digest, checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find(expert_name) != nullptr && !bound.find(expert_name)->expert && contains(out.str(), "ernie has no rot-lut"),
            "ERNIE binds head, dense and per-expert tensors and declines its stages by name");
        check(!ernie::bind_rot_lut_pack("/no/such/checkpoint", Name::fast, out).enabled(), "ERNIE launch hook: off by default");
    }
    // Inkling 2 Mini.
    {
        namespace ink = strix::inkling2;
        using fam::Stage;
        Checkpoint checkpoint;
        checkpoint.digest = checkpoint_identity("inkling2");
        const auto path = dir + "/inkling2.pack";
        check(write_pack(path, checkpoint, {{"model.llm.unembed.weight", "head", &head, 6U},
                  {"model.llm.layers.2.attn.wo_ud.weight", "dense", &dense, 6U},
                  {"model.llm.layers.2.mlp.experts.w2_weight#5", "moe", &bank, 6U}}),
            "write the Inkling2 pack");
        // HIP: the head is consumed by the forward; the dense and expert entries are bound and declined by name.
        std::ostringstream out;
        const auto bound = fam::bind_pack(ink::mini_rot_lut_request(Name::fast, path, true), checkpoint.digest,
                                          checkpoint.resolver(), out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U && bound.bound[2] == 1U &&
                  bound.find_expert("model.llm.layers.2.mlp.experts.w2_weight", 5U) != nullptr,
            "Inkling2 binds head, dense and expert entries");
        check(bound.consumes(Stage::head) && !bound.consumes(Stage::dense) && !bound.consumes(Stage::moe),
            "Inkling2 (HIP): the forward consumes the head and no other stage");
        check(bound.find(std::string(ink::kMiniRotLutHeadTensor)) != nullptr, "Inkling2: the head entry is found by its tensor");
        check(contains(out.str(), "inkling2-mini has no rot-lut dense") && contains(out.str(), "inkling2-mini has no rot-lut moe") &&
                  !contains(out.str(), "inkling2-mini has no rot-lut head"),
            "Inkling2 (HIP) declines the dense and expert stages by name, never the head");
        check(contains(bound.receipt(ink::kMiniMultiplierFamily), "family=inkling2-mini effective=bound"), "Inkling2 receipt");
        // Another backend: no stage form, every stage declined.
        std::ostringstream other;
        const auto unbound = fam::bind_pack(ink::mini_rot_lut_request(Name::fast, path, false), checkpoint.digest,
                                            checkpoint.resolver(), other);
        check(unbound.enabled() && !unbound.consumes(Stage::head) && !unbound.consumes(Stage::dense) &&
                  !unbound.consumes(Stage::moe) && contains(other.str(), "inkling2-mini has no rot-lut head"),
            "Inkling2 (other backend) declines every stage by name");
        check(!ink::mini_bind_rot_lut_pack("/no/such/checkpoint", Name::fast, out, true, {}).enabled(),
            "Inkling2 launch hook: off by default");
    }
}

// ---- sibling discovery and the one-command plan -----------------------------------------------------------------------
// A two-dimensional BF16 safetensors file of `tensors` (name, source) at `path`.
void write_safetensors(const std::string& path, const std::vector<std::pair<std::string, const SourceMatrix*>>& tensors) {
    std::string header = "{";
    std::size_t offset = 0;
    for (const auto& [name, matrix] : tensors) {
        if (header.size() > 1U) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(matrix->rows) + "," +
                  std::to_string(matrix->columns) + "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + matrix->bf16.size()) + "]}";
        offset += matrix->bf16.size();
    }
    header += "}";
    while (header.size() % 8U != 0U) header += ' ';
    std::FILE* file = std::fopen(path.c_str(), "wb");
    check(file != nullptr, "open the safetensors fixture");
    if (!file) return;
    std::uint64_t length = header.size();
    unsigned char prefix[8];
    for (unsigned i = 0; i < 8U; ++i) prefix[i] = static_cast<unsigned char>((length >> (8U * i)) & 0xffU);
    bool ok = std::fwrite(prefix, 1, 8, file) == 8U && std::fwrite(header.data(), 1, header.size(), file) == header.size();
    for (const auto& [name, matrix] : tensors)
        ok = ok && std::fwrite(matrix->bf16.data(), 1, matrix->bf16.size(), file) == matrix->bf16.size();
    ok = std::fclose(file) == 0 && ok;
    check(ok, "write the safetensors fixture");
}

void touch(const std::filesystem::path& path, std::string_view bytes = "not a pack") {
    std::FILE* file = std::fopen(path.string().c_str(), "wb");
    if (!file) return;
    static_cast<void>(std::fwrite(bytes.data(), 1, bytes.size(), file));
    static_cast<void>(std::fclose(file));
}

// A minimal GGUF v3 file with BF16 tensors (GGUF dimensions: innermost K first).
struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> dims;  // GGUF order: [cols, rows] or [cols, rows, experts]
};
void write_gguf_bf16(const std::string& path, const std::vector<GgufTensor>& tensors) {
    std::vector<std::uint8_t> buf;
    const auto put_u32 = [&](std::uint32_t v) {
        for (unsigned i = 0; i < 4U; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8U * i)) & 0xffU));
    };
    const auto put_u64 = [&](std::uint64_t v) {
        for (unsigned i = 0; i < 8U; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8U * i)) & 0xffU));
    };
    const auto put_str = [&](std::string_view s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3U);
    put_u64(tensors.size());
    put_u64(0U);  // metadata kv count
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> byte_sizes;
    for (const auto& t : tensors) {
        put_str(t.name);
        put_u32(static_cast<std::uint32_t>(t.dims.size()));
        std::uint64_t elems = 1U;
        for (const auto d : t.dims) {
            put_u64(d);
            elems *= d;
        }
        put_u32(30U);  // GGML_TYPE_BF16
        put_u64(offset);
        const std::uint64_t bytes = elems * 2U;
        byte_sizes.push_back(bytes);
        offset += (bytes + 31U) / 32U * 32U;
    }
    while (buf.size() % 32U != 0U) buf.push_back(0U);
    for (const auto bytes : byte_sizes) {
        const std::size_t padded = static_cast<std::size_t>((bytes + 31U) / 32U * 32U);
        buf.resize(buf.size() + padded, 0U);
    }
    std::FILE* file = std::fopen(path.c_str(), "wb");
    check(file != nullptr, "open the GGUF fixture");
    if (!file) return;
    const bool ok = std::fwrite(buf.data(), 1, buf.size(), file) == buf.size() && std::fclose(file) == 0;
    check(ok, "write the GGUF fixture");
}

void test_switch_words() {
    for (const char* off : {"0", "off", "OFF", "false", "no", "None"}) check(fam::pack_switch_off(off), "off spellings");
    check(!fam::pack_switch_off("") && !fam::pack_switch_off("auto") && !fam::pack_switch_off("/m/off.pack") &&
              !fam::pack_switch_off("offf"),
        "a path or auto is not an off spelling");
    check(fam::pack_switch_auto("auto") && !fam::pack_switch_auto("") && !fam::pack_switch_auto("off"), "auto spelling");
    // The process environment of this test leaves the switch unset: a family that asks for discovery reads auto.
    check(fam::pack_request_from_environment() == fam::kAutoPack, "unset switch: discovery request is auto");
}

void test_sibling_candidates(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    const auto dir = root / "candidates";
    fs::create_directories(dir / "ckpt");
    touch(dir / "model.safetensors");
    touch(dir / "model.rotlut46.pack");
    touch(dir / "model.rotlut-pack");
    touch(dir / "model.safetensors.rotlut-pack");
    touch(dir / "a-neighbour.rotlut-pack");
    touch(dir / "unrelated.pack");
    fs::create_directories(dir / "dir.rotlut-pack");  // not a regular file
    const auto found = fam::sibling_pack_candidates((dir / "model.safetensors").string());
    const std::vector<std::string> expected{(dir / "model.rotlut-pack").string(), (dir / "model.rotlut46.pack").string(),
        (dir / "model.safetensors.rotlut-pack").string(), (dir / "a-neighbour.rotlut-pack").string()};
    check(found == expected, "candidates of a checkpoint file: stem, stem 4+6, file name, then neighbours by name");
    // A checkpoint directory (and its index JSON) looks beside the directory and inside it.
    touch(dir / "ckpt.rotlut-pack");
    touch(dir / "ckpt" / "ckpt.rotlut-pack");
    touch(dir / "ckpt" / "model.safetensors.index.json", "{}");
    const auto by_dir = fam::sibling_pack_candidates((dir / "ckpt").string());
    check(!by_dir.empty() && by_dir.front() == (dir / "ckpt.rotlut-pack").string() &&
              std::ranges::find(by_dir, (dir / "ckpt" / "ckpt.rotlut-pack").string()) != by_dir.end(),
        "candidates of a checkpoint directory");
    check(fam::sibling_pack_candidates((dir / "ckpt" / "model.safetensors.index.json").string()) == by_dir,
        "an index JSON stands for its directory");
    check(fam::sibling_pack_candidates("").empty() && fam::sibling_pack_candidates((root / "absent" / "m.gguf").string()).empty(),
        "no checkpoint path, or an absent directory: no candidate");
}

void test_discovery(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    namespace ap = strix::weight::rot_lut::auto_plan;
    const auto dir = root / "discovery";
    fs::create_directories(dir);
    const auto head = make_source(16U, 256U, 41U), dense = make_source(16U, 256U, 42U), expert = make_source(8U, 256U, 43U);
    const auto checkpoint_path = (dir / "tiny.safetensors").string();
    write_safetensors(checkpoint_path, {{"lm_head.weight", &head}, {"model.layers.0.mlp.experts.0.up_proj.weight", &expert},
                                           {"model.layers.0.self_attn.q_proj.weight", &dense}});
    wei::PackCheckpoint opened;
    check(static_cast<bool>(wei::PackCheckpoint::open(checkpoint_path, opened)), "open the safetensors fixture");
    Checkpoint checkpoint;
    check(static_cast<bool>(opened.digest(checkpoint.digest)), "hash the safetensors fixture");

    // The one-command plan of the fixture (generic naming map), 4+6 and 6.
    check(ap::parse_mix("s2") == ap::Mix::s2 && ap::parse_mix("s2+6") == ap::Mix::s2 &&
              ap::mix_name(ap::Mix::s2) == "s2", "S2 aliases");
    for (unsigned layers : {4U, 8U, 9U, 40U}) {
        for (unsigned i = 0; i < layers; ++i) {
            const auto prefix = "layers." + std::to_string(i) + ".ffn.experts.0.";
            const unsigned gate = i < 2U || i + 6U >= layers ? 325U : 275U;
            check(ap::bits_of(ap::Mix::s2, fam::Stage::moe, prefix + "w1.weight", layers) == gate &&
                      ap::bits_of(ap::Mix::s2, fam::Stage::moe, prefix + "w3.weight", layers) == gate &&
                      ap::bits_of(ap::Mix::s2, fam::Stage::moe, prefix + "w2.weight", layers) == 325U &&
                      ap::bits_of(ap::Mix::s2, fam::Stage::dense) == 6U &&
                      ap::bits_of(ap::Mix::s2, fam::Stage::head) == 6U, "S2 boundary and projection widths");
        }
    }
    const auto plan46 = ap::make(opened, [](std::string_view t) { return ap::generic_stage(t); });
    check(plan46.lines.size() == 3U && plan46.lines[0].tensor == "lm_head.weight" && plan46.lines[0].bits == 6U &&
              plan46.lines[1].tensor == "model.layers.0.self_attn.q_proj.weight" && plan46.lines[1].bits == 6U &&
              plan46.lines[2].role == "expert" && plan46.lines[2].bits == 4U && plan46.skipped.empty() &&
              plan46.weights == 16U * 256U * 2U + 8U * 256U && plan46.payload_bytes != 0U,
        "auto plan 4+6: head and dense 6-bit, routed 4-bit, head first");
    ap::Options all6;
    all6.mix = ap::Mix::lut6;
    const auto plan6 = ap::make(opened, [](std::string_view t) { return ap::generic_stage(t); }, all6);
    check(plan6.lines.size() == 3U && std::ranges::all_of(plan6.lines, [](const ap::Line& l) { return l.bits == 6U; }) &&
              plan6.payload_bytes > plan46.payload_bytes,
        "auto plan 6: every matrix 6-bit");
    ap::Options pair6;
    pair6.mix = ap::Mix::lut325_6;
    const auto plan3256 = ap::make(opened, [](std::string_view t) { return ap::generic_stage(t); }, pair6);
    check(plan3256.lines.size() == 3U && plan3256.lines[0].bits == 6U && plan3256.lines[1].bits == 6U &&
              plan3256.lines[2].bits == rl::kPairBits && plan3256.payload_bytes < plan46.payload_bytes,
        "auto plan 325+6: routed matrices use rot-lut325");
    ap::Options pair275;
    pair275.mix = ap::Mix::lut275_6;
    const auto plan2756 = ap::make(opened, [](std::string_view t) { return ap::generic_stage(t); }, pair275);
    check(plan2756.lines.size() == 3U && plan2756.lines[0].bits == 6U && plan2756.lines[1].bits == 6U &&
              plan2756.lines[2].bits == rl::kPair275Bits && plan2756.skipped.empty() && plan2756.weights == plan3256.weights &&
              plan2756.payload_bytes < plan3256.payload_bytes &&
              (plan3256.payload_bytes - plan2756.payload_bytes) * 26U == (rl::pair_payload_bytes(rl::kPairBits, 8U, 256U)) * 4U,
        "auto plan 275+6: routed matrices use rot-lut275, 22 bytes per group against 26");
    check(ap::text(plan2756).find(" 275 expert\n") != std::string::npos, "auto plan 275+6 text carries the width word 275");
    check(ap::text(plan46).find("lm_head.weight 6 head\n") != std::string::npos, "auto plan text is the --plan form");
    check(ap::parse_mix("4+6") == ap::Mix::lut4_6 && ap::parse_mix("325+6") == ap::Mix::lut325_6 &&
              ap::parse_mix("6") == ap::Mix::lut6 && ap::parse_mix("4") == ap::Mix::lut4 && !ap::parse_mix("5") &&
              ap::mix_name(ap::Mix::lut4_6) == "4+6" && ap::mix_name(ap::Mix::lut325_6) == "325+6" &&
              ap::parse_mix("275+6") == ap::Mix::lut275_6 && ap::parse_mix("6+275") == ap::Mix::lut275_6 &&
              ap::mix_name(ap::Mix::lut275_6) == "275+6" && !ap::parse_mix("275") &&
              ap::bits_of(ap::Mix::lut275_6, fam::Stage::moe) == rl::kPair275Bits && ap::bits_of(ap::Mix::lut275_6, fam::Stage::dense) == 6U &&
              ap::bits_of(ap::Mix::lut275_6, fam::Stage::head) == 6U &&
              ap::parse_mix("225+6") == ap::Mix::lut225_6 && ap::parse_mix("6+225") == ap::Mix::lut225_6 &&
              ap::mix_name(ap::Mix::lut225_6) == "225+6" && !ap::parse_mix("225") &&
              ap::bits_of(ap::Mix::lut225_6, fam::Stage::moe) == rl::kPair225Bits && ap::bits_of(ap::Mix::lut225_6, fam::Stage::dense) == 6U &&
              ap::bits_of(ap::Mix::lut225_6, fam::Stage::head) == 6U,
        "mix words");
    check(ap::generic_stage("blk.3.ffn_up_exps.weight") == fam::Stage::moe && ap::generic_stage("output.weight") == fam::Stage::head &&
              ap::generic_stage("blk.3.attn_q.weight") == fam::Stage::dense && !ap::generic_stage("blk.3.attn_norm.weight") &&
              !ap::generic_stage("token_embd.weight") && !ap::generic_stage("blk.3.ffn_gate_inp.weight") &&
              !ap::generic_stage("model.layers.0.mlp.gate.bias"),
        "generic naming map");
    check(ap::dflash_layer("layers.3.mlp.down_proj.weight") == 3U && !ap::dflash_layer("layers.x.mlp.down_proj.weight") &&
              !ap::dflash_layer("layers.3.mlp.router.weight") && ap::dflash_stage("fc.weight") == fam::Stage::dense &&
              !ap::dflash_stage("candidate_selector.weight"),
        "drafter naming map");
    check(ap::default_output(checkpoint_path) == (dir / "tiny.rotlut-pack").string(), "default output is the sibling name");

    // Rank-3 GGUF expert bank: payload_bytes counts every expert for G32 and pair widths (325, 275).
    {
        const std::uint64_t experts = 4U, rows = 16U, cols = 256U;
        const auto gguf_path = (dir / "bank.gguf").string();
        write_gguf_bf16(gguf_path, {{"output.weight", {cols, rows}}, {"blk.0.ffn_gate_exps.weight", {cols, rows, experts}}});
        wei::PackCheckpoint gguf_ckpt;
        check(static_cast<bool>(wei::PackCheckpoint::open(gguf_path, gguf_ckpt)), "open the rank-3 GGUF fixture");
        std::uint64_t head6_bytes = 0, expert4_bytes = 0;
        check(static_cast<bool>(wei::rot_lut_payload_bytes(rl::storage_of(6U), rows, cols, head6_bytes)), "head 6-bit bytes");
        check(static_cast<bool>(wei::rot_lut_payload_bytes(rl::storage_of(4U), rows, cols, expert4_bytes)), "expert 4-bit bytes");
        const auto p46 = ap::make(gguf_ckpt, [](std::string_view t) { return ap::generic_stage(t); });
        check(p46.lines.size() == 1U + experts && p46.payload_bytes == head6_bytes + experts * expert4_bytes,
              "rank-3 bank 4+6: payload_bytes sums every expert");
        ap::Options o325;
        o325.mix = ap::Mix::lut325_6;
        const auto p325 = ap::make(gguf_ckpt, [](std::string_view t) { return ap::generic_stage(t); }, o325);
        const std::uint64_t expert325_bytes = rl::pair_payload_bytes(rl::kPairBits, rows, cols);
        check(p325.lines.size() == 1U + experts && expert325_bytes != 0U &&
                  p325.payload_bytes == head6_bytes + experts * expert325_bytes,
              "rank-3 bank 325+6: payload_bytes sums every expert (not expert 0 only)");
        ap::Options o275;
        o275.mix = ap::Mix::lut275_6;
        const auto p275 = ap::make(gguf_ckpt, [](std::string_view t) { return ap::generic_stage(t); }, o275);
        const std::uint64_t expert275_bytes = rl::pair_payload_bytes(rl::kPair275Bits, rows, cols);
        check(p275.lines.size() == 1U + experts && expert275_bytes != 0U &&
                  p275.payload_bytes == head6_bytes + experts * expert275_bytes,
              "rank-3 bank 275+6: payload_bytes sums every expert (not expert 0 only)");
        ap::Options o225;
        o225.mix = ap::Mix::lut225_6;
        const auto p225 = ap::make(gguf_ckpt, [](std::string_view t) { return ap::generic_stage(t); }, o225);
        const std::uint64_t expert225_bytes = rl::pair_payload_bytes(rl::kPair225Bits, rows, cols);
        check(p225.lines.size() == 1U + experts && expert225_bytes != 0U &&
                  p225.payload_bytes == head6_bytes + experts * expert225_bytes,
              "rank-3 bank 225+6: payload_bytes sums every expert (not expert 0 only)");
    }
    // Multi-part split GGUF: PackCheckpoint::open_parts and PackCheckpoint::open(part1) produce identical digests and
    // bind tensors across shards through strix::hy4::bind_rot_lut_pack (no parts.size() != 1U block).
    {
        const auto split_dir = dir / "hy4-split";
        std::filesystem::create_directories(split_dir);
        const auto part1 = split_dir / "hy4-split-00001-of-00002.gguf";
        const auto part2 = split_dir / "hy4-split-00002-of-00002.gguf";
        write_gguf_bf16(part1.string(), {{"output.weight", {256U, 4U}}});
        write_gguf_bf16(part2.string(), {{"blk.0.ffn_down.weight", {256U, 4U}}});
        const std::vector<std::filesystem::path> parts{part1, part2};
        wei::PackCheckpoint by_parts, by_first;
        wei::Digest256 d_parts{}, d_first{};
        check(static_cast<bool>(wei::PackCheckpoint::open_parts(parts, by_parts)) &&
                  static_cast<bool>(wei::PackCheckpoint::open(part1.string(), by_first)) &&
                  static_cast<bool>(by_parts.digest(d_parts)) && static_cast<bool>(by_first.digest(d_first)) &&
                  d_parts.bytes == d_first.bytes && by_parts.find("output.weight") != nullptr &&
                  by_parts.find("blk.0.ffn_down.weight") != nullptr,
              "split GGUF: PackCheckpoint::open_parts and open(part1) share composite digest and index both shards");
        wei::PackMatrixSource s_head, s_dense;
        check(static_cast<bool>(wei::resolve_pack_matrix(by_parts, "output.weight", s_head)) &&
                  static_cast<bool>(wei::resolve_pack_matrix(by_parts, "blk.0.ffn_down.weight", s_dense)),
              "split GGUF: resolve_pack_matrix finds tensors across parts");
        wei::Digest256 h_src{}, d_src{};
        std::vector<float> h_w, d_w;
        check(static_cast<bool>(s_head.decode(h_w, &h_src)) && static_cast<bool>(s_dense.decode(d_w, &d_src)),
              "split GGUF: decode source tensors");
        const auto split_pack = (split_dir / "hy4-split-00001-of-00002.rotlut-pack").string();
        {
            const std::array<std::string_view, 2U> names{"output.weight", "blk.0.ffn_down.weight"};
            wei::LowbitPackWriter writer(d_parts, split_pack, names, wei::PackVersion::checked);
            const auto add_lut6 = [&](const std::string& name, const std::string& role, std::uint32_t r, std::uint32_t c,
                                      const wei::Digest256& src_digest, std::vector<float>& w_f32) {
                rl::build::Recipe recipe;
                recipe.bits = 6U;
                recipe.threads = 2U;
                auto coded = rl::build::code_matrix(w_f32, r, c, {}, recipe);
                rl::build::add_matrix(writer, name, role, src_digest, {}, std::move(coded));
            };
            add_lut6("output.weight", "head", 4U, 256U, h_src, h_w);
            add_lut6("blk.0.ffn_down.weight", "dense", 4U, 256U, d_src, d_w);
            check(static_cast<bool>(writer.finish()), "split GGUF: write checked rot-lut pack");
        }
        std::ostringstream log;
        const auto bound = strix::hy4::bind_rot_lut_pack(parts, Name::fast, log, split_pack);
        check(bound.enabled() && bound.consumes(fam::Stage::head) && bound.consumes(fam::Stage::dense) &&
                  bound.find("output.weight") != nullptr && bound.find("blk.0.ffn_down.weight") != nullptr,
              "split GGUF: Hy4 bind_rot_lut_pack binds tensors across multi-part GGUF shards");
        std::ostringstream auto_log;
        const auto auto_bound = strix::hy4::bind_rot_lut_pack(parts, Name::fast, auto_log, "auto");
        check(auto_bound.enabled() && auto_bound.summary.tag == bound.summary.tag,
              "split GGUF: Hy4 bind_rot_lut_pack(auto) discovers and binds sibling pack");
    }

    // Packs beside the checkpoint: a 6-bit one (FAST) and a 4+6 one (TURBO only).
    const auto lut6 = (dir / "tiny.rotlut-pack").string(), mixed = (dir / "tiny.rotlut46.pack").string();
    check(write_pack(lut6, checkpoint, {{"lm_head.weight", "head", &head, 6U},
              {"model.layers.0.self_attn.q_proj.weight", "dense", &dense, 6U}}),
        "write the sibling 6-bit pack");
    const auto classify = [](std::string_view t) { return ap::generic_stage(t); };
    const unsigned forms = fam::stage_bit(fam::Stage::head) | fam::stage_bit(fam::Stage::dense) | fam::stage_bit(fam::Stage::moe);

    std::size_t hashed = 0;
    const fam::CheckpointDigest counted = [&](wei::Digest256& out) {
        ++hashed;
        out = checkpoint.digest;
        return wei::Status{wei::Error::ok, {}};
    };
    {
        std::ostringstream log;
        for (const auto tier : {Name::standard, Name::quality}) {
            const auto none = fam::discover_sibling_pack(checkpoint_path, tier, log, counted, "test");
            check(!none.found() && none.candidates == 0U, "EXACT / quality: discovery never looks");
        }
        check(hashed == 0U && log.str().empty(), "EXACT: nothing hashed, nothing logged");
        const auto fast = fam::discover_sibling_pack(checkpoint_path, Name::fast, log, counted, "test");
        check(fast.found() && fast.pack == lut6 && fast.summary.identity == "rot-lut6-g32-v1" && hashed == 1U &&
                  contains(log.str(), "strix-rot-lut-pack-discovery/v1 family=test pack=") &&
                  contains(log.str(), "result=found") && contains(log.str(), "off_switch=STRIX_ROT_LUT_PACK=off"),
            "FAST: the verified 6-bit sibling is found, the checkpoint hashed once");
    }
    // A stale sibling (coded from another checkpoint) is skipped, never thrown.
    {
        Checkpoint other;
        other.digest = checkpoint_identity("another checkpoint");
        const auto stale = (dir / "a-stale.rotlut-pack").string();
        check(write_pack(stale, other, {{"lm_head.weight", "head", &head, 6U}}), "write a stale neighbour pack");
        touch(dir / "b-junk.rotlut-pack");
        std::ostringstream log;
        hashed = 0;
        const auto fast = fam::discover_sibling_pack(checkpoint_path, Name::fast, log, counted, "test");
        check(fast.found() && fast.pack == lut6 && hashed == 1U, "a stale and a junk neighbour do not hide the verified pack");
        check(contains(log.str(), "b-junk.rotlut-pack result=skipped"), "a junk neighbour is skipped by name");
        static_cast<void>(fs::remove(lut6));
        std::ostringstream alone;
        const auto stale_only = fam::discover_sibling_pack(checkpoint_path, Name::turbo, alone, counted, "test");
        check(!stale_only.found() && contains(alone.str(), "a-stale.rotlut-pack result=skipped") &&
                  contains(alone.str(), "another checkpoint"),
            "a stale pack alone is skipped with its reason");
        static_cast<void>(fs::remove(stale));
        static_cast<void>(fs::remove(dir / "b-junk.rotlut-pack"));
    }
    // A 4+6 sibling: TURBO binds it, FAST declines it with a recorded decline.
    check(write_pack(mixed, checkpoint, {{"lm_head.weight", "head", &head, 6U},
              {"model.layers.0.mlp.experts.0.up_proj.weight", "moe", &expert, 4U}}),
        "write the sibling 4+6 pack");
    {
        std::ostringstream log;
        const auto before = declines();
        hashed = 0;
        const auto fast = fam::discover_sibling_pack(checkpoint_path, Name::fast, log, counted, "test");
        check(!fast.found() && hashed == 0U && declines() == before + 1U && contains(log.str(), "turbo only"),
            "FAST: a 4-bit sibling is declined by record, the checkpoint is not hashed");
        const auto turbo = fam::discover_sibling_pack(checkpoint_path, Name::turbo, log, counted, "test");
        check(turbo.found() && turbo.pack == mixed && turbo.summary.identity == "rot-lut4+6-g32-v1",
            "TURBO: the 4+6 sibling is found");
    }
    // The engine entry (checkpoint path): auto binds the sibling end to end; off spellings, EXACT and baseline do not.
    {
        std::ostringstream log;
        const auto bound = fam::bind_pack(request_of("test", "auto", Name::turbo, forms, classify), checkpoint_path, log);
        check(bound.enabled() && bound.summary.identity == "rot-lut4+6-g32-v1" && bound.consumes(fam::Stage::head) &&
                  bound.consumes(fam::Stage::moe) && bound.matrices.size() == 2U,
            "auto under TURBO binds the verified sibling through the family request");
        for (const char* off : {"off", "0"})
            check(!fam::bind_pack(request_of("test", off, Name::turbo, forms, classify), checkpoint_path, log).enabled(),
                "an off spelling binds nothing");
        check(!fam::bind_pack(request_of("test", "", Name::turbo, forms, classify), checkpoint_path, log).enabled(),
            "an empty request binds nothing");
        const auto log_before = log.str();
        check(!fam::bind_pack(request_of("test", "auto", Name::standard, forms, classify), checkpoint_path, log).enabled() &&
                  log.str() == log_before,
            "auto under EXACT binds nothing and logs nothing");
        auto baseline = request_of("test", "auto", Name::turbo, forms, classify);
        baseline.baseline = true;
        check(!fam::bind_pack(baseline, checkpoint_path, log).enabled() && log.str() == log_before,
            "auto in a baseline run binds nothing");
        check(contains(refusal_of([&] {
                  static_cast<void>(fam::bind_pack(request_of("test", "auto", Name::turbo, forms, classify), checkpoint.digest,
                      checkpoint.resolver(), log));
              }), "needs the checkpoint path"),
            "auto without a checkpoint path is refused by name");
        // A sibling the family's naming map does not admit is declined, and the incumbent runs.
        const auto before = declines();
        const auto unmapped = fam::bind_pack(request_of("test", "auto", Name::turbo, forms, {}), checkpoint_path, log);
        check(!unmapped.enabled() && declines() == before + 1U && contains(log.str(), "does not bind"),
            "a sibling that does not bind is a recorded decline, not a refusal");
        // A checkpoint with no pack beside it is never opened.
        check(!fam::bind_pack(request_of("test", "auto", Name::turbo, forms, classify), (root / "absent" / "x.gguf").string(), log)
                   .enabled(),
            "auto with nothing beside the checkpoint binds nothing");
    }
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-rot-lut-family-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        test_names();
        test_family_maps();
        test_contract(dir.string());
        test_families(dir.string());
        test_switch_words();
        test_sibling_candidates(dir);
        test_discovery(dir);
    } catch (const std::exception& error) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: exception: %s\n", error.what());
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::printf("%s rot_lut_family_tests failures=%d\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
