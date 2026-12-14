// Gemma 4 binding of the shared rot-lut family contract (src/gemma4/engine/rot_lut.hpp over
// strix/weight/rot_lut_family.hpp), host only:
//   map       the naming map on both checkpoint spellings (GGUF and safetensors names agree through
//             gguf_tensor_name), head = the tied token embedding, dense = the layer projections, nothing else
//   binding   one real 6-bit pack and one mixed 4/6-bit pack bound through the engine's request: the tier gate, the
//             undeclared-tensor refusal, consumed head/dense stages, the receipt
//   hook      the launch hook is off without the switch and refuses an EXL3 arm by name
// Packs are coded here from in-memory BF16 matrices with the pack builder's own coding hook.
// Prints one PASS / FAIL line; exit 0 only on PASS.
#include "gemma4/engine/rot_lut.hpp"
#include "gemma4/model/model.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace fam = strix::weight::rot_lut::family;
namespace g4 = strix::gemma4;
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
            auto coded = rl::build::code_matrix(w, item.source->rows, item.source->columns, {}, recipe);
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

void test_map() {
    using fam::Stage;
    static_assert(g4::rot_lut_stage("token_embd.weight") == Stage::head);
    static_assert(g4::rot_lut_stage("blk.41.ffn_down.weight") == Stage::dense);
    static_assert(!g4::rot_lut_stage("output_norm.weight"));
    check(g4::rot_lut_stage("token_embd.weight") == Stage::head &&
              g4::rot_lut_stage("model.language_model.embed_tokens.weight") == Stage::head,
        "the tied token embedding is the head matrix, in both spellings");
    // Every dense leaf of a layer, and the two spellings agree through the loader's own name map.
    bool dense = true, agree = true;
    for (const std::string leaf : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
             "inp_gate", "proj"})
        for (const std::string layer : {"0", "7", "23", "41"}) {
            const auto gguf = "blk." + layer + "." + leaf + ".weight";
            dense = dense && g4::rot_lut_stage(gguf) == Stage::dense;
            agree = agree && g4::rot_lut_stage(g4::gguf_tensor_name(gguf)) == Stage::dense;
        }
    check(dense, "the layer projections are dense matrices");
    check(agree, "the safetensors spelling of every dense matrix has the same stage");
    // Norms, scalars, the per-layer token embedding and its model projection are not rot-lut matrices.
    bool none = true;
    for (const std::string name : {"output_norm.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight",
             "per_layer_proj_norm.weight", "blk.3.attn_norm.weight", "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight",
             "blk.3.post_attention_norm.weight", "blk.3.ffn_norm.weight", "blk.3.post_ffw_norm.weight",
             "blk.3.post_norm.weight", "blk.3.layer_output_scale.weight"})
        none = none && !g4::rot_lut_stage(name) && !g4::rot_lut_stage(g4::gguf_tensor_name(name));
    check(none, "norms, scalars and the per-layer embedding have no stage");
    check(!g4::rot_lut_stage("blk.x.ffn_up.weight") && !g4::rot_lut_stage("blk..ffn_up.weight") &&
              !g4::rot_lut_stage("blk.3.ffn_up") && !g4::rot_lut_stage("blk.3.ffn_gate_exps.weight") &&
              !g4::rot_lut_stage("output.weight") && !g4::rot_lut_stage("model.language_model.layers.a.mlp.up_proj.weight") &&
              !g4::rot_lut_stage("model.language_model.layers.3.mlp.up_proj") && !g4::rot_lut_stage(""),
        "malformed names, other families' names and expert banks have no stage");
    check(g4::kRotLutStageForms == (fam::stage_bit(Stage::head) | fam::stage_bit(Stage::dense)) &&
              g4::kRotLutFamily == "gemma4", "Gemma4 binds shared head and dense stage forms");
    const auto request = g4::rot_lut_request(Name::turbo, "p.pack");
    check(request.family == "gemma4" && request.pack == "p.pack" && request.tier == Name::turbo && !request.baseline &&
              request.stage_forms == g4::kRotLutStageForms && request.classify && request.classify("token_embd.weight") == Stage::head,
        "the request carries the family, the tier and the naming map");
}

void test_binding(const std::string& dir) {
    const auto head = make_source(24U, 256U, 41U), dense = make_source(16U, 512U, 42U), other = make_source(16U, 512U, 43U);
    Checkpoint checkpoint;
    checkpoint.digest = wei::digest_bytes(std::as_bytes(std::span(std::string_view("gemma4-checkpoint"))));
    const auto lut6 = dir + "/g4-lut6.pack", mixed = dir + "/g4-mixed.pack", stray = dir + "/g4-stray.pack",
               canonical = dir + "/g4-canonical.pack";
    check(write_pack(lut6, checkpoint, {{"token_embd.weight", "head", &head, 6U}, {"blk.4.ffn_down.weight", "dense", &dense, 6U},
              {"blk.4.attn_q.weight", "dense", &other, 6U}}),
        "write the 6-bit pack");
    check(write_pack(mixed, checkpoint, {{"token_embd.weight", "head", &head, 6U}, {"blk.4.ffn_down.weight", "dense", &dense, 4U}}),
        "write the mixed pack");
    check(write_pack(stray, checkpoint, {{"token_embd.weight", "head", &head, 6U}, {"output_norm.weight", "dense", &dense, 6U}}),
        "write the stray pack");
    check(write_pack(canonical, checkpoint, {{"model.language_model.embed_tokens.weight", "head", &head, 6U},
              {"model.language_model.layers.4.mlp.down_proj.weight", "dense", &dense, 6U}}),
        "write the safetensors-name pack");
    const auto bind = [&](Name tier, const std::string& pack, std::ostream& out) {
        return fam::bind_pack(g4::rot_lut_request(tier, pack), checkpoint.digest, checkpoint.resolver(), out);
    };
    {   // Off: nothing is opened.
        std::ostringstream out;
        const auto off = bind(Name::turbo, {}, out);
        check(!off.enabled() && off.matrices.empty() && out.str().empty() &&
                  off.receipt(g4::kRotLutFamily) == "strix-rot-lut-pack/v1 family=gemma4 effective=off",
            "no pack: off, nothing read");
    }
    for (const Name tier : {Name::fast, Name::turbo}) {   // A 6-bit pack is admitted from FAST.
        std::ostringstream out;
        strix::profile::process_declines().clear();  // identical records collapse: each tier states its own
        const auto bound = bind(tier, lut6, out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 2U && bound.bound[2] == 0U &&
                  bound.matrices.size() == 3U && bound.find("token_embd.weight") != nullptr &&
                  bound.find("token_embd.weight")->stage == fam::Stage::head &&
                  bound.find("blk.4.attn_q.weight")->stage == fam::Stage::dense,
            "a 6-bit pack binds its head and dense entries against the checkpoint");
        check(bound.consumes(fam::Stage::head) && bound.consumes(fam::Stage::dense) && !bound.consumes(fam::Stage::moe),
            "head and dense pack matrices are consumed by the device binding");
        check(out.str().empty() && strix::profile::process_declines().snapshot().empty(),
            "the bound stage forms do not report a missing-stage decline");
        const auto receipt = bound.receipt(g4::kRotLutFamily);
        check(contains(receipt, "family=gemma4 effective=bound identity=" + bound.summary.tag) &&
                  contains(receipt, "first_gate=fast") && contains(receipt, "head=1:consumed") &&
                  contains(receipt, "dense=2:consumed") && contains(receipt, "moe=0"),
            "the receipt states the identity, the first gate and what each stage did");
    }
    {   // EXACT, the default profile and quality never admit a pack.
        std::ostringstream out;
        for (const Name tier : {Name::standard, Name::quality})
            check(contains(refusal_of([&] { static_cast<void>(bind(tier, lut6, out)); }), "requires a FAST or TURBO profile"),
                "EXACT and quality refuse the pack by name");
        check(out.str().empty(), "a refused pack records nothing");
    }
    {   // Any 4-bit entry needs TURBO.
        std::ostringstream out;
        check(contains(refusal_of([&] { static_cast<void>(bind(Name::fast, mixed, out)); }), "requires a TURBO profile"),
            "FAST refuses a pack with a 4-bit entry");
        const auto bound = bind(Name::turbo, mixed, out);
        check(bound.enabled() && bound.summary.first_gate == "turbo" && bound.bound[0] == 1U && bound.bound[1] == 1U,
            "TURBO admits the mixed pack");
    }
    {   // A tensor the engine does not evaluate as a matrix is refused, never skipped.
        std::ostringstream out;
        check(contains(refusal_of([&] { static_cast<void>(bind(Name::turbo, stray, out)); }),
                  "gemma4 declares no matrix stage for tensor output_norm.weight"),
            "an undeclared tensor refuses the pack by name");
    }
    {   // A pack coded from another checkpoint is stale.
        std::ostringstream out;
        Checkpoint other_checkpoint = checkpoint;
        other_checkpoint.digest = wei::digest_bytes(std::as_bytes(std::span(std::string_view("another-checkpoint"))));
        check(!refusal_of([&] {
                  static_cast<void>(fam::bind_pack(g4::rot_lut_request(Name::turbo, lut6), other_checkpoint.digest,
                      other_checkpoint.resolver(), out));
              }).empty(),
            "a pack coded from another checkpoint is refused");
    }
    {   // The safetensors spelling binds the same way.
        std::ostringstream out;
        const auto bound = bind(Name::fast, canonical, out);
        check(bound.enabled() && bound.bound[0] == 1U && bound.bound[1] == 1U &&
                  bound.find("model.language_model.embed_tokens.weight") != nullptr,
            "a pack of safetensors names binds its head and dense entries");
    }
    {   // The launch hook (the command line and the HTTP server share it).
        std::ostringstream out;
        for(const auto* off:{"0","off","false","NO","None"}) {
            check(!g4::rot_lut_requested(off),"off must bypass backend and pair admission");
            check(!g4::bind_rot_lut_pack("/no/such/model.gguf",true,Name::turbo,out,off).enabled(),
                  "off bypasses EXL3 and file access");
        }
        check(g4::rot_lut_requested("auto") && g4::rot_lut_requested(lut6),"auto and explicit packs use the binding");
        check(fam::pack_from_environment().empty(), "STRIX_ROT_LUT_PACK is unset by default");
        check(!g4::bind_rot_lut_pack("/no/such/model.gguf", false, Name::turbo, out).enabled() &&
                  !g4::bind_rot_lut_pack("/no/such/model.gguf", true, Name::turbo, out).enabled() && out.str().empty(),
            "launch hook: off by default, the checkpoint is not even opened");
        check(contains(refusal_of([&] {
                  static_cast<void>(g4::bind_rot_lut_pack("/no/such/model.gguf", true, Name::turbo, out, lut6));
              }), "EXL3 arm"),
            "launch hook: an EXL3 arm refuses a rot-lut pack by name");
        check(contains(refusal_of([&] {
                  static_cast<void>(g4::bind_rot_lut_pack("/no/such/model.gguf", false, Name::turbo, out, lut6));
              }), "STRIX_ROT_LUT_PACK"),
            "launch hook: a checkpoint that cannot be indexed is refused by name");
    }
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-gemma4-rot-lut-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        test_map();
        test_binding(dir.string());
    } catch (const std::exception& error) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: exception: %s\n", error.what());
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::printf("%s gemma4_rot_lut_tests failures=%d\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
