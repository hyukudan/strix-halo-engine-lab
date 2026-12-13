// rot-lut pack binding (strix/weight/rot_lut_binding.hpp, strix/rot_lut_manifest_plan.hpp): tier admission, the
// entry-to-matrix plan (plain matrices, banks, routed groups and every refusal), the receipt, the manifest plan of a
// GGUF family on packs written here (the Qwen sites of strix/qwen_rot_lut.hpp), the switch spellings, the order
// of the pack upload relative to the model residency, the release of the pack file's page cache and the byte
// accounting of a bound pack.
#include "strix/qwen_rot_lut.hpp"
#include "strix/rot_lut_manifest_plan.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/resolve.hpp"
#include "strix/weight/rot_lut_binding.hpp"
#include "strix/weight/rot_lut_pack.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace man = strix::rot_lut_manifest;

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

rl::PackSummary summary_of(std::size_t lut4, std::size_t lut6) {
    rl::PackSummary s;
    s.lut4_entries = lut4;
    s.lut6_entries = lut6;
    s.identity = std::string(lut4 == 0U ? rl::kLut6Identity : lut6 == 0U ? rl::kLut4Identity : rl::kMixedIdentity);
    s.tag = s.identity + "@0123456789abcdef";
    s.first_gate = lut4 == 0U ? "fast" : "turbo";
    return s;
}

void test_tiers() {
    const auto six = summary_of(0U, 3U), four = summary_of(2U, 0U), mixed = summary_of(1U, 1U);
    check(!rl::tier_refusal(rl::Tier::exact, six).empty() && !rl::tier_refusal(rl::Tier::exact, four).empty(),
          "EXACT admits no pack");
    check(rl::tier_refusal(rl::Tier::fast, six).empty(), "FAST admits a 6-bit pack");
    check(!rl::tier_refusal(rl::Tier::fast, four).empty() && !rl::tier_refusal(rl::Tier::fast, mixed).empty(),
          "FAST refuses a pack holding a 4-bit entry");
    check(rl::tier_refusal(rl::Tier::turbo, six).empty() && rl::tier_refusal(rl::Tier::turbo, four).empty() &&
              rl::tier_refusal(rl::Tier::turbo, mixed).empty(),
          "TURBO admits both widths (nested tiers)");
    check(rl::tier_refusal(rl::Tier::fast, mixed).find("turbo") != std::string::npos, "the FAST refusal names the TURBO tier");
    check(man::tier_of("fast") == rl::Tier::fast && man::tier_of("turbo") == rl::Tier::turbo &&
              man::tier_of("exact") == rl::Tier::exact && man::tier_of("quality") == rl::Tier::exact &&
              man::tier_of("") == rl::Tier::exact,
          "profile names map to tiers; anything but fast / turbo is EXACT");
}

void test_expert_names() {
    const auto a = rl::split_expert_name("blk.0.ffn_gate_exps.weight#17");
    check(a && a->bank == "blk.0.ffn_gate_exps.weight" && a->expert == 17U, "BANK#EXPERT splits");
    const auto zero = rl::split_expert_name("bank#0");
    check(zero && zero->expert == 0U, "expert 0");
    check(!rl::split_expert_name("output.weight") && !rl::split_expert_name("#3") && !rl::split_expert_name("bank#") &&
              !rl::split_expert_name("bank#03") && !rl::split_expert_name("bank#-1") && !rl::split_expert_name("bank#1x") &&
              !rl::split_expert_name("bank#1234567890"),
          "names without a canonical expert suffix do not split");
    check(wei::packed_expert_name("bank", 5U) == "bank#5" && rl::split_expert_name(wei::packed_expert_name("bank", 5U)),
          "the packer's spelling is the one the plan reads");
}

wei::LowbitPackEntry entry(std::string tensor, unsigned bits, std::uint64_t rows, std::uint64_t columns) {
    wei::LowbitPackEntry e;
    e.tensor = std::move(tensor);
    e.storage = rl::storage_of(bits);
    e.rows = rows;
    e.columns = columns;
    e.bytes = rows * 4U + rows * (bits == 4U ? rl::Lut4Storage::row_bytes(columns) : rl::Lut6Storage::row_bytes(columns));
    return e;
}

std::vector<rl::ModelMatrix> small_model() {
    return {{"output.weight", rl::Site::head, 40U, 256U, 1U, {}},
            {"blk.0.ssm_out.weight", rl::Site::dense, 16U, 512U, 1U, {}},
            {"blk.0.gate", rl::Site::routed_gate, 8U, 256U, 3U, "blk.0"},
            {"blk.0.up", rl::Site::routed_up, 8U, 256U, 3U, "blk.0"},
            {"blk.0.down", rl::Site::routed_down, 4U, 512U, 3U, "blk.0"},
            {"blk.1.gate", rl::Site::routed_gate, 8U, 256U, 3U, "blk.1"},
            {"blk.1.up", rl::Site::routed_up, 8U, 256U, 3U, "blk.1"},
            {"blk.1.down", rl::Site::routed_down, 4U, 512U, 3U, "blk.1"},
            {"blk.0.shexp", rl::Site::shared_expert, 8U, 256U, 1U, {}}};
}

std::vector<wei::LowbitPackEntry> bank(const std::string& name, unsigned bits, std::uint64_t rows, std::uint64_t columns,
                                       std::uint32_t experts) {
    std::vector<wei::LowbitPackEntry> out;
    for (std::uint32_t e = 0; e < experts; ++e) out.push_back(entry(wei::packed_expert_name(name, e), bits, rows, columns));
    return out;
}
void append(std::vector<wei::LowbitPackEntry>& to, std::vector<wei::LowbitPackEntry> from) {
    for (auto& e : from) to.push_back(std::move(e));
}

void test_plan() {
    const auto model = small_model();
    std::vector<wei::LowbitPackEntry> entries{entry("output.weight", 4U, 40U, 256U), entry("blk.0.ssm_out.weight", 6U, 16U, 512U)};
    // Experts out of order: the plan lists them in expert order.
    entries.push_back(entry("blk.0.gate#2", 4U, 8U, 256U));
    entries.push_back(entry("blk.0.gate#0", 4U, 8U, 256U));
    entries.push_back(entry("blk.0.gate#1", 4U, 8U, 256U));
    append(entries, bank("blk.0.up", 4U, 8U, 256U, 3U));
    append(entries, bank("blk.0.down", 4U, 4U, 512U, 3U));
    rl::BindingPlan plan;
    const auto ok = rl::plan_binding(std::span<const wei::LowbitPackEntry>(entries), model, plan);
    check(static_cast<bool>(ok), "a partial pack with one complete routed group plans");
    if (!ok) {
        std::cerr << ok.detail << '\n';
        return;
    }
    check(plan.matrices.size() == 5U, "five model matrices bound");
    const auto site = [&](rl::Site s) { return plan.by_site[static_cast<std::size_t>(s)]; };
    check(site(rl::Site::head) == 1U && site(rl::Site::dense) == 1U && site(rl::Site::routed_gate) == 1U &&
              site(rl::Site::routed_up) == 1U && site(rl::Site::routed_down) == 1U && site(rl::Site::shared_expert) == 0U,
          "sites counted");
    const auto* head = plan.find(0U);
    check(head && head->site == rl::Site::head && head->bits == 4U && head->rows == 40U && head->columns == 256U &&
              head->experts == 1U && head->entries.size() == 1U && head->entries[0] == "output.weight" &&
              head->payload_bytes == entries[0].bytes && head->device_bytes() == entries[0].bytes + 32U,
          "head entry");
    const auto* gate = plan.find(2U);
    check(gate && gate->experts == 3U && gate->entries.size() == 3U && gate->entries[0] == "blk.0.gate#0" &&
              gate->entries[1] == "blk.0.gate#1" && gate->entries[2] == "blk.0.gate#2" &&
              gate->payload_bytes == 3U * entries[2].bytes && gate->device_bytes() == 3U * entries[2].bytes + 96U,
          "a bank lists its experts in expert order");
    check(!plan.find(5U) && !plan.find(8U) && !plan.find(99U), "matrices the pack does not name stay unbound");
    std::uint64_t bytes = 0, weights = 0;
    for (const auto& m : plan.matrices) {
        bytes += m.device_bytes();
        weights += std::uint64_t{m.rows} * m.columns * m.experts;
    }
    check(plan.device_bytes == bytes && plan.weights == weights && weights == 40U * 256U + 16U * 512U + 3U * (2U * 8U * 256U + 4U * 512U),
          "device bytes and weights");
    for (std::size_t i = 1; i < plan.matrices.size(); ++i)
        check(plan.matrices[i - 1U].model_index < plan.matrices[i].model_index, "ascending model index");

    const auto receipt = rl::receipt_json(summary_of(10U, 1U), wei::Digest256{}, rl::Tier::turbo, plan);
    check(receipt.front() == '{' && receipt.back() == '}' && receipt.find("\"tier\":\"turbo\"") != std::string::npos &&
              receipt.find("\"head\":1") != std::string::npos && receipt.find("\"routed_down\":1") != std::string::npos &&
              receipt.find("\"bound_matrices\":5") != std::string::npos &&
              receipt.find("\"content_identity\":\"" + std::string(64U, '0') + "\"") != std::string::npos &&
              receipt.find("\"device_bytes\":" + std::to_string(plan.device_bytes)) != std::string::npos,
          "receipt fields");

    const auto refused = [&](std::vector<wei::LowbitPackEntry> e, wei::Error code, const char* what) {
        rl::BindingPlan p;
        const auto s = rl::plan_binding(std::span<const wei::LowbitPackEntry>(e), model, p);
        check(!s && s.code == code && !s.detail.empty() && p.matrices.empty(), what);
    };
    refused({}, wei::Error::malformed, "an empty pack is refused");
    refused({entry("blk.9.unknown.weight", 4U, 8U, 256U)}, wei::Error::malformed, "a tensor the model does not have is refused");
    refused({entry("output.weight", 4U, 41U, 256U)}, wei::Error::unsupported_shape, "a row count that differs is refused");
    refused({entry("output.weight", 4U, 40U, 512U)}, wei::Error::unsupported_shape, "a column count that differs is refused");
    refused({entry("output.weight#0", 4U, 40U, 256U)}, wei::Error::unsupported_shape, "an expert entry of a plain matrix is refused");
    refused({entry("blk.0.gate", 4U, 8U, 256U)}, wei::Error::unsupported_shape, "a bank stored as one entry is refused");
    refused({entry("blk.0.gate#3", 4U, 8U, 256U)}, wei::Error::unsupported_shape, "an expert index outside the bank is refused");
    refused({entry("output.weight", 4U, 40U, 256U), entry("output.weight", 4U, 40U, 256U)}, wei::Error::malformed,
            "a tensor listed twice is refused");
    {
        auto e = bank("blk.0.gate", 4U, 8U, 256U, 2U);  // expert 2 missing
        append(e, bank("blk.0.up", 4U, 8U, 256U, 3U));
        append(e, bank("blk.0.down", 4U, 4U, 512U, 3U));
        refused(std::move(e), wei::Error::malformed, "an incomplete bank is refused");
    }
    {
        auto e = bank("blk.0.gate", 4U, 8U, 256U, 3U);
        append(e, bank("blk.0.up", 4U, 8U, 256U, 3U));  // no down
        refused(std::move(e), wei::Error::malformed, "a routed group without its down bank is refused");
    }
    {
        auto e = bank("blk.0.gate", 4U, 8U, 256U, 3U);
        e[1] = entry("blk.0.gate#1", 6U, 8U, 256U);
        append(e, bank("blk.0.up", 4U, 8U, 256U, 3U));
        append(e, bank("blk.0.down", 4U, 4U, 512U, 3U));
        refused(std::move(e), wei::Error::unsupported_arithmetic, "a bank of two bit widths is refused");
    }
    {
        // Banks of one group may differ in width from each other (gate 4-bit, down 6-bit): each bank is one width.
        auto e = bank("blk.1.gate", 4U, 8U, 256U, 3U);
        append(e, bank("blk.1.up", 4U, 8U, 256U, 3U));
        append(e, bank("blk.1.down", 6U, 4U, 512U, 3U));
        rl::BindingPlan p;
        check(static_cast<bool>(rl::plan_binding(std::span<const wei::LowbitPackEntry>(e), model, p)) && p.matrices.size() == 3U &&
                  p.find(7U) && p.find(7U)->bits == 6U,
              "the banks of a group may use different widths");
    }
    {
        wei::LowbitPackEntry foreign = entry("output.weight", 4U, 40U, 256U);
        foreign.storage = wei::kQ4G64WeightStorage;
        refused({foreign}, wei::Error::unsupported_arithmetic, "an entry of another storage is refused");
    }
    {
        auto twice = model;
        twice.push_back(twice.front());
        rl::BindingPlan p;
        std::vector<wei::LowbitPackEntry> e{entry("output.weight", 4U, 40U, 256U)};
        check(!rl::plan_binding(std::span<const wei::LowbitPackEntry>(e), twice, p), "a model matrix listed twice is refused");
    }
}

void test_switches() {
    check(man::value_option("--rot-lut-pack") && man::value_option("--rot-lut-source") && !man::value_option("--rot-lut-pack=x") &&
              !man::value_option("--rot-lut"),
          "value options");
    check(man::inline_option("--rot-lut-pack=a.pack") && man::inline_option("--rot-lut-source=m.gguf") &&
              !man::inline_option("--rot-lut-pack=") && !man::inline_option("--rot-lut-pack") &&
              !man::inline_option("--rot-lut-packs=a"),
          "inline options");
    check(man::kPackEnv == "STRIX_ROT_LUT_PACK" && man::kSourceEnv == "STRIX_ROT_LUT_SOURCE", "environment names");
}

strix::ManifestTensor tensor(std::string name, std::vector<std::uint64_t> dims, std::uint32_t ggml_type = 8U) {
    strix::ManifestTensor t;
    t.name = std::move(name);
    t.dimensions = std::move(dims);
    t.ggml_type = ggml_type;
    return t;
}

// GGUF dimensions: [inputs, outputs] and [inputs, outputs, experts].
strix::ModelManifest qwen_like_manifest() {
    strix::ModelManifest m;
    m.tensors = {tensor("token_embd.weight", {256U, 19U}),
                 tensor("blk.0.attn_qkv.weight", {256U, 19U}),
                 tensor("blk.0.ssm_out.weight", {512U, 37U}),
                 tensor("blk.0.ffn_gate_exps.weight", {256U, 19U, 2U}),
                 tensor("blk.0.ffn_up_exps.weight", {256U, 19U, 2U}),
                 tensor("blk.0.ffn_down_exps.weight", {512U, 37U, 2U}),
                 tensor("blk.0.ffn_gate_shexp.weight", {256U, 19U}),
                 tensor("blk.1.ssm_out.weight", {512U, 37U}, 30U),  // not Q8_0: its site is not a q8_rows site
                 tensor("blk.1.ffn_gate_exps.weight", {256U, 19U}),  // a bank name with a matrix rank: not offered
                 tensor("output.weight", {256U, 19U})};
    return m;
}

void test_qwen_sites() {
    const auto site = [](const char* name, std::vector<std::uint64_t> dims, std::uint32_t type = 8U) {
        return strix::qwen_rot_lut_site(tensor(name, std::move(dims), type));
    };
    const auto head = site("output.weight", {2048U, 248320U});
    check(head && head->site == rl::Site::head && head->group.empty(), "the vocabulary head");
    const auto gate = site("blk.12.ffn_gate_exps.weight", {2048U, 512U, 256U}, 12U);
    const auto up = site("blk.12.ffn_up_exps.weight", {2048U, 512U, 256U}, 12U);
    const auto down = site("blk.12.ffn_down_exps.weight", {512U, 2048U, 256U}, 7U);
    check(gate && up && down && gate->site == rl::Site::routed_gate && up->site == rl::Site::routed_up &&
              down->site == rl::Site::routed_down && gate->group == "blk.12" && up->group == "blk.12" && down->group == "blk.12",
          "the routed banks of a block share its group, whatever their stored type");
    const auto other = site("blk.3.ffn_gate_exps.weight", {2048U, 512U, 256U});
    check(other && other->group == "blk.3", "another block, another group");
    const auto shexp = site("blk.0.ffn_down_shexp.weight", {512U, 2048U});
    const auto ssm = site("blk.0.ssm_out.weight", {4096U, 2048U});
    check(shexp && shexp->site == rl::Site::shared_expert && ssm && ssm->site == rl::Site::dense, "shared expert and dense sites");
    check(!site("blk.0.ssm_out.weight", {4096U, 2048U}, 30U) && !site("blk.0.attn_qkv.weight", {2048U, 8192U}) &&
              !site("blk.0.attn_q.weight", {2048U, 4096U}) && !site("blk.0.hc_attn_down.weight", {8192U, 256U}) &&
              !site("token_embd.weight", {2048U, 248320U}) && !site("blk.weight", {256U, 256U}),
          "tensors whose decode sites keep their stored weights are not offered");
}

// A BF16 source matrix held in memory, as the pack tools see a checkpoint tensor.
struct SourceMatrix {
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;
    wei::PackMatrixSource source{};
    wei::Digest256 digest{};
    std::vector<float> values;
};
SourceMatrix make_source(std::size_t rows, std::size_t columns, std::uint32_t seed) {
    const wei::PackMatrixSource empty;
    check(empty.codes.range.bytes == 0 && empty.scales.range.bytes == 0, "absent matrix planes have empty ranges");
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
    if (!status) throw std::runtime_error("BF16 source decode: " + status.detail);
    return m;
}
rl::build::CodedMatrix code(const SourceMatrix& m, unsigned bits) {
    std::vector<float> w = m.values;
    rl::build::Recipe recipe;
    recipe.bits = bits;
    recipe.threads = 2U;
    return rl::build::code_matrix(w, m.rows, m.columns, {}, recipe);
}
wei::Digest256 checkpoint_identity(std::string_view seed = "rot-lut-binding") {
    return wei::digest_bytes(std::as_bytes(std::span(seed.data(), seed.size())));
}
struct Planned {
    std::string name, role;
    const SourceMatrix* source;
    unsigned bits;
};
void write_pack(const std::string& path, const std::vector<Planned>& items) {
    std::vector<std::string_view> names;
    for (const auto& item : items) names.push_back(item.name);
    wei::LowbitPackWriter writer(checkpoint_identity(), path, names, wei::PackVersion::checked);
    for (const auto& item : items)
        rl::build::add_matrix(writer, item.name, item.role, item.source->digest, wei::Digest256{}, code(*item.source, item.bits));
    if (const auto status = writer.finish(); !status) throw std::runtime_error("write " + path + ": " + status.detail);
}

template <class Fn>
std::string refusal(const Fn& fn) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

// The page-cache hints of an uploaded pack (LowbitPack::release_tensor / release_file / verify_identity(true)): whole
// pages inside the named range only, and the pack reads back the same bytes afterwards.
void test_page_cache_release(const man::Plan& plan) {
    std::uint64_t page = 0;
#if defined(__linux__)
    page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
#endif
    const auto& pack = *plan.pack;
    check(pack.file_bytes() != 0U, "an opened pack knows its file size");
    bool exact = true, reread = true;
    std::uint64_t payload = 0;
    for (const auto& bound : plan.binding.matrices)
        for (const auto& name : bound.entries) {
            const auto* e = pack.entry(name);
            if (!e) { exact = false; continue; }
            payload += e->bytes;
            rl::PackMatrix before;
            if (!rl::bind_matrix(pack, name, before)) { exact = false; continue; }
            const std::vector<std::uint8_t> tiles(before.tiles.begin(), before.tiles.end());
            const auto released = pack.release_tensor(name);
            exact = exact && released == wei::whole_pages({e->offset, e->bytes}, page).bytes && released <= e->bytes;
            // The mapping that was released still reads the stored bytes, and a new binding passes its checks.
            reread = reread && std::equal(tiles.begin(), tiles.end(), before.tiles.begin());
            rl::PackMatrix after;
            reread = reread && static_cast<bool>(rl::bind_matrix(pack, name, after)) &&
                     std::equal(tiles.begin(), tiles.end(), after.tiles.begin()) && after.payload.bytes == before.payload.bytes;
        }
    check(exact, "an entry releases exactly the whole pages inside its payload");
    check(reread, "a released entry reads back the same bytes");
    check(pack.release_tensor("no.such.tensor") == 0U, "an unknown tensor releases nothing");
    check(static_cast<bool>(pack.verify_identity(true)), "the releasing identity scan gives the same verdict");
    check(static_cast<bool>(pack.verify_identity()), "and the plain scan after it");
    const auto whole = pack.release_file();
    check(whole == wei::whole_pages({0U, pack.file_bytes()}, page).bytes && whole <= pack.file_bytes(),
          "the file releases its whole pages");
    check(static_cast<bool>(pack.verify_identity(true)) && rl::hex(pack.identity()) == plan.content_identity,
          "a released pack keeps its identity");
#if defined(__linux__)
    check(payload == 0U || whole != 0U, "the hint is accepted on Linux");
#else
    check(whole == 0U, "no page-cache hint outside Linux");
#endif
}

void test_whole_pages() {
    using wei::whole_pages;
    constexpr std::uint64_t k = 4096U;
    static_assert(whole_pages({0U, 0U}, k).bytes == 0U && whole_pages({0U, k - 1U}, k).bytes == 0U);
    static_assert(whole_pages({0U, k}, k).offset == 0U && whole_pages({0U, k}, k).bytes == k);
    static_assert(whole_pages({1U, 2U * k}, k).offset == k && whole_pages({1U, 2U * k}, k).bytes == k);
    static_assert(whole_pages({k, 3U * k + 5U}, k).offset == k && whole_pages({k, 3U * k + 5U}, k).bytes == 3U * k);
    static_assert(whole_pages({k - 1U, 2U}, k).bytes == 0U);  // straddles a boundary, holds no whole page
    static_assert(whole_pages({0U, k}, 0U).bytes == 0U && whole_pages({0U, k}, 3000U).bytes == 0U);  // not a page size
    static_assert(whole_pages({UINT64_MAX - 1U, 8U}, k).bytes == 0U && whole_pages({UINT64_MAX - 8U, 8U}, k).bytes == 0U);
    // Neighbouring payloads never lose a shared page to the other's release.
    bool disjoint = true;
    for (std::uint64_t a = 0; a < 3U * k; a += 517U)
        for (std::uint64_t n = 1; n < 3U * k; n += 911U) {
            const auto p = whole_pages({a, n}, k);
            disjoint = disjoint && (p.bytes == 0U || (p.offset >= a && p.offset + p.bytes <= a + n && p.offset % k == 0U && p.bytes % k == 0U));
        }
    check(disjoint, "whole_pages stays inside its range on page boundaries");
}

// The byte accounting of a bound pack (rot_lut_manifest::ResidencyAccount) and its startup line.
void test_residency_account() {
    using man::ResidencyAccount;
    constexpr std::uint64_t gib = 1ULL << 30U;
    // A hypothetical pack beside stored tensors, with an accepted drop hint covering the whole file.
    constexpr ResidencyAccount served{17U * gib, 17U * gib + 4096U, 17U * gib + 4096U, 33U * gib, 0U};
    static_assert(served.pack_cache_kept_bytes() == 0U && served.host_saved_bytes() == 17U * gib + 4096U);
    static_assert(served.device_visible_bytes() == 50U * gib && served.device_saved_bytes() == 0U);
    // Release switched off: no drop hints; the whole file may stay cached.
    constexpr ResidencyAccount kept{17U * gib, 17U * gib + 4096U, 0U, 33U * gib, 0U};
    static_assert(kept.pack_cache_kept_bytes() == 17U * gib + 4096U && kept.host_saved_bytes() == 0U);
    // A hint for more than the file never counts more than the file; sums saturate.
    constexpr ResidencyAccount odd{UINT64_MAX, 10U, 99U, 2U, 0U};
    static_assert(odd.host_saved_bytes() == 10U && odd.pack_cache_kept_bytes() == 0U && odd.device_visible_bytes() == UINT64_MAX);
    const auto line = man::residency_line(served);
    check(line.find("pack device bytes " + std::to_string(17U * gib)) != std::string::npos &&
              line.find("page cache drop-hinted " + std::to_string(17U * gib + 4096U) +
                        ", unhinted 0 (residency unmeasured)") != std::string::npos &&
              line.find("stored tensors resident " + std::to_string(33U * gib)) != std::string::npos &&
              line.find("released 0; device-visible " + std::to_string(50U * gib)) != std::string::npos &&
              line.find("saved device 0") != std::string::npos && line.find("saved host") == std::string::npos &&
              line.find('\n') == std::string::npos,
          "the residency line states every size once, on one line");
    check(man::residency_line(kept).find("page cache drop-hinted 0, unhinted " + std::to_string(17U * gib + 4096U)) != std::string::npos,
          "the line of a kept cache");
    // Defaults: early upload and page-cache release are on; each has its off switch at the entry point.
    static_assert(man::UploadFacts{}.early_requested && man::UploadOptions{}.release_page_cache);
    man::UploadFacts facts;  // nothing known about free memory: the default order
    facts.pack_device_bytes = 1U;
    facts.model_backing_bytes = 1U;
    check(man::upload_order(facts).order == man::UploadOrder::before_model, "a bound pack uploads before the model by default");
}

void test_manifest_plan(const std::string& dir) {
    const auto manifest = qwen_like_manifest();
    const auto model = man::model_matrices(manifest, &strix::qwen_rot_lut_site);
    check(model.matrices.size() == 6U && model.tensor_index.size() == 6U, "six offered matrices");
    if (model.matrices.size() != 6U) return;
    check(model.matrices[0].name == "blk.0.ssm_out.weight" && model.tensor_index[0] == 2U && model.matrices[0].rows == 37U &&
              model.matrices[0].columns == 512U && model.matrices[0].experts == 1U && model.matrices[0].site == rl::Site::dense,
          "GGUF [inputs, outputs] becomes rows = outputs, columns = inputs");
    check(model.matrices[1].site == rl::Site::routed_gate && model.matrices[1].experts == 2U && model.matrices[1].rows == 19U &&
              model.matrices[1].columns == 256U && model.matrices[1].group == "blk.0" && model.tensor_index[1] == 3U,
          "a bank carries its expert count and group");
    check(model.matrices[5].name == "output.weight" && model.tensor_index[5] == 9U, "the head, by manifest index");
    check(man::model_matrices(manifest, nullptr).matrices.empty(), "no classifier, no matrices");

    const auto narrow = make_source(19U, 256U, 21U), wide = make_source(37U, 512U, 22U);
    const auto mixed = dir + "/mixed.pack", six = dir + "/six.pack", foreign = dir + "/foreign.pack", partial = dir + "/partial.pack";
    std::vector<Planned> group;
    for (std::uint32_t e = 0; e < 2U; ++e) {
        group.push_back({wei::packed_expert_name("blk.0.ffn_gate_exps.weight", e), "expert-gate", &narrow, 4U});
        group.push_back({wei::packed_expert_name("blk.0.ffn_up_exps.weight", e), "expert-up", &narrow, 4U});
        group.push_back({wei::packed_expert_name("blk.0.ffn_down_exps.weight", e), "expert-down", &wide, 4U});
    }
    auto all = group;
    all.push_back({"output.weight", "head", &narrow, 4U});
    all.push_back({"blk.0.ssm_out.weight", "dense", &wide, 6U});
    all.push_back({"blk.0.ffn_gate_shexp.weight", "dense", &narrow, 6U});
    write_pack(mixed, all);
    write_pack(six, {{"blk.0.ssm_out.weight", "dense", &wide, 6U}});
    write_pack(foreign, {{"blk.0.attn_qkv.weight", "dense", &narrow, 6U}});
    write_pack(partial, {{wei::packed_expert_name("blk.0.ffn_gate_exps.weight", 0U), "expert-gate", &narrow, 4U}});

    const auto checkpoint = checkpoint_identity();
    const auto plan = man::plan(manifest, &strix::qwen_rot_lut_site, mixed, checkpoint, rl::Tier::turbo);
    check(plan.active() && plan.tier == rl::Tier::turbo && plan.summary.identity == rl::kMixedIdentity &&
              plan.summary.lut4_entries == 7U && plan.summary.lut6_entries == 2U && plan.binding.matrices.size() == 6U,
          "the 4+6 pack plans under TURBO");
    check(plan.content_identity.size() == 64U && plan.content_identity == rl::hex(plan.pack->identity()) &&
              plan.summary.tag == plan.summary.identity + "@" + plan.content_identity.substr(0U, 16U) &&
              plan.receipt.find(plan.content_identity) != std::string::npos && plan.receipt.find("\"tier\":\"turbo\"") != std::string::npos,
          "the plan quotes the pack content identity");
    const auto site = [&](rl::Site s) { return plan.binding.by_site[static_cast<std::size_t>(s)]; };
    check(site(rl::Site::head) == 1U && site(rl::Site::dense) == 1U && site(rl::Site::shared_expert) == 1U &&
              site(rl::Site::routed_gate) == 1U && site(rl::Site::routed_up) == 1U && site(rl::Site::routed_down) == 1U,
          "every Qwen site kind bound once");
    // Every planned entry maps and passes its payload checks: what the device upload reads.
    bool mapped = true;
    for (const auto& bound : plan.binding.matrices)
        for (const auto& name : bound.entries) {
            rl::PackMatrix matrix;
            const auto status = rl::bind_matrix(*plan.pack, name, matrix);
            mapped = mapped && static_cast<bool>(status) && matrix.bits == bound.bits && matrix.rows == bound.rows &&
                     matrix.columns == bound.columns && matrix.row_scales.size() == std::size_t{bound.rows} * 4U &&
                     matrix.tiles.size() == std::size_t{bound.rows} * matrix.row_bytes();
        }
    check(mapped, "every planned entry binds with the planned shape");
    test_page_cache_release(plan);

    const auto fast = refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, mixed, checkpoint, rl::Tier::fast); });
    check(fast.find("turbo") != std::string::npos, "FAST refuses the 4+6 pack and names TURBO");
    check(!refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, mixed, checkpoint, rl::Tier::exact); }).empty() &&
              !refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, six, checkpoint, rl::Tier::exact); }).empty(),
          "EXACT refuses every pack");
    const auto plan6 = man::plan(manifest, &strix::qwen_rot_lut_site, six, checkpoint, rl::Tier::fast);
    check(plan6.active() && plan6.summary.identity == rl::kLut6Identity && plan6.binding.matrices.size() == 1U &&
              plan6.binding.find(0U) && !plan6.binding.find(5U) && plan6.content_identity != plan.content_identity,
          "a 6-bit pack plans under FAST and leaves the other matrices unbound");
    check(!refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, six, checkpoint_identity("another file"), rl::Tier::fast); })
               .empty(),
          "a pack bound to another checkpoint is refused");
    check(refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, foreign, checkpoint, rl::Tier::turbo); })
                  .find("blk.0.attn_qkv.weight") != std::string::npos,
          "a pack naming a tensor the family does not offer is refused by name");
    check(!refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, partial, checkpoint, rl::Tier::turbo); }).empty(),
          "a pack with part of a bank is refused");
    check(!refusal([&] { (void)man::plan(manifest, &strix::qwen_rot_lut_site, dir + "/missing.pack", checkpoint, rl::Tier::turbo); })
               .empty(),
          "a missing pack is refused");
    check(!refusal([&] { (void)man::plan(manifest, nullptr, six, checkpoint, rl::Tier::fast); }).empty(),
          "a family that offers nothing binds nothing");
}

}  // namespace

// The order of the pack upload relative to the model residency (rot_lut_manifest::upload_order): before the model
// only when the pack and the model backing both fit every observed headroom; otherwise after it, where the owner's
// own admission check decides.
void test_upload_order() {
    using man::UploadFacts;
    using man::UploadOrder;
    constexpr std::uint64_t gib = 1ULL << 30U;
    const auto facts = [&](std::uint64_t pack, std::uint64_t model) {
        UploadFacts f;
        f.pack_device_bytes = pack;
        f.model_backing_bytes = model;
        return f;
    };
    // No observation at all (a host without the counters): the request decides.
    check(man::upload_order(facts(17U * gib, 33U * gib)).order == UploadOrder::before_model,
          "an unobserved host uploads before the model");
    {
        auto f = facts(17U * gib, 33U * gib);
        f.early_requested = false;
        const auto d = man::upload_order(f);
        check(d.order == UploadOrder::after_model && d.reason == "switch off", "the switch keeps the upload after the model");
    }
    check(man::upload_order(facts(0U, 33U * gib)).order == UploadOrder::after_model, "a pack without device bytes has no early upload");
    {
        auto f = facts(17U * gib, 33U * gib);
        f.host_available = 50U * gib;
        f.device_limit = 100U * gib;
        f.device_used = 1U * gib;
        check(man::upload_order(f).order == UploadOrder::before_model, "pack + model equal to the available memory fits");
        f.host_available = 50U * gib - 1U;
        check(man::upload_order(f).order == UploadOrder::after_model, "one byte over the available memory waits for the model");
        f.host_available = 60U * gib;
        f.device_limit = 51U * gib;  // headroom 50 GiB: exactly the pack and the model
        check(man::upload_order(f).order == UploadOrder::before_model, "pack + model equal to the device headroom fits");
        f.device_used = 1U * gib + 1U;
        check(man::upload_order(f).order == UploadOrder::after_model, "one byte over the device headroom waits for the model");
        f.device_used = 52U * gib;  // an inconsistent reading (used above the limit) never admits the early upload
        check(man::upload_order(f).order == UploadOrder::after_model, "a device reading above its limit waits for the model");
        f.device_used.reset();  // half a device observation is no observation
        check(man::upload_order(f).order == UploadOrder::before_model, "a device limit without its use is not a bound");
    }
    {
        auto f = facts(17U * gib, UINT64_MAX - 16U * gib);
        check(man::upload_order(f).order == UploadOrder::after_model, "a size sum that overflows waits for the model");
    }
    // The pack alone fitting is not enough: the model registration that follows must fit too.
    {
        auto f = facts(17U * gib, 33U * gib);
        f.host_available = 20U * gib;
        check(man::upload_order(f).order == UploadOrder::after_model, "a pack that fits alone does not take the model's memory");
    }
    check(man::upload_order_name(UploadOrder::before_model) == "before_model" &&
              man::upload_order_name(UploadOrder::after_model) == "after_model",
          "upload order names");
    static_assert(man::upload_order(UploadFacts{true, 1U, 1U, {}, {}, {}}).order == UploadOrder::before_model);
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-rot-lut-binding-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        test_tiers();
        test_expert_names();
        test_plan();
        test_switches();
        test_qwen_sites();
        test_manifest_plan(dir.string());
        test_upload_order();
        test_whole_pages();
        test_residency_account();
    } catch (const std::exception& e) {
        ++failures;
        std::cerr << "FAIL: exception: " << e.what() << '\n';
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::puts("rot-lut binding host tests: ok");
    return 0;
}
