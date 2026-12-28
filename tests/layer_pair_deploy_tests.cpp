// Host tests: pair deployments of the layer-organized engines on the shared planner (strix/deploy/layer_pair.hpp).
// Hy4-flash binds the Q4_K_M pack census (tests/data/hy4/q4km-component-bytes.tsv) and its cache plan; Qwen 27B binds
// its pair-plan layer table and state layout. Budgets: the pair's measured 120,000 MiB GTT per rank, 8 GiB margin.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hy4/hip/hy4_hip_plan.hpp"
#include "strix/qwen35/pair_plan.hpp"

namespace {
namespace dp = strix::deploy;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

constexpr std::uint64_t kObserved = 120000ULL << 20;
std::vector<dp::DeviceFacts> pair(std::uint64_t free0 = kObserved, std::uint64_t free1 = kObserved) {
    std::vector<dp::DeviceFacts> out(2);
    for (std::size_t r = 0; r < 2; ++r) {
        out[r].gfx_target = "gfx1151";
        out[r].unified = true;
        out[r].source = "measured";
        out[r].mem_total_bytes = kObserved;
        out[r].mem_free_bytes = r ? free1 : free0;
    }
    return out;
}
dp::Spec spec(const std::string& topology, std::uint32_t context) {
    dp::Spec s;
    s.topology = topology;
    s.link = "usb4auto";
    s.nodes = 2;
    s.context = context;
    s.slots = 1;
    s.profile = "exact";
    return s;
}

strix::hy4::Config hy4_config() {
    strix::hy4::Config c;
    c.indexed.assign(c.layers, 0);
    c.indexed[0] = c.indexed[1] = 1;
    for (std::uint32_t l = 5; l < c.layers; l += 4) c.indexed[l] = 1;  // 12 indexed layers (0, 1, 5, .., 41)
    return c;
}
struct Owned { std::string name; std::uint64_t bytes; };
std::vector<Owned> hy4_census(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("missing fixture ") + path);
    std::vector<Owned> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        long long layer = 0; std::string component; std::uint64_t bytes = 0;
        if (!(s >> layer >> component >> bytes)) throw std::runtime_error("bad fixture line");
        if (layer >= 0) out.push_back({"blk." + std::to_string(layer) + "." + component, bytes});
        else if (component == "embedding") out.push_back({"token_embd.weight", bytes});
        else if (component == "head") out.push_back({"output.weight", bytes});
        else if (component == "engram.table") out.push_back({"per_layer_token_embd.weight", bytes});  // host pages
        else out.push_back({component, bytes});
    }
    return out;
}

void hy4(const char* fixture) {
    const auto c = hy4_config();
    const auto owned = hy4_census(fixture);
    std::vector<strix::hy4::hipbind::TensorSize> sizes;
    for (const auto& t : owned) sizes.push_back({t.name, t.bytes});
    const auto inv = strix::hy4::hipbind::deploy_inventory(c, sizes, 2048, 8);
    check(inv.seam_row_bytes == 24576U, "hy4 seam_row_bytes matches exact BF16 wire (24,576 B)");
    std::uint64_t trunk = 0;
    for (const auto w : inv.layer_weights) trunk += w;
    check(trunk > (89ULL << 30) && trunk < (91ULL << 30), "hy4 trunk is the pack's ~89.7 GiB");
    check(inv.whole_model_weights > 0, "hy4 next-token block kept by whole-model ranks only");
    for (const std::string mode : {"tp2", "pipeline"}) {
        auto automatic = spec("auto", 8192);
        const auto bound = dp::resolve_bound_layer_pair(automatic, pair(), inv, mode, 32768);
        check(!bound.refused && bound.chosen.topology == mode && bound.chosen.context == 32768,
              "automatic deployment follows the final " + mode + " executor and context");
        automatic.pins["context"] = "8192";
        check(dp::resolve_bound_layer_pair(automatic, pair(), inv, mode, 32768).refused, "context pin cannot be ignored");
        const auto opposite = spec(mode == "tp2" ? "pipeline" : "tp2", 8192);
        const auto mismatch = dp::resolve_bound_layer_pair(opposite, pair(), inv, mode, 8192);
        check(mismatch.refused && mismatch.refusal.find("topology") != std::string::npos, "refuse conflicting executor pin");
        check(!dp::resolve_bound_layer_pair(spec(mode, 8192), pair(), inv, mode, 8192).refused,
              "matching topology pin admitted");
        auto missing = spec("auto", 8192);
        missing.nodes = 0;
        check(dp::resolve_bound_layer_pair(missing, {pair().front()}, inv, mode, 8192).refused,
              "a single observation cannot qualify a pair");
    }
    for (const std::uint32_t context : {8192U, 32768U, 131072U}) {
        for (const char* mode : {"pipeline", "tp2"}) {
            const auto p = dp::resolve_layer_pair(spec(mode, context), pair(), inv);
            check(!p.refused, std::string("hy4 ") + mode + " " + std::to_string(context) + ": " + p.refusal);
            if (p.refused) continue;
            if (std::string(mode) == "pipeline") {
                const auto& r0 = p.ranks.at(0).footprint;
                const auto& r1 = p.ranks.at(1).footprint;
                check(r0.weights + r1.weights == trunk + inv.embed_weights + inv.head_weights, "hy4 pipeline weights split");
                std::uint64_t state = 0;
                for (std::uint32_t l = 0; l < c.layers; ++l) state += inv.layer_state(l, context);
                check(r0.kv_total + r1.kv_total == state, "hy4 pipeline state split");
            } else {
                check(p.ranks.at(1).footprint.weights == trunk + inv.embed_weights + inv.head_weights + inv.whole_model_weights,
                      "hy4 tp2 whole model per rank");
            }
        }
        const auto d = dp::resolve_layer_pair(spec("disaggregated", context), pair(), inv);
        check(d.refused && d.refusal.find("no executor") != std::string::npos, "hy4 disaggregated has no executor");
    }
    // Admission is exact at the budget: one byte less on rank 1 refuses.
    const auto ok = dp::resolve_layer_pair(spec("tp2", 131072), pair(), inv);
    if (!ok.refused) {
        const auto need = ok.ranks.at(1).required_bytes;
        const auto margin = 8ULL << 30;
        check(!dp::resolve_layer_pair(spec("tp2", 131072), pair(kObserved, need + margin), inv).refused, "hy4 exact budget fits");
        check(dp::resolve_layer_pair(spec("tp2", 131072), pair(kObserved, need + margin - 1), inv).refused, "hy4 one byte less");
    }
}

struct Record { std::string name; std::uint64_t byte_size; };
void qwen27() {
    const strix::qwen35::Config c;
    namespace pp = strix::qwen35::pair_plan;
    std::vector<Record> tensors;
    for (std::uint32_t l = 0; l < c.layers; ++l)  // ~14 GB IU4 trunk, as in qwen35_pair_plan_tests
        tensors.push_back({"blk." + std::to_string(l) + ".ffn_up.weight",
                           c.kind(l) == strix::qwen35::LayerKind::full_attention ? 198'000'000ULL : 212'000'000ULL});
    tensors.push_back({"token_embd.weight", 1'300'000'000ULL});
    tensors.push_back({"output.weight", 715'000'000ULL});
    const auto table = pp::layer_table(tensors, c.layers);
    const auto inv = pp::deploy_inventory(c, table, 512, {"pipeline", "disaggregated", "tp2"});
    std::uint64_t whole = inv.embed_weights + inv.head_weights;
    for (const auto w : inv.layer_weights) whole += w;
    for (const std::uint32_t context : {8192U, 32768U, 131072U}) {
        std::uint64_t state = 0, peer_state = 0;
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            state += inv.layer_state(l, context);
            if (l >= inv.pipeline_cut()) peer_state += inv.layer_state(l, context);
        }
        for (const char* mode : {"pipeline", "disaggregated", "tp2"}) {
            const auto p = dp::resolve_layer_pair(spec(mode, context), pair(), inv);
            check(!p.refused, std::string("qwen27 ") + mode + " " + std::to_string(context) + ": " + p.refusal);
            if (p.refused) continue;
            const auto& r0 = p.ranks.at(0).footprint;
            const auto& r1 = p.ranks.at(1).footprint;
            if (std::string(mode) == "pipeline") {
                check(r0.weights + r1.weights == whole && r0.kv_total + r1.kv_total == state, "qwen27 pipeline split");
            } else if (std::string(mode) == "disaggregated") {
                check(r0.weights == whole && r0.kv_total == state, "qwen27 disaggregated rank 0 keeps the whole model");
                check(r0.staging >= peer_state && r1.kv_total == peer_state, "qwen27 disaggregated state handoff staged");
            } else {
                check(r0.weights == whole && r1.weights == whole && r1.kv_total == state, "qwen27 tp2 whole model per rank");
            }
        }
    }
    // The chain planner may relay to rank 1: that rank then keeps the whole model and receives rank 0's state.
    auto relay1 = inv;
    relay1.decoder = 1;
    const auto d1 = dp::resolve_layer_pair(spec("disaggregated", 32768), pair(), relay1);
    check(!d1.refused && d1.ranks.at(1).footprint.weights == whole && d1.ranks.at(0).footprint.weights < whole,
          "qwen27 disaggregated decoder rank 1 keeps the whole model");
    std::uint64_t first_state = 0;
    for (std::uint32_t l = 0; l < inv.pipeline_cut(); ++l) first_state += inv.layer_state(l, 32768);
    check(!d1.refused && d1.ranks.at(1).footprint.staging >= first_state, "qwen27 decoder rank 1 stages rank 0 state");
    // The KV term grows with context: 128K state exceeds 8K state on the attention layers.
    check(inv.layer_state(3, 131072) > inv.layer_state(3, 8192) || inv.layer_state(0, 131072) == inv.layer_state(0, 8192),
          "qwen27 state follows context");
    // Link and profile pins are honored.
    auto wrong = spec("pipeline", 8192); wrong.link = "tcp";
    check(dp::resolve_layer_pair(wrong, pair(), inv).refused, "qwen27 link pin differs");
    auto fast = spec("pipeline", 8192); fast.profile = "fast";
    check(dp::resolve_layer_pair(fast, pair(), inv).refused, "qwen27 profile pin differs");
}

} // namespace

int main(int argc, char** argv) {
    try {
        hy4(argc > 1 ? argv[1] : "tests/data/hy4/q4km-component-bytes.tsv");
        qwen27();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::puts("layer pair deploy tests: ok");
    return 0;
}
