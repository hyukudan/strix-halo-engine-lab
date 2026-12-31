// Inventory success is not numerical qualification. --require-identity rejects
// every open gate. --audit-sources (also implied by --require-identity) checks
// source fingerprints, which force a re-audit after any MiniMax source edit, even
// for new selectors that do not use the shared pure policy header.
#include "minimax/engine/route_identity.hpp"
#include "core/trellis_tile_policy.hpp"
#include "core/trellis_wmma_tile.hpp"
#define STRIX_TRELLIS_WMMA_TILE_LINKED 1 // The test supplies both C hooks below.
#include "core/trellis_wmma_tile_scope.hpp"
#undef STRIX_TRELLIS_WMMA_TILE_LINKED
#include "strix/sparse_select_policy.hpp"
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/rtxpf/fp32_identity.hpp"
#include "strix/session/prefill_session.hpp"
#include "strix/serve/pair_lane_spec.hpp"
#include "moe_core/grouped_policy.hpp"
#include "moe_core/launch_bounds.hpp"
#include <numeric>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" int strix_trellis_set_wmma_tile(int config) noexcept {
    return strix::core::trellis_tile::wmma_tile_override.set(config);
}
extern "C" int strix_trellis_last_wmma_tile() noexcept {
    return strix::core::trellis_tile::wmma_tile_override.applied;
}

namespace {
namespace route = strix::minimax::route;
namespace fs = std::filesystem;
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
struct Selector { const char* id; char category; const char* plan_key; const char* gate; const char* first_op; };
constexpr Selector selectors[] = {
#include "minimax_route_identity_registry.inc"
};
struct Source { const char* path; std::uint64_t hash; };
constexpr Source sources[] = {
#include "minimax_route_identity_sources.inc"
};
std::uint64_t fingerprint(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot read audited source: " + path.generic_string());
    std::uint64_t hash = 14695981039346656037ULL;
    char byte = 0;
    while (input.get(byte)) {
        if (byte == '\r') continue;  // git autocrlf is not a route change
        hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
    }
    require(input.eof(), "source read failed");
    return hash;
}
// Audit scope: every file compiled into, or included by, the MiniMax rank/serve
// targets and the shared session owners that directly implement its request
// lifecycle. HTTP parsing, tokenization, registry, transport and device/core
// libraries remain under their own gates. Recursive rules fail closed on adds.
struct ScopeRule { const char* dir; const char* prefix; bool recursive; const char* why; };
constexpr ScopeRule scope_rules[] = {
    {"cmake/families", "", true, "shared launch, product and service declarations"},
    {"tests/minimax/dspark", "", true, "MiniMax DSpark qualification"},
    {"tools/minimax/dspark/ref", "", true, "MiniMax DSpark reference tools"},
    {"tools/bench/minimax", "", true, "MiniMax HIP qualification and shared identity fixtures"},
    {"tools/bench/cuda/minimax", "", true, "MiniMax CUDA qualification and benchmarks"},
    {"src/minimax", "", true, "strix_minimax_{engine,assets,defaults,session,serve,pfx,dspark,moe_opt_hip,model_description}"},
    {"src/moe_core", "", true, "shared MoE device core included by the MiniMax engine kernels"},
    {"src/cuda/models/minimax", "", true, "MiniMax RTX prefill (CUDA backend, was src/minimax/rtxpf/cuda)"},
    {"src/xport", "", true, "strix_xport INTERFACE linked by strix_minimax_engine (xfer)"},
    {"include/strix/minimax", "", true, "public headers of the strix_minimax_* libraries"},
    {"include/strix/session", "", true, "shared contracts and storage APIs consumed by MiniMax"},
    {"include/strix/serve", "session_runtime", false, "shared SessionRuntime API consumed by MiniMax"},
    {"include/strix/serve", "cohort_", false, "shared cohort scheduler and request state APIs"},
    {"src/serve", "cohort_", false, "shared cohort scheduler and request state"},
    {"src/session", "", true, "shared queue, storage, backend and prefix owners used by MiniMax"},
    {"apps", "minimax_", false, "strix-minimax-rank / strix-minimax-serve mains"},
    {"src", "minimax_", false, "strix_minimax_msa (minimax_msa.cpp, minimax_moe.cpp)"},
    {"src", "hip_minimax_", false, "strix_minimax_msa_hip"},
    {"include/strix", "minimax_", false, "headers of strix_minimax_msa"},
    {"include/strix", "hip_minimax_", false, "headers of strix_minimax_msa_hip"},
    {"src", "bp_codec.", false, "compiled directly into strix-minimax-rank"},
    {"include/strix", "bp_codec.", false, "header of bp_codec.cpp"},
};
constexpr const char* exact_scope_files[] = {
    "include/strix/serve/adaptive_cluster.hpp", "src/serve/adaptive_cluster.cpp",
    "include/strix/serve/cluster_handoff.hpp", "src/serve/cluster_handoff.cpp",
    "include/strix/serve/cache_retention.hpp",  // included by the shared engine contract
    "include/strix/serve/co_forward_policy.hpp",
    "include/strix/serve/decode_route.hpp",
    "include/strix/pair/control_channel.hpp",
    "include/strix/pair/prefill_group.hpp",
    "include/strix/pair/replicated_state.hpp",
    "include/strix/pair/state_owners.hpp",
    "include/strix/serve/fixed_kv_cohort.hpp",
    "include/strix/serve/forward_graphs.hpp",
    "include/strix/serve/logit_transform_selection.hpp",
    "include/strix/serve/thinking_budget.hpp",
    "include/strix/token_penalties.hpp",
    "include/strix/msvc_math_builtins.hpp",
    "include/strix/serve/pair_lane_spec.hpp",
    "include/strix/serve/pair_sampling.hpp",
    "include/strix/serve/prefill_group.hpp",
    "include/strix/serve/proposal_depth.hpp",
    "include/strix/serve/tail_round_depth.hpp",
    "include/strix/serve/speculation_grant.hpp",
    "include/strix/serve/replicated_cohort.hpp",
    "include/strix/serve/slot_windows.hpp",
    "src/spec/dspark/device/markov_cand_kernels.hpp",
    "include/strix/spec/dspark/markov_cand_gate.hpp",  // included by markov_cand_kernels.hpp
    "include/strix/spec/dspark/output_split.hpp",      // included by src/minimax/dspark/hip_minimax_dspark.hpp
    "src/spec/dspark/markov_wave_dot.hpp",
    "include/strix/qwen35/mtp/mtp_draft_discovery.hpp",
    "include/strix/spec/draft/drafter_discovery.hpp",
    "include/strix/spec/draft/dual_sam_policy.hpp",
    "include/strix/spec/draft/speculation_default.hpp",
    "include/strix/spec/verify/draft_verify_runner.hpp",
    "include/strix/spec/verify/linear_verify_step.hpp",
    "include/strix/spec/verify/row_rule.hpp",
    "src/spec/verify/row_rule.cpp",
    "src/ernie/hip/dspark/ernie_dspark_binding.hpp",
    "src/ernie/hip/dspark/ernie_dspark_device.hpp",
    "src/spec/dspark/device/markov_cand_hinges.hpp",    // included by ernie_dspark_device.hpp
    "include/strix/spec/dspark/markov_cand_plan.hpp",   // included by ernie_dspark_device.hpp
    "src/spec/dspark/device/tap_mean_device.hpp",
    "include/strix/spec/lookup/consensus_copy.hpp",
    "src/spec/lookup/consensus_copy.cpp",
    "include/strix/spec/lookup/context_proposer.hpp",
    "src/spec/lookup/context_proposer.cpp",
    "include/strix/spec/lookup/index.hpp",
    "src/spec/lookup/index.cpp",
    "include/strix/spec/suffix_automaton.hpp",
    "src/spec/lookup/suffix_automaton.cpp",
    "include/strix/spec/selector/drafting.hpp",
    "src/spec/selector/drafting.cpp",
    "include/strix/spec/lane/draft_width.hpp",
    "include/strix/spec/lane/propose_round.hpp",
    "include/strix/spec/lane/round_depth.hpp",
    "src/serve/cohort_decode.cpp",
    "include/strix/serve/mixed_prompt_windows.hpp",  // included by cohort_decode.hpp

    "src/core/cycle_pack.hip", "src/core/embed_splice.hip",
    // PackReader exposes the queue interface. Its file-backed implementation
    // still owns direct I/O and worker/staging defaults in the native build.
    "src/core/weight_file_source.hpp", "src/core/weight_load_queue.hpp",
    "src/core/trellis_tile_policy.hpp",
    "src/core/trellis_wmma_tile.hpp", "src/core/trellis_wmma_tile_scope.hpp",
    "include/strix/prefill_headless.hpp",
    "include/strix/pinned_host.hpp", "include/strix/lever.hpp", "src/dist_communicator.cpp",
    // The MoE input transforms and their local helpers moved out of moe_core.
    "src/hip/weight/trellis_sources.hpp",
    "src/core/fma_rows_chunked.hpp", "src/core/fma_rows_chunked_view.hpp", "src/core/pointwise.hpp",
    // Product selection and the service registration moved out of the root
    // build and session fragment. The rank CLI shares its numeric parser.
    "cmake/StrixModelFamilies.cmake", "cmake/StrixCli.cmake",
    "cmake/StrixSession.cmake", "cmake/StrixServeSources.cmake",
    "include/strix/model_binding.hpp", "src/cli/cli.cpp",
    "include/strix/option_value.hpp", "include/strix/core/parse_number.hpp", "src/core/dense_linear.hpp",
    "include/strix/serve/sampling_cli.hpp", "include/strix/token_sampling.hpp",
    "include/strix/spec/verify/row_rule.hpp", "include/strix/serve/engine.hpp",
    "src/serve/engine.cpp", "src/serve/session_runtime.cpp",
    "include/strix/serve/skeleton_orchestrator.hpp", "src/serve/skeleton_orchestrator.cpp",
    "include/strix/serve/replicated_cohort.hpp", "src/serve/replicated_cohort.cpp",
    "include/strix/dist/block_partials.hpp", "include/strix/dist/deadline.hpp", "include/strix/weight/shard_integrity.hpp",
    "include/strix/weight/admission.hpp", "src/weight/model_binding.cpp",
    "src/weight/adapters/minimax.cpp", "src/weight/adapters/schema.hpp",
    "src/weight/posix_read.hpp", "src/weight/readers/pack_integrity.hpp",
    "src/weight/readers/pack_safetensors.hpp", "src/weight/readers/posix_safetensors.hpp",
    "include/strix/model_data/minimax_m3_1_flash.hpp", "models/minimax-m3.1-flash.toml",
    "include/strix/pair/tp_binding.hpp",
    "include/strix/spec/lane/lane_speculation.hpp", "src/spec/lane/lane_speculation.cpp",
    "include/strix/spec/selector/arm_selector.hpp", "include/strix/spec/block/block_drafter.hpp",
    "include/strix/spec/selector/block_setup.hpp", "include/strix/spec/verify/greedy_prefix.hpp",
    "include/strix/spec/verify/pair_round.hpp", "src/spec/selector/arm_selector.cpp", "src/spec/block/block_drafter.cpp"};
void source_coverage(const fs::path& source_root = fs::path(STRIX_ROUTE_SOURCE_DIR)) {
    const fs::path root = source_root;
    std::set<std::string> found, expected;
    found.insert("CMakeLists.txt");  // build-time arithmetic/addressing switches
    for (const auto* path : exact_scope_files) found.insert(path);
    const auto take = [&](const fs::directory_entry& entry, const ScopeRule& rule) {
        if (entry.is_regular_file() && entry.path().filename().generic_string().starts_with(rule.prefix))
            found.insert(entry.path().lexically_relative(root).generic_string());
    };
    for (const auto& rule : scope_rules) {
        require(fs::is_directory(root / rule.dir), std::string("audit scope directory missing: ") + rule.dir);
        if (rule.recursive)
            for (const auto& entry : fs::recursive_directory_iterator(root / rule.dir)) take(entry, rule);
        else
            for (const auto& entry : fs::directory_iterator(root / rule.dir)) take(entry, rule);
    }
    std::string stale;
    for (const auto& source : sources) {
        require(expected.insert(source.path).second, "duplicate source receipt");
        if (!fs::is_regular_file(root / source.path) || fingerprint(root / source.path) != source.hash)
            stale += "\n  stale receipt: " + std::string(source.path);
    }
    std::string drift;
    for (const auto& path : found)
        if (!expected.contains(path)) drift += "\n  untracked in-scope: " + path;
    for (const auto& path : expected)
        if (!found.contains(path)) drift += "\n  receipt outside scope: " + path;
    require(stale.empty() && drift.empty(), "UNCOVERED source receipt/census drift; audit selectors before updating receipt" + stale + drift);
}
const Selector& allow(std::string_view id) {
    for (const auto& selector : selectors) if (id == selector.id) return selector;
    throw std::runtime_error("UNCOVERED selector: " + std::string(id));
}
void gated_difference(std::string_view id, const std::string& op) {
    const auto& entry = allow(id);
    require(std::string_view(entry.plan_key).size() != 0 && std::string_view(entry.gate).size() != 0,
            "missing explicit plan/gate");
    std::cout << (entry.category == 'c' ? "IDENTITY_FAILURE " : "GATED_EQUIVALENCE ")
              << id << " first_divergent_op=" << op << " plan_key=" << entry.plan_key << " gate=" << entry.gate << '\n';
}
using Tuple = std::array<unsigned, 4>;
void compare_tuple(std::string_view id, const Tuple& alone, const Tuple& together) {
    if (alone == together) return;
    // Every physical tactic change needs an explicit entry, even when the
    // arithmetic equivalence has a construction proof or an existing GPU gate.
    const auto& entry = allow(id);
    require(std::string_view(entry.plan_key).size() != 0 && std::string_view(entry.gate).size() != 0,
            "UNCOVERED route tuple difference");
}
struct Row { std::uint32_t slot; std::uint64_t pos; };
void tight_moe_grids() {
    namespace mc = strix::moe_core;
    require(route::moe_grid_mode(nullptr) == 1U && route::moe_grid_mode("1") == 1U &&
            route::moe_grid_mode("0") == 0U && route::moe_grid_mode("2") == 2U, "grid selector");
    for (unsigned n = 1; n <= 8U; ++n) {
        const auto old = mc::decode_grid_rows(n, 4, 32, true, false);
        const auto skip = mc::decode_grid_rows(n, 4, 32, true, true);
        require(old.slots == skip.slots && skip.standalone_gate_up == 4U * n, "standalone slot cut");
        compare_tuple("decode-moe-standalone-grid", {old.standalone_gate_up,old.slots,0,0},
                      {skip.standalone_gate_up,skip.slots,0,0});
    }
    using Planner = mc::GroupedQueueGrids<128, 5, 24, 48>;
    Planner planner;
    // Replay the incumbent single-chunk envelope from the actual route policies.
    const auto adaptive = [](unsigned rows, unsigned, unsigned) {
        Planner::Grids grid{};
        for (unsigned n = 1; n <= rows; ++n) {
            const auto fit = route::mtfit(n);
            if (!fit.remainder) continue;
            const auto c = fit.tail_class;
            for (unsigned bits : {3U,4U,5U,6U,8U}) {
                grid[c] = std::max(grid[c], 129U * 24U * route::gemm_splits(6144,1536,bits,n));
                grid[c+8U] = std::max(grid[c+8U], 129U * 48U * route::gemm_splits(1536,6144,bits,n));
            }
        }
        grid[7] += 24U * (5U * rows / 113U);
        grid[15] += 48U * (5U * rows / 113U);
        return grid;
    };
    constexpr unsigned rows = 4096;
    const auto plan = [&](auto order, bool trim) { return planner.plan(rows, 1, 1, order, trim, adaptive); };
    const auto old = plan(mc::kGroupedSingleChainContract, false);
    const auto tight = plan(mc::kGroupedSingleChainContract, true);
    require(plan(mc::kGroupedAdaptiveContract, true) == old && plan(mc::kGroupedSingleChainContract, true) == tight,
            "a load-time decline or rebind at the same shape must rebuild the grids");
    const auto totals = [](const Planner::Grids& g) -> Tuple {
        return {std::accumulate(g.begin(), g.begin()+8, 0U), std::accumulate(g.begin()+8, g.end(), 0U), 0U, 0U};
    };
    require(totals(old) == Tuple{103416,76800,0,0} && totals(tight) == Tuple{26016,52032,0,0}, "T4096 grids");
    compare_tuple("prefill-moe-single-chain-grid", totals(old), totals(tight));
    for (unsigned n = 1U; n <= (1U << 20U); ++n) {
        const auto fit = route::mtfit(n);
        require(113U * (fit.main + unsigned(fit.remainder && fit.tail_class == 7U)) <= n &&
                (!fit.remainder || 16U * fit.tail_class < fit.remainder), "queue class lower bound");
    }
}
void decode_moe_selectors() {
    for (unsigned n : {7U, 8U})
        for (unsigned u : {24U, 25U, 26U, 32U})
            for (unsigned s = 0; s <= u; ++s) {
                // U distinct experts: S degree-one, others degree>=2, total degree 4N.
                // Reused experts can occupy at most N rows (top-four IDs distinct per row).
                if (u > 4 * n || 2 * u - s > 4 * n || s + (u - s) * n < 4 * n) continue;
                for (bool enabled : {false, true}) {
                    require(route::moe_interleave(n, enabled) == (enabled && n == 8), "interleave N7/8");
                    compare_tuple("decode-moe-interleave", {0,0,0,0},
                                  {route::moe_interleave(n, enabled) ? 1U : 0U,0,0,0});
                    for (bool shared : {false, true})
                        for (unsigned slot_rows : {1U, 2U, n})
                            for (unsigned bits : {3U, 5U})
                                for (bool wide : {false, true})
                                    for (unsigned waves : {4U, 8U})
                                        for (unsigned depth : {4U, 8U, 12U}) {
                                            const bool expected = enabled && n == 8 && u >= 25 && s >= 18 &&
                                                !shared && slot_rows == 1 && bits == 3 && !wide && waves == 4 && depth == 4;
                                            const bool got = route::moe_single_reader(enabled, n, u, s, shared,
                                                                                     slot_rows, bits, wide, waves, depth);
                                            require(got == expected, "singleton N/U/S/slot/K/wide/W/depth admission");
                                            compare_tuple("decode-moe-singleton", {0,0,0,0}, {got ? 1U : 0U,0,0,0});
                                        }
                }
            }
    // Down partials + ordered finish: mode 1 only at the measured B4 wide W4 Depth4 regime, mode 2 everywhere.
    for (unsigned mode : {0U, 1U, 2U})
        for (unsigned n = 1; n <= 8; ++n)
            for (bool wide : {false, true})
                for (unsigned waves : {4U, 8U})
                    for (unsigned depth : {4U, 8U, 12U}) {
                        const bool got = route::moe_down_split(mode, n, wide, waves, depth);
                        require(got == (mode == 2 || (mode == 1 && n == 4 && wide && waves == 4 && depth == 4)),
                                "down split N/wide/W/depth admission");
                        compare_tuple("decode-moe-down-split", {0,0,0,0}, {got ? 1U : 0U,0,0,0});
                    }
    for (unsigned n = 0; n <= 9; ++n)
        for (unsigned u = 0; u <= 4 * n; ++u)
            for (unsigned s = 0; s <= u; ++s) {
                const bool expected = n >= 5 && n <= 8 && 8 * u >= 25 * n && 8 * s >= 18 * n;
                require(route::moe_single_reader(2, n, u, s, false, 1, 3, false, 4, 4) == expected &&
                        !route::moe_single_slot(n, u, s, true, 1, 2) &&
                        !route::moe_single_slot(n, u, s, false, 2, 2), "partial singleton density and bounds");
            }
    require(!route::moe_single_slot(8, 24, 16, false, 1) &&
            route::moe_single_slot(8, 25, 18, false, 1) &&
            !route::moe_single_slot(8, 25, 17, false, 1) &&
            route::moe_single_slot(8, 26, 20, false, 1), "singleton feasible S and threshold boundaries");
}
void decode_and_verify() {
    decode_moe_selectors();
    // Row zero is the same token at the same position in every companion set.
    for (unsigned n = 1; n <= 8; ++n) {
        std::vector<Row> rows;
        for (unsigned r = 0; r < n; ++r) rows.push_back({r, r == 0 ? 1000ULL : 9000ULL + r});
        const auto layout = route::step_layout(std::span<const Row>(rows));
        require(layout.seqs == n && layout.rows_per_seq == 1, "decode layout");
        for (auto& row : rows) row.slot = 7;  // DSpark R=1..8, consecutive positions
        for (unsigned r = 0; r < n; ++r) rows[r].pos = 1000ULL + r;
        const auto verify = route::step_layout(std::span<const Row>(rows));
        require(verify.seqs == 1 && verify.rows_per_seq == n, "verify layout");
        const auto index = route::index_route(n, 0, 2, 0);
        require(index.ring == (n == 1 ? 32U : 16U) && index.rows_per_wave == (n > 2 ? 2U : 0U) &&
                !index.lds && !index.tiled, "index projection route");
        require(route::wide_for(n, 2) == (n >= 2 && n <= 4), "wide decode route");
        for (bool dense : {false, true})
            for (std::uint64_t pos : {std::uint64_t{2047}, std::uint64_t{8190}, std::uint64_t{8191}, std::uint64_t{131071}}) {
                const bool attend = route::attend_n2_sparse(layout.seqs, layout.rows_per_seq, dense, pos);
                require(attend == (!dense && n == 2 && pos >= 8191), "attend N2/W1 sparse >= 8K grid");
                require(!route::attend_n2_sparse(verify.seqs, verify.rows_per_seq, dense, pos),
                        "verify windows keep the default attend");
                compare_tuple("decode-attend-grid", {0,0,0,0}, {attend ? 1U : 0U,0,0,0});
            }
        for (bool enabled : {false, true})
            for (bool dense : {false, true})
                for (std::uint64_t pos : {std::uint64_t{8191}, std::uint64_t{16382}, std::uint64_t{16383}, std::uint64_t{131071}}) {
                    const bool once = route::select_once(enabled, n, dense, pos);
                    require(once == (enabled && !dense && n >= 4 && pos >= 16383), "selection once: sparse >= 4 rows, >= 16K");
                    compare_tuple("decode-select-once", {0,0,0,0}, {once ? 1U : 0U,0,0,0});
                }
        compare_tuple("index-proj", {32,0,0,0}, {index.ring,index.rows_per_wave,0,0});
        compare_tuple("decode-wide", {0,0,0,0}, {route::wide_for(n, 2) ? 1U : 0U,0,0,0});
        for (const auto& shape : std::array<std::array<unsigned, 3>, 8>{{
                 {6144, 4096, 3}, {6144, 256, 1}, {4096, 6144, 1}, {6144, 6144, 2},
                 {6144, 12288, 2}, {12288, 6144, 1}, {6144, 99840, 1}, {1536, 6144, 1}}}) {
            const int chosen = route::scheduled_linear_version(shape[0], shape[1], shape[2], n);
            require(chosen == 4 || chosen == 8 || chosen == 9 || chosen == 10, "uncovered linear version");
            if (chosen != route::scheduled_linear_version(shape[0], shape[1], shape[2], 1))
                require(allow("decode-linears").category == 'a', "missing linear equivalence gate");
        }
    }
    const std::array<Row, 3> mixed{{{0, 1000}, {0, 1001}, {1, 3000}}};
    require(route::step_layout(std::span<const Row>(mixed)).seqs == 0, "mixed-slot fallback");
    gated_difference("decode-layout", "MSA fused attend -> per-row K1-K4 (mixed slots)");
    const std::array<Row, 1> alone{{{0, 2047}}};
    const std::array<Row, 2> companions{{{0, 2047}, {1, 2048}}};
    constexpr strix::sparse_select::Geometry mm_sparse{128, 16, true};
    const auto pos_of = [](const Row& row) { return row.pos; };
    require(strix::sparse_select::step_selection_is_identity(mm_sparse, std::span<const Row>(alone), pos_of) &&
            !strix::sparse_select::step_selection_is_identity(mm_sparse, std::span<const Row>(companions), pos_of),
            "dense/sparse companion boundary");
    gated_difference("msa-dense", "MSA dense -> sparse entry (row at 2047; companion at 2048)");
    gated_difference("index-proj", "index proj ring32 -> ring16, row-pair scheduling");
    gated_difference("decode-wide", "router_shared/gate_up wide columns at N2..4");
}
void prefill_cuts() {
    // Mode 10 changes physical ownership only; native qualification stays open.
    const auto& inblock = allow("prefill-msa-inblock");
    require(inblock.category == 'a' && std::string_view(inblock.gate).find("UNCOVERED") != std::string_view::npos,
            "in-block native gate must remain explicit until qualified");
    compare_tuple("prefill-msa-inblock", {8, 16, 1, 1}, {10, 1, 0, 0});
    gated_difference("prefill-msa-inblock", "global chunk partials+ticket tail -> register history+in-block ordered combine");
    // The production group builder sees the same row's four expert IDs, while
    // all companion rows either share expert 3 or avoid it.
    for (unsigned n : {1U,2U,4U,8U,9U,15U,16U,17U,31U,32U,33U,63U,64U,65U,127U,128U,129U,255U,256U,257U}) {
        for (bool sharing : {false, true}) {
            std::vector<std::uint32_t> ids(std::size_t{n} * 4);
            for (unsigned r = 0; r < n; ++r) {
                ids[std::size_t{r} * 4] = r == 0 || sharing ? 3U : 5U;
                for (unsigned k = 1; k < 4; ++k) ids[std::size_t{r} * 4 + k] = 20U + k;
            }
            const auto groups = route::expert_rows(ids, n, 128, 4);
            const auto occupancy = static_cast<unsigned>(groups[3].size());
            require(occupancy == (sharing ? n : 1U) && groups[3].front() == 0, "companion group occupancy");
            compare_tuple("prefill-routed-split", {16,0,0,0}, {route::gemm_splits(6144,1536,4,occupancy),0,0,0});
            compare_tuple("prefill-tile", {16,0,0,0}, {route::gemm_tile_rows(6144,1536,4,occupancy),0,0,0});
            compare_tuple("prefill-mt", {1,0,0,0}, {route::mt_of_class(route::mt_class(occupancy)),0,0,0});
            const auto fit = route::mtfit(occupancy);
            require(fit.main * 128 + fit.remainder == occupancy && fit.tail_class < 8, "mtfit coverage");
        }
    }
    bool rejected = false;
    try { (void)route::expert_rows(std::array<std::uint32_t, 1>{128}, 1, 128, 1); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "out-of-range expert must fail closed");
    // Same row stays in the suffix; simulated cache cuts only change the call's
    // occupancy. There is no prefix-cache implementation in the current server.
    for (unsigned boundary : {8U, 16U, 32U, 64U, 128U, 256U, 2048U, 4096U}) {
        for (unsigned count : {boundary - 1, boundary, boundary + 1}) {
            const auto got = route::unit_rows(1, boundary, count);
            require(got == std::min(boundary, count), "unit cut");
            require(route::mt_of_class(route::mt_class(count)) <= 8, "MT bucket");
            for (unsigned bits : {3U, 4U, 5U, 6U, 8U})
                for (const auto& shape : std::array<std::array<unsigned, 2>, 7>{{
                         {6144,1536}, {1536,6144}, {4096,1024}, {5120,2304},
                         {5120,1280}, {1280,32768}, {8192,5120}}}) {
                    const auto splits = route::gemm_splits(shape[0], shape[1], bits, count);
                    const auto tile = route::gemm_tile_rows(shape[0], shape[1], bits, count);
                    require(splits > 0 && splits <= shape[0] / 16 && (tile == 16 || tile == 64), "GEMM tuple");
                }
        }
    }
    for (const char* id : {"prefill-routed-split", "prefill-shared-split"}) {
        const unsigned reference = route::gemm_splits(6144, 1536, 4, 1);
        unsigned first = 0;
        for (unsigned count = 2; count <= 4097; ++count)
            if (route::gemm_splits(6144, 1536, 4, count) != reference) { first = count; break; }
        require(reference == 16 && first == 9 && route::gemm_splits(6144, 1536, 4, first) == 8,
                "split divergence changed; re-audit first operation");
        gated_difference(id, "L3 gate/up WMMA k-tile24: split1 reset vs split0 continuation (group rows1->9, S16->8)");
    }
    namespace tile = strix::core::trellis_tile;
    require(tile::select(2047, tile::kAuto) == 7 && tile::select(2048, tile::kAuto) == 1 &&
            tile::select(2049, tile::kAuto) == 1, "K/V auto boundary");
    require(tile::select(4096, 7) == 7 && tile::select(4096, tile::kOff) == tile::kOff, "explicit K/V tiles win");
    constexpr auto tile_control = "STRIX_MM_AB_KVTILE";
    const auto arms = tile::parse_arms("auto,7", tile_control);
    const auto legacy_arms = tile::parse_arms("1", tile_control);
    require(arms.a == tile::kAuto && arms.b == 7 && legacy_arms.a == tile::kOff && legacy_arms.b == 1,
            "K/V A/B arm parsing");
    for (const char* invalid : {"", "-1", "auto,", "auto,auto", "off,off", "1,7,8", "2147483648"}) {
        bool tile_rejected = false;
        try { (void)tile::parse_arms(invalid, tile_control); } catch (const std::invalid_argument&) { tile_rejected = true; }
        require(tile_rejected, std::string("invalid K/V A/B mode accepted: ") + invalid);
    }
    struct Config { int bn; };
    constexpr Config configs[] = {{128}, {128}, {64}, {64}, {128}, {128}, {256}, {128}};
    auto& override = tile::wmma_tile_override;
    require(override.requested == tile::kOff, "Wmma override initially off");
    {
        const tile::WmmaTileScope outer(1);
        require(override.compatible(2048, 256, configs) == 1 && outer.applied() == -1, "Wmma override starts unobserved");
        override.applied = 1;
        require(outer.applied() == 1, "Wmma launch receipt");
        try {
            const tile::WmmaTileScope inner(6);
            require(inner.applied() == -1 && override.compatible(2048, 384, configs) == -1 &&
                    override.compatible(2048, 512, configs) == 6, "Wmma tile column admission");
            require(override.compatible(8, 512, configs) == -1, "Wmma override excludes GEMV rows");
            throw std::runtime_error("unwind");
        } catch (const std::runtime_error& e) {
            require(std::string_view(e.what()) == "unwind", e.what());
        }
        require(override.requested == 1 && outer.applied() == -1, "Nested Wmma override restored on unwind");
    }
    require(override.requested == tile::kOff && override.compatible(4096, 256, configs) == -1, "Wmma override restored off");
    {
        const tile::WmmaTileScope unsupported(8);
        require(unsupported.applied() == -1 && override.compatible(4096, 256, configs) == -1, "Unsupported Wmma tile");
    }
    const tile::Witness before{3, 3};
    auto after = before;
    require(before.verifies(tile::kOff, after) && !before.verifies(tile::kAuto, after), "K/V no-op arm");
    after.observe(7, 7, 7);
    require(before.verifies(7, after) && !before.verifies(tile::kOff, after), "K/V observed pair");
    after.observe(7, 7, 1);
    require(!before.verifies(7, after), "K/V partial tile activation");
    for (unsigned rows : {15U, 16U, 17U}) {
        const unsigned nw = (rows + 15) / 16;
        const auto dense = route::dense_windows(2040, rows, nw, 16, 2048);
        require(dense == 0, "straddling dense window");
    }
    for (std::uint64_t cut : {127ULL,128ULL,129ULL,2047ULL,2048ULL,2049ULL,4095ULL,4096ULL,4097ULL}) {
        // Logical last row is fixed at 8192; each suffix is planned afresh using
        // actual unit/occupancy selectors. Its original plan must be retained.
        const auto remaining = static_cast<std::size_t>(8193ULL - cut);
        const auto rows = route::unit_rows(1, 4096, remaining);
        compare_tuple("prefill-unit-cuts", {4096,0,0,0}, {static_cast<unsigned>(rows),0,0,0});
    }
    require(route::dense_windows(2040, 8, 1, 16, 2048) == 1, "dense tail window");
    for (unsigned budget : {1U, 7U, 60U}) {
        unsigned layer = 0;
        std::vector<unsigned> history;
        while (layer < 60) {
            const unsigned end = route::layer_end(layer, budget, 60);
            while (layer < end) history.push_back(layer++);
        }
        require(history.size() == 60 && history.front() == 0 && history.back() == 59, "resume layer history");
    }
    // Nesting changes retained addresses/ownership, never the original prompt or expert-group shape.
    for (unsigned rows : {1U, 8U, 183U, 512U})
        require(route::unit_rows(1, 4096, rows) == rows, "nested original one-chunk shape");
    compare_tuple("prefill-nest", {0,4096,443,183}, {1,4096,443,183});
    gated_difference("prefill-nest", "activation/cache-table bank and slot binding; original row/group arithmetic retained");
    require(strix::minimax::rtxpf::tile_rows_for(95, 1) == 64 &&
            strix::minimax::rtxpf::tile_rows_for(96, 1) == 128, "FP32 tile policy");
    std::vector<strix::minimax::rtxpf::F32Job> jobs{{nullptr,nullptr,nullptr,6144,1536,4,129,0,0}}, tails;
    std::uint32_t tiles = 0;
    require(strix::minimax::rtxpf::split_tails(jobs, tails, tiles) == 12 && jobs[0].rows == 128 &&
            tails.size() == 1 && tails[0].row_begin == 128 && tiles == 12, "FP32 independent tail chains");
    require(!route::fp32_profile(nullptr) && route::fp32_profile("fp32"), "arithmetic profile selector");
    require(route::append_rows(31) == 8 && route::append_rows(32) == 32 && route::append_rows(33) == 32,
            "deferred append boundary");
    compare_tuple("draft-append", {8,0,0,0}, {static_cast<unsigned>(route::append_rows(32)),0,0,0});
}
// Contract check. The host route fixture evaluates the engine branches and launch planners.
void fixed_split_default() {
    using namespace strix::minimax::defaults;
    namespace mc = strix::moe_core;
    const Lookup empty = [](const char*) -> const char* { return nullptr; };
    // The default resolves to the invariant contract: S = 1 whatever the adaptive policy would choose.
    const auto& order = mc::resolve_grouped_order(linear_order(empty).c_str());
    require(linear_order(empty) == "invariant" && order.invariant(), "default prefill order must be invariant");
    for (unsigned rows : {1U, 2U, 8U, 9U, 16U, 17U, 96U, 97U, 256U, 1024U, 4096U}) {  // expert occupancy or chunk/max_rows
        for (unsigned bits : {4U, 5U, 6U}) {
            const unsigned adaptive = route::gemm_splits(6144, 1536, bits, rows);
            require(order.gate.resolve(adaptive) == 1 && order.up.resolve(adaptive) == 1 && order.down.resolve(adaptive) == 1,
                    "routed/shared gate/up/down split must not follow occupancy or max_rows under the default");
        }
    }
    require(!mc::resolve_grouped_order("adaptive").invariant() &&
            mc::resolve_grouped_order("adaptive").gate.resolve(route::gemm_splits(6144, 1536, 4, 1)) == 16 &&
            mc::resolve_grouped_order("adaptive").gate.resolve(route::gemm_splits(6144, 1536, 4, 9)) == 8,
            "adaptive stays the explicit rows-dependent lever");
}
void config_receipts() {
    using namespace strix::minimax::defaults;
    const Lookup empty = [](const char*) -> const char* { return nullptr; };
    const Lookup baseline_env = [](const char* key) -> const char* {
        return std::string_view(key) == kBaselineEnv ? "1" : nullptr;
    };
    const auto wide_serve = parse_cli("serve", {"MODEL", "--slots", "32", "--dspark-mode", "on"});
    for (const char* arm : {"1", "plain"}) {
        const Lookup wide_env = [arm](const char* key) -> const char* {
            if (std::string_view(key) == "STRIX_MM_SERVE_LANE_SPEC") return arm;
            if (std::string_view(key) == "STRIX_MM_SERVE_DSPARK_INFLIGHT") return "32";
            return nullptr;
        };
        const auto config = effective_config(wide_serve, wide_env);
        const bool plain = std::string_view(arm) == "plain";
        require(config.find(plain ? "serve.lane_spec=plain\n" : "serve.lane_spec=on\n") != std::string::npos &&
                    config.find(plain ? "serve.dspark_inflight=0\n" : "serve.dspark_inflight=32\n") != std::string::npos,
                "32-slot serve prints the same DSpark admission policy as runtime");
    }
    {
        namespace sv = strix::serve;
        auto pair = parse_cli("serve", {"MODEL", "--slots", "4", "--dspark-mode", "on", "--dspark", "DRAFT"});
        std::map<std::string, std::string> options;
        const Lookup env = [&](const char* key) -> const char* {
            const auto it = options.find(key);
            return it == options.end() ? nullptr : it->second.c_str();
        };
        const auto defaults = effective_config(pair, empty);
        require(defaults.find("serve.lane_spec_policy=regime\n") != std::string::npos &&
                defaults.find("serve.dspark_inflight=4\n") != std::string::npos &&
                defaults.find("serve.dspark_grouped=1\n") != std::string::npos,
                "MiniMax serving defaults admit lane speculation with grouped drafts");
        for (const char* lane : {"0", "plain", "1"}) {
            options = {{"STRIX_MM_SERVE_LANE_SPEC", lane}};
            require(effective_config(pair, env).find("serve.lane_spec_reason=") == std::string::npos,
                    "an explicit MiniMax lane mode under the default regime records no regime decline");
        }
        options = {{sv::kPairLaneSpecRegimeEnv, "0"}, {sv::kDrafterInflightEnv, "0"}};
        const auto legacy = effective_config(pair, env);
        require(legacy.find("serve.lane_spec=") == std::string::npos &&
                legacy.find("serve.dspark_inflight=8\n") != std::string::npos,
                "explicit OFF restores the legacy lane policy and model context cap");
        options[sv::kPairLaneSpecRegimeEnv] = "1";
        options[sv::kDrafterInflightEnv] = "2";
        const auto on = effective_config(pair, env);
        require(on.find("serve.lane_spec_policy=regime\n") != std::string::npos &&
                on.find("serve.dspark_inflight=2\n") != std::string::npos,
                "the explicit MiniMax regime and context cap use the same startup resolver");
        pair.slots = 1U;
        const auto singleton = effective_config(pair, env);
        require(singleton.find("serve.lane_spec=") == std::string::npos &&
                singleton.find("serve.lane_spec_reason=native-single-slot\n") != std::string::npos &&
                singleton.find("serve.drafter_inflight_cap_reason=native-single-slot\n") != std::string::npos,
                "both controls preserve MiniMax native C1");
        pair.slots = 4U;
        options["STRIX_MM_SERVE_COHORT"] = "0";
        require(effective_config(pair, env).find("serve.lane_spec_reason=cohort-disabled\n") != std::string::npos,
                "regime preserves an explicit native route");
        options.erase("STRIX_MM_SERVE_COHORT");
        options["STRIX_MM_SERVE_LANE_SPEC"] = "plain";
        require(effective_config(pair, env).find("serve.lane_spec_reason=explicit-lane-spec\n") != std::string::npos,
                "explicit MiniMax lane mode takes precedence over opt-in default");
        options.erase("STRIX_MM_SERVE_LANE_SPEC");
        pair.dspark_dir.clear();
        require(effective_config(pair, env).find("serve.lane_spec_reason=drafter-assets-missing\n") != std::string::npos,
                "a missing drafter keeps the existing lane policy");
        pair.dspark_mode = "off";
        require(effective_config(pair, env).find("serve.lane_spec_reason=drafter-disabled\n") != std::string::npos,
                "server draft opt-out keeps the existing lane policy");
        pair.dspark_mode = "auto";
        pair.dspark_dir = "DRAFT";
        pair.dspark_prior = "unqualified-v1";
        require(effective_config(pair, env).find("serve.lane_spec_reason=drafter-disabled\n") != std::string::npos,
                "the unqualified automatic prior cannot select a new lane policy");
    }
    for (const char* asked : {static_cast<const char*>(nullptr), "", "adaptive", "invariant"}) {
        const Lookup order_env = [asked](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_MMX_PF_ORDER" ? asked : nullptr;
        };
        const auto config = effective_config(Cli{}, order_env);
        require(config.find(std::string("STRIX_MMX_PF_ORDER.requested=") +
                            (asked ? asked : "default") + "\n") != std::string::npos,
                "requested chunk order inspection");
        // Unset resolves the pf_order table default (invariant); an empty value is explicit and stays adaptive.
        const bool invariant = !asked || std::string_view(asked) == "invariant";
        require(config.find(std::string("STRIX_MMX_PF_ORDER.effective=") +
                            (invariant ? "invariant" : "adaptive") + "\n") != std::string::npos,
                "effective chunk order inspection");
        require(config.find(std::string("STRIX_MMX_PF_ORDER.batch_invariant=") + (invariant ? "yes" : "no") + "\n") !=
                    std::string::npos &&
                config.find("STRIX_MMX_PF_ORDER.scope=exl3-prefill-k-order:q/k/v/o,routed/shared\n") !=
                    std::string::npos, "chunk order inspection must name its operator scope");
    }
    require(resolve(empty).size() == items().size(), "defaults registry");
    const auto& dense_mlp = allow("prefill-dense-mlp");
    require(dense_mlp.category == 'a' && std::string_view(dense_mlp.plan_key).size() != 0 &&
            std::string_view(dense_mlp.gate).size() != 0, "missing dense MLP equivalence gate");
    for (const bool baseline : {false, true}) {
        for (const char* asked : {static_cast<const char*>(nullptr), "0", "1"}) {
            const Lookup dense_env = [baseline, asked](const char* key) -> const char* {
                if (std::string_view(key) == "STRIX_MM_PF_DENSE_MLP") return asked;
                return baseline && std::string_view(key) == kBaselineEnv ? "1" : nullptr;
            };
            unsigned found = 0;
            for (const auto& resolved : resolve(dense_env)) {
                if (std::string_view(resolved.item->env) != "STRIX_MM_PF_DENSE_MLP") continue;
                ++found;
                require(resolved.value == (asked ? asked : baseline ? "0" : "1"),
                        "dense MLP default/baseline/explicit override drift");
            }
            require(found == 1, "missing or duplicate dense MLP default");
        }
    }
    for (const auto& resolved : resolve(empty))
        if (std::string_view(resolved.item->env) == "STRIX_MM_PF_MSA_REWORK")
            require(resolved.value == "10", "in-block mode 10 is the default");
    const auto inblock_env = [](const char* name) -> const char* {
        return std::string_view(name) == "STRIX_MM_PF_MSA_REWORK" ? "10" : nullptr;
    };
    for (const auto& resolved : resolve(inblock_env))
        if (std::string_view(resolved.item->env) == "STRIX_MM_PF_MSA_REWORK")
            require(resolved.value == "10", "explicit in-block mode must survive resolution");
    for (const auto& resolved : resolve(empty)) require(!resolved.value.empty(), "empty effective setting");
    require(effective_config(Cli{}, empty) != effective_config(Cli{}, baseline_env), "baseline receipt");
    std::ifstream receipt(fs::path(STRIX_ROUTE_SOURCE_DIR) / "tests/fixtures/minimax_production_receipt.txt");
    require(receipt.good(), "missing effective-config hardware receipt");
    std::map<std::string, std::string> values;
    // These host scheduling defaults have no hardware receipt yet. Check them independently;
    // the recorded rank/serve receipts must still cover every measured engine setting.
    const std::map<std::string, std::string> pending_policy = {
        {"STRIX_MM_SERVE_SCHED", "interleave"}, {"STRIX_MM_SERVE_SERVICE_MS", "250"},
        {"STRIX_MM_SERVE_SHORT_FIRST", "1"}, {"STRIX_MM_SERVE_NEST", "1"},
        {"STRIX_MM_PF_ASYNC_START", "1"}, {"STRIX_MM_PF_LATE_SRC_FENCE", "1"},
    };
    std::size_t pending_entries = 0;
    for (const auto& resolved : resolve(empty)) {
        const auto pending = pending_policy.find(resolved.item->env);
        if (pending != pending_policy.end()) {
            require(resolved.value == pending->second, "pending serving policy drift: " + pending->first);
            require(std::string_view(resolved.item->receipt).find("pending") != std::string_view::npos,
                    "serving policy needs qualification evidence: " + pending->first);
            ++pending_entries;
        } else values.emplace(resolved.item->env, resolved.value);
    }
    require(pending_entries == pending_policy.size(), "incomplete pending serving policy");
    unsigned receipts = 0, entries = 0;
    for (std::string line; std::getline(receipt, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("receipt ")) ++receipts;
        if (!line.starts_with("env ")) continue;
        const auto equal = line.find('=');
        require(equal != std::string::npos, "bad receipt setting");
        const auto key = line.substr(4, equal - 4);
        const auto found = values.find(key);
        require(found != values.end() && found->second == line.substr(equal + 1), "effective-config drift: " + key);
        ++entries;
    }
    require(receipts == 2 && entries == 2 * values.size(), "incomplete rank/serve effective-config receipts");
}
void refreshed_selector_proofs() {
    const strix::session::LayerUnits units{17, 16, 2};
    require(units.total() == 4 && units.piece_rows_at(2) == 1 &&
            !units.all_pieces_pausable([](std::uint32_t rows) { return rows == 16; }) &&
            units.all_pieces_pausable([](std::uint32_t rows) { return rows <= 16; }),
            "shared prefill units must admit the short tail before starting");
    using namespace strix::minimax::defaults;
    for (const char* value : {"0", "1", "2", "254", "256", "510"}) {
        const Lookup env = [value](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_MMX_PREFILL_PIPE_TAIL" ? value : nullptr;
        };
        bool found = false;
        for (const auto& resolved : resolve(env))
            if (std::string_view(resolved.item->env) == "STRIX_MMX_PREFILL_PIPE_TAIL") {
                found = true;
                require(resolved.value == value, "pipe-tail override must survive resolution");
            }
        require(found && allow("prefill-pipe-tail").category == 'a', "pipe-tail census");
    }
    const Lookup l30 = [](const char* key) -> const char* {
        if (std::string_view(key) == "STRIX_MM_PF_MSA_FLASH") return "1";
        if (std::string_view(key) == "STRIX_MM_PF_MSA_FLASH_LAYERS") return "30-59";
        return nullptr;
    };
    require(prefill_policy(l30).policies == "msa-flash-bf16-l30-v1" &&
            allow("prefill-msa-flash-l30").category == 'b', "named lossy l30 policy");
    // Device-only and serving selectors: retain explicit source wiring checks alongside
    // their dedicated native/host gates, without claiming host numerical qualification.
    struct Wiring { const char* id; const char* path; const char* required; };
    constexpr Wiring wiring[] = {
        {"serve-prefill-schedule", "src/minimax/serve/serve_runtime.cpp", "md::serve_pfx_default(cli)"},
        // The rank binary's module default takes the same baseline rule from the resolver (minimax_defaults_tests).
        {"serve-prefill-schedule", "apps/minimax_rank_main.cpp", "strix::minimax::defaults::rank_pfx_default(argv[3])"},
        {"serve-prefill-schedule", "src/minimax/serve/serve_runtime.cpp", "shared.policy.context_rows = long_contexts ? eng.capacity() : 0U"},
        {"serve-prefill-schedule", "src/minimax/serve/serve_runtime.cpp", "drafter_policy.max_rows = long_contexts ? eng.capacity() : opt.max_rows"},
        {"serve-cycle-pack", "include/strix/session/cycle_pack.hpp", R"("STRIX_SERVE_CYCLE_PACK", lever::Exactness::bitwise, false)"},
        {"prefill-pipe-n16", "src/minimax/moe/mmx_prefill.hip", "mode == 2 && !g_pipe_n16_pair"},
        {"prefill-pipe-n16", "src/minimax/moe/mmx_prefill.hip", R"(env_choice("STRIX_MMX_PREFILL_PIPE_N16", 0, {"0", "1", "auto"}))"},
        {"prefill-pipe-tail", "src/minimax/moe/mmx_prefill.hip", "v == 1U ? 0x7FU : v >> 1U"},
        {"prefill-lds-input", "src/minimax/moe/mmx_prefill.hip", R"(env_choice("STRIX_MMX_PF_LDS_INPUT", 0, {"0", "1"}))"},
        {"prefill-lds-input", "src/minimax/moe/mmx_prefill.hip", "if (attrs.localSizeBytes == 0) return true;"},
        {"prefill-lds-input", "src/moe_core/grouped_core.hpp", "static_assert(!kLds || (MT == 8 && Tiles == 2)"},
        {"serve-conversation", "src/minimax/serve/minimax_lead.hpp", R"(flag("STRIX_MM_SERVE_CONVERSATION", false, strix::EnvFlagMatch::exact))"},
        {"serve-conversation", "src/minimax/serve/serve_runtime.cpp", "eng.set_unaligned_resume(conversation_agreed)"},
        // Default by slot count: one slot keeps the private lead (its lane speculator), two or more take the shared route.
        {"serve-cohort", "src/minimax/serve/serve_runtime.cpp", R"(flag("STRIX_MM_SERVE_COHORT", cohort::default_route(slots), strix::EnvFlagMatch::exact))"},
        {"serve-cohort", "src/minimax/serve/minimax_cohort.hpp", "default_route(std::uint32_t slots) noexcept { return slots >= 2U; }"},
        {"serve-cohort", "src/minimax/serve/minimax_control.hpp", "(hello.pflags & peer.pflags & kHelloCohortVote) != 0"},
        {"serve-cohort", "src/minimax/serve/serve_runtime.cpp", "cohort_route = refused == nullptr;"},
        {"serve-cohort-prefix", "src/minimax/serve/serve_runtime.cpp", "cohort_route && prefix_agreed ? eng.prefill_reuse_rows() : 0U"},
        {"serve-cluster-ownership", "include/strix/serve/replicated_cohort.hpp", "std::shared_ptr<ClusterHandoff> handoff{}"},
        {"serve-cluster-ownership", "src/serve/replicated_cohort.cpp", "op == kOpHandoff && (!options.handoff"},
        {"serve-cluster-ownership", "src/serve/adaptive_cluster.cpp", "if (!p.memory_fit_single_node) return decide(Mode::sharded_required"},
        {"serve-cluster-ownership", "src/serve/cohort_session.cpp", "if (owner_.ownership_pending && owner_.ownership_pending())"},
        {"serve-adaptive-draft-depth", "src/serve/cohort_decode.cpp", R"(envcfg::flag("STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH", config_.adaptive_draft_depth))"},
        {"serve-token-memo", "src/minimax/serve/minimax_api.cpp", "TokenMemo::enabled_by_default()"},
        {"serve-token-memo", "src/minimax/serve/minimax_api.cpp", "tokenizer->encode_marked(tail,true,marks)"},
        // Both pair entry points agree through the shared pair hello, which carries the route and profile fingerprints.
        {"route-receipt", "apps/minimax_rank_main.cpp", "eng.agree_pair(pair_model_identity, false, decode_protocol)"},
        {"route-receipt", "src/minimax/serve/serve_runtime.cpp", "eng.agree_pair(pair_model_identity, true, dspark_config)"},
        {"route-receipt", "src/minimax/engine/engine.hip", "hello.route = strix::route::fingerprint();"},
        {"route-receipt", "src/minimax/engine/engine.hip", "hello.profile = defaults::profile_resolution(strix::envcfg::text).fingerprint();"},
        {"route-receipt", "src/minimax/engine/engine.hip", "strix::pair::exchange_hello(hello,"},
    };
    for (const auto& row : wiring) {
        (void)allow(row.id);
        std::ifstream input(fs::path(STRIX_ROUTE_SOURCE_DIR) / row.path, std::ios::binary);
        require(input.good(), std::string("cannot inspect selector source: ") + row.path);
        const std::string source((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        require(source.find(row.required) != std::string::npos, std::string("selector wiring drift: ") + row.id);
    }
}
// Host policy/source contract only: allocation and device equality need native gates.
void host_pin_selector() {
    const auto& entry = allow("host-anon-pin");
    require(entry.category == 'a' && std::string_view(entry.gate).find("UNCOVERED") != std::string_view::npos,
            "host pin must retain its pending native gate");
    std::ifstream input(fs::path(STRIX_ROUTE_SOURCE_DIR) / "include/strix/pinned_host.hpp", std::ios::binary);
    require(input.good(), "cannot inspect host pin selector");
    const std::string source((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    for (const auto* contract : {
             "\"STRIX_HOST_ANON_PIN\", lever::Exactness::bitwise, true, {}, {}",
             "static const bool on", "lever::select(kLever, lever::Inputs{})",
             "c.origin == lever::Origin::explicit_switch || !c.on",
             "hipDeviceAttributeIntegrated", "integrated != 0",
             "std::size_t{2} << 20", "!enabled() || bytes < kMinBytes",
             "if (p == MAP_FAILED) return hipHostMalloc(host, bytes, flags)",
             "rec.locked ? long_term_pin(p, size) : -1", "if (rec.ring < 0)",
             "if (it == r.live.end()) return hipHostFree(host)"})
        require(source.find(contract) != std::string::npos, std::string("host pin contract changed: ") + contract);
    std::ifstream lever_input(fs::path(STRIX_ROUTE_SOURCE_DIR) / "include/strix/lever.hpp", std::ios::binary);
    require(lever_input.good(), "cannot inspect host pin switch parser");
    const std::string lever_source((std::istreambuf_iterator<char>(lever_input)), std::istreambuf_iterator<char>());
    for (const auto* contract : {
             "value == nullptr || *value == '\\0'", "return automatic(row, in, gate_open)",
             "if (text == \"0\") return {false, Origin::explicit_switch}",
             "if (text == \"1\") return {true, Origin::explicit_switch}",
             "throw std::invalid_argument(std::string(row.env)"})
        require(lever_source.find(contract) != std::string::npos,
                std::string("host pin switch parser contract changed: ") + contract);
}
void selector_boundary_proofs() {
    using namespace strix::minimax::defaults;
    // The serve default is the host route; the direct route is an explicit --transport usb4gpu, still refused below.
    require(parse_cli("serve", {}).transport == "usb4-auto", "serve host transport construction default");
    const Cli serve = parse_cli("serve", {"M", "--transport", "usb4gpu"});
    require(serve.transport == "usb4gpu", "serve explicit direct transport construction");
    const Lookup explicit_cache = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_SESSION_CACHE" ? "on" : nullptr;
    };
    const auto automatic = session_policy(serve, explicit_cache, false);
    const auto explicit_on = session_policy(serve, explicit_cache, true);
    require(!automatic.enabled && !explicit_on.enabled &&
            automatic.route == "serve/usb4gpu/fixed-width-one-session-v1" &&
            automatic.reason.find("route not yet GPU-qualified") == 0 &&
            explicit_on.reason == automatic.reason,
            "direct serve session admission must refuse before storage/native work, including explicit opt-in");

    for (const auto& item : items())
        require(std::string_view(item.env) != "STRIX_MMATTN_INDEX_SPLIT",
                "retired index split selector must not re-enter resolver defaults");
    for (const auto* relative : {"src/minimax/attn/msa_fused.hip", "src/minimax/attn/msa_fused.hpp"}) {
        std::ifstream input(fs::path(STRIX_ROUTE_SOURCE_DIR) / relative, std::ios::binary);
        require(input.good(), std::string("cannot inspect retired selector source: ") + relative);
        const std::string source((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        require(source.find("STRIX_MMATTN_INDEX_SPLIT") == std::string::npos &&
                source.find("index_split(") == std::string::npos &&
                source.find("index_kernel<DecodeView, true>") == std::string::npos,
                "retired index split selector or launch remains in current source");
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view();
        require(argc == 1 || (argc == 2 && (mode == "--require-identity" || mode == "--audit-sources")) ||
                (argc == 3 && mode == "--audit-sources"),
                "usage: [--require-identity | --audit-sources [source-root]]");
        // The source gate also runs independently of native identity qualification.
        if (argc >= 2) source_coverage(argc == 3 ? fs::path(argv[2]) : fs::path(STRIX_ROUTE_SOURCE_DIR));
        selector_boundary_proofs();
        refreshed_selector_proofs();
        host_pin_selector();
        std::set<std::string_view> ids;
        std::array<unsigned, 3> counts{};
        bool open_gate = false;
        for (const auto& selector : selectors) {
            require(ids.insert(selector.id).second, "duplicate selector");
            require(selector.category >= 'a' && selector.category <= 'c', "unclassified selector");
            require(std::string_view(selector.plan_key).size() != 0 && std::string_view(selector.gate).size() != 0,
                    "UNCOVERED selector has no explicit gate/key");
            ++counts[static_cast<std::size_t>(selector.category - 'a')];
            open_gate |= selector.category == 'c' || std::string_view(selector.gate).find("UNCOVERED") != std::string_view::npos;
            require(selector.category != 'c' || std::string_view(selector.first_op).size() != 0, "failure lacks first operation");
        }
        using strix::minimax::rtxpf::resolve_core_version;
        require(strix::minimax::rtxpf::GroupedCall{}.core_version == 0, "FP32 automatic selection");
        for (const char* env : {static_cast<const char*>(nullptr), "", "31", "invalid", "3x", "4"}) {
            require(resolve_core_version(0, env) == 31, "FP32 default v3.1");
            require(resolve_core_version(3, env) == 3, "FP32 explicit v3");
            require(resolve_core_version(31, env) == 31, "FP32 explicit v3.1");
        }
        require(resolve_core_version(0, "3") == 3 && resolve_core_version(31, "3") == 31,
                "FP32 env rollback and explicit override");
        tight_moe_grids();
        decode_and_verify();
        prefill_cuts();
        config_receipts();
        fixed_split_default();
        for (const auto& selector : selectors)
            if (selector.category == 'c' && std::string_view(selector.id) != "prefill-routed-split" &&
                std::string_view(selector.id) != "prefill-shared-split")
                gated_difference(selector.id, selector.first_op);
        std::cout << "CENSUS inventoried: a=" << counts[0] << " b=" << counts[1] << " c=" << counts[2]
                  << "; open gates are NOT identity qualification\n";
        return mode == "--require-identity" && open_gate ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL CLOSED: " << e.what() << '\n';
        return 1;
    }
}
