#pragma once
// Hy4-flash HIP adapter (strix-hy4-rank, one node or a layer-split pair) product profile: ONE tier word
// '--profile default|fast|quality' resolved by the shared resolver (strix::profile::resolve, strix/engine_profile.hpp)
// per REGIME (device, topology, prompt length), like strix/profiles/qwen_dense_cuda.hpp. This header is data plus the
// regime filter: one row per lever, one `qualified` row per (lever, value, device, topology, gated prompt range) with its
// receipt. The device path has no EXACT class today (A8 routed experts, absorbed MLA: compared with the CPU oracle by
// ids, never called exact), so `default` is the plain invocation (prompt position by position, exports nothing).
// The batched prompt windows (prompt_rows) are FAST: qualified by gate v2 (route-replayed reference, one-ulp null,
// per-window limits) on gfx1151 one node over the prompt range of the receipts below, and on the pair by identity with
// one node; outside a qualified regime the fast cell is pending (runs only with --allow-pending or an explicit
// --prompt-rows, stamped "unqualified"). The layer split (pair cut, windows crossing as FP32 rows) changes no bit and is
// not a profile lever; on the pair, when no width is given, the width and the interleaved stage map per prompt length
// come from the shared planner over the measured pair cost (src/hy4/hip/hy4_hip_plan.hpp pair_stage_plan; the resolver
// stamps the width). TURBO inherits FAST while no higher cell has evidence. Host-only.
#include "strix/engine_profile.hpp"
#include "strix/profile/promotion_scope.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4::profile {
namespace sp = ::strix::profile;

inline constexpr sp::Lever table[] = {
    {.name = "prompt_rows", .env = "", .option = "--prompt-rows", .value = {"", "4096", "", ""}, .builtin = "0",
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, false},
     .target = "4096 (A8 rows prefill windows)", .off = "0",
     .source = "batched prompt: 1K next-32 ids == position by position, window size bitwise (512 = 1024, 2048 = 4096; "
               "1024 = 2048 at 4,096 and 8,192 tokens); FAST gate v2 per regime: see `qualified`",
     .provisional = {false, false, false, false},
     // the width is scheduling inside this class (the pair's flow-shop picker chooses it): same bits, same qualification
     .same_bits = "1024,2048,4096",
     .identity = {{{"0", "v1"}, {"1024", "v1"}, {"2048", "v1"},
                   {"4096", "v1"}}}},
    {.name = "head_q8", .env = "", .option = "--head-q8", .value = {"", "1", "", ""}, .builtin = "0",
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, false},
     .target = "1 (Q8_0 copy of the BF16 head for the decode head, weights.head.q8_0@1)", .off = "0",
     .source = "shared core::convert_bf16_q8_0 (ggml q8_0 rule) at load; FAST gate v2 per regime: see `qualified`",
     .provisional = {false, false, false, false}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    // Read by the forward as an environment switch: the profile exports it (strix::profile::apply) where qualified; an
    // explicit STRIX_HY4_PF_MHA=0|1 wins.
    {.name = "pf_mha", .env = "STRIX_HY4_PF_MHA", .option = "", .value = {"", "1", "", ""}, .builtin = "0",
     .kind = sp::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, false},
     .target = "1 (expanded-MHA prompt attention for the sliding layers on the shared dense flash core)", .off = "0",
     .source = "K_b^T re-quantised once (core::q8_0::transpose), A8 latent, bf16 K / V images; FAST gate v2 per regime: "
               "see `qualified`",
     .provisional = {false, false, false, false}, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "decode_iu4", .env = "", .option = "", .value = {"", "", "", "attn_gate+attn_q_b+indexer.attn_q_b"},
     .builtin = "off", .kind = sp::Kind::pack, .target = "GPTQ IU4 attention projection copies", .off = "off",
     .source = "pending the GPTQ pack and the production IU4 loader/dispatch binding", .omit_builtin_fingerprint = true, .identity = {{{"off", "v1"}, {"attn_gate+attn_q_b+indexer.attn_q_b", "hy4-gptq-iu4-attn-v1"}}}},
    {.name = "pf_a8_producer", .env = "STRIX_HY4_PF_A8_PRODUCER", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "produce identical A8 rows in the prefill epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
    {.name = "q8_store_epilogue", .env = "STRIX_HY4_Q8_STORE_EPILOGUE", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "fuse the decode store epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
    {.name = "pf_store_epilogue", .env = "STRIX_HY4_PF_STORE_EPILOGUE", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "fuse the prefill BF16 store epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
};

// Regime of a run, known before the forward loads. An unknown device resolves every FAST cell to pending.
enum class Device : std::uint8_t { unknown, gfx1151 };
enum class Topology : std::uint8_t { one_node, pair };
struct Regime {
    Device device = Device::unknown;
    Topology topology = Topology::one_node;
    std::uint64_t prompt_tokens = 0;  // the prompt of this run (an entry point that resolves earlier: the longest it admits)
    std::string_view execution{};     // sp::Regime::execution (caller-owned; empty: no ordinary timing row decides)
    std::string_view promotion_execution{};  // sp::Regime::promotion_execution (rank_promotion_execution; empty: none decides)
};
// Legacy rank callers can describe the shape, but cannot match a timed row without a complete execution key.
inline constexpr std::string_view single_greedy_8k = "hip/rank/single/full/greedy/8384/64";

struct RankExecution {
    std::string_view device;  // strix::device::hip_cost_device_identity()
    std::string_view pack;    // identity of the loaded weight pack
    std::uint32_t prompt_tokens = 0, context_capacity = 0, generated_tokens = 0, repeat = 1;
    // The decode the generated tokens run ("mtp": exact speculative decode by the pack's next-token block; "plain": one
    // step per token). Part of the timed workload, so it is part of the key; empty spells nothing (callers that do not
    // generate past the prompt).
    std::string_view decode{};
};

// The route of rank_execution(), spelled once: the ordinary settings name it as "route=", the promotion key as the scope's.
inline constexpr std::string_view kRankRoute = "rank/single/full/device-greedy";

// The settings of the rank execution outside the scope fields: nullopt when the environment makes the run another route.
[[nodiscard]] inline std::optional<std::string> rank_timing_settings(const RankExecution& rank, const sp::Inputs& inputs) {
    if (rank.generated_tokens == 0) return std::nullopt;
    // Route recording and replay change the ordinary greedy workload.
    for (const auto* key : {"STRIX_MOE_ROUTES_OUT", "STRIX_MOE_ROUTES_IN", "STRIX_MOE_ROUTE_NULL"})
        if (const char* value = sp::environment(inputs.env, key); value && *value) return std::nullopt;
    if (::strix::envcfg::parse_flag(sp::environment(inputs.env, "STRIX_MOE_ROUTE_STATS"), false, EnvFlagMatch::exact))
        return std::nullopt;
    // This flag lives outside the profile table. Use the same parser and default as the HIP forward.
    const bool decode_fuse = ::strix::envcfg::parse_flag(sp::environment(inputs.env, "STRIX_DECODE_FUSE"), true);
    const auto warmups = rank.repeat > 1 ? rank.repeat - 1 : 0;
    std::string settings = "warmups=" + std::to_string(warmups) + ",decode_fuse=" + (decode_fuse ? "1" : "0");
    if (!rank.decode.empty()) settings += ",decode=" + std::string(rank.decode);
    return settings;
}
[[nodiscard]] inline sp::JointWorkload rank_workload(const RankExecution& rank) {
    // The request supplies the entire prompt; window width is the variable compared by the schedule lever.
    return {rank.prompt_tokens, rank.context_capacity, 1, rank.prompt_tokens, 0, 1, 0, rank.generated_tokens};
}

// For full-model single-rank device greedy. Other routes must describe their own workload rather than using this key.
[[nodiscard]] inline std::string rank_execution(const RankExecution& rank, const sp::Inputs& inputs) {
    if (rank.pack.empty()) return {};
    const auto timing = rank_timing_settings(rank, inputs);
    if (!timing) return {};
    const std::string settings = "route=" + std::string(kRankRoute) + ",pack=" + std::string(rank.pack) + "," + *timing;
    return sp::ladder_execution({"hip", rank.device, rank_workload(rank), settings});
}

// The promotion key of the same run (Regime::promotion_execution): the same backend, device product, workload and timing
// settings; the route and the pack are the scope's (kRankRoute, the content identity of the pack the run loads from
// profile::promotion_scope(); rank.pack is the ordinary spelling only), so the settings carry neither field. Empty when
// the scope is unknown (the run does not spell the key) or the ordinary execution is not that of this route.
[[nodiscard]] inline std::string rank_promotion_execution(const RankExecution& rank, const sp::Inputs& inputs,
                                                          const sp::PromotionScope& scope) {
    if (!scope.known() || rank.pack.empty()) return {};
    const auto timing = rank_timing_settings(rank, inputs);
    if (!timing) return {};
    return sp::ladder_promotion_execution({"hip", rank.device, rank_workload(rank), *timing,
                                           {scope.pack_sha256, kRankRoute, scope.ranks}});
}

// The FAST window width is one value (4096) in every regime: a width inside the same_bits class becomes a schedule only
// through a timing row of `measured` (the shared ladder: execution key with the device product and the effective runtime
// settings, matched cold and warm arms, a gain beyond the noise). The 11-25 8K pair of receipts does not decide: 2048 was
// +1.2 % on wall in one warm A/B and -1.6 % in the matched repeat (14.755 vs 14.520 s, same ids and anchor), so no row.
[[nodiscard]] inline Device device_of(std::string_view arch) {  // hipDeviceProp_t::gcnArchName; features after ':' ignored
    return arch.substr(0, arch.find(':')) == "gfx1151" ? Device::gfx1151 : Device::unknown;
}
[[nodiscard]] inline const char* device_name(Device d) { return d == Device::gfx1151 ? "gfx1151" : "unknown device"; }
[[nodiscard]] inline const char* topology_name(Topology t) { return t == Topology::pair ? "pair (layer split)" : "one node"; }

// Where a FAST cell is qualified: per (device, topology), one shared regime ledger row (sp::RegimeGate: lever, value,
// prompts of 0..max tokens, receipt).
struct Qualified {
    Device device;
    Topology topology;
    sp::RegimeGate gate;
};
using sp::kNoPromptBound;
inline constexpr Qualified qualified[] = {
    {Device::gfx1151, Topology::one_node, {"prompt_rows", "2048", 0, 4096,
     "gate v2 (route replay, one-ulp null): 1,000 held-out rows over en/zh/es/py/rs, KL 0.00189, top-1 0.982, "
     "dNLL -0.00174 +- 0.00304; long4k KL 0.00082"}},
    // Long prompts: BASE reference by verify rows R=8 (bitwise step()) carried across tickets by state images, arms with the
    // reference routes replayed, a one-ulp null per cut from the reference image at N-1024 (hy4_fast2, build 8ecdaeabfcab).
    {Device::gfx1151, Topology::one_node, {"prompt_rows", "2048", 0, 32568,
     "gate v2 (route replay, one-ulp null): 2,000 held-out rows after prompts of 2,048..32,568 tokens, code 6 windows "
     "(py) + prose 4 windows (licence texts), KL 0.00106, top-1 0.993, dNLL -0.00065 +- 0.00130, all windows PASS or "
     "UNRESOLVED (prose-4096 dNLL), every class final"}},
    // 4096-row windows compute the same bits as 2048-row windows (each row's attention and MoE work does not depend on the
    // window it rides in): the 2048 gate receipts carry over; 4096 is the FAST value (fewer launches per prompt).
    {Device::gfx1151, Topology::one_node, {"prompt_rows", "4096", 0, 32568,
     "bitwise == prompt_rows 2048 (dumped logits cmp, code 8,192 and 32,568 tokens, build 8ecdaeabfcab) -> the 2048 gate "
     "receipts above; prefill 8K 631.3 -> 650.7 tok/s, 32K 615.1 -> 629.8 tok/s"}},
    // The layer split computes the one-node bits at the same window width (shared stage-plan invariant, hy4_hip_plan
    // stage_window_plan), so the pair inherits the one-node gate by identity, not by a second gate run. The width is a
    // flow-shop choice (two_stage_window_rows: wall = (windows + 1) x half-window) inside the lever's same_bits class.
    {Device::gfx1151, Topology::pair, {"prompt_rows", "4096", 0, 32568,
     "pair logits_fnv64 == one node at the same width (3998f68136de649a at 4,096 tokens rows 1024; aa0554f4a6790a56 at "
     "8,192 and 62b91f1ca6ed8e8e at 32,768 rows 2048); one node 1024 == 2048 == 4096 -> the one-node 2048 gate receipts"}},
    // The head copy changes only the decode head's weights (no prompt dependence: no bound); the layer split changes no
    // bit, so the pair's head stage computes the same logits as one node.
    {Device::gfx1151, Topology::one_node, {"head_q8", "1", 0, kNoPromptBound,
     "gate v2: 5 windows, 1,000 held-out rows, KL 0.00002, top-1 0.999, dNLL +0.00032; decode 57.13 -> 55.79 ms/token"}},
    {Device::gfx1151, Topology::pair, {"head_q8", "1", 0, kNoPromptBound, "same head numerics as one node (the layer split changes no bit)"}},
    // The expanded-MHA prompt attention, gated as the whole FAST composition (prompt_rows 4096 + head_q8 + pf_mha) against
    // the same BASE references and one-ulp nulls as the long prompt_rows gate. The pair is not gated (pending).
    {Device::gfx1151, Topology::one_node, {"pf_mha", "1", 0, 32568,
     "gate v2 (route replay, one-ulp null): 2,000 held-out rows after prompts of 2,048..32,568 tokens, code 6 windows "
     "(py) + prose 4 windows (licence texts), all 10 windows PASS, KL 0.00101, top-1 0.995, dNLL -0.00140 +- 0.00140; "
     "prefill 8K 669.7 -> 693.1 tok/s (rows 2048)"}},
};

// Incumbent grants: the FAST cells main selected from a quality row before the ladder rule, frozen as data at the prompt
// bands they ran in (FAST value 4096 only; same shape as `qualified`). A grant keeps the cell applying where no timing row covers the regime; it
// is NOT derived from `qualified`, so a new gate row (or a wider band) leaves its cell at the tier below until a timing row
// is registered. Do not add rows here.
// A grant names the implementation identity it was given to (Lever::identity of the FAST value): a changed
// implementation under the same value is not granted.
struct IncumbentGrant {
    Qualified qualified;
    std::string_view identity;
};
inline constexpr IncumbentGrant incumbent_grants[] = {
    {{Device::gfx1151, Topology::one_node, {"prompt_rows", "4096", 0, 32568,
     "frozen incumbent: bitwise == prompt_rows 2048, prompts <= 32,568"}}, "v1"},
    {{Device::gfx1151, Topology::pair, {"prompt_rows", "4096", 0, 32568,
     "frozen incumbent: pair logits_fnv64 == one node at the same width, prompts <= 32,568"}}, "v1"},
    {{Device::gfx1151, Topology::one_node, {"head_q8", "1", 0, kNoPromptBound,
     "frozen incumbent: gate v2 head copy, 5 windows, 1,000 held-out rows"}}, "v1"},
    {{Device::gfx1151, Topology::pair, {"head_q8", "1", 0, kNoPromptBound,
     "frozen incumbent: same head numerics as one node"}}, "v1"},
    {{Device::gfx1151, Topology::one_node, {"pf_mha", "1", 0, 32568,
     "frozen incumbent: gate v2 FAST composition, 10 windows PASS, prompts <= 32,568"}}, "v1"},
};

[[nodiscard]] inline const Qualified* qualification(std::string_view lever, std::string_view value, const Regime& regime,
                                                    std::span<const Qualified> rows) {
    const Qualified* best = nullptr;
    for (const auto& q : rows)
        if (q.device == regime.device && q.topology == regime.topology && sp::regime_covers(q.gate, lever, value, regime.prompt_tokens) &&
            (best == nullptr || q.gate.max_prompt_tokens > best->gate.max_prompt_tokens))
            best = &q;
    return best;
}

// The static engine (rows as declared, every FAST cell pending): option names for take_options; runs resolve below.
[[nodiscard]] inline const sp::Engine& engine() {
    static const sp::Engine e{"hy4-hip", "STRIX_HY4_PROFILE_ALLOW_PENDING", table, false, "hy4-turbo-v1"};
    return e;
}

struct Measured {
    Topology topology;
    sp::LadderRow timing;
};
// The warm A/B did not resolve the observed variation and lacks a complete device key and logits/state proof.
// Keep the 4096 FAST schedule until a receipt qualifies the alternate width.
inline constexpr std::span<const Measured> measured{};

// Whether a run spells the promotion key: a sealed promotion row of the registered timing rows (`measured`), or
// `request` (STRIX_PROMOTION_KEY) = "1". Only then the run reads its promotion scope (the pack content identity).
[[nodiscard]] constexpr bool promotion_key_wanted(std::string_view request,
                                                  std::span<const Measured> rows = measured) noexcept {
    if (request == "1") return true;
    for (const auto& row : rows)
        if (!row.timing.promotion.empty()) return true;
    return false;
}

// Last in the ladder chain: the comparison names the entire gated arithmetic it runs over, including its 4096 width.
// The builtin here is the incumbent width *within* that arithmetic. BASE and the pair use their original routes.
inline constexpr sp::Lever prompt_window_schedule{
    .name = "prompt_window_schedule", .env = "", .option = "", .value = {"", "2048", "", ""}, .builtin = "4096",
    .kind = sp::Kind::exact, .target = "2048-row FAST prefill schedule", .off = "",
    .source = "same-bit windows in a measured FAST workload",
    .identity = {{{"4096", "v1"}, {"2048", "v1"}}}, .timed = true,
};

// Owns the per-regime rows the resolution points into (non-movable: entries hold pointers).
struct Resolved {
    Regime regime;
    std::vector<sp::Lever> rows;
    std::vector<sp::LadderRow> ladder;
    sp::Engine engine;
    sp::Resolution resolution;
    Resolved() = default;
    Resolved(const Resolved&) = delete;
    Resolved& operator=(const Resolved&) = delete;
    [[nodiscard]] const sp::Entry* find(std::string_view lever) const { return resolution.find(lever); }
};

// The CLI and the server call this one function with the same Inputs and Regime (ONE RESOLVER).
[[nodiscard]] inline std::unique_ptr<Resolved> resolve(const Regime& regime, const sp::Inputs& inputs,
                                                       std::span<const Qualified> rows = qualified,
                                                       std::span<const IncumbentGrant> grants = incumbent_grants,
                                                       std::span<const Measured> timings = measured) {
    auto out = std::make_unique<Resolved>();
    out->regime = regime;
    for (const auto& row : timings)
        if (row.topology == regime.topology && !row.timing.incumbent)
            out->ladder.push_back(row.timing);
    constexpr auto fast = static_cast<unsigned>(sp::Name::fast);
    for (const auto& lever : table) {
        sp::Lever row = lever;
        const auto nominal = lever.value[fast];
        row.ready[fast] = qualification(lever.name, nominal, regime, rows) != nullptr;
        if (lever.kind != sp::Kind::exact)
            for (const auto& grant : grants)
                if (!grant.identity.empty() && sp::declared_identity(lever.identity, nominal) == grant.identity &&
                    qualification(lever.name, nominal, regime, std::span(&grant.qualified, 1)) != nullptr) {
                    out->ladder.push_back(sp::incumbent_cell(lever.name, nominal, sp::Name::fast,
                                                             grant.qualified.gate.receipt, grant.identity));
                    break;
                }
        out->rows.push_back(row);
    }
    auto schedule = prompt_window_schedule;
    const auto candidate = schedule.value[fast];
    const auto& arithmetic = table[0];
    schedule.ready[fast] = regime.topology == Topology::one_node &&
        sp::last_setting(inputs.cli, arithmetic.name) == nullptr &&
        sp::bit_class_member(arithmetic.same_bits, schedule.builtin) &&
        sp::bit_class_member(arithmetic.same_bits, candidate) &&
        qualification(arithmetic.name, candidate, regime, rows) != nullptr;
    out->rows.push_back(schedule);

    out->engine = engine();
    out->engine.table = std::span<const sp::Lever>(out->rows);
    out->engine.ladder = std::span<const sp::LadderRow>(out->ladder);
    auto scoped = inputs;
    scoped.regime = {sp::Phase::prefill, regime.prompt_tokens, 1,
                     regime.device == Device::unknown ? std::string_view{} : device_name(regime.device), regime.execution};
    scoped.regime.promotion_execution = regime.promotion_execution;
    out->resolution = sp::resolve(out->engine, scoped);
    // Export one width. The private schedule cell only replaces a profile-selected, qualified arithmetic width.
    const auto& window = out->resolution.entries.back();
    auto& width = out->resolution.entries.front();
    if (width.status == sp::Status::set && width.value == schedule.builtin && window.value == candidate &&
        window.status == sp::Status::set) {
        width.value = window.value;
        width.ladder = window.ladder;
        width.ladder_reference = window.ladder_reference;
    }
    out->resolution.entries.pop_back();
    for (auto& entry : out->resolution.entries) {
        if (entry.status != sp::Status::pending && entry.status != sp::Status::unqualified) continue;
        std::string where;
        for (const auto& q : rows)
            if (q.gate.lever == entry.lever->name)
                where += std::string(where.empty() ? "" : "; ") + device_name(q.device) + " / " + topology_name(q.topology) +
                         sp::regime_range_text(q.gate);
        entry.reason = "not qualified for " + std::string(device_name(regime.device)) + " / " + topology_name(regime.topology) +
                       " / prompt " + std::to_string(regime.prompt_tokens) +
                       (where.empty() ? std::string(": no gate receipt yet") : "; qualified only for " + where);
    }
    return out;
}

}  // namespace strix::hy4::profile
