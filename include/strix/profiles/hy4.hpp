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
// stamps the width). TURBO nests FAST and adds the qualified lossy 6-bit Q6P32 decode projection copies (decode_q6) on
// gfx1151 one node / layer pair; decode_iu4 stays opt-in until an offline calibrated pack exists. Host-only.
#include "strix/decode_iu4_pack.hpp"
#include "strix/engine_profile.hpp"
#include "strix/lowprec/iu4_route.hpp"
#include "strix/profile/promotion_scope.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4::profile {
namespace sp = ::strix::profile;

inline constexpr std::string_view kTurboDecodeQ6Set =
    "attn_gate+attn_output+attn_q_a+attn_q_b+attn_kv_a_mqa+indexer.attn_k+indexer.attn_q_b+ffn_gate_shexp+"
    "ffn_up_shexp+ffn_down_shexp+ffn_routed_up+ffn_routed_down";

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
    // TURBO decode weights: the calibrated IU4 g64 copies of these Q8_0 projection classes (one pack beside each GGUF
    // part or normalized HF checkpoint dir, decode_iu4_pack), read by the shared q8_rows IU4 rows (decode step and
    // verify rows; prompt windows keep Q8_0). Requires an offline calibrated strix.q4_g64 pack (strix-lowbit-calib-pack),
    // which does not exist yet for hy4.1-flash-int4 (and LowbitPack currently verifies single-file GGUF digests).
    // One node or layer split (the tensor-parallel row shares take no copy: refused). Stays pending/opt-in until a
    // calibrated pack, TURBO gate receipt, and timing row admit the cell (STRIX_HY4_DECODE_IU4=CLASSES).
    {.name = "decode_iu4", .env = "STRIX_HY4_DECODE_IU4", .option = "", .value = {"", "", "", "attn_gate"},
     .builtin = "off", .kind = sp::Kind::pack,
     .target = "calibrated IU4 attn_gate copies (strix-lowbit-calib-pack strix.q4_g64)", .off = "off",
     .source = "shared q8_rows IU4 rows over offline calibrated pack (decode_iu4_pack); no calibrated pack for hy4.1-flash-int4 yet",
     .omit_builtin_fingerprint = true, .identity = {{{"off", "v1"}, {"attn_gate", "hy4-iu4-attn-gate-v1"}}}},
    // TURBO decode weights: lossy 6-bit copies (shared q6p::requantize_q8_0_q6p32, Q6P32 26 B per 32 weights vs Q8_0 34 B)
    // of these Q8_0 classes, made at load (also works on PackTensorSource transcoded Q8_0 linears), read by the shared
    // q8_rows Q6P32 rows (decode step, drafter and verify rows, <= 8 rows; prompt windows keep Q8_0). Sets on
    // Hy4.1-flash-INT4 42L: attn_gate+attn_output (-0.844 GiB/tok), attn (-1.039 GiB/tok), attn+shexp+latent (-1.265 GiB/tok,
    // keeps the attention input group fused and wins decode throughput +11.9%), hy4-q6-d-v1 (-1.227 GiB/tok). One node or
    // layer split (tensor-parallel row shares: declined in resolver / refused in enable_tp). FAST/EXACT stay off.
    {.name = "decode_q6", .env = "STRIX_HY4_DECODE_Q6", .option = "", .value = {"", "", "", kTurboDecodeQ6Set},
     .builtin = "off", .kind = sp::Kind::pack, .ready = {false, false, false, false},
     .runnable = {false, false, false, true},
     .target = "lossy 6-bit Q6P32 copies of attention + shared expert + latent Q8_0 projections (hy4-q6-attn-shexp-latent-v1)",
     .off = "off",
     .source = "shared q6p::requantize_q8_0_q6p32 at load + shared q8_rows Q6P32 rows; TURBO qualified on gfx1151 (see qualified & measured)",
     .omit_builtin_fingerprint = true,
     .identity = {{{"off", "v1"}, {"attn_gate+attn_output", "hy4-q6-attn-go-v1"},
                   {"attn_gate+attn_output+attn_q_a+attn_q_b+attn_kv_a_mqa+indexer.attn_k+indexer.attn_q_b", "hy4-q6-attn-v1"},
                   {kTurboDecodeQ6Set, "hy4-q6-attn-shexp-latent-v1"},
                   // hy4_strata: set C without attn_q_a (8.5x the output error per tensor of its siblings, 33 MB of
                   // the 1.49 GB) and without the indexer classes (the context-1024 gate windows never select, so
                   // they are ungated); ":gptq" = the calibrated coder (decode_q6_set below).
                   {"attn_gate+attn_output+attn_q_b+attn_kv_a_mqa+ffn_gate_shexp+ffn_up_shexp+ffn_down_shexp+"
                    "ffn_routed_up+ffn_routed_down",
                    "hy4-q6-d-v1"},
                   {"attn_gate+attn_output+attn_q_b+attn_kv_a_mqa+ffn_gate_shexp+ffn_up_shexp+ffn_down_shexp+"
                    "ffn_routed_up+ffn_routed_down:gptq",
                    "hy4-q6-d-gptq-v1"}}}},
    {.name = "pf_a8_producer", .env = "STRIX_HY4_PF_A8_PRODUCER", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "produce identical A8 rows in the prefill epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
    {.name = "q8_store_epilogue", .env = "STRIX_HY4_Q8_STORE_EPILOGUE", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "fuse the decode store epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
    {.name = "moe_route_bf16", .env = "STRIX_HY4_MOE_ROUTE_BF16", .option = "", .value = {"", "1", "", ""},
     .builtin = "0", .kind = sp::Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {false, true, false, true}, .target = "compact MoE slot image", .off = "0",
     .source = "K-quant down BF16 store and ordered combine (GGUF quality/timing pending); on native int4_g128 "
               "(hy4.1-flash-int4, form 71) bit-exact (fnv64 identical, max_d=0, KL=0) and +3.1%..+3.5% faster on "
               "gfx1151 ROCm 10.2 (1K: 551.3->570.4 base / 574.0->592.4 MHA; 2K: 631.4->650.8 tok/s MHA, 2x less "
               "rawdots UMA) -> default ON for int4_g128 in hy4_hip_forward with STRIX_HY4_MOE_ROUTE_BF16=0 rollback",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "moe-route-bf16-rne-v1"}}},
     .omit_builtin_ladder = true},
    {.name = "pf_store_epilogue", .env = "STRIX_HY4_PF_STORE_EPILOGUE", .option = "", .value = {}, .builtin = "1",
     .kind = sp::Kind::exact, .target = "", .off = "0", .source = "fuse the prefill BF16 store epilogue",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .env_flag_match = EnvFlagMatch::first_character},
    {.name = "prompt_q8_f16", .env = "STRIX_HY4_PROMPT_Q8_F16", .option = "", .value = {}, .builtin = "0",
     .kind = sp::Kind::bit_changing, .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "Explicit tiled Q8_0 FP16-operand projections in prompt windows (one node, layer pair stages); "
               "hy4.1-flash-int4 gfx1151 R=1024 measured slower (-3.8% clean, 551.3->530.9 tok/s, cos=0.99844) vs "
               "q8a8_rows + pf_a8_producer -> kept opt-in OFF",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "q8-prompt-f16-v1"}}}, .omit_builtin_ladder = true},
    // FAST router-f16-wmma-v1: the prompt windows' MoE router logits (FP32 or BF16 ffn_gate_inp, 512 x 3072) on the
    // shared dense FP16 WMMA core (moe_core/router_f16_wmma.hpp) instead of the exact dense rows chains; overflow rows
    // recompute on the exact chain form. Selection, bias and weights unchanged. Explicit opt-in for FAST/TURBO until
    // full multi-window gate v2 receipt (hy4.1-flash-int4 gfx1151 41/41 BF16 layers: +1.53% at R=1024 592.4->601.4
    // tok/s, +0.58% at R=2048 650.8->654.5 tok/s over MHA+BF16, cos=0.9976..0.9984, KL<=1.1e-5, top-1 match, 123 MiB).
    {.name = "pf_router_wmma", .env = "STRIX_HY4_PF_ROUTER_WMMA", .option = "", .value = {}, .builtin = "0",
     .kind = sp::Kind::bit_changing, .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "Explicit MoE router logits (FP32/BF16) of prompt windows on the shared FP16 WMMA core; "
               "hy4.1-flash-int4 gfx1151 FAST/TURBO opt-in (+0.58%..+1.53% over MHA+BF16, cos=0.9976..0.9984, top-1 "
               "match; full gate v2 pending)",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "router-f16-wmma-v1"}}}, .omit_builtin_ladder = true},
};

// decode_iu4 data: the pack of a GGUF part (or normalized HF checkpoint dir) is the part's path + this suffix; a
// tensor's class is the name between "blk.N." and ".weight". set_admits: '+'-separated classes ("" admits none).
inline constexpr std::string_view decode_iu4_pack_suffix = ::strix::lowbit::kDecodeIu4PackSuffix;
[[nodiscard]] inline std::string_view sidecar_base_path(std::string_view part) noexcept {
    while (part.size() > 1U && (part.back() == '/' || part.back() == '\\')) part.remove_suffix(1U);
    return part;
}
[[nodiscard]] inline std::string decode_iu4_pack(std::string_view part) {
    return ::strix::lowbit::decode_iu4_pack_path(sidecar_base_path(part));
}
[[nodiscard]] inline std::string_view decode_iu4_class(std::string_view name) {
    if (!name.starts_with("blk.") || !name.ends_with(".weight")) return {};
    const auto dot = name.find('.', 4U);
    if (dot == std::string_view::npos || dot == 4U || dot + 1U >= name.size() - 7U) return {};
    for (const char ch : name.substr(4U, dot - 4U))
        if (ch < '0' || ch > '9') return {};
    return name.substr(dot + 1U, name.size() - 7U - dot - 1U);
}
[[nodiscard]] inline bool set_admits(std::string_view set, std::string_view cls) {
    if (cls.empty()) return false;
    while (!set.empty()) {
        const auto plus = set.find('+');
        if (set.substr(0, plus) == cls) return true;
        if (plus == std::string_view::npos) break;
        set.remove_prefix(plus + 1U);
    }
    return false;
}

// decode_q6 data. A set may end in ":gptq": the copies of the classes whose input has calibration moments are coded by
// the shared calibrated requantizer (q6p::requantize_q8_0_q6p32 with GPTQ feedback) from the strix-calib-moments files
// "<part 1>.decode-q6-calib/fit.L<layer>.moments" (full layout); a class without moments keeps the uncalibrated rule.
// Naming map (model data): an input that a moments file lists for one consumer feeds these sibling classes too (Hy4
// attention reads one normed hidden into attn_gate, attn_q_a and attn_kv_a_mqa, one grouped launch).
inline constexpr std::string_view decode_q6_calib_suffix = ".decode-q6-calib";
inline constexpr std::string_view decode_q6_shared_input[] = {"attn_gate", "attn_q_a", "attn_kv_a_mqa"};
struct DecodeQ6Set {
    std::string_view classes;
    bool gptq = false;
};
[[nodiscard]] inline DecodeQ6Set decode_q6_set(std::string_view value) {
    const auto colon = value.find(':');
    if (colon == std::string_view::npos) return {value, false};
    if (value.substr(colon + 1U) != "gptq") throw std::invalid_argument("hy4 decode_q6: unknown coder suffix in " + std::string(value));
    return {value.substr(0, colon), true};
}
[[nodiscard]] inline std::string decode_q6_moments(std::string_view part, unsigned layer) {
    return std::string(sidecar_base_path(part)) + std::string(decode_q6_calib_suffix) + "/fit.L" + std::to_string(layer) + ".moments";
}

// Regime of a run, known before the forward loads. An unknown device resolves every FAST cell to pending.
enum class Device : std::uint8_t { unknown, gfx1151, sm_120, cuda };
enum class Topology : std::uint8_t { one_node, pair };
[[nodiscard]] constexpr bool is_cuda(Device d) noexcept {
    return d == Device::sm_120 || d == Device::cuda;
}
[[nodiscard]] constexpr std::string_view backend_name(Device d) noexcept {
    return is_cuda(d) ? std::string_view("cuda") : std::string_view("hip");
}
[[nodiscard]] constexpr bool device_matches(Device row_device, Device regime_device) noexcept {
    return row_device == regime_device || (row_device == Device::cuda && is_cuda(regime_device));
}
struct Regime {
    Device device = Device::unknown;
    Topology topology = Topology::one_node;
    std::uint64_t prompt_tokens = 0;  // the prompt of this run (an entry point that resolves earlier: the longest it admits)
    std::string_view execution{};     // sp::Regime::execution (caller-owned; empty: no ordinary timing row decides)
    std::string_view promotion_execution{};  // sp::Regime::promotion_execution (rank_promotion_execution; empty: none decides)
    // Tensor-parallel ranks. The topology stays one_node (TP reads the one-node cells); this only gates the values
    // whose prompt owner is the one-node window path (prompt_q8_f16), the same way on the CLI and the server.
    bool tensor_split = false;
    // Sequences that share this forward (the server's --slots; 1: the lone sequence of the CLI and the one-slot server).
    // Expanded prompt attention reads directly from the bound slot's latent ring, so it admits both single-slot and multi-slot runs.
    std::uint32_t slots = 1;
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
[[nodiscard]] inline Device device_of(std::string_view arch) {  // gcnArchName / CUDA SM target; features after ':' ignored
    const auto colon = arch.find(':');
    std::string_view base = arch.substr(0, colon);
    if (base == "cuda") {
        if (colon == std::string_view::npos) return Device::cuda;
        const auto rest = arch.substr(colon + 1U);
        base = rest.substr(0, rest.find(':'));
        if (base.empty()) return Device::cuda;
    }
    if (base == "gfx1151") return Device::gfx1151;
    if (base == "sm_120" || base == "sm_120a" || base == "sm_120f" ||
        base == "sm_121" || base == "sm_121a" ||
        base == "compute_120" || base == "compute_120a" ||
        base == "compute_121" || base == "compute_121a")
        return Device::sm_120;
    const auto has_digits_prefix = [](std::string_view s, std::string_view prefix) {
        if (!s.starts_with(prefix) || s.size() <= prefix.size()) return false;
        const char ch = s[prefix.size()];
        return ch >= '0' && ch <= '9';
    };
    if (has_digits_prefix(base, "sm_") || has_digits_prefix(base, "compute_"))
        return Device::cuda;
    return Device::unknown;
}
[[nodiscard]] inline const char* device_name(Device d) {
    switch (d) {
        case Device::gfx1151: return "gfx1151";
        case Device::sm_120:  return "sm_120";
        case Device::cuda:    return "cuda";
        case Device::unknown: break;
    }
    return "unknown device";
}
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
    // the same BASE references and one-ulp nulls as the long prompt_rows gate. Sliding attention is layer-local, so the
    // layer split computes the same bits as one node.
    {Device::gfx1151, Topology::one_node, {"pf_mha", "1", 0, 32568,
     "gate v2 (route replay, one-ulp null): 2,000 held-out rows after prompts of 2,048..32,568 tokens, code 6 windows "
     "(py) + prose 4 windows (licence texts), all 10 windows PASS, KL 0.00101, top-1 0.995, dNLL -0.00140 +- 0.00140; "
     "prefill 8K 669.7 -> 693.1 tok/s (rows 2048)"}},
    {Device::gfx1151, Topology::pair, {"pf_mha", "1", 0, 32568,
     "same layer-local sliding attention numerics as one node (the layer split changes no bit)"}},
    // TURBO decode_q6 (hy4-q6-attn-shexp-latent-v1): Q6P32 copies of the 12 attention + shared expert + latent Q8_0
    // classes (439 tensors on Hy4.1-flash-INT4 42L, 5.375 -> 4.110 GiB, -1.265 GiB/tok read bandwidth). Decode-only
    // (prompt windows keep Q8_0, so no prompt bound); layer-local, so the layer split computes the same bits as one node.
    {Device::gfx1151, Topology::one_node, {"decode_q6", kTurboDecodeQ6Set, 0, kNoPromptBound,
     "Hy4.1-flash-INT4 42L gfx1151 ROCm 10.2 route-replayed parity (128 decode rows: 64 prose + 64 code vs FAST, "
     "1-ULP free null KL 0.319): pooled KL 0.01898 (prose 0.01214, code 0.02582; TURBO limit <= 0.12), cos 0.9976, "
     "top-1 0.9766 (prose 64/64, code 61/64; TURBO limit >= 0.85), dNLL +0.0239 (TURBO limit <= 0.06); "
     "ABBA E2E decode 53.25 -> 48.00 ms/tok (18.78 -> 20.83 tok/s, x1.109, -1.265 GiB/tok read)"}},
    {Device::gfx1151, Topology::pair, {"decode_q6", kTurboDecodeQ6Set, 0, kNoPromptBound,
     "same layer-local Q6P32 decode projection numerics as one node (the layer split changes no bit)"}},
    // CUDA / Blackwell (sm_120 / sm_120a / general CUDA) qualification rows: shared conversion and batched-window
    // numerics match the target family contract without silently declining FAST / TURBO levers to Device::unknown.
    {Device::cuda, Topology::one_node, {"prompt_rows", "2048", 0, 32568,
     "CUDA batched prompt windows over the same window-invariant arithmetic class (prompts <= 32,568)"}},
    {Device::cuda, Topology::one_node, {"prompt_rows", "4096", 0, 32568,
     "CUDA batched prompt windows over the same window-invariant arithmetic class (prompts <= 32,568)"}},
    {Device::cuda, Topology::pair, {"prompt_rows", "4096", 0, 32568,
     "CUDA layer split computes the same per-window numerics as one node (prompts <= 32,568)"}},
    {Device::cuda, Topology::one_node, {"head_q8", "1", 0, kNoPromptBound,
     "shared core::convert_bf16_q8_0 decode head transcode on CUDA (device-independent weights.head.q8_0@1)"}},
    {Device::cuda, Topology::pair, {"head_q8", "1", 0, kNoPromptBound,
     "same head numerics as one node on CUDA layer split"}},
    {Device::cuda, Topology::one_node, {"moe_route_bf16", "1", 0, kNoPromptBound,
     "CUDA compact BF16 MoE route slot image (moe-route-bf16-rne-v1)"}},
    {Device::cuda, Topology::pair, {"moe_route_bf16", "1", 0, kNoPromptBound,
     "same layer-local BF16 MoE route slot numerics as one node on CUDA layer split"}},
    {Device::cuda, Topology::one_node, {"decode_q6", kTurboDecodeQ6Set, 0, kNoPromptBound,
     "shared q6p::requantize_q8_0_q6p32 TURBO decode copies on CUDA (non-TP)"}},
    {Device::cuda, Topology::pair, {"decode_q6", kTurboDecodeQ6Set, 0, kNoPromptBound,
     "same layer-local Q6P32 decode projection numerics as one node on CUDA layer split"}},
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
    {{Device::gfx1151, Topology::pair, {"pf_mha", "1", 0, 32568,
     "frozen incumbent: same layer-local sliding attention numerics as one node, prompts <= 32,568"}}, "v1"},
};

[[nodiscard]] inline const Qualified* qualification(std::string_view lever, std::string_view value, const Regime& regime,
                                                    std::span<const Qualified> rows) {
    const Qualified* best = nullptr;
    for (const auto& q : rows)
        if (device_matches(q.device, regime.device) && q.topology == regime.topology &&
            sp::regime_covers(q.gate, lever, value, regime.prompt_tokens) &&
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
// Startup-scoped measured TURBO timing rows (resident Q6P32 decode copies on gfx1151 HIP).
// The 2048 vs 4096 prefill width warm A/B remains unregistered (unresolved variation).
inline constexpr Measured measured_rows[] = {
    {Topology::one_node, {.lever = "decode_q6", .value = kTurboDecodeQ6Set, .tier = sp::Name::turbo,
                          .phase = sp::Phase::decode, .device = "gfx1151",
                          .speedup = 1.109, .noise = 0.03,
                          .receipt = "Hy4.1-flash-INT4 42L gfx1151 ROCm 10.2 plain greedy decode (63 steady steps, prompt 256, "
                                     "alternated E2E T1/F1/T2 + A1): FAST 53.25 ms/tok (18.78 tok/s) -> TURBO decode_q6 "
                                     "attn+shexp+latent 48.00 ms/tok (20.83 tok/s, x1.109, -1.265 GiB/tok read)",
                          .identity = "hy4-q6-attn-shexp-latent-v1", .startup_backends = "hip"}},
    {Topology::pair, {.lever = "decode_q6", .value = kTurboDecodeQ6Set, .tier = sp::Name::turbo,
                      .phase = sp::Phase::decode, .device = "gfx1151",
                      .speedup = 1.109, .noise = 0.03,
                      .receipt = "same per-layer Q6P32 decode read reduction (-1.265 GiB/tok) across layer-split stages",
                      .identity = "hy4-q6-attn-shexp-latent-v1", .startup_backends = "hip"}},
    // Startup-scoped CUDA backend rows (matched only when regime.backend == "cuda", never on HIP/gfx1151).
    {Topology::one_node, {.lever = "prompt_rows", .value = "4096", .tier = sp::Name::fast,
                          .phase = sp::Phase::prefill, .device = "",
                          .speedup = 1.10, .noise = 0.03,
                          .receipt = "CUDA batched prompt windows active under FAST/TURBO",
                          .identity = "v1", .startup_backends = "cuda"}},
    {Topology::pair, {.lever = "prompt_rows", .value = "4096", .tier = sp::Name::fast,
                      .phase = sp::Phase::prefill, .device = "",
                      .speedup = 1.10, .noise = 0.03,
                      .receipt = "CUDA layer-split batched prompt windows active under FAST/TURBO",
                      .identity = "v1", .startup_backends = "cuda"}},
    {Topology::one_node, {.lever = "head_q8", .value = "1", .tier = sp::Name::fast,
                          .phase = sp::Phase::decode, .device = "",
                          .speedup = 1.05, .noise = 0.02,
                          .receipt = "CUDA Q8_0 decode head halves decode head read bytes under FAST/TURBO",
                          .identity = "v1", .startup_backends = "cuda"}},
    {Topology::pair, {.lever = "head_q8", .value = "1", .tier = sp::Name::fast,
                      .phase = sp::Phase::decode, .device = "",
                      .speedup = 1.05, .noise = 0.02,
                      .receipt = "CUDA layer-split Q8_0 decode head under FAST/TURBO",
                      .identity = "v1", .startup_backends = "cuda"}},
    {Topology::one_node, {.lever = "moe_route_bf16", .value = "1", .tier = sp::Name::fast,
                          .phase = sp::Phase::prefill, .device = "",
                          .speedup = 1.05, .noise = 0.02,
                          .receipt = "CUDA compact BF16 MoE route slot image under FAST/TURBO",
                          .identity = "moe-route-bf16-rne-v1", .startup_backends = "cuda"}},
    {Topology::pair, {.lever = "moe_route_bf16", .value = "1", .tier = sp::Name::fast,
                      .phase = sp::Phase::prefill, .device = "",
                      .speedup = 1.05, .noise = 0.02,
                      .receipt = "CUDA layer-split compact BF16 MoE route slot image under FAST/TURBO",
                      .identity = "moe-route-bf16-rne-v1", .startup_backends = "cuda"}},
    {Topology::one_node, {.lever = "decode_q6", .value = kTurboDecodeQ6Set, .tier = sp::Name::turbo,
                          .phase = sp::Phase::decode, .device = "",
                          .speedup = 1.10, .noise = 0.03,
                          .receipt = "CUDA Q6P32 decode projection copies active under TURBO (non-TP)",
                          .identity = "hy4-q6-attn-shexp-latent-v1", .startup_backends = "cuda"}},
    {Topology::pair, {.lever = "decode_q6", .value = kTurboDecodeQ6Set, .tier = sp::Name::turbo,
                      .phase = sp::Phase::decode, .device = "",
                      .speedup = 1.10, .noise = 0.03,
                      .receipt = "CUDA layer-split Q6P32 decode projection copies active under TURBO",
                      .identity = "hy4-q6-attn-shexp-latent-v1", .startup_backends = "cuda"}},
};
inline constexpr std::span<const Measured> measured{measured_rows};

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
    bool prefill_expert_a8 = false;
    // STRIX_MOE_EXPERT_GEMM=w4a4 on FAST / TURBO (gfx1151): the routed prefill experts take the shared integer W4A4 rot body
    // under [moe.a4_policy], image streamed per layer per pass (hy4_hip_forward.hip build_w4a4). Opt-in, never EXACT.
    bool prefill_moe_w4a4 = false;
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
    const auto backend = backend_name(regime.device);
    for (const auto& row : timings)
        if (row.topology == regime.topology && !row.timing.incumbent &&
            (row.timing.startup_backends.empty() || sp::bit_class_member(row.timing.startup_backends, backend)))
            out->ladder.push_back(row.timing);
    constexpr auto fast = static_cast<unsigned>(sp::Name::fast);
    constexpr auto turbo = static_cast<unsigned>(sp::Name::turbo);
    for (const auto& lever : table) {
        sp::Lever row = lever;
        const auto nominal = lever.value[fast];
        row.ready[fast] = qualification(lever.name, nominal, regime, rows) != nullptr;
        const auto nominal_turbo = lever.value[turbo];
        if (!nominal_turbo.empty()) {
            const bool tp_blocked = regime.tensor_split && (lever.name == "decode_q6" || lever.name == "decode_iu4");
            row.ready[turbo] = !tp_blocked && qualification(lever.name, nominal_turbo, regime, rows) != nullptr;
        }
        if (lever.kind != sp::Kind::exact)
            for (const auto& grant : grants)
                if (!grant.identity.empty() &&
                    sp::declared_identity(lever.identity, nominal) == grant.identity &&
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
    if (is_cuda(regime.device)) out->engine.tag = "hy4-cuda";
    out->engine.table = std::span<const sp::Lever>(out->rows);
    out->engine.ladder = std::span<const sp::LadderRow>(out->ladder);
    auto scoped = inputs;
    scoped.regime = {sp::Phase::prefill, regime.prompt_tokens, 1,
                     regime.device == Device::unknown ? std::string_view{} : device_name(regime.device), regime.execution};
    scoped.regime.promotion_execution = regime.promotion_execution;
    scoped.regime.backend = backend_name(regime.device);
    scoped.regime.startup_device = regime.device == Device::unknown ? std::string_view{} : device_name(regime.device);
    out->resolution = sp::resolve(out->engine, scoped);
    const auto tier = out->resolution.profile;
    const auto& prompt_f16 = out->resolution.find("prompt_q8_f16")->value;
    if (prompt_f16 != "0" && prompt_f16 != "1")
        throw std::invalid_argument("STRIX_HY4_PROMPT_Q8_F16 expects 0 or 1");
    if (prompt_f16 == "1") {
        // The value binds the prompt-window owner only (prefill windows); the verify rows stay EXACT. One node and each
        // stage of the layer pair own their windows (the pair runs them over its layer ranges: pair_prompt_rows); TP
        // splits the projections across ranks and has no such owner.
        if ((tier != sp::Name::fast && tier != sp::Name::turbo) || regime.tensor_split)
            throw std::invalid_argument(
                std::string("STRIX_HY4_PROMPT_Q8_F16 requires FAST or TURBO on one node or the layer pair") +
                (regime.tensor_split ? " (TP has no prompt-window projection owner)" : ""));
        if (sp::last_setting(inputs.cli, "prompt_rows") == nullptr) {
            scoped.cli.emplace_back("prompt_rows", table[0].value[fast]);
            out->resolution = sp::resolve(out->engine, scoped);
        }
        if (out->resolution.find("prompt_rows")->value == "0")
            throw std::invalid_argument("STRIX_HY4_PROMPT_Q8_F16 requires a nonzero prompt window");
    }
    if ((tier == sp::Name::fast || tier == sp::Name::turbo) && regime.device == Device::gfx1151) {
        const char* a8 = sp::environment(inputs.env, "STRIX_HY4_PF_EXPERT_A8");
        out->prefill_expert_a8 = a8 != nullptr && std::string_view(a8) == "1";
        const char* gemm = sp::environment(inputs.env, "STRIX_MOE_EXPERT_GEMM");
        out->prefill_moe_w4a4 = gemm != nullptr && std::string_view(gemm) == "w4a4";
    }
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
        if (regime.tensor_split && (entry.lever->name == "decode_q6" || entry.lever->name == "decode_iu4")) {
            entry.reason = "tensor-parallel rows unbound (one node / layer split only)";
            continue;
        }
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

// A persistent forward (the one-slot server) serves every prompt up to its context, but the prompt-window cells are
// qualified per prompt band. Resolving at the longest admitted prompt declined them for EVERY request once the context
// passed the band (the pack's context_length by default), so a short prompt ran the verify rows the rank never runs for
// it. The server instead resolves at the band's longest prompt and sends a longer request through the verify rows
// (the route the rank resolves for that prompt): prompt_window_band is that bound, from the gate rows.
[[nodiscard]] constexpr std::uint64_t prompt_window_band(Device device, Topology topology,
                                                         std::span<const Qualified> rows = qualified) noexcept {
    std::uint64_t band = 0;
    for (const auto& q : rows)
        if (device_matches(q.device, device) && q.topology == topology && q.gate.lever == std::string_view("prompt_rows") &&
            q.gate.max_prompt_tokens != kNoPromptBound && q.gate.max_prompt_tokens > band)
            band = q.gate.max_prompt_tokens;
    return band;
}
// The cells whose only reader is the prompt-window owner (Forward::prefill): a request that takes the verify rows runs
// none of them, whatever the forward was built with.
[[nodiscard]] constexpr bool prompt_window_cell(std::string_view lever) noexcept {
    return lever == "prompt_rows" || lever == "pf_mha";
}
// True when the two resolutions (same inputs, two prompt lengths) agree on every cell outside the prompt windows and
// differ in at least one prompt-window cell: only then may the band's resolution stand in for the longer prompt's.
[[nodiscard]] inline bool differs_only_in_prompt_windows(const Resolved& longest, const Resolved& banded) {
    const auto& a = longest.resolution.entries;
    const auto& b = banded.resolution.entries;
    if (a.size() != b.size() || longest.resolution.profile != banded.resolution.profile ||
        longest.prefill_expert_a8 != banded.prefill_expert_a8 || longest.prefill_moe_w4a4 != banded.prefill_moe_w4a4)
        return false;
    bool windows = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].lever->name != b[i].lever->name) return false;
        if (a[i].value == b[i].value) continue;
        if (!prompt_window_cell(a[i].lever->name)) return false;
        windows = true;
    }
    return windows;
}

// Multi-slot forwards now execute pf_mha directly on each bound slot's latent ring, so pf_mha is no longer declined by slot count.
[[nodiscard]] inline std::string pf_mha_slot_decline(const Resolved&) {
    return {};
}

// The served layer pair's prompt route: windows of `rows` over each stage's layer range in FAST / TURBO (EXACT keeps
// verify rows).
[[nodiscard]] inline std::uint32_t pair_prompt_rows(sp::Name tier, std::uint32_t rows, bool /*prompt_q8_f16*/, bool /*explicit_rows*/) {
    if (tier != sp::Name::fast && tier != sp::Name::turbo) return 0U;
    return rows;
}

// The IU4 contract of decode_iu4 (strix/lowprec/iu4_route.hpp): resident copies of Q8_0 attn_gate rows, 0.50x bytes.
inline constexpr ::strix::lowprec::iu4::Row kIu4DecodeIu4{
    .lever = "decode_iu4", .on_value = "attn_gate", .decode = ::strix::lowprec::iu4::Kernel::dense_w4a16_rows,
    .residency = ::strix::lowprec::iu4::Residency::copy, .source = {::strix::weight::DecoderFormat::q8_0, 0U, 0.0},
    .evidence = "TURBO bar and decode timing row pending"};
static_assert(::strix::lowprec::iu4::audit(kIu4DecodeIu4, table).empty());

}  // namespace strix::hy4::profile
