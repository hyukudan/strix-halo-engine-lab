#include "strix/profiles/gemma4.hpp"
#include "gemma4/prefill/low_bit.hpp"
#include "strix/session/kv_precision.hpp"

#include <cstdlib>
#include <deque>
#include <iostream>
#include <stdexcept>

namespace strix::gemma4::profile {
namespace {
constexpr unsigned engine = unsigned(App::engine), decode_bench = unsigned(App::decode_bench),
                   prefill_bench = unsigned(App::prefill_bench), all_apps = engine | decode_bench | prefill_bench;
// Qualification of g4-wmma-pf-v1 prompt prefill COMPOSED with fast's g4-a8-v1 decode, on the Q4_K_M pack: the frozen
// FAST gate of the v1 prompt rows (teacher-v4, 56/56 parents, bands 9ba0cf53, result 168ebaec) plus the pair receipt
// (v1 prefill feeding g4-a8-v1 decode: same-weight KL/top-1 over chat/code/json prompts and greedy continuations).
// The row's value "fast" applies v1 to GGUF packs of file type MOSTLY_Q4_K_M only and the a8 route (below) to other
// non-EXL3 packs (prefill_route). Empty = pending: fast runs prefill-exact.
constexpr std::string_view fast_prefill_receipt =
    "g4-wmma-pf-v1 teacher-v4 FAST gate 168ebaec (bands 9ba0cf53) + v1/a8 pair receipt 380f384e";
// Receipt of g4-flash-attn-v1 prompt attention on the fast route (g4-wmma-pf-v1 linears, Q4_K_M; shared dense flash
// core src/attn_core): same-weight KL/top-1 of all prompt rows against exact g4-v1 decode rows over chat/code/json,
// plus greedy-128 continuations against g4-wmma-attn-v1. Empty = pending: fast keeps canonical attention.
constexpr std::string_view fast_prefill_attention_receipt =
    "g4-flash-attn-v1 same-weight 7,827 positions (mean KL 3.1e-6, top-1 99.95 %; wmma 3.0e-6 / 99.92 %) + greedy-128 "
    "vs g4-wmma-attn-v1: chat/code identical, json near-tie flip at token 31";
// Receipt of the a8 prompt prefill (fast on non-Q4_K_M packs): the g4-a8-v1 held-out receipt (bands 9ba0cf53) applies
// because a8 prefill rows are byte-identical to g4-a8-v1 decode rows (byte receipt 4e914dcf: KV and per-row logits on
// 56/56 teacher-v2 parents; served ids equal to decode-fed rows at C1/C4).
[[maybe_unused]] constexpr std::string_view fast_a8_prefill_receipt = "g4-a8-v1 9ba0cf53 + a8 prefill byte receipt 4e914dcf";
// Gate v2 decode of g4-dattn-f2 (scripts/bench/gemma4/fast-gate-v2.sh, tools/strix-gate/gate_v2.py --format steps):
// Q4_K_M, reference exact decode (fast prompt prefill at 32K/64K), candidate FAST + g4-dattn-f2, null one FP16 ulp on the
// anchor embedding (STRIX_DENSE_NULL), 128 teacher-forced held-out rows per case (code/en/es).
constexpr std::string_view dattn_gate_receipt =
    "g4-dattn-f2 gate v2 decode: TURBO PASS 2K (1,536 rows: KL 0.0030, top-1 0.986, dNLL +0.0038) / 8K (1,152: 0.0029, "
    "0.985, +0.0041) / 32K (1,024: 0.0032, "
    "0.987, +0.0042) / 64K (1,024: 0.0019, 0.981, -0.0003); FAST FAIL (per-window dNLL > 0.01 under the null-capped se)";
// Decode C1 ABBA, FAST exact attention vs FAST + g4-dattn-f2 (Q4_K_M, 128 greedy tokens, fresh process per run).
constexpr std::string_view dattn_turbo_timing = "G4D g4-dattn-f2 decode C1 ABBA vs exact attention";
// TURBO band receipts of g4-dattn-f2 (bound per run to its own FAST reference by profile::bind_band_receipts): each band
// starts at its timed lower edge; speedup = that edge's measured decode ratio (the ratio grows with the context).
constexpr strix::profile::LadderRow dattn_band(std::uint64_t lo, std::uint64_t hi, double speedup, double noise) {
    strix::profile::LadderRow row{};
    row.lever = "decode_attention";
    row.value = "g4-dattn-f2";
    row.tier = strix::profile::Name::turbo;
    row.phase = strix::profile::Phase::decode;
    row.device = "gfx1151";
    row.min_context = lo;
    row.max_context = hi;
    row.max_lanes = 1;  // timed at C1 only
    row.speedup = speedup;
    row.noise = noise;
    row.receipt = dattn_turbo_timing;
    row.identity = "v1";
    row.band_bound = true;
    row.band_evidence.timed = {lo};
    row.band_evidence.gated = {lo};
    row.band_evidence.gate_scope = dattn_gate_receipt;
    return row;
}
// An explicit measurement arm has no timed default and leaves existing ladder keys intact.
constexpr Lever low_bit_prefill{
    .name = prefill::low_bit_lever, .env = prefill::low_bit_switch, .builtin = "off",
    .kind = Kind::bit_changing, .apps = engine, .off = "0",
    .source = "HIP prefill Q8_0 x A8 or rotated IU4 x A4; FAST/TURBO measurement only",
    .identity = {{{"off", "v1"}, {"0", "v1"}, {"q8_a8", prefill::low_bit_identity(prefill::LowBit::q8_a8)},
                  {"iu4a4", prefill::low_bit_identity(prefill::LowBit::iu4a4)}}}};

// App::engine is the resolution of both the one-prompt CLI and strix-gemma4-serve (prepare_serve -> parse_options),
// so the HTTP entry admits and refuses this arm exactly as the CLI does (shared_api_tests packed_ple_serve_parity).
constexpr Lever packed_ple_prefill{
    .name = packed_ple_lever, .env = packed_ple_switch, .builtin = "0",
    .kind = Kind::bit_changing, .apps = engine, .off = "0",
    .source = "packed Q4_K/Q6_K PLE with v1 FP16 WMMA, unqualified FAST/TURBO measurement only",
    .identity = {{{"1", packed_ple_identity}}}};

// Profile columns: default, fast, quality, turbo (an empty turbo cell reads the fast cell). One row per lever;
// an owner merge (or a passed gate) flips its own `runnable` / `ready` column (and, if its switch name differs, `env`) on its own row.
constexpr Lever table[] = {
    {.name = "decode_identity", .env = "STRIX_G4_IDENTITY", .value = {"g4-v1", "g4-a8-v1", ""}, .builtin = "g4-v1",
     .required = {false, true, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::bit_changing, .apps = engine | decode_bench,
     .source = "g4-a8-v1 (A8G32 activations, integer dots; byte gates exact); "
               "qualified: held-out fidelity bands met", .identity = {{{"g4-v1", "v1"}, {"g4-a8-v1", "v1"}}}},
    // Decode attention at depth (global layers): int8 KV groups (kv-shadow-i8g16-v1: one FP16 scale per 16 features)
    // from the per-stream mirror, split-K over 128-key tiles, FP32 softmax and sums, ordered merge (g4-dattn-f2;
    // g4-dattn-f1 = FP16 operands, selectable). Gate v2 decode (dattn_gate_receipt): FAST fails (per-window dNLL),
    // TURBO passes, so FAST runs the exact attention and TURBO runs g4-dattn-f2 in the bands of its timing rows
    // (dattn_band rows in ladder_rows). The decode attention identity in every receipt states the KV read precision.
    // STRIX_G4_DECODE_ATTN=exact is the OFF switch.
    {.name = "decode_attention", .env = "STRIX_G4_DECODE_ATTN", .value = {"exact", "exact", "exact", "g4-dattn-f2"},
     .builtin = "exact", .required = {false, false, false, false}, .ready = {true, true, true, true},
     .runnable = {true, true, true, true}, .kind = Kind::bit_changing, .apps = engine | decode_bench, .off = "exact",
     .source = dattn_gate_receipt, .identity = {{{"exact", "v1"}, {"g4-dattn-f2", "v1"}}}},
    // A8 FFN epilogue fused into the A8 PLE-gate linear prologue: active whenever the g4-a8-v1 decode identity
    // runs (a no-op otherwise); ids and bytes equal the separate epilogue. STRIX_G4_A8_FFN_PLE_FUSE=0 switches it off.
    {.name = "a8_ffn_ple_fuse", .env = "STRIX_G4_A8_FFN_PLE_FUSE", .value = {"1", "1", "1"}, .builtin = "1",
     .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine | decode_bench, .off = "0",
     .source = "g4-a8-v1 FFN epilogue fused into the PLE-gate linear: ids and bytes == separate epilogue (0 = off)", .identity = {{{"1", "v1"}, {"0", "v1"}}}},
    // Drafter: <model dir>/drafter-mtp when present, --draft-mtp DIR overrides, --draft off or
    // STRIX_G4_DRAFT=0 switches it off. Missing weights never fail: decode runs exact without it.
    {.name = "draft", .env = "STRIX_G4_DRAFT", .option = "--draft-mtp", .value = {"mtp-auto", "mtp-auto", "mtp-auto"},
     .builtin = "off", .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .asset = true, .off = "0",
     .source = "MTP assistant drafter: target-verified windows, bounded native frames (STRIX_G4_DRAFT_MULTI=0 off)", .identity = {{{"off", "v1"}, {"mtp-auto", "v1"}, {"0", "v1"}}}},
    {.name = "draft_mode", .env = "STRIX_G4_DFLASH", .option = "--dflash", .value = {"auto", "auto", "auto"},
     .builtin = "auto", .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0", .source = "draft admission auto with per-stream and batch policy", .identity = {{{"auto", "v1"}, {"0", "v1"}}}},
    // C1 MTP drafter-confidence window: the window only selects how many drafted tokens are verified (ids == OFF).
    // Unset = per drafter (drafter-mtp/config.json confidence_tau, else the builtin tau for known weights, else 0.6);
    // a number forces tau; STRIX_G4_MTP_CONF=0 switches it off (AutoPolicy windows as before).
    {.name = "draft_window", .env = "STRIX_G4_MTP_CONF", .value = {"auto", "auto", "auto"}, .builtin = "auto",
     .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0",
     .source = "gemma4/e4b-mtp2: confidence-gated C1 MTP window, ids == OFF; gate EN untuned 85.6 -> 97.6 tok/s", .identity = {{{"auto", "v1"}, {"0", "v1"}}}},
    // Cost-aware long-context window: when the stream's measured draft cost per depth is >= 0.04 x its measured one-row
    // pass (long contexts), start at one depth, extend while P >= 0.6, verify P >= 0.15. Exact. 0 = off.
    {.name = "draft_window_long", .env = "STRIX_G4_MTP_CONF_LONG", .value = {"auto", "auto", "auto"}, .builtin = "auto",
     .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0",
     .source = "cost-aware long-context MTP window (measured draft cost per depth vs one-row pass), ids == OFF", .identity = {{{"auto", "v1"}, {"0", "v1"}}}},
    // Prompt lookup (n-gram) drafting, exact: auto = per-request selector beside the MTP drafter (drafts only on a strong
    // match, backs off on misses; measured equal to the drafter alone) and lookup drafting when no drafter is loaded
    // (agent prompts 48.2 -> 114.9, 49.3 -> 122.9 tok/s); 0 = off.
    {.name = "draft_lookup", .env = "STRIX_G4_LOOKUP", .value = {"auto", "auto", "auto"}, .builtin = "auto",
     .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0",
     .source = "prompt-lookup drafting, ids == OFF; beside the MTP drafter equal, without a drafter agent 48.2 -> 114.9 tok/s", .identity = {{{"auto", "v1"}, {"0", "v1"}}}},
    // HTTP serve: up to eight chat requests share one coordinator and decode together; each request's ids equal the
    // request served alone. STRIX_G4_SERVE_BATCH=0 serves one chat job at a time.
    {.name = "serve_batch", .env = "STRIX_G4_SERVE_BATCH", .value = {"continuous", "continuous", "continuous"},
     .builtin = "continuous", .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0",
     .source = "continuous batching in serve: concurrent requests == each alone (greedy, seeded sampling, thinking "
               "budget, streaming) on g4-v1, g4-a8-v1 and g4-exl3-v3", .identity = {{{"continuous", "v1"}, {"0", "v1"}}}},
    {.name = "exl3_route", .option = "--exl3-arm", .value = {"", "", "pack"}, .builtin = "off",
     .required = {false, false, true}, .ready = {true, true, true}, .runnable = {true, true, true}, .kind = Kind::pack,
     .apps = all_apps, .asset = true, .source = "EXL3 pack route (--exl3-arm)", .identity = {{{"off", "v1"}, {"pack", "v1"}}}},
    // Fixed per pack and session from the arm and --streams (crossover table in exl3/format.hpp);
    // STRIX_G4_EXL3_IDENTITY=v1|v2|v3 forces it, the same for the command line and the server.
    {.name = "exl3_identity", .env = "STRIX_G4_EXL3_IDENTITY", .value = {"", "", "auto"}, .builtin = "auto",
     .required = {false, false, false}, .ready = {false, false, true}, .runnable = {false, false, true},
     .kind = Kind::pack, .apps = engine,
     .source = "auto-select per pack and --streams: M4/M6 g4-exl3-v3 always, M5 v3 at >= 8 streams, else v1", .identity = {{{"auto", "v1"}}}},
    // Prompt prefill route. DEFAULT and QUALITY run prefill-exact. STRIX_G4_PREFILL_IDENTITY=exact keeps prefill-exact
    // (the OFF switch under fast); =v1 / =v2 select a WMMA route explicitly.
    // =a8 (only with STRIX_G4_IDENTITY=g4-a8-v1): g4-a8-v1 linears on 512-row chunks; prompt rows equal the a8
    // decode of the same rows; otherwise prefill-exact runs. FAST runs =fast: g4-wmma-pf-v1 (FP16 WMMA linears,
    // canonical attention) on Q4_K_M packs, qualified by fast_prefill_receipt; a8 on other non-EXL3 packs.
    {.name = "prefill_route", .env = "STRIX_G4_PREFILL_IDENTITY", .value = {"exact", "fast", "exact"}, .builtin = "exact",
     .required = {false, true, false}, .ready = {true, !fast_prefill_receipt.empty(), true}, .runnable = {true, true, true},
     .kind = Kind::bit_changing, .apps = engine, .target = "g4-wmma-pf-v1",
     .source = "fast: g4-wmma-pf-v1 prompt prefill on Q4_K_M packs (FP16 WMMA linears, canonical attention; the last <= 8 "
               "prompt rows and the anchor run the g4-a8-v1 decode; frozen FAST gate + v1/a8 pair receipt; not bitwise "
               "vs exact prefill), a8 on other non-EXL3 packs; =a8 keeps the previous fast route; default and quality run "
               "prefill-exact as many-row chunks (STRIX_G4_PREFILL_EXACT_MANYROW=0 = eight-row passes); =v1 / =v2 select "
               "g4-wmma-pf-v1 / -v2 on any non-EXL3 pack", .identity = {{{"exact", "v1"}, {"fast", "g4-wmma-pf-v1"}}}},
    // Engine prompt attention on the WMMA prefill routes (v1/v2 only; exact, a8 and EXL3 routes ignore it):
    // fast runs g4-flash-attn-v1 (shared dense flash core: big query tiles, K/V once per work-group in LDS, FP16
    // WMMA, FP32 online softmax); =wmma selects g4-wmma-attn-v1, =canonical is the OFF switch.
    {.name = "prefill_route_attention", .env = "STRIX_G4_PREFILL_ATTN", .value = {"canonical", "flash", "canonical"},
     .builtin = "canonical", .required = {false, false, false}, .ready = {true, !fast_prefill_attention_receipt.empty(), true},
     .runnable = {true, true, true}, .kind = Kind::bit_changing, .apps = engine, .target = "g4-flash-attn-v1",
     .source = "fast: g4-flash-attn-v1 prompt attention on the g4-wmma-pf-v1 route (Q4_K_M); =wmma selects "
               "g4-wmma-attn-v1, =canonical keeps the canonical attention; default and quality never reach a WMMA prefill route", .identity = {{{"canonical", "v1"}, {"flash", "g4-flash-attn-v1"}}}},
    // EXL3 packs: the pack's held-out bands were measured on g4-exl3-wmma-pf-v1 prompts (panel WMMA linears,
    // canonical attention); QUALITY targets that identity once its receipt lands, exact runs until then.
    {.name = "exl3_prefill", .env = "STRIX_G4_EXL3_PREFILL", .value = {"", "", "wmma"}, .builtin = "exact",
     .required = {false, false, false}, .ready = {false, false, false}, .runnable = {false, false, true},
     .kind = Kind::bit_changing, .apps = engine, .target = "g4-exl3-wmma-pf-v1",
     .source = "pending: g4-exl3-wmma-pf-v1 qualification receipt (EXL3 FP16 panels on the WMMA prefill GEMMs); "
               "exact runs the many-row EXL3 core until then", .identity = {{{"exact", "v1"}, {"wmma", "g4-exl3-wmma-pf-v1"}}}},
    // The prefill bench (DevicePrefill) implements only g4-wmma-pf-v1 linears: its builtin is unqualified, so the
    // bench refuses every profile without --allow-pending (measure exact prefill through the decode app's prompt).
    {.name = "prefill_linears", .env = "STRIX_G4_PREFILL", .value = {"exact", "wmma", "exact"}, .builtin = "wmma",
     .required = {true, true, true}, .ready = {false, false, false}, .runnable = {false, true, false},
     .kind = Kind::bit_changing, .apps = prefill_bench, .builtin_unqualified = true,
     .target = "g4-wmma-pf-v1",
     .source = "the prefill bench runs WMMA prefill linears (g4-wmma-pf-v1; STRIX_G4_PREFILL_LINEAR_POLICY selects "
               "g4-wmma-pf-v2), stamped unqualified here: the engine applies the qualified identity per profile and "
               "pack; measure prefill-exact through strix-gemma4-decode prompt prefill", .identity = {{{"wmma", "v1"}, {"exact", "g4-wmma-pf-v1"}}}},
    {.name = "prefill_attention", .env = "STRIX_G4_PREFILL_ATTN", .value = {"canonical", "wmma", "canonical"},
     .builtin = "canonical", .required = {false, true, false}, .ready = {true, false, true}, .runnable = {true, true, true},
     .kind = Kind::bit_changing, .apps = prefill_bench, .target = "g4-wmma-attn-v1",
     .source = "pending: WMMA attention is unqualified; the qualified prefill identities use canonical attention", .identity = {{{"canonical", "v1"}, {"wmma", "g4-wmma-attn-v1"}}}},
    {.name = "prefill_canonical_kernel", .env = "STRIX_G4_PREFILL_CANON_KERNEL", .value = {"1", "1", "1"},
     .builtin = "1", .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = prefill_bench,
     .source = "whole-chunk canonical attention, byte-equal to the 8-row loop", .identity = {{{"1", "v1"}}}},
    // MTP assistant matrices repacked to Q8_0 at load, in every profile: the assistant only proposes, greedy target
    // verification decides every emitted token, so ids equal the BF16 assistant's and drafting off. The drafter
    // identity in the receipt states the matrices. STRIX_G4_MTP_Q8=0 keeps the checkpoint's BF16 matrices.
    {.name = "mtp_q8", .env = "STRIX_G4_MTP_Q8", .value = {"1", "1", "1"}, .builtin = "1",
     .required = {false, false, false}, .ready = {true, true, true}, .runnable = {true, true, true},
     .kind = Kind::exact, .apps = engine, .off = "0",
     .source = "Q8_0 assistant matrices at load (0 = the checkpoint's BF16 matrices); target verification owns the "
               "emitted tokens: ids == OFF", .identity = {{{"1", "g4-mtp-q8_0-v1"}, {"0", "v1"}}}},
    {.name = "prefill_linear_policy", .env = "STRIX_G4_PREFILL_LINEAR_POLICY", .kind = Kind::bit_changing,
     .apps = prefill_bench, .source = "explicit-only per-site WMMA operand policy; app-level v1/v2 identities own the runtime policy", .identity = {{{"", "g4-wmma-pf-v1"}}}},
};
using strix::profile::environment;
void escape(std::string& out, std::string_view text) {
    out += '"';
    for (const char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) {
            constexpr char digits[] = "0123456789abcdef";
            out += "\\u00"; out += digits[(c >> 4) & 15]; out += digits[c & 15];
        } else out += c;
    }
    out += '"';
}
const std::string* lookup(const Pairs& pairs, std::string_view key) {
    const std::string* found = nullptr;
    for (const auto& [k, v] : pairs) if (k == key) found = &v;
    return found;
}
// Ladder rows of this table (resolve() always reads them): incumbent grants of the qualified fast cells the resolver ran
// before the ladder rule.
constexpr strix::profile::LadderRow ladder_rows[] = {
    strix::profile::incumbent_cell("decode_identity", "g4-a8-v1", strix::profile::Name::fast,
                                   "g4-a8-v1: held-out fidelity bands met", "v1"),
    strix::profile::incumbent_cell("prefill_route", "fast", strix::profile::Name::fast, fast_prefill_receipt, "g4-wmma-pf-v1"),
    strix::profile::incumbent_cell("prefill_route_attention", "flash", strix::profile::Name::fast,
                                   fast_prefill_attention_receipt, "g4-flash-attn-v1"),
    // g4-dattn-f2 in TURBO from 8K up (8K/32K/64K decode +8.9 / +46 / +82 %, noise <= 2 %); 256..2K prompts are within
    // noise (the 2K gate passed, its +4.9 % did not clear the noise bar) and stay exact.
    dattn_band(8192, 32767, 1.089, 0.02),
    dattn_band(32768, 65279, 1.460, 0.01),
    dattn_band(65280, 65536, 1.819, 0.01),
};
} // namespace

std::span<const Lever> levers() { return table; }
bool promotion_key_wanted(std::string_view request) { return strix::profile::promotion_key_wanted(ladder_rows, request); }

const char* status_name(Status status) {
    switch (status) {
    case Status::set: return "profile";
    case Status::explicit_env: return "explicit-env";
    case Status::explicit_cli: return "explicit-cli";
    case Status::builtin: return "builtin";
    case Status::pending: return "pending";
    case Status::unqualified: return "unqualified";
    case Status::absent: return "absent";
    case Status::off: return "off";
    }
    return "unknown";
}
Name parse(std::string_view value) {
    // Preserve the app's legacy diagnostic while sharing the name parser.
    if (!strix::profile::is_name(value))
        throw std::invalid_argument("profile must be exact (default), fast, turbo or quality");
    return strix::profile::parse(value);
}
strix::profile::ExecutionReceipt host_receipt(strix::profile::NumericalIdentity known) {
    strix::profile::ExecutionReceipt receipt;
    receipt.engine = "gemma4";
    receipt.implementation = "gemma4-profile";
    receipt.identity = std::move(known);
    return receipt;
}
const char* app_name(App app) {
    switch (app) {
    case App::engine: return "engine";
    case App::decode_bench: return "decode-bench";
    case App::prefill_bench: return "prefill-bench";
    }
    return "unknown";
}
const Entry* Resolution::find(std::string_view lever) const {
    for (const auto& entry : entries) if (entry.lever->name == lever) return &entry;
    return nullptr;
}
bool Resolution::active(std::string_view lever) const {
    const auto* entry = find(lever);
    return entry && (entry->status == Status::set || entry->status == Status::unqualified || entry->status == Status::explicit_env ||
                     entry->status == Status::explicit_cli) &&
           entry->value != entry->lever->builtin;
}
std::string Resolution::drafter() const {
    const auto* entry = find("draft");
    if (!entry) return "n/a";
    switch (entry->status) {
    case Status::off: return "off (switch)";
    case Status::absent: return "absent";
    case Status::builtin: return "off";
    case Status::pending: return "pending (" + std::string(entry->lever->source) + ")";
    case Status::unqualified: return "on (" + entry->value + ", unqualified)";
    default: return "on (" + entry->value + ")";
    }
}
std::string Resolution::qualification() const {
    return strix::profile::qualification_summary(entries, [](const Entry& entry) {
        return strix::profile::qualification_status(entry, entry.lever->off);
    });
}
std::string Resolution::json() const {
    std::string out = "{\"profile\":";
    escape(out, profile::name(name));
    if (name == Name::quality) out += strix::profile::ProfileContract{name, name}.fields();
    out += ",\"app\":";
    escape(out, app_name(app));
    out += ",\"qualification\":";
    escape(out, qualification());
    if (find("draft")) {
        out += ",\"drafter\":";
        escape(out, drafter());
    }
    out += ",\"levers\":{";
    std::string pending, unqualified;
    bool first = true;
    for (const auto& entry : entries) {
        if (!first) out += ',';
        first = false;
        escape(out, entry.lever->name);
        out += ":{\"value\":";
        escape(out, entry.value);
        out += ",\"status\":";
        escape(out, status_name(entry.status));
        out += ",\"switch\":";
        escape(out, entry.lever->env.empty() ? entry.lever->option : entry.lever->env);
        out += ",\"kind\":";
        escape(out, kind_name(entry.lever->kind));
        out += ",\"source\":";
        escape(out, entry.lever->source);
        if (!entry.ladder.empty()) {
            out += ",\"ladder\":";
            escape(out, entry.ladder);
        }
        out += '}';
        if (entry.status == Status::pending) {
            if (!pending.empty()) pending += ',';
            pending += "{\"lever\":";
            escape(pending, entry.lever->name);
            pending += ",\"target\":";
            escape(pending, entry.target);
            pending += ",\"runs\":";
            escape(pending, entry.value);
            pending += '}';
        }
        if (strix::profile::qualification_status(entry, entry.lever->off) == strix::profile::Status::unqualified) {
            if (!unqualified.empty()) unqualified += ',';
            escape(unqualified, entry.lever->name);
        }
    }
    out += "},\"pending\":[" + pending + "],\"unqualified\":[" + unqualified + "]}";
    return out;
}

Resolution resolve(Name profile, App app, const Inputs& inputs, std::span<const Lever> levers) {
    Resolution out;
    out.name = profile;
    out.app = app;
    const auto* allow = environment(inputs.env, "STRIX_G4_PROFILE_ALLOW_PENDING");
    out.allow_pending = inputs.allow_pending || (allow && std::string_view(allow) == "1");
    // The lower arm the ladder rows are bound to: the explicit settings below run in every tier; a lever outside this
    // app never runs (its builtin).
    const auto explicit_value = [&](const Lever& lever) -> std::optional<std::string_view> {
        if (!(lever.apps & unsigned(app))) return std::string_view(lever.builtin);
        const auto off = [&](std::string_view v) { return !lever.off.empty() && (v == lever.off || v == "off"); };
        const auto* given = lookup(inputs.cli, lever.name);
        const char* exported = lever.env.empty() ? nullptr : environment(inputs.env, std::string(lever.env).c_str());
        if ((given && off(*given)) || (!given && exported && off(exported))) return std::string_view("off");
        if (given) return std::string_view(*given);
        if (exported && !lever.asset) return std::string_view(exported);
        // An asset lever runs what discovery resolved. An undeclared asset identity cannot bind a timing receipt.
        if (lever.asset) {
            const auto* asset = lookup(inputs.assets, lever.name);
            return asset ? std::string_view(*asset) : std::string_view(lever.builtin);
        }
        return std::nullopt;
    };
    const auto regime = strix::profile::measured_receipt_regime(inputs.regime, inputs.env);
    strix::profile::resolve_rows(levers, profile, regime, out.allow_pending, inputs.ladder, ladder_rows,
        [&](const Lever& lever, unsigned c) {
            return strix::profile::column_admission(lever, c, out.allow_pending, strix::profile::model_preset());
        }, explicit_value, [app](const Lever& lever) { return (lever.apps & unsigned(app)) != 0; },
        [&](const Lever& lever, unsigned column, const auto& admit, strix::profile::LadderCell cell) {
            const auto wanted = lever.value[column];
            const auto refuse = [&](std::string_view why) {
                throw std::invalid_argument(std::string("profile '") + profile::name(profile) + "' requires " +
                                            std::string(lever.name) + " = " + std::string(wanted) + ": " + std::string(why));
            };
            const auto switched_off = [&](std::string_view v) { return !lever.off.empty() && (v == lever.off || v == "off"); };
            const auto* given = lookup(inputs.cli, lever.name);
            const auto* asset = lever.asset ? lookup(inputs.assets, lever.name) : nullptr;
            const char* exported = lever.env.empty() ? nullptr : environment(inputs.env, std::string(lever.env).c_str());
            Entry entry{&lever, std::string(wanted), Status::set, {}};
            if ((given && switched_off(*given)) || (!given && exported && switched_off(exported))) {
                // Off switches win over the profile and over asset discovery.
                entry.value = "off";
                entry.status = Status::off;
            } else if (given) {
                entry.value = *given;
                entry.status = Status::explicit_cli;
            } else if (exported && !lever.asset) {
                entry.value = exported;
                entry.status = Status::explicit_env;
            } else if (exported) {
                // A non-off env on an asset lever asks for it; the path still comes from discovery.
                if (asset) { entry.value = *asset; entry.status = Status::explicit_env; }
                else { entry.value = std::string(lever.builtin); entry.status = Status::absent; }
            } else if (wanted.empty()) {
                return;
            } else {
                entry.ladder = std::move(cell.route);
                entry.ladder_reference = std::move(cell.reference);
                const bool lowered_turbo = profile == Name::turbo && cell.tier == Name::fast;
                const auto selected_column = lowered_turbo ? strix::profile::value_column(lever, cell.tier) : column;
                const auto admission = cell.benchmark ? strix::profile::Status::unqualified : admit(selected_column);
                if (profile == Name::turbo) entry.value = cell.value;
                // Out of every band of a column the gate admitted: a decided builtin, not a pending qualification.
                const bool out_of_band = cell.out_of_band && cell.value == lever.builtin && admission == strix::profile::Status::set;
                if (out_of_band) {
                    entry.value = lever.builtin;
                    entry.status = Status::builtin;
                } else if ((!entry.ladder.empty() && cell.value == lever.builtin) ||
                    admission == strix::profile::Status::pending) {
                    if (lever.builtin_unqualified)
                        refuse(std::string(lever.source) + (entry.ladder.empty()
                            ? (lever.runnable[column] ? " (--allow-pending runs the unqualified implementation, benchmarking only)" : "")
                            : ": " + entry.ladder));
                    entry.target = lever.target.empty() ? wanted : lever.target;
                    entry.value = lever.builtin;
                    entry.status = Status::pending;
                } else if (admission == strix::profile::Status::set && entry.value == lever.builtin) {
                    entry.status = Status::builtin;
                } else {
                    if (admission == strix::profile::Status::unqualified) entry.status = Status::unqualified;
                    if (lever.asset) {
                        if (asset) entry.value = *asset;
                        else if (lever.required[selected_column] && admission == strix::profile::Status::set)
                            refuse("pass " + std::string(lever.option) + (app == App::engine ? "" : " (not available in this app)"));
                        else { entry.value = lever.builtin; entry.status = Status::absent; }
                    }
                }
            }
            if (lever.name == "decode_attention" && profile == Name::standard &&
                (entry.value == "g4-dattn-f1" || entry.value == dattn_form_value)) {
                namespace kvp = strix::session::kv_precision;
                kvp::Request request;
                kvp::set(request, entry.value == dattn_form_value ? "int8" : "fp16", lever.env);
                (void)resolve_kv(profile, request, true);
            }
            if ((entry.status == Status::explicit_env || entry.status == Status::explicit_cli) && !lever.asset &&
                entry.value != lever.builtin) {
                // An explicit request for a value that a column declares but no column can run here is refused.
                bool declared = false, runnable = false;
                for (std::size_t p = 0; p < lever.value.size(); ++p) {
                    if (p == static_cast<std::size_t>(Name::turbo) && lever.value[p].empty()) continue;
                    if (lever.value[p] == entry.value) { declared = true; runnable |= lever.runnable[p]; }
                }
                if (declared && !runnable)
                    throw std::invalid_argument(std::string(lever.env.empty() ? lever.option : lever.env) + "=" + entry.value +
                                                " is not in this build (" + std::string(lever.source) + ")");
            }
            out.entries.push_back(std::move(entry));
    });
    if (app == App::engine) {
        const auto* given = lookup(inputs.cli, packed_ple_lever);
        const char* exported = environment(inputs.env, packed_ple_switch);
        const auto value = given ? std::string_view(*given) : exported ? std::string_view(exported) : std::string_view{};
        if (value == "1") {
            if (profile != Name::fast && profile != Name::turbo)
                throw std::invalid_argument("STRIX_G4_PREFILL_PACKED_PLE=1 requires FAST or TURBO");
            out.entries.push_back({&packed_ple_prefill, "1", given ? Status::explicit_cli : Status::explicit_env});
        } else if (!value.empty() && value != "0") {
            throw std::invalid_argument("STRIX_G4_PREFILL_PACKED_PLE must be 0 or 1");
        }
    }
    if (app == App::engine && (profile == Name::fast || profile == Name::turbo)) {
        const auto* given = lookup(inputs.cli, low_bit_prefill.name);
        const char* exported = environment(inputs.env, prefill::low_bit_switch);
        if (given || exported) {
            const std::string_view value = given ? std::string_view(*given) : std::string_view(exported);
            const auto mode = prefill::parse_low_bit(value);
            const auto status = mode == prefill::LowBit::off ? Status::off : given ? Status::explicit_cli : Status::explicit_env;
            out.entries.push_back({&low_bit_prefill, mode == prefill::LowBit::off ? "off" : std::string(value), status});
        }
    }
    return out;
}

session::kv_precision::Resolution resolve_kv(Name tier, const session::kv_precision::Request& request, bool device) {
    auto caps = kKvCaps;
    if (!device) caps.supported = 0U;
    return session::kv_precision::resolve(tier, request, caps);
}

std::string_view kv_decode_form(session::kv_precision::Precision precision) {
    using session::kv_precision::Precision;
    if (precision == Precision::int8) return dattn_form_value;
    if (precision == Precision::fp16) return "g4-dattn-f1";
    return "exact";
}

void observe_kv(session::kv_precision::Resolution& kv, const Resolution& profile) {
    namespace kvp = session::kv_precision;
    const auto* entry = profile.find("decode_attention");
    if (!entry || (entry->value != "g4-dattn-f1" && entry->value != dattn_form_value)) return;
    const auto precision = entry->value == dattn_form_value ? kvp::Precision::int8 : kvp::Precision::fp16;
    if (kv.precision != precision) kv.source = kvp::Source::lever;
    kv.precision = precision;
    kv.form = kKvCaps.form(precision);
    kv.note = "global decode mirror; native FP32 master";
}

std::vector<std::string> Resolution::notices() const {
    std::vector<std::string> out;
    for (const auto& entry : entries)
        if (entry.status == Status::pending)
            out.push_back(std::string("profile ") + profile::name(name) + ": " + std::string(entry.lever->name) + " pending " +
                          entry.target + " (" + entry.value + " runs)");
    for (const auto& entry : entries) if (!entry.ladder.empty()) out.push_back(entry.ladder);
    return out;
}

std::string_view prefill_route(std::string_view requested, std::int32_t gguf_file_type, bool exl3_pack) {
    if (requested.empty() || requested == "exact") return "exact";
    if (requested != "v1" && requested != "v2" && requested != "a8" && requested != "fast")
        throw std::invalid_argument("STRIX_G4_PREFILL_IDENTITY must be exact, v1, v2, a8 or fast");
    if (exl3_pack) return "exact"; // EXL3 packs: STRIX_G4_EXL3_PREFILL selects their route
    // fast: v1 on the Q4_K_M pack its receipt covers; the a8 route (prompt rows == g4-a8-v1 decode rows) elsewhere.
    if (requested == "fast") return gguf_file_type == gguf_file_type_q4_k_m ? "v1" : "a8";
    return requested;
}
PrefillRouteChoice prefill_route_for_decode(std::string_view route, std::string_view decode_identity) {
    if (decode_identity.empty()) decode_identity = "g4-v1";
    if (route == "a8" && decode_identity != "g4-a8-v1")
        return {"exact", "gemma4 prefill: STRIX_G4_PREFILL_IDENTITY=a8 needs decode identity g4-a8-v1 (decode is " +
                         std::string(decode_identity) + "); prefill-exact runs"};
    return {route, {}};
}
void apply(const Resolution& resolution) {
    for (const auto& line : resolution.notices()) std::cerr << line << '\n';
    for (const auto& entry : resolution.entries) {
        const auto& lever = *entry.lever;
        if ((entry.status != Status::set && entry.status != Status::unqualified) || lever.env.empty() || lever.asset ||
            !lever.off.empty())
            continue;
        const std::string name(lever.env);
#ifdef _WIN32
        if (_putenv_s(name.c_str(), entry.value.c_str()) != 0)
#else
        if (setenv(name.c_str(), entry.value.c_str(), 0) != 0)
#endif
            throw std::runtime_error("cannot export profile switch " + name);
    }
}

bool take_option(int argc, char** argv, int& i, std::optional<Name>& out) {
    if (std::string_view(argv[i]) != "--profile" || i + 1 >= argc) return false;
    const std::string_view next = argv[i + 1];
    if (!strix::profile::is_name(next)) return false;
    out = parse(next);
    ++i;
    return true;
}

} // namespace strix::gemma4::profile
