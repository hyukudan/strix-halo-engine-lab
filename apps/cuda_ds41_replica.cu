#include "strix/spec/cost/miss_budget_controller.hpp"
// strix-cuda-ds41-replica: the deepseek41 R1 decode as an independent replica on one CUDA device with streamed routed
// experts (design notes): every layer's dense part here (CudaPrefill::step, graphs), the routed experts
// in tierstream's device-gated arena of `--arena-gib` (least recently used out at token boundaries) and every other
// expert in its pinned host tier, missing / predicted experts copied in over PCIe by the library at each MoE site (TierSite).
//
//   strix-cuda-ds41-replica MODEL.gguf --import-state STATE --ref PAIR_LOG [--steps N] --arena-gib G [--spares N]
//       [--arena-gib auto|G (default 80)] [--arena-headroom-gib G (auto: default 1.5)] [--positions N (alias --max-positions)]
//       [--host-spares N] [--predict K] [--prefetch-layer N] [--prefetch-token N] [--pressure-spares N]
//       [--vision TOWER [--vision-tensor] --image IMAGE] [--rot-lut-pack PACK [--rot-lut-stream] [--trust-local-slim]]
//       [--phases exact0,pressure,exact8,chats8,chats0] [--routes ROUTES [--seqmod M:K]] [--chats I,J,..
//       --slots N (1..16, default 1): native greedy chats0 / schats0. Slot zero is reserved internally for
//       prompt ingestion. --max-rows budgets the packed batch (default min(4N,32), at least one row per slot).
//       In packed --serve mode each request selects one TSV chat and one of these phases, with optional
//       --chat-prompt and --chat-steps. The done record contains the greedy ids, including the prompt prediction.
//       --chat-prompt P --chat-steps N --seqs-file SEQS] [--timing] [--json OUT] [--timeline OUT] [--verify N]
//       [--engram MODE] [--host-margin-gib G] [--fuse-hc] [--fuse-shared] [--no-lean-state]
//       [--k2-experts PACK_DIR [--k2-pass-rows N] [--k2-prompt-pass-rows N|auto] [--k2-mma | --k2-mma-min-rows N]]
//
// --k2-experts PACK_DIR (or STRIX_DS41_K2_EXPERTS=1 with STRIX_DS41_K2_PACK; FAST lever decode_k2_experts, default off,
// unqualified): every routed expert of every layer from a K2 / K1 / mixed K2+K1 trellis pack resident on this device
// (strix/cuda/ds41_k2_experts.hpp, K2Experts::bind). MODEL.gguf may be the slim base (placeholder routed banks; the
// pack plans every layer and the load records slim-banks=k2:<identity>:<fingerprint>). The tier site runs in its
// external form (no tierstream arena, pinned tier or prediction): decode and verify steps replay CUDA graphs, prompt
// tiles of --prompt-rows rows (up to 4096) run as routed prompts on the same bank. No --rot-lut-pack, exact phases,
// census or --verify; fresh chats start at position 0 without --import-state; sessions are off.
// --prompt-timing: the prompt_timing event (rows, windows, seconds, tok/s: host wall clock of the prompt ingest) without
// the device events of --timing. --prompt-op-timing (diagnostic; adds events, never quote its tok/s): the prompt_ops
// event, the device ms of each step op summed over the prompt tiles.
// --fast-dense (FAST lever, default off, quality gate not run): prompt tiles (routed prompts and sweeps) run the dense
// Q8_0 x A8 sites and the shared expert on the relaxed int8 GEMM (cuda_ds41_dense_fast.hpp: not the exact bits);
// decode and verify steps keep the exact kernels. Off (the default) and --baseline keep every bit.
// --prompt-tile-kernels (EXACT schedule, default off pending its identity record): prompt tiles run the router, the
// Engram projection, the dense Q8_0 x A8 sites and the shared expert on the prefill-shape kernels (same bits as the
// decode kernels for any row count); --fast-dense takes the dense sites and the shared expert when both are given.
// --k2-pass-rows: rows per trellis pass (default 256); --k2-mma: the unqualified FP16 Tensor Core draft arithmetic.
// --k2-prompt-pass-rows N|auto (default auto; 0 = off, the incumbent passes): prompt tiles wider than --k2-pass-rows run
// in passes of up to N rows (auto = --prompt-rows), admitted once after loading against the free device memory minus --arena-headroom-gib, the
// graph reserve and the session capture reserve (and the --vram-total-gib cap); an EXACT schedule (same bits), narrowed
// or refused when it does not fit. --k2-mma-min-rows N (default 0 = off; excludes --k2-mma): per-group dispatch in
// prompt passes (more than --max-rows rows), union groups of at least N entries on the Tensor Core draft core, smaller
// groups on the exact split core (identity cuda-trellis-experts-k21-mixed-v1:N); decode and verify windows keep the
// exact kernels.
//
// Defaults: dsrtxk, fusions, deferred records, router form 2, qakv-s1, unpadded q8-r1,
// keep-64, warm controller (chat scope), deferred WB, Engram RAM 512 MB, pipelined load.
// Off: --dsrtxk-off --fuse-off --records-inline --router-pf0 --qakv-auto --q8-r1-off
// (--q8-r1-pad: padded form), --draft-keep 0 --controller-prior none --controller-costs none
// --no-wb-defer --engram-cache-mb 0; DG_LOAD_SERIAL=1. --host-spares defaults to 48.
// Arena GiB: keep64=74.8, keep32=76.5, full=71.5, no draft=80; --arena-gib overrides.
// Vocab: auto directory from STRIX_DS41_DRAFT_VOCAB or beside draft, else full.
// Serve: --warmup-graphs 0,8, auto model.gguf.residency seed/save (STRIX_DS41_RESIDENCY override).
// --warmup-graphs none / --residency-seed none / --residency-save none disable each.
// --baseline restores old defaults at that argument; later flags override each item.
// STRIX_DS41_RTX_BASELINE=1 applies baseline before all arguments. --print-config emits
// resolved JSON and exits before CUDA, fixtures or model reads (dummy model paths allowed; --draft under caps
// reads the model's GGUF header when it can).
// --profile default|fast|quality|turbo (STRIX_DS41_PROFILE; strix/profiles/ds41_rtx.hpp): one switch for every lever. default (= no
// --profile) is today's configuration; quality = default (no higher-precision expert pack on the RTX); fast = default +
// the qualified fast-only levers (none yet: they are listed as pending and not used). Per-lever options stay as expert
// overrides (CLI > environment > profile > builtin); --allow-pending (STRIX_DS41_PROFILE_ALLOW_PENDING=1) runs a pending
// lever that is in this build, for benchmarks only (receipts "unqualified: <rows>"). The resolution is the "profile"
// object of --print-config / the census effective_config and the run's first "profile" event.
// Turbo inherits fast. --fast-attention [--fast-index] opts into unqualified routed prompt kernels.
// --chat-ids emits generated tokens for offline comparison after timing. Treat logs as model output.
//
// Phases, in the given order, in one loaded process (each re-imports the state):
//   exact0 / exact<K>   greedy steps from the imported state with prediction off / K predicted experts per layer:
//                       every step compared with the pair's greedy log (fed token, argmax, logits FNV); the phase fails
//                       unless all `steps` positions are in the log and all match
//   pressure            exact0 with the free-slot target lowered to --pressure-spares (demand scratch banks, mid-token
//                       write-back collection and resurrections exercised); restored afterwards
//   chats<K>            the sequences of --chats: the first P tokens fed as R1 steps, then N greedy steps (timing)
// A device-side wait timeout fails the step at once. --routes: the seed order (the most used experts of the recorded
// routes outside test fold K of M start on the device). One JSON line per step (wall ms including the token boundary);
// --timeline: one line per (step, layer). --verify N: after the run, N expert byte checks against the file.
// tierstream is the only cache (the replica's own StreamCache + StreamSite were removed after the bitwise and A/B/A
// checks); --cache tierstream is accepted for the older scripts.
//
// Smoke mode (--layers N < 40, a small device): layers [0, N) only, no head; phases smoke<K> / smokep<K> feed the
// reference log's tokens and hash each step's output stream; smokep runs under the library's pressure knob (size the
// arena small with --arena-gib for forced misses, banks, write-backs). Every smoke phase must give the first smoke
// phase's hashes bitwise.
//
// Verify windows and DSpark speculation (design notes; --max-rows R: windows of up to R rows through the stream
// site, demand banks of a whole window union):
//   wforce<K>   windows of every (rows, kept) pair sequentially: rows 0..kept-1 the reference's tokens, the rest wrong tokens;
//               every kept row compared with the reference (fed, argmax, logits FNV), commit_window(kept); ends at the
//               same position as exact<K> with the same attention-state digest
//   spec<K>     greedy speculative decoding with the DSpark drafter (--draft FILE [--draft-device N] [--draft-vocab
//               SPEC] [--window controller|fixed:N|probe]): every committed row compared with the reference, the same end
//               position and state digest as exact<K>
//   schats<K>[b<B>]  the chats with speculation: the prompt fed in windows of R rows (all committed), then speculative
//               decoding of --chat-steps tokens (timing, one JSON line per window)
//   wsmoke<K>   (smoke mode) the wforce schedule on the output streams: every kept row equals the smoke phase's hash
// Acceptance tools (window sizes and logging only, the committed tokens stay the target's greedy tokens):
//   --window probe              the drafter runs at every position and the target verifies no draft (R1 windows): with
//                               --draft-trace, every position's five drafts and confidences (an uncensored acceptance
//                               record of the PRO's own greedy text, replayable offline for any window policy)
//   --draft-trace FILE          one JSON line per drafted window: phase, pos, input token t, verified drafts k, rows,
//                               accepted a, the five drafts d, their confidences c, the target's greedy token of every row g
//   --controller-prior FILE[:CAP]  every fresh window controller starts from a stored survival table
//                               (ds41_dspark_driver.hpp read_survival_table; CAP = observations kept per depth, default 64)
//   --controller-save FILE      the controller's survival table after every speculative phase / chat
//   --controller-costs C1,..,C6[,D]  with the prior: seeded window costs in ms (verify[R] = window cycle minus the draft
//                               step, R = 1..6; D = draft step), no initial sweep, exploration every
//                               --controller-explore N decisions (default 0 = never). --controller-learn defaults
//                               on for native three-tier plans. --no-controller-learn freezes cost updates.
//   --controller-prior-alt      with --controller-prior and --controller-scope chat: the prior only in occurrences 1, 2
//                               (mod 4) of each schats phase (A B B A in one process: cold, warm, warm, cold)
//   --probe-phase NAME[,NAME]   probe windows (as --window probe) only in those phases (e.g. spec0 for the state digest,
//                               schats0b0 for the record), the other phases as --window says
// The trace covers probe, fixed-window and compared (spec) phases only, never a timed controller arm; the survival table
// is saved after the phase's last window is credited (outside every timed cycle).
#include "strix/ds41_landing.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include "strix/env_flags.hpp"
#include "strix/ds41_replica_census.hpp"
#include "strix/ds41_tier_order.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/cuda/ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_sampled.hpp"
#include "strix/cuda/ds41_attention.hpp"
#include "strix/cuda/ds41_core.hpp"
#include "strix/cuda/ds41_hot_residency.hpp"
#include "strix/cuda/ds41_prefill.hpp"
#include "strix/cuda/ds41_router_v2.hpp"
#include "strix/cuda/ds41_tier_site.hpp"
#include "strix/cuda/moe_mxfp4.hpp"
#include "tierstream/ts.h"
#include "strix/cuda/ds41_k2_experts.hpp"
#include "strix/ds41_k2_slim.hpp"
#include "strix/cuda/core/l2_policy.hpp"
#include "strix/deepseek41_attention_state.hpp"
#include "strix/deepseek41_model.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include <iostream>
#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_files.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "strix/ds41_memory_budget.hpp"
#include "strix/ds41_rtx_schedule.hpp"
#include "strix/ds41_rtx_budget.hpp"
#include "strix/deepseek41/dspark/ds41_rtx_drafter_select.hpp"
#include "strix/profiles/ds41_rtx.hpp"
#include "strix/spec/draft/drafter_discovery.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/spec/selector/cohort_arms.hpp"
#include "strix/spec/hybrid_proposer.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/weight/file_receipt.hpp"

#include "cuda_ds41_replica_serve.hpp"
#include "strix/serve/continuous_slots.hpp"
#ifdef STRIX_DS41_HTTP
#include "deepseek41/serve/cuda_batch_bind.cuh"
constexpr bool common_http = true;
#else
constexpr bool common_http = false;
#endif
#include "cuda/core/token_sampling_patch.cuh"
#include "serve/thinking_loop_guard.hpp"
#include "strix/model_data/deepseek_v4_1_flash_1214.hpp"
#include "strix/serve/thinking_budget.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "cuda_ds41_replica_vision.hpp"
#include "cuda_ds41_replica_rows.hpp"
#include "cuda_ds41_session_draft.hpp"
#include "strix/exec/prefix_ring.hpp"
#include "cuda_ds41_replica_budget.hpp"

#include "strix/cuda/ds41_moe_v2.hpp"

#include <cuda_runtime.h>
#include "strix/levers.hpp"

#include <algorithm>
#include <exception>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace strix::ds41::cuda;

// --serve: the options a request may change (rs::runtime_options), restored to their launch values before each request
#define PERSIST_RUNTIME_VARS \
    qual_dump, state_file, ref_file, phases_arg, chats_arg, seqs_file, image_file, json_out, timeline_out, steps, chat_prompt, chat_steps, verify_n, warm, \
        chat_logits, pressure_free, pressure_recent, pf_layer, pf_token, window_arg, controller_scope, controller_prior, \
        controller_save, controller_prior_alt, controller_costs, controller_explore, controller_learn, learn_given, probe_phase, draft_vocab, \
        draft_trace, winpf_knobs, wb_alt, reset_cache, req_env, qual, wb_defer, flush_ready, controller_costs_given, evict, census

namespace {

namespace rs = strix::ds41::replica_serve;
// --serve: once the worker is loaded, a usage error belongs to the request (rc 2), never ends the worker
bool g_serving = false;

// --dense-nvfp4-onfly=keep: the steps enqueued in this scope are prompt steps (dense sites on the tiled Q8_0 forms).
struct OnflyPromptScope {
    CudaPrefill& p;
    explicit OnflyPromptScope(CudaPrefill& prefill) : p(prefill) { p.set_dense_onfly_prompt(true); }
    ~OnflyPromptScope() { p.set_dense_onfly_prompt(false); }
    OnflyPromptScope(const OnflyPromptScope&) = delete;
    OnflyPromptScope& operator=(const OnflyPromptScope&) = delete;
};

[[noreturn]] void usage(const char* why) {
    if (g_serving) throw rs::RequestReject(why);
    std::fprintf(stderr, "strix-cuda-ds41-replica: %s\n", why);
    std::fprintf(stderr, "  --native-experts DIR/desc.json [--native-mxfp4-fast] --engram-cache-mb 0..32768|auto\n");
    std::fprintf(stderr, "  --residency-seed FILE --residency-save FILE --pin-experts L:E[,L:E...]\n");
    std::fprintf(stderr, "  --weight-dirs LIST (; separated; empty disables) --drive-readers N (4) --weight-verify cached|always (cached)\n  Environment when absent: STRIX_WEIGHT_DIRS, STRIX_WEIGHT_VERIFY\n");
    std::fprintf(stderr, "  tiers: --vram-expert-gib G|auto (= --arena-gib) --ram-expert-gib G|auto (auto) --ram-inclusive-gib G|auto|0 (default 0, exclusive)\n"
                         "         --screened-lm-head|--no-screened-lm-head (off, greedy token-only windows of 1-8 rows)\n"
                         "         --ooo-subset|--no-ooo-subset (native, default off) --layer-span-prefill|--no-layer-span-prefill (native file tier) --hybrid-proposer|--no-hybrid-proposer --controller-learn|--no-controller-learn --dspark-incremental-stop --no-suffix-truncate --file-tier|--no-file-tier (on; STRIX_DS41_FILE_TIER=0) --disk-prefetch|--no-disk-prefetch (native three-tier chat defaults to --predict K, 0 disables) --shadow-lookahead (file-only Shadow, requires --predict K and disk prefetch) --winpf-min-votes N (default 1) --disk-landings N (32, 0 disables file lookahead) --winpf|--no-winpf --disk-staging N (native 32, otherwise 8) --disk-queue N (4; STRIX_DS41_DISK_QUEUE; 0 = library default, 1 = one read at a time)\n"
                         "  whole-device budgets: --vram-total-gib N|none --ram-total-gib M|none (STRIX_DS41_VRAM_TOTAL_GIB / STRIX_DS41_RAM_TOTAL_GIB;\n"
                         "         default none = today) --vram-margin-gib G (1.5) --ram-margin-gib G (1) --budget-receipt --budget-sample-ms N (100; 0 = stages only)\n");
    std::exit(2);
}

std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out;
    std::istringstream is(s);
    std::string v;
    while (std::getline(is, v, c)) if (!v.empty()) out.push_back(v);
    return out;
}

struct RefStep {
    std::uint32_t pos = 0, fed = 0, argmax = 0;
    std::uint64_t fnv = 0;
};
std::map<std::uint32_t, RefStep> read_ref(const std::string& path) {
    std::ifstream in(path);
    if (!in) usage("cannot read the reference log");
    std::map<std::uint32_t, RefStep> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("pos ", 0) != 0) continue;
        std::istringstream s(line);
        std::string w;
        RefStep r;
        while (s >> w) {
            if (w == "pos") s >> r.pos;
            else if (w == "fed") s >> r.fed;
            else if (w == "argmax") s >> r.argmax;
            else if (w == "logits_fnv") s >> std::hex >> r.fnv >> std::dec;
        }
        out.emplace(r.pos, r);
    }
    return out;
}

std::string hex(std::uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
    return b;
}
std::uint64_t census_hash(const void* bytes, std::size_t n, std::uint64_t h = 14695981039346656037ULL) {
    const auto* p = static_cast<const unsigned char*>(bytes);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
std::string census_file_hash(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot fingerprint census input");
    std::vector<std::byte> buf(1U << 20);
    strix::Sha256Fast hash;
    while (in) {
        in.read(reinterpret_cast<char*>(buf.data()), buf.size());
        hash.update(std::span<const std::byte>(buf.data(), static_cast<std::size_t>(in.gcount())));
    }
    if (!in.eof()) throw std::runtime_error("failed to fingerprint census input");
    return strix::model_content_identity_hex(hash.finalize());
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size())))];
}
double mean(const std::vector<double>& v) { return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); }

// keys (layer * E + id) by recorded use outside test fold K of M, most used first
constexpr std::uint32_t dspark_rows() { return strix::ds41::dspark::block_size + 1U; }  // t + 5 drafts

// The rows of the next window: (rows, kept) pairs R = 2..max_rows, kept = 1..R sequentially (wforce / wsmoke).
struct WindowSchedule {
    std::uint32_t max_rows = 2, at = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
    explicit WindowSchedule(std::uint32_t m) : max_rows(m) {
        for (std::uint32_t r = 2; r <= m; ++r)
            for (std::uint32_t k = 1; k <= r; ++k) pairs.emplace_back(r, k);
    }
    std::pair<std::uint32_t, std::uint32_t> next() { return pairs[at++ % pairs.size()]; }
};

// Calls on the drafter's device (the target's device is restored afterwards).
struct DeviceScope {
    int prev = 0;
    bool changed = false;
    explicit DeviceScope(int dev) {
        STRIX_CUDA_CHECK(cudaGetDevice(&prev));
        if (dev >= 0 && dev != prev) { STRIX_CUDA_CHECK(cudaSetDevice(dev)); changed = true; }
    }
    ~DeviceScope() { if (changed) cudaSetDevice(prev); }
};

double host_available_gib() {
    const auto room = strix::ds41::host_memory_room();
    if (room.known) return static_cast<double>(room.free_physical) / 1073741824.0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) return static_cast<double>(ms.ullAvailPhys) / 1073741824.0;
#endif
    return 1e9;
}

}  // namespace



static std::optional<strix::ds41::dspark::WindowController::Table> resolve_prior(const std::string& spec, std::uint32_t* cap_out = nullptr) {
    if (spec.empty() || spec == "none") return std::nullopt;
    std::string path = spec;
    std::uint32_t cap = 64;
    if (const auto colon = path.rfind(':'); colon != std::string::npos && colon > 1U && colon + 1U < path.size() &&
        path.find_first_not_of("0123456789", colon + 1U) == std::string::npos) {
        cap = static_cast<std::uint32_t>(std::stoul(path.substr(colon + 1U)));
        path.erase(colon);
    }
    if (cap_out) *cap_out = cap;
    return path == "builtin" ? strix::ds41::dspark::builtin_survival_table(cap) : strix::ds41::dspark::read_survival_table(path, cap);
}

int main(int argc, char** argv) {
    // lazy module loading + a kernel spinning on a host flag can deadlock the first launch of another kernel. The driver
    // reads this once, when the CUDA runtime starts, so it is set before the start gate (which starts the runtime).
#ifdef _WIN32
    _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
#endif
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared card, restricts the process to the chosen one and prints the "device:" receipt line.
    strix::device::bind_cuda_main(argc, argv);
    namespace kvp = strix::session::kv_precision;
    kvp::Request kv_request;
    try { kv_request = kvp::extract(argc, argv); }
    catch (const std::exception& e) { usage(e.what()); }
    if (argc < 2) usage("MODEL.gguf [options]");
    const std::string model = argv[1];
    std::string vision_path, image_file, routed_pack, k2_arg, native_path;
    bool native_fast = false;
    bool no_decode_graphs = false;
    bool ooo_subset = false;
    bool stream_pairs = false, trusted_slim = false, k2_mma = false;
    std::uint32_t k2_pass_rows = 256, k2_prompt_pass_rows = 0, k2_mma_min_rows = 0;
    bool k2_prompt_pass_auto = true, k2_prompt_pass_given = false;  // default auto: the EXACT wide prompt passes
    bool vision_tensor = false;
    std::string state_file, ref_file, routes, seqmod = "5:0", chats_arg, seqs_file, json_out, timeline_out, phases_arg = "exact0,pressure,exact8,chats8,chats0";
    std::uint32_t steps = 64, chat_prompt = 96, chat_steps = 128, spares = 96, host_spares = 48, predict = 8, verify_n = 0, warm = 4, pressure_spares = 8;
    std::uint32_t pf_layer = 4, pf_token = 48, layers_arg = 40, pressure_free = 2, pressure_recent = 12;
    double arena_gib = -1.0, host_margin_gib = 6.0, max_pinned_gib = 68.0;
    bool arena_auto = true;
    double arena_headroom_gib = 1.5;
    // Three-tier expert placement (rtx::tier_plan; tierstream SS_DG_DISK_TIER): --vram-expert-gib = --arena-gib;
    // --ram-expert-gib G|auto = the pinned tier (spares and staging included; auto = what the host can pin now within
    // --host-margin-gib and --max-pinned-gib); the rest of the experts stays in the model file (read on demand,
    // through --weight-dirs stripes). The file tier replaces the old refusal when RAM cannot pin every non-resident
    // expert: default ON, --no-file-tier / STRIX_DS41_FILE_TIER=0 / --baseline = refuse as before. With budgets that
    // cover every expert nothing changes (same tiers, same library path). --ram-inclusive-gib G|auto|0: pinned blocks
    // device experts keep as clean copies (eviction = a drop, no write-back); default 0 until measured.
    double ram_expert_gib = -1.0, ram_inclusive_gib = 0.0;
    const char* file_tier_env = ::strix::levers::raw("STRIX_DS41_FILE_TIER");
    bool file_tier = !(file_tier_env && std::string(file_tier_env) == "0");
    const char* hits_first_env = ::strix::levers::raw("STRIX_DS41_TIER_HITS_FIRST");
    const bool hits_first_explicit = hits_first_env && *hits_first_env;
    bool hits_first = hits_first_explicit ? strix::envcfg::flag("STRIX_DS41_TIER_HITS_FIRST", false) : false;
    bool disk_queue_adapt = strix::envcfg::flag("STRIX_DS41_TIER_DISK_QUEUE_ADAPT", false);
    bool clean_evict = strix::envcfg::flag("STRIX_DS41_TIER_CLEAN_EVICT", false);
    bool revert_unused = strix::envcfg::flag("STRIX_DS41_TIER_REVERT_UNUSED", false);
    const auto ds41_policy = strix::ds41::tier_policy();
    std::uint32_t bank_keep = ds41_policy.bank_keep;
    try { bank_keep = strix::envcfg::number<std::uint32_t>("STRIX_DS41_TIER_BANK_KEEP", ds41_policy.bank_keep, 0, 2); }
    catch (const std::exception& e) { usage(e.what()); }
    std::optional<bool> hybrid_request;
    bool incremental_stop = false;
    bool suffix_truncate = true;
    bool staging_given = false, inclusive_given = false, overlap_given = false, gate_given = false;
    bool shadow_lookahead = true;
    bool shadow_lookahead_explicit = false;
    bool disk_prefetch = false, disk_explicit = false, prior_floor_explicit = false;
    std::uint32_t disk_landings = ds41_policy.landings_per_lookahead;
    bool winpf_on = ds41_policy.winpf.enable;
    // Default disk_staging to 24 when host RAM >= 96 GiB (else 8).
    std::uint32_t disk_staging = []() -> std::uint32_t {
        constexpr std::uint64_t k96GiB = 96ULL * 1024ULL * 1024ULL * 1024ULL;
        std::uint64_t total_bytes = 0;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) total_bytes = ms.ullTotalPhys;
#else
        std::ifstream in("/proc/meminfo");
        std::string key, unit;
        std::uint64_t kb = 0;
        while (in >> key >> kb >> unit) {
            if (key == "MemTotal:") { total_bytes = kb * 1024ULL; break; }
        }
#endif
        return total_bytes >= k96GiB ? 24U : 8U;
    }();   // --disk-staging N: pinned staging buffers of the file reads
    // --disk-queue auto|N: file reads in flight (0 = library default, 1 = one at a time). Default auto = the library's
    // clamp(6 x read locations, 8, 24) capped by --disk-staging: one drive 8, two 12, three 18, four or more 24;
    // a library without the auto value gets 4. STRIX_DS41_DISK_QUEUE=auto|N sets it, --disk-queue 1 / --baseline = one at a time.
    const char* disk_queue_env = ::strix::levers::raw("STRIX_DS41_DISK_QUEUE");
    const std::uint32_t policy_disk_queue = ds41_policy.disk_queue ? *ds41_policy.disk_queue : strix::ds41::cuda::kDiskQueueAuto;
    std::uint32_t disk_queue = disk_queue_env && *disk_queue_env
                                   ? (std::string(disk_queue_env) != "auto"
                                          ? static_cast<std::uint32_t>(std::strtoul(disk_queue_env, nullptr, 10))
                                          : strix::ds41::cuda::kDiskQueueAuto)
                                   : policy_disk_queue;
    // Whole-device budgets (strix/ds41_rtx_budget.hpp; tierstream ss_budget_plan / ss_budget_ledger): --vram-total-gib N = the WHOLE device
    // (CUDA context + trunk + attention state for --max-positions + drafter + workspaces + arena + margin), --ram-total-gib
    // M = the process's whole commit (pinned included). The arena and the pinned tier get what the measured fixed parts
    // leave (never more than --vram-expert-gib / --ram-expert-gib ask: a cap only shrinks a tier); refused at startup
    // with the minimum N / M when the fixed part does not fit. Peaks are measured (cudaMemGetInfo stages + NVML sampler,
    // process commit) and checked against the caps in the 'budget' events. Unset (default) = today, nothing measured.
    // A load-time setting (not a request option); --baseline keeps it (a device limit, not a tuning).
    strix::ds41::rtx::BudgetCaps caps;
    std::uint32_t budget_sample_ms = 100;  // --budget-sample-ms N: the NVML sampler's period (0: stage samples only)
    const auto total_gib_value = [](const std::string& name, const std::string& value) {
        try { return strix::tier::total_gib(name, value); }
        catch (const std::exception& e) { usage(e.what()); }
    };
    strix::tier::Options tier_options;
    // Given flags / env win over the bound device's declared budget (profile / memory_gib; strix/device/budget.hpp).
    std::optional<double> vram_given, ram_given;
    bool vram_card_cap = false;  // caps.vram_total_gib came from the bound entry (profile / memory_gib): a whole-card cap
    if (const char* v = ::strix::levers::raw("STRIX_DS41_VRAM_TOTAL_GIB"); v && *v) vram_given = caps.vram_total_gib = total_gib_value("STRIX_DS41_VRAM_TOTAL_GIB", v);
    if (const char* v = ::strix::levers::raw("STRIX_DS41_RAM_TOTAL_GIB"); v && *v) ram_given = caps.ram_total_gib = total_gib_value("STRIX_DS41_RAM_TOTAL_GIB", v);
    std::string receipt, cache_kind = "tierstream";
    bool flush_ready_explicit = false;
    bool screened_lm_head = false;
    bool chat_logits = false, moe_v1b3 = false, router_form0 = false, qakv_auto = false, dsrtxk_on = true, fuse_on = true, flush_ready = false;
    bool pdl_on = true, attn_pf_on = true, winpf_off = false;
    std::optional<bool> span_request;
    std::optional<std::uint32_t> prompt_rows_override;
    std::uint32_t wb_alt = 0;  // --wb-alt N: chats phases alternate the spare target --spares / 0 every N decode tokens
    // window prefetch (tierstream winpf): on in phases whose name ends in 'w' (wforce<K>w, wforcep<K>w, spec<K>w,
    // schats<K>[b<B>][f<N>]w); --winpf-prior FILE (tierstream/hint-prior-v1), knobs below; --wb-defer = dg_wb_defer
    std::string winpf_prior_file = ds41_policy.winpf.prior == "none" ? std::string{} : ds41_policy.winpf.prior;
    TierWinpf winpf_knobs;
    winpf_knobs.prior_layers = ds41_policy.winpf.prior_layers;
    winpf_knobs.prior_pmin = ds41_policy.winpf.prior_pmin;
    // auto (scored victims after verify windows) measured: DSpark -14 % misses/token, +6.4 % tok/s (7 chats), plain
    // unchanged; a tierstream without the auto policy keeps lru (notice below)
    std::string evict = TierSite::can_auto_evict() ? std::string(strix::tier::to_string(ds41_policy.evict)) : "lru";
    if (!TierSite::can_auto_evict()) std::fprintf(stderr, "eviction: auto needs a tierstream with ts_dg_end_rows; using lru\n");
    bool census = false;  // --census: per-cycle census in the summaries (~15x the JSON of a request, measured)
    bool wb_defer = ds41_policy.wb_defer;  // adopted default: deferred write-backs; --no-wb-defer = boundary write-backs
    const char* ce_env = ::strix::levers::raw("STRIX_DS41_CE_PACING");
    bool ce_pacing = !(ce_env && std::string(ce_env) == "0");  // default ON (PRO A/B: exact, not slower)
    // tierstream dg_wb_stream: deferred write-backs on their own D2H stream (overlapping the next layer's demand H2D)
    // instead of the demand stream; default ON (PRO copy bench: duplex 43.3 -> 44.8 GB/s; transport only)
    const char* wbs_env = ::strix::levers::raw("STRIX_DS41_WB_STREAM");
    bool wb_stream = (wbs_env && *wbs_env) ? (std::string(wbs_env) != "0") : ds41_policy.wb_stream;
    std::string draft_file, draft_vocab = "auto", window_arg = "controller", controller_scope = "chat";
    bool phases_explicit = false;  // --phases auto (explicit only): chats with a history file pick DSpark / copy / plain per request
    // --drafter auto|on|off (strix/ds41_rtx_drafter_select.hpp; STRIX_DS41_DRAFTER): whether --draft loads; auto = off
    // when a file tier is certain on one read location (plain decode measured faster there), else on; --baseline = on
    strix::ds41::rtx::DrafterMode drafter_mode = strix::ds41::rtx::DrafterMode::automatic;
    if (const char* v = ::strix::levers::raw("STRIX_DS41_DRAFTER"); v && *v && !strix::ds41::rtx::parse_drafter_mode(v, drafter_mode))
        usage("STRIX_DS41_DRAFTER must be auto, on or off");
    std::string draft_keep_from;  // --draft-keep-from FILE: route_stats lines of an earlier run (summed)
    std::uint32_t draft_keep = 0;  // --draft-keep N: the N most routed experts per drafter stage stay (0: all when VRAM permits)
    bool draft_keep_given = false;
    bool route_stats = false;  // --route-stats: the drafter's routed-expert usage per speculative phase (pruning study)
    std::string draft_trace, controller_prior = "builtin:64", controller_save;  // survival-table warm start: adopted default = the
    // built-in node prior; "none" = the cold controller; FILE[:CAP] = a stored table
    bool controller_costs_given = false;
    std::string probe_phase;     // --probe-phase NAME
    bool controller_prior_alt = false;
    std::string controller_costs = "14.8,18.7,26.6,28.9,33.2,37.3,1.6";  // seeded costs (ms), adopted default; "none" = unseeded
    std::uint32_t controller_explore = 0;
    bool controller_learn = true, learn_given = false;
    int draft_device = -1;
#ifdef STRIX_DS41_HTTP
    std::string http_host = "127.0.0.1", http_model = "deepseek-v4.1";
    unsigned http_port = 8080, prefix_mb = 0;
    bool http_no_spec = false;
#endif
    std::uint32_t user_slots = 1, batch_rows = 0;
    bool row_limit_given = false;
    std::uint32_t max_rows = 6;
    std::uint32_t attn_warps = 0;  // 0: the attention default (--attn1 / --attn-h1 / replica default)
    bool records_inline = false;   // --records-inline: no deferred step records (the earlier order of host work)
    constexpr std::uint32_t kQualifySteps = 64;  // an exact phase qualifies only with at least this many compared steps
    bool timing = false;
    bool prompt_timing = false;  // --prompt-timing: the prompt_timing event (host wall clock) without --timing's device events
    bool prompt_op_timing = false;  // --prompt-op-timing: per-op device ms of the prompt tiles (diagnostic events)
    CudaPrefillOptions o;
    o.fast_index = false;  // independent opt-in for the FP8 indexer
    // replica tracks dsrtxk_on / fuse_on / pdl_on explicitly so --dsrtxk-off / --fuse-off / --baseline clear cleanly.
    o.decode_fuse_hc = o.decode_fuse_shared = false;
    o.decode_router_v2 = o.decode_ob_one = o.decode_shared_fork = o.decode_attn_fork = false;
    o.decode_ob_expand = o.decode_moe_expand = o.decode_qakv_s1 = o.decode_pdl = false;
    bool weight_dirs_given = false, weight_verify_given = false;
    o.engram_cache_mb = 512;  // decode Engram rows from RAM after their first read (the same bytes; storage stalls hit once)
    // --prefix-ring-mb M / --prefix-ring-dir DIR opt named full prompts into
    // aligned snapshots. Directory alone selects 512 MiB. Explicit zero wins.
    // --serve (design notes): the persistent worker; a request = the launch args + its runtime args
    std::string serve_dir, reset_cache = "warm";
    double serve_idle_s = 300.0;
    std::uint32_t serve_max = 0, max_positions_arg = 0, serve_session_mib = 0;
    bool test_hooks_arg = false, serve_keep_on_fail = false;
    std::string residency_save = "auto", residency_seed = "auto";  // the residency at shutdown / the next load's seed
    std::string warmup_graphs = "auto";                   // K list; every (K, rows, logits, capture) graph before ready
    std::string qual_dump;
    strix::ds41::session::Config session_config;
    std::optional<std::uint64_t> prefix_ring_mb;
    std::string prefix_ring_dir;
    bool chat_ids = false;  // opt-in token comparison outside the timed interval
    bool qual = false;  // --qual: qualification records (every window row's token + logits FNV, prompt windows, chat token
                        // vectors and end states, draft confidences as bits); off = today's lines byte for byte
    std::vector<std::string> req_env;  // --env NAME=VALUE (request variables, applied at the request's start)
    bool print_config = false, baseline_arena = false, residency_auto = false;
    bool q8_r1 = true, q8_r1_pad = false, router_pf_explicit = false, hc_cluster = false;
    bool hc_pdl = false;  // --hc-pdl: hc partials, split/norm and the router v2 launched with PDL (same bits; default off)
    const auto baseline = [&]() {
        session_config.off("baseline");
        dsrtxk_on = fuse_on = pdl_on = attn_pf_on = false;
        winpf_on = false;
        winpf_off = true;
        o.decode_fuse_hc = o.decode_fuse_shared = false;
        o.decode_router_v2 = o.decode_ob_one = o.decode_shared_fork = o.decode_attn_fork = false;
        o.decode_ob_expand = o.decode_moe_expand = o.decode_qakv_s1 = o.decode_pdl = moe_v1b3 = false;
        attn_warps = 0;
        records_inline = router_form0 = qakv_auto = true;
        router_pf_explicit = hc_cluster = hc_pdl = false;
        o.engram_device_gate = o.engram_overlap = false;
        o.dense_onfly = strix::ds41::cuda::DenseOnfly::off;
        o.fast_attention = o.fast_index = false;
        o.fast_dense = false;
        o.prompt_tile_kernels = false;
        q8_r1 = false;
        q8_r1_pad = false;
        draft_keep = 0;
        draft_keep_given = false;
        drafter_mode = strix::ds41::rtx::DrafterMode::on;
#ifdef STRIX_DS41_HTTP
        http_no_spec = false;
#endif
        controller_prior = controller_costs = "none";
        controller_costs_given = false;
        controller_learn = false;
        learn_given = false;
        wb_defer = false;
        ce_pacing = false;
        wb_stream = false;
        file_tier = false;          // the old refusal when the pinned tier does not fit
        ram_expert_gib = -1.0;
        ram_inclusive_gib = 0.0;
        disk_prefetch = false;
        disk_landings = 32;
        disk_staging = 8;
        disk_queue = 1;
        hits_first = false;
        disk_queue_adapt = clean_evict = revert_unused = false;
        bank_keep = 0;
        evict = "lru";
        controller_scope = "run";
        host_spares = 96;
        pressure_spares = 4;
        max_rows = 0;
        arena_gib = -1.0;
        arena_auto = false;
        baseline_arena = true;
        o.lean_state = false;
        draft_vocab = "full";
        warmup_graphs = residency_seed = residency_save = "none";
        o.engram_cache_mb = 0;
        o.engram_cache_auto = false;
        // Respect a caller's explicit load policy, including DG_LOAD_SERIAL=0.
        if (!strix::envcfg::lookup_unrecorded("DG_LOAD_SERIAL")) {
#ifdef _WIN32
            _putenv_s("DG_LOAD_SERIAL", "1");
#else
            setenv("DG_LOAD_SERIAL", "1", 0);
#endif
        }
    };
    const char* baseline_env = ::strix::levers::raw("STRIX_DS41_RTX_BASELINE");
    if (baseline_env && std::string(baseline_env) == "1") baseline();
    const auto parse_args = [&](const std::vector<std::string>& args) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string a = args[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= args.size()) usage(("missing value of " + a).c_str());
            return args[++i];
        };
        const auto u32 = [&]() {
            const auto v = next();
            try {
                return static_cast<std::uint32_t>(std::stoul(v));
            } catch (const std::exception&) {
                usage(("bad value of " + a + ": " + v).c_str());
            }
        };
#ifdef STRIX_DS41_HTTP
        if (a == "--no-spec") { drafter_mode = strix::ds41::rtx::DrafterMode::off; http_no_spec = true; continue; }
        if (a == "--port") { http_port = u32(); continue; }
        if (a == "--host") { http_host = next(); continue; }
        if (a == "--model-id") { http_model = next(); continue; }
        if (a == "--context") { max_positions_arg = u32(); continue; }
        if (a == "--prefix-cache-mb") { prefix_mb = u32(); continue; }
#endif
        if (a == "--chat-ids") { chat_ids = true; continue; }
        if (a == "--fast-attention") { o.fast_attention = true; continue; }
        if (a == "--no-fast-attention") { o.fast_attention = false; continue; }
        if (a == "--fast-index") { o.fast_index = true; continue; }
        if (a == "--no-fast-index") { o.fast_index = false; continue; }
        if (a == "--no-fast-dense") { o.fast_dense = false; continue; }
        if (a == "--no-prompt-tile-kernels") { o.prompt_tile_kernels = false; continue; }
        bool known = true;  // two chains: one else-if chain this long nests too deeply for MSVC inside a lambda
        if (a == "--baseline") baseline();
        else if (a == "--print-config" || a == "--print-effective-config") print_config = true;
        else if (a == "--profile") next();             // resolved before the options (strix/profiles/ds41_rtx.hpp)
        else if (a == "--allow-pending") {}            // idem
        else if (a == "--ce-pacing") ce_pacing = true;
        else if (a == "--no-ce-pacing") ce_pacing = false;
        else if (a == "--session-cache" || a == "--session-disk") {
            const auto v=next();if(v!="on"&&v!="off")usage("session switch expects on|off");
            if(a=="--session-cache"){session_config.enabled=v=="on";session_config.explicit_opt_in=v=="on";session_config.reason=v=="off"?"switch":"";}
            else session_config.disk=v=="on";
        }
        else if (a == "--prefix-ring-mb") prefix_ring_mb = u32();
        else if (a == "--prefix-ring-dir") prefix_ring_dir = next();
        else if (a == "--session-ram-bytes") session_config.ram=strix::ds41::session::unsigned_value(next());
        else if (a == "--session-max-parked") session_config.max_parked=strix::ds41::session::unsigned_value(next());
        else if (a == "--session-dir") session_config.dir=next();
        else if (a == "--session-disk-bytes") {session_config.disk_bytes=strix::ds41::session::unsigned_value(next());session_config.disk_explicit=true;}
        else if (a == "--wb-stream") wb_stream = true;
        else if (a == "--no-wb-stream") wb_stream = false;
        else if (a == "--q8-r1") q8_r1 = true;
        else if (a == "--q8-r1-off") q8_r1 = false;
        else if (a == "--q8-r1-pad") q8_r1_pad = true;
        else if (a == "--q8-r1-nopad") q8_r1_pad = false;
        else if (a == "--dsrtxk") dsrtxk_on = true;
        else if (a == "--fuse") fuse_on = true;
        else if (a == "--records-deferred") records_inline = false;
        else if (a == "--import-state") state_file = next();
        else if (a == "--ref") ref_file = next();
        else if (a == "--steps") steps = u32();
        else if (a == "--arena-gib") {
            const auto value = next();
            arena_auto = value == "auto";
            if (!arena_auto && value != "fixed") arena_gib = std::stod(value);
        }
        else if (a == "--arena-headroom-gib") arena_headroom_gib = std::stod(next());
        else if (a == "--spares") spares = u32();
        else if (a == "--host-spares") host_spares = u32();
        else if (a == "--shadow-lookahead") { shadow_lookahead = true; shadow_lookahead_explicit = true; }
        else if (a == "--no-shadow-lookahead") { shadow_lookahead = false; shadow_lookahead_explicit = true; }
        else if (a == "--predict") predict = u32();
        else if (a == "--prefetch-layer") pf_layer = u32();
        else if (a == "--prefetch-token") pf_token = u32();
        else if (a == "--pressure-spares") pressure_spares = u32();
        else if (a == "--phases") { phases_arg = next(); phases_explicit = true; }
        else if (a == "--routes") routes = next();
        else if (a == "--seqmod") seqmod = next();
        else if (a == "--chats") chats_arg = next();
        else if (a == "--chat-prompt") chat_prompt = u32();
        else if (a == "--chat-steps") chat_steps = u32();
        else if (a == "--seqs-file") seqs_file = next();
        else if (a == "--rot-lut-pack") routed_pack = next();
        else if (a == "--native-experts") {
            native_path = next();
            if (native_path.empty()) usage("--native-experts needs DIR/desc.json");
        }
        else if (a == "--native-mxfp4-fast") native_fast = true;
        else if (a == "--k2-experts") k2_arg = next();
        else if (a == "--k2-pass-rows") k2_pass_rows = u32();
        else if (a == "--k2-mma") k2_mma = true;
        else if (a == "--k2-mma-min-rows") k2_mma_min_rows = u32();
        else if (a == "--k2-prompt-pass-rows") {
            const std::string v = next();
            k2_prompt_pass_given = true;
            k2_prompt_pass_auto = v == "auto";
            k2_prompt_pass_rows = 0;
            if (!k2_prompt_pass_auto) {
                try {
                    std::size_t used = 0;
                    const unsigned long n = std::stoul(v, &used);
                    if (used != v.size() || n > 0xffffffffUL) throw std::out_of_range(v);
                    k2_prompt_pass_rows = static_cast<std::uint32_t>(n);
                } catch (const std::exception&) {
                    usage("--k2-prompt-pass-rows takes a row count or auto");
                }
            }
        }
        else if (a == "--trust-local-slim") trusted_slim = true;
        else if (a == "--rot-lut-stream") stream_pairs = true;
        else if (a == "--vision") vision_path = next();
        else if (a == "--vision-tensor") vision_tensor = true;
        else if (a == "--image") image_file = next();
        else if (a == "--no-lean-state") o.lean_state = false;
        else if (a == "--lean-state") o.lean_state = true;
        else if (a == "--timing") timing = true;
        else if (a == "--prompt-timing") prompt_timing = true;
        else if (a == "--prompt-op-timing") prompt_op_timing = prompt_timing = true;
        else if (a == "--fast-dense") o.fast_dense = true;
        else if (a == "--prompt-tile-kernels") o.prompt_tile_kernels = true;
        else if (a == "--qual-dump") qual_dump = next();
        else if (a == "--json") json_out = next();
        else if (a == "--timeline") timeline_out = next();
        else if (a == "--verify") verify_n = u32();
        else if (a == "--warm") warm = u32();
        else if (a == "--host-margin-gib") host_margin_gib = std::stod(next());
        else if (strix::tier::takes_value(a)) {
            try { tier_options.parse_flag(a, next()); }
            catch (const std::exception& e) { usage(e.what()); }
            if (a == "--weight-dirs") { o.weight_read.weight_dirs = *tier_options.weight_dirs; weight_dirs_given = true; }
            if (a == "--max-pinned-gib") max_pinned_gib = *tier_options.max_pinned_gib;
            if (a == "--vram-total-gib") vram_given = caps.vram_total_gib = *tier_options.vram_total_gib;
            if (a == "--ram-total-gib") ram_given = caps.ram_total_gib = *tier_options.ram_total_gib;
            if (a == "--residency-save") residency_save = *tier_options.residency_save;
            if (a == "--residency-seed") residency_seed = *tier_options.residency_seed;
        }
        else if (a == "--drive-readers") {
            try { o.weight_read.set_drive_readers(next()); }
            catch (const std::exception& e) { usage(e.what()); }
        }
        else if (a == "--weight-verify") { o.weight_read.weight_verify = next(); weight_verify_given = true; }
        else if (a == "--engram") o.engram = next();
        else if (a == "--layers") layers_arg = u32();
        else if (a == "--receipt") receipt = next();
        else if (a == "--screened-lm-head") screened_lm_head = true;
        else if (a == "--no-screened-lm-head") screened_lm_head = false;
        else if (a == "--chat-logits") chat_logits = true;
        else if (a == "--pressure-free") pressure_free = u32();
        else if (a == "--pressure-recent") pressure_recent = u32();
        else if (a == "--fuse-hc") o.decode_fuse_hc = true;          // bitwise (cuda-decode-fuse gates)
        else if (a == "--fuse-shared") o.decode_fuse_shared = true;  // bitwise through R8 (cuda-decode-fuse gates)
        else known = false;
        if (known) continue;
        known = true;  // three-tier placement (its own chain: MSVC C1061)
        const auto gib_or_auto = [&](double auto_value) {
            const auto v = next();
            if (v == "auto") return auto_value;
            double g = -1.0;
            try { g = std::stod(v); } catch (const std::exception&) { g = -1.0; }
            if (!std::isfinite(g) || g < 0.0 || g > 65536.0) usage(("bad value of " + a + ": " + v).c_str());
            return g;
        };
        if (a == "--vram-expert-gib") {  // = --arena-gib
            const double g = gib_or_auto(-2.0);
            arena_auto = g == -2.0;
            if (!arena_auto) arena_gib = g;
        }
        // TURBO-class dense onfly route (opt in, default off; nvfp4-a8-v1, quality gate not run): bare = free (no tiled
        // Q8_0 dense forms in VRAM; prompt windows also read the images), =keep (prompt windows keep the Q8_0 bits),
        // =off / =0 (the exact route)
        else if (a == "--dense-nvfp4-onfly" || a.rfind("--dense-nvfp4-onfly=", 0) == 0) {
            const std::string v = a.size() > 19 ? a.substr(20) : "free";
            if (v == "free" || v == "1") o.dense_onfly = strix::ds41::cuda::DenseOnfly::free;
            else if (v == "keep") o.dense_onfly = strix::ds41::cuda::DenseOnfly::keep;
            else if (v == "off" || v == "0") o.dense_onfly = strix::ds41::cuda::DenseOnfly::off;
            else usage("--dense-nvfp4-onfly[=free|keep|off]");
        }
        else if (a == "--ram-expert-gib") ram_expert_gib = gib_or_auto(-1.0);
        else if (a == "--ram-inclusive-gib") { inclusive_given = true; ram_inclusive_gib = gib_or_auto(-1.0); }
        else if (a == "--layer-span-prefill") span_request = true;
        else if (a == "--no-layer-span-prefill") span_request = false;
        else if (a == "--file-tier") file_tier = true;
        else if (a == "--no-file-tier") file_tier = false;
        else if (a == "--disk-landings") {
            disk_landings = u32();
            if (disk_landings > 4096) usage("--disk-landings must be 0..4096");
        }
        else if (a == "--winpf") { winpf_on = true; winpf_off = false; }
        else if (a == "--hybrid-proposer") hybrid_request = true;
        else if (a == "--no-hybrid-proposer") hybrid_request = false;
        else if (a == "--dspark-incremental-stop") incremental_stop = true;
        else if (a == "--no-suffix-truncate") suffix_truncate = false;
        else if (a == "--disk-prefetch" || a == "--no-disk-prefetch") {
            disk_explicit = true;
            disk_prefetch = a == "--disk-prefetch";
        }
        else if (a == "--disk-staging") {
            staging_given = true;
            disk_staging = u32();
            if (disk_staging < 1 || disk_staging > 256) usage("--disk-staging must be 1..256");
        } else if (a == "--disk-queue") {
            const std::string v = next();
            disk_queue = v == "auto" ? strix::ds41::cuda::kDiskQueueAuto : static_cast<std::uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
            if (disk_queue != strix::ds41::cuda::kDiskQueueAuto && (disk_queue > 64 || v.find_first_not_of("0123456789") != std::string::npos))
                usage("--disk-queue must be auto or 0..64");
        }
        else if (a == "--vram-margin-gib" || a == "--ram-margin-gib") {
            const double g = gib_or_auto(-1.0);
            if (g < 0.0) usage(("bad value of " + a + " (GiB >= 0)").c_str());
            (a == "--vram-margin-gib" ? caps.vram_margin_gib : caps.ram_margin_gib) = g;
        }
        else if (a == "--budget-receipt") caps.receipt = true;
        else if (a == "--budget-sample-ms") budget_sample_ms = u32();
        else known = false;
        if (known) continue;
        if (a == "--draft") draft_file = next();
        else if (a == "--drafter") {
            if (!strix::ds41::rtx::parse_drafter_mode(next(), drafter_mode)) usage("--drafter must be auto, on or off");
        }
        else if (a == "--draft-device") draft_device = static_cast<int>(std::stol(next()));
        else if (a == "--draft-vocab") draft_vocab = next();
        else if (a == "--window") window_arg = next();
        else if (a == "--controller-scope") controller_scope = next();
        else goto more_options;  // MSVC C1061: one else-if chain of all options nests too deeply; split in two
        continue;
    more_options:
        if (a == "--route-stats") route_stats = true;
        else if (a == "--draft-keep") { draft_keep = static_cast<std::uint32_t>(std::stoul(next())); draft_keep_given = true; }
        else if (a == "--draft-keep-from") draft_keep_from = next();
        else if (a == "--draft-trace") draft_trace = next();
        else if (a == "--controller-prior") controller_prior = next();
        else if (a == "--controller-save") controller_save = next();
        else if (a == "--controller-prior-alt") controller_prior_alt = true;
        else if (a == "--controller-costs") { controller_costs = next(); controller_costs_given = true; }
        else if (a == "--controller-explore") controller_explore = u32();
        else if (a == "--controller-learn" || a == "--no-controller-learn") {
            learn_given = true;
            controller_learn = a == "--controller-learn";
        }
        else if (a == "--probe-phase") probe_phase = next();
        else if (a == "--slots") user_slots = u32();
        else if (a == "--max-rows") { max_rows = u32(); row_limit_given = true; }
        else if (a == "--stream-hashes") o.stream_hashes = true;  // eager steps: FNV of the last row's stream after each layer (csmoke)
        else if (a == "--cache") cache_kind = next();  // tierstream (the only cache)
        else if (a == "--flush-ready") { flush_ready = true; flush_ready_explicit = true; }
        else if (a == "--no-flush-ready") { flush_ready = false; flush_ready_explicit = true; }
        else if (a == "--engram-cache-mb") {  // Engram records kept in RAM (default 512; 0 = off; auto = dynamic free-RAM)
            const auto v = next();
            if (v == "auto") {
                o.engram_cache_auto = true;
                o.engram_cache_mb = 0U;
            } else {
                o.engram_cache_auto = false;
                try {
                    o.engram_cache_mb = static_cast<std::uint32_t>(std::stoul(v));
                } catch (const std::exception&) {
                    usage(("bad value of " + a + ": " + v).c_str());
                }
            }
        }
        // every Engram layer's rows of a step in one I/O queue, each layer released as its rows land, and the greedy
        // prefetch issued before the logits download (same bytes; default off pending A/B)
        else if (a == "--engram-device-gate" || a == "--no-engram-device-gate") {
            gate_given = true;
            o.engram_device_gate = a == "--engram-device-gate";
        }
        else if (a == "--engram-overlap" || a == "--no-engram-overlap") {
            overlap_given = true;
            o.engram_overlap = a == "--engram-overlap";
        }
        else if (a == "--winpf-prior") winpf_prior_file = next();
        else if (a == "--winpf-min-votes") winpf_knobs.l1_min_votes = u32();
        else if (a == "--winpf-l1-cap") winpf_knobs.l1_cap = u32();
        else if (a == "--winpf-pmin") winpf_knobs.l1_pmin = std::stof(next());
        else if (a == "--winpf-prior-cap") winpf_knobs.prior_cap = u32();
        else if (a == "--winpf-prior-pmin") {
            prior_floor_explicit = true;
            winpf_knobs.prior_pmin = std::stof(next());
        }
        else if (a == "--winpf-revert") winpf_knobs.revert_unused = u32() != 0U;
        else if (a == "--no-winpf") { winpf_off = true; winpf_on = false; }
        else if (a == "--prompt-rows") {
            const auto pr = u32();
            if (pr > kMaxNativeSpanRows) usage("--prompt-rows must be in 0..16384");
            prompt_rows_override = pr;
        }
        else if (a == "--evict") {
            evict = next();
            if (const auto* error = rs::eviction_error(evict, TierSite::can_set_policy(), TierSite::can_auto_evict())) usage(error);
        }
        else if (a == "--no-census") census = false;
        else if (a == "--census") census = true;
        else if (a == "--wb-defer") wb_defer = true;
        else if (a == "--no-wb-defer") wb_defer = false;  // persist: a request turns it off again
        else if (a == "--wb-alt") wb_alt = u32();           // write-back probe: spare target --spares / 0 every N tokens
        else if (a == "--router-v2") o.decode_router_v2 = true;      // router v2 (bitwise, kern-bench router)
        else if (a == "--router-pf") { router_form0 = false; router_pf_explicit = true; }  // router v2 loads moved earlier (same bits)
        else if (a == "--router-pf0") router_form0 = true;  // router v2 form 0 (the earlier default)
        else if (a == "--pdl") { pdl_on = true; o.decode_pdl = true; }  // PDL + L2 prefetch for the dense GEMVs (sm_90+)
        else if (a == "--no-pdl") { pdl_on = false; o.decode_pdl = false; }
        else if (a == "--pdl-np") {  // PDL for the dense GEMVs without the L2 weight prefetch (sm_90+)
            pdl_on = true;
            o.decode_pdl = true;
            strix::ds41::cuda::set_q8_pdl_prefetch(false);
        }
        else if (a == "--pdl-regs") {  // PDL with the first step's weights in registers before the wait (sm_90+)
            pdl_on = true;
            o.decode_pdl = true;
            strix::ds41::cuda::set_q8_pdl_mode(2);
        }
        else if (a == "--shared-fork") o.decode_shared_fork = true;  // shared expert on a side branch (same bits)
        else if (a == "--qakv-s1") { o.decode_qakv_s1 = true; qakv_auto = false; }
        else if (a == "--qakv-auto") qakv_auto = true;  // qa_kv with the automatic split (the earlier default)
        else if (a == "--attn-fork") o.decode_attn_fork = true;      // attention prep concurrent with q_b (same bits)
        else if (a == "--ob-expand") o.decode_ob_expand = true;      // with --ob-one, hc_expand in o_b's epilogue (same bits)
        else if (a == "--moe-expand") o.decode_moe_expand = true;    // the FFN hc_expand in the site's combine (same bits)
        else if (a == "--ob-one") o.decode_ob_one = true;            // o_b's two K-halves in one launch (same bits)
        else if (a == "--attn1") attn_warps = 1;                     // 1-warp attention blocks (same bits)
        else if (a == "--attn-h1") attn_warps = 4;                   // 1 head per warp, 4 per block (same bits)
        else if (a == "--attn-pf") attn_pf_on = true;  // attention loads at once (same bits)
        else if (a == "--no-attn-pf") attn_pf_on = false;
        // clustered hc split/norm (sm_90+); same bits. The 25-warp partials stay: with the cluster the 5-warp form
        // measured slower on the PRO (hc mixes+norm 11.26 vs 10.88 us); --hc-partial5 keeps it opt-in
        else if (a == "--hc-cluster") hc_cluster = true;
        // the FFN / attention hc partials -> split/norm -> router v2 chain launched with PDL (sm_90+; same bits, only
        // launch latency and the constant fn / router weight loads overlap the predecessor); default off pending A/B
        else if (a == "--hc-pdl") hc_pdl = true;
        else if (a == "--no-hc-pdl") hc_pdl = false;
        else if (a == "--hc-partial5") strix::ds41::cuda::set_hc_partial_warps(5);  // 5-warp hc partials (same bits)
        else if (a == "--moe-v1b3") moe_v1b3 = true;                  // v1b gate/up + v3 down (same bits)
        else if (a == "--dsrtxk-off") { dsrtxk_on = false; pdl_on = false; attn_pf_on = false; }  // the dsrtxk options off (baseline arm)
        else if (a == "--fuse-off") fuse_on = false;                  // --fuse-hc / --fuse-shared off
        else if (a == "--records-inline") records_inline = true;      // each step's record written before the next step (A/B)
        else if (a == "--serve-session-mib") {
            serve_session_mib = u32();session_config.ram=std::uint64_t{serve_session_mib}*1024*1024;
            session_config.enabled=serve_session_mib!=0;session_config.explicit_opt_in=serve_session_mib!=0;session_config.reason=serve_session_mib?"":"legacy zero budget";
        }
        else if (a == "--serve") serve_dir = next();                  // persist: the worker's spool directory
        else if (a == "--serve-idle") serve_idle_s = std::stod(next());  // persist: exit after S s without a request
        else if (a == "--serve-max") serve_max = u32();               // persist: exit after N requests (0: no limit)
        else if (a == "--max-positions" || a == "--positions") max_positions_arg = u32();   // capacity: absolute position bound (frozen at load)
        else if (a == "--serve-keep-on-fail") serve_keep_on_fail = true;  // persist: a failed gate does not end the worker
        else if (a == "--qual") qual = true;                          // qualification records (runtime)
        else if (a == "--ooo-subset") ooo_subset = true;
        else if (a == "--no-ooo-subset") ooo_subset = false;
        else if (a == "--no-decode-graphs") no_decode_graphs = true;
        else if (a == "--warmup-graphs") warmup_graphs = next();      // capture the common graphs at load
        else if (a == "--test-hooks") test_hooks_arg = true;          // open tierstream with dg_test_hooks (pressure)
        else if (a == "--reset-cache") reset_cache = next();          // persist: warm (default) | open
        else if (a == "--env") req_env.push_back(next());             // persist: a request variable NAME=VALUE
        else usage(("unknown option " + a).c_str());
    }
    try {
        o.weight_read.environment(weight_dirs_given, weight_verify_given, model);
        o.weight_read.require_supported(model);
    } catch (const std::exception& e) { usage(e.what()); }

    };
    const std::vector<std::string> launch_args(argv + 2, argv + argc);
    // --profile: resolved on the launch options and the environment before they are parsed (a profile value is the
    // lowest explicit layer: the parser's options and the levers' variables already read above win over it)
    namespace rprof = strix::ds41::rtx::profile;
    rprof::Resolution prof;
    try {
        prof = rprof::resolve(rprof::App::replica, rprof::Inputs{launch_args, {}});
        kvp::emit_receipt(kvp::resolve(prof.name, kv_request, rprof::kKvCaps));
    }
    catch (const std::exception& e) { usage(e.what()); }
    {
        // a profile value other than the builtin form: today none (every ready row is the replica's default)
        const auto apply_lever = [&](std::string_view lever, const std::string& v) {
            const bool on = v == "on";
            if (v != "on" && v != "off") return false;
            if (lever == "lean_state") o.lean_state = on;
            else if (lever == "q8_r1") { q8_r1 = on; q8_r1_pad = false; }
            else if (lever == "dsrtxk") dsrtxk_on = on;
            else if (lever == "fuse") fuse_on = on;
            else if (lever == "decode_forms") records_inline = router_form0 = qakv_auto = !on;
            else if (lever == "evict_auto") evict = on && TierSite::can_auto_evict() ? "auto" : "lru";
            else if (lever == "controller") {
                controller_prior = on ? "builtin:64" : "none";
                controller_costs = on ? "14.8,18.7,26.6,28.9,33.2,37.3,1.6" : "none";
                controller_scope = on ? "chat" : "run";
                controller_costs_given = false;
            }
            else if (lever == "draft_keep") { draft_keep = 0U; draft_keep_given = !on; }
            else if (lever == "draft_vocab_auto") draft_vocab = on ? "auto" : "full";
            else if (lever == "wb_defer") wb_defer = on;
            else if (lever == "ce_pacing") ce_pacing = on;
            else if (lever == "wb_stream") wb_stream = on;
            else if (lever == "file_tier") file_tier = on;
            else if (lever == "residency_auto") residency_seed = residency_save = on ? "auto" : "none";
            else if (lever == "warmup_graphs") warmup_graphs = on ? "auto" : "none";
            else if (lever == "engram_cache") { o.engram_cache_auto = false; o.engram_cache_mb = on ? 512U : 0U; }
            else return false;
            return true;
        };
        for (const auto& e : prof.entries) {
            if ((e.status != rprof::Status::profile && e.status != rprof::Status::unqualified) || e.value == e.lever->builtin) continue;
            if (!apply_lever(e.lever->name, e.value))
                usage(("--profile " + std::string(rprof::name(prof.name)) + ": lever " + std::string(e.lever->name) + " = " + e.value +
                       " has no binding in this build").c_str());
        }
        for (const auto& e : prof.entries)
            if (e.status == rprof::Status::pending)
                std::fprintf(stderr, "profile %s: %s pending, not used (%s)\n", rprof::name(prof.name), std::string(e.lever->name).c_str(),
                             std::string(e.lever->source).c_str());
        if (prof.qualification() != "qualified")
            std::fprintf(stderr, "profile %s: %s (benchmarks only)\n", rprof::name(prof.name), prof.qualification().c_str());
    }
    parse_args(launch_args);
    if (common_http) {
        if (!serve_dir.empty() || !state_file.empty() || !image_file.empty() || native_path.empty())
            usage("HTTP requires --native-experts without spool, image or imported state");
        if (!max_positions_arg) max_positions_arg = 4096;
        if (user_slots == 0 || user_slots > 16) usage("--slots 1..16");
        if (!row_limit_given) max_rows = std::min(32U, 4U * user_slots);
        phases_arg = "chats0";
    }
    const bool turbo = prof.name == rprof::Name::turbo;
    if (o.fast_index && !o.fast_attention) usage("--fast-index requires --fast-attention");
    if (o.fast_attention && !turbo) usage("--fast-attention requires --profile turbo (unqualified)");
    if (o.fast_dense && !turbo && prof.name != rprof::Name::fast)
        usage("--fast-dense requires --profile fast or turbo (unqualified)");
    if (turbo) {
        session_config.resolve_directory();
        session_config.dir /= "ds41-rtx-turbo-v1";
        if (o.fast_attention || o.fast_dense)
            session_config.off("unqualified turbo arithmetic");
    }
    const bool pairs = !routed_pack.empty();
    // the K2 / K1 trellis expert pack (launch-time only): --k2-experts, else STRIX_DS41_K2_EXPERTS / STRIX_DS41_K2_PACK
    std::filesystem::path k2_pack;
    const bool native = !native_path.empty();
    if (ooo_subset && !native) usage("--ooo-subset requires --native-experts");
    if (ooo_subset) {
        no_decode_graphs = true;
        ram_inclusive_gib = 0;
        inclusive_given = true;
        disk_explicit = true;
        disk_prefetch = false;
        winpf_off = true;
        winpf_on = false;
        predict = 0;
    }
    const bool native_file = native && file_tier && !baseline_arena;
    // Post-prefill priors in milliseconds. Explicit costs and cold starts win.
    const auto initial_costs = [&](bool disk) -> std::string {
        if (!disk || controller_costs_given || controller_costs.empty() || controller_costs == "none")
            return controller_costs;
        return strix::ds41::read_location_count(o.weight_read.weight_dirs) > 1
            ? "26,42,58,74,90,106,1.6"
            : "38,62,88,114,140,166,1.6";
    };
    const bool bounded_share = native_file && !clean_evict && inclusive_given && ram_inclusive_gib < 0.0;
    if (native_file) {
        // The next router supplies predictions even without a window prior.
        if (!staging_given) disk_staging = 32;
        if (!no_decode_graphs && !o.stream_hashes) {
            if (!overlap_given) o.engram_overlap = true;
            if (!gate_given) o.engram_device_gate = o.engram_overlap;
        }
        if (!disk_explicit) disk_prefetch = true;
        if (!winpf_off && !winpf_prior_file.empty() && !prior_floor_explicit)
            winpf_knobs.prior_pmin = static_cast<float>(strix::spec::PrefetchGatePolicy{}.p_min_disk);
    }
#ifdef _WIN32
    // A device wait can be the last work submitted while WDDM batches
    // the demand stream's ready write. Query after publication to kick it.
    if (native && !baseline_arena && !flush_ready_explicit) flush_ready = true;
#else
    (void)flush_ready_explicit;
#endif
    if (native && (pairs || stream_pairs || !k2_arg.empty() || layers_arg != 40U || verify_n))
        usage("--native-experts needs all layers and excludes K2, rot-lut and GGUF --verify");
    if (native) session_config.off("native experts require a distinct state identity");
    const bool hybrid_on = !baseline_arena && hybrid_request.value_or(
        prof.name == rprof::Name::fast || prof.name == rprof::Name::turbo || (native && file_tier));
    if (native_fast && (!native || baseline_arena || (prof.name != rprof::Name::fast && prof.name != rprof::Name::turbo)))
        usage("--native-mxfp4-fast needs --native-experts and --profile fast or turbo without baseline");
    if (!o.engram_cache_auto && o.engram_cache_mb > 32768U) usage("--engram-cache-mb must be in 0..32768 or auto");
    try { if (!native) k2_pack = strix::ds41::cuda::k2_pack_from(k2_arg, model); } catch (const std::exception& e) { usage(e.what()); }
    const bool k2_on = !k2_pack.empty();
    if (k2_mma && !k2_on) usage("--k2-mma requires a K2 expert pack");
    if ((k2_mma_min_rows || k2_prompt_pass_given) && !k2_on)
        usage("--k2-mma-min-rows / --k2-prompt-pass-rows require a K2 expert pack");
    if (k2_mma && k2_mma_min_rows) usage("--k2-mma-min-rows excludes --k2-mma");
    if (k2_on) {
        if (pairs || stream_pairs) usage("--k2-experts excludes --rot-lut-pack / --rot-lut-stream (one routed expert owner)");
        if (baseline_arena) usage("baseline excludes arithmetic candidates");
        if (k2_pass_rows == 0U) usage("--k2-pass-rows must be positive");
        session_config.off("K2 expert pack requires a distinct state identity");
        residency_seed = residency_save = "none";  // no tierstream arena: nothing to seed or save
    }
    if (stream_pairs && (!pairs || !serve_dir.empty() || phases_arg != "chats0"))
        usage("--rot-lut-stream requires --rot-lut-pack and standalone --phases chats0");
    if (baseline_arena && (pairs || vision_tensor)) usage("baseline excludes arithmetic candidates");
    if (pairs) {
        if (prof.name != rprof::Name::standard)
            usage("routed pair pack is an explicit unqualified candidate on the default RTX configuration");
        session_config.off("routed pair pack requires a distinct state identity");
        residency_seed = residency_save = warmup_graphs = "none";
    }
    if (vision_tensor && vision_path.empty()) usage("--vision-tensor needs --vision");
    if (!vision_path.empty()) session_config.off("image spans have no session snapshot identity");
    const bool auto_spec = !baseline_arena &&
        !strix::session::speculation_environment_off(strix::envcfg::text(strix::session::speculation_environment)) &&
        drafter_mode != strix::ds41::rtx::DrafterMode::off;
    const bool default_chat_draft = !phases_explicit && serve_dir.empty() && max_rows != 1U;
    const auto phase_list = [&]() -> std::string {
        if (phases_arg != "auto") return phases_arg;
        if (chats_arg.empty() || seqs_file.empty()) return "exact0,pressure,exact8,chats8,chats0";
        return auto_spec && max_rows != 1U ? "schats0" : "chats0";
    };
    {   // ONE budget resolver for the CLI and the server (this binary is both): --vram-total-gib / --ram-total-gib and
        // their env twins > the bound entry's profile / memory_gib (--device-profile NAME) > no cap (today's path).
        strix::device::BudgetOverrides given;
        given.vram_total_gib = vram_given;
        given.ram_total_gib = ram_given;
        const auto budget = strix::device::route_budget(strix::device::bind_cuda(), given);
        caps.vram_total_gib = budget.device_gib();
        caps.ram_total_gib = budget.host_gib();
        vram_card_cap = !vram_given && budget.device_capped();  // the entry's whole-card cap, not this process's allowance
        if (budget.device_capped() || budget.host_capped())
            std::fprintf(stderr, "ds41-replica: memory budget %s\n", budget.json().c_str());
    }
    namespace fs = std::filesystem;
    const auto has_spec_phase = [&] {
        return std::ranges::any_of(split(phase_list(), ','), [](const auto& phase) {
            return !strix::ds41::rtx::plain_phase(phase).empty();
        });
    };
    if (draft_file.empty() && drafter_mode != strix::ds41::rtx::DrafterMode::off &&
        (!serve_dir.empty() || default_chat_draft || has_spec_phase())) {
        using namespace strix::deepseek41;
        const std::string target_rev = read_gguf_source_revision(model);
        const std::string eff_target_rev = target_rev.empty() ? infer_source_revision_from_filename(model) : target_rev;
        const bool target_is_1017 = eff_target_rev.empty()
            ? is_pinned_filename(PinnedFileKind::target_q2, fs::path(model).filename().string())
            : eff_target_rev == pinned_source_revision;
        const fs::path model_dir = fs::path(model).has_parent_path() ? fs::path(model).parent_path() : fs::path(".");
        std::vector<std::string> dir_names;
        {
            std::error_code ec;
            for (fs::directory_iterator it(model_dir, ec), end; !ec && it != end; it.increment(ec))
                dir_names.push_back(it->path().filename().string());
        }
        const auto is_nonempty_file = [](const std::string& p) {
            std::error_code ec;
            return fs::is_regular_file(p, ec) && !ec && fs::file_size(p, ec) > 0U && !ec;
        };
        const auto read_rev = [](const std::string& p) { return read_gguf_source_revision(p); };
        if (const auto matched = select_matching_drafter(model_dir.generic_string(), model, "-DSpark-MXFP4.gguf",
                                                         dir_names, target_rev, is_nonempty_file, read_rev);
            !matched.empty()) {
            draft_file = matched;
        } else if (target_is_1017) {
            const auto& asset = pinned_file(PinnedFileKind::draft_mxfp4);
            const std::array candidates{strix::session::DrafterCandidate{"dspark", {}, asset.file_name, asset.bytes}};
            if (const auto found = strix::session::discover_drafter_sidecar(model, candidates, "dspark"))
                draft_file = found->path.string();
        }
    }
    if (default_chat_draft && !draft_file.empty() && drafter_mode != strix::ds41::rtx::DrafterMode::off)
        phases_arg = "exact0,pressure,exact8,schats8,schats0";
    // --drafter: decided before the load (the arena default and the planner then see no drafter when it is off). The
    // expert room is a pre-load estimate (strix/ds41_rtx_drafter_select.hpp): caps minus margins minus the trunk's
    // declared GGUF bytes on the device; an explicit --vram-expert-gib / --ram-expert-gib bounds its side too.
    const strix::ds41::rtx::DrafterSelect drafter_sel = [&]() {
        namespace dsel = strix::ds41::rtx;
        dsel::DrafterSelectIn in;
        in.mode = drafter_mode;
        in.draft_given = !draft_file.empty();
        in.wanted = in.draft_given && (!serve_dir.empty() || has_spec_phase());
        in.file_tier = file_tier;
        in.read_locations = dsel::read_locations(model, o.weight_read.weight_dirs);
        const std::uint64_t vtier = arena_auto || arena_gib < 0.0 ? 0U : dsel::budget_bytes(arena_gib);
        const std::uint64_t rtier = ram_expert_gib < 0.0 ? 0U : dsel::budget_bytes(ram_expert_gib);
        std::uint64_t trunk = 0;
        if (in.draft_given && file_tier && (caps.device_capped() || vtier) &&
            (caps.host_capped() || rtier)) {
            try {  // the GGUF header only: every routed expert (the planner's layers x experts x expert bytes), the trunk
                const auto manifest = strix::build_model_manifest(strix::gguf::read_file(model));
                for (const auto& t : manifest.tensors) {
                    if (t.layer && *t.layer >= layers_arg) continue;
                    const bool routed = t.name.size() > 12 && t.name.compare(t.name.size() - 12, 12, "_exps.weight") == 0;
                    if (routed) in.expert_bytes += t.byte_size;
                    else if (t.role != strix::TensorRole::moe_expert && t.role != strix::TensorRole::ngram_table &&
                             t.role != strix::TensorRole::mtp && t.role != strix::TensorRole::embedding)
                        trunk += t.byte_size;
                }
            } catch (const std::exception&) {
                in.expert_bytes = 0;  // unknown: the drafter stays
            }
            if (native) {
                MoeShape shape;
                shape.format = RoutedFormat::native_mxfp4;
                in.expert_bytes = shape.expert_bytes() * shape.experts * layers_arg;
            }
        }
        in.vram_room = dsel::drafter_room(caps.device_capped() ? dsel::budget_bytes(caps.vram_total_gib) : 0U,
                                          caps.device_capped() ? dsel::budget_bytes(caps.vram_margin_gib) : 0U, trunk, vtier);
        in.ram_room = dsel::drafter_room(caps.host_capped() ? dsel::budget_bytes(caps.ram_total_gib) : 0U,
                                         caps.host_capped() ? dsel::budget_bytes(caps.ram_margin_gib) : 0U, 0U, rtier);
        return dsel::drafter_select(in);
    }();
    // not loaded by the selection: no drafter from here on (arena default, census, session records); spec phases run plain
    const bool drafter_off = !draft_file.empty() && !drafter_sel.on;
    std::string drafter_plain;  // the request's speculative phases run plain ("schats0->chats0,..."); "" = none
    if (drafter_off) draft_file.clear();
    if (common_http) phases_arg = draft_file.empty() ? "chats0" : "schats0";
    if (arena_gib < 0) arena_gib = draft_file.empty() ? 80.0 : baseline_arena ? 71.5 : draft_keep == 64 ? 74.8 : draft_keep == 32 ? 76.5 : 71.5;
    if (draft_vocab == "auto") {
        const char* dir = ::strix::levers::raw("STRIX_DS41_DRAFT_VOCAB");
        std::error_code ec;
        fs::path vp = dir && *dir ? fs::path(dir) : fs::path();
        if (vp.empty() || !fs::is_directory(vp, ec)) vp = fs::path(draft_file).parent_path() / "ds41-draft-vocab";
        ec.clear();
        if (!draft_file.empty() && fs::is_directory(vp, ec)) draft_vocab = "auto:" + vp.string();
        else {
            draft_vocab = "full";
            if (!draft_file.empty()) std::fprintf(stderr, "draft vocab: no auto directory; using full\n");
        }
    }
    const bool strict_target_pin = strix::deepseek41::is_pinned_filename(
        strix::deepseek41::PinnedFileKind::target_q2, fs::path(model).filename().string());
    std::string target_sha256 = std::string(strix::deepseek41::pinned_file(strix::deepseek41::PinnedFileKind::target_q2).sha256_hex);
    if (trusted_slim && (!(pairs || k2_on || native) || strict_target_pin || receipt.empty() || o.weight_read.weight_verify == "always"))
        usage("--trust-local-slim needs a local slim receipt, --rot-lut-pack, --native-experts or --k2-experts, and cached verification");
    if (trusted_slim) std::fprintf(stderr, "trusted local slim: receipt metadata and pinned pack trailer only, no full SHA-256\n");
    if (!strict_target_pin && !receipt.empty()) {
        try { target_sha256 = strix::weight::read_receipt_sha256(receipt); }
        catch (const std::exception& e) { if (!print_config) usage(e.what()); }
    }
    const auto& tier_profile = strix::ds41::tier_profile();
    strix::tier::Keys fixed_keys;
    try { fixed_keys = strix::tier::fixed_keys(tier_profile, tier_options); }
    catch (const std::exception& e) { usage(e.what()); }
    if (!layers_arg || layers_arg > tier_profile.units.size()) usage("invalid tier layer count");
    if (!fixed_keys.empty() && fixed_keys.back() / tier_profile.units.front() >= layers_arg)
        usage("fixed expert outside active layers");
    const strix::tier::Keys seed_units(layers_arg, tier_profile.units.front());
    const char* residency_env = ::strix::levers::raw("STRIX_DS41_RESIDENCY");
    const std::string auto_path = residency_env && *residency_env ? residency_env : model + ".residency";
    if (residency_seed == "auto") {
        residency_auto = true;
        residency_seed.clear();
        std::error_code ec;
        if (fs::exists(auto_path, ec)) {
            try {
                strix::tier::read_seed(auto_path, seed_units, target_sha256);
                residency_seed = auto_path;
                std::fprintf(stderr, "residency: auto seed %s\n", auto_path.c_str());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "residency: %s; using routes order\n", e.what());
            }
        }
    }
    const bool residency_save_auto = residency_save == "auto", warmup_graphs_auto = warmup_graphs == "auto";
    if (residency_save == "auto") residency_save = !common_http && (serve_dir.empty() || user_slots > 1) ? "" : auto_path;
    // Single-sequence graphs cannot be replayed against packed slot pointers.
    if (warmup_graphs == "auto") warmup_graphs = serve_dir.empty() || user_slots > 1 ? "" : "0,8";
    if (residency_seed == "none") residency_seed.clear();
    if (!residency_auto && !residency_seed.empty()) {
        try { strix::tier::read_seed(residency_seed, seed_units, target_sha256); }
        catch (const std::exception& e) { usage(e.what()); }
    }
    if (residency_save == "none") residency_save.clear();
    if (no_decode_graphs) warmup_graphs = "none";
    if (warmup_graphs == "none") warmup_graphs.clear();
    const auto resolve_keep = [&](const auto& emit) {
        CudaDrafterOptions dopt;
        if (draft_keep != 0U && draft_keep_from.empty()) {  // the built-in keep-64 lists (held-out route statistics)
            if (draft_keep != 64U) usage("--draft-keep N other than 64 needs --draft-keep-from FILE (route_stats lines)");
            static constexpr std::uint16_t kKeep64[3][64] = {
{97, 86, 43, 85, 36, 8, 117, 5, 47, 3, 33, 19, 124, 92, 123, 95, 61, 31, 27, 2, 72, 6, 17, 14, 99, 101, 23, 110, 24, 93, 68, 34, 4, 88, 109, 15, 62, 21, 74, 54, 70, 60, 26, 89, 11, 57, 63, 96, 38, 64, 13, 71, 58, 66, 113, 59, 49, 106, 77, 53, 115, 65, 118, 20},
{121, 98, 51, 109, 61, 58, 78, 31, 113, 114, 82, 53, 56, 52, 122, 24, 26, 55, 41, 66, 5, 62, 25, 27, 45, 10, 97, 32, 115, 79, 111, 28, 39, 35, 68, 49, 11, 4, 21, 77, 63, 1, 19, 47, 118, 89, 126, 76, 37, 7, 101, 116, 100, 64, 36, 112, 102, 125, 18, 110, 71, 12, 43, 80},
{101, 19, 48, 81, 58, 1, 103, 127, 97, 78, 6, 98, 9, 12, 17, 38, 102, 16, 122, 51, 83, 88, 53, 27, 96, 21, 111, 15, 84, 120, 93, 67, 14, 80, 13, 49, 45, 66, 112, 69, 77, 20, 87, 35, 94, 24, 59, 11, 91, 82, 119, 10, 47, 52, 79, 116, 118, 0, 2, 3, 4, 5, 7, 8},
            };
            dopt.keep.assign(3, {});
            for (std::uint32_t s = 0; s < 3U; ++s) dopt.keep[s].assign(kKeep64[s], kKeep64[s] + 64);
            emit("{\"event\":\"draft_keep\",\"keep\":64,\"source\":\"builtin\"}");
        } else if (draft_keep != 0U) {  // expert pruning: the N most routed per stage in the stats file (ties: lower id)
            namespace dsp = strix::ds41::dspark;
            const std::uint32_t E = dsp::max_experts, S = dsp::stages;
            std::vector<double> cnt(std::size_t{S} * E, 0.0);
            std::ifstream kf(draft_keep_from);
            std::string line;
            std::uint32_t lines = 0;
            while (std::getline(kf, line)) {
                if (line.find("\"event\":\"route_stats\"") == std::string::npos) continue;
                const auto a = line.find("\"counts\":["), b = line.find(']', a);
                if (a == std::string::npos || b == std::string::npos) continue;
                std::istringstream cs(line.substr(a + 10, b - a - 10));
                std::string tok;
                std::size_t i = 0;
                while (std::getline(cs, tok, ',') && i < cnt.size()) cnt[i++] += std::stod(tok);
                if (i != cnt.size()) throw std::runtime_error("--draft-keep-from: a route_stats line without " + std::to_string(cnt.size()) + " counts");
                ++lines;
            }
            if (lines == 0) throw std::runtime_error("--draft-keep-from: no route_stats line in " + draft_keep_from);
            std::ostringstream ks;
            ks << "{\"event\":\"draft_keep\",\"keep\":" << draft_keep << ",\"lines\":" << lines << ",\"route_share\":[";
            dopt.keep.resize(S);
            for (std::uint32_t s = 0; s < S; ++s) {
                std::vector<std::uint32_t> ids(E);
                for (std::uint32_t e = 0; e < E; ++e) ids[e] = e;
                const double* c = cnt.data() + std::size_t{s} * E;
                std::stable_sort(ids.begin(), ids.end(), [&](std::uint32_t x, std::uint32_t y) { return c[x] > c[y]; });
                ids.resize(std::min(draft_keep, E));
                double tot = 0, kept = 0;
                for (std::uint32_t e = 0; e < E; ++e) tot += c[e];
                for (const auto e : ids) kept += c[e];
                ks << (s ? "," : "") << (tot > 0 ? kept / tot : 0.0);
                dopt.keep[s] = std::move(ids);
            }
            ks << "]}";
            emit(ks.str());
        }
        return dopt.keep;
    };
    if (max_rows == 0 && serve_dir.empty()) {
        bool windows = false;
        for (const auto& ph : split(phase_list(), ','))
            windows = windows || ph.rfind("wforce", 0) == 0 || ph.rfind("wsmoke", 0) == 0 ||
                      (!drafter_off && ph.rfind("spec", 0) == 0) ||
                      ((phases_arg == "auto" || !drafter_off) && ph.rfind("schats", 0) == 0);
        max_rows = windows ? 6U : 1U;
    }
    // Enable hits_first automatically for multi-row verify windows (R >= 2) when not explicitly configured or baseline.
    if (!hits_first_explicit && !baseline_arena && (native || max_rows >= 2U)) hits_first = true;
    if (pairs || k2_on) hits_first = false;  // pack slot translation follows the demand fence; K2: no arena
    // The prompt tile is separate from TierSite's verify limit. The layer sweep
    // uses the same attention/Engram state and a bounded pair of expert groups.
    const bool span_available = native_file && layers_arg == 40U && prompt_rows_override.value_or(1U) != 0U;
    if (span_request.value_or(false) && !span_available)
        usage("--layer-span-prefill needs full native file-tier prompts without baseline");
    const bool layer_span_prefill = span_request.value_or(span_available);
    o.prompt_rows = prompt_rows_override.value_or(layer_span_prefill ?
        std::min(kMaxNativeSpanRows, serve_dir.empty() ? std::max(1024U, chat_prompt) : max_positions_arg) :
        !stream_pairs && prof.on("prompt_layer_major") ? 128U : 0U);
    if (!layer_span_prefill && o.prompt_rows > kMaxTierPromptRows)
        usage("--prompt-rows above 4096 requires native layer-span prefill");
    const bool wide_prefill = o.prompt_rows != 0U;
    if (stream_pairs && wide_prefill) usage("streamed pairs exclude wide prompts");
    if (!native && !pairs && !k2_on && o.prompt_rows > 128U) usage("prompt tiles above 128 require a tiered routed pack, --native-experts or --k2-experts");
    if (wide_prefill && layers_arg != 40U) usage("wide prefill needs the full target");
    // the profile receipt: the resolution plus every lever's effective form after the options ("on" = today's default)
    const auto profile_json = [&]() {
        const auto onoff = [](bool b) { return std::string(b ? "on" : "off"); };
        return prof.json([&](std::string_view lever) -> std::string {
            if (lever == "lean_state") return onoff(o.lean_state);
            if (lever == "q8_r1") return q8_r1 ? (q8_r1_pad ? "pad" : "on") : "off";
            if (lever == "dsrtxk") return onoff(dsrtxk_on);
            if (lever == "fuse") return onoff(fuse_on);
            if (lever == "decode_forms") {
                if (!records_inline && !router_form0 && !qakv_auto) return "on";
                return records_inline && router_form0 && qakv_auto ? "off" : "custom";
            }
            if (lever == "evict_auto") return evict == "auto" ? "on" : evict;
            if (lever == "controller") {
                const bool on = window_arg == "controller" && controller_prior == "builtin:64" && controller_scope == "chat" &&
                                controller_costs == "14.8,18.7,26.6,28.9,33.2,37.3,1.6";
                const bool off = (controller_prior.empty() || controller_prior == "none") && controller_costs == "none" && controller_scope == "run";
                return on ? "on" : off ? "off" : "custom";
            }
            if (lever == "draft_keep")
                return !baseline_arena && !draft_keep_given && draft_keep == 0U && draft_keep_from.empty()
                    ? "on"
                    : draft_keep == 0U ? "off" : std::to_string(draft_keep);
            if (lever == "draft_vocab_auto") return draft_vocab.rfind("auto", 0) == 0 ? "on" : draft_vocab == "full" ? "off" : draft_vocab;
            if (lever == "wb_defer") return onoff(wb_defer);
            if (lever == "ce_pacing") return onoff(ce_pacing);
            if (lever == "wb_stream") return onoff(wb_stream);
            if (lever == "file_tier") return onoff(file_tier);
            if (lever == "residency_auto")
                return residency_auto && residency_save_auto ? "on" : !residency_auto && residency_seed.empty() && residency_save.empty() ? "off" : "custom";
            if (lever == "warmup_graphs")
                return warmup_graphs_auto ? (serve_dir.empty() ? "on (serve only)" : "on") : warmup_graphs.empty() ? "off" : "custom";
            if (lever == "engram_cache")
                return o.engram_cache_auto ? "auto" : o.engram_cache_mb == 512U ? "on" : o.engram_cache_mb == 0U ? "off" : std::to_string(o.engram_cache_mb);
            if (lever == "fast_attention") return onoff(o.fast_attention);
            if (lever == "fast_index") return onoff(o.fast_index);
            if (lever == "fast_dense") return onoff(o.fast_dense);
            if (lever == "prompt_tile_kernels") return onoff(o.prompt_tile_kernels);
            if (lever == "hc_pdl") return onoff(hc_pdl);
            if (lever == "prompt_layer_major") return onoff(wide_prefill);
            return "";
        });
    };
    const auto effective_config = [&](bool session_policy = false) {
        // Resolve the same feature expansion as below, without calling any CUDA entry point.
        std::ostringstream j;
        j << std::boolalpha << "{";
        bool first = true;
        const auto field = [&](const char* k, const auto& v) {
            if (!first) j << ',';
            first = false;
            j << rs::json_str(k) << ':' << v;
        };
        const auto str = [&](const char* k, const std::string& v) { field(k, rs::json_str(v)); };
        field("dsrtxk", dsrtxk_on); field("fuse", fuse_on); field("records_inline", records_inline);
        field("router_form", router_form0 ? 0 : (dsrtxk_on || router_pf_explicit) ? 2 : 0);
        field("qakv_s1", !qakv_auto && (dsrtxk_on || o.decode_qakv_s1));
        field("q8_r1", q8_r1); field("q8_r1_pad", q8_r1_pad);
        str("drafter", strix::ds41::rtx::drafter_mode_name(drafter_mode)); field("drafter_select", "{" + drafter_sel.json() + "}");
        field("draft_keep", draft_keep); field("arena_gib", arena_gib); field("arena_auto", arena_auto); field("lean_state", o.lean_state);
        str("draft_vocab", draft_vocab);
        str("controller_scope", controller_scope);
        // Source filenames are provenance, not different runtime settings. Compare effective data below in CPU tests.
        std::string prior = "none";
        if (!controller_prior.empty() && controller_prior != "none") {
            const auto t = *resolve_prior(controller_prior);
            std::ostringstream ps;
            for (const auto& row : t.seen) for (auto v : row) ps << v << ',';
            ps << '/';
            for (const auto& row : t.hits) for (auto v : row) ps << v << ',';
            prior = ps.str();
        }
        str("controller_prior", prior); str("controller_costs", initial_costs(native_file));
        const auto keep = resolve_keep([](const std::string&) {});
        std::ostringstream kj;
        kj << '[';
        for (std::size_t st = 0; st < keep.size(); ++st) {
            kj << (st ? ",[" : "[");
            for (std::size_t n = 0; n < keep[st].size(); ++n) kj << (n ? "," : "") << keep[st][n];
            kj << ']';
        }
        kj << ']';
        field("draft_keep_ids", kj.str());
        field("controller_explore", controller_explore); field("controller_learn", controller_learn);
        field("controller_prior_alt", controller_prior_alt); str("controller_save", controller_save);
        field("spares", spares); field("host_spares", host_spares); field("predict", predict);
        field("decode_graphs", !stream_pairs && !no_decode_graphs && !o.stream_hashes);
        field("layer_span_prefill", layer_span_prefill);
        field("wide_prefill_rows", o.prompt_rows);
        field("max_rows", max_rows); str("window", window_arg); field("pressure_spares", pressure_spares);
        field("pressure_free", pressure_free); field("pressure_recent", pressure_recent);
        field("prefetch_layer", pf_layer); field("prefetch_token", pf_token);
        field("host_margin_gib", host_margin_gib); field("max_pinned_gib", max_pinned_gib);
        str("engram", o.engram);
        if (o.engram_cache_auto) str("engram_cache_mb", "auto");
        else field("engram_cache_mb", o.engram_cache_mb);
        str("evict", evict); field("census", census);
        field("wb_defer", wb_defer); field("wb_alt", wb_alt); field("flush_ready", flush_ready);
        field("ce_pacing", ce_pacing);
        field("wb_stream", wb_stream);
        field("file_tier", file_tier);
        field("hybrid_proposer", hybrid_on);
        field("dspark_incremental_stop", incremental_stop);
        field("suffix_truncate", native && file_tier && suffix_truncate && !baseline_arena);
        const auto gib_str = [](double g) {
            if (g < 0) return std::string("auto");
            std::ostringstream gs;
            gs << g;
            return gs.str();
        };
        str("ram_expert_gib", gib_str(ram_expert_gib));
        str("ram_inclusive_gib", bounded_share ? "auto" : gib_str(ram_inclusive_gib));
        field("tier_hits_first", hits_first);
        field("ooo_subset", ooo_subset);
        field("tier_disk_queue_adapt", disk_queue_adapt); field("tier_bank_keep", bank_keep);
        field("tier_clean_evict", clean_evict); field("tier_revert_unused", revert_unused);
        field("disk_landings", disk_landings); field("winpf", winpf_on);
        field("shadow_lookahead", shadow_lookahead);
        field("disk_prefetch", disk_prefetch); field("disk_staging", disk_staging); if (disk_queue == strix::ds41::cuda::kDiskQueueAuto) str("disk_queue", "auto"); else field("disk_queue", disk_queue);
        str("vram_total_gib", caps.device_capped() ? gib_str(caps.vram_total_gib) : std::string("none"));
        str("ram_total_gib", caps.host_capped() ? gib_str(caps.ram_total_gib) : std::string("none"));
        field("vram_margin_gib", caps.vram_margin_gib); field("ram_margin_gib", caps.ram_margin_gib);
        field("trusted", trusted_slim);
        field("budget_receipt", caps.measuring()); field("budget_sample_ms", budget_sample_ms);
        // the plan itself needs the measured fixed parts (load time: the 'budget' event, stage "plan"); here its rule
        str("budget_plan", !caps.capped() ? std::string("none: today's arena (--vram-expert-gib) and pinned tier (--ram-expert-gib)") :
            std::string("at load: arena slots = min(--vram-expert-gib, (") + (caps.device_capped() ? gib_str(caps.vram_total_gib) : std::string("no cap")) +
            " GiB - measured context/trunk/drafter/workspaces - " + gib_str(caps.vram_margin_gib) + " margin - bank/site/graph reserves) / expert); pinned blocks = min(--ram-expert-gib, (" +
            (caps.host_capped() ? gib_str(caps.ram_total_gib) : std::string("no cap")) + " GiB - measured commit - " + gib_str(caps.ram_margin_gib) +
            " margin - load staging) / expert); the rest in the model file; refused with the minimum when the fixed part does not fit");
        str("warmup_graphs", warmup_graphs.empty() ? "none" : warmup_graphs);
        str("residency_seed", residency_seed.empty() ? "none" : (residency_auto ? "auto:" : "") + residency_seed);
        str("residency_save", residency_save.empty() ? "none" : residency_save);
        if (!fixed_keys.empty()) field("fixed_experts", fixed_keys.size());
        const char* serial = strix::envcfg::lookup_unrecorded("DG_LOAD_SERIAL");
        field("load_serial", serial && std::string(serial) == "1");
        field("layers", layers_arg); field("warm", warm); field("draft_device", draft_device);
        field("attn_warps", attn_warps ? attn_warps : dsrtxk_on ? 4 : 0);
        str("routed_format", stream_pairs ? "staged-pair-a8g64-v1-unqualified" : pairs ? "auto-tiered-pair-a8g64-v1-unqualified"
            : k2_on ? "k2-trellis-resident-unqualified"
            : native ? (native_fast ? "cuda-ds41-mxfp4-e8m0-fp8-v1" : "cuda-ds41-mxfp4-e8m0-v1") : "gguf");
        if (native) str("native_experts", native_path);
        str("k2_experts", k2_on ? k2_pack.string() : "off");
        field("k2_pass_rows", k2_pass_rows); field("k2_mma", k2_mma); field("k2_mma_min_rows", k2_mma_min_rows);
        if (k2_prompt_pass_auto) str("k2_prompt_pass_rows", "auto");
        else field("k2_prompt_pass_rows", k2_prompt_pass_rows);
        field("vision", !vision_path.empty());
        field("vision_tensor", vision_tensor);
        field("max_positions", max_positions_arg); str("cache", cache_kind); str("reset_cache", reset_cache);
        field("decode_fuse_hc", fuse_on || o.decode_fuse_hc);
        field("decode_fuse_shared", fuse_on || o.decode_fuse_shared);
        field("decode_router_v2", dsrtxk_on || o.decode_router_v2);
        field("decode_ob_one", dsrtxk_on || o.decode_ob_one);
        field("decode_shared_fork", dsrtxk_on || o.decode_shared_fork);
        field("decode_attn_fork", dsrtxk_on || o.decode_attn_fork);
        field("decode_ob_expand", dsrtxk_on || o.decode_ob_expand);
        field("decode_moe_expand", dsrtxk_on || o.decode_moe_expand);
        str("dense_onfly", strix::ds41::cuda::dense_onfly_name(o.dense_onfly));
        field("fast_attention", o.fast_attention);
        field("fast_index", o.fast_index);
        field("fast_dense", o.fast_dense);
        field("prompt_tile_kernels", o.prompt_tile_kernels);
        field("moe_v1b3", dsrtxk_on || moe_v1b3);
        field("hc_cluster", dsrtxk_on || hc_cluster);
        field("hc_pdl", hc_pdl);
        field("engram_overlap", o.engram_overlap);
        field("engram_device_gate", o.engram_device_gate);
        field("decode_pdl", pdl_on || o.decode_pdl);
        str("winpf_prior", winpf_prior_file);
        field("winpf_min_votes", winpf_knobs.l1_min_votes);
        field("winpf_l1_cap", winpf_knobs.l1_cap); field("winpf_pmin", winpf_knobs.l1_pmin);
        field("winpf_prior_cap", winpf_knobs.prior_cap); field("winpf_prior_pmin", winpf_knobs.prior_pmin);
        field("winpf_revert", winpf_knobs.revert_unused);
#ifdef STRIX_DS41_HTTP
        str("http_host", http_host);
        field("http_port", http_port);
        field("slots", user_slots);
        field("prefix_cache_mb", prefix_mb);
        field("screened_lm_head", screened_lm_head);
        field("expert_read_locations_configured", strix::ds41::read_location_count(o.weight_read.weight_dirs));
#endif
        field("serve", common_http || !serve_dir.empty()); field("serve_idle", serve_idle_s); field("serve_max", serve_max);
        field("profile", profile_json());
        if (session_policy) {
        field("session_cache",session_config.enabled);field("session_disk",session_config.enabled&&session_config.disk);
        field("prefix_ring_mb",prefix_ring_mb.value_or(prefix_ring_dir.empty()?0:512));
        field("session_ram_bytes",session_config.ram==UINT64_MAX?0:session_config.ram);field("session_max_parked",session_config.max_parked);
        field("session_explicit_opt_in",session_config.explicit_opt_in);str("session_route","rtx-tp1-decode-rows");
        field("session_disk_bytes",session_config.disk_bytes);str("session_dir",session_config.dir.string());
        str("session_off_reason",session_config.reason);
        }
        j << "}";
        return j.str();
    };
    if(serve_dir.empty())session_config.off("not serving");
    else if(layers_arg!=40)session_config.off("requires 40 layers");
    else if(!session_config.ram||!session_config.max_parked)session_config.off("zero RAM budget or parked limit");
    strix::ds41::session::qualify(session_config,"rtx-tp1-decode-rows");
    if(!session_config.enabled&&session_config.reason.empty())session_config.reason="environment";
    if (print_config) {
        session_config.resolve_ram();session_config.resolve_directory();
        std::puts(effective_config(true).c_str());
        return 0;
    }
    const bool launch_wb_defer = wb_defer, launch_flush_ready = flush_ready;  // a worker without ts_dg_set_sched keeps them
    const auto set_env = [](const std::string& n, const std::string& v) {  // "\x01" = unset
#ifdef _WIN32
        _putenv_s(n.c_str(), v == "\x01" ? "" : v.c_str());
#else
        if (v == "\x01") unsetenv(n.c_str()); else setenv(n.c_str(), v.c_str(), 1);
#endif
    };
    // the request variables as the process started (before any --env): every request rebuilds its environment from it
    std::map<std::string, std::string> start_env;
    for (const char* n : {"STRIX_DS41_CUDA_ENGRAM_CHECK", "STRIX_DS41_REPLICA_WINDOW_ENGRAM_PREFETCH"}) {
        const char* v = strix::envcfg::lookup_unrecorded(n);
        start_env[n] = v ? std::string(v) : std::string("\x01");
    }
    const auto apply_env = [&]() {  // start values, then every --env of the launch args and the request, in order
        for (const auto& [n, v] : start_env) set_env(n, v);
        for (const auto& e : req_env) {
            const auto eq = e.find('=');
            if (eq == std::string::npos || eq == 0 || !rs::is_request_env(e.substr(0, eq))) usage(("--env NAME=VALUE with a request variable, got " + e).c_str());
            set_env(e.substr(0, eq), e.substr(eq + 1));
        }
    };
    apply_env();
    if (!std::isfinite(arena_headroom_gib) || arena_headroom_gib < 0.0 || arena_headroom_gib > 1024.0)
        usage("--arena-headroom-gib must be finite in 0..1024");
    const bool serving = !serve_dir.empty();
    const auto ring_bytes = prefix_ring_mb.value_or(prefix_ring_dir.empty() ? 0 : 512) << 20;
    if (ring_bytes && (!serving || !session_config.enabled))
        usage("--prefix-ring-mb / --prefix-ring-dir require --serve with session caching");
    strix::exec::PrefixRing prefix_ring(ring_bytes, prefix_ring_dir);
    if (serve_session_mib && !serving) usage("--serve-session-mib requires --serve");
    if (serving && max_positions_arg == 0) usage("--serve needs --max-positions N (the absolute capacity every request and its fresh reference share)");
    if (serving && max_rows == 0) usage("--serve needs --max-rows R");
    // Default ON: every option is bitwise; full-model qualification measured
    // all-hit 10.50 vs 12.62 ms/token; full-loop improvement +5.8..+10.8 %, all-hit 10.51 ms.
    // The flags above stay accepted; --dsrtxk-off / --fuse-off restore the measured baselines.
    if (fuse_on) o.decode_fuse_hc = o.decode_fuse_shared = true;
    if (pdl_on) o.decode_pdl = true;
    if (dsrtxk_on) {
        o.decode_router_v2 = o.decode_ob_one = o.decode_shared_fork = o.decode_attn_fork = true;
        o.decode_ob_expand = o.decode_moe_expand = moe_v1b3 = true;
        if (!attn_warps) attn_warps = 4;                        // --attn-h1 unless --attn1 was given
        strix::ds41::cuda::set_hc_norm_cluster(true);           // --hc-cluster
        // --router-pf (form 2) default ON (measured: bitwise rows 1..8; R1 15.4 vs 17.3 us,
        // R2 17.4 vs 21.4 us; 8-layer smokes -0.5 %); --router-pf0 restores form 0
        strix::ds41::cuda::set_router_v2_form(2);
        // --qakv-s1 default ON (measured: smokes == reference, -1.54/-1.84/-1.94 % device ms
        // vs the bracketing parents; bench q_a S=1 11.4 vs S=2 12.9 us, bitwise); --qakv-auto restores the automatic split
        o.decode_qakv_s1 = true;
    }
    strix::ds41::cuda::set_q8_r1(q8_r1);
    strix::ds41::cuda::set_q8_r1_pad(q8_r1_pad);
    strix::ds41::cuda::set_hc_norm_cluster(dsrtxk_on || hc_cluster);
    strix::ds41::cuda::set_hc_pdl(hc_pdl);
    strix::ds41::cuda::set_router_v2_pdl(hc_pdl);
    if (router_pf_explicit) strix::ds41::cuda::set_router_v2_form(2);
    if (router_form0) strix::ds41::cuda::set_router_v2_form(0);
    if (qakv_auto) o.decode_qakv_s1 = false;  // --qakv-auto wins over --qakv-s1 and the default  // --router-pf0 wins over --router-pf and the default
    if (attn_warps) strix::ds41::cuda::attn::set_attention_chunk_warps(attn_warps);
    strix::ds41::cuda::attn::set_attention_prefetch(attn_pf_on);
    std::fprintf(stderr, "decode options: fuse %s, dsrtxk %s\n", fuse_on ? "on" : "off", dsrtxk_on ? "on (default)" : "off");
    // A pack chat can start at position zero without importing a different arithmetic identity.
    const bool fresh_chat = (pairs || k2_on || native) && state_file.empty() &&
        std::ranges::all_of(split(phase_list(), ','), [](const auto& phase) {
            return phase.starts_with("chats") || phase.starts_with("schats");
        });
    if (!fresh_chat && state_file.empty()) usage("--import-state is required");
    if (cache_kind != "tierstream") usage("--cache: tierstream (the replica's own cache was removed)");
    // ---- per-request configuration: phases, fixtures, checks (the launch args once; with --serve every request) ----
    std::vector<std::string> phases;
    bool any_exact = false, any_chats = false, any_window = false, any_draft = false;
    // the imported state (re-read when a request names another --import-state; capacity checked against the load's)
    auto imported0 = fresh_chat ? strix::deepseek41::AttentionState{} : strix::deepseek41::load_attention_state(state_file);
    strix::ds41::session::LaunchSeed<decltype(imported0)> session_seed_holder(session_config.enabled,state_file,
        [](const std::filesystem::path& p){return strix::deepseek41::load_attention_state(p);});
    std::string imported_path = state_file;
    std::map<std::uint32_t, RefStep> ref;
    std::vector<std::pair<std::string, std::vector<std::uint32_t>>> seqs;
    // phase names: a trailing 'w' (window phases only) turns window prefetch on for that phase
    const auto winpf_phase = [](const std::string& ph) {
        return !ph.empty() && ph.back() == 'w' &&
               (ph.rfind("wforce", 0) == 0 || ph.rfind("spec", 0) == 0 || ph.rfind("schats", 0) == 0);
    };
    const auto needed_extra64 = [&]() {  // rows above the imported position the phases need (the capacity), no wrap
        std::uint64_t extra = std::uint64_t{steps} + 16U;
        if (any_chats) extra = std::max(extra, std::uint64_t{chat_prompt} + chat_steps + 16U);
        return extra;
    };
    const auto needed_extra = [&]() {
        const std::uint64_t e = needed_extra64();
        if (e > 0x7fffffffULL) usage("--steps / --chat-prompt / --chat-steps too large");
        return static_cast<std::uint32_t>(e);
    };
    std::shared_ptr<const strix::serve::BpeTokenizer> guard_tokenizer;
    bool guard_requested = false;
    std::vector<unsigned> guard_stops;
    const auto admit_guard = [&] {
        if (qual || !qual_dump.empty() || baseline_arena ||
            !strix::serve::thinking_guard_enabled(prof.name, strix::envcfg::text("STRIX_DS41_BASELINE"))) return false;
        if (!guard_tokenizer) {
            guard_tokenizer = strix::serve::BpeTokenizer::load_gguf(model);
            for (auto id : strix::model_data::deepseek_v4_1_flash_1214::sampling::stop_tokens)
                guard_stops.push_back(static_cast<unsigned>(id));
            guard_stops.push_back(guard_tokenizer->eos_token());
        }
        return guard_tokenizer->find("<think>") < guard_tokenizer->vocab_size() &&
               strix::serve::thinking_closure_usable(*guard_tokenizer, guard_stops);
    };
    const auto fresh_guard = [&](unsigned steps) {
        return strix::serve::make_thinking_guard(guard_tokenizer, guard_tokenizer->find("</think>"),
            strix::serve::ThinkingLoopGuard::budget(steps, 75), nullptr, guard_stops, 3, strix::serve::thinking_guard_policy());
    };
    const auto starts_thinking = [&](const auto& ids) {
        const auto n = std::min<std::size_t>(chat_prompt, ids.size());
        return n && ids[n - 1] == guard_tokenizer->find("<think>");
    };
    std::optional<rs::RequestSampler> request_sampler;
    const auto prepare_request = [&]() {
    phases = split(phase_list(), ',');
    if (!image_file.empty()) {
        if (vision_path.empty()) usage("--image needs a worker loaded with --vision");
        if (phases.size() != 1 || chats_arg.find(',') != std::string::npos ||
            (phases.front().rfind("chats", 0) != 0 && phases.front().rfind("schats", 0) != 0))
            usage("--image needs a single chat phase and sequence");
    }
    drafter_plain.clear();
    if (request_sampler) {
        const bool sampled_spec = strix::ds41::dspark::sampled_enabled() && !draft_file.empty() &&
            request_sampler->policy().temperature > 0 &&
            user_slots == 1 && max_rows > 1 && window_arg != "probe" && probe_phase.empty();
        if (qual || !qual_dump.empty()) throw rs::SamplingReject(std::string(qual ? "--qual" : "--qual-dump") + " requires greedy decoding");
        if (!draft_trace.empty()) throw rs::SamplingReject("--draft-trace is unavailable with --temperature above zero");
        if (chat_prompt == 0) throw rs::SamplingReject("--chat-prompt must supply a row for sampling");
        if (phases.empty()) throw rs::SamplingReject("--phases must include a chat phase for sampling");
        for (auto& ph : phases) {
            if (sampled_spec && ph.starts_with("schats")) continue;
            const auto plain = rs::sampled_chat_phase(ph);
            if (plain != ph) drafter_plain += (drafter_plain.empty() ? "" : ",") + ph + "->" + plain;
            ph = plain;
        }
    } else if (drafter_off && phases_arg != "auto")  // explicit DSpark phases fall back to their plain equivalent
        for (auto& ph : phases) {
            const auto plain = strix::ds41::rtx::plain_phase(ph);
            if (plain.empty()) continue;
            if (serve_dir.empty() && drafter_mode == strix::ds41::rtx::DrafterMode::off)
                usage(("phase " + ph + " needs the drafter (--drafter off)").c_str());
            drafter_plain += (drafter_plain.empty() ? "" : ",") + ph + "->" + plain;
            ph = plain;
        }
    any_exact = any_chats = any_window = any_draft = false;
    for (const auto& ph : phases) {
        if (ph.rfind("exact", 0) == 0 || ph.rfind("pressure", 0) == 0) any_exact = true;
        else if (ph.rfind("wforce", 0) == 0) any_exact = any_window = true;
        else if (ph.rfind("spec", 0) == 0) any_exact = any_window = any_draft = true;
        else if (ph.rfind("schats", 0) == 0) {
            any_chats = any_window = true;
            any_draft = any_draft || phases_arg != "auto" || !draft_file.empty();
        }
        else if (ph.rfind("chats", 0) == 0 || ph.rfind("dchats", 0) == 0) any_chats = true;
        else if (ph.rfind("wsmoke", 0) == 0) { any_window = true; if (layers_arg >= 40) usage("smoke phases need --layers < 40"); }
        else if (ph.rfind("gsmoke", 0) == 0) { any_window = true; if (layers_arg >= 40 || layers_arg < 3) usage("gsmoke needs --layers 3..39"); }
        else if (ph.rfind("csmoke", 0) == 0) {
            any_window = true;
            if (layers_arg >= 40 || layers_arg < 3) usage("csmoke needs --layers 3..39");
            if (!o.stream_hashes) usage("csmoke needs --stream-hashes");
        }
        else if (ph.rfind("smoke", 0) == 0) { if (layers_arg >= 40) usage("smoke phases need --layers < 40"); }
        else usage(("unknown phase " + ph).c_str());
    }
    if (max_rows == 0) max_rows = any_window ? 6U : 1U;
    if (!user_slots || user_slots > 16) usage("--slots 1..16");
    // Gate max_rows on TierStream's exported TS_DG_MAX_IDS / SS_DG_MAX_IDS so
    // C=8x4=32 rows stay on CUDA Decode Graphs once TierStream exports >=256 IDs,
    // while remaining 100% safe against older 64-ID headers.
#if defined(TS_DG_MAX_IDS)
    constexpr std::uint32_t kTsMaxIds = static_cast<std::uint32_t>(TS_DG_MAX_IDS);
#elif defined(SS_DG_MAX_IDS)
    constexpr std::uint32_t kTsMaxIds = static_cast<std::uint32_t>(SS_DG_MAX_IDS);
#else
    constexpr std::uint32_t kTsMaxIds = 64U;
#endif
    constexpr std::uint32_t kTierMaxRows = kTsMaxIds >= 256U ? 32U : 8U;
    if (common_http || user_slots > 1) {
        if (!native || !o.prompt_rows || max_rows > 32 || !image_file.empty())
            usage("packed chats need native text prompts and up to 32 rows");
        if (!batch_rows)
            batch_rows = row_limit_given ? std::max(user_slots, max_rows) : std::min(32U, 4U * user_slots);
        max_rows = std::min(batch_rows, kTierMaxRows);  // TierStream demand bank, larger unions use native span dispatch
    }
    if (max_rows > kTierMaxRows) usage(kTierMaxRows == 32U ? "--max-rows 1..32" : "--max-rows 1..8");
    if (any_window && max_rows < 2U) usage("window phases need --max-rows >= 2");
    if (any_draft && draft_file.empty()) usage("spec / schats phases need --draft");
    if (!common_http && user_slots == 1 && any_draft && !hybrid_on && max_rows > dspark_rows()) usage("--max-rows above the drafter's window (6)");
    if (pairs && (verify_n || any_exact || !any_chats || layers_arg != 40U || census))
        usage("--rot-lut-pack requires full chat phases without GGUF arena verification or census");
    if (k2_on && (verify_n || any_exact || census))
        usage("--k2-experts: no GGUF arena verification (--verify), census or exact phases against a GGUF-expert reference");
    if (any_exact && ref_file.empty()) usage("exact phases need --ref");
    if (layers_arg < 40 && (any_exact || any_chats)) usage("--layers < 40 runs smoke phases only");
    if (layers_arg < 40 && ref_file.empty()) usage("smoke phases need --ref (its fed tokens)");
    if (!common_http && any_chats && (chats_arg.empty() || seqs_file.empty())) usage("chats phases need --chats and --seqs-file");
    // fixtures before any load: the reference covers every compared position, the chats exist
    if (fresh_chat && (!state_file.empty() || !std::ranges::all_of(phases, [](const auto& ph) {
            return ph.starts_with("chats") || ph.starts_with("schats");
        }))) usage("fresh routed workers accept only position-zero chats without imported state");
    if (!fresh_chat && (g_serving || state_file != imported_path)) {  // the worker re-reads it for every request (content, not path)
        session_seed_holder.before_replace(imported0,session_config.enabled,state_file);
        imported0 = strix::deepseek41::load_attention_state(state_file);
        session_seed_holder.after_replace(state_file);
        imported_path = state_file;
    }
    ref = ref_file.empty() ? std::map<std::uint32_t, RefStep>{} : read_ref(ref_file);
    if (!ref_file.empty())
        for (std::uint32_t i = 0; i < steps; ++i)
            if (!ref.count(static_cast<std::uint32_t>(imported0.position) + i)) usage("the reference log does not cover every step position");
    if (any_exact && steps < kQualifySteps) usage("exact phases need --steps >= 64 (qualification)");
    seqs.clear();
    if (!common_http && any_chats) {
        std::ifstream sf(seqs_file);
        if (!sf) usage("cannot read --seqs-file");
        std::string line;
        while (std::getline(sf, line)) {
            const auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::vector<std::uint32_t> ids;
            for (const auto& v : split(line.substr(tab + 1), ',')) ids.push_back(static_cast<std::uint32_t>(std::stoul(v)));
            seqs.emplace_back(line.substr(0, tab), std::move(ids));
        }
        for (const auto& c : split(chats_arg, ',')) {
            const auto index = std::stoul(c);
            if (index >= seqs.size()) usage("a --chats index is outside --seqs-file");
            if (request_sampler && seqs[index].second.empty())
                throw rs::SamplingReject("--seqs-file must supply a prompt row for sampling");
        }
    }
    for (const auto& ph_full : phases) {
        const std::string ph = winpf_phase(ph_full) ? ph_full.substr(0, ph_full.size() - 1) : ph_full;
        auto suffix = ph.rfind("dchats", 0) == 0 || ph.rfind("schats", 0) == 0 || ph.rfind("wforce", 0) == 0 || ph.rfind("wsmoke", 0) == 0 ||
                              ph.rfind("csmoke", 0) == 0 || ph.rfind("gsmoke", 0) == 0
                          ? ph.substr(6)
                      : ph.rfind("smokep", 0) == 0 ? ph.substr(6)
                      : ph.rfind("spec", 0) == 0 ? ph.substr(4)
                      : ph.rfind("exact", 0) == 0 || ph.rfind("chats", 0) == 0 || ph.rfind("smoke", 0) == 0 ? ph.substr(5) : std::string("0");
        if (ph.rfind("schats", 0) == 0 && suffix.find('f') != std::string::npos) {  // schats<K>[b<B>]f<N>: N fixed drafts
            const auto f = suffix.substr(suffix.find('f') + 1);
            if (f.empty() || f.find_first_not_of("0123456789") != std::string::npos || std::stoul(f) == 0 || std::stoul(f) > 5) usage(("bad phase " + ph).c_str());
            suffix.erase(suffix.find('f'));
        }
        if ((ph.rfind("chats", 0) == 0 || ph.rfind("dchats", 0) == 0 || ph.rfind("schats", 0) == 0) && suffix.find('b') != std::string::npos) suffix.erase(suffix.find('b'), 1);  // chats<K>b<B>
        if (ph.rfind("pressure", 0) == 0) suffix = ph.size() > 8 ? ph.substr(8) : std::string("0");
        if ((ph.rfind("wsmokep", 0) == 0 || ph.rfind("wforcep", 0) == 0)) suffix = ph.substr(7);  // window phases under pressure
        if ((suffix.empty() || suffix.find_first_not_of("0123456789") != std::string::npos)) usage(("bad phase " + ph).c_str());
        {  // K = the phase's first digits (prefixes carry none): within the opened max_predict and rows x K <= 64
            const auto d0 = ph.find_first_of("0123456789");
            const std::uint64_t kk = d0 == std::string::npos ? 0U : std::stoull(ph.substr(d0, ph.find_first_not_of("0123456789", d0) - d0));
            if (kk > std::max(predict, 8U) || std::uint64_t{max_rows} * kk > kTsMaxIds) usage(("phase " + ph + ": K above max(--predict, 8) or max-rows x K above TS_DG_MAX_IDS").c_str());
        }
    }
    };
    const auto prepare_chat_request = [&] {
        prepare_request();
        if (!any_chats || any_exact || !admit_guard()) return;
        for (const auto& c : split(chats_arg, ','))
            guard_requested |= starts_thinking(seqs.at(std::stoul(c)).second);
        if (guard_requested && !request_sampler) {
            request_sampler.emplace(strix::guarded_greedy_policy());
            // Only the plain phase exposes target logits for every decision.
            prepare_request();
        }
    };
    if (serving || common_http) prepare_request();
    else prepare_chat_request();
    if (!drafter_plain.empty())
        std::fprintf(stderr, "drafter: not loaded (%s); running the plain phases %s\n", drafter_sel.reason.c_str(), drafter_plain.c_str());
    std::shared_ptr<const strix::weight::Source> admitted;
    if (layers_arg == 40U || !receipt.empty()) {
        if (receipt.empty()) usage("the full model needs --receipt (admitted SHA-256 of this file)");
        const auto& pin = strix::deepseek41::pinned_file(strix::deepseek41::PinnedFileKind::target_q2);
        try {
            if (strict_target_pin) {
                admitted = strix::weight::admit_file(model, receipt, pin.bytes, pin.sha256_hex);
                target_sha256 = std::string(pin.sha256_hex);
            } else {
                admitted = strix::weight::admit_file_from_receipt(model, receipt, &target_sha256, trusted_slim);
            }
        } catch (const std::exception& e) { usage(e.what()); }
        o.weight_read.primary_sha256 = target_sha256;
    }
    std::ofstream js, tl;
    // a step's record (JSON line + timeline lines) is formatted and written while the next step runs (CudaStepIo::
    // after_launch), off the token loop's critical path; any other emit writes the pending record first (same order)
    std::function<void()> deferred;
    const auto flush_deferred = [&]() {
        if (!deferred) return;
        auto f = std::move(deferred);
        deferred = nullptr;
        f();
    };
    const auto open_outputs = [&]() {  // --json / --timeline (append), reopened for every request
        flush_deferred();              // a pending record belongs to the previous request's files
        if (js.is_open()) js.close();
        if (tl.is_open()) tl.close();
        js.clear();
        tl.clear();
        if (!json_out.empty()) js.open(json_out, std::ios::app);
        if (!timeline_out.empty()) tl.open(timeline_out, std::ios::app);
        if ((!json_out.empty() && !js) || (!timeline_out.empty() && !tl)) usage("cannot open --json / --timeline for writing");
    };
    open_outputs();
    std::function<std::string(const std::string&)> census_summary;
    const auto emit = [&](const std::string& input) {
        const std::string line = census_summary ? census_summary(input) : input;
        flush_deferred();
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (js) js << line << "\n";
    };
    int failures = 0;
    emit("{\"event\":\"profile\",\"trusted\":" + std::string(trusted_slim ? "true" : "false") + "," + profile_json().substr(1));
    emit("{\"event\":\"drafter_select\"," + drafter_sel.json() + "}");
    // once per request whose speculative phases run plain (the drafter is not loaded)
    const auto note_plain = [&](const std::string& request) {
        if (drafter_plain.empty()) return;
        emit("{\"event\":\"drafter_off_plain\"" + (request.empty() ? std::string() : ",\"request\":" + rs::json_str(request)) +
             ",\"reason\":" + rs::json_str(request_sampler ? "sampling-v1" : drafter_sel.reason) +
             ",\"phases\":" + rs::json_str(drafter_plain) + "}");
    };
    if (serve_dir.empty()) note_plain("");
    try {
        const auto t_load = std::chrono::steady_clock::now();
        const auto& imported = imported0;
        // capacity: --max-positions N (absolute; required with --serve: every request and its fresh-process reference
        // share it - it sizes the attention state and bounds the decode scan, part of the launch geometry), else what
        // the phases need above the imported position (as before)
        const auto required_positions = common_http ? max_positions_arg : std::uint64_t{imported.position} + needed_extra();
        if (required_positions >= 0xffffffffULL) usage("request context capacity overflows positions");
        if (max_positions_arg != 0 && max_positions_arg < required_positions)
            usage("--max-positions below what the phases need (imported position + steps + 16 / chat prompt + steps + 16)");
        o.max_positions = max_positions_arg != 0 ? max_positions_arg : static_cast<std::uint32_t>(required_positions);
        o.end_layer = layers_arg;
        o.tiers.assign(40, ExpertTier::file);
        o.slots = 0;  // no expert bytes of its own (and no background expert loader): the MoE sites are TierSite's
        o.decode_rows = std::max(8U, batch_rows);
        if (common_http || user_slots > 1) {
            o.engram_prefetch = false;
            o.decode_attn_fork = false;
        }
        o.share_step_storage = true;
        o.compact_span = layer_span_prefill && !qual && !chat_logits && serve_dir.empty();
        o.external_prompt_stream = o.compact_span && max_rows >= 6U && o.prompt_rows >= 8192U;
        o.screened_lm_head = screened_lm_head && !request_sampler;
        o.decode_only = true;  // the replica imports its state and only decodes: no prefill buffers (~1.4 GiB at 2K)
        o.decode_graphs = !stream_pairs && !no_decode_graphs;
        // An eager first window waits on the host for file rows between
        // launches while the tier service is already waiting for exports.
        // Capture and upload the whole shape before opening that token.
        if (o.decode_graphs && (pairs || (o.engram_overlap && o.engram_device_gate && o.engram == "file")))
            o.decode_graph_warmup = 0;
        o.timing = timing;
        o.timing_ops = false;
        // --vram-total-gib / --ram-total-gib / --budget-receipt: the device's use before this process's context (NVML),
        // then every fixed part measured as it lands (context, trunk, drafter, workspaces), then the planner
        std::unique_ptr<replica_budget::Meter> meter;
        if (caps.measuring()) {
            meter = std::make_unique<replica_budget::Meter>(budget_sample_ms);
            meter->begin(o.device);
            if (vram_card_cap && meter->before()) {  // whole-card cap -> this process's allowance (ds41_rtx_budget.hpp)
                const double card_gib = caps.vram_total_gib;
                caps.vram_total_gib = strix::ds41::rtx::card_cap_allowance_gib(card_gib, meter->before());
                vram_card_cap = false;
                std::fprintf(stderr, "ds41-replica: device cap %.3f GiB is the whole card; %.3f GiB already in use (%s) -> allowance %.3f GiB\n",
                             card_gib, static_cast<double>(meter->before()) / 1073741824.0, meter->baseline(), caps.vram_total_gib);
            }
        }
        if (pairs) {
            namespace hy = strix::weight::hybrid_rot_lut;
            const auto info = strix::gguf::read_file(model);
            hy::Request request;
            request.pack = routed_pack;
            // The receipt authenticates the slim file. Its source checkpoint has a separate identity.
            if (const auto* pack = info.find_metadata("deepseek41.slim.pack")) {
                const auto* checkpoint = info.find_metadata("deepseek41.slim.checkpoint");
                if (!checkpoint || !checkpoint->string_value || !pack->string_value)
                    throw std::invalid_argument("missing slim overlay identity");
                request.checkpoint = hy::detail::parse_digest("slim checkpoint", *checkpoint->string_value);
                request.pin = hy::detail::parse_digest("slim pack", *pack->string_value);
            } else {
                request.checkpoint = hy::detail::parse_digest("target receipt", target_sha256);
            }
            request.trust_pinned_trailer = trusted_slim;
            request.routed = request.routed275 = true;
            request.roles = 0;
            request.exact_opt_in = true;
            o.routed_overlay = std::make_shared<hy::Overlay>(hy::Overlay::open(
                strix::ds41::hybrid_rot_lut::kRoutedFamily, request, stream_pairs ? "cuda-staged" : "cuda-tiered", std::cerr));
            if (!o.routed_overlay->on()) throw std::invalid_argument("routed pack admission failed");
        }
        // routed experts from a K2 / K1 trellis pack, resident on this device (declared before the objects that call it)
        std::unique_ptr<ss_budget_ledger, decltype(&ss_budget_ledger_free)> tier_ledger(nullptr, ss_budget_ledger_free);
        std::unique_ptr<TierSite> tier;
        const auto route_site = [&](const CudaMoeSite& s, bool prompt) {
            tier->enqueue(s.layer, s.rows, s.workspace, s.x, s.ids, s.weights, s.shared, s.raw, s.y, s.shared_expert, s.route_other, s.stream,
                          s.shared_join, s.hc_residual, s.hc_mixes, s.hc_out, s.hc_pre_carry, s.x_f32, prompt, s.prompt_position, s.shadow);
        };
        std::unique_ptr<ts_desc, decltype(&ts_desc_free)> descriptor(nullptr, ts_desc_free);
        if (native) {
            ts_desc* parsed = nullptr;
            if (ts_desc_from_file(native_path.c_str(), &parsed) != TS_OK)
                throw std::invalid_argument(std::string("native descriptor: ") + ts_last_error());
            descriptor.reset(parsed);
            o.routed_slim_banks = [parsed, native_fast](const strix::deepseek41::Config& c) {
                if (c.hidden_size != 5120 || c.moe_intermediate_size != 2304 || c.num_experts_per_tok != 6 ||
                    c.n_routed_experts != 384 || c.num_hidden_layers != 40 || c.swiglu_limit != 10 ||
                    ts_desc_n_layers(parsed) != int(c.num_hidden_layers))
                    throw std::invalid_argument("native MXFP4 trunk geometry mismatch");
                for (int l = 0; l < ts_desc_n_layers(parsed); ++l)
                    if (ts_desc_layer_units(parsed, l) != 384 || ts_desc_unit_bytes(parsed, l) != 18800640)
                        throw std::invalid_argument("native MXFP4 bank mismatch");
                return std::string(native_fast ? "cuda-ds41-mxfp4-e8m0-fp8-v1" : "cuda-ds41-mxfp4-e8m0-v1");
            };
            o.routed_site = [&](const CudaMoeSite& s) { route_site(s, false); };
        }
        std::unique_ptr<strix::ds41::cuda::K2Experts> k2;
        if (k2_on) {
            strix::ds41::cuda::K2Experts::Options ko;
            ko.pack = k2_pack;
            ko.mma = k2_mma;
            ko.mma_min_rows = k2_mma_min_rows;
            ko.window_rows = max_rows;  // decode / verify windows keep the exact kernels under --k2-mma-min-rows
            ko.first_layer = 0;
            ko.end_layer = layers_arg;
            {  // geometry, top-k and SwiGLU limit from the model's config (not the Options defaults)
                const auto info = strix::deepseek41::read_file(model);
                const auto* e = info.find_metadata("deepseek41.config");
                if (!e || !e->string_value) throw std::invalid_argument("--k2-experts: the model has no deepseek41.config");
                const auto kc = strix::deepseek41::parse_config_json(*e->string_value);
                if (kc.num_experts_per_tok == 0U || !std::isfinite(kc.swiglu_limit) || kc.swiglu_limit <= 0.0)
                    throw std::invalid_argument("--k2-experts: the model config has no routed top-k / SwiGLU limit");
                ko.geometry = strix::ds41::k2::target_geometry(kc);
                ko.top_k = kc.num_experts_per_tok;
                ko.limit = static_cast<float>(kc.swiglu_limit);
            }
            ko.capacity_rows = std::max({o.moe_chunk_rows, o.step_capacity(), max_rows});
            ko.pass_rows = std::min(k2_pass_rows, std::min(ko.capacity_rows, 4096U / ko.top_k));
            k2 = std::make_unique<strix::ds41::cuda::K2Experts>();
            k2->load(ko);
            k2->bind(o);  // every routed site of the object and the slim binder; no GGUF routed-expert bytes
            emit(k2->describe());
            if (meter) {
                STRIX_CUDA_CHECK(cudaDeviceSynchronize());
                meter->stage("k2_experts");
            }
        }
        CudaPrefill p(model, o);
        if (common_http || user_slots > 1) {
            const auto before = p.device_bytes();
            p.set_sequences(user_slots + 1, true);  // zero is the reusable prefill context
            emit(R"({"event":"slot_allocation","bytes":)" + std::to_string(p.device_bytes() - before) + "}");
        }
        std::unique_ptr<rs::VisionTower> vision;
        if (!vision_path.empty()) {
            const auto& target = p.target();
            vision = std::make_unique<rs::VisionTower>(vision_path, target.config, vision_tensor);
            emit("{\"event\":\"vision\",\"identity\":" + rs::json_str(vision->adapter.identity()) +
                 ",\"arithmetic\":" + rs::json_str(vision->encoder.arithmetic()) +
                 ",\"weight_bytes\":" + std::to_string(vision->encoder.device_bytes()) + "}");
        }
        const double dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
        if (meter) {  // dense / trunk weights + attention state for --max-positions + the prefill object's buffers
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            meter->stage("trunk");
        }
        int target_device = 0;
        STRIX_CUDA_CHECK(cudaGetDevice(&target_device));
        // DSpark drafter (before the pinned tier: its weights pass through host memory once). On the target's device it
        // reads the target's token_embd / output; on another device it holds its own copies.
        std::unique_ptr<CudaDrafter> drafter;
        double draft_load_s = 0.0;
        const int ddev = draft_device < 0 ? target_device : draft_device;
        // the drafter: with --serve whenever --draft is given (requests choose their phases), else when a phase drafts
        const bool load_drafter = serving ? !draft_file.empty() : any_draft;  // (--drafter off / auto-off: draft_file cleared)
        if (load_drafter) {
            const auto t_d = std::chrono::steady_clock::now();
            auto lw = strix::ds41::dspark::load_weights(model, draft_file);
            CudaDrafterOptions dopt;
            if (ddev == target_device) {
                dopt.token_embd = reinterpret_cast<const std::uint16_t*>(p.device_tensor("token_embd.weight"));
                dopt.output_tiled = p.head_tiled();  // the target's tiled head (no raw copy)
            }
            if (!baseline_arena && !draft_keep_given && draft_keep == 0U && draft_keep_from.empty()) {
                std::uint64_t routed_bytes = 0;
                for (const auto& st : lw->weights.stage)
                    routed_bytes += st.routed.gate.size() + st.routed.up.size() + st.routed.down.size();
                std::size_t free_b = 0, total_b = 0;
                {
                    DeviceScope ds(ddev);
                    STRIX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                }
                std::uint64_t room_b = free_b;
                if (caps.device_capped() && ddev == target_device) {
                    std::uint64_t fixed = strix::ds41::rtx::budget_bytes(caps.vram_margin_gib);
                    if (meter)
                        for (const auto& stage : meter->stages()) fixed += stage.second;
                    const auto cap_b = strix::ds41::rtx::budget_bytes(caps.vram_total_gib);
                    room_b = std::min<std::uint64_t>(room_b, cap_b > fixed ? cap_b - fixed : 0U);
                }
                if (room_b < routed_bytes + (4ULL << 30U)) draft_keep = 64U;
            }
            dopt.keep = resolve_keep(emit);
            {
                DeviceScope ds(ddev);
                drafter = std::make_unique<CudaDrafter>(lw->weights, dopt);
                if (common_http || user_slots > 1) drafter->reserve_slots(user_slots);
            }
            if (route_stats) {
                DeviceScope ds(ddev);
                drafter->set_route_stats(true);
            }
            draft_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d).count();
            emit("{\"event\":\"drafter\",\"device\":" + std::to_string(ddev) + ",\"target_device\":" + std::to_string(target_device) +
                 ",\"device_bytes\":" + std::to_string(drafter->device_bytes()) + ",\"load_s\":" + std::to_string(draft_load_s) + "}");
        }

        if (meter) {
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            meter->stage("drafter");
        }
        auto reader = native || pairs || k2_on ? nullptr : std::make_unique<GgufExpertReader>(model);
        const auto& cfg = p.target().config;
        auto shape = reader ? reader->shape() : MoeShape{cfg.hidden_size, cfg.moe_intermediate_size,
            cfg.n_routed_experts, cfg.num_experts_per_tok, static_cast<float>(cfg.swiglu_limit)};
        if (native) shape.format = RoutedFormat::native_mxfp4;
        if (shape.top_k == 0) shape.top_k = 6;
        DeviceBuffer<float> hidden_dev, hidden_raw;
        // the drafter on another GPU: the step's capture writes the rows straight into portable mapped pinned memory
        // (stores from the kernel, no copy engine: a D2H copy would queue behind the stream cache's writebacks) and the
        // drafter's GPU reads them from there
        struct HostRows {
            float* p = nullptr;
            ~HostRows() { if (p) cudaFreeHost(p); }
        } hidden_map;
        // STRIX_DS41_REPLICA_MAPPED_HIDDEN=1: the mapped capture also on one GPU (qualifies it in csmoke on a single GPU)
        const bool force_mapped = strix::envcfg::flag("STRIX_DS41_REPLICA_MAPPED_HIDDEN",
            o.compact_span && o.prompt_rows >= 8192U);
        if ((load_drafter && ddev != target_device) || (force_mapped && (load_drafter || o.stream_hashes)))
            STRIX_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hidden_map.p), std::size_t{o.step_capacity()} * 3U * shape.hidden * sizeof(float),
                                           cudaHostAllocPortable | cudaHostAllocMapped));
        const auto engine_pinned = [&] {
            return p.pinned_bytes() + (hidden_map.p ? std::size_t{o.step_capacity()} * 3U * shape.hidden * sizeof(float) : 0U);
        };
        if (!hidden_map.p && (load_drafter || o.stream_hashes)) hidden_dev.resize(std::size_t{o.step_capacity()} * 3U * shape.hidden);
        float* const hidden_cap = hidden_map.p ? hidden_map.p : hidden_dev.get();  // the speculative phases' capture
        if (o.stream_hashes) hidden_raw.resize(std::size_t{8} * 3U * 4U * shape.hidden);
        struct DecodeGraphReset {
            CudaPrefill& p;
            ~DecodeGraphReset() { p.clear_decode_graphs(); }
        };
        p.reserve_decode_buffers(false);  // all steps use the complete target, never a sections_cut
        if (meter) {  // hidden rows, decode ABI / boundary buffers, router counters, Engram rows
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            meter->stage("workspaces");
        }

        const std::uint32_t L = layers_arg, E = shape.experts;
        if (E != seed_units.front()) throw std::invalid_argument("tier profile / expert geometry mismatch");
        // Session captures allocate lazily, after expert placement. Reserve both copies on each
        // side of the transfer without charging them as live allocations in the meter.
        namespace sc = strix::ds41::session;
        const bool session_supported = serving && layers_arg == 40 && session_config.max_parked > 0;
        const std::uint64_t capture_bound = session_supported ? p.capture_bound() : 0;
        const std::uint64_t session_bound = session_supported ? capture_bound + 3*128*528 + 2*1024*1024 : 0;
        const std::uint64_t session_reserve = session_supported ? 8*session_bound + 16*1024*1024 : 0;
        const std::uint64_t capture_pair = session_supported ? 2 * attn::ExportCapture::reservation_bytes(capture_bound) : 0;
        const auto session_ceiling = session_config.ram == UINT64_MAX ? 8 * sc::GiB : session_config.ram;
        const std::uint64_t capture_reserve = session_config.enabled && session_bound + session_reserve <= session_ceiling
            ? capture_pair : 0;
        struct SessionResources : sc::Resources {
            using sc::Resources::Resources;
            std::unique_ptr<attn::ExportCapture> capture[2];
            unsigned capture_slot = 0;
            std::string model_sha, seed_sha;
            [[nodiscard]] std::uint64_t pinned_bytes() const {
                std::uint64_t bytes = 0;
                for (const auto& c : capture) if (c) bytes += c->pinned_bytes();
                return bytes;
            }
        };
        std::unique_ptr<SessionResources> session_resources;
        std::optional<TierPackPlan> pack_plan;
        if (pairs && !stream_pairs) {
            pack_plan.emplace(*o.routed_overlay, shape, L);
            shape.format = pack_plan->groups.front().format;
        }
        // Keep the resident launcher when all banks fit the explicit or automatic
        // allowance. A total cap must also leave room for fixed commitments.
        if (pack_plan) {
            std::size_t free_b = 0, total_b = 0;
            STRIX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            namespace rtx = strix::ds41::rtx;
            const auto reserve = capture_reserve + (arena_auto ? rtx::budget_bytes(arena_headroom_gib) + (256ULL << 20) : (3ULL << 29));
            std::uint64_t room = free_b > reserve ? free_b - reserve : 0U;
            if (!arena_auto) room = std::min<std::uint64_t>(room, rtx::budget_bytes(arena_gib));
            if (caps.device_capped()) {
                auto fixed = rtx::budget_bytes(caps.vram_margin_gib) + (256ULL << 20);
                for (const auto& stage : meter->stages()) fixed += stage.second;
                const auto cap = rtx::budget_bytes(caps.vram_total_gib);
                room = std::min<std::uint64_t>(room, cap > fixed ? cap - fixed : 0U);
            }
            if (!o.prompt_rows && pack_plan->mean_bytes * L * E + rot_lut_workspace_bytes(max_rows, shape) <= room) {
                pack_plan.reset();
                shape.format = RoutedFormat::gguf_iq2_q2k;
            }
        }
        const bool direct_pairs = pairs && !pack_plan;
        // every routed expert resident outside tierstream (the pair pack or the K2 bank): no arena, spares or plan
        const bool resident_routes = direct_pairs || k2_on;
        std::uint32_t landings = 0;
        const auto arenas = pack_plan ? static_cast<unsigned>(pack_plan->groups.size()) : 1U;
        const auto unit_bytes = pack_plan ? pack_plan->mean_bytes : shape.expert_bytes();
        // --arena-gib = the experts kept on the device; the free-slot target comes on top of it
        std::uint32_t slots = static_cast<std::uint32_t>(arena_gib * 1073741824.0 / static_cast<double>(unit_bytes)) + spares;
        const std::uint32_t spare_reserve = resident_routes ? 0U : std::max(spares, pressure_spares);
        if (resident_routes) slots = L * E;
        else if (pack_plan) slots = std::min(slots, L * E + spare_reserve);
        if (!arena_auto && slots <= spare_reserve)
            throw std::runtime_error("fixed arena: no resident slots after spare reserve");
        const std::uint64_t headroom_bytes = static_cast<std::uint64_t>(arena_headroom_gib * 1073741824.0);
        const std::uint64_t graph_reserve = 256ULL << 20U;
        const std::uint64_t bank_reserve = resident_routes ? 0 : TierSite::bank_slots(max_rows, shape.top_k) * (pack_plan ? pack_plan->bank_bytes : unit_bytes);
        // Predictor runs concurrently. Route scratch already landed in the step owner.
        const auto act_rows = ::strix::cuda::core::mxfp4_act_rows(o.prompt_rows,
            layer_span_prefill && spare_reserve >= 4);
        const auto pair_rows = std::max(max_rows, o.prompt_rows);
        const std::uint64_t site_reserve = resident_routes ? 0 : 4ULL * (L * 64U + arenas * (max_rows * E + 64U)) +
            (layer_span_prefill && spare_reserve >= 4 ? 4ULL * 512 * (E + 2 * shape.top_k) : 0ULL) +
            (ooo_subset ? 2ULL * unit_bytes : 0ULL) +
            (native ? 4ULL * (std::uint64_t{std::max(max_rows, act_rows)} * shape.top_k * shape.inter + (o.prompt_rows ? E : 0U)) : 0ULL) +
            (native && native_fast && o.prompt_rows ? static_cast<std::uint64_t>(::strix::cuda::core::mxfp4_prompt_bytes(o.prompt_rows, shape.hidden, std::size_t{act_rows} * shape.top_k, shape.inter)) : 0ULL) +
            (pack_plan ? 4ULL * (L * E + arenas * (pair_rows * shape.top_k + E)) +
                         arenas * rot_lut_workspace_bytes(pair_rows, shape) : 0ULL);
        // Fixed expert budgets also need the per-arena wide pair scratch.
        const auto fixed_site_reserve = native || o.prompt_rows > max_rows ? site_reserve : 0ULL;
        std::uint64_t fixed_bytes = 0, free_at_arena = 0;
        if (arena_auto && !resident_routes) {
            std::size_t free_b = 0, total_b = 0;
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            STRIX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            free_at_arena = free_b;
            fixed_bytes = total_b - free_b;
            const auto reserve = headroom_bytes + graph_reserve + bank_reserve + site_reserve + capture_reserve;
            if (free_b <= reserve) throw std::runtime_error("auto arena: no memory after fixed reserves and headroom");
            const auto available_slots = (free_b - reserve) / unit_bytes;
            slots = static_cast<std::uint32_t>(std::min<std::uint64_t>(available_slots, std::uint64_t{L} * E + spare_reserve));
            if (slots <= spare_reserve) throw std::runtime_error("auto arena: no resident slots after spare reserve");
        }
        const std::uint32_t requested_slots = slots;
        // budgets before any big allocation; the three-tier plan (rtx::tier_plan) sizes the pinned tier, the clean-copy
        // share and the file tier. Budgets that cover every expert give today's numbers (and today's checks).
        strix::ds41::rtx::TierPlan tplan;
        std::optional<strix::ds41::rtx::BudgetPlan> bplan;  // the whole-device plan (budgets measured)
        const auto budget_caps_json = [&]() {
            std::ostringstream c;
            c << "\"vram_total_gib\":" << (caps.device_capped() ? caps.vram_total_gib : 0.0) << ",\"ram_total_gib\":" << (caps.host_capped() ? caps.ram_total_gib : 0.0)
              << ",\"vram_margin_gib\":" << caps.vram_margin_gib << ",\"ram_margin_gib\":" << caps.ram_margin_gib
              << ",\"device_cap_bytes\":" << (caps.device_capped() ? strix::ds41::rtx::budget_bytes(caps.vram_total_gib) : 0U)
              << ",\"host_cap_bytes\":" << (caps.host_capped() ? strix::ds41::rtx::budget_bytes(caps.ram_total_gib) : 0U);
            return c.str();
        };
        if (resident_routes) {
            tplan.resident = stream_pairs ? 0U : slots;
        } else {
            std::size_t free_b = 0, total_b = 0;
            STRIX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const double have_host = host_available_gib();
            strix::ds41::rtx::TierPlanIn tin;
            tin.keys = std::uint64_t{L} * E;
            tin.unit_bytes = unit_bytes;
            tin.residents = slots - spare_reserve;
            tin.host_spares = host_spares;
            tin.ram_gib = ram_expert_gib;
            tin.inclusive_gib = ram_inclusive_gib;
            tin.host_avail_gib = have_host;
            tin.host_margin_gib = host_margin_gib;
            tin.engine_pinned_gib = static_cast<double>(engine_pinned() + (ooo_subset ? 2ULL*unit_bytes : 0ULL)) / 1073741824.0;
            tin.max_pinned_gib = max_pinned_gib;
            tin.file_tier = file_tier && TierSite::can_disk_tier();
            // Reserve demand staging before speculative landings. An explicit
            // staging depth is a hard request and follows normal refusal rules.
            const auto fit_native_stages = [&](std::uint64_t cap) {
                if (!native_file || !tin.file_tier || cap <= tin.host_spares + 1ULL) return;
                const auto room = (cap - tin.host_spares - 1ULL) / arenas;
                if (!staging_given && room && disk_staging > room)
                    disk_staging = static_cast<std::uint32_t>(room);
                if (room < disk_staging + landings)
                    landings = room > disk_staging ? static_cast<std::uint32_t>(room - disk_staging) : 0U;
            };
            tin.extra_gib = static_cast<double>(16ULL * shape.down_expert_bytes() + capture_reserve) / 1073741824.0;
            fit_native_stages(strix::ds41::rtx::tier_plan(tin).cap_units);
            // Both planners charge a landing as one extra host stride per arena.
            // Leave room for demand staging, spares and at least one pinned home.
#ifdef SS_DG_LANDING
            if (tin.file_tier && disk_prefetch && disk_queue > 1) {
                const auto cap = strix::ds41::rtx::tier_plan(tin).cap_units;
                const auto fixed = std::uint64_t{tin.host_spares} + disk_staging * arenas + 1U;
                if (cap > fixed) landings = static_cast<std::uint32_t>(std::min<std::uint64_t>(disk_landings, (cap - fixed) / arenas));
            }
#endif
            const auto host_stages = disk_staging + landings;
            // Equal staging depth per arena, independent of the number of layers in each.
            const auto staging_extra = pack_plan && pack_plan->bank_bytes > arenas * unit_bytes ?
                host_stages * (pack_plan->bank_bytes - arenas * unit_bytes) : 0ULL;
            // Reserve the default four 64 MiB staging slots before sizing warm homes.
            // TierStream shrinks the ring to its actual remaining pinned headroom.
            tin.staging = host_stages * arenas;
            const auto base_extra = 16ULL * shape.down_expert_bytes() + capture_reserve + staging_extra;
            auto host_extra = base_extra;
            if (native && tin.file_tier && !baseline_arena) {
                tin.extra_gib = static_cast<double>(base_extra + (256ULL << 20)) / 1073741824.0;
                if (!strix::ds41::rtx::tier_plan(tin).refuse) host_extra += 256ULL << 20;
            }
            tin.extra_gib = static_cast<double>(host_extra) / 1073741824.0;
            if (meter) {  // tierstream's planner: the caps minus the measured fixed parts size the arena and the pinned tier
                namespace rtx = strix::ds41::rtx;
                rtx::BudgetPlanIn bi;
                bi.caps = caps;
                bi.device_fixed = meter->stages();  // context, trunk, drafter, workspaces (measured)
                const auto hm = replica_budget::host_mem();
                bi.host_pageable = {{"process_commit", hm.commit == replica_budget::kNone ? 0U : hm.commit}};
                bi.host_pinned = {{"engine_pinned", static_cast<std::uint64_t>(engine_pinned())}};
                bi.units = tin.keys;
                bi.unit_bytes = tin.unit_bytes;
                bi.request_slots = slots;
                bi.spare_slots = spare_reserve;
                bi.min_residents = max_rows * shape.top_k;
                bi.arena_extra_bytes = bank_reserve + site_reserve + graph_reserve + capture_reserve;
                bi.host_request_blocks = rtx::tier_plan(tin).cap_units;  // today's RAM ceiling: a cap only lowers it
                bi.host_spares = host_spares;
                bi.staging = tin.staging;
                bi.host_extra_bytes = host_extra;
                bi.file_tier = tin.file_tier;
                bi.inclusive_bytes = tin.inclusive_gib < 0.0 ? SS_BUDGET_AUTO : rtx::budget_bytes(tin.inclusive_gib);
                bi.inclusive_auto_cap_bytes = rtx::budget_bytes(tin.inclusive_auto_cap_gib);
                bplan = rtx::budget_plan(bi);
                if (bplan->refused() && host_extra != base_extra) {
                    // Optional staging must not exclude a legal serial load.
                    tin.extra_gib = static_cast<double>(base_extra) / 1073741824.0;
                    bi.host_extra_bytes = base_extra;
                    bi.host_request_blocks = rtx::tier_plan(tin).cap_units;
                    bplan = rtx::budget_plan(bi);
                }
                if (bplan->refused() && native_file && caps.host_capped()) {
                    fit_native_stages(bplan->out.host_cap_units);
                    tin.staging = (disk_staging + landings) * arenas;
                    if (bi.staging != tin.staging) {
                        bi.staging = tin.staging;
                        bplan = rtx::budget_plan(bi);
                    }
                }
                emit("{\"event\":\"budget\",\"stage\":\"plan\"," + budget_caps_json() + ",\"plan\":{" + bplan->json() + "}}");
                if (bplan->refused()) throw std::runtime_error(bplan->refusal());
                if (caps.device_capped()) slots = static_cast<std::uint32_t>(bplan->out.arena_slots);
                tin = rtx::apply_budget(tin, *bplan);
            }
            const double need_dev = arena_auto ? double(std::uint64_t{slots} * unit_bytes + bank_reserve +
                site_reserve + graph_reserve + headroom_bytes + capture_reserve) / 1073741824.0 :
                double(std::uint64_t{slots} * unit_bytes + bank_reserve + fixed_site_reserve + capture_reserve) / 1073741824.0 + 1.5;
            const double have_dev = static_cast<double>(free_b) / 1073741824.0;
            tplan = strix::ds41::rtx::tier_plan(tin);
            if (bplan) strix::ds41::rtx::check_budget_parity(tplan, *bplan);
            // Partition only the admitted blocks, after both planners agree on capacity.
            if (bounded_share) strix::ds41::rtx::reserve_native_backings(tplan, tin);
            // host blocks + the two load bounce buffers + the engine's own pinned buffers (Engram rows, staging)
            const double need_host = tplan.need_host_gib, pinned_peak = tplan.pinned_peak_gib;
            std::ostringstream os;
            os << "{\"event\":\"budget\",\"engine_pinned_gib\":" << static_cast<double>(engine_pinned()) / 1073741824.0 << ",\"pinned_peak_gib\":" << pinned_peak << ",\"max_pinned_gib\":" << max_pinned_gib << ",\"device_free_gib\":" << have_dev << ",\"device_need_gib\":" << need_dev << ",\"host_avail_gib\":" << have_host
               << ",\"host_need_gib\":" << need_host << ",\"session_capture_reserve_bytes\":" << capture_reserve << "}";
            emit(os.str());
            std::ostringstream ts;  // the plan: GiB and experts per tier (also for 'auto')
            const bool file_backed = native && tplan.three_tier && clean_evict && tplan.inclusive && !ooo_subset;
            if (file_backed && !residency_seed.empty())
                std::fprintf(stderr, "tier: file-backed eviction can retain pinned copies during residency seeding\n");
            ts << "{\"event\":\"tier_plan\",\"file_backed\":" << (file_backed ? "true" : "false") << ",\"vram_gib\":" << tplan.vram_gib << ",\"vram_experts\":" << tplan.resident << ",\"ram_gib\":" << tplan.ram_gib
               << ",\"ram_experts\":" << tplan.pinned << ",\"ram_auto\":" << (tplan.ram_auto ? "true" : "false") << ",\"file_gib\":" << tplan.file_gib
               << ",\"file_experts\":" << tplan.disk << ",\"file_tier\":" << (tplan.three_tier ? "true" : "false") << ",\"file_tier_allowed\":" << (tin.file_tier ? "true" : "false")
               << ",\"spare_blocks\":" << tplan.spare_blocks << ",\"inclusive_experts\":" << tplan.inclusive << ",\"inclusive_gib\":" << tplan.inclusive_gib
               << ",\"suffix_truncate\":" << (native && tplan.three_tier && suffix_truncate && !baseline_arena ? "true" : "false")
               << ",\"staging\":" << tplan.staging << ",\"disk_landings\":" << (tplan.three_tier ? landings : 0U) << ",\"ram_room_gib\":" << tplan.room_gib << ",\"disk_prefetch\":" << (disk_prefetch ? "true" : "false")
               << ",\"weight_dirs\":" << rs::json_str(o.weight_read.weight_dirs) << "}";
            emit(ts.str());
            if (file_tier && !TierSite::can_disk_tier()) std::fprintf(stderr, "file tier: the linked tierstream has no SS_DG_DISK_TIER; refusing as before\n");
            if (tplan.refuse) throw std::runtime_error(tplan.refuse);
            if (!arena_auto && have_dev < need_dev) throw std::runtime_error("not enough device memory for the arena");
            if (have_host < need_host) throw std::runtime_error("not enough available host memory for the pinned tier");
            if (pinned_peak > max_pinned_gib) throw std::runtime_error("the pinned peak exceeds --max-pinned-gib");
        }
        // Separate uncapped accounting from the sampled, capped budget. The
        // library bills its live arena, table and controls and releases them on close.
        ss_budget_ledger* ledger = nullptr;
        strix::ds41::rtx::budget_check(ss_budget_ledger_create(0, 0, &ledger));
        tier_ledger.reset(ledger);
        bool tier_test_hooks = false;
        const std::uint64_t commit_before_tiers = meter ? replica_budget::host_mem().commit : 0U;
        {
            TierSiteOptions to;
            to.ledger = tier_ledger.get();
            to.model = model;
            if (k2) {  // the K2 bank owns every site: routes, trellis experts, shared expert and combine
                to.routed_storage = TierSiteOptions::RoutedStorage::external;
                to.external_site = [bank = k2.get()](const CudaMoeSite& s) { bank->enqueue(s); };
                to.external_identity = k2->identity();
                to.external_bytes = k2->device_bytes() + k2->workspace_bytes();
            }
            if (direct_pairs) {
                to.routed_storage = TierSiteOptions::RoutedStorage::resident_pairs;
                to.routed_overlay = o.routed_overlay;
                to.stream_selected = stream_pairs;
            }
            to.weight_read = o.weight_read;
            to.source = admitted;
            to.verify_hash = o.weight_read.weight_verify == "always";
            to.layers = L;
            to.slots = slots;
            to.spare_slots = spare_reserve;                       // slots - spare_slots experts start resident
            to.spare_target = spares;                            // kept free: exactly --spares
            to.host_spares = static_cast<std::uint32_t>(tplan.spare_blocks);  // --host-spares + the inclusive share
            to.inclusive_units = static_cast<std::uint32_t>(tplan.inclusive);
            if (tplan.three_tier) to.pinned_units = static_cast<std::uint32_t>(tplan.pinned);
            if (shadow_lookahead && (!native || !disk_prefetch || !predict || !hits_first || !tplan.three_tier || !landings)) {
                if (shadow_lookahead_explicit)
                    throw std::invalid_argument("--shadow-lookahead requires native three-tier hits-first, disk prefetch, landings and --predict K > 0");
                shadow_lookahead = false;
            }
            to.shadow_lookahead = shadow_lookahead;
            to.disk_prefetch = disk_prefetch;
            to.disk_staging = disk_staging;
            to.disk_landings = tplan.three_tier ? landings : 0U;
            to.disk_queue = disk_queue;
            to.hits_first = hits_first;
            to.ooo_subset = ooo_subset;
            to.marginal_shadow = (census || incremental_stop) && native && !baseline_arena;
            to.diag = !timeline_out.empty() || census || ((common_http || user_slots > 1) && timing);
            to.disk_queue_adapt = disk_queue_adapt;
            to.bank_keep = bank_keep;
            to.clean_evict = clean_evict;
            to.revert_unused = revert_unused;
            if (!routes.empty()) to.seed = strix::tier::seed_from_routes(routes, seqmod, L, E);
            if (!residency_save.empty()) to.seed_heat.resize(L * E);
            bool skew_aware = false;
            if (!residency_seed.empty()) {  // the last session's residency first (validated), then the routes' order
                std::vector<std::uint32_t> keys;
                try { keys = strix::tier::read_seed(residency_seed, seed_units, target_sha256,
                                                   residency_save.empty() ? nullptr : &to.seed_heat); }
                catch (const std::exception& e) {
                    if (!residency_auto) usage(e.what());
                    std::fprintf(stderr, "residency: %s; using routes order\n", e.what());
                }
                const auto seeded_residency = keys.size();
                skew_aware = seeded_residency != 0;
                keys.insert(keys.end(), to.seed.begin(), to.seed.end());
                to.seed = std::move(keys);
                if (seeded_residency) emit("{\"event\":\"residency_seed\",\"keys\":" + std::to_string(seeded_residency) + "}");
            }
            to.fixed = fixed_keys;
            if (native && tplan.three_tier && !baseline_arena)
                to.seed = strix::ds41::native_tier_order(to.seed, E, slots - spare_reserve, to.pinned_units, fixed_keys, skew_aware);
            else if (!fixed_keys.empty())
                to.seed = strix::tier::order(to.seed, seed_units, {}, slots - spare_reserve, 0, fixed_keys);
            to.split = E / 2U;
            to.native_mxfp4_fast = native_fast;
            to.packed_decode = common_http || user_slots > 1;
            // This replica routes prompts through the external site. The
            // driver's internal file slots are deliberately disabled.
            to.prompt_probe = layer_span_prefill;
            if (layer_span_prefill) to.layer_span = strix::exec::SpanPolicy::native_file();
            to.prompt_rows = native || pack_plan || k2 ? o.prompt_rows : 0U;
            to.max_rows = max_rows;  // verify windows: banks and dg_max_ids of R rows (R x top_k <= 64)
            to.max_predict = std::max(predict, 8U);
            to.moe_v1b3 = moe_v1b3;
            to.flush_ready = flush_ready;
            to.prefetch_per_layer = pf_layer;
            to.prefetch_per_token = pf_token;
            to.wb_defer = wb_defer;
            to.ce_pacing = ce_pacing;
            to.wb_stream = wb_stream;
            {
                strix::tier::TierPolicy resolved_policy = ds41_policy;
                resolved_policy.evict = strix::tier::parse_evict(evict);
                resolved_policy.landings_per_lookahead = disk_landings;
                resolved_policy.bank_keep = bank_keep;
                resolved_policy.clean_copies = to.inclusive_units;
                resolved_policy.disk_queue =
                    disk_queue == strix::ds41::cuda::kDiskQueueAuto ? std::nullopt : std::optional<unsigned>(disk_queue);
                resolved_policy.wb_defer = wb_defer;
                resolved_policy.wb_stream = wb_stream;
                resolved_policy.winpf.enable = winpf_on;
                resolved_policy.winpf.prior = winpf_prior_file.empty() ? "none" : winpf_prior_file;
                resolved_policy.winpf.prior_layers = winpf_knobs.prior_layers;
                resolved_policy.winpf.prior_pmin = winpf_knobs.prior_pmin;
                to.policy = std::move(resolved_policy);
            }
            if (!winpf_prior_file.empty()) {
                std::ifstream pf(winpf_prior_file, std::ios::binary);
                if (!pf) usage("cannot read --winpf-prior");
                to.prior.assign(std::istreambuf_iterator<char>(pf), std::istreambuf_iterator<char>());
            }
            to.test_hooks = test_hooks_arg;
            for (const auto& ph : phases)
                to.test_hooks = to.test_hooks || ph.rfind("pressure", 0) == 0 || ph.rfind("smokep", 0) == 0 || ph.rfind("wsmokep", 0) == 0 ||
                                ph.rfind("wforcep", 0) == 0;
            tier_test_hooks = to.test_hooks;
            std::size_t free_b = 0, total_b = 0;
            STRIX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const auto reserve = capture_reserve + (arena_auto ? headroom_bytes + graph_reserve + site_reserve : fixed_site_reserve + (std::uint64_t{3} << 29));
            if (free_b <= reserve) throw std::runtime_error("no memory after arena reserves");
            to.device_bytes = static_cast<std::uint64_t>(free_b) - reserve;
            to.host_bytes = static_cast<std::uint64_t>(max_pinned_gib * 1073741824.0) - engine_pinned() - capture_reserve;
            if (native && tplan.three_tier) {
                // A RAM cap can be tighter than --max-pinned-gib. Do not let
                // optional load buffers grow beyond the admitted plan.
                // Account for W-A dedicated hint-reader bounce buffers while still bounded by --max-pinned-gib.
                const auto planned = static_cast<std::uint64_t>(tplan.pinned_peak_gib * 1073741824.0) + (std::uint64_t{512} << 20);
                to.host_bytes = std::min<std::uint64_t>(to.host_bytes, planned - engine_pinned() - capture_reserve);
            }
            if (direct_pairs) {
                namespace dsel = strix::ds41::rtx;
                if (!arena_auto) to.device_bytes = std::min<std::uint64_t>(to.device_bytes, dsel::budget_bytes(arena_gib));
                if (caps.device_capped()) {
                    auto fixed = dsel::budget_bytes(caps.vram_margin_gib) + graph_reserve;
                    for (const auto& stage : meter->stages()) fixed += stage.second;
                    const auto cap = dsel::budget_bytes(caps.vram_total_gib);
                    if (cap <= fixed) throw std::runtime_error("no room for routed pack after fixed device commitments");
                    to.device_bytes = std::min<std::uint64_t>(to.device_bytes, cap - fixed);
                }
            }
            if (pack_plan) {
                to.routed_overlay = o.routed_overlay;
                tier = std::make_unique<TierSite>(shape, to, *pack_plan);
            } else if (native) tier = std::make_unique<TierSite>(descriptor.get(), shape, to);
            else tier = resident_routes ? std::make_unique<TierSite>(shape, to) : std::make_unique<TierSite>(*reader, to);
            if (pairs || native) emit("{\"event\":\"routed_pack\",\"trusted\":" + std::string(trusted_slim ? "true" : "false") + ",\"qualified\":false,\"identity\":" +
                            rs::json_str(tier->routed_identity()) + ",\"bytes\":" + std::to_string(tier->device_bytes()) + "}");
        }
        DecodeGraphReset graph_destinations{p};
        reader.reset();  // no buffered handle on the model file while decoding (Engram reads share the disk)
        // budgets: the arena's measured bytes, then every later sample against the caps (tierstream ss_budget_ledger:
        // ss_budget_ledger_observe / _within_caps; the ledger charges nothing here, it keeps the measured peaks)
        std::unique_ptr<ss_budget_ledger, void (*)(ss_budget_ledger*)> budget_ledger(nullptr, ss_budget_ledger_free);
        if (meter) {
            ss_budget_ledger* l = nullptr;
            if (ss_budget_ledger_create(caps.device_capped() ? strix::ds41::rtx::budget_bytes(caps.vram_total_gib) : 0U,
                                        caps.host_capped() ? strix::ds41::rtx::budget_bytes(caps.ram_total_gib) : 0U, &l) != SS_OK)
                throw std::runtime_error(std::string("budget: ") + ss_last_error());
            budget_ledger.reset(l);
        }
        ss_budget_stats charges{};
        charges.struct_size = sizeof(charges);
        strix::ds41::rtx::budget_check(ss_budget_ledger_stats(tier_ledger.get(), &charges));
        const auto library = resident_routes ? tier->device_bytes() : charges.kind[SS_BUDGET_DEVICE].current;
        const auto inv = p.step_inventory();
        const auto hidden_bytes = (hidden_dev.size() + hidden_raw.size()) * sizeof(float);
        const auto draft_bytes = drafter ? drafter->device_bytes() : 0U;
        const auto persistent = pack_plan ? tier->device_bytes() - bank_reserve :
            resident_routes ? tier->device_bytes() : std::uint64_t{slots} * unit_bytes;
        if (library < tier->device_bytes() || tier->device_bytes() != persistent + bank_reserve ||
            tier->predictor_bytes() != site_reserve)
            throw std::runtime_error("replica device inventory differs from the admitted arena or predictor");
        const auto vision_bytes = vision ? vision->encoder.device_bytes() : 0U;
        const auto target_bytes = inv.total() + hidden_bytes + vision_bytes + library + tier->predictor_bytes() +
            (ddev == target_device ? draft_bytes : 0U);
        std::ostringstream inventory;
        inventory << "{\"weights\":" << inv.weights << ",\"layer_scratch\":" << inv.core
                  << ",\"attention\":" << inv.attention << ",\"driver\":" << inv.driver
                  << ",\"sweep\":" << inv.sweep << ",\"batch\":" << inv.batch << ",\"provider\":" << inv.experts
                  << ",\"vision_weights\":" << vision_bytes << ",\"hidden\":" << hidden_bytes << ",\"predictor\":" << tier->predictor_bytes()
                  << ",\"resident\":" << persistent - spare_reserve * unit_bytes
                  << ",\"spares\":" << spare_reserve * unit_bytes
                  << ",\"banks_and_guard\":" << bank_reserve << ",\"tier_controls\":" << library - tier->device_bytes()
                  << ",\"drafter\":" << draft_bytes << ",\"draft_device\":" << ddev
                  << ",\"target_device\":" << target_device << ",\"target_total\":" << target_bytes << "}";
        bool pinned_in_commit = true;
        std::string budget_load_detail;    // the load event's breakdown (declared + measured)
        if (meter) {
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            meter->stage("arena");
            const auto hm = replica_budget::host_mem();
            const std::uint64_t tier_pinned = tier->host_bytes();
            const std::uint64_t seen = hm.commit != replica_budget::kNone && hm.commit > commit_before_tiers ? hm.commit - commit_before_tiers : 0U;
            pinned_in_commit = static_cast<double>(seen) >= 0.9 * static_cast<double>(tier_pinned);
            std::ostringstream os;
            os << ",\"measured_device\":{";
            for (std::size_t i = 0; i < meter->stages().size(); ++i)
                os << (i ? "," : "") << rs::json_str(meter->stages()[i].first) << ":" << meter->stages()[i].second;
            os << "},\"declared_device\":{\"dense\":" << (inv.weights + inv.core) << ",\"attention_state\":" << inv.attention << ",\"prefill_buffers\":" << (inv.driver + inv.sweep)
               << ",\"batch\":" << inv.batch << ",\"drafter\":" << (drafter ? drafter->device_bytes() : 0U)
               << ",\"arena_library\":" << tier->device_bytes() << ",\"arena_slots\":" << persistent
               << ",\"bank_reserve\":" << bank_reserve << ",\"site_reserve\":" << site_reserve << ",\"graph_reserve\":" << graph_reserve << "}"
               << ",\"max_positions\":" << o.max_positions << ",\"draft_device\":" << ddev << ",\"target_device\":" << target_device
               << ",\"measured_host\":{\"commit_before_tiers\":" << commit_before_tiers << ",\"commit_after_tiers\":" << (hm.commit == replica_budget::kNone ? 0U : hm.commit)
               << "},\"declared_host\":{\"pinned_tiers\":" << tier_pinned << ",\"engine_pinned\":" << engine_pinned() << "}"
               << ",\"tiers\":{\"arena_slots\":" << slots << ",\"requested_slots\":" << requested_slots << ",\"vram_experts\":" << tplan.resident
               << ",\"pinned_experts\":" << tplan.pinned << ",\"pinned_blocks\":" << (tplan.pinned + tplan.spare_blocks + tplan.staging)
               << ",\"spare_blocks\":" << tplan.spare_blocks << ",\"staging\":" << tplan.staging << ",\"file_experts\":" << tplan.disk
               << ",\"inclusive_experts\":" << tplan.inclusive << "}";
            if (bplan) os << ",\"plan\":{" << bplan->json() << "}";
            budget_load_detail = os.str();
        }
        // one sample against the caps; the 'budget' event (stage load / warmup / request / run). false: a peak above a cap
        const auto budget_point = [&](const std::string& stage, const std::string& name) -> bool {
            if (!meter) return true;
            constexpr auto none = replica_budget::kNone;
            const auto pt = meter->sample();
            const auto unseen_pinned = pinned_in_commit ? 0ULL :
                tier->host_bytes() + engine_pinned() + (session_resources ? session_resources->pinned_bytes() : 0ULL);
            const std::uint64_t host_now = pt.host_commit == none ? none : pt.host_commit + unseen_pinned;
            const std::uint64_t host_peak = pt.host_peak == none ? none : pt.host_peak + unseen_pinned;
            static_assert(replica_budget::kNone == SS_BUDGET_NO_SAMPLE, "no sample = UINT64_MAX on both sides");
            strix::ds41::rtx::budget_check(ss_budget_ledger_observe(budget_ledger.get(), stage.c_str(), pt.charged, host_peak));
            const auto sp = meter->sampler_peak();
            if (sp != none) strix::ds41::rtx::budget_check(ss_budget_ledger_observe(budget_ledger.get(), "nvml-sampler", sp, none));
            const bool ok = ss_budget_ledger_within_caps(budget_ledger.get()) != 0;
            ss_budget_stats bs{};
            bs.struct_size = static_cast<std::uint32_t>(sizeof bs);
            strix::ds41::rtx::budget_check(ss_budget_ledger_stats(budget_ledger.get(), &bs));
            const std::uint64_t dcap = bs.kind[SS_BUDGET_DEVICE].cap, hcap = bs.kind[SS_BUDGET_PINNED].cap;
            const auto opt = [&](std::uint64_t v) { return v == none ? std::string("null") : std::to_string(v); };
            const auto gib = [](std::uint64_t v) { return static_cast<double>(v) / 1073741824.0; };
            std::ostringstream os;
            os << "{\"event\":\"budget\",\"stage\":" << rs::json_str(stage);
            if (!name.empty()) os << ",\"name\":" << rs::json_str(name);
            os << "," << budget_caps_json() << ",\"device_baseline\":\"" << meter->baseline() << "\",\"device_before_bytes\":" << meter->before()
               << ",\"device_total_bytes\":" << pt.device_total << ",\"device_used_bytes\":" << pt.device_used << ",\"device_charged_bytes\":" << pt.charged
               << ",\"device_charged_gib\":" << gib(pt.charged) << ",\"nvml_used_bytes\":" << opt(pt.nvml_used) << ",\"nvml_process_bytes\":" << opt(pt.nvml_process)
               << ",\"host_commit_bytes\":" << opt(host_now) << ",\"host_commit_gib\":" << (host_now == none ? 0.0 : gib(host_now))
               << ",\"pinned_in_commit\":" << (pinned_in_commit ? "true" : "false") << ",\"unseen_pinned_bytes\":" << unseen_pinned
               << ",\"device_peak_bytes\":" << bs.measured_device_peak << ",\"device_peak_gib\":" << gib(bs.measured_device_peak)
               << ",\"device_peak_at\":" << rs::json_str(bs.measured_device_peak_at) << ",\"host_peak_bytes\":" << bs.measured_host_peak
               << ",\"host_peak_gib\":" << gib(bs.measured_host_peak) << ",\"host_peak_at\":" << rs::json_str(bs.measured_host_peak_at)
               << ",\"sampler_ms\":" << meter->sample_ms() << ",\"sampler_samples\":" << meter->sampler_samples() << ",\"sampler_peak_bytes\":" << opt(sp)
               << ",\"sampler_process_peak_bytes\":" << opt(meter->sampler_process_peak()) << ",\"device_over_samples\":" << bs.device_over
               << ",\"host_over_samples\":" << bs.host_over
               << ",\"device_peak_le_cap\":" << (!dcap || (bs.measured_device_peak <= dcap && !bs.device_over) ? "true" : "false")
               << ",\"host_peak_le_cap\":" << (!hcap || (bs.measured_host_peak <= hcap && !bs.host_over) ? "true" : "false")
               << ",\"peak_le_cap\":" << (ok ? "true" : "false");
            if (stage == "load") os << budget_load_detail;
            os << "}";
            emit(os.str());
            if (!ok) std::fprintf(stderr, "budget: a measured peak exceeds a total cap at %s (device peak %.2f GiB at %s, host peak %.2f GiB at %s)\n", stage.c_str(),
                                  gib(bs.measured_device_peak), bs.measured_device_peak_at, gib(bs.measured_host_peak), bs.measured_host_peak_at);
            return ok;
        };
        // wider prompt passes for the K2 bank: admitted now, against what every other load-time owner left free
        if (k2 && o.prompt_rows > max_rows && (k2_prompt_pass_auto || k2_prompt_pass_rows)) {
            const std::uint32_t want = k2_prompt_pass_auto ? o.prompt_rows : std::min(k2_prompt_pass_rows, o.prompt_rows);
            std::uint64_t cap = 0;
            if (caps.device_capped()) {
                auto fixed = strix::ds41::rtx::budget_bytes(caps.vram_margin_gib) + (256ULL << 20);
                if (meter)
                    for (const auto& stage : meter->stages()) fixed += stage.second;
                const auto total_cap = strix::ds41::rtx::budget_bytes(caps.vram_total_gib);
                cap = total_cap > fixed ? total_cap - fixed : 1U;  // 1 byte: nothing wider fits
            }
            (void)k2->admit_prompt_passes(want, static_cast<std::size_t>(headroom_bytes + graph_reserve + capture_reserve),
                                          static_cast<std::size_t>(cap));
            emit(k2->describe());
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
        {
            std::ostringstream os;
            os << "{\"event\":\"loaded\",\"trusted\":" << (trusted_slim ? "true" : "false") << ",\"cache\":\"" << cache_kind << "\",\"describe\":" << p.describe() << ",\"live_device_bytes\":" << inventory.str()
               << ",\"l2_persist_bytes\":" << strix::cuda::core::l2::reservation()
               << ",\"wide_prefill_rows\":" << o.prompt_rows << ",\"arena_slots\":" << slots << ",\"device_experts\":" << tier->device_experts()
               << ",\"arena_auto\":" << (arena_auto ? "true" : "false")
               << ",\"arena_requested_slots\":" << requested_slots << ",\"arena_effective_slots\":" << (stream_pairs ? 0U : pairs || k2_on ? slots : tier->device_bytes() / shape.expert_bytes())
               << ",\"arena_fixed_bytes\":" << fixed_bytes << ",\"arena_free_bytes\":" << free_at_arena
               << ",\"arena_headroom_bytes\":" << (arena_auto ? headroom_bytes : (std::uint64_t{3} << 29))
               << ",\"arena_graph_reserve_bytes\":" << (arena_auto ? graph_reserve : 0U)
               << ",\"arena_site_reserve_bytes\":" << (arena_auto ? site_reserve : fixed_site_reserve)
               << ",\"arena_bank_reserve_bytes\":" << bank_reserve << ",\"arena_spare_slots\":" << spare_reserve
               << ",\"arena_gb\":" << static_cast<double>(tier->device_bytes()) / 1e9 << ",\"host_gb\":" << static_cast<double>(tier->host_bytes()) / 1e9
               << ",\"spares\":" << spares << ",\"predict\":" << predict << ",\"prefetch_layer\":" << pf_layer << ",\"prefetch_token\":" << pf_token
               << ",\"dense_s\":" << dense_s << ",\"load_s\":" << load_s << "}";
            emit(os.str());
        }
        if (!budget_point("load", "") && caps.capped())  // enforcement: never serve above a cap
            throw std::runtime_error("budget: the measured use at load exceeds a total cap (see the budget event; raise --vram-margin-gib / --ram-margin-gib or the cap)");
        std::uint64_t census_nonrouted = 0, census_embedding_row = 0, census_head = 0, census_draft_nonrouted = 0, census_draft_expert = 0;
        if (census || serving) {
            const auto manifest = strix::build_model_manifest(strix::gguf::read_file(model));
            for (const auto& t : manifest.tensors) {
                if (t.layer && *t.layer >= L) continue;
                if (t.role == strix::TensorRole::embedding) {
                    if (t.dimensions.size() > 1) census_embedding_row += t.byte_size / t.dimensions.back();
                } else if (t.role == strix::TensorRole::output_head) census_head += t.byte_size;
                else if (t.role != strix::TensorRole::moe_expert && t.role != strix::TensorRole::ngram_table && t.role != strix::TensorRole::mtp)
                    census_nonrouted += t.byte_size;
            }
            if (!draft_file.empty()) {
                const auto dm = strix::build_model_manifest(strix::gguf::read_file(draft_file));
                for (const auto& t : dm.tensors) {
                    if (t.name.find("_exps.weight") != std::string::npos) census_draft_expert += t.byte_size / 128;
                    else if (t.name != "token_embd.weight" && t.name != "output.weight") census_draft_nonrouted += t.byte_size;
                }
            }
        }
        // the released drafter (pinned name and byte count): its pinned SHA-256, no 8 GB read per load; others are hashed
        bool census_draft_pinned = false;
        const std::string census_draft_hash = [&]() -> std::string {
            if (!(census || serving) || draft_file.empty()) return {};
            const auto& pin = strix::deepseek41::pinned_file(strix::deepseek41::PinnedFileKind::draft_mxfp4);
            std::error_code ec;
            const std::filesystem::path dp(draft_file);
            if (dp.filename().string() == pin.file_name && std::filesystem::file_size(dp, ec) == pin.bytes && !ec) {
                census_draft_pinned = true;
                return std::string(pin.sha256_hex);
            }
            return census_file_hash(draft_file);
        }();
        const std::string census_binary_hash = (census || serving) ? census_file_hash(argv[0]) : std::string();
        std::uint64_t census_request = 0;
        std::size_t census_used = 0;
        std::vector<ReplicaCensus> census_records;
        std::vector<std::string> census_phases;
        std::string census_phase;
        std::chrono::steady_clock::time_point census_last_t0{};
        const auto census_capture = [&](std::uint32_t pos, std::uint32_t R, const auto& layers, const TierTokenStats& st,
                                        double device_ms, double boundary_ms, double engram_wait_ms) {
            if (!census || !census_request) return std::size_t(-1);
            if (census_used == census_records.size()) throw std::runtime_error("census preallocated capacity exceeded");
            const auto id = census_used++;
            auto& c = census_records[id];
            c = ReplicaCensus{};
            c.request_id = census_request; c.cycle_id = id; c.pos = pos; c.R = R;
            c.cycle_ms = -1;
            c.traffic = st; c.target_device_ms = device_ms; c.boundary_ms = boundary_ms; c.engram_wait_ms = engram_wait_ms;
            c.expert_bytes = shape.expert_bytes();
            c.target_nonrouted_bytes = census_nonrouted + census_embedding_row * R + (L == 40 ? census_head : 0);
            census_cache_payload(c, strix::ds41::attn::released_plan(), L);
            std::copy_n(layers.begin(), std::min<std::size_t>(40, layers.size()), c.layers.begin());
            census_phases[id] = census_phase;
            return id;
        };
        census_summary = [&](const std::string& line) {
            if (!census || (line.find("\"event\":\"summary\"") == std::string::npos &&
                            line.find("\"event\":\"spec_summary\"") == std::string::npos &&
                            line.find("\"event\":\"gate\"") == std::string::npos)) return line;
            const auto at = line.find("\"phase\":\"");
            if (at == std::string::npos) return line;
            const auto begin = at + 9, end = line.find('"', begin);
            const auto phase = line.substr(begin, end - begin);
            const bool gate = line.find("\"event\":\"gate\"") != std::string::npos;
            if (census_used && census_records[census_used - 1].cycle_ms < 0 && census_last_t0 != std::chrono::steady_clock::time_point{})
                census_records[census_used - 1].cycle_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - census_last_t0).count();
            ReplicaCensusTotals totals;
            std::ostringstream out;
            out << line.substr(0, line.size() - 1) << ",\"census_cycles\":[";
            bool first = true;
            for (std::size_t i = 0; i < census_used; ++i) if (census_phases[i] == phase || (gate && census_phases[i] == census_phase)) {
                totals.add(census_records[i]);
                if (!first) out << ',';
                first = false;
                census_records[i].write(out, census_phases[i]);
            }
            out << "],\"census\":";
            totals.write(out);
            out << '}';
            return out.str();
        };
        struct CensusSummaryLifetime {
            std::function<std::string(const std::string&)>& fn;
            ~CensusSummaryLifetime() { fn = {}; }
        } census_summary_lifetime{census_summary};
        std::uint32_t spare_now = spares;  // the spare target the library applies at the next boundary (recorded per step)
        // pressure phases: the spare target and the library's pressure knob (tierstream keeps its timeline always)
        const auto set_pressure = [&](std::uint32_t spare_target, std::uint32_t free, std::uint32_t recent) {
            spare_now = spare_target;
            tier->set_budgets(spare_target, pf_layer, pf_token);
            tier->set_pressure(free, recent);
        };

        CudaStepIo io;
        struct TokenGuard {
            TierSite& site;
            CudaPrefill& driver;
            int exceptions = std::uncaught_exceptions();
            bool ended = false;
            ~TokenGuard() {
                if (ended && std::uncaught_exceptions() == exceptions) return;
                site.abort_token();
                try { driver.wait_io(); } catch (...) {}  // preserve the initiating error
            }
            void end(std::uint32_t rows) {
                site.end_token(rows);
                ended = true;
            }
        };
        io.before_segments = [&](cudaStream_t st) { tier->begin_token(st); };
        io.after_segments = [&](cudaStream_t st) { tier->finish_segments(st); };
        io.moe_site_graphs = true;
        io.after_launch = [&]() { flush_deferred(); };
        if (disk_prefetch && tplan.three_tier && landings)
            io.poll_step = [&]() { tier->poll_landings(); };
        std::vector<float> stream_out;
        std::uint64_t last_stream_fnv = 0;
        const std::size_t row_floats = std::size_t{4} * shape.hidden;
        const auto row_fnv = [&](std::uint32_t r) {
            std::uint64_t h = 1469598103934665603ULL;
            const auto* bytes = reinterpret_cast<const unsigned char*>(stream_out.data() + std::size_t{r} * row_floats);
            for (std::size_t i = 0; i < row_floats * 4U; ++i) h = (h ^ bytes[i]) * 1099511628211ULL;
            return h;
        };
        if (L < 40U) {
            stream_out.resize(std::size_t{max_rows} * row_floats);
            io.stream_out = stream_out.data();
            io.logits = false;
        }
        io.moe_site = [&](const CudaMoeSite& s) { route_site(s, false); };
        std::map<std::uint32_t, std::uint32_t> epoch_of;  // predict K -> graph epoch
        std::uint32_t active_predict = 0;
        const auto set_predict = [&](std::uint32_t k) {
            active_predict = k;
            tier->set_predict(k);
            if (!epoch_of.count(k)) epoch_of[k] = static_cast<std::uint32_t>(epoch_of.size() + 1U);
            io.moe_site_epoch = epoch_of[k];
        };
        // rare-path counters of a phase (pressure must show them)
        std::uint64_t ph_bank = 0, ph_res = 0, ph_mid = 0;
        std::chrono::steady_clock::time_point last_t0{};
        bool have_last = false;  // reset at every phase start (a cycle never spans two phases)
        bool prev_counted = false;
        std::string prev_phase;
        struct Agg {
            std::vector<double> ms, step_ms, dev, bnd, miss, mlayers, covered, fetched, pref, recall, ring, evicted, ewait, cycle;
        };
        std::map<std::string, Agg> agg;
        std::uint32_t compared = 0, matched = 0;
        // STRIX_DS41_CUDA_ENGRAM_CHECK=1: every step with file Engram rows must have re-read its records equal (else the run fails)
        // the check runs in the qualification phases only (exact / pressure / wforce / spec / smoke), never in the timed
        // chats (its re-reads would be timed); set per phase below
        bool engram_check_env = false;  // read per request (configure_request)
        bool engram_check_on = false;
        const auto engram_gate = [&](const CudaStepResult& s) {
            if (engram_check_on && (s.engram_check_mismatches != 0 || (s.engram_checked == 0 && o.engram == "file")))
                throw std::runtime_error("Engram re-read check: " + std::to_string(s.engram_check_mismatches) + " mismatches of " + std::to_string(s.engram_checked));
        };
        // Optional qualification observer; empty in production requests.
        rs::QualificationRows ordinary_rows;
        const auto do_step = [&](const std::vector<std::uint32_t>& fed, const std::string& phase, std::uint32_t k, bool count,
                                 bool compare, rs::RequestSampler* sampler = nullptr) {
            const std::uint32_t pos = p.position();
            const auto t0 = std::chrono::steady_clock::now();
            // full loop: step start to the next step start (everything the host does per token, checks included)
            const double cycle = have_last ? std::chrono::duration<double, std::milli>(t0 - last_t0).count() : -1.0;
            if (census && census_used && census_phases[census_used - 1] == phase) census_records[census_used - 1].cycle_ms = cycle;
            census_last_t0 = t0;
            last_t0 = t0;
            have_last = true;
            TokenGuard transaction{*tier, p};
            const auto s = p.step(fed, io);
            const auto t1 = std::chrono::steady_clock::now();
            const auto t2 = ordinary_rows.accept(transaction, fed, s, engram_gate);
            auto next_token = s.tokens.empty() ? fed.back() : s.tokens.back();
            if (sampler) {
                next_token = rs::sample_final_row(*sampler, s.logits, s.logits_rows, std::uint64_t{pos} + s.rows, static_cast<bool>(io.transform_last_row));
                p.commit_window(s.rows, next_token);
            }
            if (!stream_out.empty()) last_stream_fnv = row_fnv(0);
            // the token's stats and timeline, outside the timed boundary
            const std::vector<TierLayer> layers = tier->collect();
            const TierTokenStats st = tier->stats();
            census_phase = phase;
            const auto census_id = census_capture(pos, static_cast<std::uint32_t>(fed.size()), layers, st, s.device_ms,
                std::chrono::duration<double, std::milli>(t2 - t1).count(), s.engram_wait_seconds * 1e3);
            if (census) {
                auto& c = census_records[census_id];
                c.engram_wait_first_ms = s.engram_wait_first_seconds * 1e3;
                c.engram_ms = s.engram_seconds * 1e3; c.engram_issue_ms = s.engram_issue_seconds * 1e3;
                c.committed = static_cast<std::uint32_t>(fed.size());
                c.counted = count && fed.size() == 1U;
                if (census_id && census_phases[census_id - 1] == phase) census_records[census_id - 1].cycle_ms = cycle;
            }
            ph_bank += st.ring;
            ph_res += st.resurrected;
            ph_mid += st.collected_mid;
            const double wall = std::chrono::duration<double, std::milli>(t2 - t0).count();
            const double bnd = std::chrono::duration<double, std::milli>(t2 - t1).count();
            const double recall = st.predicted ? static_cast<double>(st.predicted_true) / static_cast<double>(std::max(1U, st.lookups - (layers.empty() ? 0U : layers.front().ids))) : 0.0;
            // the reference check now (the gates count it); its record later
            bool ref_found = false, ok = false;
            RefStep ref_step;
            if (compare) {
                const auto it = ref.find(pos);
                if (it != ref.end() && !s.tokens.empty() && !s.logits_fnv.empty()) {
                    ref_found = true;
                    ref_step = it->second;
                    ok = it->second.fed == fed.back() && it->second.argmax == s.tokens.back() && it->second.fnv == s.logits_fnv.back();
                }
                ++compared;
                matched += ok ? 1U : 0U;
            }
            if (census && compare && !ok) { census_records[census_id].committed = 0; census_records[census_id].errors = 1; }
            // the record: everything it prints, by value (not the step's logits)
            struct StepRec {
                std::uint32_t argmax, graph_captures, engram_checked, engram_check_mismatches;
                std::string logits_fnv;
                std::vector<std::uint64_t> stream_hashes;
                double seconds, enqueue_seconds, engram_seconds, engram_wait_seconds;
                float device_ms;
                bool engram_prefetched;
                std::vector<CudaPrefillLayerTiming> layers;
            };
            StepRec sr{s.tokens.empty() ? 0U : s.tokens.back(), static_cast<std::uint32_t>(s.graph_captures),
                       static_cast<std::uint32_t>(s.engram_checked), static_cast<std::uint32_t>(s.engram_check_mismatches),
                       s.logits_fnv.empty() ? std::string() : hex(s.logits_fnv.back()), s.stream_hashes, s.seconds, s.enqueue_seconds, s.engram_seconds,
                       s.engram_wait_seconds, s.device_ms, s.engram_prefetched, tl ? s.layers : std::vector<CudaPrefillLayerTiming>{}};
            const std::uint64_t stream_fnv = last_stream_fnv;
            const bool has_stream = !stream_out.empty();
            const std::uint32_t spare_rec = spare_now, rows_fed = static_cast<std::uint32_t>(fed.size()), fed_last = fed.back();
            deferred = [&, census_id, phase, k, pos, rows_fed, fed_last, wall, cycle, bnd, recall, st, layers, sr = std::move(sr), stream_fnv, has_stream, spare_rec, compare,
                        ref_found, ok, ref_step, sampled = sampler != nullptr, next_token]() {
                std::ostringstream os;
                os << "{\"event\":\"" << phase << "\",\"k\":" << k << ",\"pos\":" << pos << ",\"rows\":" << rows_fed << ",\"fed\":" << fed_last
                   << ",\"argmax\":" << sr.argmax << ",\"logits_fnv\":\"" << sr.logits_fnv
                   << "\",\"ms\":" << wall << ",\"cycle_ms\":" << cycle << ",\"step_ms\":" << sr.seconds * 1e3 << ",\"boundary_ms\":" << bnd << ",\"enqueue_ms\":" << sr.enqueue_seconds * 1e3
                   << ",\"device_ms\":" << sr.device_ms << ",\"engram_ms\":" << sr.engram_seconds * 1e3 << ",\"engram_wait_ms\":" << sr.engram_wait_seconds * 1e3
                   << ",\"engram_prefetched\":" << (sr.engram_prefetched ? "true" : "false") << ",\"engram_checked\":" << sr.engram_checked
                   << ",\"engram_check_mismatches\":" << sr.engram_check_mismatches << ",\"graph_captures\":" << sr.graph_captures << ",\"lookups\":" << st.lookups
                   << ",\"disk_reads\":" << st.disk_reads << ",\"disk_read_bytes\":" << st.disk_read_bytes
                   << ",\"misses\":" << st.misses << ",\"miss_layers\":" << st.miss_layers << ",\"covered\":" << st.covered << ",\"fetched\":" << st.fetched
                   << ",\"prefetched\":" << st.prefetched << ",\"predicted\":" << st.predicted << ",\"predicted_true\":" << st.predicted_true << ",\"recall\":" << recall
                   << ",\"resurrected\":" << st.resurrected << ",\"collected_mid\":" << st.collected_mid << ",\"bank\":" << st.ring << ",\"stalled\":" << st.stalled << ",\"evicted\":" << st.evicted
                   << ",\"writebacks_done\":" << st.writebacks_done << ",\"free_slots\":" << st.free_slots << ",\"spare_target\":" << spare_rec;
                if (census && census_id != std::size_t(-1)) {
                    os << ",\"census\":"; census_records[census_id].write(os, census_phases[census_id]);
                    os << ",\"cycle_prev_id\":";
                    if (census_id && cycle >= 0) os << census_id - 1; else os << "null";
                }
                if (has_stream) os << ",\"stream_fnv\":\"" << hex(stream_fnv) << "\"";
                if (sampled) os << ",\"sampled_token\":" << next_token;
                if (!sr.stream_hashes.empty()) {  // --stream-hashes: the last row's stream after each layer (driver FNV)
                    os << ",\"stream_hashes\":[";
                    for (std::size_t i = 0; i < sr.stream_hashes.size(); ++i) os << (i ? "," : "") << "\"" << hex(sr.stream_hashes[i]) << "\"";
                    os << "]";
                }
                if (compare) {
                    if (ref_found) os << ",\"ref_argmax\":" << ref_step.argmax << ",\"ref_fnv\":\"" << hex(ref_step.fnv) << "\"";
                    os << ",\"match\":" << (ok ? "true" : "false");
                }
                os << "}";
                emit(os.str());
                if (tl)
                    for (std::uint32_t l = 0; l < layers.size(); ++l) {
                        const auto& t = layers[l];
                        tl << "{\"phase\":\"" << phase << "\",\"k\":" << k << ",\"pos\":" << pos << ",\"layer\":" << l << ",\"ids\":" << t.ids << ",\"misses\":" << t.misses
                           << ",\"covered\":" << t.covered << ",\"fetched\":" << t.fetched << ",\"prefetched\":" << t.prefetched << ",\"predicted_true\":" << t.predicted_true
                           << ",\"seen_us\":" << t.seen_us << ",\"serve_us\":" << t.serve_us << ",\"demand_us\":" << t.demand_us
                           << ",\"pred_wait_us\":" << t.pred_wait_us << ",\"prefetch_us\":" << t.prefetch_us << ",\"dma_ms\":" << t.dma_ms;
                        if (l < sr.layers.size()) tl << ",\"layer_ms\":" << sr.layers[l].total_ms << ",\"attn_ms\":" << sr.layers[l].attention_ms << ",\"moe_ms\":" << sr.layers[l].moe_ms;
                        tl << "}\n";
                    }
            };
            if (records_inline) flush_deferred();
            // cycle[k] = start[k] - start[k-1] is token k-1's full loop: credit it to the previous token
            if (cycle > 0 && prev_counted) agg[prev_phase].cycle.push_back(cycle);
            prev_counted = count && fed.size() == 1U;
            prev_phase = phase;
            if (count && fed.size() == 1U) {
                auto& g = agg[phase];
                g.ms.push_back(wall);
                g.step_ms.push_back(s.seconds * 1e3);
                g.dev.push_back(s.device_ms);
                g.bnd.push_back(bnd);
                g.miss.push_back(st.misses);
                g.mlayers.push_back(st.miss_layers);
                g.covered.push_back(st.covered);
                g.fetched.push_back(st.fetched);
                g.pref.push_back(st.prefetched);
                g.recall.push_back(recall);
                g.ring.push_back(st.ring);
                g.evicted.push_back(st.evicted);
                g.ewait.push_back(s.engram_wait_seconds * 1e3);

            }
            return next_token;
        };

        // ---- verify windows -----------------------------------------------------------------------------------------
        // One window of R = rows.size() rows through the stream site; the caller decides `kept` from the greedy tokens
        // (commit_window(kept, next)). Returns the step result; the stats / times of the window in `wt`.
        struct WindowTimes {
            double step_ms = 0, finish_ms = 0, boundary_ms = 0;
            double dma_ms = 0, resident_ms = 0;
            double copy_ms = -1;  // the least device time of a layer that fetched exactly one unit (copy + ready)
            TierTokenStats st;
            std::size_t census_id = std::size_t(-1);
        };
        // winpf: rows of the next window already hinted (the bonus row right after a commit, the drafts after the draft)
        std::uint32_t hinted_rows = 0;
        const auto hint_rows = [&](const std::uint32_t* t, std::uint32_t n) {
            if (n == 0 || !tier->winpf()) return;
            tier->hint_window(t, n);
            hinted_rows += n;
        };
        const auto run_window = [&](std::span<const std::uint32_t> rows, WindowTimes& wt, const strix::session::EmbedSplice* splice = nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto window_pos = static_cast<std::uint32_t>(p.position());
            if (census && census_used && census_phases[census_used - 1] == census_phase && census_last_t0 != std::chrono::steady_clock::time_point{})
                census_records[census_used - 1].cycle_ms = std::chrono::duration<double, std::milli>(t0 - census_last_t0).count();
            census_last_t0 = t0;
            // winpf: the rows not hinted yet (all of them outside the speculative loop); no-op when off
            if (rows.size() > hinted_rows) hint_rows(rows.data() + hinted_rows, static_cast<std::uint32_t>(rows.size()) - hinted_rows);
            hinted_rows = 0;
            TokenGuard transaction{*tier, p};
            const auto step = [&]() {
                if (!splice || splice->empty()) return p.step(rows, io);
                auto window_io = io;
                window_io.embeds = *splice;
                return p.step(rows, window_io);
            };
            auto s = step();
            const auto t1 = std::chrono::steady_clock::now();
            const auto t2 = ordinary_rows.accept(transaction, rows, s, engram_gate);
            const std::vector<TierLayer> layers = tier->collect();  // the window's stats, outside the timed boundary (as do_step)
            if ((common_http || user_slots > 1) && timing)
                for (const auto& l : layers) if (l.dma_ms > 0) wt.dma_ms += l.dma_ms;
            for (const auto& l : layers)
                if (l.fetched == 1U && l.dma_ms > 0 && (wt.copy_ms < 0 || l.dma_ms < wt.copy_ms)) wt.copy_ms = l.dma_ms;
            wt.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            wt.finish_ms = 0;
            wt.boundary_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            wt.st = tier->stats();
            wt.census_id = census_capture(window_pos, static_cast<std::uint32_t>(rows.size()), layers,
                wt.st, s.device_ms, wt.boundary_ms, s.engram_wait_seconds * 1e3);
            if (census && wt.census_id != std::size_t(-1)) {
                auto& c = census_records[wt.census_id];
                c.engram_wait_first_ms = s.engram_wait_first_seconds * 1e3;
                c.engram_ms = s.engram_seconds * 1e3; c.engram_issue_ms = s.engram_issue_seconds * 1e3;
            }
            ph_bank += wt.st.ring;
            ph_res += wt.st.resurrected;
            ph_mid += wt.st.collected_mid;
            return s;
        };
        // The committed rows' drafter input (captured by the step in hidden_dev) appended to the drafter.
        // the next window's row 0 Engram rows on the I/O thread during the append / draft (CudaPrefill::prefetch_engram);
        // STRIX_DS41_REPLICA_WINDOW_ENGRAM_PREFETCH=0 turns it off (A/B)
        bool window_engram_prefetch = true;  // read per request (configure_request)
        const auto prefetch_row0 = [&](std::uint32_t token) {
            if (window_engram_prefetch) p.prefetch_engram(token);
        };
        const auto prefetch_ref_row0 = [&]() {  // smokes: the next window feeds the reference's token at p.position()
            if (const auto it = ref.find(p.position()); it != ref.end()) prefetch_row0(it->second.fed);
        };
        const auto append_committed = [&](std::uint32_t kept, bool more_prompt = false) {
            // Only the next target step can rewrite this allocation. The last
            // append drains KV and reports errors before handing off to decode.
            // The drafter consumes at most one 128-row ring per append. Its
            // input is row-major [row, three layers, hidden] on both devices.
            if (kept > 128U) {
                DeviceScope ds(ddev);
                for (unsigned at = 0; at < kept; at += 128U) {
                    const auto* part = hidden_cap + std::size_t{at} * 3U * shape.hidden;
                    const auto n = std::min(128U, kept - at);
                    if (!hidden_map.p && (more_prompt || at + n < kept))
                        drafter->enqueue_hidden_device(part, n, p.step_stream());
                    else drafter->append_hidden_device(part, n, hidden_map.p ? nullptr : p.step_stream());
                }
            } else if (!hidden_map.p && more_prompt) {
                drafter->enqueue_hidden_device(hidden_dev.get(), kept, p.step_stream());
            } else if (!hidden_map.p) {
                drafter->append_hidden_device(hidden_dev.get(), kept, p.step_stream());
            } else {
                DeviceScope ds(ddev);
                drafter->append_hidden_device(hidden_map.p, kept, nullptr);  // the step is complete: its stores are visible
            }
            if (census && census_used) census_records[census_used - 1].append_hidden_bytes += std::uint64_t(kept) * 3U * shape.hidden * 4U;
        };
        // --qual: every row of a window: fed tokens, greedy tokens, logits FNV (when the step computed logits)
        const auto qual_rows = [&](const std::vector<std::uint32_t>& rows, const CudaStepResult& s) {
            std::ostringstream q;
            q << ",\"fed_rows\":[";
            for (std::size_t j = 0; j < rows.size(); ++j) q << (j ? "," : "") << rows[j];
            q << "],\"toks\":[";
            for (std::size_t j = 0; j < s.tokens.size(); ++j) q << (j ? "," : "") << s.tokens[j];
            q << "],\"fnvs\":[";
            for (std::size_t j = 0; j < s.logits_fnv.size(); ++j) q << (j ? "," : "") << "\"" << hex(s.logits_fnv[j]) << "\"";
            q << "]";
            return q.str();
        };
        const auto qual_prompt = [&](const std::string& name, std::uint32_t pos, const std::vector<std::uint32_t>& rows, const CudaStepResult& s) {
            if (census && census_used) census_records[census_used - 1].counted = false;
            if (qual) emit("{\"event\":\"prompt_window\",\"phase\":\"" + name + "\",\"pos\":" + std::to_string(pos) + qual_rows(rows, s) + "}");
        };
        // All prompt producers share the same commit, sampling and drafter handoff.
        const auto ingest_prompt = [&](std::span<const std::uint32_t> tokens, std::uint32_t count,
                                       bool draft, const std::string& phase, auto&& progress, rs::RequestSampler* sampler = nullptr) {
            std::uint32_t next = 0, windows = 0;
            strix::session::EmbedSplice splice;
            if (!image_file.empty()) {
                try {
                    splice = vision->project(image_file, std::span(tokens).first(count));
                } catch (const std::invalid_argument& e) {
                    throw rs::RequestReject(e.what());
                }
            }
            const auto prompt_start = std::chrono::steady_clock::now();
            const OnflyPromptScope onfly_prompt{p};  // --dense-nvfp4-onfly=keep: prompt windows on the Q8_0 forms
            std::map<std::string, double> prompt_ops;
            if (prompt_op_timing) p.set_timing(true, true);
            progress(0U, count, windows);
            const auto ingest = [&](const TierSite::PromptLayerAcquire& acquire_layer) {
                const bool packed = (native || pack_plan || k2) && o.prompt_rows && (common_http || user_slots > 1 || count > max_rows);
                const bool wide = packed || static_cast<bool>(acquire_layer);
                CudaStepIo prompt = io;
                prompt.routed_prompt = packed;
                prompt.prompt_probe = packed && layer_span_prefill;
                if (packed && o.external_prompt_stream) prompt.prompt_stream = tier->prompt_stream();
                prompt.prompt_all_tokens = qual;
                if (packed) prompt.moe_site = [&](const CudaMoeSite& s) { route_site(s, true); };
                else prompt.moe_site = {};
                prompt.moe_site_graphs = false;
                prompt.prompt_experts = {};
                prompt.prompt_layer_acquire = acquire_layer;
                // The grouped sweep stages VRAM and TS_TIER_PINNED experts per layer via tierstream
                // outside any tier token, so it does not inherit the per-token site fences of io.
                prompt.before_segments = {};
                prompt.after_segments = {};
                struct NoTierToken {
                    void end(std::uint32_t) noexcept {}
                } no_tier_token;
                for (std::uint32_t at = 0; at < count;) {
                    const auto n = std::min(wide ? o.prompt_rows : max_rows, count - at);
                    const std::vector<std::uint32_t> rows(tokens.begin() + at, tokens.begin() + at + n);
                    const auto pos = p.position();
                    const bool sample = sampler && at + n == count;
                    if (sampler) {
                        prompt.logits = io.logits = chat_logits;
                        prompt.logits_last_row = io.logits_last_row = !chat_logits && sample;
                    }
                    WindowTimes wt;
                    if (!splice.empty()) prompt.embeds = splice.slice(at, at + n);
                    const auto result = wide ? p.step(rows, prompt) : run_window(rows, wt, &prompt.embeds);
                    const auto step_end = std::chrono::steady_clock::now();
                    if (wide) (void)ordinary_rows.accept(no_tier_token, rows, result, engram_gate);
                    for (const auto& [op_name, ms] : result.ops) prompt_ops[op_name] += ms;
                    qual_prompt(phase, pos, rows, result);
                    next = sample ? rs::sample_final_row(*sampler, result.logits, result.logits_rows, std::uint64_t{pos} + n) : result.tokens.back();
                    p.commit_window(n, next);
                    if (census && census_used) census_records[census_used - 1].committed = n;
                    const auto committed = std::chrono::steady_clock::now();
                    if (draft) append_committed(n, at + n < count);
                    if (prompt_timing && wide) {
                        using Seconds = std::chrono::duration<double>;
                        std::ostringstream q;
                        q << R"({"event":"prompt_window_time","step_s":)" << result.seconds
                          << R"(,"enqueue_s":)" << result.enqueue_seconds
                          << R"(,"engram_s":)" << result.engram_seconds
                          << R"(,"engram_wait_s":)" << result.engram_wait_seconds
                          << R"(,"commit_and_sample_s":)" << Seconds(committed - step_end).count()
                          << R"(,"draft_append_s":)" << Seconds(std::chrono::steady_clock::now() - committed).count() << "}";
                        emit(q.str());
                    }
                    at += n;
                    progress(at, count, ++windows);
                }
            };
            // The diagnostic census requires a TierSite transaction per window.
            if (!native && !pack_plan && !k2 && o.prompt_rows && !census && count > max_rows) tier->with_prompt_layer_experts(ingest);
            else ingest({});
            if (prompt_op_timing) {
                p.set_timing(timing, false);
                std::ostringstream q;
                q << "{\"event\":\"prompt_ops\",\"rows\":" << count << ",\"ms\":{";
                bool first_op = true;
                for (const auto& [op_name, ms] : prompt_ops) {
                    q << (first_op ? "" : ",") << "\"" << op_name << "\":" << ms;
                    first_op = false;
                }
                q << "}}";
                emit(q.str());
            }
            if (count && (timing || prompt_timing)) {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - prompt_start).count();
                emit("{\"event\":\"prompt_timing\",\"rows\":" + std::to_string(count) +
                     ",\"windows\":" + std::to_string(windows) + ",\"seconds\":" + std::to_string(elapsed) +
                     ",\"tok_s\":" + std::to_string(count / elapsed) + "}");
                // Snapshot after the timer stops. Each arena reports cumulative
                // transfers since open, independently of interleaved decode.
                if ((native || pack_plan) && o.prompt_rows && count > max_rows) {
                    const auto counters = tier->tier3_json();
                    if (!counters.empty()) emit("{\"event\":\"prompt_tier_total\"," + counters + "}");
                }
            }
            if (count) prefetch_row0(next);
            return next;
        };
        const auto no_progress = [](std::uint32_t, std::uint32_t, std::uint32_t) {};
        const auto qual_chat_end = [&](const std::string& key, const std::string& name, const std::vector<std::uint32_t>& v) {
            if (!qual) return;
            const auto cs = p.export_state();  // the sequence's end state (qualification only: a download)
            std::ostringstream q;
            q << "{\"event\":\"chat_end\",\"key\":\"" << key << "\",\"name\":\"" << name << "\",\"position\":" << cs.position << ",\"next_token\":" << cs.next_token
              << ",\"digest\":\"" << hex(cs.digest()) << "\",\"toks\":[";
            for (std::size_t j = 0; j < v.size(); ++j) q << (j ? "," : "") << v[j];
            q << "]}";
            emit(q.str());
        };
        // Compares row j of a window (position pos) with the reference and counts it.
        const auto compare_row = [&](std::uint32_t pos, std::uint32_t fed, const CudaStepResult& s, std::uint32_t j, std::ostringstream& os) {
            const auto it = ref.find(pos);
            bool ok = false;
            if (it != ref.end() && j < s.tokens.size() && j < s.logits_fnv.size())
                ok = it->second.fed == fed && it->second.argmax == s.tokens[j] && it->second.fnv == s.logits_fnv[j];
            ++compared;
            matched += ok ? 1U : 0U;
            os << (j ? "," : "") << (ok ? "1" : "0");
            return ok;
        };
        // Window controller with measured costs (EWMA, seconds); with --controller-prior every fresh controller starts from
        // the stored survival table.
        strix::ds41::dspark::WindowController controller;
        std::optional<strix::ds41::dspark::WindowController::Table> prior_table;
        // seeded costs (seconds) for the warm controller; `seeded` = the current controller runs on them
        std::optional<strix::ds41::dspark::WindowController::Costs> seed_costs;
        bool seeded = false;
        const auto fresh_controller = [&](bool use_prior) {
            controller = strix::ds41::dspark::WindowController{};
            seeded = false;
            if (prior_table && use_prior) {
                controller.set_table(*prior_table);
                if (seed_costs) {
                    controller.skip_sweep();
                    controller.set_explore_every(controller_explore);
                    seeded = true;
                }
            }
        };
        std::ofstream trace_out;
        strix::ds41::dspark::WindowController::Costs costs;
        const auto ewma = [](float& v, std::uint32_t& n, double x) {
            v = n == 0 ? static_cast<float>(x) : static_cast<float>(0.8 * v + 0.2 * x);
            ++n;
        };
        std::uint32_t draft_samples = 0, extra_samples = 0;
        std::uint32_t fixed_drafts = 0;
        bool probe = false;  // draft at every position, verify none (R1): the acceptance record
        std::vector<std::string> probe_names;
        // The request's controller, trace, window mode and environment (the launch args once; with --serve at every
        // request): the same state a fresh process has right after its load (design notes).
        const auto configure_request = [&]() {
            {
                const char* v = ::strix::levers::raw("STRIX_DS41_CUDA_ENGRAM_CHECK");
                engram_check_env = v && v[0] == '1';
                engram_check_on = engram_check_env;
                const char* w = ::strix::levers::raw("STRIX_DS41_REPLICA_WINDOW_ENGRAM_PREFETCH");
                window_engram_prefetch = !(w && w[0] == '0');
            }
            controller = strix::ds41::dspark::WindowController{};
            prior_table.reset();
            if (!controller_prior.empty() && controller_prior != "none") {
                std::uint32_t cap = 64;
                prior_table = resolve_prior(controller_prior, &cap);
                controller.set_table(*prior_table);
                emit("{\"event\":\"controller_prior\",\"cap\":" + std::to_string(cap) + "}");
            }
            seed_costs.reset();
            const bool native_disk = native && tplan.three_tier;
            if (!learn_given && !baseline_arena) controller_learn = true;
            // the default costs belong to the default warm start: a cold request (--controller-prior none) drops them
            if (!controller_costs.empty() && controller_costs != "none" && (prior_table || controller_costs_given)) {
                if (!prior_table) usage("--controller-costs needs --controller-prior");
                const auto resolved_costs = initial_costs(native_disk);
                const auto v = split(resolved_costs, ',');
                if (v.size() != 6U && v.size() != 7U) usage("--controller-costs C1,..,C6[,D] (ms)");
                strix::ds41::dspark::WindowController::Costs c{};
                for (std::uint32_t r = 1; r <= 6U; ++r) {
                    c.verify[r] = static_cast<float>(std::stod(v[r - 1U]) * 1e-3);
                    c.samples[r] = 1;
                    if (!(c.verify[r] > 0.0F)) usage("--controller-costs: every cost > 0");
                }
                c.draft = v.size() == 7U ? static_cast<float>(std::stod(v[6]) * 1e-3) : 0.002F;
                seed_costs = c;
            }
            seeded = false;
            costs = strix::ds41::dspark::WindowController::Costs{};
            draft_samples = extra_samples = 0;
            if (trace_out.is_open()) trace_out.close();
            trace_out.clear();
            if (!draft_trace.empty()) {
                trace_out.open(draft_trace, std::ios::app);
                if (!trace_out) usage("cannot open --draft-trace for writing");
            }
            fixed_drafts = 0;
            if (window_arg.rfind("fixed:", 0) == 0) fixed_drafts = static_cast<std::uint32_t>(std::stoul(window_arg.substr(6)));
            else if (window_arg != "controller" && window_arg != "probe") usage("--window controller | fixed:N | probe");
            probe = window_arg == "probe";
            probe_names = split(probe_phase, ',');
            if (controller_scope != "run" && controller_scope != "chat") usage("--controller-scope run | chat");
        };
        // Speculative decoding of `count` committed tokens from `next` (the token fed at p.position()); with `compare`
        // every committed row is compared with the reference. One JSON line per window; returns the next token.
        // the generated tokens of every chat, plain (chats) and speculative (schats): both greedy, so they must agree
        std::map<std::string, std::vector<std::uint32_t>> chat_plain, chat_spec;  // key: phase K, occurrence, chat
        std::map<std::string, std::string> chat_spec_ref;  // speculative arm key (full phase name) -> its plain key
        std::vector<std::uint32_t>* spec_out = nullptr;
        // the greedy reference of a chat: chats0's first occurrence, else the first plain arm that ran it (every plain
        // and speculative arm of the chat must equal it: placement and K never change the greedy tokens)
        // --serve: the greedy vector of every chat a plain arm of an earlier request produced (arms of one A/B run as
        // separate requests; greedy tokens never depend on K, windows, placement or scheduling)
        // keyed by everything a chat's greedy tokens depend on besides the weights: the imported state, the sequences
        // file, the prompt length and the chat index (a reference may be shorter or longer: prefixes are compared)
        std::map<std::string, std::vector<std::uint32_t>> worker_canon;
        const auto canon_key = [&](const std::string& c) { return state_file + "|" + seqs_file + "|" + std::to_string(chat_prompt) + "|" + c; };
        const auto from_worker = [&](const std::vector<std::uint32_t>* v) {
            for (const auto& [k, w] : worker_canon)
                if (&w == v) return true;
            return false;
        };
        // a candidate against a reference: equal, or (a reference from an earlier request) equal on the common prefix
        const auto same_tokens = [&](const std::vector<std::uint32_t>& ref, const std::vector<std::uint32_t>& v) {
            if (!from_worker(&ref)) return ref == v;
            const std::size_t n = std::min(ref.size(), v.size());
            return std::equal(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n), ref.begin());
        };
        const auto canonical_chat = [&](const std::string& c) -> const std::vector<std::uint32_t>* {
            if (const auto it = chat_plain.find("0#0-" + c); it != chat_plain.end()) return &it->second;
            for (const auto& [k, v] : chat_plain)
                if (k.substr(k.rfind('-') + 1) == c) return &v;
            if (const auto it = worker_canon.find(canon_key(c)); it != worker_canon.end()) return &it->second;
            return nullptr;
        };
        // Timing: a window's cycle runs from its start to the next window's start (everything the host does per window,
        // the JSON line and the controller included), as the plain chats' cycle_ms; windows that start before `warm`
        // committed tokens are not counted (as the plain chats' first `warm` steps).
        struct SpecTotals {
            std::uint32_t windows = 0, committed = 0, drafted = 0, accepted = 0, draft_runs = 0;
            double ms = 0, draft_ms = 0, verify_ms = 0, append_ms = 0, misses = 0, fetched = 0, prefetched = 0, covered = 0, lookups = 0;
        };
        const auto speculate = [&](std::uint32_t next, std::uint32_t count, const std::string& phase, bool compare, SpecTotals& tot,
                                  strix::spec::CohortDraftArms* arms = nullptr,
                                  std::span<const std::uint32_t> prompt = {}) {
            std::optional<strix::spec::HybridArbiter> hybrid;
            std::optional<strix::ds41::dspark::SampledWindow> sampled;
            if (request_sampler) sampled.emplace(prompt, next);
            if (!sampled && hybrid_on && drafter && !fixed_drafts) {
                hybrid.emplace().commit(imported.tokens);
                hybrid->commit(prompt);
                hybrid->commit(std::span(&next, 1));
            }
            const std::uint32_t begin = p.position(), end = begin + count;
            std::chrono::steady_clock::time_point prev_t0{};
            bool prev_counted = false;
            std::uint32_t prev_kept = 0;
            strix::spec::MarginalMissCutter cutter;
            strix::spec::IncrementalStop stop;
            stop.enabled = incremental_stop && tier->marginal_shadow();
            std::vector<double> hits_by_layer(layers_arg);
            const bool learn_costs = controller_learn || (!seeded && !learn_given);
            strix::spec::MissBudgetController miss_budget;
            double plain_verify_ms = 0;
            double wait_per_row_ms = 0;
            double prev_draft = 0, prev_verify = 0, prev_append = 0, prev_misses = 0, prev_fetched = 0, prev_pref = 0, prev_cov = 0, prev_lookups = 0;
            std::uint32_t prev_k = 0, prev_a = 0;
            bool prev_drafted = false, prev_captured = false;
            std::uint32_t prev_rows = 0;
            bool aborted = false;
            std::size_t prev_census_id = std::size_t(-1);
            const auto credit = [&](double cycle) {
                if (census && prev_census_id != std::size_t(-1)) census_records[prev_census_id].cycle_ms = cycle;  // the previous window's full cycle
                if (cycle > 0 && prev_rows > 0 && prev_rows <= dspark_rows() && learn_costs) {  // controller: verify[R] = the window's full cycle minus its draft step
                    controller.observe_verify(prev_rows, (cycle - prev_draft) * 1e-3, prev_captured);
                    costs = controller.costs();
                }
                if (!prev_counted) return;
                ++tot.windows;
                tot.committed += prev_kept;
                tot.drafted += prev_k;
                tot.accepted += prev_a;
                tot.draft_runs += prev_drafted ? 1U : 0U;
                tot.ms += cycle;
                tot.draft_ms += prev_draft;
                tot.verify_ms += prev_verify;
                tot.append_ms += prev_append;
                tot.misses += prev_misses;
                tot.fetched += prev_fetched;
                tot.prefetched += prev_pref;
                tot.covered += prev_cov;
                tot.lookups += prev_lookups;
            };
            while (p.position() < end) {
                const std::uint32_t pos = p.position(), remaining = end - pos;
                const auto tw0 = std::chrono::steady_clock::now();
                const double cycle = prev_t0 == std::chrono::steady_clock::time_point{} ? -1.0 : std::chrono::duration<double, std::milli>(tw0 - prev_t0).count();
                credit(cycle);
                prev_t0 = tw0;
                strix::ds41::dspark::Draft d{};
                CudaDraftTimes dtimes;
                std::uint32_t k = 0;
                double draft_ms = 0;
                if (hinted_rows == 0) hint_rows(&next, 1);  // winpf: the bonus row before the draft (first window)
                bool probe_here = probe;
                for (const auto& n : probe_names)
                    if (!n.empty() && (phase == n || phase.rfind(n + "#", 0) == 0)) probe_here = true;
                const bool active = hybrid && !probe_here;
                if (active) hybrid->prepare(std::min(max_rows, remaining) - 1U);
                const auto head_rows = stop.enabled && !fixed_drafts && !probe_here
                    ? controller.incremental_limit(stop, std::min(max_rows, remaining) - 1U)
                    : strix::ds41::dspark::block_size;
                const bool budgeting = native && tplan.three_tier && suffix_truncate && !baseline_arena &&
                                       !sampled && !active && !fixed_drafts && !probe_here && !arms;
                const auto row_limit = budgeting ? miss_budget.limit(max_rows) : max_rows;
                const bool want = row_limit > 1U && head_rows && drafter && !(active && hybrid->skip_neural_draft()) &&
                                  (fixed_drafts || probe_here || controller.draft_next());
                const auto choice = arms && !fixed_drafts && !probe_here
                    ? arms->choose(1U, pos, std::min(max_rows, remaining), want, strix::ds41::dspark::block_size)
                    : strix::spec::CohortDraftArms::Choice{};
                bool drafted = false;
                if (sampled) sampled->reset(controller, std::min(max_rows, remaining));
                if (sampled && remaining > 1U) {
                    DeviceScope ds(ddev);
                    const auto td = std::chrono::steady_clock::now();
                    k = sampled->generate(*drafter, request_sampler->target, next, pos,
                        std::min(max_rows, remaining) - 1U, fixed_drafts, &dtimes);
                    d = sampled->chain.draft;
                    draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
                    drafted = true;
                } else if (want && remaining > 1U && (choice.arm == strix::spec::ArmSelector::kNone ||
                                               choice.source == strix::spec::Source::model)) {
                    DeviceScope ds(ddev);
                    const auto td = std::chrono::steady_clock::now();
                    d = drafter->draft(next, false, &dtimes, head_rows);
                    draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
                    drafted = true;
                    k = probe_here ? 0U : fixed_drafts ? fixed_drafts : controller.choose(d, head_rows);
                    k = std::min({k, row_limit - 1U, remaining - 1U, head_rows});
                }
                const auto proposed = k;
                if (!sampled && drafted && native && tplan.three_tier && suffix_truncate && !baseline_arena)
                    k = controller.safe_drafts(d, k, prev_verify * 1e-3, wait_per_row_ms * 1e-3);
                std::vector<std::uint32_t> rows{next};
                const auto suffix_dropped = proposed - k;
                const auto prefix = std::span<const std::uint32_t>(d.tokens).subspan(1, k);
                auto candidates = prefix;
                if (active) {
                    auto prices = controller.hybrid_prices(d, k);
                    prices.prefer_full_copy = native && tplan.three_tier;
                    candidates = hybrid->select(prefix, prices);
                }
                const auto neural = active ? hybrid->neural_count() : k;
                rows.insert(rows.end(), candidates.begin(), candidates.end());
                if (sampled && !fixed_drafts) sampled->extend(rows, std::min(max_rows, remaining));
                k = static_cast<unsigned>(rows.size() - 1);
                if (choice.source == strix::spec::Source::lookup) {
                    const auto copy = arms->copy();
                    rows.insert(rows.end(), copy.begin(), copy.end());
                    k = static_cast<std::uint32_t>(copy.size());
                }
                hint_rows(rows.data() + 1, k);  // before Engram staging and verify
                if (drafted && k && window_engram_prefetch) p.prefetch_engram(rows);
                WindowTimes wt;
                census_phase = phase;
                auto* shadow = tier->marginal_shadow();
                if (shadow) shadow->prices = cutter.prices();
                if (rows.size() > 1U) tier->set_spec_pass(static_cast<std::uint32_t>(rows.size()));
                const auto s = run_window(rows, wt);
                unsigned replacement = 0;
                const auto a = sampled ? sampled->verify(*request_sampler, s.logits, rows, pos, replacement)
                    : static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(
                    std::span<const std::uint32_t>(rows).subspan(1), s.tokens));
                const std::uint32_t kept = a + 1U, after = sampled ? replacement : s.tokens[a];
                if (rows.size() > 1U) tier->commit_spec_pass(kept);
                if (trace_out && drafted && (probe_here || fixed_drafts || compare || qual)) {  // acceptance record (host logging only; never a timed controller arm)
                    std::ostringstream ts;
                    ts << "{\"phase\":\"" << phase << "\",\"pos\":" << pos << ",\"t\":" << next << ",\"k\":" << k << ",\"rows\":" << rows.size()
                       << ",\"a\":" << a << ",\"d\":[";
                    for (std::uint32_t j = 1; j <= strix::ds41::dspark::block_size; ++j) ts << (j > 1 ? "," : "") << d.tokens[j];
                    ts << "],\"c\":[";
                    for (std::uint32_t j = 0; j < strix::ds41::dspark::block_size; ++j) ts << (j ? "," : "") << d.confidence[j];
                    if (qual) {  // the confidences' float bits (decimal printing does not prove bit equality)
                        ts << "],\"cb\":[";
                        for (std::uint32_t j = 0; j < strix::ds41::dspark::block_size; ++j) {
                            char b[12];
                            std::uint32_t bits = 0;
                            std::memcpy(&bits, &d.confidence[j], sizeof bits);
                            std::snprintf(b, sizeof b, "\"%08x\"", bits);
                            ts << (j ? "," : "") << b;
                        }
                    }
                    ts << "],\"g\":[";
                    for (std::uint32_t j = 0; j < rows.size() && j < s.tokens.size(); ++j) ts << (j ? "," : "") << s.tokens[j];
                    ts << "],\"draft_ms\":" << draft_ms << "}\n";
                    trace_out << ts.str();
                }
                std::ostringstream os;
                os << "{\"event\":\"window\",\"phase\":\"" << phase << "\",\"pos\":" << pos << ",\"rows\":" << rows.size() << ",\"accepted\":" << a;
                if (arms) os << ",\"draft_source\":\"" << strix::spec::source_name(choice.source) << '"';
                bool all_match = true;
                if (compare) {
                    os << ",\"match\":[";
                    for (std::uint32_t j = 0; j < kept; ++j) all_match = compare_row(pos + j, rows[j], s, j, os) && all_match;
                    os << "]";
                }
                if (census) {
                    auto& c = census_records[wt.census_id];
                    c.cycle_ms = -1;  // completed at the next cycle start (terminal tail at drain)
                    c.drafted = k; c.accepted = a; c.counted = pos - begin >= warm;
                    c.draft_steps_executed = drafted ? 1U : 0U;
                    c.draft_nonrouted_bytes = drafted ? census_draft_nonrouted : 0;
                    c.draft_routed_lower_bytes = drafted ? census_draft_expert * strix::ds41::dspark::top_k : 0;
                    c.draft_routed_upper_bytes = c.draft_routed_lower_bytes * strix::ds41::dspark::block_size;
                    c.vocabulary_head_bytes = dtimes.head_weight_bytes;
                    c.draft_device_ms = dtimes.device_ms; c.draft_wall_ms = dtimes.wall_ms;
                }
                if (!all_match) {
                    if (census) census_records[wt.census_id].errors = 1;  // stop at the first mismatch, before any commit / append / controller work
                    if (census) { os << ",\"census\":"; census_records[wt.census_id].write(os, census_phases[wt.census_id]); }
                    os << ",\"aborted\":true}";
                    emit(os.str());
                    aborted = true;
                    next = after;
                    break;
                }
                p.commit_window(kept, after);
                if (census && census_used) census_records[census_used - 1].committed = kept;
                prefetch_row0(after);
                if (p.position() < end) hint_rows(&after, 1);  // winpf: the next window's bonus row, before its draft
                if (spec_out)
                    for (std::uint32_t j = 0; j < kept; ++j) spec_out->push_back(j < a ? rows[j + 1U] : after);  // the committed greedy tokens
                const auto ta = std::chrono::steady_clock::now();
                if (drafter) {
                    append_committed(kept);
                    DeviceScope ds(ddev);
                    std::vector<std::uint32_t> ctx(rows.begin(), rows.begin() + kept);
                    ctx.push_back(after);
                    drafter->add_vocabulary(ctx);
                }
                const double append_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                const double win_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                if (arms) {
                    const auto emitted = std::span<const std::uint32_t>(s.tokens).first(kept);
                    arms->commit(emitted);
                    arms->observe(choice, emitted, win_ms);
                }
                if (hybrid) {
                    if (active) hybrid->observe(a, s.tokens);
                    hybrid->commit(std::span<const std::uint32_t>(s.tokens).first(kept));
                    os << ",\"neural_prefix\":" << neural << ",\"retrieved\":" << k - neural;
                }
                if (stop.enabled && shadow && shadow->rows == rows.size())
                    stop.observe(shadow->rows, shadow->cold, (win_ms - draft_ms) * 1e-3,
                                 static_cast<double>(wt.st.disk_wait_ns) * 1e-9);
                if (!sampled && drafted && neural) controller.observe(d, neural, std::min(neural, a));
                // costs: draft = every draft step run (also when it chose no draft); verify[R] = the window's full cycle (start
                // to the next start: target, commit, append, vocabulary, controller, JSON) minus its draft step, set when the
                // next window starts (credit); extra = 0, so the no-draft alternative carries the same per-window work
                if (drafted && learn_costs) ewma(costs.draft, draft_samples, draft_ms * 1e-3);
                costs.extra = 0.0F;
                controller.set_costs(costs);
                os << ",\"suffix_dropped\":" << suffix_dropped;
                os << ",\"cycle_prev_ms\":" << cycle << ",\"ms\":" << win_ms << ",\"draft_ms\":" << draft_ms << ",\"step_ms\":" << wt.step_ms << ",\"finish_ms\":" << wt.finish_ms
                   << ",\"boundary_ms\":" << wt.boundary_ms << ",\"append_ms\":" << append_ms << ",\"device_ms\":" << s.device_ms
                   << ",\"engram_wait_ms\":" << s.engram_wait_seconds * 1e3 << ",\"engram_wait_first_ms\":" << s.engram_wait_first_seconds * 1e3
                   << ",\"engram_ms\":" << s.engram_seconds * 1e3 << ",\"engram_issue_ms\":" << s.engram_issue_seconds * 1e3
                   << ",\"engram_prefetched\":" << (s.engram_prefetched ? "true" : "false") << ",\"draft_dev_ms\":" << dtimes.device_ms
                   << ",\"draft_wall_ms\":" << dtimes.wall_ms << ",\"graph_captures\":" << s.graph_captures << ",\"lookups\":" << wt.st.lookups
                   << ",\"misses\":" << wt.st.misses << ",\"miss_layers\":" << wt.st.miss_layers << ",\"covered\":" << wt.st.covered << ",\"fetched\":" << wt.st.fetched
                   << ",\"landing_promoted\":" << wt.st.landing_promoted << ",\"disk_reads\":" << wt.st.disk_reads
                   << ",\"predict_k\":" << active_predict << ",\"predicted\":" << wt.st.predicted
                   << ",\"prefetched\":" << wt.st.prefetched << ",\"bank\":" << wt.st.ring << ",\"resurrected\":" << wt.st.resurrected
                   << ",\"stalled\":" << wt.st.stalled << ",\"evicted\":" << wt.st.evicted << ",\"writebacks\":" << wt.st.writebacks_done
                   << ",\"collected_mid\":" << wt.st.collected_mid << ",\"k\":" << k;
                os << ",\"wb_bytes\":" << wt.st.wb_issued_bytes << ",\"copy_ms\":" << wt.copy_ms;
                if (qual) os << qual_rows(rows, s);
                if (tier->winpf())
                    os << ",\"winpf\":{\"prior\":[" << wt.st.prior_issued << "," << wt.st.prior_used << "," << wt.st.prior_late << "," << wt.st.prior_reverted
                       << "],\"l1\":[" << wt.st.l1_issued << "," << wt.st.l1_used << "," << wt.st.l1_late << "," << wt.st.l1_reverted << "," << wt.st.l1_priced_out
                       << "," << wt.st.l1_skipped_ahead << "],\"budget_stops\":" << wt.st.prior_budget_stops << "}";
                if (census) {
                    if (shadow) {
                        if (shadow->rows) {
                            os << ",\"shadow_not_ready_by_depth\":[";
                            for (unsigned j = 0; j < shadow->rows; ++j) os << (j ? "," : "") << shadow->cold[j];
                            os << "],\"shadow_rows\":" << shadow->suggested
                               << ",\"shadow_service_ms\":" << shadow->prices.service;
                        }
                        cutter.observe(static_cast<unsigned>(rows.size()), a, win_ms,
                                       static_cast<double>(wt.st.disk_wait_ns) * 1e-6, wt.st.disk_reads);
                    }
                    census_records[wt.census_id].append_ms = append_ms;
                    os << ",\"cycle_prev_id\":";
                    if (prev_census_id != std::size_t(-1)) os << prev_census_id; else os << "null";
                    os << ",\"census\":";
                    census_records[wt.census_id].write(os, census_phases[wt.census_id]);
                    prev_census_id = wt.census_id;
                }
                os << "}";
                emit(os.str());
                prev_rows = static_cast<std::uint32_t>(rows.size());
                prev_counted = pos - begin >= warm;
                prev_kept = kept;
                prev_k = k;
                prev_a = a;
                prev_drafted = drafted;
                prev_captured = s.graph_captures != 0;
                prev_draft = draft_ms;
                if (native && tplan.three_tier && wt.st.lookups) {
                    // ExpertWindow only sums cold fractions. Uniform rates give
                    // the same sum for equal top-k without per-layer timelines.
                    const auto reads = wt.st.disk_reads + wt.st.landing_promoted;
                    if (budgeting) {
                        // This backend reports serviced reads including promoted landings.
                        const double wait_ms = static_cast<double>(wt.st.disk_wait_ns + wt.st.landing_wait_ns) * 1e-6;
                        if (rows.size() == 1) plain_verify_ms = wt.step_ms + wt.finish_ms + wt.boundary_ms;
                        miss_budget.observe({reads, wt.st.lookups, reads ? wait_ms / static_cast<double>(reads) : 0.0},
                                            static_cast<unsigned>(rows.size()), a, plain_verify_ms);
                    }
                    const double hit = std::max(0., 1. - static_cast<double>(reads) / wt.st.lookups);
                    std::fill(hits_by_layer.begin(), hits_by_layer.end(), hit);
                    controller.observe_native_io(hits_by_layer, wt.st.disk_read_bytes, wt.st.landing_promoted,
                                                 wt.st.disk_wait_ns + wt.st.landing_wait_ns);
                }
                wait_per_row_ms = static_cast<double>(wt.st.disk_wait_ns + wt.st.landing_wait_ns) * 1e-6 / static_cast<double>(rows.size());
                prev_verify = wt.step_ms + wt.finish_ms + wt.boundary_ms;
                prev_append = append_ms;
                prev_misses = wt.st.misses;
                prev_fetched = wt.st.fetched;
                prev_pref = wt.st.prefetched;
                prev_cov = wt.st.covered;
                prev_lookups = wt.st.lookups;
                next = after;
            }
            hinted_rows = 0;  // (no hint is left for a window that never runs: the bonus is hinted only if one follows)
            if (aborted) return next;  // a failed window is never credited (its gate fails)
            if (drafter && ddev != target_device) {
                DeviceScope ds(ddev);
                STRIX_CUDA_CHECK(cudaStreamSynchronize(drafter->stream()));  // the last window's vocabulary gathers: inside its cycle
            }
            p.wait_io();  // and its outstanding Engram reads (both arms drain them before their last timestamp)
            {
                const auto td = std::chrono::steady_clock::now();
                STRIX_CUDA_CHECK(cudaDeviceSynchronize());  // and the expert copies / write-backs still queued (both arms)
                if (census && prev_census_id != std::size_t(-1)) census_records[prev_census_id].cycle_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prev_t0).count();
                emit("{\"event\":\"terminal_drain\",\"phase\":\"" + phase + "\",\"drain_ms\":" +
                     std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count()) + "}");
            }
            credit(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prev_t0).count());  // the last window: to its end
            if (!controller_save.empty()) strix::ds41::dspark::write_survival_table(controller_save, controller.table());  // after the timing
            if (trace_out) trace_out.flush();
            return next;
        };
        const auto emit_route_stats = [&](const std::string& name) {
            if (!route_stats || !drafter) return;
            DeviceScope ds(ddev);
            const auto v = drafter->route_stats();
            std::ostringstream os;
            os << "{\"event\":\"route_stats\",\"phase\":\"" << name << "\",\"experts\":" << (v.size() / 3U) << ",\"counts\":[";
            for (std::size_t i = 0; i < v.size(); ++i) os << (i ? "," : "") << v[i];
            os << "]}";
            emit(os.str());
            drafter->clear_route_stats();
        };
        const auto spec_summary = [&](const std::string& name, const SpecTotals& t) {
            std::ostringstream os;
            os << "{\"event\":\"spec_summary\",\"phase\":\"" << name << "\",\"windows\":" << t.windows << ",\"committed\":" << t.committed
               << ",\"tok_per_window\":" << (t.windows ? static_cast<double>(t.committed) / t.windows : 0.0) << ",\"draft_runs\":" << t.draft_runs
               << ",\"lookups\":" << t.lookups << ",\"drafted\":" << t.drafted
               << ",\"accepted\":" << t.accepted << ",\"ms\":" << t.ms << ",\"tok_s\":" << (t.ms > 0 ? 1e3 * t.committed / t.ms : 0.0)
               << ",\"draft_ms\":" << t.draft_ms << ",\"verify_ms\":" << t.verify_ms << ",\"append_ms\":" << t.append_ms
               << ",\"misses_per_token\":" << (t.committed ? t.misses / t.committed : 0.0) << ",\"fetched\":" << t.fetched << ",\"prefetched\":" << t.prefetched
               << ",\"covered\":" << t.covered << "}";
            emit(os.str());
        };

        // the attention state of every layer after a phase, folded into one FNV (labels and order of state_hashes())
        const auto state_digest = [&]() {
            std::uint64_t h = 1469598103934665603ULL;
            for (const auto& [label, v] : p.state_hashes()) {
                for (const unsigned char ch : label) h = (h ^ ch) * 1099511628211ULL;
                for (int b = 0; b < 8; ++b) h = (h ^ ((v >> (8 * b)) & 0xffU)) * 1099511628211ULL;
            }
            return h;
        };
        std::uint64_t exact_digest = 0, exact_canonical = 0;
        std::uint32_t exact_end = 0;
        std::vector<std::uint64_t> smoke_ref;
        std::map<std::string, std::uint32_t> seen_phase;
        const CudaStepIo io0 = io;  // the step io right after setup: every request starts from it
        const auto drain_request_state = [&]() {
            p.wait_io();
            STRIX_CUDA_CHECK(cudaStreamSynchronize(p.step_stream()));
            if (drafter) {
                DeviceScope ds(ddev);
                STRIX_CUDA_CHECK(cudaStreamSynchronize(drafter->stream()));
            }
        };
        const auto import_request_state = [&]() {
            if (imported.position >= o.max_positions) usage("import exceeds context capacity");
            drain_request_state();
            if (fresh_chat) p.reset_sequence();
            else p.import_state(imported);
        };

        // Per-request reset (design notes), at a quiescent point (the previous request drained):
        // the tier knobs at their launch values, the step io, and every piece of app state a fresh process starts with.
        // The engine's sequence state is re-imported by every phase / chat (import_state), the drafter's by reset();
        // warm by design: the Engram record cache (the same bytes), the decode graphs (epoch_of), the expert placement.
        const auto reset_request_state = [&]() {
            drain_request_state();
            if (TierSite::can_set_sched()) tier->set_sched(wb_defer, flush_ready);
            spare_now = spares;
            tier->set_budgets(spares, pf_layer, pf_token);
            if (tier_test_hooks) tier->set_pressure(0, 0);
            {
                TierWinpf w = winpf_knobs;
                w.enable = false;
                tier->set_winpf(w);
            }
            hinted_rows = 0;
            p.set_decode_graphs(o.decode_graphs);
            io = io0;
            if (drafter && route_stats) {
                DeviceScope ds(ddev);
                drafter->clear_route_stats();
            }
            spec_out = nullptr;
            chat_plain.clear();
            chat_spec.clear();
            chat_spec_ref.clear();
            agg.clear();
            compared = matched = 0;
            ph_bank = ph_res = ph_mid = 0;
            last_t0 = {};
            have_last = prev_counted = false;
            prev_phase.clear();
            last_stream_fnv = 0;
            exact_digest = exact_canonical = 0;
            exact_end = 0;
            smoke_ref.clear();
            seen_phase.clear();
            failures = 0;
        };
        const auto packed_forward = [&](const std::vector<DecodeSlice>& layout,
                                        std::span<const unsigned> rows, bool capture, WindowTimes& wt) {
            io.draft_hidden = capture ? hidden_cap : nullptr;
            io.slices = layout;
            auto result = [&]() {
                if (rows.size() <= max_rows && o.decode_graphs) return run_window(rows, wt);
                // Beyond the demand bank use the native layer-wide union.
                auto wide = io;
                wide.moe_site = [&](const CudaMoeSite& site) { route_site(site, true); };
                wide.moe_site_graphs = false;
                wide.before_segments = {};
                wide.after_segments = {};
                const auto before = tier->span_stats();
                auto output = p.step(rows, wide);
                const auto after = tier->span_stats();
                wt.st.lookups = static_cast<unsigned>(after.lookups - before.lookups);
                wt.st.fetched = static_cast<unsigned>((after.upload_bytes - before.upload_bytes) / shape.expert_bytes());
                wt.st.disk_reads = (after.file_bytes - before.file_bytes) / shape.expert_bytes();
                wt.st.disk_wait_ns = after.read_ns - before.read_ns;
                wt.resident_ms = (after.resident_ns - before.resident_ns) / 1e6;
                return output;
            }();
            io.slices = {};
            return result;
        };
        struct BatchChat {
            std::string name;
            unsigned steps = 0;
            bool spec = false;
            std::vector<unsigned> output;
        };
        const auto batch_admit = [&](unsigned index, const std::string& name, unsigned chat, bool spec) {
            const auto& tokens = seqs.at(chat).second;
            const auto n = std::min(chat_prompt, static_cast<unsigned>(tokens.size()));
            if (!n || request_sampler || !image_file.empty() || (spec && (!drafter || ddev != target_device)))
                throw rs::RequestReject("packed chats require greedy text and same-device draft");
            BatchChat job{name, chat_steps, spec, {}};
            io.logits = false;
            import_request_state();
            io.draft_hidden = spec ? hidden_cap : nullptr;
            if (spec) {
                drafter->reset(p.position());
                drafter->set_vocabulary(strix::ds41::dspark::Vocab{});
            }
            job.output.push_back(ingest_prompt(tokens, n, spec, name, no_progress));
            p.seed_slot(index + 1);
            if (spec) drafter->save_slot(index);
            emit(R"({"event":"admit","name":)" + rs::json_str(name) + R"(,"slot":)" + std::to_string(index) + "}");
            return job;
        };
        const auto batch_step = [&](std::vector<std::optional<BatchChat>>& jobs, unsigned active) {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            std::vector<unsigned> rows;
            std::vector<DecodeSlice> layout;
            bool capture = false;
            std::vector<CudaDrafter::DraftRequest> draft_reqs;
            std::vector<std::uint32_t> anchors;
            for (unsigned i = 0; i < jobs.size(); ++i) {
                if (!jobs[i]) continue;
                auto& job = *jobs[i];
                const auto left = job.steps + 1U - static_cast<unsigned>(job.output.size());
                if (!left || (serving && job.output.back() == guard_tokenizer->eos_token())) continue;
                const auto n = job.spec ? std::min({dspark_rows(), batch_rows / active, left}) : 1U;
                layout.push_back({i + 1, n});
                anchors.push_back(job.output.back());
                capture |= job.spec;
                if (n > 1) draft_reqs.push_back({i, job.output.back(), n - 1U});
            }
            const auto drafts = draft_reqs.empty() ? std::vector<strix::ds41::dspark::Draft>{}
                                                   : drafter->draft_batch(draft_reqs);
            std::size_t draft_idx = 0;
            for (std::size_t k = 0; k < layout.size(); ++k) {
                rows.push_back(anchors[k]);
                if (layout[k].rows > 1) {
                    const auto& draft = drafts[draft_idx++];
                    for (unsigned j = 1; j < layout[k].rows; ++j) rows.push_back(draft.tokens[j]);
                }
            }
            if (rows.empty()) return;
            const auto verify = Clock::now();
            WindowTimes wt;
            const bool spec_pass = capture && rows.size() > layout.size();
            if (spec_pass) tier->set_spec_pass(static_cast<std::uint32_t>(rows.size()));
            const auto result = packed_forward(layout, rows, capture, wt);
            const auto commit = Clock::now();
            std::vector<std::uint8_t> accepted_mask;
            if (spec_pass) accepted_mask.assign(rows.size(), 0U);
            unsigned base = 0, committed = 0;
            for (auto slice : layout) {
                auto& job = *jobs[slice.slot - 1];
                unsigned kept = 0;
                do {
                    const auto token = result.tokens.at(base + kept);
                    job.output.push_back(token);
                    ++kept;
                    if (serving && token == guard_tokenizer->eos_token()) break;
                } while (kept < slice.rows && job.output.back() == rows[base + kept]);
                if (spec_pass)
                    for (unsigned r = 0; r < kept; ++r) accepted_mask[base + r] = 1U;
                p.commit_slice(slice, base, kept, job.output.back());
                if (job.spec && job.output.size() <= job.steps) {
                    drafter->load_slot(slice.slot - 1);
                    drafter->append_hidden_device(hidden_cap + std::size_t{base} * 3U * shape.hidden, kept,
                                                  hidden_map.p ? nullptr : p.step_stream());
                    drafter->save_slot(slice.slot - 1);
                }
                base += slice.rows;
                committed += kept;
            }
            if (spec_pass) tier->commit_spec_pass(static_cast<std::uint32_t>(rows.size()), accepted_mask.data());
            const auto end = Clock::now();
            using Ms = std::chrono::duration<double, std::milli>;
            double attn = 0, moe = 0, layers_ms = 0;
            for (const auto& layer : result.layers) {
                attn += layer.attention_ms;
                moe += layer.moe_ms;
                layers_ms += layer.total_ms;
            }
            std::ostringstream line;
            line << R"({"event":"batch","active":)" << active << R"(,"rows":)" << rows.size()
                 << R"(,"spec":)" << capture << R"(,"committed":)" << committed
                 << R"(,"ms":)" << Ms(end - start).count() << R"(,"draft_ms":)" << Ms(verify - start).count()
                 << R"(,"commit_ms":)" << Ms(end - commit).count() << R"(,"attn_ms":)" << attn
                 << R"(,"moe_ms":)" << moe << R"(,"other_layer_ms":)" << layers_ms - attn - moe
                 << R"(,"device_ms":)" << result.device_ms << R"(,"graphs":)" << result.graph_captures
                 << R"(,"lookups":)" << wt.st.lookups << R"(,"fetched":)" << wt.st.fetched
                 << R"(,"disk_reads":)" << wt.st.disk_reads << R"(,"disk_wait_ms":)" << wt.st.disk_wait_ns / 1e6
                 << R"(,"dma_ms":)" << wt.dma_ms << R"(,"resident_ms":)" << wt.resident_ms
                 << R"(,"stage_waits":)" << wt.st.disk_stage_waits << "}";
            emit(line.str());
        };
        const auto batch_finish = [&](const BatchChat& job, rs::Spool* spool) {
            if (job.output.size() <= job.steps && !(spool && job.output.back() == guard_tokenizer->eos_token())) return false;
            std::ostringstream line;
            line << R"({"event":"retire","name":)" << rs::json_str(job.name) << R"(,"rc":0,"tokens":[)";
            if (chat_ids || spool)
                for (unsigned j = 0; j < job.output.size(); ++j) line << (j ? "," : "") << job.output[j];
            line << "]}";
            if (spool) spool->finish(job.name, line.str());
            else emit(line.str());
            return true;
        };
        const auto run_request = [&]() {
        tier->set_policy(evict == "auto" ? 2U : evict == "scored" ? 1U : 0U);
        ++census_request;
        census_used = 0;
        census_last_t0 = {};
        if (census) {
            std::uint64_t prompt_hash = 14695981039346656037ULL;
            for (const auto v : imported.tokens)
                for (unsigned b = 0; b < 4; ++b) { const unsigned char byte = (v >> (8 * b)) & 255; prompt_hash = census_hash(&byte, 1, prompt_hash); }
            for (const auto& c : split(chats_arg, ',')) {
                const auto i = std::stoul(c);
                if (i >= seqs.size()) continue;
                const auto& ids = seqs[i].second;
                for (std::size_t j = 0; j < std::min<std::size_t>(chat_prompt, ids.size()); ++j) {
                    const auto v = ids[j];
                    for (unsigned b = 0; b < 4; ++b) { const unsigned char byte = (v >> (8 * b)) & 255; prompt_hash = census_hash(&byte, 1, prompt_hash); }
                }
            }
            std::ostringstream meta;
            meta << "{\"event\":\"census_request\",\"request_id\":" << census_request
                 << ",\"effective_config\":" << effective_config()
                 << ",\"trusted\":" << (trusted_slim ? "true" : "false") << ",\"binary_sha256\":\"" << census_binary_hash << "\",\"tierstream_archive_sha256\":\"" << STRIX_TIERSTREAM_SHA256
                 << "\",\"target_admitted_sha256\":\"" << target_sha256
                 << "\",\"draft_identity\":\"" << (census_draft_pinned ? "pinned-name-bytes" : "content") << "\",\"draft_sha256\":\"" << census_draft_hash
                 << "\",\"prompt_fnv1a64\":\"" << hex(prompt_hash)
                 << "\",\"context_position\":" << imported.position << ",\"context_digest\":\"" << hex(imported.digest())
                 << "\",\"allocations\":{\"target_arena_bytes\":" << tier->device_bytes() << ",\"target_driver_bytes\":" << p.device_bytes()
                 << ",\"draft_resident_bytes\":" << (drafter ? drafter->device_bytes() : 0) << ",\"target_driver\":" << p.describe() << "}}";
            emit(meta.str());
            // the chats this request runs (prompt capped at --chat-prompt), not every sequence of --seqs-file: sized by the
            // whole file the records reached ~1 GB of host memory and tripped --ram-total-gib at the request
            std::size_t capacity = 1;
            for (const auto& c : split(chats_arg, ',')) {
                const auto i = std::stoul(c);
                if (i < seqs.size()) capacity += std::min<std::size_t>(chat_prompt, seqs[i].second.size()) + chat_steps + 32;
            }
            capacity = (capacity + steps + 32) * std::max<std::size_t>(1, phases.size());
            census_records.resize(capacity);
            census_phases.resize(capacity);
            for (auto& phase : census_phases) phase.reserve(128);
        }
        if(!qual_dump.empty()) {
            if(!qual||!chat_logits)throw std::runtime_error("--qual-dump requires --qual --chat-logits");
            ordinary_rows.open(qual_dump);
        }
        for (const auto& ph : phases) {
            census_phase = ph;
            if (failures) break;  // a failed phase ends the run
            // weight IO so far (cumulative), before each phase and after the last: phase deltas show any fallback or
            // demotion that happened while measuring
            if (const auto io = p.weight_io_fields(); !io.empty())
                emit("{\"event\":\"weight_io\",\"before_phase\":" + rs::json_str(ph) + io + "}");
            const std::uint32_t occurrence = seen_phase[ph]++;  // repeated phases (bracketing) are summarised apart
            {  // Resolve window prefetch per phase, including explicit zero-K chat lookahead.
                TierWinpf w = winpf_knobs;
                w.enable = !winpf_off && !baseline_arena &&
                    (winpf_phase(ph) || !winpf_prior_file.empty() ||
                     ((disk_prefetch || winpf_on) && ph.starts_with("schats")));
                tier->set_winpf(w);
            }
            engram_check_on = engram_check_env && ph.find("chats") == std::string::npos;
            p.set_engram_check(engram_check_on);
            // window phases under pressure (wsmokep / wforcep): the free target lowered as smokep (smoke) or pressure (full
            // model) does, demand capped per window: banks, resurrections and mid-window collections must show
            const bool wpress = ph.rfind("wsmokep", 0) == 0 || ph.rfind("wforcep", 0) == 0;
            const auto window_pressure = [&](bool on) {
                if (!wpress) return;
                if (on) {
                    set_pressure(pressure_spares, pressure_free, pressure_recent);  // smoke: size the arena small with --arena-gib
                } else {
                    set_pressure(spares, 0, 0);
                }
            };
            if (common_http || user_slots > 1) {
                if (ph != "chats0" && ph != "schats0") usage("packed phases: chats0 or schats0");
                set_predict(0);
                const auto queue = split(chats_arg, ',');
                std::size_t cursor = 0;
                strix::serve::continuous_slots<BatchChat>(user_slots,
                    [&](unsigned i, unsigned) -> std::optional<BatchChat> {
                        if (cursor == queue.size()) return {};
                        const auto id = queue[cursor++];
                        return batch_admit(i, ph + "-" + id, static_cast<unsigned>(std::stoul(id)), ph == "schats0");
                    }, batch_step, [&](unsigned, const BatchChat& job) { return batch_finish(job, nullptr); });
                io.draft_hidden = nullptr;
                const auto counters = tier->tier3_json();
                if (!counters.empty()) emit(R"({"event":"batch_tier",)" + counters + "}");
                continue;
            }
            if (ph.rfind("gsmoke", 0) == 0) {
                // the capture inside graphs: pass 1 eager (capture always on, into A) records every window's captured rows;
                // pass 2 with graphs replays the same windows with the capture off / into A / into B, each (rows,
                // destination) three times in a row (eager warm-up, capture, replay): every captured row equals pass 1, the
                // destinations not targeted keep their canary pattern, the guard regions around A and B stay intact, and
                // the output streams equal the smoke phase's hashes in both passes
                if (smoke_ref.empty()) throw std::runtime_error("gsmoke needs an earlier smoke phase (its hashes)");
                if (!o.decode_graphs || o.stream_hashes) throw std::runtime_error("gsmoke needs decode graphs");
                set_predict(static_cast<std::uint32_t>(std::stoul(ph.substr(6))));
                const std::uint32_t H = shape.hidden;
                const std::size_t body = std::size_t{8} * 3U * H, guard = 4096;
                // destination B: portable mapped pinned host memory with STRIX_DS41_REPLICA_MAPPED_HIDDEN=1 (the cross-GPU capture)
                const std::size_t total = guard + body + guard;
                DeviceBuffer<float> dst_a(total), dst_b_dev(force_mapped ? 0 : total);
                HostRows dst_b_map;
                DecodeGraphReset graph_reset{p};
                if (force_mapped)
                    STRIX_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dst_b_map.p), total * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
                float* const pa = dst_a.get();
                float* const pb = force_mapped ? dst_b_map.p : dst_b_dev.get();
                const float canary = __builtin_bit_cast(float, 0x7fc0beefU);
                const std::vector<float> fill(total, canary);
                const auto paint = [&](float* b) { STRIX_CUDA_CHECK(cudaMemcpy(b, fill.data(), total * sizeof(float), cudaMemcpyDefault)); };
                const auto download = [&](const float* b) {
                    std::vector<float> v(total);
                    STRIX_CUDA_CHECK(cudaMemcpy(v.data(), b, total * sizeof(float), cudaMemcpyDefault));
                    return v;
                };
                const auto intact = [&](const float* b, bool whole) {
                    const auto v = download(b);
                    for (std::size_t i = 0; i < v.size(); ++i) {
                        if (!whole && i >= guard && i < guard + body) continue;
                        if (__builtin_bit_cast(std::uint32_t, v[i]) != 0x7fc0beefU) return false;
                    }
                    return true;
                };
                struct Combo { std::uint32_t rows; int dest; };  // dest 0 off, 1 A, 2 B
                const std::vector<Combo> combos{{6, 0}, {6, 1}, {6, 2}, {2, 0}, {2, 1}, {2, 2}, {6, 1}, {2, 2}};
                std::vector<std::vector<float>> ref_rows;
                std::uint32_t rows_same = 0, rows_all = 0, cap_same = 0, cap_rows = 0, canary_ok = 0, canary_checks = 0, windows = 0;
                for (int pass = 0; pass < 2; ++pass) {
                    p.set_decode_graphs(pass == 1);
                    paint(pa);
                    paint(pb);
                    import_request_state();
                    const std::uint32_t P0 = p.position(), end = P0 + steps;
                    std::uint32_t w = 0;
                    while (p.position() < end) {
                        const std::uint32_t pos = p.position();
                        const auto& cb = combos[(w / 3U) % combos.size()];
                        const std::uint32_t R = std::min(cb.rows, end - pos);
                        const int dest = pass == 0 ? 1 : cb.dest;
                        float* const target = dest == 1 ? pa : dest == 2 ? pb : nullptr;
                        if (pass == 1) {  // the destinations this window must not touch: canary pattern
                            if (dest != 1) paint(pa);
                            if (dest != 2) paint(pb);
                        }
                        io.draft_hidden = target ? target + guard : nullptr;
                        io.draft_hidden_first = 0;
                        std::vector<std::uint32_t> rows;
                        for (std::uint32_t j = 0; j < R; ++j) rows.push_back(ref.at(pos + j).fed);
                        WindowTimes wt;
                        (void)run_window(rows, wt);
                        for (std::uint32_t j = 0; j < R; ++j) {
                            rows_same += row_fnv(j) == smoke_ref.at(pos + j - P0) ? 1U : 0U;
                            ++rows_all;
                        }
                        if (target) {
                            const auto v = download(target);
                            std::vector<float> got(v.begin() + static_cast<std::ptrdiff_t>(guard), v.begin() + static_cast<std::ptrdiff_t>(guard + std::size_t{R} * 3U * H));
                            if (pass == 0) {
                                ref_rows.push_back(std::move(got));
                            } else {
                                cap_same += std::memcmp(got.data(), ref_rows.at(w).data(), got.size() * 4U) == 0 ? 1U : 0U;
                                ++cap_rows;
                            }
                        }
                        if (pass == 1) {
                            canary_ok += (dest == 1 || intact(pa, true)) && (dest == 2 || intact(pb, true)) && intact(pa, false) && intact(pb, false) ? 1U : 0U;
                            ++canary_checks;
                        }
                        p.commit_window(R, rows.back());
                        if (census && census_used) census_records[census_used - 1].committed = R;
                        prefetch_ref_row0();
                        ++w;
                    }
                    windows = w;
                }
                p.set_decode_graphs(true);
                io.draft_hidden = nullptr;
                io.draft_hidden_first = ~0U;
                const bool ok = rows_same == rows_all && rows_all == 2U * steps && cap_same == cap_rows && cap_rows > 0 && canary_ok == canary_checks;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"windows\":" + std::to_string(windows) + ",\"rows_same_as_smoke\":\"" +
                     std::to_string(rows_same) + "/" + std::to_string(rows_all) + "\",\"graph_captures_equal_eager\":\"" + std::to_string(cap_same) + "/" +
                     std::to_string(cap_rows) + "\",\"canaries\":\"" + std::to_string(canary_ok) + "/" + std::to_string(canary_checks) + "\",\"pass\":" +
                     (ok ? "true" : "false") + "}");
                if (!ok) { ++failures; break; }
            } else if (ph.rfind("csmoke", 0) == 0) {
                // the drafter-input capture (layers 0..2 here) against the raw layer inputs: the captured rows equal the
                // host formula of the raw streams, the raw input of layers 1 and 2 equals the step's own stream hash after
                // layers 0 and 1 (eager steps, last row), and the output streams equal the smoke phase's hashes with the
                // capture on and off (windows R = 1..max_rows sequentially, every row committed, capture on in odd windows)
                if (smoke_ref.empty()) throw std::runtime_error("csmoke needs an earlier smoke phase (its hashes)");
                set_predict(static_cast<std::uint32_t>(std::stoul(ph.substr(6))));
                ph_bank = ph_res = ph_mid = 0;
                import_request_state();
                const std::uint32_t P0 = p.position(), end = P0 + steps, H = shape.hidden;
                std::uint32_t windows = 0, rows_same = 0, rows_all = 0, cap_rows = 0, cap_same = 0, link_ok = 0, links = 0;
                while (p.position() < end) {
                    const std::uint32_t pos = p.position(), R = std::min(1U + windows % max_rows, end - pos);
                    const bool on = (windows % 2U) == 1U;
                    io.draft_hidden = on ? hidden_cap : nullptr;
                    io.draft_hidden_first = 0;
                    io.draft_hidden_raw = on ? hidden_raw.get() : nullptr;
                    std::vector<std::uint32_t> rows;
                    for (std::uint32_t j = 0; j < R; ++j) rows.push_back(ref.at(pos + j).fed);
                    WindowTimes wt;
                    const auto s = run_window(rows, wt);
                    for (std::uint32_t j = 0; j < R; ++j) {
                        rows_same += row_fnv(j) == smoke_ref.at(pos + j - P0) ? 1U : 0U;
                        ++rows_all;
                    }
                    if (on) {
                        std::vector<float> hid(std::size_t{R} * 3U * H), raw(std::size_t{R} * 3U * 4U * H);
                        STRIX_CUDA_CHECK(cudaMemcpy(hid.data(), hidden_cap, hid.size() * 4U, cudaMemcpyDefault));
                        STRIX_CUDA_CHECK(cudaMemcpy(raw.data(), hidden_raw.get(), raw.size() * 4U, cudaMemcpyDeviceToHost));
                        for (std::uint32_t j = 0; j < R; ++j) {
                            const float* rr = raw.data() + std::size_t{j} * 3U * 4U * H;
                            const auto want = strix::ds41::dspark::main_hidden_row(std::span<const float>(rr, 4U * H), std::span<const float>(rr + 4U * H, 4U * H),
                                                                                  std::span<const float>(rr + 8U * H, 4U * H));
                            cap_same += std::memcmp(want.data(), hid.data() + std::size_t{j} * 3U * H, want.size() * 4U) == 0 ? 1U : 0U;
                            ++cap_rows;
                        }
                        // the last row's raw input of layers 1 and 2 = its stream after layers 0 and 1 (the step's hashes)
                        const float* last = raw.data() + std::size_t{R - 1U} * 3U * 4U * H;
                        for (std::uint32_t l = 1; l <= 2U && l <= s.stream_hashes.size(); ++l) {
                            std::uint64_t h = 14695981039346656037ULL;  // the driver's FNV-1a basis (the app's row hash uses its own)
                            const auto* bytes = reinterpret_cast<const unsigned char*>(last + std::size_t{l} * 4U * H);
                            for (std::size_t i = 0; i < std::size_t{4} * H * 4U; ++i) h = (h ^ bytes[i]) * 1099511628211ULL;
                            link_ok += h == s.stream_hashes[l - 1U] ? 1U : 0U;
                            ++links;
                        }
                    }
                    p.commit_window(R, rows.back());
                    if (census && census_used) census_records[census_used - 1].committed = R;
                    prefetch_ref_row0();
                    ++windows;
                }
                io.draft_hidden = nullptr;
                io.draft_hidden_raw = nullptr;
                io.draft_hidden_first = ~0U;
                const bool ok = rows_same == rows_all && rows_all == steps && cap_same == cap_rows && cap_rows > 0 && link_ok == links && links > 0;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"windows\":" + std::to_string(windows) + ",\"rows_same_as_smoke\":\"" +
                     std::to_string(rows_same) + "/" + std::to_string(rows_all) + "\",\"captured_rows_exact\":\"" + std::to_string(cap_same) + "/" +
                     std::to_string(cap_rows) + "\",\"raw_vs_stream_hashes\":\"" + std::to_string(link_ok) + "/" + std::to_string(links) + "\",\"pass\":" +
                     (ok ? "true" : "false") + "}");
                if (!ok) { ++failures; break; }
            } else if (ph.rfind("wsmoke", 0) == 0) {
                // windows of every (rows, kept) pair on the output streams: each kept row equals the smoke phase's hash
                if (smoke_ref.empty()) throw std::runtime_error("wsmoke needs an earlier smoke phase (its hashes)");
                set_predict(static_cast<std::uint32_t>(std::stoul(ph.substr(wpress ? 7 : 6))));
                io.draft_hidden = nullptr;
                ph_bank = ph_res = ph_mid = 0;
                window_pressure(true);
                import_request_state();
                const std::uint32_t P0 = p.position(), end = P0 + steps;
                WindowSchedule sched(max_rows);
                std::uint32_t same = 0, rows_checked = 0, windows = 0;
                while (p.position() < end) {
                    const std::uint32_t pos = p.position();
                    auto [R, kept] = sched.next();
                    R = std::min(R, end - pos);
                    kept = std::min(kept, R);
                    std::vector<std::uint32_t> rows;
                    for (std::uint32_t j = 0; j < R; ++j) {
                        const auto it = ref.find(pos + j);
                        if (it == ref.end()) throw std::runtime_error("wsmoke: the reference log has no token for this position");
                        rows.push_back(j < kept ? it->second.fed : (it->second.fed + 1U) % 129280U);  // rejected rows: wrong tokens
                    }
                    WindowTimes wt;
                    const auto ws = run_window(rows, wt);
                    std::ostringstream os;
                    os << "{\"event\":\"" << ph << "\",\"pos\":" << pos << ",\"rows\":" << R << ",\"kept\":" << kept
                       << ",\"engram_prefetched\":" << (ws.engram_prefetched ? 1 : 0) << ",\"engram_checked\":" << ws.engram_checked << ",\"same\":[";
                    for (std::uint32_t j = 0; j < kept; ++j) {
                        const bool ok = row_fnv(j) == smoke_ref.at(pos + j - P0);
                        same += ok ? 1U : 0U;
                        ++rows_checked;
                        os << (j ? "," : "") << (ok ? 1 : 0);
                    }
                    os << "],\"misses\":" << wt.st.misses << ",\"bank\":" << wt.st.ring << ",\"step_ms\":" << wt.step_ms << "}";
                    emit(os.str());
                    p.commit_window(kept, rows[kept - 1U]);
                    if (census && census_used) census_records[census_used - 1].committed = kept;  // no head: the next row's token is the reference's
                    prefetch_ref_row0();
                    ++windows;
                }
                window_pressure(false);
                const bool rare = !wpress || (ph_bank > 0 && ph_res > 0 && ph_mid > 0);
                const bool ok = same == rows_checked && rows_checked == steps && rare;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"windows\":" + std::to_string(windows) + ",\"rows_checked\":" +
                     std::to_string(rows_checked) + ",\"same_as_smoke\":" + std::to_string(same) + ",\"bank\":" + std::to_string(ph_bank) +
                     ",\"resurrected\":" + std::to_string(ph_res) + ",\"collected_mid\":" + std::to_string(ph_mid) + ",\"pass\":" + (ok ? "true" : "false") + "}");
                if (!ok) { ++failures; break; }
            } else if (ph.rfind("smoke", 0) == 0) {
                const bool pressure = ph.rfind("smokep", 0) == 0;
                set_predict(static_cast<std::uint32_t>(std::stoul(ph.substr(pressure ? 6 : 5))));
                if (pressure) set_pressure(pressure_spares, pressure_free, pressure_recent);  // the arena is fixed at open: size it with --arena-gib
                ph_bank = ph_res = ph_mid = 0;
                import_request_state();
                have_last = false;
                std::vector<std::uint64_t> hs;
                for (std::uint32_t i = 0; i < steps; ++i) {
                    const auto it = ref.find(p.position());
                    if (it == ref.end()) throw std::runtime_error("smoke: the reference log has no token for this position");
                    (void)do_step({it->second.fed}, ph + "#" + std::to_string(occurrence), i, i >= warm, false);
                    if (i == 0U && ::strix::levers::raw("STRIX_DSRTX_STEP0_STATE")) {  // diagnostic: the attention state of every layer after step 0
                        std::string line = "{\"event\":\"state0\",\"phase\":\"" + ph + "\"";
                        for (const auto& [label, v] : p.state_hashes()) line += ",\"" + label + "\":\"" + hex(v) + "\"";
                        emit(line + "}");
                    }
                    hs.push_back(last_stream_fnv);
                }
                if (pressure) set_pressure(spares, 0, 0);
                std::uint32_t same = 0;
                if (smoke_ref.empty()) smoke_ref = hs;
                for (std::size_t i = 0; i < hs.size(); ++i) same += hs[i] == smoke_ref[i] ? 1U : 0U;
                const bool rare = !pressure || (ph_bank > 0 && ph_res > 0 && ph_mid > 0);
                const bool ok = same == steps && rare;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"steps\":" + std::to_string(steps) + ",\"same_as_first\":" + std::to_string(same) +
                     ",\"bank\":" + std::to_string(ph_bank) + ",\"resurrected\":" + std::to_string(ph_res) + ",\"collected_mid\":" + std::to_string(ph_mid) +
                     ",\"pass\":" + (ok ? "true" : "false") + "}");
                if (!ok) { ++failures; break; }
            } else if (ph.rfind("exact", 0) == 0 || ph.rfind("pressure", 0) == 0) {
                const bool pressure_phase = ph.rfind("pressure", 0) == 0;  // pressure / pressure<K>
                const std::uint32_t k = pressure_phase ? (ph.size() > 8 ? static_cast<std::uint32_t>(std::stoul(ph.substr(8))) : 0U)
                                                       : static_cast<std::uint32_t>(std::stoul(ph.substr(5)));
                io.logits = true;  // the gates compare logits FNV
                set_predict(k);
                if (pressure_phase) set_pressure(pressure_spares, pressure_free, pressure_recent);
                compared = matched = 0;
                ph_bank = ph_res = ph_mid = 0;
                import_request_state();
                have_last = false;
                std::uint32_t next = imported.next_token;
                for (std::uint32_t i = 0; i < steps; ++i) {
                    next = do_step({next}, ph + "#" + std::to_string(occurrence), i, i >= warm, true);
                    if (matched != compared) break;  // stop at the first mismatch (the gate fails on compared != steps)
                }
                if (pressure_phase) set_pressure(spares, 0, 0);
                // the attention state after the phase: the same in every exact phase (bits independent of residency)
                const std::uint64_t dg = state_digest();
                const bool digest_ok = exact_digest == 0 || dg == exact_digest;
                if (exact_digest == 0) exact_digest = dg;
                {
                    const auto cs = p.export_state();
                    const std::uint64_t cd = cs.digest();
                    if (exact_canonical == 0) { exact_canonical = cd; exact_end = cs.position; }
                    emit("{\"event\":\"canonical\",\"phase\":\"" + ph + "\",\"position\":" + std::to_string(cs.position) + ",\"next_token\":" +
                         std::to_string(cs.next_token) + ",\"digest\":\"" + hex(cd) + "\",\"same\":" + (cd == exact_canonical ? "true" : "false") + "}");
                    if (cd != exact_canonical) {
                        ++failures;
                        break;
                    }
                }
                const bool rare = !pressure_phase || (ph_bank > 0 && ph_res > 0 && ph_mid > 0);
                const bool ok = steps >= kQualifySteps && compared == steps && matched == steps && digest_ok && rare;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"steps\":" + std::to_string(steps) + ",\"compared\":" + std::to_string(compared) +
                     ",\"matched\":" + std::to_string(matched) + ",\"state_digest\":\"" + hex(dg) + "\",\"digest_same\":" + (digest_ok ? "true" : "false") +
                     ",\"bank\":" + std::to_string(ph_bank) + ",\"resurrected\":" + std::to_string(ph_res) + ",\"collected_mid\":" + std::to_string(ph_mid) +
                     ",\"pass\":" + (ok ? "true" : "false") + "}");
                if (!ok) {
                    ++failures;
                    break;  // later phases would not be trustworthy
                }
            } else if (ph.rfind("wforce", 0) == 0 || ph.rfind("spec", 0) == 0) {
                // exact windows: wforce = every (rows, kept) pair with wrong tokens after the kept rows; spec = the drafter's
                const bool forced = ph[0] == 'w';
                const std::uint32_t k = static_cast<std::uint32_t>(std::stoul(ph.substr(forced ? (wpress ? 7 : 6) : 4)));
                window_pressure(true);
                io.logits = true;
                io.draft_hidden = forced ? nullptr : hidden_cap;
                set_predict(k);
                compared = matched = 0;
                ph_bank = ph_res = ph_mid = 0;
                import_request_state();
                std::uint32_t next = imported.next_token;
                const std::uint32_t P0 = p.position(), end = P0 + steps;
                std::uint32_t windows = 0;
                if (forced) {
                    WindowSchedule sched(max_rows);
                    while (p.position() < end) {
                        const std::uint32_t pos = p.position();
                        auto [R, kept] = sched.next();
                        R = std::min(R, end - pos);
                        kept = std::min(kept, R);
                        std::vector<std::uint32_t> rows{next};
                        for (std::uint32_t j = 1; j < R; ++j) {
                            const auto it = ref.find(pos + j);
                            if (it == ref.end()) throw std::runtime_error("wforce: the reference log has no token for this position");
                            rows.push_back(j < kept ? it->second.fed : (it->second.fed + 1U) % 129280U);
                        }
                        WindowTimes wt;
                        if (R > 1U) tier->set_spec_pass(R);
                        const auto s = run_window(rows, wt);
                        if (R > 1U) tier->commit_spec_pass(kept);
                        std::ostringstream os;
                        os << "{\"event\":\"" << ph << "\",\"pos\":" << pos << ",\"rows\":" << R << ",\"kept\":" << kept << ",\"match\":[";
                        bool all = true;
                        for (std::uint32_t j = 0; j < kept; ++j) all = compare_row(pos + j, rows[j], s, j, os) && all;
                        os << "],\"misses\":" << wt.st.misses << ",\"bank\":" << wt.st.ring << ",\"step_ms\":" << wt.step_ms << ",\"device_ms\":" << s.device_ms;
                        if (qual) os << qual_rows(rows, s);
                        os << "}";
                        emit(os.str());
                        if (!all) break;  // stop at the first mismatch (the gate fails on compared != steps)
                        next = s.tokens.at(kept - 1U);
                        p.commit_window(kept, next);
                        if (census && census_used) census_records[census_used - 1].committed = kept;
                        prefetch_row0(next);
                        ++windows;
                    }
                } else {
                    {
                        DeviceScope ds(ddev);
                        drafter->reset(P0);
                        if (draft_vocab != "full") {
                            const auto choice = strix::ds41::dspark::choose_vocabulary(draft_vocab, std::vector<std::uint32_t>{next});
                            drafter->set_vocabulary(choice.vocabulary);
                        } else {
                            drafter->set_vocabulary(strix::ds41::dspark::Vocab{});
                        }
                    }
                    fresh_controller(true);
                    costs = seeded ? *seed_costs : strix::ds41::dspark::WindowController::Costs{};
                    controller.set_costs(costs);
                    draft_samples = extra_samples = 0;
                    SpecTotals tot;
                    next = speculate(next, steps, ph, true, tot);
                    windows = tot.windows;
                    spec_summary(ph, tot);
                    emit_route_stats(ph);
                }
                // the attention state at the same end position as the exact phases: the same digests (attention pieces, and
                // the canonical export: pieces + tokens + position + next token)
                const std::uint64_t dg = state_digest();
                const bool digest_ok = exact_digest == 0 || dg == exact_digest;
                if (exact_digest == 0) exact_digest = dg;
                const auto cs = p.export_state();
                const std::uint64_t cd = cs.digest();
                const bool canon_ok = exact_canonical == 0 ? true : cd == exact_canonical && cs.position == exact_end;
                emit("{\"event\":\"canonical\",\"phase\":\"" + ph + "\",\"position\":" + std::to_string(cs.position) + ",\"next_token\":" +
                     std::to_string(cs.next_token) + ",\"digest\":\"" + hex(cd) + "\",\"same\":" + (canon_ok ? "true" : "false") + "}");
                window_pressure(false);
                const bool rare = !wpress || (ph_bank > 0 && ph_res > 0 && ph_mid > 0);
                const bool ok = compared == steps && matched == steps && p.position() == end && digest_ok && canon_ok && rare;
                emit("{\"event\":\"gate\",\"phase\":\"" + ph + "\",\"steps\":" + std::to_string(steps) + ",\"windows\":" + std::to_string(windows) +
                     ",\"compared\":" + std::to_string(compared) + ",\"matched\":" + std::to_string(matched) + ",\"state_digest\":\"" + hex(dg) +
                     "\",\"digest_same\":" + (digest_ok ? "true" : "false") + ",\"bank\":" + std::to_string(ph_bank) + ",\"resurrected\":" +
                     std::to_string(ph_res) + ",\"collected_mid\":" + std::to_string(ph_mid) + ",\"pass\":" + (ok ? "true" : "false") + "}");
                io.draft_hidden = nullptr;
                if (!ok) {
                    ++failures;
                    break;
                }
            } else if (ph.rfind("schats", 0) == 0) {
                // speculative chats: the prompt in windows of max_rows rows (all committed, drafter appended), then
                // speculative decoding of chat_steps tokens (timing; one JSON line per window)
                io.logits = chat_logits;
                io.draft_hidden = drafter ? hidden_cap : nullptr;
                auto kb = ph.substr(6);
                const std::uint32_t run_fixed = fixed_drafts;  // --window, restored after the phase
                if (const auto fpos = kb.find('f'); fpos != std::string::npos) {  // f<N>: N fixed drafts in this phase (R = N + 1)
                    fixed_drafts = static_cast<std::uint32_t>(std::stoul(kb.substr(fpos + 1)));
                    kb.erase(fpos);
                }
                const auto bpos = kb.find('b');
                const auto phase_k = static_cast<std::uint32_t>(std::stoul(kb.substr(0, bpos)));
                const bool lookahead = native && ((disk_prefetch && tplan.three_tier) ||
                                                  (winpf_on && tier->winpf()));
                set_predict(!phase_k && lookahead ? predict : phase_k);
                tier->set_budgets(spares, bpos == std::string::npos ? pf_layer : static_cast<std::uint32_t>(std::stoul(kb.substr(bpos + 1))), pf_token);
                for (const auto& c : split(chats_arg, ',')) {
                    const auto& sq = seqs.at(std::stoul(c));
                    import_request_state();
                    const auto parts = split(sq.first, ':');
                    const std::string name = ph + "#" + std::to_string(occurrence) + "-" + c + "-" + (parts.size() > 1 ? parts[1] : std::string("x"));
                    census_phase = name;
                    const std::uint32_t P = std::min<std::uint32_t>(chat_prompt, static_cast<std::uint32_t>(sq.second.size()));
                    if (drafter) {
                        DeviceScope ds(ddev);
                        drafter->reset(p.position());
                        if (draft_vocab != "full") {
                            const std::vector<std::uint32_t> prompt(sq.second.begin(), sq.second.begin() + P);
                            const auto choice = strix::ds41::dspark::choose_vocabulary(draft_vocab, prompt);
                            drafter->set_vocabulary(choice.vocabulary);
                            drafter->add_vocabulary(prompt);
                        } else {
                            drafter->set_vocabulary(strix::ds41::dspark::Vocab{});
                        }
                    }
                    if (request_sampler) {
                        request_sampler->begin_chat(std::span(sq.second).first(P));
                        request_sampler->target.history.reset();
                        if (guard_requested && starts_thinking(sq.second))
                            request_sampler->target.history = fresh_guard(chat_steps);
                    }
                    const auto next = ingest_prompt(sq.second, P, drafter != nullptr, name, no_progress,
                                                    request_sampler ? &*request_sampler : nullptr);
                    if (request_sampler) {
                        io.logits = true;
                        io.logits_last_row = false;
                    }
                    if (controller_scope == "chat") {  // every chat from a fresh controller (an R6 -> R2 sweep each)
                        fresh_controller(!controller_prior_alt || occurrence % 4U == 1U || occurrence % 4U == 2U);  // --controller-prior-alt: A B B A
                        costs = seeded ? *seed_costs : strix::ds41::dspark::WindowController::Costs{};
                        draft_samples = extra_samples = 0;
                        controller.set_costs(costs);
                    }
                    SpecTotals tot;
                    // every speculative arm keeps its own vector (probe, fixed and controller arms of one K and occurrence
                    // no longer overwrite each other), compared with the plain chat of the same K, occurrence and index
                    const std::string arm_key = ph + "#" + std::to_string(occurrence) + "-" + c;
                    chat_spec_ref[arm_key] = kb.substr(0, bpos) + "#" + std::to_string(occurrence) + "-" + c;
                    auto& outv = chat_spec[arm_key];
                    outv.assign(1, next);  // the prompt's greedy token, then one output per committed row
                    spec_out = &outv;
                    std::optional<strix::spec::CohortDraftArms> arms;
                    if (!request_sampler && phases_arg == "auto" && !(hybrid_on && drafter && !fixed_drafts)) {
                        constexpr auto capacity = strix::ds41::dspark::lookup_capacity;
                        arms.emplace(drafter != nullptr, capacity);
                        const auto history = std::span<const std::uint32_t>(imported.tokens);
                        arms->commit(history.last(std::min<std::size_t>(history.size(), capacity)));
                        arms->commit(std::span<const std::uint32_t>(sq.second).first(P));
                        arms->commit(std::span(&next, 1U));
                    }
                    (void)speculate(next, chat_steps, name, false, tot, arms ? &*arms : nullptr,
                                    std::span<const std::uint32_t>(sq.second).first(P));
                    spec_out = nullptr;
                    if (request_sampler && guard_requested) {
                        const auto* guard = static_cast<const strix::serve::ThinkingLoopGuard*>(request_sampler->target.history.get());
                        emit("{\"event\":\"thinking\",\"closure_reason\":" +
                             rs::json_str(guard ? guard->closure_reason() : "off") + "}");
                    }
                    // fail fast: this speculative chat against its plain arm when that ran already
                    if (const auto* b = canonical_chat(c); !request_sampler && b && !same_tokens(*b, outv)) {
                        emit("{\"event\":\"chat_tokens_early\",\"chat\":\"" + c + "\",\"pass\":false}");
                        ++failures;
                        break;
                    }
                    qual_chat_end("spec:" + arm_key, name, outv);
                    spec_summary(name, tot);
                    if (prompt_timing) {
                        const auto counters = tier->tier3_json();
                        if (!counters.empty()) emit("{\"event\":\"spec_tier_total\"," + counters + "}");
                    }
                    emit_route_stats(name);
                }
                fixed_drafts = run_fixed;
                io.draft_hidden = nullptr;
            } else {
                // chats<K>[b<B>]: K predicted experts per layer, at most B prefetch copies per layer (default --prefetch-layer)
                io.logits = chat_logits;  // the sampled path enables final-row readback on decision rows below
                io.logits_last_row = false;
                auto* sampler = request_sampler ? &*request_sampler : nullptr;
                const bool dphase = ph[0] == 'd';  // dchats: an alias of chats (the timeline always has dma_ms)
                const auto kb = ph.substr(dphase ? 6 : 5);
                const auto bpos = kb.find('b');
                const auto phase_k = static_cast<std::uint32_t>(std::stoul(kb.substr(0, bpos)));
                set_predict(!phase_k && native && disk_prefetch && tplan.three_tier ? predict : phase_k);
                const std::uint32_t budget = bpos == std::string::npos ? pf_layer : static_cast<std::uint32_t>(std::stoul(kb.substr(bpos + 1)));
                tier->set_budgets(spares, budget, pf_token);
                for (const auto& c : split(chats_arg, ',')) {
                    const auto& sq = seqs.at(std::stoul(c));
                    import_request_state();
                    have_last = false;
                    const auto parts = split(sq.first, ':');
                    const std::string name = ph + "#" + std::to_string(occurrence) + "-" + c + "-" + (parts.size() > 1 ? parts[1] : std::string("x"));
                    census_phase = name;
                    const std::uint32_t P = std::min<std::uint32_t>(chat_prompt, static_cast<std::uint32_t>(sq.second.size()));
                    if (sampler) sampler->begin_chat(std::span(sq.second).first(P));
                    if (guard_requested) {
                        sampler->target.history.reset();
                        if (starts_thinking(sq.second)) sampler->target.history = fresh_guard(chat_steps);
                    }
                    std::uint32_t next = 0;
                    if (!image_file.empty() || max_rows > 1U || (wide_prefill && !census && P > max_rows)) {
                        next = ingest_prompt(sq.second, P, false, name, no_progress, sampler);
                    } else {
                        const OnflyPromptScope onfly_prompt{p};  // --dense-nvfp4-onfly=keep: prompt rows on the Q8_0 forms
                        for (std::uint32_t at = 0; at < P; ++at) {
                            const bool sample_row = sampler && at + 1U == P;
                            if (sampler) {
                                io.logits = chat_logits;
                                io.logits_last_row = !chat_logits && sample_row;
                            }
                            next = do_step({sq.second[at]}, name + "-prompt", at, false, false, sample_row ? sampler : nullptr);
                        }
                        if (sampler) prefetch_row0(next);
                    }
                    if (sampler) {
                        io.logits = chat_logits;
                        io.logits_last_row = !chat_logits;
                        if (sampler->target.history && !sampler->plan.penalties().active())
                            io.transform_last_row = [sampler](float* row, unsigned vocab, cudaStream_t stream) {
                                strix::patch_cuda_logits_row(row, vocab, stream, sampler->target.history->patch());
                            };
                    }
                    auto& outv = chat_plain[kb.substr(0, bpos) + "#" + std::to_string(occurrence) + "-" + c];
                    outv.assign(1, next);  // the prompt's next token, then one output per step
                    for (std::uint32_t i = 0; i < chat_steps; ++i) {
                        if (wb_alt && i % wb_alt == 0U) {  // from the next boundary: no evictions (0) or the normal target
                            spare_now = (i / wb_alt) % 2U ? 0U : spares;
                            tier->set_budgets(spare_now, budget, pf_token);
                        }
                        next = do_step({next}, name, i, i >= warm, false, sampler);
                        if (sampler && i + 1U < chat_steps) prefetch_row0(next);
                        outv.push_back(next);
                    }
                    if (guard_requested) {
                        const auto* guard = static_cast<const strix::serve::ThinkingLoopGuard*>(sampler->target.history.get());
                        emit("{\"event\":\"thinking\",\"closure_reason\":" +
                             rs::json_str(guard ? guard->closure_reason() : "off") + "}");
                    }
                    io.transform_last_row = {};
                    if (wb_alt) {
                        spare_now = spares;
                        tier->set_budgets(spares, budget, pf_token);
                    }
                    // the last step's full cycle (its start to now): the step lines carry the previous step's cycle only
                    {
                        p.wait_io();  // the last step's Engram prefetch (both arms drain it before their last timestamp)
                        const auto td = std::chrono::steady_clock::now();
                        STRIX_CUDA_CHECK(cudaDeviceSynchronize());  // and the expert copies / write-backs still queued (both arms)
                        if (census && census_used) census_records[census_used - 1].cycle_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - last_t0).count();
                        emit("{\"event\":\"terminal_drain\",\"phase\":\"" + name + "\",\"drain_ms\":" +
                             std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count()) + "}");
                        const double tail_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - last_t0).count();
                        emit("{\"event\":\"cycle_tail\",\"phase\":\"" + name + "\",\"cycle_ms\":" + std::to_string(tail_ms) + "}");
                        if (census && census_used) census_records[census_used - 1].cycle_ms = tail_ms;
                        if (prev_counted) agg[name].cycle.push_back(tail_ms);
                        prev_counted = false;  // the next phase / chat starts a new cycle chain
                    }
                    qual_chat_end("plain:" + kb.substr(0, bpos) + "#" + std::to_string(occurrence) + "-" + c, name, outv);
                    io.logits_last_row = false;
                }
            }
        }
        // and after the last phase: before/after pairs bound every measured phase
        if (const auto io = p.weight_io_fields(); !io.empty())
            emit("{\"event\":\"weight_io\",\"after_phases\":true" + io + "}");
        // speculative chats equal the plain chats token for token (both greedy from the same state and prompt)
        // (each schats occurrence against the chats occurrence of the same K and index; both hold chat_steps + 1 outputs)
        // every speculative arm AND every plain arm of a chat against the chat's canonical greedy vector, full length
        std::map<std::string, const std::vector<std::uint32_t>*> arms;
        for (const auto& [key, sp] : chat_spec) arms["spec:" + key] = &sp;
        for (const auto& [key, pl] : chat_plain) arms["plain:" + key] = &pl;
        if (!request_sampler && !chat_spec.empty())
            for (const auto& [key, spp] : arms) {
                const auto& sp = *spp;
                const auto* ref = canonical_chat(key.substr(key.rfind('-') + 1));
                const bool found = ref != nullptr;
                const std::size_t n = found ? std::min(sp.size(), ref->size()) : 0U;
                std::size_t same = 0;
                while (found && same < n && sp[same] == (*ref)[same]) ++same;
                const bool ok = found && same == n && sp.size() == chat_steps + 1U && (ref->size() == chat_steps + 1U || from_worker(ref));
                emit("{\"event\":\"chat_tokens\",\"key\":\"" + key + "\",\"plain_found\":" + (found ? "true" : "false") + ",\"spec\":" +
                     std::to_string(sp.size()) + ",\"compared\":" + std::to_string(n) + ",\"same_prefix\":" + std::to_string(same) + ",\"pass\":" +
                     (ok ? "true" : "false") + "}");
                if (!ok) ++failures;
            }
        // every arm's greedy vector as a hash (persist: arms run as separate requests are compared across requests)
        for (const auto& [key, v] : arms) {
            if (chat_ids) {
                std::ostringstream ids;
                ids << "{\"event\":\"chat_ids\",\"key\":\"" << key << "\",\"tokens\":[";
                for (std::size_t i = 0; i < v->size(); ++i) ids << (i ? "," : "") << (*v)[i];
                emit(ids.str() + "]}");
            }
            std::uint64_t h = 1469598103934665603ULL;
            for (const std::uint32_t t : *v)
                for (int b = 0; b < 4; ++b) h = (h ^ ((t >> (8 * b)) & 0xffU)) * 1099511628211ULL;
            emit("{\"event\":\"chat_hash\",\"key\":\"" + key + "\",\"chat\":\"" + key.substr(key.rfind('-') + 1) + "\",\"len\":" +
                 std::to_string(v->size()) + ",\"fnv\":\"" + hex(h) + "\"}");
        }
        {  // terminal drain: from the last token's boundary to every write-back retired
            const auto t0 = std::chrono::steady_clock::now();
            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
            emit("{\"event\":\"drain\",\"ms\":" + std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()) + "}");
        }
        if (verify_n) {
            if (admitted) strix::weight::verify_admitted_file(admitted);
            const std::uint32_t bad = tier->verify(verify_n, 12345);
            emit("{\"event\":\"verify\",\"checked\":" + std::to_string(verify_n) + ",\"mismatches\":" + std::to_string(bad) + "}");
            if (bad) ++failures;
        }
        for (const auto& [phase, g] : agg) {
            std::ostringstream os;
            os << "{\"event\":\"summary\",\"phase\":\"" << phase << "\",\"steps\":" << g.ms.size() << ",\"ms_mean\":" << mean(g.ms) << ",\"ms_p50\":" << pct(g.ms, 0.5)
               << ",\"ms_p90\":" << pct(g.ms, 0.9) << ",\"cycle_ms\":" << mean(g.cycle) << ",\"tok_s\":" << (mean(g.cycle) > 0 ? 1e3 / mean(g.cycle) : 0.0)
               << ",\"tok_s_step\":" << (mean(g.ms) > 0 ? 1e3 / mean(g.ms) : 0.0) << ",\"step_ms\":" << mean(g.step_ms)
               << ",\"device_ms\":" << mean(g.dev) << ",\"boundary_ms\":" << mean(g.bnd) << ",\"engram_wait_ms\":" << mean(g.ewait) << ",\"misses\":" << mean(g.miss)
               << ",\"miss_layers\":" << mean(g.mlayers) << ",\"covered\":" << mean(g.covered) << ",\"fetched\":" << mean(g.fetched) << ",\"prefetched\":" << mean(g.pref)
               << ",\"recall\":" << mean(g.recall) << ",\"bank\":" << mean(g.ring) << ",\"evicted\":" << mean(g.evicted) << "}";
            emit(os.str());
        }
        if(!qual_dump.empty()) {
            namespace qs=strix::ds41::session;
            qs::write_file(qual_dump+".attention.bin",strix::deepseek41::serialize_attention_state(p.export_state()));
            qs::Bytes draft_bytes;
            if(drafter && std::any_of(phases.begin(),phases.end(),[](const auto& ph){return ph.rfind("schats",0)==0;})) {
                DeviceScope ds(ddev);const auto state=drafter->export_state();
                qs::DraftState d;d.start=state.start;d.next=state.next;d.core=state.vocabulary.core;d.extra=state.vocabulary.extra;
                for(unsigned i=0;i<3;++i)d.rings[i]=state.rings.at(i);
                draft_bytes=d.encode();
            }
            qs::write_file(qual_dump+".drafter.bin",draft_bytes);
            ordinary_rows.close();
        }
        if (const std::string t3 = tier->tier3_json(); !t3.empty()) emit("{\"event\":\"tier3\"," + t3 + "}");  // file tier / clean copies on
        };  // run_request
        if (!warmup_graphs.empty()) {  // every common graph captured + instantiated + launched once now
            const auto tw = std::chrono::steady_clock::now();
            std::uint32_t wsteps = 0, wcaptures = 0;
            for (const auto& ks : split(warmup_graphs, ',')) {
                const auto K = static_cast<std::uint32_t>(std::stoul(ks));
                set_predict(K);
                for (const bool logits : {true, false})
                    for (int hid = 0; hid < (drafter ? 2 : 1); ++hid)
                        for (std::uint32_t R = 1; R <= max_rows; ++R) {
                            import_request_state();
                            io.logits = logits;
                            io.draft_hidden = hid ? hidden_cap : nullptr;
                            const std::vector<std::uint32_t> rows(R, imported.next_token);
                            WindowTimes wt;
                            const auto s = run_window(rows, wt);
                            wcaptures += s.graph_captures;
                            ++wsteps;
                        }
            }
            import_request_state();
            io = io0;
            hinted_rows = 0;
            emit("{\"event\":\"warmup\",\"steps\":" + std::to_string(wsteps) + ",\"graph_captures\":" + std::to_string(wcaptures) + ",\"ms\":" +
                 std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count()) + "}");
            if (!budget_point("warmup", "") && caps.capped())
                throw std::runtime_error("budget: the measured use after the graph warmup exceeds a total cap (see the budget event; raise --vram-margin-gib or the cap)");
        }

        std::uint64_t session_total_budget=0;
        bool session_operational=false,session_admission_checked=false;
        if(serving&&!session_config.enabled)std::cerr<<"session cache: off ("<<session_config.reason<<")\n";
        std::uint64_t session_hits=0,session_misses=0,session_refusals=0;
        const auto session_draft_capture=[&]() {
            DeviceScope ds(ddev);const auto s=drafter->export_state();
            sc::DraftState out;out.start=s.start;out.next=s.next;out.core=s.vocabulary.core;out.extra=s.vocabulary.extra;
            for(unsigned i=0;i<3;++i)out.rings[i]=s.rings.at(i);
            return out.encode();
        };
        const auto session_capture_now=[&](sc::Frontier frontier) {
            auto& c=*session_resources->capture[session_resources->capture_slot++%2];
            p.capture_state(c);c.seal();
            sc::Snapshot s;s.compat=session_resources->compat;s.frontier=frontier;
            const auto b=c.bytes();s.attention.assign(b.begin(),b.end());
            if(frontier.dspark)s.drafter=session_draft_capture();
            return s;
        };
        const auto session_validate=[&](const sc::Snapshot& s) {
            sc::require(s.compat==session_resources->compat,"session compatibility mismatch");
            (void)sc::validate_attention(s,session_seed_holder.materialize(imported0),o.max_positions);
            if(s.frontier.dspark) {
                sc::require(bool(drafter) && ddev==target_device && max_rows>=s.frontier.fixed+1,
                            "checkpoint requires same-device drafter and sufficient max-rows");
                auto d=sc::DraftState::decode(s.drafter);
                sc::require(d.next==s.frontier.draft,"drafter frontier mismatch");
                sc::require(d.core==129280 && d.extra.empty() && draft_vocab=="full",
                            "session producer requires full draft vocabulary");
            } else sc::require(s.drafter.empty(),"unexpected drafter section");
        };

#ifdef STRIX_DS41_HTTP
        if (drafter && ddev != target_device) usage("packed HTTP requires same-device DSpark");
        configure_request();
        bool http_spec_pass = false;
        strix::deepseek41::serve::serve_cuda(p, drafter.get(), io, user_slots, o.max_positions, batch_rows,
            o.prompt_rows, prefix_mb, hidden_cap, shape.hidden, hidden_map.p != nullptr,
            [&](std::span<const unsigned> piece) {
                return ingest_prompt(piece, static_cast<unsigned>(piece.size()), bool(drafter), "http", no_progress);
            },
            [&](const auto& layout, std::span<const unsigned> tokens) {
                WindowTimes wt;
                http_spec_pass = tokens.size() > layout.size();
                if (http_spec_pass) tier->set_spec_pass(static_cast<std::uint32_t>(tokens.size()));
                return packed_forward(layout, tokens, bool(drafter), wt);
            },
            [&](auto& bridge) {
                bridge.listen(strix::serve::BpeTokenizer::load_gguf(model), http_host, http_port, http_model, serve_max);
            },
            [&](std::span<const DecodeSlice> layout, std::span<const unsigned> accepted) {
                if (!http_spec_pass) return;
                http_spec_pass = false;
                std::size_t total_rows = 0;
                for (const auto& slice : layout) total_rows += slice.rows;
                std::vector<std::uint8_t> accepted_mask(total_rows, 0U);
                std::size_t base = 0;
                for (std::size_t i = 0; i < layout.size() && i < accepted.size(); ++i) {
                    const auto kept = std::min<unsigned>(accepted[i], layout[i].rows);
                    for (unsigned r = 0; r < kept; ++r) accepted_mask[base + r] = 1U;
                    base += layout[i].rows;
                }
                tier->commit_spec_pass(static_cast<std::uint32_t>(total_rows), accepted_mask.data());
            },
            http_no_spec);
#else
        if (!serving) {
            configure_request();
            run_request();
            if (meter) {
                STRIX_CUDA_CHECK(cudaDeviceSynchronize());
                if (!budget_point("run", "") && caps.capped()) ++failures;
            }
        } else {
            // ---- the persistent worker (design notes) ----
            rs::Spool spool(serve_dir);
            spool.open();
            const auto launch_runtime = std::make_tuple(PERSIST_RUNTIME_VARS);  // every request starts from the launch values
            const auto session_initialize=[&](const sc::Progress& progress) {
                if(!session_resources)session_resources=std::make_unique<SessionResources>(
                    session_config,session_total_budget-session_reserve,session_bound);
                if(!session_resources->compat.empty())return;
                std::tie(PERSIST_RUNTIME_VARS)=launch_runtime;
                apply_env();
#ifdef _WIN32
                const auto environment=sc::compat_environment_record();
#endif
                for(auto& c:session_resources->capture){
                    if(!c)c=std::make_unique<attn::ExportCapture>();
                    c->reserve(capture_bound);progress("capture-reserved",0,0);
                }
                sc::Bytes record;sc::text(record,"strix-rtx-session-v2;attention-v1;dspark-v1;tp=1/rank=0;fp8-physical;greedy;decode-rows");
                // Per-component digests go to the log, so two workers' identities can be diffed when a resume is refused.
                std::string parts;std::size_t mark=record.size();
                const auto part=[&](const char* label) {
                    parts+=std::string(parts.empty()?"":" ")+label+"="+
                           sc::sha(std::span<const std::uint8_t>(record.data()+mark,record.size()-mark)).substr(0,16);
                    mark=record.size();
                };
                session_resources->model_sha=session_resources->hashes.full(model,progress);
                sc::text(record,session_resources->model_sha);part("model");
                if(ring_bytes)session_resources->seed_sha=sc::sha(strix::deepseek41::serialize_attention_state(
                    session_seed_holder.materialize(imported0)));
                sc::text(record,draft_file.empty()?"no-drafter":session_resources->hashes.full(draft_file,progress));part("draft");
#ifdef _WIN32
                std::vector<wchar_t> exe(32768);
                auto n=GetModuleFileNameW(nullptr,exe.data(),static_cast<DWORD>(exe.size()));
                sc::require(n>0&&n<exe.size(),"cannot identify executable");
                sc::text(record,session_resources->hashes.full(std::filesystem::path(std::wstring(exe.data(),n)),progress));
#else
                sc::text(record,session_resources->hashes.full("/proc/self/exe",progress));
#endif
                part("exe");
                if (turbo) sc::text(record, "ds41-rtx-turbo-v1");
                // Include all unknown options; exclude only transport, fixtures and
                // output destinations. The executable hash binds compiled defaults.
                // Resolve the selected device through CUDA, independently of index/UUID spelling.
                const auto hardware=[&](int device) {
                    cudaDeviceProp prop{};int driver=0,runtime=0;
                    STRIX_CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
                    STRIX_CUDA_CHECK(cudaDriverGetVersion(&driver));
                    STRIX_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
                    sc::compat_hardware(record,std::span(reinterpret_cast<const std::uint8_t*>(prop.uuid.bytes),16),
                                        prop.major,prop.minor,driver,runtime);
                };
                hardware(target_device);
                if(drafter)hardware(ddev);
                part("hardware");
                sc::compat_arguments(record,launch_args,[&](const auto& path){return session_resources->hashes.full(path);});
                part("args");
#ifdef _WIN32
                record.insert(record.end(),environment.begin(),environment.end());
                part("env");
#else
                // The RTX worker is Windows-specific. Refuse an incomplete environment
                // identity on another platform rather than silently weakening compat.
                throw std::runtime_error("RTX session environment identity requires Windows");
#endif
                session_resources->compat=sc::sha(record);
                std::cerr<<"session_compat "<<session_resources->compat<<" "<<parts<<"\n";
            };
            const std::uint64_t load_id = static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
            {
                std::ostringstream os;
                os << "{\"event\":\"ready\",\"load_id\":" << load_id << ",\"pid\":"
#ifdef _WIN32
                   << GetCurrentProcessId()
#else
                   << 0
#endif
                   << p.weight_io_fields()
                   << ",\"dense_s\":" << dense_s << ",\"draft_load_s\":" << draft_load_s << ",\"load_s\":" << load_s
                   << ",\"max_positions\":" << o.max_positions << ",\"max_rows\":" << max_rows << ",\"drafter\":" << (drafter ? "true" : "false")
                   << ",\"test_hooks\":" << (tier_test_hooks ? "true" : "false") << ",\"max_predict\":" << std::max(predict, 8U)
                   << ",\"session_config\":{\"session_cache\":" << (session_config.enabled?"true":"false")
                   << ",\"session_explicit_opt_in\":" << (session_config.explicit_opt_in?"true":"false")
                   << ",\"session_route\":\"rtx-tp1-decode-rows\",\"session_off_reason\":" << rs::json_str(session_config.reason) << "}"
                   << ",\"arena_slots\":" << slots << ",\"spares\":" << spares << ",\"pressure_spares\":" << pressure_spares
                   << ",\"host_spares\":" << host_spares << ",\"wb_defer\":" << (wb_defer ? "true" : "false") << ",\"flush_ready\":" << (flush_ready ? "true" : "false")
                   << ",\"winpf_prior\":" << rs::json_str(winpf_prior_file) << ",\"draft_keep\":" << draft_keep << ",\"env\":{";
                {
                    bool first = true;
                    for (const char* n : {"STRIX_DS41_CUDA_ENGRAM_CHECK", "STRIX_DS41_REPLICA_WINDOW_ENGRAM_PREFETCH", "STRIX_DS41_REPLICA_MAPPED_HIDDEN",
                                          "STRIX_DS41_CUDA_DSPARK_GRAPH", "STRIX_DS41_CUDA_COMMIT_NEGATIVE_CONTROL", "CUDA_VISIBLE_DEVICES",
                                          "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING", "STRIX_SESSION_CACHE"}) {
                        const char* v = strix::envcfg::lookup_unrecorded(n);
                        os << (first ? "" : ",") << rs::json_str(n) << ":" << (v ? rs::json_str(v) : std::string("null"));
                        first = false;
                    }
                }
                os << "},\"args\":[";
                for (std::size_t i = 0; i < launch_args.size(); ++i) os << (i ? "," : "") << rs::json_str(launch_args[i]);
                os << "]}";
                emit(os.str());
                spool.ready(os.str());
            }
            g_serving = true;
            auto idle_from = std::chrono::steady_clock::now();
            std::uint32_t served = 0;
            if (common_http || user_slots > 1) {
                if (!guard_tokenizer) guard_tokenizer = strix::serve::BpeTokenizer::load_gguf(model);
                set_predict(0);
                bool closed = false;
                const auto admit = [&](unsigned i, unsigned active) -> std::optional<BatchChat> {
                    while (!closed && (!serve_max || served < serve_max)) {
                        const auto name = active ? spool.take() : spool.take_wait(
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(serve_idle_s)));
                        if (!name) return {};
                        try {
                            const auto args = rs::read_args_file(spool.running(*name));
                            if (args.size() == 1 && (args[0] == "--quit" || args[0] == "--ping")) {
                                closed = args[0] == "--quit";
                                spool.finish(*name, R"({"rc":0})");
                                continue;
                            }
                            rs::check_request_args(args);
                            for (std::size_t j = 0; j < args.size(); j += 2)
                                if (args[j] != "--phases" && args[j] != "--chats" && args[j] != "--seqs-file" &&
                                    args[j] != "--chat-prompt" && args[j] != "--chat-steps")
                                    throw rs::RequestReject("unsupported packed option " + args[j]);
                            std::tie(PERSIST_RUNTIME_VARS) = launch_runtime;
                            parse_args(args);
                            prepare_request();
                            if (phases.size() != 1 || (phases.front() != "chats0" && phases.front() != "schats0") ||
                                chats_arg.find(',') != std::string::npos || imported.position + needed_extra64() > o.max_positions)
                                throw rs::RequestReject("one greedy chat per packed request within context capacity");
                            ++served;
                            return batch_admit(i, *name, static_cast<unsigned>(std::stoul(chats_arg)), phases[0] == "schats0");
                        } catch (const rs::RequestReject& e) {
                            spool.finish(*name, R"({"rc":2,"error":)" + rs::json_str(e.what()) + "}");
                        }
                    }
                    return {};
                };
                strix::serve::continuous_slots<BatchChat>(user_slots, admit, batch_step,
                    [&](unsigned, const BatchChat& job) { return batch_finish(job, &spool); });
            } else for (;;) {
                const double idle_left_s = serve_idle_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_from).count();
                const auto wait_for = idle_left_s > 0.0
                    ? std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::min(idle_left_s, 1.0)))
                    : std::chrono::steady_clock::duration::zero();
                const auto name = spool.take_wait(wait_for);
                if (!name) {
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_from).count() > serve_idle_s) {
                        emit("{\"event\":\"serve_idle_exit\",\"idle_s\":" + std::to_string(serve_idle_s) + "}");
                        break;
                    }
                    continue;
                }
                const auto t_req = std::chrono::steady_clock::now();
                int rc = 0;
                request_sampler.reset();
                guard_requested = false;
                bool sampling_rejected = false;
                bool fatal = false, quit = false, ping = false;
                std::string error;
                std::vector<std::string> args;

                struct SessionRequest {
                    sc::Command session_command;
                    std::optional<sc::Lru::Pending> session_input;
                    std::optional<sc::Snapshot> pending_turn;
                    std::optional<strix::deepseek41::AttentionState> session_attention;
                    std::optional<sc::DraftState> session_draft;
                    std::vector<std::uint32_t> session_tokens,session_prefix,session_output;
                    std::vector<std::uint32_t> full_history;
                    bool automatic=false,history_hit=false,recompute=false;
                    std::optional<strix::exec::PrefixIdentity> ring_key;
                    bool ring_eligible=false;
                    std::size_t restored_tokens=0;
                    std::optional<std::decay_t<decltype(launch_runtime)>> runtime;
                    std::string session_result="null";
                    std::ofstream session_logits,session_token_dump;
                };
                std::optional<SessionRequest> session_request;
                std::optional<sc::Error> session_error;
                bool session_used=false,session_keep_live=false,session_path_managed=false;
                bool session_device_touched=false,session_attempt=false;
                double session_read_verify_ms=0,session_copy_ms=0,session_capture_ms=0,session_disk_ms=0;
                const auto session_progress=[&](const std::string& stage, std::uint64_t done=0, std::uint64_t total=0) {
                    emit("{\"event\":\"session_progress\",\"request\":"+rs::json_str(*name)+
                         ",\"session\":"+rs::json_str(session_request->session_command.id)+",\"stage\":"+rs::json_str(stage)+
                         ",\"done\":"+std::to_string(done)+",\"total\":"+std::to_string(total)+
                         ",\"elapsed_s\":"+std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now()-t_req).count())+"}");
                };
                const auto session_preflight=[&]() {
                    const auto tr=std::chrono::steady_clock::now();
                    auto& c=session_request->session_command;
                    session_progress("preflight");
                    if(!session_admission_checked) {
                        session_config.resolve_ram();session_total_budget=session_config.ram;
                        session_operational=session_supported&&session_bound<=session_total_budget&&
                            session_reserve<=session_total_budget-session_bound&&
                            session_reserve+session_bound+capture_pair+ring_bytes<=sc::host_memory(true)&&
                            tier->host_bytes()+engine_pinned()+capture_pair<=static_cast<std::uint64_t>(max_pinned_gib*1073741824.0);
                        session_admission_checked=true;
                        if(!session_operational)session_config.off("insufficient host memory for configured context");
                    }
                    sc::require(session_operational,"session host budget or geometry unavailable");
                    const auto& session_seed=session_seed_holder.materialize(imported0);
                    if(!c.path.empty()) {
                        session_config.resolve_directory();
                        const auto route=sc::route_explicit_path(c.path,session_config.dir,c.id);
                        c.path=route.path.string();session_path_managed=route.managed;
                    }
                    if(!session_resources)session_resources=std::make_unique<SessionResources>(
                        session_config,session_total_budget-session_reserve,session_bound);
                    // External immutable paths are independent of managed-tier ownership.
                    // Refuse busy managed operations before changing RAM, device or dumps.
                    sc::prepare_ram_command(c,session_resources->ram,session_resources->names,session_request->automatic);
                    const bool needs_tier=session_path_managed || c.op=="list" || c.op=="stats" || c.op=="delete" ||
                        (c.path.empty()&&(c.op=="restore"||(c.op=="checkpoint"&&c.durability=="disk")));
                    if(needs_tier)session_resources->disk.ensure_open();
                    if(session_path_managed||(session_config.disk&&(c.op=="list"||c.op=="delete"))||
                       (c.path.empty()&&(c.op=="restore"||(c.op=="checkpoint"&&c.durability=="disk"))))
                        session_resources->disk.require_available();
                    try{session_initialize(session_progress);session_progress("initialized");}catch(const std::exception& e){
                        for(auto& capture:session_resources->capture)capture.reset();
                        session_config.off(e.what());
                        std::cerr<<"session cache: off ("<<session_config.reason<<")\n";
                        throw;
                    }
                    // Explicit owner-managed save/load paths are independent of the automatic disk tier.
                    if(session_path_managed) {
                        sc::require(session_resources->disk.enabled(),"session disk budget unavailable");
                        c.path=session_resources->disk.path(c.id).string();
                    }
                    if(c.path.empty()&&(c.op=="restore"||(c.op=="checkpoint"&&c.durability=="disk")))sc::require(session_resources->disk.enabled(),"session disk budget unavailable");
                    if(c.path.empty()&&(c.op=="restore"||(c.op=="checkpoint"&&c.durability=="disk"))) {
                        c.path=session_resources->disk.path(c.id).string();session_path_managed=true;
                    }
                    if(c.op=="list"||c.op=="stats"||c.op=="delete")return;
                    if(c.op=="restore") {
                        if(session_resources->ram.contains(c.id))throw sc::Error("session_conflict",409,"restore would replace an existing session (delete first)");
                        session_request->session_input=sc::Lru::Pending{sc::restore(c.path,session_resources->compat,session_resources->ram.budget(),session_progress,session_path_managed)};
                    } else if(c.op=="create") {
                        if(session_resources->ram.contains(c.id))throw sc::Error("session_conflict",409,"session already exists");
                        sc::require(!c.dspark || (drafter && ddev==target_device && max_rows>=c.fixed+1),
                                    "DSpark session requires same-device drafter and sufficient max-rows");
                        // The drafter section stores the full vocabulary only; a subset ('auto:<dir>') worker
                        // cannot produce a restorable DSpark session, so refuse before any work.
                        if(c.dspark&&draft_vocab!="full")
                            throw sc::Error("session_unsupported",422,"DSpark sessions require a worker launched with --draft-vocab full (this worker: "+draft_vocab+")");
                        sc::Snapshot s;s.compat=session_resources->compat;
                        s.attention=strix::deepseek41::serialize_attention_state(session_seed);
                        s.frontier.consumed=s.frontier.accepted=session_seed.position;s.frontier.pending=session_seed.next_token;
                        s.frontier.dspark=c.dspark;s.frontier.fixed=c.fixed;
                        s.frontier.draft=c.dspark?session_seed.position:0;
                        if(c.dspark) {
                            sc::DraftState d;d.start=d.next=session_seed.position;
                            for(auto& ring:d.rings)ring.resize(128*528);
                            s.drafter=d.encode();
                        }
                        session_request->session_input=sc::Lru::Pending{std::move(s)};
                    } else if(!session_request->session_input)session_request->session_input=session_resources->ram.stage(c.id);
                    sc::require(session_request->session_input->snapshot.frontier.encode()==sc::Frontier::decode(session_request->session_input->snapshot.frontier.encode()).encode(),"invalid session frontier");
                    if(session_request->automatic||!c.history.empty()) {
                        auto history=session_request->full_history;
                        if(!session_request->automatic) {
                            std::ifstream in(c.history);sc::require(bool(in),"cannot read session history");
                            history=sc::read_tokens(in,o.max_positions);
                        }
                        auto saved=strix::deepseek41::deserialize_attention_state(session_request->session_input->snapshot.attention);
                        session_request->history_hit=c.op!="create"&&sc::history_prefix(saved.tokens,history)&&
                            c.dspark==session_request->session_input->snapshot.frontier.dspark&&c.fixed==session_request->session_input->snapshot.frontier.fixed;
                        if(!session_request->history_hit) {
                            session_request->recompute=session_request->automatic;
                            session_request->session_input->generation=0;
                            sc::require(history.size()>=session_seed.tokens.size()&&std::equal(session_seed.tokens.begin(),session_seed.tokens.end(),history.begin()),"history does not extend launch seed");
                            session_request->session_input->snapshot.attention=strix::deepseek41::serialize_attention_state(session_seed);
                            auto& f=session_request->session_input->snapshot.frontier;f={};f.consumed=f.accepted=session_seed.position;f.pending=session_seed.next_token;
                            f.dspark=c.dspark;f.fixed=c.fixed;f.draft=c.dspark?f.consumed:0;
                            session_request->session_input->snapshot.drafter.clear();
                            session_request->session_input->snapshot.lineage=sc::Snapshot::new_lineage();
                            session_request->session_input->snapshot.committed_generation=0;
                            if(c.dspark){sc::DraftState d;d.start=d.next=session_seed.position;for(auto& r:d.rings)r.resize(128*528);session_request->session_input->snapshot.drafter=d.encode();}
                            saved=session_seed;
                        }
                        // The GGUF digest also binds its embedded tokenizer. The session
                        // compatibility digest covers numerical switches, hardware and drafter.
                        auto& req=*session_request;
                        if(req.ring_eligible) {
                            const auto& res=*session_resources;
                            req.ring_key=strix::exec::PrefixIdentity{res.model_sha,res.model_sha,
                                res.compat+res.seed_sha+std::to_string(c.dspark)+"/"+std::to_string(c.fixed),
                                "fp8/40/136x528/288/68/"+std::to_string(o.max_positions),"tp1/ep1/rank0"};
                            // A cold aligned prompt also needs the session producer so it
                            // can capture its boundary before generating the answer.
                            const auto stride=strix::exec::prefix_block_tokens;
                            if(history.size()/stride*stride>saved.tokens.size())req.recompute=false;
                            strix::exec::PrefixSnapshot image;
                            const auto hit=prefix_ring.restore(*req.ring_key,history,image);
                            if(hit.restored_tokens>saved.tokens.size()) {
                                try {
                                    sc::Snapshot candidate;
                                    candidate.compat=res.compat;
                                    candidate.frontier=sc::Frontier::decode(image.frontier);
                                    candidate.attention=std::move(image.kv);
                                    candidate.drafter=std::move(image.drafter);
                                    session_validate(candidate);
                                    auto state=strix::deepseek41::deserialize_attention_state(candidate.attention);
                                    sc::require(state.position==hit.restored_tokens && candidate.frontier.dspark==c.dspark &&
                                        candidate.frontier.fixed==c.fixed && std::equal(state.tokens.begin(),state.tokens.end(),history.begin()),
                                        "prefix state mismatch");
                                    req.session_input->snapshot=std::move(candidate);
                                    req.session_input->generation=0;
                                    saved=std::move(state);
                                    req.recompute=false;
                                    req.history_hit=true;
                                } catch(const std::exception& e) {
                                    std::cerr<<"prefix ring rejected snapshot: "<<e.what()<<"\n";
                                }
                            }
                        }
                        req.restored_tokens=saved.tokens.size();
                        session_request->session_tokens.assign(history.begin()+saved.tokens.size(),history.end());
                        if(session_request->history_hit)++session_hits;else ++session_misses;
                    } else if(c.op=="turn") {
                        ++session_hits;
                        session_request->restored_tokens=session_request->session_input->snapshot.frontier.consumed;
                    }
                    session_validate(session_request->session_input->snapshot);
                    session_read_verify_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tr).count();
                    if(c.op=="restore" || c.op=="checkpoint")return;
                    session_request->session_attention=strix::deepseek41::deserialize_attention_state(session_request->session_input->snapshot.attention);
                    if(session_request->session_input->snapshot.frontier.dspark)session_request->session_draft=sc::DraftState::decode(session_request->session_input->snapshot.drafter);
                    if(c.op=="turn"||c.op=="create") {
                        sc::require(c.dspark==session_request->session_input->snapshot.frontier.dspark&&c.fixed==session_request->session_input->snapshot.frontier.fixed,
                                    "session mode/fixed-window change refused");
                        if(!c.tokens.empty()) {
                            std::ifstream in(c.tokens);sc::require(bool(in),"cannot read session token file");
                            session_request->session_tokens=sc::read_tokens(in,o.max_positions);
                        }
                        if(!c.control_prefix.empty()) {
                            sc::require(qual,"control prefix requires --qual");
                            std::ifstream in(c.control_prefix);sc::require(bool(in),"cannot read control prefix");
                            session_request->session_prefix=sc::read_tokens(in,o.max_positions);
                        }
                        sc::require(session_request->session_input->snapshot.frontier.consumed+session_request->session_prefix.size()+session_request->session_tokens.size()+std::uint64_t(c.steps)<o.max_positions,
                                    "session turn exceeds context capacity");
                        sc::require(session_bound<=session_resources->ram.budget(),"session capture exceeds host budget");
                        if(!c.dump.empty()&&!session_request->recompute) {
                            session_request->session_logits.open(c.dump+".logits.f32",std::ios::binary|std::ios::trunc);
                            session_request->session_token_dump.open(c.dump+".tokens.u32",std::ios::binary|std::ios::trunc);
                            sc::require(bool(session_request->session_logits)&&bool(session_request->session_token_dump),"cannot open session dumps");
                        }
                    }
                };
                const auto session_execute=[&]() {
                    const auto t0=std::chrono::steady_clock::now();
                    const auto& c=session_request->session_command;
                    session_progress("execute");
                    if(session_request->recompute) {
                        // A full-prompt miss executes the ordinary producer from its launch seed.
                        session_device_touched=true;
                        std::tie(PERSIST_RUNTIME_VARS)=*session_request->runtime;apply_env();configure_request();
                        session_resources->ram.clear_active();reset_request_state();run_request();
                        sc::require(failures==0,"ordinary named prompt failed");
                        sc::Frontier f;f.dspark=c.dspark;f.fixed=c.fixed;f.consumed=f.accepted=p.position();
                        f.emitted=c.steps;f.turns=1;f.draft=c.dspark?p.position():0;
                        auto snapshot=session_capture_now(f);
                        const auto state=strix::deepseek41::deserialize_attention_state(snapshot.attention);
                        f.pending=state.next_token;
                        session_request->session_output.assign(state.tokens.end()-c.steps,state.tokens.end());
                        snapshot.frontier=f;snapshot.committed_generation=1;session_validate(snapshot);
                        if(!c.dump.empty())sc::write_file(c.dump+".frontier.bin",f.encode());
                        session_request->pending_turn.emplace(std::move(snapshot));
                        // Use the common result builder after this completed ordinary execution.
                    } else {
                    if(session_request->session_input) {
                        session_keep_live=session_resources->ram.keep_live(c.id,*session_request->session_input);
                        if(c.op=="restore"&&session_path_managed)session_resources->disk.touch(c.id);
                        // A create or history reset is still provisional. Keep the previous
                        // generation available until the quiescent budget check succeeds.
                        if(c.op!="turn"&&c.op!="create") {
                            session_resources->ram.admit(c.id,*session_request->session_input);
                            session_resources->names.admitted(c.id);
                        }
                    }
                    if(c.op=="list") {
                        std::ostringstream out;out<<"{\"sessions\":[";bool first=true;
                        for(auto& id:session_resources->ram.list()){
                            const auto& v=session_resources->ram.get(id);
                            bool durable=false;
                            if(session_resources->disk.contains(id)) {
                                const auto checkpoint=sc::read_pointer(session_resources->disk.path(id));
                                durable=checkpoint.lineage==v.lineage&&checkpoint.generation==v.committed_generation;
                            }
                            out<<(first?"":",")<<"{\"id\":"<<rs::json_str(id)
                                <<",\"position\":"<<v.frontier.consumed<<",\"consumed\":"<<v.frontier.consumed
                                <<",\"pending\":"<<v.frontier.pending<<",\"bytes\":"<<v.size()
                                <<",\"state\":"<<rs::json_str(session_resources->ram.active()==id?"active":"parked")
                                <<",\"durability\":"<<rs::json_str(durable?"disk":"ram")<<"}";first=false;
                        }
                        for(auto& id:session_resources->disk.list())if(!session_resources->ram.contains(id)){
                            const auto checkpoint=sc::read_pointer(session_resources->disk.path(id));
                            out<<(first?"":",")<<"{\"id\":"<<rs::json_str(id)
                               <<",\"generation\":"<<checkpoint.generation<<",\"lineage\":"<<rs::json_str(checkpoint.lineage)
                               <<",\"state\":\"disk\",\"durability\":\"disk\"}";first=false;
                        }
                        out<<"]}";session_request->session_result=out.str();return;
                    }
                    if(c.op=="stats") {
                        session_request->session_result="{\"ram_bytes\":"+std::to_string(session_resources->ram.used())+",\"ram_budget\":"+std::to_string(session_resources->ram.budget())+
                            ",\"parked\":"+std::to_string(session_resources->ram.list().size())+",\"disk_bytes\":"+std::to_string(session_resources->disk.used())+
                            ",\"hits\":"+std::to_string(session_hits)+",\"misses\":"+std::to_string(session_misses)+",\"refusals\":"+std::to_string(session_refusals)+
                            ",\"host_bytes\":"+std::to_string(session_resources->ram.used())+",\"host_budget\":"+std::to_string(session_resources->ram.budget())+
                            ",\"evicted\":"+std::to_string(session_resources->ram.evicted())+",\"active\":"+rs::json_str(session_resources->ram.active())+
                            ",\"total_budget\":"+std::to_string(session_total_budget)+",\"capture_scratch_reserve\":"+std::to_string(session_reserve)+
                        ",\"pinned_capture_bytes\":"+std::to_string(session_resources->pinned_bytes())+",\"background_dma\":false}";return;
                    }
                    if(c.op=="delete") {
                        const bool ram_deleted=session_resources->ram.erase(c.id),disk_deleted=session_resources->disk.erase(c.id);
                        sc::require(ram_deleted||disk_deleted||session_resources->names.known(c.id),"session_not_found");
                        session_resources->names.deleted(c.id);
                        session_request->session_result=std::string("{\"deleted\":true,\"disk_deleted\":")+(disk_deleted?"true}":"false}");return;
                    }
                    if(c.op=="restore") {
                        // Admission above deliberately leaves the live identity invalid.
                    } else if(c.op=="checkpoint") {
                        if(c.durability=="disk") {
                            session_progress("save");
                            const auto td=std::chrono::steady_clock::now();
                            if(session_path_managed)session_resources->disk.put(c.id,session_request->session_input->snapshot);
                            else sc::publish(c.path,session_request->session_input->snapshot);
                            session_disk_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-td).count();
                        }
                    } else if(c.op=="park") {
                        if(session_resources->ram.active()==c.id) {
                            session_device_touched=true;
                            p.reset_sequence();session_resources->ram.clear_active();
                        }
                    } else {
                        // All schema, digest, mode and shape validation precedes this point.
                        session_device_touched=true;
                        if(session_request->runtime)std::tie(PERSIST_RUNTIME_VARS)=*session_request->runtime;
                        else std::tie(PERSIST_RUNTIME_VARS)=launch_runtime;
                        apply_env();configure_request();reset_request_state();
                        const auto tc=std::chrono::steady_clock::now();
                        const bool keep_live=session_keep_live && c.op=="turn";
                        if(!keep_live)p.import_state(*session_request->session_attention);
                        if(session_request->session_draft && !keep_live) {
                            DeviceScope ds(ddev);CudaDrafterState d;d.start=session_request->session_draft->start;d.next=session_request->session_draft->next;
                            d.vocabulary={session_request->session_draft->core,session_request->session_draft->extra};
                            for(auto& ring:session_request->session_draft->rings)d.rings.push_back(ring);
                            drafter->import_state(d);
                        }
                        session_copy_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tc).count();
                        session_progress("imported");
                        if(c.op=="resume")session_resources->ram.activate(c.id);
                        else session_resources->ram.clear_active();
                        if(c.op!="resume") {
                            io.logits=chat_logits;io.draft_hidden=c.dspark?hidden_cap:nullptr;
                            // Match ordinary chats0/schats0, including explicit disk prefetch.
                            const auto request_k = native && disk_prefetch && tplan.three_tier ? predict : 0U;
                            set_predict(request_k);
                            tier->set_budgets(spares, request_k ? pf_layer : 0U, pf_token);
                            engram_check_on=false;p.set_engram_check(false);
                            auto f=session_request->session_input->snapshot.frontier;
                            auto next=static_cast<std::uint32_t>(f.pending);
                            const auto save_rows=[&](const std::vector<std::uint32_t>& rows,const CudaStepResult& result,std::uint32_t kept,bool generated) {
                                if(!session_request->session_logits.is_open()||!generated)return;
                                sc::require(result.logits.size()%result.tokens.size()==0,"missing session raw logits");
                                const auto width=result.logits.size()/result.tokens.size();
                                session_request->session_logits.write(reinterpret_cast<const char*>(result.logits.data()),
                                    static_cast<std::streamsize>(kept*width*sizeof(float)));
                                session_request->session_token_dump.write(reinterpret_cast<const char*>(rows.data()),
                                    static_cast<std::streamsize>(kept*sizeof(std::uint32_t)));
                                sc::require(bool(session_request->session_logits)&&bool(session_request->session_token_dump),"session dump write failed");
                            };
                            const auto consume=[&](const std::vector<std::uint32_t>& tokens) {
                                sc::ProgressCadence cadence;
                                const auto pending=ingest_prompt(tokens, static_cast<std::uint32_t>(tokens.size()), c.dspark,
                                    "session-prompt", [&](auto done, auto total, auto windows) {
                                        if(cadence.ready(windows,done==total))session_progress("prompt",done,total);
                                    });
                                if(!tokens.empty())next=pending;
                            };
                            if(!c.control_prefix.empty()) {
                                consume(session_request->session_prefix);++f.turns;
                                // L reaches P here: no capture, checkpoint, import or reset.
                            }
                            // Split only at the last complete block. The attention codec
                            // includes token history (Engram), KV, index and compressor carry.
                            const auto& req=*session_request;
                            const auto block=strix::exec::prefix_block_tokens;
                            const auto end=req.full_history.size()/block*block;
                            if(req.ring_key && end>req.restored_tokens) {
                                const auto cut=req.session_tokens.begin()+(end-req.restored_tokens);
                                consume({req.session_tokens.begin(),cut});
                                auto boundary=f;
                                boundary.accepted=boundary.consumed=end;
                                boundary.pending=next;
                                boundary.draft=c.dspark?end:0;
                                auto snap=session_capture_now(boundary);
                                session_validate(snap);
                                strix::exec::PrefixSnapshot image;
                                image.causal_length=end;
                                image.kv=std::move(snap.attention);
                                image.drafter=std::move(snap.drafter);
                                image.frontier=boundary.encode();
                                prefix_ring.store(*req.ring_key,std::span(req.full_history).first(end),image);
                                if(cut!=req.session_tokens.end())consume({cut,req.session_tokens.end()});
                            } else consume(req.session_tokens);
                            io.logits=session_request->session_logits.is_open() || chat_logits;
                            // A session publishes its pending token first. Project no drafts while
                            // the guard is live, but keep the drafter state current for the answer.
                            std::shared_ptr<strix::serve::ThinkingLoopGuard> turn_guard;
                            const auto& turn = session_request->session_tokens;
                            const auto& prompt_ids = session_request->automatic ? session_request->full_history : turn;
                            if (!prompt_ids.empty() && c.dump.empty() && admit_guard() &&
                                prompt_ids.back() == guard_tokenizer->find("<think>")) {
                                turn_guard = fresh_guard(c.steps);
                                io.logits_last_row = true;
                                io.transform_last_row = [turn_guard](float* row, unsigned vocab, cudaStream_t stream) {
                                    strix::patch_cuda_logits_row(row, vocab, stream, turn_guard->patch());
                                };
                            }
                            std::optional<strix::spec::HybridArbiter> turn_hybrid;
                            if (hybrid_on && c.dspark && c.fixed) {
                                turn_hybrid.emplace().commit(prompt_ids);
                            }
                            sc::ProgressCadence decode_progress;std::uint32_t decode_windows=0;
                            for(std::uint32_t at=0;at<c.steps;) {
                                std::vector<std::uint32_t> rows{next};
                                std::uint32_t k=0;
                                if (turn_guard && io.transform_last_row) {
                                    turn_guard->commit(next);
                                    if (!turn_guard->live()) {
                                        io.transform_last_row = {};
                                        io.logits_last_row = false;
                                    }
                                }
                                if (turn_hybrid) turn_hybrid->commit(std::span(&next, 1));
                                const bool propose = c.dspark && !io.transform_last_row && c.steps-at > 1;
                                if (propose) {
                                    const auto cap = std::min({c.fixed, c.steps-at-1, strix::ds41::dspark::block_size});
                                    strix::ds41::dspark::Draft d{};
                                    if (turn_hybrid) turn_hybrid->prepare(cap);
                                    if (!turn_hybrid || !turn_hybrid->skip_neural_draft()) {
                                        DeviceScope ds(ddev);
                                        d = drafter->draft(next);
                                        k = cap;
                                    }
                                    const auto prefix = std::span<const std::uint32_t>(d.tokens).subspan(1, k);
                                    const auto copy = turn_hybrid ? turn_hybrid->select(prefix, controller.hybrid_prices(d, k)) : prefix;
                                    rows.insert(rows.end(), copy.begin(), copy.end());
                                    k = static_cast<unsigned>(copy.size());
                                }
                                if (k && window_engram_prefetch) p.prefetch_engram(rows);
                                WindowTimes wt;
                                if (rows.size() > 1U) tier->set_spec_pass(static_cast<std::uint32_t>(rows.size()));
                                const auto result=run_window(rows,wt);
                                const auto accepted = static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(
                                    std::span<const std::uint32_t>(rows).subspan(1), result.tokens));
                                const auto kept=accepted+1;next=result.tokens[accepted];
                                if (rows.size() > 1U) tier->commit_spec_pass(kept);
                                if (io.transform_last_row) {
                                    next = strix::serve::select_greedy_row(
                                        static_cast<std::uint32_t>(guard_tokenizer->vocab_size()), result.logits);
                                }
                                session_request->session_output.insert(session_request->session_output.end(),rows.begin(),rows.begin()+kept);
                                save_rows(rows,result,kept,true);p.commit_window(kept,next);
                                if (turn_hybrid && propose) {
                                    turn_hybrid->observe(accepted, result.tokens);
                                    turn_hybrid->commit(std::span<const std::uint32_t>(rows).subspan(1, accepted));
                                }
                                if(c.dspark)append_committed(kept);at+=kept;f.emitted+=kept;
                                if(decode_progress.ready(++decode_windows,at==c.steps))session_progress("decode",at,c.steps);
                            }
                            if (turn_guard) {
                                io.transform_last_row = {};
                                io.logits_last_row = false;
                                emit("{\"event\":\"thinking\",\"closure_reason\":" + rs::json_str(turn_guard->closure_reason()) + "}");
                            }
                            f.consumed=f.accepted=p.position();f.pending=next;
                            f.draft=c.dspark?p.position():0;++f.turns;
                            if(session_request->automatic){f.emitted=c.steps;f.turns=1;}
                            const auto ts=std::chrono::steady_clock::now();
                            session_progress("capture");
                            auto snapshot=session_capture_now(f);
                            snapshot.lineage=session_request->session_input->snapshot.lineage;
                            sc::require(session_request->session_input->snapshot.committed_generation<UINT64_MAX,"session generation exhausted");
                            snapshot.committed_generation=session_request->session_input->snapshot.committed_generation+1;
                            session_progress("captured");
                            session_capture_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ts).count();
                            session_validate(snapshot);
                            if(!c.dump.empty()) {
                                session_request->session_logits.flush();session_request->session_token_dump.flush();
                                sc::require(bool(session_request->session_logits)&&bool(session_request->session_token_dump),"session dump flush failed");
                                sc::write_file(c.dump+".attention.bin",snapshot.attention);
                                sc::write_file(c.dump+".drafter.bin",snapshot.drafter);
                                sc::write_file(c.dump+".frontier.bin",snapshot.frontier.encode());
                            }
                            session_request->pending_turn.emplace(std::move(snapshot));
                        }
                    }
                    }
                    if(!session_request->pending_turn)session_progress("complete");
                    const auto& saved=session_request->pending_turn ? *session_request->pending_turn : session_resources->ram.get(c.id);
                    std::ostringstream output_ids;output_ids<<"[";
                    for(std::size_t j=0;j<session_request->session_output.size();++j)output_ids<<(j?",":"")<<session_request->session_output[j];
                    output_ids<<"]";
                    session_request->session_result="{\"tokens\":"+output_ids.str()+",\"session\":"+rs::json_str(c.id)+",\"operation\":"+rs::json_str(c.op=="restore"?"resume":c.op)+
                        ",\"restored_tokens\":"+std::to_string(session_request->restored_tokens)+
                        ",\"fresh_tokens\":"+std::to_string(session_request->session_tokens.size()+session_request->session_prefix.size())+
                        ",\"history_hit\":"+(session_request->history_hit?"true":"false")+
                        ",\"recomputed\":"+(session_request->recompute?"true":"false")+
                        ",\"durability\":"+rs::json_str(c.op=="checkpoint"?c.durability:"ram")+
                        ",\"bytes\":"+std::to_string(saved.size())+",\"consumed\":"+std::to_string(saved.frontier.consumed)+
                        ",\"emitted\":"+std::to_string(saved.frontier.emitted)+",\"pending\":"+std::to_string(saved.frontier.pending)+
                        ",\"compat\":"+rs::json_str(session_resources->compat)+",\"attention_sha256\":"+rs::json_str(sc::sha(saved.attention))+
                        ",\"lineage\":"+rs::json_str(saved.lineage)+",\"generation\":"+std::to_string(saved.committed_generation)+
                        ",\"drafter_sha256\":"+rs::json_str(sc::sha(saved.drafter))+",\"frontier_sha256\":"+rs::json_str(sc::sha(saved.frontier.encode()))+
                        ",\"read_verify_ms\":"+std::to_string(session_read_verify_ms)+",\"restore_copy_ms\":"+std::to_string(session_copy_ms)+
                        ",\"capture_ms\":"+std::to_string(session_capture_ms)+",\"write_fsync_ms\":"+std::to_string(session_disk_ms)+
                        ",\"wall_ms\":"+std::to_string(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count())+"}";
                };

                // 1. the request's configuration: nothing on the device is touched, any error is the request's (rc 2)
                try {
                    args = rs::read_args_file(spool.running(*name));
                    if(!session_config.enabled&&!sc::explicit_request(args))sc::ignore_name(args);
                    const bool control = args.size() == 1U && (args[0] == "--quit" || args[0] == "--ping");
                    request_sampler = rs::take_sampling_args(args);
                    session_attempt=std::any_of(args.begin(),args.end(),[](const auto& a){return a.rfind("--session",0)==0;});
                    if (session_attempt && request_sampler)
                        throw rs::SamplingReject("--temperature above zero is unavailable with --session");
                    if (control) {
                        quit = args[0] == "--quit";
                        ping = !quit;
                    } else if (session_attempt) {
                        session_request.emplace();
                        session_used=true;
                        // Validate against the launch configuration, not an earlier ordinary request's values.
                        std::tie(PERSIST_RUNTIME_VARS)=launch_runtime;
                        apply_env();
                        if(!sc::explicit_request(args)) {
                            auto& r=*session_request;r.automatic=true;
                            r.session_command.id=sc::automatic_name(args);
                            rs::check_request_args(args);parse_args(args);
                            // automatic_name admits no numerical overrides.
                            r.ring_eligible=ring_bytes && image_file.empty() && !qual;
                            if (phases_arg == "auto") phases_arg = "chats0";
                            prepare_request();note_plain(*name);
                            sc::require(phases.size()==1&&chats_arg.find(',')==std::string::npos,"named prompt requires one phase and chat");
                            auto& c=r.session_command;c.used=true;c.op="turn";c.steps=chat_steps;c.dump=qual_dump;
                            if(phases[0]=="chats0")c.dspark=false;
                            else {
                                sc::require(phases[0].rfind("schats0f",0)==0&&phases[0].size()==9&&phases[0].back()>='1'&&phases[0].back()<='5',"named prompt requires chats0 or schats0f1..5");
                                c.dspark=true;c.fixed=static_cast<std::uint32_t>(phases[0].back()-'0');
                            }
                            const auto& prompt=seqs.at(std::stoul(chats_arg)).second;
                            r.full_history=session_seed_holder.materialize(imported0).tokens;
                            r.full_history.insert(r.full_history.end(),prompt.begin(),prompt.begin()+std::min<std::size_t>(chat_prompt,prompt.size()));
                            open_outputs();configure_request();
                            r.runtime=std::make_tuple(PERSIST_RUNTIME_VARS);
                        } else session_request->session_command=sc::parse(args);
                        try{session_preflight();}
                        catch(...) {
                            // A name-only request whose automatic admission failed runs as the ordinary
                            // request it names: the full prompt from scratch, the same as without sessions.
                            if(!(session_request->automatic&&session_admission_checked&&!session_operational))throw;
                            std::cerr<<"session cache: off for this request ("<<session_config.reason<<"); running it without a session\n";
                            session_request.reset();session_attempt=false;session_used=false;sc::ignore_name(args);
                        }
                    }
                    if (!session_attempt && !quit && !ping) {
                        rs::check_request_args(args, request_sampler.has_value());
                        std::tie(PERSIST_RUNTIME_VARS) = launch_runtime;  // req_env = the launch --env list
                        parse_args(args);                                    // + the request's
                        apply_env();
                        if (reset_cache != "warm" && reset_cache != "open") usage("--reset-cache warm | open");
                        if (reset_cache == "open" && !TierSite::can_reset_cache()) usage("--reset-cache open: this build's tierstream has no ts_dg_reset_open");
                        if (!TierSite::can_set_sched() && (wb_defer != launch_wb_defer || flush_ready != launch_flush_ready))
                            usage("--wb-defer / --flush-ready: this build's tierstream has no ts_dg_set_sched (a new worker is needed)");
                        prepare_chat_request();
                        note_plain(*name);
                        if (std::uint64_t{imported.position} + needed_extra64() > o.max_positions)
                            usage("the request needs more positions than the worker's --max-positions capacity");
                        for (const auto& ph : phases) {
                            if (ph.rfind("gsmoke", 0) == 0 || ph.rfind("csmoke", 0) == 0)
                                usage("gsmoke / csmoke are not served (temporary capture destinations end up in graphs)");
                            const bool hooks = ph.rfind("pressure", 0) == 0 || ph.rfind("smokep", 0) == 0 || ph.rfind("wsmokep", 0) == 0 || ph.rfind("wforcep", 0) == 0;
                            if (hooks && !tier_test_hooks) usage(("phase " + ph + " needs a worker opened with --test-hooks").c_str());
                            const bool drafts = ph.rfind("spec", 0) == 0 || (phases_arg != "auto" && ph.rfind("schats", 0) == 0);
                            if (drafts && !drafter) usage(("phase " + ph + " needs a worker loaded with --draft").c_str());
                        }
                        open_outputs();
                        configure_request();
                    }
                } catch (const std::exception& e) {
                    if(session_attempt)++session_refusals;
                    if(const auto* failure=dynamic_cast<const sc::Error*>(&e))session_error=*failure;
                    sampling_rejected = request_sampler.has_value() || dynamic_cast<const rs::SamplingReject*>(&e) != nullptr;
                    rc = 2;
                    error = e.what();
                }
                // 2. the run: a failed gate is the request's (rc 1, the next request resets everything); an exception
                // means the device / library state is not trusted any more: answer and exit (fatal)
                if (rc == 0 && !quit && !ping) {
                    try {
                        emit("{\"event\":\"request_start\",\"name\":" + rs::json_str(*name) + ",\"seq\":" + std::to_string(served) +
                             (request_sampler ? rs::sampling_receipt_fields(request_sampler->policy(), request_sampler->penalties) : std::string{}) + "}");
                        if (!session_used && reset_cache == "open") {  // the expert cache back to the open state (quiescent: drained above)
                            drain_request_state();
                            const auto tr = std::chrono::steady_clock::now();
                            tier->reset_cache();
                            emit("{\"event\":\"reset_cache\",\"mode\":\"open\",\"ms\":" +
                                 std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count()) + "}");
                        }
                        if(session_used) {failures=0;chat_plain.clear();session_execute();}
                        else {if(session_resources)session_resources->ram.clear_active();reset_request_state();run_request();}
                        flush_deferred();  // the last step's record (and its compare) before the verdict
                        // this request's plain arms against the earlier requests' (then kept for the next requests)
                        if (!request_sampler) {
                            for (const auto& [k, v] : chat_plain) {
                                const std::string c = k.substr(k.rfind('-') + 1);
                                const auto it = worker_canon.find(canon_key(c));
                                if (it == worker_canon.end()) {
                                    worker_canon.emplace(canon_key(c), v);
                                } else if (!std::equal(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(std::min(v.size(), it->second.size())), it->second.begin())) {
                                    emit("{\"event\":\"chat_tokens_cross\",\"key\":\"" + k + "\",\"pass\":false}");
                                    ++failures;
                                } else if (v.size() > it->second.size()) {
                                    it->second = v;  // the same prefix, longer: keep the longer
                                }
                            }
                        }
                        rc = failures ? 1 : 0;
                        if (failures && !serve_keep_on_fail) {  // a failed gate ends the worker (qualification default)
                            error = "a gate failed (" + std::to_string(failures) + "): the worker exits (--serve-keep-on-fail to continue)";
                            fatal = true;
                        }
                    } catch (const std::exception& e) {
                        rc = 1;
                        error = e.what();
                        if(const auto* failure=dynamic_cast<const sc::Error*>(&e))session_error=*failure;
                        fatal = !session_used || session_device_touched; // CPU control failures leave the device intact
                    }
                    if (!fatal) {
                        try {  // quiescent before the answer: Engram reads and every queued copy / write-back retired
                            p.wait_io();
                            STRIX_CUDA_CHECK(cudaDeviceSynchronize());
                        } catch (const std::exception& e) {
                            rc = 1;
                            error = e.what();
                            fatal = true;
                        }
                    }
                    if (meter && !fatal) {  // quiescent: the request's peak against the caps
                        try {
                            if (!budget_point("request", *name) && caps.capped()) {
                                ++failures;
                                rc = 1;
                                if (error.empty()) error = "budget: a measured peak exceeds a total cap (see the budget event)";
                            }
                        } catch (const std::exception& e) {
                            rc = 1;
                            error = e.what();
                            fatal = true;
                        }
                    }
                    if (session_used && session_request->pending_turn) {
                        const auto& id = session_request->session_command.id;
                        try {
                            session_resources->ram.finish_turn(id, std::move(*session_request->pending_turn), rc == 0);
                            if (rc == 0) {
                                session_resources->names.admitted(id);
                                session_progress("complete");
                            }
                        } catch (const std::exception& e) {
                            rc = 1;
                            error = e.what();
                            fatal = true;
                        }
                        if (rc != 0) session_request->session_result = "null";
                    }
                    if (!error.empty()) emit("{\"event\":\"error\",\"what\":" + rs::json_str(error) + "}");
                    emit("{\"event\":\"request_end\",\"name\":" + rs::json_str(*name) + ",\"rc\":" + std::to_string(rc) +
                         p.weight_io_fields() + "}");
                    ++served;
                }
                const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req).count();
                std::ostringstream os;
                os << "{\"name\":" << rs::json_str(*name) << ",\"rc\":" << rc << ",\"load_id\":" << load_id << ",\"served\":" << served
                   << (session_used ? ",\"session_result\":"+session_request->session_result : std::string{}) << ",\"wall_s\":" << wall_s << ",\"failures\":" << failures << ",\"fatal\":" << (fatal ? "true" : "false")
                   << ",\"quit\":" << (quit ? "true" : "false") << ",\"json\":" << rs::json_str(json_out);
                if (request_sampler && rc != 2) os << rs::sampling_receipt_fields(request_sampler->policy(), request_sampler->penalties);
                if((session_attempt||sampling_rejected)&&!error.empty()) {
                    const auto failure=session_used?session_error.value_or(sc::protocol_error(error)):sc::Error("invalid_request",400,error);
                    os<<",\"error\":{\"code\":"<<rs::json_str(failure.code)
                      <<",\"message\":"<<rs::json_str(error)<<"},\"status\":"<<failure.status<<"}";
                } else os<<",\"error\":"<<rs::json_str(error)<<"}";
                if (js.is_open()) js.flush();
                if (tl.is_open()) tl.flush();
                if (trace_out.is_open()) trace_out.flush();
                spool.finish(*name, os.str());
                idle_from = std::chrono::steady_clock::now();
                if (fatal) residency_save.clear();  // the failed step may have closed the tier
                if (fatal || quit || (serve_max != 0U && served >= serve_max)) break;
            }
            g_serving = false;
            spool.release();
            failures = 0;
        }
#endif
        if (!residency_save.empty()) {  // after the terminal drain
            const auto keys = tier->residency(/*for_seed=*/true);
            rs::write_atomic(residency_save, strix::tier::encode_seed(keys, seed_units, target_sha256, tier->residency_heat()));
            emit("{\"event\":\"residency_saved\",\"keys\":" + std::to_string(keys.size()) + "}");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-cuda-ds41-replica: %s\n", e.what());
        emit(std::string("{\"event\":\"error\",\"what\":\"") + e.what() + "\"}");
        return 1;
    }
    return failures ? 1 : 0;
}
