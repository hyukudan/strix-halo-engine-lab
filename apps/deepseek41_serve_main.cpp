#include "device/hip_cost_identity.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/token_sampling.hpp"
#include "strix/ds41_dense_plan.hpp"
#include "strix/ds41_state_transfer_v2.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/device/linux_dpm_boost_guard.hpp"
#include "strix/env_flags.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/pair/mode.hpp"
// strix-deepseek41-serve: DeepSeek V4.1 Flash served by a two-node engine group (EP experts, TP attention).
// Rank 0 runs the OpenAI/Anthropic-compatible HTTP front end (strix_serve) and the continuous-batching scheduler; rank
// 1 has no API and is driven by rank 0 over the communicator: before every step rank 0 sends a control block (the
// rows of the step and the slots to reset), both ranks run BatchForward::step on the same rows, and both hold the
// same greedy tokens. Requests are admitted between steps while slots are free (continuous admission); their prompts
// are read in chunks of rows next to the decoding requests. Greedy decoding only: every request's tokens are those
// of running it alone.
//
//   strix-deepseek41-serve MODEL.gguf --rank R --transport usb4auto|usb4gpu|tcp-listen:P|tcp-connect:H:P|emulate
//   strix-deepseek41-serve MODEL.gguf --transport single   (world 1: one node holds every expert, no peer)
//       [--group-manifest FILE] [--layers 40] [--context 4096] [--slots 8] [--prompt-rows 8] [--tp-attention]
//       [--pool-positions N] (a shared KV pool of N positions over all slots: a request holds prompt + max_tokens of it)
//       [--engram-direct] [--http-bind 127.0.0.1] [--http-port 0] [--http-api-key-file F] [--http-max-queue 64]
//       [--http-max-connections 64] [--http-responses on|off] [--http-capabilities on|off]
//       [--http-stream-receipts on|off] [--http-sse-keepalive 10] [--model-id deepseek-v4.1-flash] [--default-max-tokens 16384]
//       [--skeleton-planner-tokens N] [--allow-remote-planner] [--planner-url URL]
//       [--default-thinking off|on] (chat mode of requests that set neither enable_thinking nor thinking.type)
//       [--http-sampling reject|greedy] (a route that only decodes greedy, the staged tail: a request with
//        temperature > 0 answers 400 (reject, default) or runs greedy and says so in its strix block (greedy))
//       [--connect-timeout 60] [--peer-timeout 60]
//       [--serve-route auto|native|cohort] [--prefill-path rows|device] [--prefill-rows 4096] [--prefill-min 0]
//       [--vision VISION.gguf|CHECKPOINT_DIR]
//       [--prefix-ring-mb 512] [--prefix-ring-dir DIR] [--prefix-cache-mb 512] [--prefix-cache-ceiling-mb M] [--prefix-block 256] [--prefix-reserve-mb 8192] [--import-parked 1] [--import-timeout-ms 300000]
//       [--prefix-cache-dir DIR [--prefix-cache-disk-mb 0]] [--prefix-before-tail] [--prefix-session-snapshots]
//       [--cache-profile agent|off] [--no-prefix-cache] [--no-prefix-disk] [--no-prefix-before-tail]
//       [--no-prefix-session-snapshots] [--prefix-inrun-snapshots [--prefix-inrun-reach 0]] [--no-prefix-inrun-snapshots] (agent default)
//       [--dspark DSPARK.gguf [--dspark-window controller|balanced|expert:GBps|fixed:R] [--dspark-vocab SPEC] [--dspark-ranks 2|1]
//        [--dspark-max-inflight 4] [--no-graphs]]   (drafts on both ranks by default; plain steps while > N sequences participate)
//       [--hetero-listen HOST:PORT --hetero-token-file FILE [--hetero-cut 22] [--hetero-groups 2|1]]   (split decode, see below)
//   strix-deepseek41-serve MODEL.gguf --describe-json: tensormeld/engine-describe-v1 (roles, capabilities, group mode and the
//       model's parts descriptor, from the file header only)
//   strix-deepseek41-serve MODEL.gguf --describe-capabilities-json [--context N] [--slots N] [--layers 40]: the group
//       launch description (strix/engine-capabilities-v1: memory per rank, API, argv template)
//
// Split decode (opt-in, ds41_hetero_stage.hpp, strix/ds41-pipeline-multi-v1): with --hetero-listen, rank 0 waits for a
// FRONT of sequence slots (strix-cuda-ds41-multi-front on the workstation GPU) before READY; every batch step's layers
// [0, cut) run there, one SEQ_STEP per request segment, and the pair runs [cut, 40) and the head on the boundaries
// (BatchForward::step_boundary, rank 0 forwards them to rank 1). A device prefill runs on the pair as usual; its state
// goes to the FRONT's slot (layers [0, cut)) before the request's first step; prompts read in rows go through the FRONT.
// DSpark windows work as before (the FRONT drops a window's rejected rows with the next step of the slot); the
// controller costs each step with its whole wall. Not with the prefix cache (the pair does not keep layers [0, cut)).
// --hetero-groups 2 (default): the decoding requests in two groups (slot parity); a group's next rows (its DSpark plan
// parked in the speculator) go to the FRONT as soon as its step ends, so the FRONT runs one group while the pair steps the
// other. Every admission, cancellation, import or drain first runs the plans in flight (in their order).
// Every request's tokens are those of the pair alone (bitwise in the identity without the trellis shared expert,
// which the FRONT runs in IEEE order).
//
// Events (one JSON line each on stdout): {"event":"READY",...} when a rank serves (rank 0 after its HTTP listener is
// up), {"event":"POISONED","reason":...} before a non-zero exit (peer lost, engine failure, group mismatch),
// {"event":"STOPPED"} after a clean stop (SIGINT/SIGTERM: stop admitting, finish the running requests, stop rank 1).
// The group manifest (TensorMeld, strix/group-manifest-v1) gives group_id, epoch, rank, transport, http, context and
// slots; both ranks check the group, executable, model and resolved pair contract in the startup hello.
//
// --prefill-path device: an admitted request's prompt (of at least --prefill-min tokens) is run by the two-rank device
// prefill (DevicePrefill, both ranks; rank 0 sends a prefill command and the prompt over the control channel) instead
// of rows of the batch steps; the prefill reads the BatchForward's weights in place (one copy per node), runs pieces
// of at most --prefill-rows rows, and its attention state is imported into the request's slot, which then decodes as
// usual. Same tokens as the rows path (the prefill's rows equal the decode step's). The other requests wait during the
// prefill (no decode steps run).
// --prefix-cache-mb M (device path): a prefix cache of attention states on the host, M MiB (deepseek41_prefix_cache.hpp):
// a prompt whose beginning was prefilled before resumes from the longest cached block boundary; each rank keeps its own
// copy (the state is replicated), rank 0 decides hits and both ranks agree capture admission from fresh MemAvailable
// after predicted allocations and --prefix-reserve-mb. Rank 1 checks it holds the same entry. The cache lives on the host, apart from the KV
// pool: it never takes room from live requests.
// --prefix-cache-dir DIR (with --prefix-cache-mb): a disk tier of the cache in DIR/<namespace tag>/rank<R> on each rank's
// own disk (the tag covers the weights overlay, trellis, decode identity: prefix_namespace_from_env; both ranks must agree), at
// most --prefix-cache-disk-mb MiB (0: no limit): every inserted block and snapshot is written through (writer thread),
// a lookup also finds what only the disk holds and reads it back (then promoted into RAM). At start each rank rebuilds
// its index from its files (another model, bad checksums, orphans ignored) and the ranks keep the entries both hold.
// A hit that reads the disk is all-or-nothing on the two ranks: after reading, they exchange whether it verified; if
// either failed, both drop that path from the disk tier and run the prompt as a miss.
// --prefix-before-tail: a prompt's prefill also ends a run (and inserts a snapshot) one block before its last full
// block, so an edited last block resumes close to the end (one more run split per prompt).
// --dspark: DSpark windows inside the batch steps (BatchSpeculator): rank 0 drafts for every decoding request (one
// drafting context per slot) and verifies the windows in the steps; every request still gets exactly its greedy
// tokens alone. A request whose prompt the device prefill read drafts from the rows it generates (its context starts
// at the prompt's end). The commits that dropped window rows travel in the next control block.
// --prefix-inrun-snapshots (with a prefix cache): the snapshots at the shared block, the last full block and (before-tail)
// one block before it are taken inside the prefill runs (DevicePrefill::set_snapshot_points / export_state_at) instead
// of ending a run there: a run split reads every routed expert once more and replays the decoder cone again (~0.2 s
// per split on the pair). The runs end only every --prefill-rows rows and at the prompt's end. Same states, bitwise;
// such a snapshot does not know the token after it (never a whole-prompt hit). Chat requests also snapshot the last
// block boundary of their system prompt + tools (GenerationJob::stable_prefix), so the next conversation with the same
// system prompt resumes there from its first turn.
// --prefix-session-snapshots: when a decoding request reaches a block boundary, its slot's state is inserted (only the
// KV entries the cache lacks are copied from the device): a conversation's next turn resumes after the generated
// tokens when the client sends them back unchanged. The snapshot does not know its logits (FNV 0).
//
// Imported prefill states (a prefill that ran elsewhere, e.g. on another device): POST /admin/import-state on rank 0
// with the bytes of a strix/ds41-attention-state-v1 file as the body (application/octet-stream; optional headers
// X-State-Format, X-State-Sha256 checked when given, X-State-Reserve-Tokens = KV pool room after the state, default
// --default-max-tokens). Rank 0 sends the bytes to rank 1 over the communicator, both ranks import them into a free
// slot (BatchForward::import_state) and the slot stays parked; the reply is {"imported":true,"position":P,"sha256":...}
// with the server's timings. The next request whose prompt starts with the state's tokens takes the parked slot
// without a prefill: a prompt equal to the state's tokens gets the state's next token as its first token at once and
// decodes from there; a longer prompt reads only its remaining tokens. At most --import-parked N states are parked
// (default 1, the oldest goes first); a request that needs a slot while none is free takes a parked one's slot.
// The import runs between batch steps (the decoding requests wait for it). Nothing changes when no state is imported.
//
// STRIX_DS41_SERVE_SCHED (device path; default interleave): decode-priority scheduling, decided by rank 0 alone
// (deepseek41_serve_sched.hpp). defer: a prompt whose device prefill would stall decoding requests waits in an admission
// queue until nobody decodes, it waited STRIX_DS41_SERVE_SCHED_STARVE_MS, or N x T_dev(P) <= the decoders' remaining
// time; a state imported for it meanwhile is taken without a prefill. interleave: the prefill runs as a task of units
// (prefill command with the task flag, then prefill_unit commands), one unit after each batch step of the decoding
// requests; rank 1 runs the same units in the same order. STRIX_DS41_SERVE_PREFILL_LOG=1: rank 1 logs its prefills'
// next token and logits FNV too (exactness gates).
#include "strix/deepseek41_attention_state.hpp"
#include "strix/deepseek41_state_frames.hpp"
#include "strix/handoff.hpp"
#include "strix/deepseek41_serve_control.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/deepseek41/dspark/deepseek41_batch_dspark.hpp"
#include "strix/levers.hpp"

#include "ds41_hetero_stage.hpp"
#include "strix/deepseek41_batch_forward.hpp"
#include "strix/deepseek41_batch_schedule.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_files.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_shortlist.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "strix/tier/draft_admission.hpp"
#include "strix/deepseek41/dspark/hip_ds41_dspark.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/step_gap.hpp"
#include "strix/serve/ready_warm.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_prefix_cache.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"  // mixed_row_cost_enabled: the shared pricing switch
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_burst_scheduler.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/batch_sampling.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/ds41_fast_profile.hpp"
#include "strix/deepseek41_plan.hpp"
#include "strix/deepseek41_serve_cache_policy.hpp"
#include "strix/deepseek41_cache_lease.hpp"
#include "strix/deepseek41_prefix_lockstep.hpp"
#include "strix/deepseek41_session_cache.hpp"
#include "strix/serve/session_api.hpp"
#include "strix/serve/session_reservation.hpp"
#include "deepseek41/http_session_owner.hpp"
#include "strix/deepseek41_describe.hpp"
#include "strix/deploy/binding.hpp"
#include "strix/deepseek41_serve_observe.hpp"
#include "strix/deepseek41_serve_sched.hpp"
#include "strix/core/pack_residency.hpp"
#include "strix/ds41_engram.hpp"
#include "strix/ds41_expert_tp.hpp"
#include "strix/ds41_k2_experts.hpp"
#include "strix/ds41_pipeline_identity.hpp"
#include "strix/ds41_trellis.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/session/cache_identity.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/pair/embed_frame.hpp"
#include "strix/pair/state_commit.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "deepseek41/vision_splice.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/remote_planner.hpp"
#include "strix/serve/cache_retention.hpp"
#include "strix/serve/final_logit_rows.hpp"
#include "strix/serve/prefill_admission.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/reasoning_effort.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/deepseek_chat.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/model_data/deepseek_v4_1_flash_1214.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "deepseek41/serve/ds41_cohort.hpp"
#include "deepseek41/serve/ds41_cohort_dspark.hpp"
#include "deepseek41/serve/ds41_cohort_samples.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/native_loop_service.hpp"
#include "strix/serve/rtx_prefill_client.hpp"
#include "deepseek41/serve_entry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

// --pool-positions: a request reserves prompt + max_tokens + 1 positions (the row its next step writes), capped at the
// context; the shared per-request rule (strix/serve/session_reservation.hpp, same as the CUDA Qwen server) with no
// granule (the pool hands out exact position ranges).
strix::serve::ReservationRule pool_rule(std::uint64_t context) { return {context, 1U, 1U, 1U}; }

using strix::deepseek41::BatchForward;
using strix::deepseek41::BatchRow;
using strix::deepseek41::BatchSequence;
namespace serve = strix::serve;

strix::device::LinuxDpmBoostGuard& decode_power() {
    static strix::device::LinuxDpmBoostGuard guard([]() -> std::string {
        const auto* bound = strix::device::hip_bound();
        if (!bound || bound->visible.arch != "gfx1151" || bound->visible.pci.empty()) return {};
        return "/sys/bus/pci/devices/" + bound->visible.pci + "/power_dpm_force_performance_level";
    }());
    return guard;
}
using Clock = std::chrono::steady_clock;

namespace sampling_defaults = strix::model_data::deepseek_v4_1_flash_1214::sampling;

struct Args : strix::deepseek41::ServeCachePolicy {
    bool hybrid_proposer = false, layer_span_prefill = false;
    std::optional<bool> span_request;
    std::filesystem::path native_experts;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    bool ooo_subset = false;
    ::strix::tier::Options tier_options;
    bool hip_hit_graphs = false;
#endif
    strix::TokenSamplerOptions sampler_options{};
    std::string model, transport = "usb4auto", manifest, http_bind = "127.0.0.1", api_key_file, model_id = "deepseek-v4.1-flash";
    std::string group_id = "local";
    strix::session::CacheIdentity assets;  // frozen for hello, disk admission and worker status
    std::string draft_sha256;
    bool http_bind_set = false, http_port_set = false;  // the user chose the listener address (else strix-serve's own applies)
    std::uint64_t epoch = 0;
    std::uint32_t rank = 0, layers = 40, context = 4096, slots = 4, prompt_rows = 8, http_port = 0, max_queue = 64, max_connections = 64;
    // 2: the pair (rank 0 leads, rank 1 follows); 1: --transport single, one process holds every expert and serves alone
    // (BatchForward / DevicePrefill world 1: no peer, no communicator; every peer agreement is with this rank itself)
    std::uint32_t world = 2;
    [[nodiscard]] bool single() const noexcept { return world == 1U; }
    std::uint32_t pool = 0;  // BatchForwardOptions::pool_positions (0: every slot owns `context` positions)
    bool pool_explicit = false;
    std::uint32_t default_max_tokens = sampling_defaults::default_max_tokens;
    std::optional<std::uint32_t> skeleton_planner_tokens;
    bool allow_remote_planner = false;
    std::string planner_url;
    bool http_responses = true, http_capabilities = true, http_stream_receipts = true;  // ApiConfig defaults (on)
    bool default_thinking = sampling_defaults::default_thinking;
    bool http_sampling_greedy = false;  // --http-sampling greedy: a greedy-only route downgrades temperature > 0 instead of 400
    double http_sse_progress_interval = 1.0;
    double http_sse_keepalive = 10.0;                                                    // seconds, 0: off
    std::uint32_t import_parked = 1;  // imported states parked in slots at most (POST /admin/import-state)
    bool import_parked_set = false;
    std::uint32_t import_timeout_ms = 300000;  // receiver deadline from enqueue to commit
    bool pair_import_commit = true;  // rank 0 selects the protocol in the import command
    std::uint32_t import_frames_port = 0;  // --import-frames PORT: the same imports as strix::handoff sessions (0: off)
    std::string import_state_identity;     // --import-state-identity ID: optional expected identity for /admin/import-state/v2
    std::string rtx_prefill_url;           // --rtx-prefill URL: opt-in automatic RTX prefill offload (empty: off)
    std::string rtx_prefill_handoff;       // --rtx-prefill-handoff URL: explicit local /admin/import-state/v2 callback URL
    std::uint32_t rtx_prefill_min_tokens = 2048;  // --rtx-prefill-min-tokens N
    bool rtx_prefill_v1 = false;           // --rtx-prefill-v1: force legacy monolithic /admin/import-state callback
    unsigned connect_timeout = 60, peer_timeout = 60;
    bool tp = true, engram_direct = true, describe = false, describe_parts = false;
    bool device_prefill = true;                      // --prefill-path device (default since P15; rows = the batch steps)
    std::uint32_t prefill_rows = 4096, prefill_min = 0;
    std::function<std::uint64_t(std::uint32_t, std::uint32_t)> vision_peak;
    std::string vision;  // --vision FILE: image input on the HTTP front door (rank 0 only; needs the device prefill path). Empty: off
    serve::PrefillAdmission prefill_admission;
    bool prefill_rows_auto = false;  // --prefill-rows auto: resolved after the weights load (auto_prefill_rows)
    // The automatic whole-prompt capacity can be wider than ordinary scheduler pieces.
    [[nodiscard]] std::uint32_t piece_rows() const noexcept {
        return prefill_admission.piece_rows ? prefill_admission.piece_rows : prefill_rows;
    }
    std::string session_dir;
    std::uint64_t session_ram_bytes = 0; // injected by pair_defaults after route/memory checks
    std::uint64_t session_max_parked = 8, session_disk_bytes = 0;

    bool session_explicit = false;
    // DSpark windows inside the batch steps (--dspark DSPARK.gguf): the drafter on rank 0, one drafting context per slot
    std::string dspark, dspark_window = "controller", dspark_vocab = "full";
    bool no_spec = false;  // --no-dspark / the shared opt-out: the cohort route drafts no rows
    // STRIX_DS41_SPEC_ARBITER=1 (opt-in), no --dspark: the batch steps carry copy windows chosen per request by the
    // shared selector (strix/spec/selector/cohort_arms.hpp) without a drafter
    bool copy_windows = false;
    std::uint32_t dspark_ranks = 2;  // 2 (default since P17.2): a drafter on each rank, requests draft on rank slot % 2; 1: rank 0
    bool decode_logits_fnv = false;
    bool allow_graphs = true;  // --no-graphs vetoes target and draft graphs on this rank
    // --dspark-max-inflight: draft only while <= N sequences participate (0: always). Unset: every request that can hold
    // its row plus a draft in one step (serve::drafting_lanes of the step rows: 4 at 8 rows, 8 at the model's 16).
    std::uint32_t dspark_max_inflight = UINT32_MAX;
    std::uint32_t dspark_seed_rows = 128;  // the device prefill keeps the inputs of its last rows for the drafter (0: none)
    std::string hetero_listen, hetero_token;  // split decode (ds41_hetero_stage.hpp)
    std::uint32_t hetero_cut = 22, hetero_groups = 2;
    std::string deploy;
    bool deploy_check = false;
    std::optional<strix::pair::StartupMode> pair_mode;
    // Auto and cohort share the text server and its KV owner. Native also supports the legacy session and handoff APIs.
    serve::DecodeRoute decode_route = serve::DecodeRoute::native;
    [[nodiscard]] bool cohort() const { return decode_route != serve::DecodeRoute::native; }
    bool cohort_lane_spec = false;
    // Cohort route: the round's sampled rows and each sampled window in one collective forward call
    // (STRIX_DS41_COHORT_SAMPLE_BATCH=1; default one call per row). Both ranks must agree: the hello compares it.
    bool cohort_sample_batch = false;
    std::shared_ptr<const strix::deploy::Spec> deploy_spec;
    std::shared_ptr<const strix::deploy::Plan> deployment_plan;
};

// Fill only compatible implicit settings, then apply order-independent OFF vetoes.
void apply_cache_profile(Args& a) {
    const char* dir = ::strix::levers::raw("STRIX_DS41_PREFIX_DIR");
    const char* home = strix::envcfg::lookup_unrecorded("HOME");
    // DAYAUDIT 1: no stored state under a prefill whose continuation differs from its cold run (same rule, both ranks:
    // the FAST levers are agreed by the pair); the session cache resumes through the same import + extend
    a.continuation_decline = strix::deepseek41::prefix_continuation_decline();
    a.resolve(a.device_prefill, !a.hetero_listen.empty(), !a.dspark.empty(), dir ? dir : "", home ? home : "");
    if (!a.continuation_decline.empty()) {
        a.session_ram_bytes = 0;
        a.session_dir.clear();
        std::fprintf(stderr, "prefix cache and session cache: off (%s)\n", a.continuation_decline.c_str());
    } else if (const auto session = strix::deepseek41::session_continuation_decline(); !session.empty()) {
        // the prefix tier resumes (prefill states, pinned by the whole prompt); states holding decoded rows do not
        a.session_ram_bytes = 0;
        a.session_dir.clear();
        a.prefix_session = false;
        std::fprintf(stderr, "session cache and session snapshots: off (%s)\n", session.c_str());
    }
}

void event(const serve::Json& e) {
    std::printf("%s\n", e.dump().c_str());
    std::fflush(stdout);
}
[[noreturn]] void poisoned(std::uint32_t rank, const std::string& reason) {
    serve::Json e = serve::Json::object();
    e.set("event", serve::Json("POISONED"));
    e.set("rank", serve::Json(static_cast<std::uint64_t>(rank)));
    e.set("reason", serve::Json(reason));
    event(e);
    std::_Exit(3);
}

std::string file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::uint64_t fnv(std::string_view s) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char c : s) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    return h;
}

std::string executable_sha256() {
    return strix::model_content_identity_hex(strix::pair::executable_identity());
}

// strix/group-manifest-v1 (TensorMeld): the fields this engine uses override the command line.
void apply_manifest(Args& a) {
    const auto m = serve::parse_json(file_text(a.manifest));
    const auto str = [&](const serve::Json* v) { return v && v->is_string() ? v->as_string() : std::string(); };
    const auto num = [&](const serve::Json* v, std::uint64_t fallback) { return v && v->is_number() ? static_cast<std::uint64_t>(v->as_int()) : fallback; };
    if (const auto schema = str(m.find("schema")); schema != "strix/group-manifest-v1")
        throw std::invalid_argument("group manifest: schema must be strix/group-manifest-v1, not '" + schema + "'");
    a.group_id = str(m.find("group_id"));
    if (a.group_id.empty()) throw std::invalid_argument("group manifest: group_id is required");
    a.epoch = num(m.find("epoch"), 0U);
    a.rank = static_cast<std::uint32_t>(num(m.find("rank"), a.rank));
    const auto world = num(m.find("world"), 2U);
    if (world != 1U && world != 2U) throw std::invalid_argument("group manifest: this engine group has world 1 or 2");
    if (const auto* t = m.find("transport"); t && t->is_object()) {
        const auto kind = str(t->find("kind"));
        if (kind == "single") a.transport = "single";
        else if (kind == "usb4_host_auto") a.transport = "usb4auto";
        else if (kind == "usb4_gpu_auto") a.transport = "usb4gpu";  // GPU-direct streams where the layout has them
        else if (!kind.empty()) throw std::invalid_argument("group manifest: unsupported transport kind " + kind);
        a.connect_timeout = static_cast<unsigned>(num(t->find("connect_timeout_s"), a.connect_timeout));
    }
    if (const auto* h = m.find("http"); h && h->is_object()) {
        if (const auto b = str(h->find("bind")); !b.empty()) { a.http_bind = b; a.http_bind_set = true; }
        if (h->find("port")) a.http_port_set = true;
        a.http_port = static_cast<std::uint32_t>(num(h->find("port"), a.http_port));
        if (const auto k = str(h->find("api_key_file")); !k.empty()) a.api_key_file = k;
    }
    a.context = static_cast<std::uint32_t>(num(m.find("context"), a.context));
    a.slots = static_cast<std::uint32_t>(num(m.find("slots"), a.slots));
    if (const auto* pool = m.find("pool_positions"); pool && pool->is_number()) {
        a.pool = static_cast<std::uint32_t>(num(pool, a.pool));
        a.pool_explicit = true;
    }
    if (const auto* model = m.find("model"); model && model->is_object())
        if (const auto id = str(model->find("id")); !id.empty()) a.model_id = id;
    if ((world == 1U) != (a.transport == "single"))
        throw std::invalid_argument("group manifest: world 1 is the transport kind \"single\" (and only it)");
}

std::uint32_t resolved_pool(const Args& a) {
    return a.cohort() ? serve::cohort_pool_positions(
        a.pool_explicit ? std::optional{a.pool} : std::nullopt, a.slots, BatchForward::configured_row_limit(), a.context)
        : a.pool;
}

std::uint32_t max_serve_slots(const Args& a) {
    // Native route slot bitsets (resets, snaps, writable, boundaries) are 32-bit and Control::op holds 63 pool ops;
    // keep native slots capped at 32 independently of the 64-bit sampled row mask.
    constexpr std::uint32_t kNativeMaxSlotMaskRows = 32U;
    return a.cohort()
               ? BatchForward::max_slots
               : std::min({BatchForward::configured_row_limit(), strix::deepseek41::batch_rows::sampled_mask_rows,
                           kNativeMaxSlotMaskRows});
}

strix::deepseek41::BatchForwardOptions forward_options(const Args& a, strix::dist::Communicator* comm, std::uint32_t rank) {
    strix::deepseek41::BatchForwardOptions o;
    o.allow_graphs = a.allow_graphs;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    o.native_experts = a.native_experts;
    o.ooo_subset = a.ooo_subset;
    o.tier_options = a.tier_options;
    o.tier_sha256 = strix::model_content_identity_hex(a.assets.model);
    o.hip_hit_graphs = a.allow_graphs && a.hip_hit_graphs;
#endif
    o.cohort_graphs = a.cohort();
    o.first_layer = !a.hetero_listen.empty() ? a.hetero_cut : 0U;
    o.layers = a.layers;
    o.max_positions = a.context;
    o.slots = a.slots;
    o.pool_positions = resolved_pool(a);
    o.rank = rank;
    o.world = a.world;
    o.communicator = a.single() ? nullptr : comm;
    o.tp_attention = a.tp && !a.single();
    o.engram_direct_io = a.engram_direct;
    o.sampling = a.hetero_listen.empty();
    o.capture_main_hidden = !a.dspark.empty() && (rank == 0U || a.dspark_ranks == 2U);  // the drafters' input rows
    return o;
}

// ---- the control channel: one fixed-size block per round, rank 0 -> rank 1 (rank 1 answers with its own) ----
namespace ds_control = strix::deepseek41::serve_control;
using ds_control::Command;
using ds_control::Control;
constexpr std::uint32_t kPrefillTask = 4U, kPrefillAbort = 8U, kPrefillDone = 16U;
// prefill command: the prompt holds virtual ids (an embed frame follows) or needs to sample its first output.
constexpr std::uint32_t kPrefillEmbeds = 32U, kPrefillSample = 64U, kPrefillIdleWhole = 128U;
// prefill command, pflags bits 8..31: the request's stable prefix (system prompt + tools) in cache blocks
constexpr std::uint32_t kPrefillHintShift = 8U;
// prefill_group command: pslot = member count n (2..kMaxGroupMembers), pflags bit 0 plans capture, cache_writes permits publication per member. The control
// block is followed by one exchange_host message of 2 x n u32 (slot, prompt length per member, in group order), then
// each member's prompt via send_prompt in the same order. Pool operations, resets, snapshots and commits ride in the
// block exactly as in a prefill command.
constexpr std::uint32_t kMaxGroupMembers = 64U;
constexpr std::uint32_t kTokensPerMessage = 16384U;  // 64 KiB per exchange_host
constexpr std::uint32_t kPoolRelease = 1U, kPoolReserve = 2U;
constexpr std::uint32_t kImportPairCommit = 1U;  // import_state only: plen = frontier, presume = KV reservation
constexpr std::size_t kImportChunk = std::size_t{64} << 10U;  // BatchForward::exchange_host's message limit

// Lockstep round of this rank's Control channel. Each rank runs its whole Control conversation on one thread (lead() /
// follow(); the --emulate peer is a second thread in the same process), so the counter is per thread.
thread_local strix::pair::Lockstep control_lock(0);
thread_local bool control_single = false;

ds_control::Frame::Block exchange_control_frame(BatchForward& fwd, const Control& out) {
    if (control_single) {
        fwd.exchange_host({}, {});  // world 1: keep the pair path's drain of the model stream at every control round
        return ds_control::Frame::Block{};
    }
    return ds_control::exchange_frame(out, control_lock,
                                      [&](auto sent, auto received) { fwd.exchange_host(sent, received); });
}

Control accept_control_frame(BatchForward& fwd, const Control& out, const ds_control::Frame::Block& received) {
    if (control_single) return out;
    return ds_control::accept_frame(out, received, fwd.row_limit(), control_lock,
                                    [&](auto sent, auto in) { fwd.exchange_host(sent, in); });
}

Control exchange(BatchForward& fwd, const Control& out) {
    return accept_control_frame(fwd, out, exchange_control_frame(fwd, out));
}

// Both workers are drained here; agree before finish() or the next unit can enter collectives.
void check_unit(BatchForward& fwd, std::uint32_t rank, strix::deepseek41::sched::UnitCompletion mine) {
    Control ack;
    ack.command = static_cast<std::uint32_t>(Command::prefill_unit);
    ack.pflags = mine.done ? kPrefillDone : 0U;
    ack.presume = mine.rows;
    ack.pbudget = mine.units;
    const auto peer = exchange(fwd, ack);
    const strix::deepseek41::sched::UnitCompletion other{(peer.pflags & kPrefillDone) != 0U, peer.presume, peer.pbudget};
    if (peer.command != ack.command || !(mine == other)) poisoned(rank, "prefill task: unit completion differs between ranks");
}

// Mirror token_embd_device() before the forward exists. DSpark always reads the base
// embedding, even when the target has a replacement. An empty span excludes its upload
// from both footprint() and pending residency.
bool plans_borrowed_embedding(const Args& a) {
    if (!a.hetero_listen.empty()) return false;
    const auto* path = strix::envcfg::lookup_unrecorded("STRIX_DS41_OVERLAY");
    if (path && *path)
        for (const auto& t : strix::gguf::read_file(path).tensors)
            if (t.name == "token_embd.weight") return false;
    return true;
}

// The drafter's device bytes on a drafting rank (DeviceDrafter::footprint over its contexts + their kept-row
// staging), against what the device actually lost while they were set up (logged before READY).
strix::deepseek41::sched::DsparkCoop dspark_coop(const Args& a) {
    return strix::deepseek41::sched::resolve_dspark_coop(::strix::levers::raw("STRIX_DS41_DSPARK_COOP"), a.cohort(),
                                                        !a.dspark.empty(), a.dspark_ranks, a.cohort_lane_spec && !a.single());
}
bool cohort_dspark_ep(const Args& a) { return a.cohort() && dspark_coop(a).effective; }

// Whether an EP2 cohort drafter runs the full split head (no shortlist or restricted
// vocabulary), so it can borrow BatchForward's TP2 output.weight slice on each rank.
bool can_borrow_split_output(const Args& a) {
    if (!cohort_dspark_ep(a) || a.dspark_vocab != "full") return false;
    const auto sl = strix::ds41::dspark::shortlist::settings(
        ::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST"),
        ::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST_ROWS"),
        ::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST_SLOTS"));
    return !strix::ds41::dspark::shortlist::split_admitted(sl, true);
}
// Mirror BatchForward::base_output_device() before the forward exists so pending
// residency excludes output.weight whenever the drafter will borrow it.
bool plans_borrowed_output(const Args& a) {
    if (!a.hetero_listen.empty()) return false;
    if (const auto* path = strix::envcfg::lookup_unrecorded("STRIX_DS41_OVERLAY"); path && *path) return false;
    if (strix::weight::hybrid_rot_lut::process_request().on()) return false;
    if (!strix::ds41::trellis_weights_namespace().empty()) return false;
    return a.single() || can_borrow_split_output(a);
}

// Use the same expert slice for admission, allocation and effective configuration.
// The loaded embedding span determines residency even before a device pointer exists.
strix::ds41::dspark::DeviceDrafter::Options dspark_options(const Args& a, std::uint32_t rank) {
    strix::ds41::dspark::DeviceDrafter::Options opts;
    opts.allow_graphs = a.allow_graphs;
    if (cohort_dspark_ep(a)) {
        opts.expert_count = strix::ds41::dspark::max_experts / 2U;
        opts.expert_first = rank * opts.expert_count;
    }
    return opts;
}

// The drafter contexts this rank allocates (sched::dspark_context_slots): one per slot on a drafting rank of the
// native route or a cooperative EP2 cohort pair, the slots this rank owns on a non-coop cohort route; 0 = no drafter.
std::uint32_t dspark_context_slots(const Args& a, std::uint32_t rank) {
    return strix::deepseek41::sched::dspark_context_slots(a.cohort(), a.cohort_lane_spec, !a.dspark.empty(), a.slots, a.dspark_ranks, rank,
                                                          cohort_dspark_ep(a));
}
std::uint64_t dspark_footprint_bytes(const strix::ds41::dspark::Weights& w, const Args& a, std::uint32_t rank, std::string* detail = nullptr,
                                     strix::ds41::dspark::DeviceDrafter::Options opts = {}) {
    const auto contexts = dspark_context_slots(a, rank);
    const auto f = strix::ds41::dspark::DeviceDrafter::footprint(w, contexts, opts);
    const auto staging = strix::deepseek41::BatchSpeculator::staging_bytes(contexts);
    const auto mib = [](std::uint64_t b) { return static_cast<double>(b) / 1048576.0; };
    if (detail) {
        char b[200];
        std::snprintf(b, sizeof b, "weights %.1f + scratch %.1f + contexts %.1f + staging %.1f MiB", mib(f.weights), mib(f.scratch), mib(f.contexts),
                      mib(staging));
        *detail = b;
    }
    return f.total() + staging;
}
// What this rank allocates on the device after the forward loads, by owner: the residency a step limit above the
// qualified one is admitted against (BatchForward's constructor adds its own bytes and the device bytes already held).
// The drafter on a drafting rank (its file is read here for the sizes only) and the row scratch of a device prefill of
// a declared size; --prefill-rows auto sizes itself from the memory then free, so it is not an owner here, and the
// prefill's own weights are known only once it loads.
strix::deepseek41::batch_rows::Residency pending_residency(const Args& a, std::uint32_t rank) {
    strix::deepseek41::batch_rows::Residency pending;
    if (a.vision_peak) pending.add("vision", a.vision_peak(rank, a.prefill_rows_auto ? a.context : std::min(a.context, a.prefill_rows)));
    if (dspark_context_slots(a, rank) != 0U) {
        auto dopts = dspark_options(a, rank);
        const auto w = strix::ds41::dspark::load_weights(a.model, a.dspark, plans_borrowed_embedding(a), !a.native_experts.empty());
        if (plans_borrowed_output(a)) dopts.shared_output = w->weights.output.bytes;
        pending.add("drafter", dspark_footprint_bytes(w->weights, a, rank, nullptr, dopts));
    }
    if (a.device_prefill && !a.prefill_rows_auto) {
        const auto budget = strix::deepseek41::sched::prefill_piece_budget(a.prefill_rows, a.context, !a.single());
        bool transient_prefill_lease = false;
#if defined(STRIX_HAVE_TIERSTREAM_HIP) && __has_include(<tierstream/transient_arena_lease.hpp>)
        {
            const char* mp = ::strix::levers::raw("STRIX_DS41_PREFILL_MOE_PERSIST");
            const bool moe_persist = !(mp != nullptr && mp[0] == '0');
            transient_prefill_lease = !a.native_experts.empty() && moe_persist;
        }
#endif
        pending.add("device-prefill-scratch",
                    strix::tier::prefill_pending_bytes(budget.total(), budget.rows, transient_prefill_lease));
    }
    return pending;
}
// The same drop once the host copy of the drafter's weights is freed (just before READY): what the drafter keeps.
void log_dspark_resident(std::uint32_t rank, std::uint64_t free_before, std::uint64_t free_now) {
    const auto fell = free_before > free_now ? free_before - free_now : std::uint64_t{0};
    std::fprintf(stderr, "rank %u: DSpark memory before READY (host copy freed): device free %.1f MiB below its level before the drafter\n", rank,
                 static_cast<double>(fell) / 1048576.0);
}
void log_dspark_memory(std::uint32_t rank, const strix::ds41::dspark::Weights& w, const Args& a, std::uint64_t free_before, std::uint64_t free_after,
                       strix::ds41::dspark::DeviceDrafter::Options opts = {}) {
    std::string detail;
    const auto est = dspark_footprint_bytes(w, a, rank, &detail, opts);
    const auto fell = free_before > free_after ? free_before - free_after : std::uint64_t{0};
    std::fprintf(stderr, "rank %u: DSpark memory: footprint %.1f MiB (%s); device free fell by %.1f MiB\n", rank, static_cast<double>(est) / 1048576.0,
                 detail.c_str(), static_cast<double>(fell) / 1048576.0);
}

// The same object in /v1/capabilities and --print-effective-config: requested vs what the launch executes.
serve::Json dspark_coop_json(const strix::deepseek41::sched::DsparkCoop& coop) {
    auto out = serve::Json::object();
    out.set("requested", serve::Json(coop.requested));
    out.set("effective", serve::Json(coop.effective));
    if (!coop.effective) out.set("reason", serve::Json(std::string(coop.reason)));
    return out;
}

// The DSpark Markov chain form (DeviceDrafter::markov_config): a cooperative draft of the candidate chain exchanges a
// payload of its C and |H|, so both ranks must use the same; it joins the serve identity the hello compares.
std::string dspark_markov_identity(const Args& a) {
    if (a.dspark.empty()) return {};
    const auto m = strix::ds41::dspark::DeviceDrafter::markov_config();
    return m.cand ? "|markov cand " + std::to_string(m.C) + " " + std::to_string(m.H) : std::string{};
}

// What a request executes on this worker, published on the HTTP status so a replica router admits equal workers only:
// the model content, the resolved profile and lever fingerprint, the route / prefix namespace and drafter, the layer
// count and the token-relevant serve flags, and the request contract (sampled acceptance, default max tokens, default
// thinking, the served model id). Both ranks' hello already compares the same model, profile and route.
// Defined in deepseek41_deploy.inc (host fixture: tests/deepseek41_deploy_host_tests.cpp); both serve routes call it.
void bind_worker_status(serve::DeploymentCallbacks& d, const Args& a, std::string identity,
                        std::function<serve::ServeCapacity()> capacity);

// STRIX_HYBRID_ROT_LUT_PACK as the pair hello compares it, before either rank loads: empty without a request (the
// route hash of a launch without a pack is unchanged), else the requested pack's content identity (SHA-256 of the
// file; "unreadable" when this rank cannot read it), the role selection, the wide route and any routed width. Ranks
// that request different packs, or only one of them a pack, fail the hello. Whether the pack then binds is compared
// at load (BatchForward: hybrid_head_identity()).
std::string hybrid_request_identity() {
    namespace hy = strix::weight::hybrid_rot_lut;
    const auto& request = hy::process_request();
    if (!request.on()) return {};
    std::string content;
    try {
        content = strix::model_content_identity_hex(strix::sha256_file_content(request.pack));
    } catch (const std::exception&) {
        content = "unreadable";
    }
    return "|hybrid " + content + " roles " + hy::roles_text(request.roles) +
           (request.wide == hy::WideRoute::f16 ? " wide f16" : "") +
           (request.routed_any() ? " routed " + std::string(hy::routed_word(request)) : std::string{});
}

// Use the same namespace in the pair hello, execution identity and both persistent tiers.
auto serve_prefix_namespace(bool expert_tp) {
    namespace pd = strix::deepseek41::pair_defaults;
    return strix::deepseek41::prefix_namespace_from_env(expert_tp, pd::whole_prompt_band(pd::profile_resolution()).max != 0U);
}

// Use the loader's vocabulary order. Path names can differ across the two
// hosts, while the contents of every contributing file must agree.
std::string draft_vocabulary_identity(const std::string& spec) {
    using strix::session::cache_asset_digest;
    if (spec.starts_with("auto:")) return "auto:" + cache_asset_digest(spec.substr(5));
    if (!spec.starts_with("files:")) return spec;
    std::string id = "files:";
    for (const auto& file : strix::ds41::dspark::vocabulary_asset_files(spec)) id += cache_asset_digest(file) + ",";
    return id;
}

std::string draft_identity(const Args& a) {
    return a.dspark.empty() ? std::string{} : strix::session::cache_asset_digest(a.dspark);
}

std::string serve_producer(const Args& a, bool expert_tp, const std::string& draft) {
    const auto ns = serve_prefix_namespace(expert_tp);
    const auto vocab = a.dspark.empty() ? std::string{} : draft_vocabulary_identity(a.dspark_vocab);
    auto producer = strix::deepseek41::sched::serve_identity_text(
        ns.text, a.dspark.empty() ? 0U : std::filesystem::file_size(a.dspark), a.dspark_ranks, a.dspark_window,
        vocab + dspark_markov_identity(a));
    producer += "draft_sha256=" + draft + ";profile=" +
        std::to_string(strix::deepseek41::pair_defaults::profile_resolution().fingerprint()) + ";" + hybrid_request_identity();
    return producer;
}

// Include the actual loaded head as well as the request admitted by both ranks.
std::string execution_identity(const Args& a, const std::string& hybrid_head) {
    const unsigned flags = (a.tp ? 1U : 0U) | (dspark_coop(a).effective ? 2U : 0U) | (a.cohort() ? 4U : 0U) |
        (a.cohort() && a.no_spec ? 8U : 0U) | (a.cohort_lane_spec ? 16U : 0U) |
        (a.decode_route == serve::DecodeRoute::automatic ? 32U : 0U) | (a.default_thinking ? 64U : 0U) |
        (a.cohort_sample_batch ? 128U : 0U);
    const auto route = "ds41-worker-v2|layers=" + std::to_string(a.layers) + "|flags=" + std::to_string(flags) +
        "|context=" + std::to_string(a.context) + "|slots=" + std::to_string(a.slots) + "|pool=" + std::to_string(a.pool) +
        "|rows=" + std::to_string(BatchForward::configured_row_limit()) + "|prefill=" + std::to_string(a.device_prefill) +
        ":" + std::to_string(a.prefill_rows) + ":" + std::to_string(a.piece_rows()) + ":" + std::to_string(a.prefill_min) +
        (a.layer_span_prefill ? "|span=1" : "") + (a.hybrid_proposer ? "|hybrid=1" : "") +
        "|draft=" + std::to_string(a.dspark_seed_rows) + ":" + std::to_string(a.dspark_max_inflight) +
        "|acceptance=" + std::to_string(static_cast<unsigned>(a.sampler_options.acceptance)) +
        "|max_tokens=" + std::to_string(a.default_max_tokens) + "|head=" + std::to_string(hybrid_head.size()) +
        ":" + hybrid_head + "|model=" + a.model_id;
    return strix::deepseek41::sched::worker_identity(a.assets, strix::deepseek41::pair_defaults::profile_resolution().profile, route);
}

strix::pair::PairHello hello(const Args& a, std::uint32_t rank, std::uint16_t capabilities, bool direct) {
    auto c = strix::pair::native_hello(0x34535344U, rank);  // DSS4: bilateral leases and per-member cache permissions
    c.model_sha256 = a.assets.model.bytes;
    c.profile = strix::deepseek41::pair_defaults::profile_resolution().fingerprint();
    c.route = fnv(a.assets.producer);
    if (!a.draft_sha256.empty()) c.placement_reference = fnv(a.draft_sha256);
    c.transport_capabilities = capabilities;
    // The requested --pair-mode (0 = omitted): both ranks must run the same startup selection.
    c.placement = a.pair_mode ? 1U + static_cast<std::uint32_t>(*a.pair_mode) : 0U;
    c.context = a.context;
    c.slots = a.slots;
    c.max_rows = a.prefill_rows_auto ? 0U : a.prefill_rows;
    const std::uint64_t flags = (a.tp ? 1U : 0U) | (dspark_coop(a).effective ? 2U : 0U) | (a.device_prefill ? 4U : 0U) |
        (a.engram_direct ? 8U : 0U) | (direct ? 16U : 0U) | (a.prefix_before_tail ? 32U : 0U) |
        (a.prefix_session ? 64U : 0U) | (a.prefix_inrun ? 128U : 0U) | (a.prefix_dir.empty() ? 0U : 256U) |
        (!a.hetero_listen.empty() ? 512U : 0U) | (a.cohort() ? 1024U : 0U) |
        (a.cohort() && a.no_spec ? 2048U : 0U) | (a.cohort_lane_spec ? 4096U : 0U) |
        (a.decode_route == serve::DecodeRoute::automatic ? 8192U : 0U) | (a.cohort_sample_batch ? 16384U : 0U) |
        (a.layer_span_prefill ? 32768U : 0U) | (a.hybrid_proposer ? 65536U : 0U);
    c.contract = {fnv(a.deployment_plan ? a.group_id + "/" + a.deployment_plan->hash() : a.group_id), a.epoch,
                  (std::uint64_t{a.layers} << 32U) | a.pool, flags, a.prefix_cache_mb, a.prefix_disk_mb,
                  (std::uint64_t{a.prefix_block} << 32U) | (a.prefix_inrun ? a.prefix_inrun_reach : 0U),
                  (std::uint64_t{BatchForward::configured_row_limit()} << 32U) | a.prefill_admission.piece_rows,
                  (std::uint64_t{a.dspark_seed_rows} << 32U) | a.dspark_max_inflight,
                  (std::uint64_t{a.hetero_cut} << 32U) | a.hetero_groups};
    // Automatically sampled resource limits negotiate a common minimum.
    if (a.session_ram_bytes != 0U) {
        c.offers = {a.session_ram_bytes, a.session_max_parked, a.session_dir.empty() ? 0U : 1U, a.session_disk_bytes};
    }
    return c;
}

void agree_session_limits(Args& a, const strix::pair::PairHello& peer) {
    const auto before = a.session_ram_bytes;
    const bool had_disk = !a.session_dir.empty();
    a.session_ram_bytes = std::min(a.session_ram_bytes, peer.offers[0]);
    a.session_max_parked = std::min(a.session_max_parked, peer.offers[1]);
    if (!a.session_max_parked) a.session_ram_bytes = 0;
    if (!a.session_ram_bytes || !peer.offers[2]) a.session_dir.clear();
    a.session_disk_bytes = std::min(a.session_disk_bytes, peer.offers[3]);
    if (!a.session_disk_bytes) a.session_dir.clear();
    if (before && !a.session_ram_bytes)
        std::fprintf(stderr, "session cache: off (peer precondition or off switch)\n");
    else if (had_disk && a.session_dir.empty())
        std::fprintf(stderr, "session disk: off (peer precondition or off switch)\n");
}

// Watchdog: the process ends (POISONED) if a round with the peer has not completed for `limit` seconds.
class Watchdog {
public:
    Watchdog(std::uint32_t rank, unsigned limit) : rank_(rank), limit_(limit), thread_([this] { run(); }) {}
    ~Watchdog() {
        stop_.store(true);
        thread_.join();
    }
    void progress() { last_.store(Clock::now().time_since_epoch().count()); }
    void pause(bool p) {
        paused_.store(p);
        progress();
    }

private:
    void run() {
        while (!stop_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (paused_.load()) continue;
            const auto idle = Clock::now().time_since_epoch().count() - last_.load();
            if (std::chrono::duration<double>(Clock::duration(idle)).count() > limit_)
                poisoned(rank_, "no round with the peer for " + std::to_string(limit_) + " s");
        }
    }
    std::uint32_t rank_;
    unsigned limit_;
    std::atomic<std::int64_t> last_{Clock::now().time_since_epoch().count()};
    std::atomic<bool> stop_{false}, paused_{false};
    std::thread thread_;
};

// ---- the device prefill of a prompt into a request's slot: both ranks run it with the same arguments ----
std::uint64_t fnv_floats(const std::vector<float>& v) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const float f : v) {
        std::uint32_t b;
        std::memcpy(&b, &f, 4);
        for (int k = 0; k < 4; ++k, b >>= 8U) h = (h ^ (b & 0xffU)) * 1099511628211ULL;
    }
    return h;
}

// MemAvailable of this node in MiB (0 when unknown).
std::uint64_t mem_available_mb() {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);)
        if (line.rfind("MemAvailable:", 0) == 0) return std::stoull(line.substr(13)) / 1024U;
    return 0;
}

struct PrefillOutcome {
    std::uint32_t next_token = 0, resume = 0, pieces = 0, inserted = 0;
    bool d1 = false;  // never place subsequent decoded rows under the native prefill root
    bool reusable_d1 = false;  // ordinary D1, without bounded replay or W4A4
    strix::deepseek41::DevicePrefill::DraftSeed seed;  // the last piece's seed rows (none for a whole-prompt cache hit)
    std::uint64_t logits = 0;
    double state_seconds = 0.0, prefill_seconds = 0.0, handoff_seconds = 0.0, seconds = 0.0;
    double insert_seconds = 0.0;  // part of prefill_seconds: the state exports and cache inserts at piece ends
    std::uint64_t state_fnv = 0;  // STRIX_DS41_SERVE_PREFILL_LOG=1 only: FNV-1a of the exported state's serialized bytes
    std::uint32_t group_k = 0, group_n = 0;  // member k (1-based) of a group pass of n members; 0/0 = a solo prefill
    std::uint32_t group_class = 0;           // the members' route class (DevicePrefill::route_class: split / joint / dense routes)
    // the tier band's route of this request (PrefillResult::profile_route, or why it never reached the whole-prompt
    // admission: pair_defaults::served_route_decline); empty outside the band
    std::string route;
};

// STRIX_DS41_SERVE_PREFILL_LOG=1 (both ranks): the prefill lines carry state_fnv and the group position.
bool prefill_log_enabled() {
    static const bool on = [] {
        const char* v = ::strix::levers::raw("STRIX_DS41_SERVE_PREFILL_LOG");
        return v != nullptr && std::string(v) == "1";
    }();
    return on;
}
std::uint64_t fnv_state_bytes(const strix::deepseek41::AttentionState& state) {
    const auto bytes = strix::deepseek41::serialize_attention_state(state);
    std::uint64_t h = 14695981039346656037ULL;
    for (const std::uint8_t b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}

// The runtime reads the same group policy as effective-config inspection.
const serve::PrefillGroupPolicy& prefill_group_policy() {
    static const auto policy = strix::deepseek41::pair_defaults::serve_prefill_group_policy(
        false, [](const char* key) { return strix::envcfg::text(key); });
    return policy;
}

// Both cohort and the native idle scheduler can use a physical pass.
// Explicit policy limits still win. Keep non-native storage unchanged.
const serve::PrefillGroupPolicy& route_group_policy(const Args& a) {
    static const auto sized = serve::burst_policy(prefill_group_policy(), a.slots, strix::deepseek41::PrefillOptions{}.chunk_rows);
    return (a.cohort() || (!a.native_experts.empty() && a.slots > 1U)) ? sized : prefill_group_policy();
}

// DAYAUDIT 4: both ranks right after building their prefill (before the disk reconcile), with the prefill present on
// both or on neither (the hello agrees the prefill path): rank 0 plans groups with the pair's minimum, so it never
// sends a group that rank 1 (group off, fewer members or rows) cannot hold.
serve::PrefillGroupAgreement pair_group_agreement(BatchForward& fwd, const serve::PrefillGroupPolicy& policy,
                                                  const serve::PrefillGroupCapacity& capacity) {
    const auto mine = serve::prefill_group_words(policy, capacity);
    std::array<std::uint64_t, serve::kPrefillGroupWords> peer{};
    fwd.exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    auto r = serve::agree_prefill_group(policy, capacity, peer);
    if (serve::prefill_group_words(r.policy, r.capacity) != mine)
        std::fprintf(stderr, "prefill_group: pair minimum (peer members %llu, rows %llu, policy %s %llu members)\n",
                     static_cast<unsigned long long>(peer[4]), static_cast<unsigned long long>(peer[5]),
                     peer[0] != 0U ? "auto" : "off", static_cast<unsigned long long>(peer[1]));
    return r;
}

// The row-split prefill of two ranks gives each 8-row window to one rank alternately: a run needs more than 8 rows so
// that each rank has a row. Shorter prompts take the rows path; pieces and resume points leave at least this many rows.
constexpr std::uint32_t kMinRows = 9U;

// The serve's device prefill options (both ranks; the weights read in place from the batch forward).
strix::deepseek41::PrefillOptions slot_prefill_options(const Args& a, BatchForward& fwd, strix::dist::Communicator* comm, std::uint32_t rank) {
    // The promotion scope of this server (route "serve", two ranks): read once per process, only when the run spells the
    // promotion key (a sealed promotion row or STRIX_PROMOTION_KEY=1).
    static const auto promotion = [&] {
        const bool wanted = strix::deepseek41::pair_defaults::promotion_key_wanted(strix::profile::promotion_key_request());
        return strix::profile::promotion_scope(wanted, wanted ? strix::device::hip_cost_device_identity() : std::string{}, a.model, "serve", a.world);
    }();
    strix::deepseek41::PrefillOptions o;
    o.promotion = promotion;
    o.first_layer = !a.hetero_listen.empty() ? a.hetero_cut : 0U;
    o.layers = a.layers;
    o.max_positions = a.context;
    o.max_rows = std::min(a.prefill_rows, a.context);
    o.rank = rank;
    o.world = a.world;
    o.communicator = a.single() ? nullptr : comm;
    if (a.single()) o.row_split = false;  // world 1: every row on this rank (the row split is a two-rank form)
    o.engram_direct_io = a.engram_direct;
    fwd.share_prefill_weights(o);
    if (!a.dspark.empty()) o.draft_rows = a.dspark_seed_rows;  // the drafter's seed (both ranks hold it)
    // DAYAUDIT 6: no group storage (device states and their budget) when the options the prefill resolves (the FAST
    // profile, the one resolver strix/ds41_fast_profile.hpp) take no group pass: group_capacity() would refuse them.
    // The options the object will run with come from the device prefill's own resolver (FAST shared / MoE FP16 /
    // Engram and FP16 dense included), not a partial copy of it.
    const auto resolved = strix::deepseek41::DevicePrefill::resolved_options(o);
    const auto& gp = route_group_policy(a);
    const auto members = std::min(gp.max_members, a.slots);
    if (members >= 2U && gp.storage_rows(a.context) >= kMinRows &&
        strix::deepseek41::DevicePrefill::group_options_supported(resolved)) {
        // An explicitly enlarged native burst must still fit a single physical
        // pass. Keep the default projection tile for ordinary and solo servers.
        if (!a.cohort() && gp.explicit_rows && gp.explicit_short_rows && !a.native_experts.empty() &&
            !a.prefill_rows_auto) {
            // Keep the projection and expert chunks commensurate. Do not
            // exceed the explicitly allocated scratch or the tested burst width.
            const auto passes = std::min({gp.max_rows, o.max_rows, 10240U}) / o.chunk_rows;
            if (passes > 1U) {
                o.chunk_rows *= passes;
                o.moe_chunk_rows = o.chunk_rows;
                // Group passes compute every layer in full. Use that same
                // geometry for the solo dense route signatures: otherwise
                // different suffix cone tails can split an entire burst.
                o.cone = false;
            }
        }
        o.group_members = members;
        o.group_rows = gp.storage_rows(a.context);
    }
    return o;
}

// --vision: the image tower of rank 0 (never built without the flag; rank 1 holds nothing of it). Members are
// declared in dependency order: the bridge refers to everything above it.
struct VisionStack {
    strix::vision::GgufWeights source;
    strix::deepseek41::VisionModel model;
    std::unique_ptr<strix::deepseek41::VisionAdapter> adapter;
    strix::vision::EncoderWeights weights;
    std::unique_ptr<strix::vision::Encoder> encoder;
    std::unique_ptr<strix::vision::EmbedCache> cache;
    strix::session::EmbedInterner interner;
    std::shared_ptr<strix::vision::ApiMediaBridge> bridge;
    explicit VisionStack(strix::vision::GgufWeights&& s) : source(std::move(s)) {}
};

// Loads and admits the vision GGUF (strict validation + target match before full read; pinned size + SHA-256
// enforced for the 1017 source revision while structurally validated 1214 vision checkpoints are accepted cleanly),
// builds the device tower and the bridge. The weights are uploaded now when STRIX_VISION_RESIDENT (default on),
// else by the first image. Throws std::exception on any refusal (the server then does not start).
std::unique_ptr<VisionStack> make_vision_stack(const Args& a, const strix::deepseek41::Config& target, const serve::BpeTokenizer& tokenizer,
                                               const serve::media::Limits& limits) {
    namespace ds = strix::deepseek41;
    namespace vis = strix::vision;
    auto asset = ds::load_vision_asset(a.vision, &target);
    auto st = std::make_unique<VisionStack>(std::move(asset.source));
    st->model = std::move(asset.model);
    st->adapter = std::make_unique<ds::VisionAdapter>(st->model.config, asset.digest);
    st->adapter->bind(st->source, st->weights);
    const vis::EncoderConfig cfg = st->adapter->config();
    vis::validate(cfg, st->weights);
    std::string why;
    if (!vis::hip_supported(cfg, &why)) throw std::runtime_error("--vision: the tower is not supported on the device: " + why);
    st->encoder = std::make_unique<vis::Encoder>(cfg, st->adapter->device_options());
    st->cache = std::make_unique<vis::EmbedCache>(vis::EmbedCache::budget_from_env());
    vis::ApiMediaOptions o;
    o.placeholder = tokenizer.decode(std::vector<std::uint32_t>{st->model.config.image_token_id});
    if (o.placeholder.empty() || tokenizer.encode(o.placeholder) != std::vector<std::uint32_t>{st->model.config.image_token_id})
        throw std::runtime_error("--vision: the image token's text does not tokenize back to that one id");
    o.max_rows = st->adapter->max_span_rows();
    o.lm_width = target.hidden_size;
    o.limits.max_bytes = limits.max_image_bytes;
    o.limits.max_pixels = limits.max_pixels;
    st->adapter->pin_projector_keys();
    const auto retire = [stack = st.get()] {
        stack->adapter->detach_uploaded_weights();
        stack->weights = {};  // the rotary tower needs no host position table
        stack->source.release_payload();
    };
    if (vis::resident_from_env()) {
        st->encoder->load(st->weights);
        // Every first-use cost of the first image moves here: projector panels, the workspace of the largest admitted
        // image, and (STRIX_VISION_WARMUP, default 1) one grey image through the whole encode path.
        const bool warm_up = strix::envcfg::flag("STRIX_VISION_WARMUP", true);
        const vis::PrepareReport r = vis::prepare_backend(*st->adapter, *st->encoder, st->weights, warm_up);
        retire();
        const std::string warm = warm_up ? std::to_string(r.warmup_rows) + " rows " + std::to_string(static_cast<long>(r.warmup_ms)) + " ms" : "off";
        std::fprintf(stderr, "vision: resident tower + %zu projector panels, workspace for %u rows, %.1f MiB on the device, %.1f MiB pinned staging (%.0f ms); warm-up %s\n",
                     r.linears, r.reserved_rows, static_cast<double>(st->encoder->device_bytes()) / 1048576.0,
                     static_cast<double>(st->encoder->pinned_host_bytes()) / 1048576.0, r.prepare_ms, warm.c_str());
    } else {
        auto* const enc = st->encoder.get();
        const auto* const w = &st->weights;
        o.on_first_encode = [enc, w, adapter = st->adapter.get(), retire] {
            enc->load(*w);
            for (const auto& [weight, bias] : adapter->projector_linears()) enc->prepare_linear(weight, bias);
            retire();
        };
        o.on_first_encode_failure = [enc] { enc->unload(); };
    }
    st->bridge = std::make_shared<vis::ApiMediaBridge>(*st->adapter, *st->encoder, st->weights, st->cache.get(), st->interner, std::move(o));
    return st;
}

// The prompt with every virtual id replaced by its vocabulary id (what DSpark, the logs and the history look up).
std::vector<std::uint32_t> real_prompt(const std::vector<std::uint32_t>& prompt, const std::shared_ptr<const strix::session::EmbedTable>& table, std::uint32_t hidden) {
    return strix::session::resolve_embed_run(prompt, table, {hidden}).tokens;
}

// Engram history keeps image positions dead, using vocabulary ids rather than local handles.
std::vector<std::uint32_t> engram_prompt(std::span<const std::uint32_t> prompt,
                                       const std::shared_ptr<const strix::session::EmbedTable>& table, std::uint32_t hidden) {
    auto tokens = strix::session::resolve_embed_run(prompt, table, {hidden}).tokens;
    for (std::size_t i = 0; i < tokens.size(); ++i)
        if (strix::session::is_embed_id(prompt[i])) tokens[i] = strix::ds41::engram_dead_token(tokens[i]);
    return tokens;
}

class SlotPrefill {
public:
    SlotPrefill(const Args& a, BatchForward& fwd, strix::dist::Communicator* comm, std::uint32_t rank) : a_(a), fwd_(fwd) {
        auto o = slot_prefill_options(a, fwd, comm, rank);
        // Fixed wide runs only reserved the piece scratch before the drafter loaded.
        // Vote even when this rank has grouping off. Both ranks must agree before
        // allocating member state or choosing a group-dependent workspace layout.
        if (!a.prefill_rows_auto && BatchForward::resolved_row_limit().wide() && a.transport != "emulate") {
            namespace sc = strix::deepseek41::sched;
            std::uint64_t admit = 0, peer = 0;
            if (o.group_members != 0U) {
                sc::AutoPrefillRoom room;
                room.device_free = fwd.device_memory().first;
                room.mem_available = mem_available_mb() << 20U;
                room.row_split = o.world == 2U && o.row_split;
                room.own_weights = strix::deepseek41::DevicePrefill::owned_weight_bytes(a.model, o, &room.hybrid_scratch);
                if (a.vision_peak) room.own_weights += a.vision_peak(rank, a.context);
                const auto group = strix::deepseek41::DevicePrefill::group_state_bytes(o);
                admit = sc::fixed_group_fits(room, group, o.max_rows, a.context) ? 1U : 0U;
                std::fprintf(stderr, "rank %u: fixed prefill room_bytes=%llu piece_bytes=%llu group_bytes=%llu admit=%llu\n",
                             rank, static_cast<unsigned long long>(sc::prefill_scratch_room(room)),
                             static_cast<unsigned long long>(sc::prefill_piece_bytes(o.max_rows, a.context, room.row_split)),
                             static_cast<unsigned long long>(group), static_cast<unsigned long long>(admit));
            }
            if (!a.single())
                fwd.exchange_host(std::as_bytes(std::span{&admit, 1}), std::as_writable_bytes(std::span{&peer, 1}));
            if (o.group_members && (!admit || (!a.single() && !peer))) {
                std::fprintf(stderr, "rank %u: prefill_group off (fixed capacity, local or peer refusal)\n", rank);
                o.group_members = o.group_rows = 0U;
            }
        }
        if (a.layer_span_prefill) {
            // The scheduler already voted the piece size. Admit that entire
            // piece or decline together, never silently shrink a rank's rows.
            auto& span = o.layer_span;
            span = strix::exec::SpanPolicy::native_file();
            span.planner.unified = true;
            span.planner.tile = o.max_rows;
            auto& ledger = span.planner.device;
            ledger.budget = fwd.device_memory().first;
            if (const auto host = mem_available_mb() << 20U; host && host < ledger.budget) ledger.budget = host;
            ledger.weights = strix::deepseek41::DevicePrefill::owned_weight_bytes(a.model, o);
            ledger.kv.fixed = strix::deepseek41::DevicePrefill::group_state_bytes(o);
            ledger.scratch[0].fixed = strix::deepseek41::sched::prefill_piece_bytes(o.max_rows, a.context, o.row_split);
        }
        prefill_ = std::make_unique<strix::deepseek41::DevicePrefill>(a.model, o);
        max_rows_ = o.max_rows;
        if (a.prefix_cache_mb != 0U) {
            // The configured size or a startup error that names the holder: never a smaller or an empty cache
            // (a zero budget made every capture vote decline on both ranks with only a bypass line to show for it).
            host_lease_ = std::make_unique<strix::deepseek41::PrefixHostLease>(a.prefix_cache_mb, std::filesystem::path{}, a.prefix_ceiling_mb);
            host_lease_->require("rank " + std::to_string(rank) + ": --prefix-cache-mb " + std::to_string(a.prefix_cache_mb) +
                                 " (--prefix-cache-mb 0 or --no-prefix-cache runs without the cache)");
            host_budget_mb_ = host_lease_->budget_mb();
            std::fprintf(stderr, "rank %u: %s\n", rank, host_lease_->describe().c_str());
        }
        // The cohort's only store is its shared lane home. Both routes keep
        // their host reservation for the lifetime of the prefill owner.
        if (host_lease_ && !a.cohort()) {
            state_bytes_per_token_ = strix::deepseek41::build_decode_plan(fwd.model(), 0U, a.layers, false, false).state_bytes_per_token + 4U;
            strix::deepseek41::PrefixCacheOptions co;
            co.block = a.prefix_block;
            co.budget_bytes = std::max<std::uint64_t>(1U, host_budget_mb_ << 20U);
            if (!a.prefix_dir.empty()) {
                // one directory per namespace: states of another configuration (or of code without a namespace) are never read
                a.assets.require_match(strix::session::CacheIdentity::from_loaded(a.model, strix::LoaderCapture::snapshot(),
                    [&] { return serve_producer(a, fwd.expert_tp(), draft_identity(a)); }));
                const auto ns = strix::deepseek41::prefix_namespace(a.assets.producer + ";head=" + fwd.hybrid_head_identity() +
                    ";attention_tp=" + std::to_string(a.tp) + ";layers=" + std::to_string(a.layers) + ";world=" + std::to_string(a.world) + ";");
                const std::filesystem::path base = std::filesystem::path(a.prefix_dir) / ns.tag;
                co.dir = base / ("rank" + std::to_string(rank));
                co.disk_budget_bytes = a.prefix_disk_mb << 20U;
                co.min_free_bytes = 16384ULL << 20U;
                co.quota_dir = a.prefix_dir;
                co.aggregate_disk_budget_bytes = strix::deepseek41::prefix_disk_quota_bytes(a.prefix_disk_mb);
                co.promote = false;  // retention admission is collective; disk reads never insert unilaterally
                co.disk_admission = [&](bool local) {
                    std::array<std::uint64_t, 1> mine{local ? 1U : 0U}, peer{};
                    fwd_.exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
                    return local && peer[0] != 0U;
                };
                co.model_id = strix::session::CacheIdentity{a.assets.model, ns.text}.state_key("rank=" + std::to_string(rank)).bytes;
                std::filesystem::create_directories(base);
                std::ofstream(base / "NAMESPACE") << ns.text << '\n';  // each node's copy, for people
                std::fprintf(stderr, "rank %u: prefix cache namespace %s: %s\n", rank, ns.tag.c_str(), ns.text.c_str());
            }
            cache_ = std::make_unique<strix::deepseek41::PrefixCache>(co);
            if (cache_->has_disk()) {
                const auto st = cache_->stats();
                std::fprintf(stderr, "rank %u: prefix cache disk tier %s: %llu files read in %.3f s, %llu ignored; %llu blocks + %llu snapshots (%.1f MB)\n", rank,
                             co.dir.string().c_str(), static_cast<unsigned long long>(st.scanned_files), st.scan_seconds,
                             static_cast<unsigned long long>(st.ignored_files), static_cast<unsigned long long>(st.disk_blocks),
                             static_cast<unsigned long long>(st.disk_snapshots), static_cast<double>(st.disk_bytes) / 1e6);
            }
        }
        hist_.resize(a.slots);
        last_out_.assign(a.slots, 0U);
        const std::string cache = cache_ ? ", prefix cache " + std::to_string(a.prefix_cache_mb) + " MiB in blocks of " + std::to_string(a.prefix_block) : "";
        std::fprintf(stderr, "rank %u: device prefill (pieces of %u rows) reads %.2f GiB of the batch forward's weights in place, loaded %.2f GiB%s\n", rank,
                     o.max_rows, static_cast<double>(prefill_->shared_weight_bytes()) / 1073741824.0,
                     static_cast<double>(prefill_->weight_bytes()) / 1073741824.0, cache.c_str());
    }
    void record_export(const strix::deepseek41::AttentionState& state, unsigned kind) {
        if (!diagnostics_) return;
        export_bytes_ += state.bytes() + state.tokens.size() * 4U;
        ++exports_.at(kind);
    }
    // Fresh observations from both nodes, before either plans a capture or exports a slot.
    bool admit(std::uint32_t tokens, bool requested = true, std::uint32_t slots = 1) {
        const std::uint64_t rings = std::uint64_t{a_.layers} * (136U * 528U + 4096U + 4096U);
        const std::uint64_t predicted =
            strix::deepseek41::prefix_capture_predicted_bytes(tokens, state_bytes_per_token_, rings, host_budget_mb_, slots);
        std::array<std::uint64_t, 3> mine{mem_available_mb(), predicted, 0}, peer{};
        mine[2] = requested && cache_ && host_budget_mb_ != 0U &&
                  strix::deepseek41::prefix_memory_admitted(mine[0], a_.prefix_reserve_mb, predicted);
        fwd_.exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
        ++capture_checks_;
        capture_peak_ = std::max(capture_peak_, predicted);
        const bool ok = mine[2] != 0U && peer[2] != 0U;
        if (!ok) {
            ++capture_bypasses_;
            std::fprintf(stderr, "prefix capture bypass: local/peer available %llu/%llu MiB, predicted %llu/%llu bytes, reserve %llu MiB, host ceiling %llu MiB\n",
                         static_cast<unsigned long long>(mine[0]), static_cast<unsigned long long>(peer[0]),
                         static_cast<unsigned long long>(predicted), static_cast<unsigned long long>(peer[1]),
                         static_cast<unsigned long long>(a_.prefix_reserve_mb), static_cast<unsigned long long>(host_budget_mb_));
        }
        return ok;
    }
    // Teardown: a persistent prefill lease's Channel leaves the pair transport first, explicitly, before the caches and
    // the prefill go (and always before the communicator that owns the transport, which outlives this object).
    ~SlotPrefill() {
        if (!prefill_) return;
        try {
            prefill_->release_lease();
        } catch (...) {  // a task still open: the prefill's destructor drops the Channel once the task is gone
        }
    }
    SlotPrefill(const SlotPrefill&) = delete;
    SlotPrefill& operator=(const SlotPrefill&) = delete;
    [[nodiscard]] bool has_cache() const noexcept { return cache_ != nullptr; }
    // The device prefill's route for a whole prompt of this length (0 = the default, length-independent route).
    [[nodiscard]] std::uint8_t prompt_route(std::span<const std::uint32_t> prompt) const noexcept {
        return prefill_->prompt_route(prompt.size());
    }
    [[nodiscard]] strix::deepseek41::DevicePrefill::PrefixRoute prefix_route(std::span<const std::uint32_t> prompt) const {
        return prefill_->prefix_route(static_cast<std::uint32_t>(prompt.size()));
    }
    void set_moe_chunk_rows(std::uint32_t r) noexcept { moe_chunk_rows_ = r; }
    [[nodiscard]] std::uint64_t weight_bytes() const noexcept { return prefill_->weight_bytes(); }  // loaded (owned) by the prefill
    [[nodiscard]] bool aligned_prefix(std::uint32_t rows) const {
        namespace pd = strix::deepseek41::pair_defaults;
        return cache_ && pd::served_d1_prefix(pd::whole_prompt_band(pd::profile_resolution()), rows,
            std::min(a_.prefill_rows, a_.context), a_.prefix_block, a_.prefix_inrun, a_.prefix_inrun_reach, !a_.session_dir.empty());
    }
    strix::deepseek41::PrefixLookup lookup(std::span<const std::uint32_t> prompt, bool sample = false, bool task = false) {
        namespace ds = strix::deepseek41;
        if (!cache_) return {};
        auto route = prefill_->prompt_route(prompt.size());
        const auto rows = static_cast<std::uint32_t>(prompt.size());
        if (!task && aligned_prefix(rows)) {
            using Route = ds::DevicePrefill::PrefixRoute;
            const auto candidate = prefill_->prefix_route(rows);
            if (candidate == Route::fresh_only) return {};
            if (candidate == Route::d1) route = ds::kPrefixD1;
        }
        return cache_->lookup(prompt, kMinRows, sample, route);
    }
    [[nodiscard]] strix::deepseek41::PrefixCacheStats cache_stats() const {
        auto st = cache_ ? cache_->stats() : strix::deepseek41::PrefixCacheStats{};
        st.capture_checks = capture_checks_; st.capture_bypasses = capture_bypasses_; st.capture_predicted_peak = capture_peak_;
        st.host_ceiling_bytes = host_budget_mb_ << 20U;
        st.export_bytes = export_bytes_; st.export_inrun = exports_[0]; st.export_run = exports_[1];
        st.export_handoff = exports_[2]; st.export_session = exports_[3];
        st.row_layers = row_layers_; st.planned_splits = planned_splits_;
        st.lockstep_withdrawals = insert_withdrawals_; st.lockstep_drops = lookup_drops_;
        return st;
    }
    [[nodiscard]] bool has_disk() const noexcept { return cache_ && cache_->has_disk(); }

    // After a restart: both ranks keep the disk entries both hold (same bytes). Both ranks call it after the hello.
    void reconcile(BatchForward& fwd, std::uint32_t rank) {
        if (!has_disk()) return;
        const auto mine = cache_->inventory();
        constexpr std::size_t kMsg = 65536U, kItem = sizeof(strix::deepseek41::PrefixDiskItem);
        std::vector<std::byte> o(kMsg), i(kMsg);
        const std::uint64_t n = mine.size();
        std::memcpy(o.data(), &n, 8);
        fwd.exchange_host(o, i);
        std::uint64_t peer_n = 0;
        std::memcpy(&peer_n, i.data(), 8);
        std::vector<strix::deepseek41::PrefixDiskItem> peer(peer_n);
        const std::size_t per = kMsg / kItem;
        for (std::size_t at = 0; at < std::max<std::uint64_t>(n, peer_n); at += per) {
            std::fill(o.begin(), o.end(), std::byte{0});
            if (at < n) std::memcpy(o.data(), mine.data() + at, std::min<std::size_t>(per, n - at) * kItem);
            fwd.exchange_host(o, i);
            if (at < peer_n) std::memcpy(peer.data() + at, i.data(), std::min<std::size_t>(per, peer_n - at) * kItem);
        }
        const auto dropped = cache_->retain(peer);
        const auto st = cache_->stats();
        std::fprintf(stderr, "rank %u: prefix cache disk tier reconciled with the peer (%llu vs %llu items): %llu dropped, %llu blocks + %llu snapshots kept\n", rank,
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(peer_n), static_cast<unsigned long long>(dropped),
                     static_cast<unsigned long long>(st.disk_blocks), static_cast<unsigned long long>(st.disk_snapshots));
    }

    // Reads the hit's state (RAM and disk) without changing the cache; false when a disk file failed.
    bool prepare(std::span<const std::uint32_t> prompt, const strix::deepseek41::PrefixLookup& hit) {
        loaded_ = {};
        disk_bytes_ = 0;
        disk_seconds_ = 0.0;
        if (!cache_ || hit.resume == 0U) return true;
        try {
            loaded_ = cache_->load(prompt, hit.resume, hit.key, hit.route);
            disk_bytes_ = cache_->last_load().disk_bytes;
            disk_seconds_ = cache_->last_load().disk_seconds;
            return true;
        } catch (const strix::deepseek41::PrefixCacheReadError& e) {
            std::fprintf(stderr, "prefix cache: %s\n", e.what());
            return false;
        }
    }
    void forget(std::span<const std::uint32_t> prompt, const strix::deepseek41::PrefixLookup& hit) {
        loaded_ = {};
        cache_->forget(prompt, hit.resume, hit.route);
    }
    // After both ranks' lookups of `prompt` and their vote words (strix/deepseek41_prefix_lockstep.hpp): the hit both
    // continue with. Other entries on the two ranks, or a file one rank cannot read: the same repair on both ranks and
    // a miss for both, never an exception on one of them.
    strix::deepseek41::PrefixLookup settle(std::span<const std::uint32_t> prompt, const strix::deepseek41::PrefixLookup& hit,
                                           std::uint32_t mine, std::uint32_t peer) {
        namespace ds = strix::deepseek41;
        const auto verdict = ds::prefix_lookup_verdict(mine, peer);
        if (verdict != ds::PrefixLookupVerdict::keep) {
            loaded_ = {};
            if (verdict == ds::PrefixLookupVerdict::drop) {
                ++lookup_drops_;
                std::fprintf(stderr, "prefix cache: the ranks hold other entries for a prompt of %zu tokens (this rank resumes at %u): "
                                     "its snapshots dropped on both ranks, run as a miss\n", prompt.size(), hit.resume);
            }
        }
        return ds::settle_prefix_lookup(*cache_, prompt, hit.route, hit, mine, peer);
    }
    // Every insert of a prefill or session state: both ranks send what their tiers stored and a tier keeps the
    // snapshot only when both stored it (a host allocation one rank did not get no longer leaves the caches apart).
    bool store_lockstep(const strix::deepseek41::AttentionState& s, std::uint64_t logits_fnv, std::uint32_t kv_from = 0U) {
        namespace ds = strix::deepseek41;
        const auto mine = cache_->insert_tiers(s, logits_fnv, kv_from);
        const auto both = ds::lockstep_insert(*cache_, s, mine, [&](std::uint64_t word) {
            std::array<std::uint64_t, 1> out{word}, in{};
            fwd_.exchange_host(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)));
            return in[0];
        });
        if (both != mine) {
            ++insert_withdrawals_;
            std::fprintf(stderr, "prefix cache: the snapshot at %u was stored by this rank only (ram %d, disk %d; both ranks ram %d, disk %d): withdrawn\n",
                         s.position, mine.ram ? 1 : 0, mine.disk ? 1 : 0, both.ram ? 1 : 0, both.disk ? 1 : 0);
        }
        return both.any();
    }
    [[nodiscard]] std::uint64_t disk_bytes() const noexcept { return disk_bytes_; }
    [[nodiscard]] double disk_seconds() const noexcept { return disk_seconds_; }

    // ---- session snapshots: each slot's tokens, tracked the same way on both ranks ----
    void on_reset(std::uint32_t slot) { hist_.at(slot).clear(); }
    // Only content keys may stand for image rows in decoded snapshots. D1 has a separate root.
    void on_prefill(std::uint32_t slot, const std::vector<std::uint32_t>& prompt, bool skip_history = false) {
        if (skip_history) hist_.at(slot).clear();
        else hist_.at(slot) = prompt;
    }
    // After a step: the rows' tokens appended; returns the slots now exactly at a block boundary (candidates).
    std::uint32_t on_step(std::span<const BatchRow> rows, const std::vector<std::uint32_t>& tokens) {
        std::uint32_t touched = 0;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            hist_.at(rows[r].slot).push_back(rows[r].token);
            last_out_.at(rows[r].slot) = tokens[r];
            touched |= 1U << rows[r].slot;
        }
        if (!cache_ || !a_.prefix_session) return 0U;
        std::uint32_t out = 0;
        for (std::uint32_t slot = 0; slot < a_.slots; ++slot)
            if (((touched >> slot) & 1U) != 0U) {
                const std::uint32_t p = fwd_.position(slot);
                if (p != 0U && p % a_.prefix_block == 0U && hist_[slot].size() == p) out |= 1U << slot;
            }
        return out;
    }
    // Inserts the state of every slot of `mask` (at a block boundary since the last step).
    void snapshot(std::uint32_t mask) {
        std::uint32_t tokens = 0, slots = 0;
        for (std::uint32_t slot = 0; slot < a_.slots; ++slot)
            if (((mask >> slot) & 1U) != 0U) { tokens = std::max(tokens, fwd_.position(slot)); ++slots; }
        if (!admit(tokens, true, slots)) return;
        for (std::uint32_t slot = 0; slot < a_.slots; ++slot) {
            if (((mask >> slot) & 1U) == 0U) continue;
            const auto t0 = Clock::now();
            const std::uint32_t p = fwd_.position(slot);
            const auto& h = hist_.at(slot);
            if (h.size() != p) throw std::runtime_error("session snapshot: token history out of step");
            const std::uint32_t from = cache_->covered(h, p);
            auto st = fwd_.export_state(slot, from);
            st.tokens = h;
            st.next_token = last_out_[slot];
            record_export(st, 3);
            const bool ok = store_lockstep(st, 0U, from);
            std::fprintf(stderr, "session snapshot slot %u at %u (KV from %u): %s in %.3f s\n", slot, p, from, ok ? "inserted" : "refused",
                         std::chrono::duration<double>(Clock::now() - t0).count());
        }
    }

    // The prompt's state into `slot` (reserved and reset) as a task of units (deepseek41_serve_sched.hpp PrefillTask):
    // resumed from `hit` (a lookup of this cache), then the prefill pieces (DevicePrefill run / extend) up to the ends
    // the scheduler gives; every end of the default piece plan on a block boundary is inserted only when publication is allowed.
    // finish() imports the state into the slot. run() is the whole prefill in the default pieces.
    class Task final : public strix::deepseek41::sched::PrefillTask {
    public:
        Task(SlotPrefill& sp, std::uint32_t slot, const std::vector<std::uint32_t>& prompt, const strix::deepseek41::PrefixLookup& hit, serve::CacheCapture capture,
             std::uint32_t stable = 0, std::shared_ptr<const strix::session::EmbedTable> embeds = {},
             bool sample = false, strix::TokenSampler* sampler = nullptr, bool whole_tick = true, const std::vector<std::uint32_t>& image_key = {},
             std::uint32_t ephemeral = 0)
            : sp_(sp), slot_(slot), prompt_(prompt), image_key_(image_key), hit_(hit), capture_(capture), embeds_(std::move(embeds)),
              sample_(sample), sampler_(sampler), t0_(Clock::now()) {
            namespace ds = strix::deepseek41;
            const auto N = static_cast<std::uint32_t>(prompt_.size());
            // Only a D1 hit may rejoin D1. A native hit keeps its native continuation, even in the band.
            pinned_ = whole_tick && !embeds_ && sp_.aligned_prefix(N) && (!hit.resume || hit.route == ds::kPrefixD1);
            const std::uint32_t capacity = std::min(sp_.a_.prefill_rows, sp_.a_.context);
            const std::uint32_t rows = strix::deepseek41::pair_defaults::served_piece_rows(
                std::min(sp_.a_.piece_rows(), capacity), capacity, N,
                strix::deepseek41::pair_defaults::whole_prompt_band(strix::deepseek41::pair_defaults::profile_resolution()), hit.resume,
                embeds_ != nullptr, !sp_.a_.prefix_dir.empty() || !sp_.a_.session_dir.empty(), sp_.cache_ && capture_.scheduled, pinned_);
            out_.resume = hit.resume;
            if (embeds_ && sp_.cache_ && image_key_.size() != N)
                throw std::logic_error("prefill task: missing image cache key");
            at_ = hit.resume;
            if (hit.resume > 0U) {
                sp_.cache_->use(sp_.loaded_, hit.key);
                if (embeds_) {
                    // The disk/RAM key is never an Engram history.
                    sp_.loaded_.tokens = engram_prompt(prompt_, embeds_, sp_.fwd_.model().config.hidden_size);
                    sp_.loaded_.tokens.resize(hit.resume);
                }
                if (hit.route == ds::kPrefixD1) {
                    if (!pinned_ || sp_.loaded_.prompt_route != ds::kPrefixD1)
                        throw std::logic_error("prefill task: D1 cache route mismatch");
                    sp_.loaded_.prompt_route = 0U;  // the native dense pin inside D1 is untiled
                }
            }
            if (hit.resume == N) {  // the whole prompt is a cached boundary (read by prepare())
                out_.d1 = out_.reusable_d1 = pinned_;
                if (pinned_) out_.route = "d1 (cache hit)";
                state_ = std::move(sp_.loaded_);
                sp_.loaded_ = {};
                out_.next_token = hit.next_token;
                out_.logits = hit.logits_fnv;
                out_.state_seconds = std::chrono::duration<double>(Clock::now() - t0_).count();
                return;
            }
            if (hit.resume > 0U) {
                sp_.prefill_->import_state(sp_.loaded_);
                sp_.loaded_ = {};
            }
            // every piece of this prompt (and the continuation of a cached prefix) runs the whole prompt's route pin
            sp_.prefill_->set_prompt_rows(N);
            out_.state_seconds = std::chrono::duration<double>(Clock::now() - t0_).count();
            auto plan = ds::select_prefix_prefill_plan(hit.resume, hit.shared, N, sp_.a_.prefix_block, rows, kMinRows,
                                                       sp_.cache_ && capture_.scheduled, sp_.a_.prefix_inrun, sp_.a_.prefix_before_tail,
                                                       sp_.a_.prefix_inrun_reach, stable, ephemeral);
            ends_ = std::move(plan.ends);
            points_ = std::move(plan.points);
            const auto& cache = sp_.a_;
            const bool optional_capture = cache.cache_profile == "agent" && !cache.set_inrun && !cache.set_reach &&
                                          !cache.prefix_before_tail && !cache.prefix_session;
            snapshots_ = serve::PrefillSnapshotPolicy::for_request(
                serve::prefill_snapshot_deferral_enabled(), optional_capture, hit.shared,
                std::max(stable, ephemeral), cache.prefix_block);
            if (sp_.diagnostics_) {
                const auto baseline = ds::plan_prefill_pieces(hit.resume, 0U, N, rows, rows, kMinRows);
                for (const auto end : ends_)
                    sp_.planned_splits_ += std::binary_search(baseline.begin(), baseline.end(), end) ? 0U : 1U;
            }
        }
        // budget 0: the piece [at, end) in one DevicePrefill run / extend. budget k > 0 (phase B): k units of the
        // piece's resumable task (DevicePrefill::begin_run / begin_extend), which may stop inside the piece.
        bool step(std::uint32_t end, std::uint32_t budget) override {
            const auto N = static_cast<std::uint32_t>(prompt_.size());
            if (at_ == N) return true;
            // after a piece that deferred its decoder (DevicePrefill::set_decoder_deferral) the continuation it was admitted
            // for runs at least that far (a shorter one would read decoder ring entries the deferred piece never wrote)
            if (!ptask_ && pin_end_ > at_ && end < pin_end_) end = pin_end_;
            if (ptask_ ? end != piece_end_ : (end <= at_ || end > N || (end != N && end % 8U != 0U)))
                throw std::runtime_error("prefill task: bad unit end " + std::to_string(end));
            namespace pd = strix::deepseek41::pair_defaults;
            const auto& startup = pd::profile_resolution();
            const bool chain = pd::served_d1_piece(pd::whole_prompt_band(startup), startup.is_turbo(), at_, end, N,
                std::min(sp_.a_.prefill_rows, sp_.a_.context), out_.d1, embeds_ != nullptr,
                !sp_.a_.prefix_dir.empty() || !sp_.a_.session_dir.empty() ||
                    (sp_.cache_ && capture_.scheduled && !snapshots_.defer_on_admission), budget);
            if (out_.d1 && !chain) throw std::logic_error("prefill task: interrupted D1 piece chain");
            // Cached D1 prefixes still require a whole tick.
            if (budget != 0U || end != N) {
                if (hit_.route == strix::deepseek41::kPrefixD1 && hit_.resume)
                    throw std::logic_error("prefill task: D1 prefix requested outside a whole tick");
                pinned_ = false;
            }
            const auto t1 = Clock::now();
            const std::uint32_t from = at_;
            // the first unit of a request in the tier's band names why it skips the whole-prompt admission (never silent)
            if (!chain && !ptask_ && out_.route.empty())
                if (const char* why = strix::deepseek41::pair_defaults::served_route_decline(at_, end, N,
                        strix::deepseek41::pair_defaults::whole_prompt_band(strix::deepseek41::pair_defaults::profile_resolution()),
                        embeds_ != nullptr, !sp_.a_.prefix_dir.empty() || !sp_.a_.session_dir.empty(), budget != 0U, pinned_))
                    out_.route = std::string("previous: ") + why;
            // in-run snapshot points of this run (both ranks: they widen the cone, so the ranks must agree)
            if (!ptask_) {
                std::vector<std::uint32_t> inside;
                for (const auto p : points_)
                    if (p > at_ && p < end) inside.push_back(p);
                // a piece whose decode state, logits and seed nobody reads (no cache insert at its end, no in-run
                // snapshot in it or in the next piece) defers its decoder cone to the next piece of the default plan
                defer_next_ = 0;
                if (end < N && inside.empty()) {
                    const auto it = std::upper_bound(ends_.begin(), ends_.end(), end);
                    const std::uint32_t next = it == ends_.end() ? N : *it;
                    const bool insert_here = sp_.cache_ && capture_.scheduled && end % sp_.a_.prefix_block == 0U && std::binary_search(ends_.begin(), ends_.end(), end);
                    const bool points_next = std::any_of(points_.begin(), points_.end(), [&](std::uint32_t p) { return p > end && p < next; });
                    if (!insert_here && !points_next) {
                        sp_.prefill_->set_decoder_deferral(next - end);
                        defer_next_ = next;
                    }
                }
                sp_.prefill_->set_snapshot_points(std::move(inside), capture_.publish);
                // the next piece of the default plan: its Engram rows are read while this piece runs
                if (end < N) {
                    const auto it = std::upper_bound(ends_.begin(), ends_.end(), end);
                    const std::uint32_t next = it == ends_.end() ? N : *it;
                    if (!embeds_) {
                        sp_.prefill_->set_engram_lookahead(std::span<const std::uint32_t>(prompt_.data() + end, next - end));
                    } else {  // image rows are dead n-gram positions of the Engram (real token id with the dead bit)
                        auto ahead = engram_prompt(std::span<const std::uint32_t>(prompt_.data() + end, next - end), embeds_,
                                                   sp_.fwd_.model().config.hidden_size);
                        sp_.prefill_->set_engram_lookahead(ahead);
                    }
                }
            }
            if (budget == 0U && !ptask_) {
                const std::span<const std::uint32_t> piece(prompt_.data() + at_, end - at_);
                const auto run_piece = embeds_ ? resolve_piece(piece) : piece;
                const bool whole = strix::deepseek41::pair_defaults::served_full_prompt(at_, end, N, embeds_ != nullptr,
                    !sp_.a_.prefix_dir.empty() || !sp_.a_.session_dir.empty(), pinned_);
                if (chain) {
                    r_ = at_ == 0U ? sp_.prefill_->run_full_prompt(prompt_, snapshots_, {}, end)
                                    : sp_.prefill_->extend_d1_piece(run_piece, at_);
                    out_.d1 = r_.d1_admitted;
                    if (out_.d1) {
                        capture_ = {};
                        points_.clear();
                    }
                    out_.reusable_d1 = false;
                    out_.route = r_.profile_route;
                } else if (whole) {
                    const strix::deepseek41::PrefillPrefix prefix{pinned_ ? sp_.a_.prefix_block : 0U, at_};
                    r_ = sp_.prefill_->run_full_prompt(prompt_, snapshots_, prefix);
                    out_.d1 = r_.d1_admitted;
                    out_.reusable_d1 = r_.reusable_d1();
                    if (!out_.d1) out_.resume = 0U;  // a declined prefix restarted cold
                    if (out_.d1 && (!pinned_ || !out_.reusable_d1)) capture_ = {};
                    if (r_.deferred_snapshots != 0U) {
                        // The captured image would have different arithmetic from the cache plan.
                        capture_ = {};
                        std::fprintf(stderr, "prefill snapshots: deferred %zu after paired admission (%s)\n",
                                     r_.deferred_snapshots, r_.profile_route.c_str());
                    }
                    if (!r_.profile_route.empty()) out_.route = r_.profile_route;
                }
                else r_ = at_ == 0U ? sp_.prefill_->run(run_piece) : sp_.prefill_->extend(run_piece);
            } else {
                if (!ptask_) {
                    const std::span<const std::uint32_t> text_piece(prompt_.data() + at_, end - at_);
                    const auto piece = embeds_ ? resolve_piece(text_piece) : text_piece;
                    strix::deepseek41::PrefillTaskOptions o;
                    o.level = strix::deepseek41::PrefillUnitLevel::finest;
                    o.moe_chunk_rows = sp_.moe_chunk_rows_;
                    ptask_ = at_ == 0U ? sp_.prefill_->begin_run(piece, o) : sp_.prefill_->begin_extend(piece, o);
                    piece_end_ = end;
                }
                (void)ptask_->step(budget == 0U ? 0xFFFFFFFFU : budget);
                for (const double w : ptask_->step_walls()) step_max_ms_ = std::max(step_max_ms_, w);
                for (const auto& u : ptask_->unit_timings()) unit_max_ms_ = std::max(unit_max_ms_, u.device_ms);
                if (!ptask_->done()) {
                    out_.prefill_seconds += std::chrono::duration<double>(Clock::now() - t1).count();
                    return false;
                }
                r_ = ptask_->result();
                ptask_.reset();
            }
            at_ = end;
            ++out_.pieces;
            pin_end_ = r_.decoder_deferred ? defer_next_ : 0U;
            if (sp_.diagnostics_) sp_.row_layers_ += r_.row_layers;
            if (end != N && sp_.cache_ && capture_.publish && end % sp_.a_.prefix_block == 0U && std::binary_search(ends_.begin(), ends_.end(), end)) {
                const auto ti = Clock::now();
                auto s = sp_.prefill_->export_state();
                s.tokens.assign(cache_prompt().begin(), cache_prompt().begin() + end);
                s.next_token = r_.next_token;
                sp_.record_export(s, 1);
                out_.inserted += sp_.store_lockstep(s, fnv_floats(r_.logits)) ? 1U : 0U;
                out_.insert_seconds += std::chrono::duration<double>(Clock::now() - ti).count();
            }
            if (sp_.cache_ && capture_.publish)
                for (const auto p : points_) {
                    if (p <= from || p >= end) continue;
                    const auto ti = Clock::now();
                    auto s = sp_.prefill_->export_state_at(p);
                    if (out_.d1) s.prompt_route = strix::deepseek41::kPrefixD1;
                    s.tokens.assign(cache_prompt().begin(), cache_prompt().begin() + p);
                    s.next_token = strix::deepseek41::kPrefixUnknownNextToken;
                    sp_.record_export(s, 0);
                    out_.inserted += sp_.store_lockstep(s, 0U) ? 1U : 0U;
                    out_.insert_seconds += std::chrono::duration<double>(Clock::now() - ti).count();
                }
            out_.prefill_seconds += std::chrono::duration<double>(Clock::now() - t1).count();
            if (at_ == N) {
                out_.next_token = r_.next_token;
                out_.logits = fnv_floats(r_.logits);
                out_.seed = sp_.prefill_->draft_seed();  // the drafter's seed (dspark-batch)
            }
            return at_ == N;
        }
        [[nodiscard]] bool mid_piece() const noexcept override { return ptask_ != nullptr; }
        [[nodiscard]] bool d1_chain() const noexcept { return out_.d1 && !done(); }
        [[nodiscard]] std::uint32_t piece_end() const noexcept override { return ptask_ ? piece_end_ : at_; }
        [[nodiscard]] std::uint32_t unit_position() const noexcept { return ptask_ ? ptask_->units_done() : 0U; }
        // rank 0: resumable units of the current piece predicted to fit in budget_ms (1 before the piece's task exists)
        [[nodiscard]] std::uint32_t units_within(double budget_ms) const { return ptask_ ? std::max(1U, ptask_->units_within(budget_ms)) : 1U; }
        // The longest resumable step wall so far (ms); it may contain several indivisible units.
        [[nodiscard]] double step_max_ms() const noexcept { return step_max_ms_; }
        [[nodiscard]] double unit_max_ms() const noexcept { return unit_max_ms_; }
        // Abandon at the drained boundary. Only a fresh run or validated import restores the sequence.
        void cancel() {
            if (ptask_) {
                ptask_->cancel();
                ptask_.reset();
            }
        }
        [[nodiscard]] std::uint32_t rows() const noexcept override { return at_; }
        [[nodiscard]] std::uint32_t total() const noexcept override { return static_cast<std::uint32_t>(prompt_.size()); }
        [[nodiscard]] std::span<const std::uint32_t> default_ends() const noexcept { return ends_; }
        [[nodiscard]] std::uint32_t slot() const noexcept { return slot_; }
        [[nodiscard]] const std::vector<std::uint32_t>& prompt() const noexcept { return prompt_; }
        [[nodiscard]] const std::vector<std::uint32_t>& cache_prompt() const { return image_key_.empty() ? prompt_ : image_key_; }
        [[nodiscard]] bool skip_history() const { return embeds_ && image_key_.empty(); }
        // The prompt as vocabulary ids: what DSpark, the history and the logs look up (an image prompt's virtual ids resolved).
        [[nodiscard]] const std::vector<std::uint32_t>& vocab_prompt() {
            if (!embeds_) return prompt_;
            if (vocab_.empty()) vocab_ = real_prompt(prompt_, embeds_, sp_.fwd_.model().config.hidden_size);
            return vocab_;
        }
        // after the last unit: the state into the slot
        PrefillOutcome finish(std::vector<float>* scores = nullptr) {
            if (!done()) throw std::runtime_error("prefill task: finish before the last unit");
            const auto t2 = Clock::now();
            double final_insert = 0.0;
            if (state_.layers.empty()) {
                state_ = sp_.prefill_->export_state();
                state_.tokens = embeds_ ? engram_prompt(prompt_, embeds_, sp_.fwd_.model().config.hidden_size) : prompt_;
                state_.next_token = r_.next_token;
                sp_.record_export(state_, 2);
                if (sp_.cache_ && capture_.publish && total() % sp_.a_.prefix_block == 0U) {
                    const auto ti = Clock::now();
                    const auto pin = state_.prompt_route;
                    if (out_.d1) state_.prompt_route = strix::deepseek41::kPrefixD1;
                    if (embeds_) state_.tokens.swap(image_key_);
                    out_.inserted += sp_.store_lockstep(state_, out_.logits) ? 1U : 0U;
                    if (embeds_) state_.tokens.swap(image_key_);
                    state_.prompt_route = pin;
                    final_insert = std::chrono::duration<double>(Clock::now() - ti).count();
                    out_.insert_seconds += final_insert;
                    out_.prefill_seconds += final_insert;
                }
            }
            if (prefill_log_enabled()) out_.state_fnv = fnv_state_bytes(state_);
            sp_.fwd_.import_state(slot_, state_);
            if (sample_) out_.next_token = sp_.fwd_.sample_prefill_token(r_.logits, total(), sampler_);
            if (scores) *scores = std::move(r_.logits);
            out_.handoff_seconds = std::chrono::duration<double>(Clock::now() - t2).count() - final_insert;
            out_.seconds = std::chrono::duration<double>(Clock::now() - t0_).count();
            return out_;
        }

    private:
        SlotPrefill& sp_;
        // An image prompt's piece: the splice of its virtual ids goes to the prefill (both ranks the same), the run's
        // tokens are the vocabulary ids (kept in resolved_: a resumable task reads them across steps).
        std::span<const std::uint32_t> resolve_piece(std::span<const std::uint32_t> piece) {
            auto res = strix::session::resolve_embed_run(piece, embeds_, {sp_.fwd_.model().config.hidden_size});
            resolved_ = std::move(res.tokens);
            if (!res.splice.segments.empty()) sp_.prefill_->set_embed_rows(std::move(res.splice));
            return resolved_;
        }
        std::uint32_t slot_;
        std::vector<std::uint32_t> prompt_, image_key_;
        strix::deepseek41::PrefixLookup hit_;
        serve::CacheCapture capture_;
        bool pinned_ = false;
        std::shared_ptr<const strix::session::EmbedTable> embeds_;  // null: a text prompt (nothing below runs)
        bool sample_;
        strix::TokenSampler* sampler_;
        std::vector<std::uint32_t> resolved_, vocab_;
        Clock::time_point t0_;
        std::uint32_t at_ = 0;
        std::vector<std::uint32_t> ends_;
        std::uint32_t defer_next_ = 0, pin_end_ = 0;  // decoder deferral: the next piece's end asked for / admitted
        std::vector<std::uint32_t> points_;  // --prefix-inrun-snapshots: snapshot points inside the runs (plan_prefill_runs)
        serve::PrefillSnapshotPolicy snapshots_;
        strix::deepseek41::PrefillResult r_;
        strix::deepseek41::AttentionState state_;
        PrefillOutcome out_;
        std::unique_ptr<strix::deepseek41::PrefillTask> ptask_;  // phase B: the current piece's resumable task
        std::uint32_t piece_end_ = 0;
        double step_max_ms_ = 0.0, unit_max_ms_ = 0.0;
    };
    std::unique_ptr<Task> begin(std::uint32_t slot, const std::vector<std::uint32_t>& prompt, const strix::deepseek41::PrefixLookup& hit, serve::CacheCapture capture,
                                std::uint32_t stable = 0, std::shared_ptr<const strix::session::EmbedTable> embeds = {},
                                bool sample = false, strix::TokenSampler* sampler = nullptr, bool whole_tick = true, const std::vector<std::uint32_t>& image_key = {},
                                std::uint32_t ephemeral = 0) {
        return std::make_unique<Task>(*this, slot, prompt, hit, capture, stable, std::move(embeds), sample, sampler, whole_tick, image_key, ephemeral);
    }
    // Cohort retention owns a complete lane, including any subsequently decoded rows.
    // Its caller advances to the next attention window before handing the suffix back.
    PrefillOutcome continue_slot(std::uint32_t slot, const std::vector<std::uint32_t>& history,
                                 std::span<const std::uint32_t> tokens, std::vector<float>& scores, bool reusable_d1,
                                 const std::function<void()>& on_piece = {}) {
        namespace ds = strix::deepseek41;
        namespace pd = ds::pair_defaults;
        auto st = fwd_.export_state(slot);
        if (st.position != history.size()) throw std::logic_error("cohort prefill: slot history out of step");
        st.tokens = history;
        prefill_->import_state(st);
        auto prompt = std::move(st.tokens);
        prompt.insert(prompt.end(), tokens.begin(), tokens.end());
        const auto total = static_cast<std::uint32_t>(prompt.size());
        const auto max_rows = max_rows_ != 0U ? max_rows_ : std::min(a_.prefill_rows, a_.context);
        const bool pinned = reusable_d1 && pd::served_d1_prefix(pd::whole_prompt_band(pd::profile_resolution()),
            total, max_rows, BatchForward::max_rows, true, 0U, !a_.session_dir.empty());
        ds::PrefillResult r;
        if (pinned) {
            r = prefill_->run_full_prompt(prompt, {}, {BatchForward::max_rows, st.position});
        } else {
            prefill_->set_prompt_rows(total);
            const auto ends = ds::plan_prefill_pieces(st.position, 0U, total, max_rows, max_rows, kMinRows);
            auto at = st.position;
            for (const auto end : ends) {
                r = prefill_->extend(tokens.subspan(at - st.position, end - at));
                at = end;
                if (on_piece) on_piece();
            }
        }
        auto out = prefill_->export_state();
        out.tokens = std::move(prompt);
        out.next_token = r.next_token;
        fwd_.import_state(slot, out);
        PrefillOutcome result;
        result.next_token = r.next_token;
        result.d1 = r.d1_admitted;
        result.reusable_d1 = r.reusable_d1();
        result.resume = pinned && !result.d1 ? 0U : st.position;
        result.route = std::move(r.profile_route);
        result.seed = prefill_->draft_seed();
        scores = std::move(r.logits);
        return result;
    }
    // One dummy prompt through the device prefill on both ranks (first launches, scratch first touch). Nothing enters
    // the prefix cache or a slot; the next run is a fresh sequence.
    // band: the dummy prompt is inside the whole-prompt band and takes the served long-prompt route (run_full_prompt,
    // the same call as a whole served piece; both ranks call it, it exchanges the admission).
    void warm(std::uint32_t rows, bool band) {
        std::vector<std::uint32_t> dummy(std::min({rows, a_.prefill_rows, a_.context}));
        for (std::uint32_t i = 0; i < dummy.size(); ++i) dummy[i] = 1000U + i;
        if (band) (void)prefill_->run_full_prompt(dummy);
        else (void)prefill_->run(dummy);
    }
    PrefillOutcome run(std::uint32_t slot, const std::vector<std::uint32_t>& prompt, const strix::deepseek41::PrefixLookup& hit, serve::CacheCapture capture,
                       std::uint32_t stable = 0, std::shared_ptr<const strix::session::EmbedTable> embeds = {},
                       bool sample = false, strix::TokenSampler* sampler = nullptr, std::vector<float>* scores = nullptr,
                       const std::vector<std::uint32_t>& image_key = {}, std::uint32_t ephemeral = 0) {
        auto t = begin(slot, prompt, hit, capture, stable, std::move(embeds), sample, sampler, true, image_key, ephemeral);
        while (!t->done()) (void)t->step(strix::deepseek41::sched::next_unit_end(t->rows(), t->default_ends(), 0U, kMinRows), 0U);
        return t->finish(scores);
    }
    struct GroupMember {
        std::uint32_t slot = 0;
        const std::vector<std::uint32_t>* prompt = nullptr;
        bool sample = false;
        strix::TokenSampler* sampler = nullptr;
    };
    [[nodiscard]] serve::PrefillGroupCapacity group_capacity() const noexcept { return prefill_->group_capacity(); }
    [[nodiscard]] std::uint32_t route_class(std::uint32_t rows) const noexcept { return prefill_->route_class(rows); }
    // ONE DevicePrefill::run_group over fresh prompts (no prefix-cache resume: members are misses by construction).
    // Per member the same steps as Task::finish: export, record, cache insert (same condition), import into its slot.
    // Timing: the pass is shared, so each member reports the whole group's wall time as prefill_seconds / seconds
    // (a member's TTFT really includes the whole pass); handoff_seconds is the member's own export/insert/import.
    // The shared counters (state.prefill_seconds) therefore count the pass once per member: the log says
    // "group k/n" so readers can divide. insert[i] is the caller's per-member capture decision (as in the solo path).
    std::vector<PrefillOutcome> run_group(const std::vector<GroupMember>& members, const std::vector<bool>& insert,
                                          std::span<std::vector<float>> scores = {}) {
        if (members.size() < 2U || insert.size() != members.size() || (!scores.empty() && scores.size() != members.size()))
            throw std::invalid_argument("run_group: inconsistent member inputs");
        const auto t0 = Clock::now();
        std::vector<strix::deepseek41::PrefillSegment> segments;
        segments.reserve(members.size());
        for (const auto& m : members) segments.push_back({std::span<const std::uint32_t>(*m.prompt)});
        auto results = prefill_->run_group(segments);
        if (results.size() != members.size()) throw std::runtime_error("run_group: result count differs from the members");
        const double pass = std::chrono::duration<double>(Clock::now() - t0).count();
        std::vector<PrefillOutcome> outs(members.size());
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto t2 = Clock::now();
            const auto& prompt = *members[i].prompt;
            auto& o = outs[i];
            o.next_token = results[i].next_token;
            o.logits = fnv_floats(results[i].logits);
            o.pieces = 1U;
            o.prefill_seconds = pass;
            o.seed = prefill_->draft_seed(i);  // the drafter's seed of member i (as the solo path's draft_seed())
            auto state = prefill_->export_state(i);
            state.tokens = prompt;
            state.next_token = results[i].next_token;
            record_export(state, 2);
            double ins = 0.0;
            if (cache_ && insert[i] && prompt.size() % a_.prefix_block == 0U) {
                const auto ti = Clock::now();
                o.inserted += store_lockstep(state, o.logits) ? 1U : 0U;
                ins = std::chrono::duration<double>(Clock::now() - ti).count();
                o.insert_seconds = ins;
                o.prefill_seconds += ins;
            }
            if (prefill_log_enabled()) o.state_fnv = fnv_state_bytes(state);
            fwd_.import_state(members[i].slot, state);
            if (members[i].sample) o.next_token = fwd_.sample_prefill_token(results[i].logits, prompt.size(), members[i].sampler);
            if (!scores.empty()) scores[i] = std::move(results[i].logits);
            o.handoff_seconds = std::chrono::duration<double>(Clock::now() - t2).count() - ins;
            o.group_k = static_cast<std::uint32_t>(i + 1U);
            o.group_n = static_cast<std::uint32_t>(members.size());
            o.group_class = prefill_->route_class(static_cast<std::uint32_t>(prompt.size()));
            o.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        return outs;
    }

private:
    const Args& a_;
    BatchForward& fwd_;
    std::unique_ptr<strix::deepseek41::PrefixHostLease> host_lease_;
    std::uint64_t host_budget_mb_ = 0, capture_checks_ = 0, capture_bypasses_ = 0, capture_peak_ = 0;
    std::uint64_t insert_withdrawals_ = 0, lookup_drops_ = 0;  // lockstep repairs (settle / store_lockstep)
    std::uint64_t state_bytes_per_token_ = 0;  // exported attention state per position, token id included (admit())
    const bool diagnostics_ = ::strix::levers::raw("STRIX_DS41_PREFIX_DIAGNOSTICS") && std::string_view(::strix::levers::raw("STRIX_DS41_PREFIX_DIAGNOSTICS")) == "1";
    std::array<std::uint64_t, 4> exports_{};
    std::uint64_t export_bytes_ = 0, row_layers_ = 0, planned_splits_ = 0;
    std::unique_ptr<strix::deepseek41::DevicePrefill> prefill_;
    std::unique_ptr<strix::deepseek41::PrefixCache> cache_;
    strix::deepseek41::AttentionState loaded_;  // prepare()'s state
    std::uint64_t disk_bytes_ = 0;
    double disk_seconds_ = 0.0;
    std::vector<std::vector<std::uint32_t>> hist_;  // per slot: the tokens of positions [0, position)
    std::vector<std::uint32_t> last_out_;           // per slot: the greedy token of its last row
    std::uint32_t max_rows_ = 0;                    // prefill_'s configured row limit per run/extend call
    std::uint32_t moe_chunk_rows_ = 0;              // phase B tasks' MoE chunk (STRIX_DS41_SERVE_SCHED_MOE_CHUNK)
};

// The prompt of a prefill command, rank 0 -> rank 1 in messages of kTokensPerMessage tokens (rank 1: received).
void send_prompt(BatchForward& fwd, std::span<const std::uint32_t> prompt, std::vector<std::uint32_t>* received) {
    std::vector<std::byte> o(std::size_t{kTokensPerMessage} * 4U), i(o.size());
    const std::size_t n = received ? received->size() : prompt.size();
    for (std::size_t at = 0; at < n; at += kTokensPerMessage) {
        const std::size_t take = std::min<std::size_t>(kTokensPerMessage, n - at);
        std::fill(o.begin(), o.end(), std::byte{0});
        if (!received) std::memcpy(o.data(), prompt.data() + at, take * 4U);
        fwd.exchange_host(o, i);
        if (received) std::memcpy(received->data() + at, i.data(), take * 4U);
    }
}

// The members of a prefill_group command: slot and prompt length of each, in group order (2 u32 per member), rank 0 ->
// rank 1 in one exchange_host message (rank 1: `info` is filled).
void send_group_info(BatchForward& fwd, std::vector<std::uint32_t>& info, bool lead) {
    std::vector<std::byte> o(info.size() * 4U), i(o.size());
    if (lead) std::memcpy(o.data(), info.data(), o.size());
    fwd.exchange_host(o, i);
    if (!lead) std::memcpy(info.data(), i.data(), i.size());
}

std::atomic<bool>& stop_requested() {
    static std::atomic<bool> s{false};
    return s;
}
extern "C" void on_signal(int) { stop_requested().store(true); }

// An imported state's bytes, rank 0 -> rank 1 in messages of kImportChunk bytes (rank 1 sends zeros; `in` filled).
void transfer_state(BatchForward& fwd, std::span<const std::uint8_t> out, std::vector<std::uint8_t>* in) {
    const std::size_t n = in ? in->size() : out.size();
    std::array<std::byte, kImportChunk> zeros{}, back;
    for (std::size_t at = 0; at < n; at += kImportChunk) {
        const std::size_t take = std::min(kImportChunk, n - at);
        auto received = std::span(back).first(take);
        if (in) {
            fwd.exchange_host(std::span(zeros).first(take), received);
            std::memcpy(in->data() + at, received.data(), take);
        } else {
            fwd.exchange_host(std::as_bytes(out.subspan(at, take)), received);
        }
    }
}

// The serve control round identifies the same import on both ranks. The state file independently verifies its own
// checksum and digest. An unsuccessful vote frees the provisional slot before the next request can use it.
template <class Prepare, class Relay, class Restore, class Discard>
std::string staged_pair_import(strix::dist::Communicator* comm, Watchdog& dog, const Control& c, std::uint32_t rank,
                               Prepare&& prepare, Relay&& relay, Restore&& restore, Discard&& discard) {
    namespace state = strix::pair::state;
    state::ImportBinding binding{};
    const std::uint64_t fields[] = {c.pkey, c.prefix_bytes, c.pslot, c.presume};
    static_assert(sizeof fields == sizeof binding);
    std::memcpy(binding.data(), fields, sizeof fields);
    try {
        state::stage_and_restore(binding, c.plen,
            [&](std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t seq) {
                // This vote must be able to report a local restore failure without using the device stream.
                // world 1 (no communicator): this rank is the whole group, its vote is the group's.
                if (comm == nullptr) std::memcpy(in.data(), out.data(), std::min(in.size(), out.size()));
                else comm->exchange_host(out, in, {static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x494DU, seq});
                dog.progress();
            }, prepare, relay, restore);
    } catch (const state::ImportRejected& e) {
        discard();
        state::log_import_fallback(rank, c.pslot, c.pkey, e.what());
        return e.what();
    }
    return {};
}

// An image prompt's embed frame (pair::encode_embed_frame), rank 0 -> rank 1: its length, then its bytes in messages of
// kImportChunk bytes, the pattern of transfer_state (rank 1 sends zeros; `in` is filled).
void transfer_frame(BatchForward& fwd, std::span<const std::byte> out, std::vector<std::byte>* in) {
    std::array<std::uint64_t, 1> mine{in ? 0U : out.size()}, peer{};
    fwd.exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    if (in) {
        if (peer[0] == 0U || peer[0] > (std::uint64_t{1} << 32U)) throw std::runtime_error("embed frame: implausible length from rank 0");
        in->resize(static_cast<std::size_t>(peer[0]));
    }
    strix::pair::transfer_embed_frame_bytes(out, in ? std::span<std::byte>(*in) : std::span<std::byte>{},
        kImportChunk, [&](auto sent, auto received) { fwd.exchange_host(sent, received); });
}

// The trellis plans (site, buffers, row count; o_a group plans; head rows) are created by the first step that submits
// them and every creation synchronises: 2,885 per rank, ~0.4 s, in the first requests' steps and at the first step of
// each new row count; the device prefill's first use costs ~0.9 s more in the first prompt. The warm-up (both ranks,
// before READY) runs one step per row count 1..row_limit() (dummy tokens; each dummy slot first takes its indexer's lead
// rows one per step; segments of at most max_rows on slots 0, 1, ...) and one dummy device prefill, then resets the
// slots (with a pool their room goes back): no step after READY creates a plan (logged at STOPPED and in the loop
// profile). Rows never depend on other rows or on earlier steps of other slots (BatchForward's contract): no output
// changes (qualification: ids, prefill logits and prefix hits equal with/without warm-up). Both ranks must agree (they exchange
// the setting first). With a whole-prompt band (FAST / TURBO) the dummy device prefill is a band prompt through the
// band route (strix/serve/ready_warm.hpp; measured before: first 7,994-token request 6.44 s, second 5.27 s). Not warmed:
// the non-direct indexer and the DSpark drafter's first use.
// STRIX_DS41_SERVE_WARM: default on (=0: off). With it the DSpark speculator's cost calibration is on by default too
// (BatchSpecOptions::calib; STRIX_DS41_DSPARK_CALIB overrides): the warm-up alone gives the controller true prices
// that the old estimator mishandles (measured: C8 after C1-C4 TTFT +15 %, prefix-hit -13 % tok/s), the calibration alone
// loses cold C8 TTFT (+26 %); together, never slower in qualification (measured cohort:
// first request TTFT -19 %, prefix hit +3.7 % tok/s, held-out C1 +4.8 %). Off: the previous behaviour.
bool serve_warm_on() {
    const char* env = ::strix::levers::raw("STRIX_DS41_SERVE_WARM");
    return env == nullptr || std::strcmp(env, "0") != 0;
}
// The device prefill's warm prompt (strix/serve/ready_warm.hpp): the short route's 64 rows (the incumbent, and the rule
// without a band) or, with the FAST / TURBO whole-prompt band, a dummy prompt through the band route (run_full_prompt:
// paired D1 admission, its FAST dense / MoE / shared / Engram buffers, flash mirrors, MoE window growth, >= 2048-row
// tiles). Cover: 8192 rows, the previous MoE window cap default; above it (up to STRIX_DS41_PREFILL_MOE_WINDOW_CAP,
// default 16384) the first longer prompt grows the window on demand (allocation fallback keeps the fitting window).
constexpr std::uint32_t kWarmPrefillRows = 64;
constexpr std::uint32_t kWarmCoverRows = 8192;
strix::ds41::TrellisPlanStats plans_at_ready;

double rss_mib() {  // this process's resident host memory (VmRSS)
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);)
        if (line.rfind("VmRSS:", 0) == 0) return static_cast<double>(std::stoull(line.substr(6))) / 1024.0;
    return 0.0;
}

void warm_up(const Args& a, BatchForward& fwd, SlotPrefill* prefill, const strix::ds41::hetero::Stage* stage, Watchdog& dog, std::uint32_t rank) {
    const bool on = serve_warm_on();
    // A multi-row segment must start at or after its indexer's first compressed entry (position ratio - 1 of the KV
    // source): each dummy slot first takes `lead` rows from position 0 one per step, then the measured segment.
    const auto& layers = fwd.model().layers;
    std::uint32_t lead = 0;
    for (const auto& L : layers)
        if (L.index_source && L.kv_source_layer >= 0) lead = std::max(lead, layers.at(static_cast<std::size_t>(L.kv_source_layer)).compress_ratio - 1U);
    const std::uint32_t seg = a.context > lead ? std::min(BatchForward::max_rows, a.context - lead) : 0U;  // rows of one dummy segment
    // split decode (--hetero-listen): the steps go through the FRONT (Stage::step), so the warm-up is skipped there
    std::uint32_t rows = on && stage == nullptr ? std::min(fwd.row_limit(), seg * a.slots) : 0U;
    // the dummy slots must fit the KV pool (a small --pool-positions can hold real requests but not lead + seg per slot):
    // the default warm-up is skipped then (same decision on both ranks: same arguments); STRIX_DS41_SERVE_WARM=1 throws below
    if (rows != 0U && ::strix::levers::raw("STRIX_DS41_SERVE_WARM") == nullptr) {
        const std::uint32_t need = (rows + seg - 1U) / seg;
        bool fits = true;
        std::uint32_t held = 0;
        for (; held < need && fits; ++held) fits = fwd.reserve(held, lead + seg);
        for (std::uint32_t slot = 0; slot < held; ++slot) {
            fwd.release(slot);
            fwd.reset(slot);
        }
        if (!fits) {
            std::fprintf(stderr, "rank %u: warm-up skipped: the KV pool has no room for %u dummy slots of %u positions\n", rank, need, lead + seg);
            rows = 0U;
        }
    }
    // the device prefill's row split needs more than 8 rows (kMinRows); a smaller limit leaves it cold
    const auto band = strix::deepseek41::pair_defaults::whole_prompt_band(strix::deepseek41::pair_defaults::profile_resolution());
    const strix::serve::ReadyWarmShape shape{band.min, band.max, std::min(a.prefill_rows, a.context), a.context, kWarmCoverRows,
                                             kWarmPrefillRows, kMinRows};
    const auto plan = strix::serve::ready_warm_plan(shape, strix::serve::parse_ready_warm_rows(::strix::levers::raw("STRIX_SERVE_WARM_PROMPT_ROWS")));
    const std::uint32_t prefill_rows = plan.rows;
    const bool warm_prefill = prefill != nullptr && prefill_rows >= kMinRows;
    std::array<std::byte, 8> mine{}, peer{};
    std::memcpy(mine.data(), &rows, 4);
    std::memcpy(mine.data() + 4, &prefill_rows, 4);  // both ranks run the same dummy prompt (the band route exchanges)
    fwd.exchange_host(mine, peer);
    dog.progress();
    if (std::memcmp(mine.data(), peer.data(), mine.size()) != 0)
        poisoned(rank, "STRIX_DS41_SERVE_WARM, STRIX_SERVE_WARM_PROMPT_ROWS or the step row limit differs between the ranks");
    if (rows != 0U) {
        const auto t0 = Clock::now();
        const auto before = strix::ds41::trellis_plan_stats();
        const auto free_before = fwd.device_memory().first;
        const double rss_before = rss_mib();
        std::vector<BatchRow> step;
        std::uint32_t used = 0;
        for (std::uint32_t r = 1; r <= rows; ++r) {
            step.clear();
            for (std::uint32_t slot = 0; step.size() < r; ++slot) {
                const std::uint32_t n = std::min<std::uint32_t>(seg, r - static_cast<std::uint32_t>(step.size()));
                if (!fwd.reserve(slot, lead + seg)) throw std::runtime_error("serve warm-up: no KV room for slot " + std::to_string(slot));
                for (std::uint32_t k = 0; k < lead; ++k) {  // positions [0, lead) one row per step, as decode (never a multi-row segment)
                    const BatchRow one{slot, 1000U + k};
                    (void)fwd.step(std::span(&one, 1));
                    dog.progress();
                }
                for (std::uint32_t k = 0; k < n; ++k) step.push_back(BatchRow{slot, 1000U + lead + k});
                used = std::max(used, slot + 1U);
            }
            (void)fwd.step(step);
            dog.progress();
        }
        for (std::uint32_t slot = 0; slot < used; ++slot) {
            fwd.release(slot);
            fwd.reset(slot);
        }
        const auto steps = strix::ds41::trellis_plan_stats();
        if (warm_prefill) {
            prefill->warm(prefill_rows, plan.band);
            dog.progress();
        }
        const auto after = strix::ds41::trellis_plan_stats();
        std::fprintf(stderr, "rank %u: warm-up before READY: steps R1..R%u + device prefill %u rows in %.2f s; trellis plans %llu created in %.2f s (steps %llu), "
                     "device free %.1f MiB lower, host RSS %+.1f MiB\n", rank, rows, warm_prefill ? prefill_rows : 0U,
                     std::chrono::duration<double>(Clock::now() - t0).count(), static_cast<unsigned long long>(after.created - before.created),
                     after.seconds - before.seconds, static_cast<unsigned long long>(steps.created - before.created),
                     (static_cast<double>(free_before) - static_cast<double>(fwd.device_memory().first)) / 1048576.0, rss_mib() - rss_before);
        std::fprintf(stderr, "rank %u: warm prompt: rows %u route %s reason %s (band %u..%u, cover %u; STRIX_SERVE_WARM_PROMPT_ROWS=0: the 64-row short route)\n",
                     rank, warm_prefill ? prefill_rows : 0U, plan.band ? "band" : "short", plan.reason, band.min, band.max, kWarmCoverRows);
    }
    plans_at_ready = strix::ds41::trellis_plan_stats();
    // The target (including the full KV arena), drafter, and prefill now own their memory.
    // The two in-process ranks share one allocator and have no joint capacity grant.
    if (a.transport != "emulate") {
        auto& packs = strix::core::q8_lane_residency_budget();
        const auto device_free = fwd.device_memory().first;
        const auto host_available = mem_available_mb() << 20U;
        const auto headroom = strix::deepseek41::sched::AutoPrefillRoom{}.margin;
        const auto request = strix::env_number<std::uint64_t>("STRIX_Q8_ROWS_LANE_RESIDENT_MIB", strix::core::PackResidencyBudget::kAuto);
        packs.resolve_capacity(device_free, host_available, headroom, request);
        const auto grant = packs.budget() - packs.used();
        const char* reason = grant != 0U ? "capacity" : request == 0U ? "off-switch" : "no-room";
        std::fprintf(stderr, "rank %u: q8 lane residency: %s bytes=%llu reason=%s\n", rank,
                     grant != 0U ? "on" : "off", static_cast<unsigned long long>(grant), reason);
    }
}

// Diagnostic token-stream checksum for this rank (FNV-1a over token ids in step order).
// Omits row/slot identity and step boundaries; collisions are possible. Matching checksums
// do not establish exactness: qualification still needs complete token/logit/state comparisons.
struct StepTokenDigest {
    std::uint64_t hash = 0xcbf29ce484222325ULL, tokens = 0;
    template <typename Tokens>
    void add(const Tokens& step) {
        for (const std::uint32_t id : step) {
            for (unsigned b = 0; b < 32U; b += 8U) hash = (hash ^ ((id >> b) & 0xFFU)) * 0x100000001b3ULL;
            ++tokens;
        }
    }
};

// Per-rank step profile by rows of the step, printed when the rank stops: where a step's wall time goes on each rank
// (inside the exchanges with the peer, Engram row reads and the wait for them) and the routed-expert work it did
// (experts touched per layer, weight bytes read), so the two ranks can be compared without a profiler.
struct StepProfile {
    struct Bin {
        std::uint64_t steps = 0, unions = 0, layers = 0, expert_bytes = 0;
        std::uint64_t exchanges = 0, exchange_bytes = 0;
        double seconds = 0.0, exchange = 0.0, engram_read = 0.0, engram_wait = 0.0;
    };
    std::array<Bin, BatchForward::extended_max_rows + 1U> bins{};
    void add(const strix::deepseek41::BatchStepStats& s) {
        if (s.rows >= bins.size()) return;
        auto& b = bins[s.rows];
        ++b.steps;
        b.seconds += s.seconds;
        b.exchange += s.exchange_seconds;
        b.exchanges += s.exchanges;
        b.exchange_bytes += s.exchange_bytes;
        b.engram_read += s.engram_seconds;
        b.engram_wait += s.engram_wait_seconds;
        for (const auto u : s.union_experts) b.unions += u;
        b.layers += s.union_experts.size();
        b.expert_bytes += s.expert_bytes;
    }
    void print(std::uint32_t rank) const {
        for (std::size_t r = 1; r < bins.size(); ++r) {
            const auto& b = bins[r];
            if (b.steps == 0U) continue;
            const double n = static_cast<double>(b.steps);
            std::fprintf(stderr,
                         "rank %u: step profile rows %zu steps %llu step_ms %.2f exchange_ms %.2f engram_read_ms %.2f engram_wait_ms %.2f "
                         "experts_per_layer %.2f expert_mb_per_step %.1f expert_mb_per_row %.1f exchanges_per_step %.1f "
                         "exchange_kib_per_step %.1f\n",
                         rank, r, static_cast<unsigned long long>(b.steps), 1e3 * b.seconds / n, 1e3 * b.exchange / n, 1e3 * b.engram_read / n,
                         1e3 * b.engram_wait / n, b.layers ? static_cast<double>(b.unions) / static_cast<double>(b.layers) : 0.0,
                         static_cast<double>(b.expert_bytes) / n / 1e6, static_cast<double>(b.expert_bytes) / n / 1e6 / static_cast<double>(r),
                         static_cast<double>(b.exchanges) / n, static_cast<double>(b.exchange_bytes) / n / 1024.0);
        }
    }
};

// Plans created after READY (misses of the warm-up; all of them when it is off).
std::string plans_since_ready() {
    const auto now = strix::ds41::trellis_plan_stats();
    char b[96];
    std::snprintf(b, sizeof b, "trellis plans after READY %llu (%.2f s)", static_cast<unsigned long long>(now.created - plans_at_ready.created),
                  now.seconds - plans_at_ready.seconds);
    return b;
}

using Sessions = strix::deepseek41::PrefixCache::Sessions;
using SessionCheckpoint = strix::deepseek41::SessionCheckpoint;
using SessionBytes = strix::deepseek41::SessionBytes;
strix::deepseek41::SessionExchange session_exchange(BatchForward &fwd) {
    return [&fwd](std::span<const std::uint8_t> b) {
        return strix::deepseek41::session_peer_exchange(b, [&](auto out, auto in) { fwd.exchange_host(out, in); });
    };
}
std::unique_ptr<Sessions> make_sessions(const Args &a, std::uint32_t rank) {
    if (!a.session_ram_bytes)
        return {};
    return strix::deepseek41::admit_session_startup([&] {
        std::map<std::string, std::string> cfg{{"world", std::to_string(a.world)},
                                            {"rank", std::to_string(rank)},
                                            {"engine", "tp2-http-target"},
                                            {"layers", std::to_string(a.layers)},
                                            {"context", std::to_string(a.context)},
                                            {"slots", std::to_string(a.slots)},
                                            {"pool", std::to_string(a.pool)},
                                            {"prompt-rows", std::to_string(a.prompt_rows)},
                                            {"tp-attention", std::to_string(a.tp)},
                                            {"engram-direct", std::to_string(a.engram_direct)},
                                            {"prefill-device", std::to_string(a.device_prefill)},
                                            {"prefill-rows", std::to_string(a.prefill_rows)},
                                            {"prefill-rows-auto", std::to_string(a.prefill_rows_auto)},
                                            {"prefill-piece-rows", std::to_string(a.piece_rows())},
                                            {"prefill-min", std::to_string(a.prefill_min)},
                                            {"prefix-block", std::to_string(a.prefix_block)},
                                            {"prefix-inrun", std::to_string(a.prefix_inrun)},
                                            {"prefix-before-tail", std::to_string(a.prefix_before_tail)},
                                            {"prefix-session", std::to_string(a.prefix_session)},
                                            {"prefix-inrun-reach", std::to_string(a.prefix_inrun_reach)},
                                            {"dspark", "off"},
                                            {"sampling", "greedy"},
                                            {"layout", "fp8-ring136x528-kv288-idx68-fp32carry-v1"}};
        const auto snapshot = strix::LoaderCapture::snapshot();
        auto compat = strix::deepseek41::session_compat(std::move(cfg), {{"model", a.model}, {"draft", a.dspark}}, "/proc/self/exe", &snapshot);
        return std::make_unique<Sessions>(std::move(compat), rank, a.session_ram_bytes, a.session_dir, a.session_max_parked, a.session_disk_bytes);
    }, [](const char* reason) { std::fprintf(stderr, "session cache: off (%s)\n", reason); });
}
// A startup refusal on either rank must disable the API on both ranks.
void agree_session_startup(Args& a, BatchForward& fwd, std::unique_ptr<Sessions>& sessions) {
    if (!a.session_ram_bytes) return;
    if (strix::deepseek41::session_startup_ready(bool(sessions), a.session_explicit,
        [&](auto out, auto in) { fwd.exchange_host(out, in); })) return;
    if (sessions) std::fprintf(stderr, "session cache: off (session setup failed on peer)\n");
    sessions.reset();
    a.session_ram_bytes = 0;
    a.session_dir.clear();
}
// Every command runs only between committed target steps. Restore writes an unused slot,
// then the import barrier makes it eligible for rank 0's scheduler.
std::optional<SessionCheckpoint> session_operation(const Args &a, BatchForward &fwd, Sessions &cache, const serve::Json &message, std::uint32_t slot,
                                                   std::uint32_t rank, serve::CacheWrites writes) {
    (void)a;
    const auto op = message.find("op")->as_string();
    const auto id = message.find("id")->as_string();
    const auto ex = session_exchange(fwd);
    if (op == "capture") {
        if (!writes.allowed()) return {};
        SessionCheckpoint c;
        c.id = id;
        c.generation = message.find("generation")->as_string();
        c.rank = rank;
        c.compat_record = cache.compat().record();
        bool ok = true;
        try {
            c.attention = fwd.export_state(slot);
        } catch (...) {
            ok = false;
        }
        Sessions::agree(ok, ex, "device export");
        c.attention.next_token = static_cast<std::uint32_t>(message.find("pending")->as_int());
        for (const auto &t : message.find("history")->as_array())
            c.attention.tokens.push_back(static_cast<std::uint32_t>(t.as_int()));
        c.frontier.consumed = c.frontier.accepted = c.attention.position;
        c.frontier.pending = c.attention.next_token;
        c.frontier.emitted = static_cast<std::uint64_t>(message.find("emitted")->as_int());
        cache.capture(c, ex);
    } else if (op == "checkpoint")
        cache.checkpoint(id, ex);
    else if (op == "delete")
        cache.erase(id, ex);
    else if (op == "resume" || op == "restore" || op == "lookup" || op == "lookup_disk") {
        const bool disk = op == "restore" || op == "lookup_disk";
        if (op == "lookup" || op == "lookup_disk") return cache.resume(id, disk, ex);
        auto c = serve::restore_cached_session(cache, id, disk, ex, writes);
        bool ok = true;
        try {
            // Session matching retains the content key. Only the model sees the dead image token.
            std::vector<std::uint32_t> history;
            if (strix::session::count_embed_ids(c.attention.tokens)) {
                history = c.attention.tokens;
                for (auto& token : c.attention.tokens)
                    if (strix::session::is_embed_id(token)) token = strix::ds41::engram_dead_token(fwd.model().config.image_token_id);
            }
            fwd.import_state(slot, c.attention);
            if (!history.empty()) c.attention.tokens.swap(history);
        } catch (...) {
            ok = false;
        }
        Sessions::agree(ok, ex, "staged device import");
        return c;
    } else if (op == "host_restore") {
        (void)serve::restore_cached_session(cache, id, true, ex, writes);
    } else if (op == "park" || op == "ram_checkpoint") {
        (void)cache.resume(id, false, ex);
    } else
        throw std::invalid_argument("unknown session operation");
    return {};
}

// The device prefill of a rank, created after the drafter. Install the full paired vote in the route's own arguments.
using PrefillFactory = std::function<std::unique_ptr<SlotPrefill>(Args&)>;

// ---- rank 1: no API; runs what rank 0 sends ----
void follow(const Args& initial, BatchForward& fwd, strix::dist::Communicator& comm, Watchdog& dog, const PrefillFactory& make_prefill, strix::ds41::hetero::Stage* stage,
            StepTokenDigest& step_tokens, StepProfile& step_profile) {
    control_lock = strix::pair::Lockstep(1U);
    control_single = false;
    Args a = initial;
    dog.pause(true);
    auto sessions = make_sessions(a, 1U);
    agree_session_startup(a, fwd, sessions);
    dog.pause(false);
    std::unique_ptr<strix::ds41::dspark::DeviceDrafter> drafter;
    std::unique_ptr<strix::deepseek41::BatchSpeculator> spec;
    std::uint64_t dspark_free_before = 0;  // device free memory before the drafter (0: no drafter on this rank)
    if (!a.dspark.empty() && a.dspark_ranks == 2U) {  // this rank drafts its half of the device-prefilled requests
        const auto w = strix::ds41::dspark::load_weights(a.model, a.dspark, fwd.token_embd_device() != nullptr, !a.native_experts.empty());
        const auto free_before = dspark_free_before = fwd.device_memory().first;
        drafter = std::make_unique<strix::ds41::dspark::DeviceDrafter>(w->weights, a.allow_graphs, fwd.token_embd_device());
        strix::deepseek41::BatchSpecOptions so;
        so.hybrid_proposer = a.hybrid_proposer;
        so.expert_window = strix::ds41::dspark::expert_window(a.dspark_window);
        so.vocabulary = a.dspark_vocab;
        so.rank = 1U;
        so.world = 2U;
        so.split_started = false;
        so.coop = dspark_coop(a).effective;
        so.exchange = [&](std::span<const std::byte> out, std::span<std::byte> in) { fwd.exchange_host(out, in); };
        so.calib = serve_warm_on() && stage == nullptr;  // with the warm-up (split decode skips it)
        spec = std::make_unique<strix::deepseek41::BatchSpeculator>(fwd, *drafter, a.slots, so);
        log_dspark_memory(1U, w->weights, a, free_before, fwd.device_memory().first);
    }
    if (dspark_free_before != 0U) log_dspark_resident(1U, dspark_free_before, fwd.device_memory().first);
    const auto prefill_owner = make_prefill(a);  // after the drafter (lead() does the same)
    SlotPrefill* const prefill = prefill_owner.get();
    serve::Json ready = serve::Json::object();
    ready.set("event", serve::Json("READY"));
    ready.set("rank", serve::Json(1));
    ready.set("group_id", serve::Json(a.group_id));
    ready.set("epoch", serve::Json(a.epoch));
    // the same FAST qualification as rank 0 (the agreement is the pair minimum either way)
    if (prefill) (void)pair_group_agreement(fwd, route_group_policy(a),
                                            serve::qualify_fast(prefill->group_capacity(), route_group_policy(a), strix::ds41::kGroupFastQualified));
    if (prefill) prefill->reconcile(fwd, 1U);
    warm_up(a, fwd, prefill, stage, dog, 1U);
    event(ready);
    Control reply;
    std::vector<BatchRow> last_rows;  // the last step's rows and tokens: the prefix bookkeeping waits for its commits
    std::vector<std::uint32_t> last_tokens;
    std::vector<BatchRow> spec_rows;  // the same for the drafter (staged once, at the next round or control block)
    std::uint64_t spec_step = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> round_commits;  // commits that came in draft rounds
    std::unique_ptr<SlotPrefill::Task> task;  // STRIX_DS41_SERVE_SCHED=interleave: the prefill rank 0 runs in units
    std::optional<strix::pair::EmbedFrameReceiver> frame_receiver;  // built by the first image prompt (never on the text path)
    const auto log_outcome = [&](std::uint32_t slot, std::uint32_t tokens, const PrefillOutcome& o) {
        if (prefill_log_enabled()) {
            std::fprintf(stderr, "rank 1 prefill slot %u: %u tokens, resume %u, %u pieces; token %u logits_fnv %016llx state_fnv %016llx; %.3f s", slot, tokens,
                         o.resume, o.pieces, o.next_token, static_cast<unsigned long long>(o.logits), static_cast<unsigned long long>(o.state_fnv), o.seconds);
            if (o.group_n != 0U) std::fprintf(stderr, " group %u/%u contract %u class %#x", o.group_k, o.group_n, strix::ds41::kGroupContractVersion, o.group_class);
            std::fprintf(stderr, "\n");
        }
    };
    for (;;) {
        const auto in = exchange_control_frame(fwd, reply);
        reply.pkey = 0;  // the import digest echo goes out once
        dog.progress();
        std::uint32_t magic = 0;
        std::memcpy(&magic, in.data(), 4U);
        if (spec && magic == strix::deepseek41::BatchSpeculator::round_magic) {  // a draft round of rank 0's next step
            strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
            (void)spec->follow_packet(std::span<const std::byte>(in.data(), strix::deepseek41::BatchSpeculator::round_bytes), spec_rows,
                                      last_tokens, spec_step, &round_commits);
            continue;
        }
        const auto c = accept_control_frame(fwd, reply, in);
        std::optional<strix::device::LinuxDpmBoostGuard::Lease> boost;
        const auto command = static_cast<Command>(c.command);
        if (command == Command::step || command == Command::prefill || command == Command::prefill_group ||
            command == Command::prefill_unit) boost.emplace(decode_power());
        std::array<std::uint32_t, 64> kept{};
        kept.fill(0xFFFFFFFFU);
        for (std::uint32_t i = 0; i < c.commits; ++i) {
            if (spec) spec->follow_commit(c.commit[i] >> 16U, c.commit[i] & 0xFFFFU);
            else fwd.commit(c.commit[i] >> 16U, c.commit[i] & 0xFFFFU);
            kept.at(c.commit[i] >> 16U) = c.commit[i] & 0xFFFFU;
        }
        for (const auto& [slot, k] : round_commits) kept.at(slot) = k;
        round_commits.clear();
        if (spec) spec->follow_stage(spec_rows, last_tokens, spec_step);  // before anything moves the slots
        if (prefill && !last_rows.empty()) {
            std::vector<BatchRow> rows;
            std::vector<std::uint32_t> toks;
            std::array<std::uint32_t, 64> seen{};
            for (std::size_t r = 0; r < last_rows.size(); ++r)
                if (seen.at(last_rows[r].slot)++ < kept[last_rows[r].slot]) rows.push_back(last_rows[r]), toks.push_back(last_tokens[r]);
            (void)prefill->on_step(rows, toks);
        }
        last_rows.clear();
        if (c.snaps != 0U) {  // rank 0's session snapshots of the last step, before anything changes the slots
            if (prefill == nullptr) throw std::runtime_error("control channel: snapshots without a prefix cache");
            prefill->snapshot(c.snaps);
        }
        if (c.command == static_cast<std::uint32_t>(Command::shutdown)) return;
        if (c.command == static_cast<std::uint32_t>(Command::heartbeat)) continue;
        if (c.command == static_cast<std::uint32_t>(Command::quiesce)) {  // rank 0 went idle: no GPU receive left posted
            fwd.quiesce();
            continue;
        }
        if (c.command == static_cast<std::uint32_t>(Command::session)) {
            if (!sessions || c.pslot >= a.slots || c.prefix_bytes == 0 || c.prefix_bytes > (16U << 20U) || c.ops > std::size(c.op))
                throw std::runtime_error("invalid session control command");
            for (std::uint32_t i = 0; i < c.ops; ++i) {
                const auto kind = c.op[i] >> 30U, slot = (c.op[i] >> 24U) & 63U, positions = c.op[i] & 0xFFFFFFU;
                if (kind == kPoolRelease)
                    fwd.release(slot);
                else if (kind != kPoolReserve || !fwd.reserve(slot, positions))
                    throw std::runtime_error("session pool operation failed");
            }
            std::vector<std::uint8_t> bytes(c.prefix_bytes);
            transfer_state(fwd, {}, &bytes);
            const auto message = serve::parse_json(std::string(bytes.begin(), bytes.end()));
            dog.pause(true);
            try {
                const auto restored = session_operation(a, fwd, *sessions, message, c.pslot, 1U,
                                                        serve::CacheWrites::from_mask(c.cache_writes, 0U));
                if (restored && prefill)
                    prefill->on_prefill(c.pslot, restored->attention.tokens);
                reply.pkey = 1;
            } catch (const std::exception &e) {
                std::fprintf(stderr, "session rank 1: %s\n", e.what());
                reply.pkey = 0;
            }
            dog.pause(false);
            dog.progress();
            continue;
        }
        if (c.command == static_cast<std::uint32_t>(Command::import_state)) {  // POST /admin/import-state on rank 0
            if (c.ops > std::size(c.op) || c.pslot >= a.slots || c.prefix_bytes == 0U || c.prefix_bytes > (std::uint64_t{1} << 32U))
                throw std::runtime_error("control channel: bad import command");
            for (std::uint32_t i = 0; i < c.ops; ++i) {
                const std::uint32_t kind = c.op[i] >> 30U, slot = (c.op[i] >> 24U) & 63U, positions = c.op[i] & 0xFFFFFFU;
                if (kind == kPoolRelease) fwd.release(slot);
                else if (kind != kPoolReserve || !fwd.reserve(slot, positions)) throw std::runtime_error("control channel: pool operation failed on rank 1");
            }
            std::vector<std::uint8_t> bytes;
            strix::deepseek41::AttentionState st;
            const auto relay = [&] {
                transfer_state(fwd, {}, &bytes);
                dog.progress();
            };
            const auto restore = [&] {
                st = strix::deepseek41::deserialize_attention_state(bytes);
                if (st.digest() != c.pkey) throw std::runtime_error("imported state: the digest differs from rank 0's");
                if (a.pool == 0U) fwd.reset(c.pslot);
                fwd.import_state(c.pslot, st);
            };
            if ((c.pflags & kImportPairCommit) != 0U) {
                const auto declined = staged_pair_import(&comm, dog, c, 1U, [&] {
                    if (a.pool != 0U && (c.presume == 0U || !fwd.reserve(c.pslot, c.presume)))
                        throw std::runtime_error("the peer KV pool has no room for the state");
                    bytes.resize(c.prefix_bytes);
                }, relay, restore, [&] {
                    if (a.pool != 0U) fwd.release(c.pslot);
                    else fwd.reset(c.pslot);
                });
                if (!declined.empty()) continue;
            } else {
                bytes.resize(c.prefix_bytes);
                relay();
                restore();
            }
            if (spec) spec->forget(c.pslot);  // its drafting contexts no longer in step on both ranks
            if (prefill) prefill->on_prefill(c.pslot, st.tokens);  // the slot's token history (session snapshots)
            reply.pkey = c.pkey;  // rank 0's acknowledgement round
            continue;
        }
        if (c.command == static_cast<std::uint32_t>(Command::prefill_unit)) {  // the next unit of the task (or its abort)
            if (!task) throw std::runtime_error("control channel: prefill unit without a prefill task");
            if ((c.pflags & kPrefillAbort) != 0U) {
                dog.pause(true);
                (void)strix::deepseek41::sched::apply_unit(*task, 0U, 0U, true);
                dog.pause(false);
                task.reset();
                continue;
            }
            dog.pause(true);
            const bool done = strix::deepseek41::sched::apply_unit(*task, c.pend, c.pbudget, false) == strix::deepseek41::sched::UnitResult::complete;
            dog.pause(false);
            check_unit(fwd, 1U, {done, task->rows(), task->unit_position()});
            if (done) {
                const auto o = task->finish();
                prefill->on_prefill(task->slot(), task->cache_prompt(), task->skip_history() || o.d1);
                if (spec) spec->imported(task->slot(), task->vocab_prompt(), task->total(), o.next_token, o.seed.streams, o.seed.rows, fwd.stream());
                log_outcome(task->slot(), task->total(), o);
                task.reset();
            }
            continue;
        }
        const bool is_group = c.command == static_cast<std::uint32_t>(Command::prefill_group);
        const bool is_prefill = c.command == static_cast<std::uint32_t>(Command::prefill);
        if (is_group ? (prefill == nullptr || c.pslot < 2U || c.pslot > kMaxGroupMembers || c.pslot > a.slots)
          : is_prefill ? (prefill == nullptr || c.plen == 0U || c.plen >= a.context || c.pslot >= a.slots)
                       : (c.command != static_cast<std::uint32_t>(Command::step) || c.rows == 0U || c.rows > fwd.row_limit()))
            throw std::runtime_error("control channel: unexpected command");
        if (c.ops > std::size(c.op)) throw std::runtime_error("control channel: too many pool operations");
        for (std::uint32_t i = 0; i < c.ops; ++i) {  // the pool operations of rank 0, in its order
            const std::uint32_t kind = c.op[i] >> 30U, slot = (c.op[i] >> 24U) & 63U, positions = c.op[i] & 0xFFFFFFU;
            if (kind == kPoolRelease) fwd.release(slot);
            else if (kind != kPoolReserve || !fwd.reserve(slot, positions)) throw std::runtime_error("control channel: pool operation failed on rank 1");
        }
        for (std::uint32_t s = 0; s < a.slots; ++s)
            if ((c.resets >> s) & 1U) {
                fwd.reset(s);
                if (prefill) prefill->on_reset(s);
                if (spec) spec->release(s);
            }
        if (is_group) {  // n prompts (slots and lengths first), then the same ONE group pass as rank 0
            std::vector<std::uint32_t> info(std::size_t{c.pslot} * 2U);
            send_group_info(fwd, info, false);
            std::vector<std::vector<std::uint32_t>> prompts(c.pslot);
            std::vector<SlotPrefill::GroupMember> members(c.pslot);
            std::uint32_t used = 0;
            std::size_t joined_len = 0;
            for (std::uint32_t m = 0; m < c.pslot; ++m) {
                const std::uint32_t slot = info[std::size_t{m} * 2U], len = info[std::size_t{m} * 2U + 1U];
                if (slot >= a.slots || ((used >> slot) & 1U) != 0U || len == 0U || len >= a.context)
                    throw std::runtime_error("control channel: bad prefill group member");
                used |= 1U << slot;
                joined_len += len;
            }
            // the members' prompts back to back in one prompt transfer (rank 0 sends them joined)
            std::vector<std::uint32_t> joined(joined_len);
            send_prompt(fwd, {}, &joined);
            for (std::size_t m = 0, at = 0; m < c.pslot; ++m) {
                const std::uint32_t len = info[m * 2U + 1U];
                prompts[m].assign(joined.begin() + static_cast<std::ptrdiff_t>(at), joined.begin() + static_cast<std::ptrdiff_t>(at + len));
                at += len;
                members[m] = {info[m * 2U], &prompts[m], ((c.prefix_bytes >> m) & 1U) != 0U};
            }
            std::vector<bool> insert_flags(c.pslot, false);
            dog.pause(true);
            for (std::uint32_t m = 0; m < c.pslot; ++m) {  // a miss by construction on both ranks (lookup keeps the counters in step)
                const auto hit = prefill->lookup(prompts[m]);
                if (hit.resume != 0U) throw std::runtime_error("prefill group: rank 1 holds a prefix for a member (resume " + std::to_string(hit.resume) + ")");
                const auto plen = static_cast<std::uint32_t>(prompts[m].size());
                const bool capture = prefill->has_cache() && plen >= a.prefix_block;
                insert_flags[m] = serve::CacheWrites::from_mask(c.cache_writes, m).capture(
                    capture && prefill->admit(plen, (c.pflags & 1U) != 0U)).publish;
            }
            const auto outs = prefill->run_group(members, insert_flags);
            for (std::uint32_t m = 0; m < c.pslot; ++m) {
                prefill->on_prefill(members[m].slot, prompts[m]);
                if (spec) spec->imported(members[m].slot, prompts[m], static_cast<std::uint32_t>(prompts[m].size()), outs[m].next_token, outs[m].seed.streams, outs[m].seed.rows, fwd.stream());
                log_outcome(members[m].slot, static_cast<std::uint32_t>(prompts[m].size()), outs[m]);
            }
            dog.pause(false);
            continue;
        }
        if (is_prefill) {  // the prompt, then the same prefill as rank 0 (the cache must give rank 0's hit)
            std::vector<std::uint32_t> prompt(c.plen);
            send_prompt(fwd, {}, &prompt);
            const bool image = (c.pflags & kPrefillEmbeds) != 0U;
            std::shared_ptr<const strix::session::EmbedTable> embeds;
            std::vector<std::uint32_t> real;  // image prompt: the vocabulary ids (DSpark / history lookups)
            if (image) {  // the frame of the image rows follows the prompt; any frame error is fatal for the pair
                std::vector<std::byte> frame;
                transfer_frame(fwd, {}, &frame);
                if (!frame_receiver) frame_receiver.emplace();
                try {
                    auto got = frame_receiver->receive(frame, prompt, &strix::dist::crc32c);
                    embeds = std::move(got.table);
                    prompt = std::move(got.ids);
                    real = real_prompt(prompt, embeds, fwd.model().config.hidden_size);
                } catch (const std::exception& e) {
                    poisoned(1U, std::string("image prompt frame: ") + e.what());
                }
            }
            const bool sample = (c.pflags & kPrefillSample) != 0U;
            const auto image_key = image && prefill->has_cache() ? strix::vision::image_cache_key(prompt, embeds) : std::vector<std::uint32_t>{};
            const auto& cache_prompt = image_key.empty() ? prompt : image_key;
            auto hit = prefill->lookup(cache_prompt, sample, image || (c.pflags & (kPrefillTask | kPrefillIdleWhole)) == kPrefillTask);
            // Another entry than rank 0 announced is not an error of this rank: both ranks are told, both drop the
            // prompt's snapshots and both run it as a miss (this rank threw here while rank 0 waited for it).
            const bool same = strix::deepseek41::prefix_lookup_same(hit, c.presume, c.pshared, c.pkey);
            dog.pause(true);  // a long prompt's prefill is one round
            const bool ok = !same || prefill->prepare(cache_prompt, hit);
            if (prefill->has_cache()) {  // every cached prefill: the same entry on both ranks, or the same miss
                Control ack;
                ack.command = static_cast<std::uint32_t>(Command::prefill);
                ack.pflags = strix::deepseek41::prefix_lookup_vote(ok, same);
                const auto peer = exchange(fwd, ack);  // the peer may still be reading its files: the watchdog stays paused
                hit = prefill->settle(cache_prompt, hit, ack.pflags, peer.pflags);
            } else if (!same) {
                throw std::runtime_error("prefix cache: rank 0 announced a hit (resume " + std::to_string(c.presume) +
                                         ") for a prompt this rank does not cache");
            }
            const bool capture = prefill->has_cache() && hit.resume < c.plen && c.plen >= a.prefix_block;
            const auto insert = serve::CacheWrites::from_mask(c.cache_writes, 0U).capture(
                capture && prefill->admit(c.plen, (c.pflags & 1U) != 0U));
            if ((c.pflags & kPrefillTask) != 0U) {  // interleave: units follow (prefill_unit)
                if (task) throw std::runtime_error("control channel: a prefill task is already running");
                task = prefill->begin(c.pslot, prompt, hit, insert, (c.pflags >> kPrefillHintShift) * a.prefix_block,
                                      embeds, sample, nullptr, (c.pflags & kPrefillIdleWhole) != 0U, image_key,
                                      c.reserved_prefill[1] * a.prefix_block);
                if (task->done()) {  // the whole prompt was cached: no unit (rank 0 does the same)
                    const auto o = task->finish();
                    prefill->on_prefill(c.pslot, cache_prompt, (image && image_key.empty()) || o.d1);
                    if (spec) spec->imported(c.pslot, image ? real : prompt, c.plen, o.next_token, o.seed.streams, o.seed.rows, fwd.stream());
                    log_outcome(c.pslot, c.plen, o);
                    task.reset();
                }
                dog.pause(false);
                continue;
            }
            const auto o = prefill->run(c.pslot, prompt, hit, insert, (c.pflags >> kPrefillHintShift) * a.prefix_block, embeds, sample, nullptr, nullptr, image_key,
                                        c.reserved_prefill[1] * a.prefix_block);
            prefill->on_prefill(c.pslot, cache_prompt, (image && image_key.empty()) || o.d1);
            if (spec) spec->imported(c.pslot, image ? real : prompt, c.plen, o.next_token, o.seed.streams, o.seed.rows, fwd.stream());
            log_outcome(c.pslot, c.plen, o);
            dog.pause(false);
            continue;
        }
        std::array<BatchRow, BatchForward::extended_max_rows> step_rows;
        std::copy_n(c.row, std::min(c.rows, BatchForward::max_rows), step_rows.begin());
        if (c.rows > BatchForward::max_rows) std::copy_n(c.extra_rows, c.rows - BatchForward::max_rows, step_rows.begin() + BatchForward::max_rows);
        const auto rows = std::span<const BatchRow>(step_rows.data(), c.rows);
        for (const auto& row : rows)
            if (strix::session::is_embed_id(row.token)) poisoned(1U, "a virtual (image) id in a step row");
        if (spec) spec->follow_lookup_windows(c.pend);  // for follow_stage of these rows (after this step)
        const strix::exec::GraphRouteScope target_route(c.plen ? strix::exec::GraphRoute::speculative_target
                                                              : strix::exec::GraphRoute::plain);
        const auto& tokens = stage ? stage->step(rows) : fwd.step(rows, strix::deepseek41::serve_control::sampled_mask(c));
        step_tokens.add(tokens);
        step_profile.add(fwd.last_stats());
        last_rows.assign(rows.begin(), rows.end());
        spec_rows = last_rows;
        last_tokens = tokens;
        ++spec_step;
        dog.progress();
    }
}

// ---- rank 0: HTTP + the scheduler ----
struct Running {
    explicit Running(serve::CacheRetention policy) : writes(policy) {}
    const serve::CacheWrites writes;
    strix::session::KvHandle owner;
    serve::PendingSession pending; // only while this candidate awaits native admission
    BatchSequence seq;
    std::shared_ptr<strix::TokenSampler> sampler;
    std::size_t published = 0;
    serve::RunTokenCursor run_tokens;
    Clock::time_point start, first_token;
    bool has_first = false;
    std::uint32_t prefill_overtakes = 0;
    bool device_prefill = false;  // the prompt goes through the device prefill before the next step
    // every request: prompt tokens resumed from the prefix cache / continued from an imported state (disjoint)
    strix::deepseek41::serve_observe::PromptAccount account;
    // Every request: DSpark drafts proposed / accepted
    std::uint64_t proposed = 0, accepted = 0;
    std::uint64_t session_emitted = 0;
};

struct ServeState {
    std::mutex mutex;
    std::uint64_t steps = 0, rows = 0, decode_rows = 0, prompt_rows = 0, admitted = 0;
    double step_seconds = 0.0;
    std::uint64_t prefills = 0, prefill_tokens = 0, cached_tokens = 0;
    double prefill_seconds = 0.0;
    std::uint64_t prefill_cancellations = 0;
    double scheduler_max_unit_ms = 0.0;
    strix::deepseek41::PrefixCacheStats cache;
    std::uint32_t busy = 0;
    std::atomic<bool> draining{false}, failed{false};
    // copies the engine thread publishes in the per-step block (the HTTP threads read only these): the communicator's
    // counters at every step while armed, else at the first step after a status or metrics read asked for them
    // (stats_wanted, which also refreshes the KV pool's largest free reservation); the speculator's on every step.
    // The reads ask at most once a second (wanted_at, by the clock read under the step lock, so the asks are a second
    // apart in lock order whatever the readers' delays) and pending asks coalesce: however often the status is polled,
    // the engine thread does, over any interval of T seconds, at most T + 2 communicator copies (88 bytes) and free-list
    // walks (one map node per free range, at most slots + 1; none without a KV pool) for it. Two of them can run on
    // consecutive steps (an ask left pending by a slow step, then the next one). The reads still take the step lock for
    // their copy, as before (and now one clock read under it).
    strix::dist::CommunicatorStats comm;
    std::atomic<bool> stats_wanted{true};
    Clock::time_point wanted_at{};
    std::uint64_t pool_free = 0;
    std::uint64_t kv_bytes_free = 0; // scheduler-owned allocator snapshot, protected by mutex
    strix::deepseek41::BatchSpecStats spec;
    bool spec_published = false;
    // what a status or metrics read copies under the mutex (it formats after unlocking)
    struct Copy {
        std::uint32_t busy = 0;
        std::uint64_t steps = 0, rows = 0, decode_rows = 0, prompt_rows = 0;
        double step_seconds = 0.0;
        std::uint64_t prefills = 0, prefill_tokens = 0, cached_tokens = 0;
        double prefill_seconds = 0.0;
        std::uint64_t prefill_cancellations = 0;
        double scheduler_max_unit_ms = 0.0;
        strix::deepseek41::PrefixCacheStats cache;
        strix::dist::CommunicatorStats comm;
        std::uint64_t pool_free = 0;
        bool spec_published = false;
    };
    // under mutex: the counters and the communicator's copy (and asks the next step for a fresh one when the last ask is
    // a second old, by the clock read here under the lock, so asks are a second apart in lock order); the speculator's
    // copy on every snapshot
    Copy copy_locked(strix::deepseek41::BatchSpecStats& spec_out) {
        if (const auto now = Clock::now(); now - wanted_at >= std::chrono::seconds(1)) {
            wanted_at = now;
            stats_wanted.store(true, std::memory_order_relaxed);
        }
        spec_out = spec;
        return Copy{busy, steps, rows, decode_rows, prompt_rows, step_seconds, prefills, prefill_tokens, cached_tokens,
                    prefill_seconds, prefill_cancellations, scheduler_max_unit_ms, cache, comm, pool_free, spec_published};
    }
};

// POST /admin/import-state: the HTTP thread checks and parses the body, the scheduler imports it between steps.
struct ImportResult {
    int status = 200;
    std::string error;
    std::string fallback;
    std::uint32_t slot = 0;
    double queue_seconds = 0.0, replicate_seconds = 0.0, device_seconds = 0.0;
};
struct ImportJob {
    strix::deepseek41::AttentionState state;
    std::vector<std::uint8_t> bytes;
    std::string sha256;
    std::uint64_t digest = 0;
    std::uint32_t reserve_tokens = 0;
    Clock::time_point queued;
    strix::pair::state::ImportPublication publication;
    std::promise<ImportResult> done;
};
struct ImportBox {
    std::mutex mutex;
    std::deque<std::shared_ptr<ImportJob>> jobs;
};

struct SessionJob {
    serve::Json message;
    std::promise<std::pair<int, std::string>> done;
};
struct SessionBox {
    std::mutex mutex;
    std::deque<std::shared_ptr<SessionJob>> jobs;
};
void handle_session(const Args &a, const serve::ApiConfig &config, SessionBox &box, const serve::HttpRequest &request, serve::HttpResponseWriter &response) {
    const auto fail = [&](int status, const std::string &text) {
        auto out = serve::Json::object();
        out = serve::session_error(status == 401 ? "authentication_error" : "invalid_request", text);
        response.send(status, "application/json", out.dump());
    };
    if (!a.session_ram_bytes)
        return fail(404, "session cache is disabled");
    if (!config.api_key.empty() && request.header("authorization") != "Bearer " + config.api_key && request.header("x-api-key") != config.api_key)
        return fail(401, "invalid or missing API key");
    try {
        auto j = std::make_shared<SessionJob>();
        j->message = serve::session_command(request.method, request.path, request.body);
        auto future = j->done.get_future();
        {
            const std::lock_guard lock(box.mutex);
            if (box.jobs.size() >= a.max_queue)
                return fail(429, "session queue full");
            box.jobs.push_back(j);
        }
        if (future.wait_for(std::chrono::seconds(300)) != std::future_status::ready)
            return fail(503, "session operation timed out; query status before retrying");
        const auto result = future.get();
        response.send(result.first, "application/json", result.second);
    } catch (const serve::SessionApiError &e) {
        response.send(e.status, "application/json", serve::session_error(e.code, e.what()).dump());
    } catch (const std::exception &e) {
        fail(400, e.what());
    }
}

// An imported state parked in a slot until a request whose prompt starts with its tokens takes it.
struct Parked {
    std::string session_id;
    std::uint64_t session_emitted = 0;
    std::uint32_t slot = 0, position = 0, next_token = 0;
    std::vector<std::uint32_t> tokens;
    std::string sha256;
};

std::string hex16(std::uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return b;
}

// The route itself (rank 0's HTTP thread): checks, SHA-256, parse, then waits for the scheduler's import.
void handle_import(const Args& a, const serve::ApiConfig& config, ServeState& state, ImportBox& box, const serve::HttpRequest& request,
                   serve::HttpResponseWriter& response) {
    const auto t0 = Clock::now();
    const auto fail = [&](int status, const std::string& message, const std::string& fallback = {}) {
        serve::Json e = serve::Json::object();
        serve::Json inner = serve::Json::object();
        inner.set("message", serve::Json(message));
        inner.set("type", serve::Json(status == 401 ? "authentication_error" : "invalid_request_error"));
        e.set("error", std::move(inner));
        e.set("imported", serve::Json(false));
        if (!fallback.empty()) e.set("fallback", serve::Json(fallback));
        response.send(status, "application/json", e.dump());
    };
    if (request.method != "POST") return fail(405, "POST the state file's bytes");
    if (!config.api_key.empty() && request.header("authorization") != "Bearer " + config.api_key && request.header("x-api-key") != config.api_key)
        return fail(401, "invalid or missing API key");
    if (state.draining.load() || state.failed.load()) return fail(503, "the server is draining or failed");
    if (const auto f = request.header("x-state-format"); !f.empty() && f != "strix/ds41-attention-state-v1")
        return fail(415, "X-State-Format must be strix/ds41-attention-state-v1");
    if (request.body.empty()) return fail(400, "empty body: send the state file's bytes");
    auto job = std::make_shared<ImportJob>();
    job->sha256 = strix::model_content_identity_hex(strix::sha256_bytes(std::as_bytes(std::span(request.body.data(), request.body.size()))));
    auto want = request.header("x-state-sha256");
    std::transform(want.begin(), want.end(), want.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (!want.empty() && want != job->sha256) return fail(400, "X-State-Sha256 does not match the body (" + job->sha256 + ")");
    const double sha_s = std::chrono::duration<double>(Clock::now() - t0).count();
    const auto t1 = Clock::now();
    try {
        job->bytes.assign(request.body.begin(), request.body.end());
        job->state = strix::deepseek41::deserialize_attention_state(job->bytes);
    } catch (const std::exception& e) {
        return fail(400, std::string("not a valid state: ") + e.what());
    }
    const auto& st = job->state;
    if (st.layers.size() != a.layers) return fail(400, "the state has " + std::to_string(st.layers.size()) + " layers, the server " + std::to_string(a.layers));
    for (std::uint32_t l = 0; l < a.layers; ++l)
        if (!strix::deepseek41::attention_layer_present(st.layers[l])) return fail(400, "layer " + std::to_string(l) + " is missing from the state");
    if (st.position == 0U || st.tokens.size() != st.position) return fail(400, "the state's token history does not match its position");
    if (st.position + 1U >= a.context) return fail(413, "the state fills the context (" + std::to_string(a.context) + ")");
    job->reserve_tokens = a.default_max_tokens;
    if (const auto r = request.header("x-state-reserve-tokens"); !r.empty()) {
        try {
            job->reserve_tokens = static_cast<std::uint32_t>(std::stoul(r));
        } catch (const std::exception&) {
            return fail(400, "X-State-Reserve-Tokens must be a number");
        }
    }
    job->digest = st.digest();
    const double parse_s = std::chrono::duration<double>(Clock::now() - t1).count();
    job->queued = Clock::now();
    auto future = job->done.get_future();
    {
        const std::lock_guard lock(box.mutex);
        box.jobs.push_back(job);
    }
    if (future.wait_until(job->queued + std::chrono::milliseconds(a.import_timeout_ms)) != std::future_status::ready &&
        job->publication.cancel()) return fail(503, "import deadline before commit", "pair");
    const auto res = future.get();
    if (res.status != 200) return fail(res.status, res.error, res.fallback);
    serve::Json out = serve::Json::object();
    out.set("imported", serve::Json(true));
    out.set("position", serve::Json(static_cast<std::uint64_t>(st.position)));
    out.set("sha256", serve::Json(job->sha256));
    out.set("next_token", serve::Json(static_cast<std::uint64_t>(st.next_token)));
    out.set("digest", serve::Json(hex16(job->digest)));
    out.set("bytes", serve::Json(static_cast<std::uint64_t>(job->bytes.size())));
    out.set("slot", serve::Json(static_cast<std::uint64_t>(res.slot)));
    serve::Json timing = serve::Json::object();
    timing.set("sha256_s", serve::Json(sha_s));
    timing.set("parse_s", serve::Json(parse_s));
    timing.set("queue_s", serve::Json(res.queue_seconds));
    timing.set("replicate_s", serve::Json(res.replicate_seconds));
    timing.set("device_s", serve::Json(res.device_seconds));
    timing.set("server_s", serve::Json(std::chrono::duration<double>(Clock::now() - t0).count()));
    out.set("timing", std::move(timing));
    response.send(200, "application/json", out.dump());
}

// POST /admin/import-state/v2/<id>/{begin,chunk,finalize,validate,commit,abort}:
// Streams immutable cache sections in <= 4 MiB SHA-256-checked chunks, validates the assembled v1 state
// on validate, and commits into the exact same ImportBox scheduler queue on commit (keeping v1 untouched).
std::unique_ptr<strix::ds41::StateTransferV2Store> make_import_v2_store(const Args& a, ServeState& state, ImportBox& box) {
    strix::ds41::StateTransferV2Store::Config cfg;
    cfg.max_active = strix::ds41::StateTransferV2Store::server_max_active(a.slots);
    cfg.lease_seconds = strix::ds41::StateTransferV2Store::server_lease_seconds(a.import_timeout_ms);
    cfg.max_context = a.context;
    cfg.expected_identity = a.import_state_identity;
    cfg.on_validate = [&a](std::span<const std::uint8_t> bytes, std::uint32_t position, std::uint32_t next_token) -> std::shared_ptr<void> {
        auto parsed = std::make_shared<strix::deepseek41::AttentionState>(
            strix::deepseek41::deserialize_attention_state(bytes));
        const auto& st = *parsed;
        if (st.layers.size() != a.layers)
            throw std::invalid_argument("the state has " + std::to_string(st.layers.size()) + " layers, the server " + std::to_string(a.layers));
        for (std::uint32_t l = 0; l < a.layers; ++l) {
            if (!strix::deepseek41::attention_layer_present(st.layers[l]))
                throw std::invalid_argument("layer " + std::to_string(l) + " is missing from the state");
        }
        if (st.position == 0U || st.position != position || st.next_token != next_token || st.tokens.size() != st.position)
            throw std::invalid_argument("the state's token history or metadata does not match");
        if (st.position + 1U >= a.context)
            throw std::invalid_argument("the state fills the context (" + std::to_string(a.context) + ")");
        return parsed;
    };
    cfg.on_commit = [&a, &state, &box](const strix::ds41::StateTransferV2Store::CommitInput& in)
        -> strix::ds41::StateTransferV2Store::CommitOutcome {
        const auto commit_t0 = Clock::now();
        const auto fail = [](int status, const std::string& message, const std::string& fallback = {}) {
            strix::ds41::StateTransferV2Store::CommitOutcome out;
            out.status = status;
            out.body = serve::Json::object();
            out.body.set("error", serve::Json(message));
            out.body.set("committed", serve::Json(false));
            out.body.set("imported", serve::Json(false));
            if (!fallback.empty()) out.body.set("fallback", serve::Json(fallback));
            return out;
        };
        if (state.draining.load() || state.failed.load())
            return fail(503, "the server is draining or failed");
        if (!in.assembled || !in.validated_state)
            return fail(409, "validated state payload unavailable");
        const auto parsed = std::static_pointer_cast<strix::deepseek41::AttentionState>(in.validated_state);
        auto job = std::make_shared<ImportJob>();
        job->state = *parsed;
        job->bytes = *in.assembled;
        job->sha256 = in.sha256;
        job->digest = job->state.digest();
        job->reserve_tokens = in.reserve_tokens.value_or(a.default_max_tokens);
        job->queued = Clock::now();
        auto future = job->done.get_future();
        {
            const std::lock_guard lock(box.mutex);
            box.jobs.push_back(job);
        }
        if (future.wait_until(job->queued + std::chrono::milliseconds(a.import_timeout_ms)) != std::future_status::ready &&
            job->publication.cancel())
            return fail(503, "import deadline before commit", "pair");
        const auto res = future.get();
        if (res.status != 200) return fail(res.status, res.error, res.fallback);
        strix::ds41::StateTransferV2Store::CommitOutcome out;
        out.status = 200;
        out.body = serve::Json::object();
        out.body.set("validated", serve::Json(true));
        out.body.set("committed", serve::Json(true));
        out.body.set("imported", serve::Json(true));
        out.body.set("id", serve::Json(in.id));
        out.body.set("position", serve::Json(static_cast<std::uint64_t>(in.position)));
        out.body.set("sha256", serve::Json(in.sha256));
        out.body.set("next_token", serve::Json(static_cast<std::uint64_t>(in.next_token)));
        out.body.set("digest", serve::Json(hex16(job->digest)));
        out.body.set("bytes", serve::Json(in.bytes));
        out.body.set("slot", serve::Json(static_cast<std::uint64_t>(res.slot)));
        out.body.set("validation_s", serve::Json(in.validation_s));
        serve::Json timing = serve::Json::object();
        timing.set("validation_s", serve::Json(in.validation_s));
        timing.set("queue_s", serve::Json(res.queue_seconds));
        timing.set("replicate_s", serve::Json(res.replicate_seconds));
        timing.set("device_s", serve::Json(res.device_seconds));
        timing.set("commit_s", serve::Json(std::chrono::duration<double>(Clock::now() - commit_t0).count()));
        out.body.set("timing", std::move(timing));
        return out;
    };
    return std::make_unique<strix::ds41::StateTransferV2Store>(std::move(cfg));
}


// --import-frames PORT (streaming protocol): the PC streams the state file as
// strix::handoff pieces while its prefill runs: piece kind 1 = layer l's record (as serialize_attention_state writes it;
// sent when the prefill finished layer l), kind 2 = head | tail (next_token, tokens, digest, checksum; sent last). HELLO
// model "deepseek-v4.1/attn-state-v1", meta = u32 layers | u32 position | u32 reserve_tokens (0: the default). The bytes
// head | records | tail are the very state file (deepseek41_state_pieces.hpp); they then take the POST
// /admin/import-state path unchanged (deserialize with its checksum and digest checks, the scheduler's import between
// steps, the bytes to rank 1 behind the import command, rank 1's digest acknowledgement). The reply carries the same
// JSON as the route; any failure aborts the session (the sender's finish() throws with the reason).
void frames_import_session(const Args& a, ServeState& state, ImportBox& box, strix::handoff::Session& s,
                           strix::deepseek41::pieces::FramesImportListener& lis) {
    const auto t0 = Clock::now();
    if (state.draining.load() || state.failed.load()) throw std::runtime_error("the server is draining or failed");
    auto rx = strix::deepseek41::pieces::receive_state_file(s, a.layers);  // the PC's state file, rebuilt
    const double t_first = rx.first_piece_s, t_recv = rx.received_s;
    const std::uint32_t meta[3] = {rx.meta.layers, rx.meta.position, rx.meta.reserve_tokens};
    auto job = std::make_shared<ImportJob>();
    job->bytes = std::move(rx.bytes);
    job->state = strix::deepseek41::deserialize_attention_state(job->bytes);  // checksum + digest: the PC's exact file
    const auto& st = job->state;
    if (st.layers.size() != a.layers) throw std::runtime_error("layer count differs");
    for (std::uint32_t l = 0; l < a.layers; ++l)
        if (!strix::deepseek41::attention_layer_present(st.layers[l])) throw std::runtime_error("layer " + std::to_string(l) + " is missing from the state");
    if (st.position == 0U || st.tokens.size() != st.position || st.position != meta[1]) throw std::runtime_error("the state's position / tokens do not match");
    if (st.position + 1U >= a.context) throw std::runtime_error("the state fills the context (" + std::to_string(a.context) + ")");
    job->reserve_tokens = meta[2] != 0U ? meta[2] : a.default_max_tokens;
    job->digest = st.digest();
    job->sha256 = "frames-" + hex16(job->digest);
    const double t_parse = std::chrono::duration<double>(Clock::now() - t0).count() - t_recv;
    job->queued = Clock::now();
    auto future = job->done.get_future();
    // serialized with the listener's shutdown: no import is queued once shutdown began
    if (!lis.publish([&] {
            const std::lock_guard lock(box.mutex);
            box.jobs.push_back(job);
        }))
        throw std::runtime_error("the server is shutting down");
    const auto deadline = job->queued + std::chrono::milliseconds(a.import_timeout_ms);
    while (future.wait_until(std::min(deadline, Clock::now() + std::chrono::seconds(1))) != std::future_status::ready) {
        if (!lis.stopping() && Clock::now() < deadline) continue;
        if (job->publication.cancel()) throw std::runtime_error("handoff: fallback local (server stopping or import deadline)");
        break;  // the scheduler is deciding the commit, so wait for its verdict
    }
    const auto res = future.get();
    if (res.status != 200) throw std::runtime_error(res.fallback.empty() ? "import: " + res.error : "handoff: fallback local: " + res.error);
    serve::Json out = serve::Json::object();
    out.set("imported", serve::Json(true));
    out.set("position", serve::Json(static_cast<std::uint64_t>(st.position)));
    out.set("next_token", serve::Json(static_cast<std::uint64_t>(st.next_token)));
    out.set("digest", serve::Json(hex16(job->digest)));
    out.set("digest_without_topk", serve::Json(hex16(st.digest(true))));
    out.set("bytes", serve::Json(static_cast<std::uint64_t>(job->bytes.size())));
    out.set("slot", serve::Json(static_cast<std::uint64_t>(res.slot)));
    serve::Json timing = serve::Json::object();
    const auto fs = s.stats();
    timing.set("first_piece_s", serve::Json(t_first));
    timing.set("received_s", serve::Json(t_recv));
    timing.set("decode_s", serve::Json(fs.decode_seconds));
    timing.set("parse_s", serve::Json(t_parse));
    timing.set("queue_s", serve::Json(res.queue_seconds));
    timing.set("replicate_s", serve::Json(res.replicate_seconds));
    timing.set("device_s", serve::Json(res.device_seconds));
    timing.set("server_s", serve::Json(std::chrono::duration<double>(Clock::now() - t0).count()));
    out.set("timing", std::move(timing));
    const std::string body = out.dump();
    s.reply(0, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(body.data()), body.size()));
}

// One DeepSeek chat contract and one set of request defaults on both serving paths.
void configure_pair_http(serve::ApiConfig& config, const Args& a, std::uint32_t eos, bool expert_tp, bool engine_samples) {
    config.model_id = a.model_id;
    config.default_max_tokens = a.default_max_tokens;
    if (a.skeleton_planner_tokens) config.planner_max_tokens = *a.skeleton_planner_tokens;
    config.allow_remote_planner = a.allow_remote_planner;
    config.planner_url = a.planner_url;
    config.default_thinking = a.default_thinking;  // --default-thinking (off: chat mode unless the request enables thinking)
    config.sampling_policy = engine_samples ? "sampling-v1" : a.http_sampling_greedy ? "greedy" : "reject";
    config.responses = a.http_responses;
    config.capabilities = a.http_capabilities;
    config.stream_receipts = a.http_stream_receipts;
    config.sse_keepalive_seconds = a.http_sse_keepalive;
    config.sse_progress_seconds = a.http_sse_progress_interval;
    config.engine_description = std::string("deepseek41 engine group (2 ranks, ") + (expert_tp ? "TP" : "EP") +
        " experts" + (a.tp ? " + TP attention" : "") + "), " + std::to_string(a.slots) + " slots" +
        (a.cohort() ? ", shared multi-request decoder" : "") +
        (engine_samples ? ", greedy or seeded sampling" : ", greedy, exact per request");
    const auto& profile = strix::deepseek41::pair_defaults::profile_resolution();
    if (engine_samples && (profile.profile == strix::profile::Name::fast || profile.is_turbo())) {
        serve::apply_model_sampling_defaults(config, sampling_defaults::temperature,
                                             sampling_defaults::top_p, sampling_defaults::min_p);
        config.infer_filter_temperature = true;
        const char* baseline = strix::envcfg::text("STRIX_DS41_BASELINE");
        config.thinking_loop_guard = serve::thinking_guard_enabled(profile.profile, baseline);
    }
    config.stop_tokens.clear();
    for (const auto stop : sampling_defaults::stop_tokens)
        config.stop_tokens.push_back(static_cast<std::uint32_t>(stop));
    if (std::find(config.stop_tokens.begin(), config.stop_tokens.end(), eos) == config.stop_tokens.end())
        config.stop_tokens.push_back(eos);
    config.reasoning_closure_suffix.clear();
    config.numeric_reasoning_effort = true;
    config.chat_renderer = [](const serve::ChatTemplateInput& in) { return serve::render_deepseek_v41_chat(in); };
    config.output_parser = [](const std::string& t, bool thinking, const serve::Json& tools) { return serve::parse_deepseek_v41_output(t, thinking, tools); };
    config.tool_call_marker = serve::deepseek_v41_tool_marker;
    if (!a.api_key_file.empty()) {
        auto key = file_text(a.api_key_file);
        while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
        if (key.empty()) throw std::invalid_argument("--http-api-key-file is empty");
        config.api_key = key;
    }
}

void lead(const Args& initial, BatchForward& fwd, strix::dist::Communicator* comm, Watchdog& dog, const PrefillFactory& make_prefill, strix::ds41::hetero::Stage* stage,
          StepTokenDigest& step_tokens, StepProfile& step_profile, const serve::ServiceFactory::ServeScoped* scoped = nullptr) {
    control_lock = strix::pair::Lockstep(0U);
    control_single = initial.single();
    Args a = initial;
    dog.pause(true);
    auto sessions = make_sessions(a, 0U);
    agree_session_startup(a, fwd, sessions);
    dog.pause(false);
    const bool pair_import_commit = a.pair_import_commit;
    const auto sched = strix::deepseek41::sched::options_from_env(a.device_prefill);  // STRIX_DS41_SERVE_SCHED (device: interleave unless =off)
    const auto group_policy_own = route_group_policy(a);  // STRIX_SERVE_PREFILL_GROUP (serving-only, family default auto), resolved once
    if (sched.mode != strix::deepseek41::sched::Mode::off) {
        if (!a.device_prefill) throw std::invalid_argument("STRIX_DS41_SERVE_SCHED needs --prefill-path device");
        std::fprintf(stderr, "sched: %s (starvation %.1f s, T_dev = %.3f + %.5f P s, unit %u rows, budget %u units / %.0f ms, MoE chunk %u, tasks from %u rows)\n", strix::deepseek41::sched::mode_name(sched.mode),
                     sched.starve_seconds, sched.tdev_a, sched.tdev_b, sched.unit_rows, sched.unit_budget, sched.target_ms(), sched.moe_chunk_rows, sched.min_rows);
    }

    std::fprintf(stderr, "sched: effective %s, service target %.1f ms, budget source %s, short-first %u, nesting disabled\n",
                 strix::deepseek41::sched::mode_name(sched.mode), sched.service_ms, sched.budget_source(), sched.short_first ? 1U : 0U);
    std::fprintf(stderr, "sched: admit-first %s (from %zu live requests, decode gap <= %.0f ms)\n", sched.admit_first.name(), sched.admit_first.min_live,
                 sched.admit_first.max_decode_gap_ms);
    if (sched.due_first.enabled())
        std::fprintf(stderr, "sched: due-first on (decode due after %.1f ms; %s)\n", sched.due_first.due_ms,
                     sched.mode == strix::deepseek41::sched::Mode::interleave ? "interleave" : "inactive: interleave only");
    const auto tokenizer = serve::BpeTokenizer::load_gguf(a.model);
    // the drafter is loaded before READY (requests may come as soon as READY is out)
    std::unique_ptr<strix::ds41::dspark::DeviceDrafter> drafter;
    std::unique_ptr<strix::deepseek41::BatchSpeculator> spec;
    std::uint64_t dspark_free_before = 0;
    double hetero_step_seconds = 0.0;  // split decode: the wall of the last batch step
    if (!a.dspark.empty() || a.copy_windows) {
        std::unique_ptr<strix::ds41::dspark::LoadedWeights> w;
        strix::ds41::dspark::DeviceDrafter::Options draft_options;
        if (!a.dspark.empty()) {
            w = strix::ds41::dspark::load_weights(a.model, a.dspark, fwd.token_embd_device() != nullptr, !a.native_experts.empty());
            dspark_free_before = fwd.device_memory().first;
            draft_options.allow_graphs = a.allow_graphs;
            draft_options.shared_token_embd = fwd.token_embd_device();
            draft_options.shared_output = fwd.base_output_device(w->weights.output.bytes.size());
            drafter = std::make_unique<strix::ds41::dspark::DeviceDrafter>(w->weights, draft_options);
        }
        const auto free_before = dspark_free_before;
        strix::deepseek41::BatchSpecOptions so;
        so.hybrid_proposer = a.hybrid_proposer;
        so.expert_window = strix::ds41::dspark::expert_window(a.dspark_window);
        so.vocabulary = a.dspark_vocab;
        so.prompt_rows = a.prompt_rows;
        so.align = a.prefix_session ? a.prefix_block : 0U;
        if (a.dspark_ranks == 2U && drafter) {
            so.world = 2U;
            so.split_started = false;  // rank 1 sees a prompt read in rows only row by row
            so.coop = dspark_coop(a).effective;
            so.exchange = [&](std::span<const std::byte> out, std::span<std::byte> in) { fwd.exchange_host(out, in); };
        }
        if (a.dspark_window == "balanced") {
            so.fixed_rows = 4U;
            // A lookup can turn an eight-row plain sample into a nine-row
            // verify even with drafts disabled. Keep the two prices isolated.
            so.lookup = false;
        }
        if (a.dspark_window.rfind("fixed:", 0) == 0) so.fixed_rows = static_cast<std::uint32_t>(std::stoul(a.dspark_window.substr(6)));
        if (stage) so.step_seconds = [&] { return hetero_step_seconds; };  // the split step's wall (FRONT wait, forward, TAIL)
        so.calib = serve_warm_on() && stage == nullptr;  // with the warm-up (split decode skips it)
        spec = std::make_unique<strix::deepseek41::BatchSpeculator>(fwd, drafter.get(), a.slots, so);
        if (w) log_dspark_memory(0U, w->weights, a, free_before, fwd.device_memory().first, draft_options);
        std::cerr << "strix serve: DSpark windows in the batch steps (drafter " << (w ? a.dspark : std::string("copy")) << ", window " << a.dspark_window << ", ranks "
                  << (drafter ? a.dspark_ranks : 1U) << ", drafting while <= " << a.dspark_max_inflight << " participating sequences (0: always))" << std::endl;
    }
    const auto prefill_owner = make_prefill(a);  // after the drafter (follow() does the same)
    SlotPrefill* const prefill = prefill_owner.get();
    // FAST profile: grouped only after its identity fixture (strix::ds41::kGroupFastQualified) or with an explicit auto;
    // the qualified own capacity then enters the pair agreement (both ranks group alike)
    const auto own_capacity = prefill ? serve::qualify_fast(prefill->group_capacity(), group_policy_own, strix::ds41::kGroupFastQualified)
                                      : serve::PrefillGroupCapacity::refused("no-device-prefill");
    const auto group_pair = prefill ? pair_group_agreement(fwd, group_policy_own, own_capacity)
                                    : serve::PrefillGroupAgreement{group_policy_own, own_capacity};
    const auto& group_policy = group_pair.policy;
    const auto& group_capacity = group_pair.capacity;
    serve::report_prefill_group(group_policy, group_capacity, a.slots);
    const char* const group_mode = group_policy.groups() && group_capacity.members >= 2U ? "auto" : "off";
    const char* const group_reason = !group_policy.groups() ? "policy-solo" :
        prefill ? group_capacity.reason : "no-device-prefill";
    std::fprintf(stderr, "prefill_group: %s (requested %s; %s; rows %llu, windows %llu, local rows %llu)\n",
                 group_mode, group_policy.name(), group_reason, static_cast<unsigned long long>(group_capacity.rows),
                 static_cast<unsigned long long>(group_capacity.windows), static_cast<unsigned long long>(group_capacity.local_rows));
    if (prefill) prefill->reconcile(fwd, 0U);
    warm_up(a, fwd, prefill, stage, dog, 0U);
    serve::ApiConfig config;
    config.pair_transport = comm ? &comm->transport() : nullptr;  // world 1: no pair evidence
    // --vision: image input on this front door (declared before `api`, which refers to it; destroyed after it)
    std::unique_ptr<VisionStack> vision_stack;
    if (!a.vision.empty()) {
        if (prefill == nullptr) throw std::invalid_argument("--vision needs the device prefill path (--prefill-path device)");
        vision_stack = make_vision_stack(a, fwd.model().config, *tokenizer, config.vision.media.limits);
        config.vision.adapters = {vision_stack->bridge};
        // Both ranks key on projected BF16 rows. No cached key contains a recyclable handle.
        config.vision.on_epoch = [](std::uint64_t) {};
        std::fprintf(stderr, "strix serve: image input on (vision %s)\n", vision_stack->adapter->identity().c_str());
    }
    const bool engine_samples = stage == nullptr;
    configure_pair_http(config, a, tokenizer->eos_token(), fwd.expert_tp(), engine_samples);
    config.http_slots = a.slots;
    config.sessions_enabled = a.session_ram_bytes != 0;
    config.capabilities_extra = [sched, group_policy, group_capacity, group_mode, group_reason, coop = dspark_coop(a),
                                 admission = a.prefill_admission](serve::Json& out) {
        admission.record(out, "whole_prompt_prefill");
        out.set("dspark_cooperative", dspark_coop_json(coop));
        serve::Json policy = serve::Json::object();
        policy.set("effective", serve::Json(strix::deepseek41::sched::mode_name(sched.mode)));
        policy.set("service_target_ms", serve::Json(sched.service_ms));
        policy.set("effective_unit_target_ms", serve::Json(sched.mode == strix::deepseek41::sched::Mode::interleave ? sched.target_ms() : 0.0));
        policy.set("budget_source", serve::Json(sched.budget_source()));
        policy.set("admit_first", serve::Json(sched.admit_first.name()));
        policy.set("admit_first_min_live", serve::Json(static_cast<std::uint64_t>(sched.admit_first.min_live)));
        policy.set("admit_first_max_decode_gap_ms", serve::Json(sched.admit_first.max_decode_gap_ms));
        policy.set("due_first_ms", serve::Json(sched.due_first.due_ms));
        policy.set("short_first", serve::Json(sched.short_first));
        policy.set("nested_prefill", serve::Json(false));
        policy.set("direct_prefill_below_rows", serve::Json(static_cast<std::uint64_t>(sched.min_rows)));
        {
            serve::Json g = serve::Json::object();
            g.set("requested", serve::Json(group_policy.name()));
            g.set("mode", serve::Json(group_mode));
            g.set("members", serve::Json(static_cast<std::uint64_t>(group_policy.max_members)));
            g.set("rows", serve::Json(static_cast<std::uint64_t>(group_policy.max_rows)));
            g.set("reason", serve::Json(group_reason));
            g.set("device_rows", serve::Json(group_capacity.rows));
            g.set("member_rows", serve::Json(group_capacity.member_rows));
            g.set("windows", serve::Json(group_capacity.windows));
            g.set("local_rows", serve::Json(group_capacity.local_rows));
            policy.set("prefill_group", std::move(g));
        }
        policy.set("qualification", serve::Json("pending-both-rank-gates"));
        out.set("scheduler", std::move(policy));
        if (const auto& profile = strix::deepseek41::pair_defaults::profile_json(); !profile.empty())
            out.set("profile", serve::parse_json(profile));
    };
    ServeState state;
    if (comm) state.comm = comm->stats();  // the start-up exchanges, before any HTTP thread reads the copy (world 1: none)
    if (a.pool != 0U) {
        state.pool_free = fwd.pool_free_positions();
        state.kv_bytes_free = fwd.pool_free_bytes();
    }
    serve::GenerationQueue queue(a.max_queue);
    // The execution this worker serves (replica router admission, dispatch check): equal on equal launches.
    // With a KV pool the status also carries the pool's layout (its size and its bytes per pooled position), which a
    // replica router started with --kv-bytes-per-token worker reserves against kv_bytes_free.
    const std::uint64_t kv_pool_bytes = a.pool != 0U ? fwd.pool_bytes() : 0U;
    bind_worker_status(config.deployment, a, execution_identity(a, fwd.hybrid_head_identity()), [&, kv_pool_bytes] {
        const auto q = queue.snapshot();
        const std::lock_guard lock(state.mutex);
        if (a.pool != 0U)
            return serve::pooled_kv_capacity(a.slots, state.busy, q.queued, state.kv_bytes_free, kv_pool_bytes, a.pool);
        return serve::ServeCapacity{a.slots, state.busy, std::nullopt, q.queued};
    });
    config.on_drain = [&] {
        state.draining.store(true);
        queue.shutdown();  // queued requests end, new ones are refused; running ones finish
    };
    const auto weights = fwd.weight_bytes(), per_slot = fwd.state_bytes_per_slot(), workspace = fwd.workspace_bytes();
    const auto trellis = fwd.trellis_bytes() + fwd.trellis_library_bytes();
    const auto trellis_id = fwd.trellis_identity();
    const auto hybrid = fwd.hybrid_bytes();
    const std::uint64_t pool_bytes = a.pool != 0U ? fwd.pool_bytes() : 0U;  // the pool's arenas, allocated at start-up
    config.status_extra = [&](serve::Json& out) {
        const auto [free, total] = fwd.device_memory();
        serve::Json mem = serve::Json::object();
        mem.set("weights_bytes", serve::Json(weights));
        mem.set("state_bytes_per_slot", serve::Json(per_slot));
        mem.set("state_bytes", serve::Json(per_slot * a.slots));
        mem.set("workspace_bytes", serve::Json(workspace));
        if (!trellis_id.empty()) {
            mem.set("trellis_bytes", serve::Json(trellis));
            mem.set("trellis_identity", serve::Json(trellis_id));
        }
        if (hybrid != 0U) mem.set("hybrid_rot_lut_bytes", serve::Json(hybrid));
        mem.set("device_free_bytes", serve::Json(static_cast<std::uint64_t>(free)));
        mem.set("device_total_bytes", serve::Json(static_cast<std::uint64_t>(total)));
        out.set("memory", std::move(mem));
        // copies under the step lock, formatting after it (the engine takes this lock before every publication)
        const bool armed = serve::observe_armed();
        strix::deepseek41::BatchSpecStats ss;
        ServeState::Copy st;
        {
            const std::lock_guard lock(state.mutex);
            st = state.copy_locked(ss);
        }
        serve::Json slots = serve::Json::object();
        slots.set("total", serve::Json(static_cast<std::uint64_t>(a.slots)));
        slots.set("busy", serve::Json(static_cast<std::uint64_t>(st.busy)));
        slots.set("free", serve::Json(static_cast<std::uint64_t>(a.slots - st.busy)));
        slots.set("context_tokens", serve::Json(static_cast<std::uint64_t>(a.context)));
        if (a.pool != 0U) {
            slots.set("pool_positions", serve::Json(static_cast<std::uint64_t>(a.pool)));
            slots.set("pool_bytes", serve::Json(pool_bytes));  // fixed at start-up
            slots.set("pool_largest_free", serve::Json(st.pool_free));  // as of the last step that refreshed it
        }
        out.set("slots", std::move(slots));
        serve::Json batch = serve::Json::object();
        batch.set("steps", serve::Json(st.steps));
        batch.set("rows", serve::Json(st.rows));
        batch.set("decode_rows", serve::Json(st.decode_rows));
        batch.set("prompt_rows", serve::Json(st.prompt_rows));
        batch.set("mean_rows_per_step", serve::Json(st.steps ? static_cast<double>(st.rows) / static_cast<double>(st.steps) : 0.0));
        batch.set("mean_step_ms", serve::Json(st.steps ? st.step_seconds * 1e3 / static_cast<double>(st.steps) : 0.0));
        out.set("batch", std::move(batch));
        serve::Json pf = serve::Json::object();
        pf.set("scheduler", serve::Json(strix::deepseek41::sched::mode_name(sched.mode)));
        pf.set("service_target_ms", serve::Json(sched.service_ms));
        pf.set("effective_unit_target_ms", serve::Json(sched.mode == strix::deepseek41::sched::Mode::interleave ? sched.target_ms() : 0.0));
        pf.set("budget_source", serve::Json(sched.budget_source()));
        pf.set("short_first", serve::Json(sched.short_first));
        pf.set("max_unit_ms", serve::Json(st.scheduler_max_unit_ms));
        pf.set("cancellations", serve::Json(st.prefill_cancellations));
        pf.set("direct_prefill_below_rows", serve::Json(static_cast<std::uint64_t>(sched.min_rows)));
        {
            serve::Json g = serve::Json::object();
            g.set("requested", serve::Json(group_policy.name()));
            g.set("mode", serve::Json(group_mode));
            g.set("members", serve::Json(static_cast<std::uint64_t>(group_policy.max_members)));
            g.set("rows", serve::Json(static_cast<std::uint64_t>(group_policy.max_rows)));
            g.set("reason", serve::Json(group_reason));
            g.set("device_rows", serve::Json(group_capacity.rows));
            g.set("member_rows", serve::Json(group_capacity.member_rows));
            g.set("windows", serve::Json(group_capacity.windows));
            g.set("local_rows", serve::Json(group_capacity.local_rows));
            pf.set("prefill_group", std::move(g));
        }
        pf.set("fallback_reason", serve::Json(sched.mode != strix::deepseek41::sched::Mode::interleave ? "scheduler-not-interleave" :
            sched.legacy_units ? "explicit-legacy-budget" : sched.service_ms == 0.0 ? "service-disabled" : ""));
        pf.set("layer_span_prefill", serve::Json(a.layer_span_prefill));
        pf.set("hybrid_proposer", serve::Json(a.hybrid_proposer));
        pf.set("path", serve::Json(a.device_prefill ? "device" : "rows"));
        pf.set("prefills", serve::Json(st.prefills));
        pf.set("prefill_tokens", serve::Json(st.prefill_tokens));
        pf.set("cached_tokens", serve::Json(st.cached_tokens));
        pf.set("restored_tokens", serve::Json(st.cached_tokens));
        pf.set("fresh_tokens", serve::Json(st.prefill_tokens - st.cached_tokens));
        pf.set("prefill_seconds", serve::Json(st.prefill_seconds));
        if (!a.continuation_decline.empty()) pf.set("prefix_cache_declined", serve::Json(a.continuation_decline));
        if (a.prefix_cache_mb != 0U) {
            const auto& cs = st.cache;
            serve::Json pc = serve::Json::object();
            pc.set("profile", serve::Json(a.cache_profile));
            pc.set("inrun", serve::Json(a.prefix_inrun));
            pc.set("inrun_reach", serve::Json(static_cast<std::uint64_t>(a.prefix_inrun_reach)));
            pc.set("before_tail", serve::Json(a.prefix_before_tail));
            pc.set("session", serve::Json(a.prefix_session));
            pc.set("budget_bytes", serve::Json(a.prefix_cache_mb << 20U));
            pc.set("bytes", serve::Json(cs.bytes));
            pc.set("blocks", serve::Json(cs.blocks));
            pc.set("snapshots", serve::Json(cs.snapshots));
            pc.set("lookups", serve::Json(cs.lookups));
            pc.set("hits", serve::Json(cs.hits));
            pc.set("hit_tokens", serve::Json(cs.hit_tokens));
            pc.set("inserts", serve::Json(cs.inserts));
            pc.set("evicted_snapshots", serve::Json(cs.evicted_snapshots));
            pc.set("diagnostics", serve::Json(::strix::levers::raw("STRIX_DS41_PREFIX_DIAGNOSTICS") && std::string_view(::strix::levers::raw("STRIX_DS41_PREFIX_DIAGNOSTICS")) == "1"));
            pc.set("export_bytes", serve::Json(cs.export_bytes));
            pc.set("export_inrun", serve::Json(cs.export_inrun));
            pc.set("export_run", serve::Json(cs.export_run));
            pc.set("export_handoff", serve::Json(cs.export_handoff));
            pc.set("export_session", serve::Json(cs.export_session));
            pc.set("row_layers", serve::Json(cs.row_layers));
            pc.set("planned_cache_splits", serve::Json(cs.planned_splits));
            pc.set("capture_checks", serve::Json(cs.capture_checks));
            pc.set("capture_bypasses", serve::Json(cs.capture_bypasses));
            pc.set("lockstep_withdrawals", serve::Json(cs.lockstep_withdrawals));
            pc.set("lockstep_drops", serve::Json(cs.lockstep_drops));
            pc.set("capture_predicted_peak_bytes", serve::Json(cs.capture_predicted_peak));
            pc.set("host_ceiling_bytes", serve::Json(cs.host_ceiling_bytes));
            pc.set("refused", serve::Json(cs.refused));
            if (!a.prefix_dir.empty()) {
                serve::Json d = serve::Json::object();
                d.set("budget_bytes", serve::Json(a.prefix_disk_mb << 20U));
                d.set("tier_unlimited", serve::Json(a.prefix_disk_mb == 0U));
                const auto quota = strix::deepseek41::prefix_disk_quota_bytes(a.prefix_disk_mb);
                d.set("service_directory_budget_bytes", serve::Json(quota == UINT64_MAX ? std::uint64_t{0} : quota));
                d.set("service_directory_unlimited", serve::Json(quota == UINT64_MAX));
                d.set("queue_budget_bytes", serve::Json(std::uint64_t{128} << 20U));
                d.set("min_free_bytes", serve::Json(std::uint64_t{16384} << 20U));
                d.set("promote", serve::Json(false));
                d.set("bytes", serve::Json(cs.disk_bytes));
                d.set("blocks", serve::Json(cs.disk_blocks));
                d.set("snapshots", serve::Json(cs.disk_snapshots));
                d.set("hits", serve::Json(cs.disk_hits));
                d.set("written_bytes", serve::Json(cs.written_bytes));
                d.set("write_seconds", serve::Json(cs.write_seconds));
                d.set("write_errors", serve::Json(cs.write_errors));
                d.set("queued_bytes", serve::Json(cs.queued_bytes));
                d.set("queue_peak_bytes", serve::Json(cs.queue_peak_bytes));
                d.set("resource_refused", serve::Json(cs.disk_resource_refused));
                d.set("read_bytes", serve::Json(cs.read_bytes));
                d.set("read_seconds", serve::Json(cs.read_seconds));
                d.set("read_errors", serve::Json(cs.read_errors));
                d.set("scanned_files", serve::Json(cs.scanned_files));
                d.set("ignored_files", serve::Json(cs.ignored_files));
                d.set("dropped", serve::Json(cs.disk_dropped));
                pc.set("disk", std::move(d));
            }
            pf.set("prefix_cache", std::move(pc));
        }
        out.set("prefill", std::move(pf));
        const auto& cs = st.comm;  // as of the last step that copied it
        serve::Json group = serve::Json::object();
        group.set("group_id", serve::Json(a.group_id));
        group.set("epoch", serve::Json(a.epoch));
        group.set("rank", serve::Json(0));
        group.set("world", serve::Json(static_cast<std::uint64_t>(a.world)));
        group.set("state", serve::Json(state.failed.load() ? "poisoned" : state.draining.load() ? "draining" : "ok"));
        group.set("transport", serve::Json(comm ? comm->transport_name() : std::string("single")));
        group.set("exchanges", serve::Json(cs.exchanges));
        group.set("bytes_sent", serve::Json(cs.bytes_sent));
        group.set("exchange_seconds", serve::Json(cs.seconds));
        group.set("mean_exchange_us", serve::Json(cs.exchanges ? cs.seconds * 1e6 / static_cast<double>(cs.exchanges) : 0.0));
        if (armed) {  // the exchange time split (stage: device to host, wire, checks)
            const auto mean_us = [&](double s) { return serve::Json(cs.exchanges ? s * 1e6 / static_cast<double>(cs.exchanges) : 0.0); };
            group.set("stage_seconds", serve::Json(cs.stage));
            group.set("wire_seconds", serve::Json(cs.wire));
            group.set("check_seconds", serve::Json(cs.check));
            group.set("overlap_seconds", serve::Json(cs.overlap));
            group.set("finish_wait_seconds", serve::Json(cs.finish_wait));
            group.set("mean_stage_us", mean_us(cs.stage));
            group.set("mean_wire_us", mean_us(cs.wire));
            group.set("mean_check_us", mean_us(cs.check));
        }
        out.set("group", std::move(group));
        if (spec && st.spec_published) {  // DSpark windows (the speculator's lifetime counters)
            serve::Json d = serve::Json::object();
            d.set("steps", serve::Json(ss.steps));
            d.set("drafted_steps", serve::Json(ss.drafted_steps));
            d.set("windows", serve::Json(ss.windows));
            d.set("plain_rows", serve::Json(ss.plain_rows));
            d.set("rows", serve::Json(ss.rows));
            d.set("drafts_verified", serve::Json(ss.drafts_verified));
            d.set("drafts_accepted", serve::Json(ss.drafts_accepted));
            d.set("acceptance", ss.drafts_verified ? serve::Json(static_cast<double>(ss.drafts_accepted) / static_cast<double>(ss.drafts_verified))
                                                   : serve::Json());
            d.set("decode_steps", serve::Json(ss.decode_steps));
            d.set("decode_tokens", serve::Json(ss.decode_tokens));
            d.set("draft_seconds", serve::Json(ss.draft_seconds));
            d.set("plan_seconds", serve::Json(ss.plan_seconds));
            d.set("step_seconds", serve::Json(ss.step_seconds));
            d.set("finish_seconds", serve::Json(ss.finish_seconds));
            d.set("decode_seconds", serve::Json(ss.decode_seconds));
            serve::Json rows = serve::Json::array();  // index = rows of a window (1: a plain row)
            for (const auto n : ss.window_rows) rows.push(serve::Json(n));
            d.set("window_rows", std::move(rows));
            serve::Json depth = serve::Json::array();  // depth j + 1: verified after j correct drafts, correct
            for (std::size_t j = 0; j < ss.reached.size(); ++j) {
                serve::Json e = serve::Json::object();
                e.set("depth", serve::Json(static_cast<std::uint64_t>(j + 1U)));
                e.set("reached", serve::Json(ss.reached[j]));
                e.set("hit", serve::Json(ss.hit[j]));
                e.set("hit_rate", ss.reached[j] ? serve::Json(static_cast<double>(ss.hit[j]) / static_cast<double>(ss.reached[j])) : serve::Json());
                depth.push(std::move(e));
            }
            d.set("depth", std::move(depth));
            out.set("dspark", std::move(d));
        }
    };
    config.metrics_extra = [&] {
        std::ostringstream m;
        m.precision(std::numeric_limits<double>::max_digits10);  // exact values: integers as integers, doubles round-trip
        const bool armed = serve::observe_armed();
        strix::deepseek41::BatchSpecStats ss;
        ServeState::Copy st;
        {
            const std::lock_guard lock(state.mutex);  // copies only; formatting after it
            st = state.copy_locked(ss);
        }
        m << "# HELP strix_slots_busy Request slots in use.\n# TYPE strix_slots_busy gauge\nstrix_slots_busy " << st.busy << '\n';
        m << "# HELP strix_batch_steps_total Forward steps.\n# TYPE strix_batch_steps_total counter\nstrix_batch_steps_total " << st.steps << '\n';
        m << "# HELP strix_batch_rows_total Rows of the forward steps.\n# TYPE strix_batch_rows_total counter\nstrix_batch_rows_total " << st.rows << '\n';
        m << "# HELP strix_group_exchanges_total Exchanges with the peer rank.\n# TYPE strix_group_exchanges_total counter\nstrix_group_exchanges_total "
          << st.comm.exchanges << '\n';
        const auto counter = [&](const char* name, const char* help, auto value) {
            m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << " counter\n" << name << ' ' << value << '\n';
        };
        if (spec && st.spec_published) {
            counter("strix_dspark_drafts_proposed_total", "DSpark drafts verified.", ss.drafts_verified);
            counter("strix_dspark_drafts_accepted_total", "DSpark drafts accepted.", ss.drafts_accepted);
        }
        if (!armed) return m.str();
        const auto& cs = st.comm;
        const double step_seconds = st.step_seconds;
        counter("strix_group_bytes_sent_total", "Bytes sent to the peer rank.", cs.bytes_sent);
        counter("strix_group_exchange_seconds_total", "Wall time inside the exchanges with the peer rank.", cs.seconds);
        counter("strix_group_exchange_stage_seconds_total", "Exchange time staging device data to host memory.", cs.stage);
        counter("strix_group_exchange_wire_seconds_total", "Exchange time on the transport, waiting for the peer included.", cs.wire);
        counter("strix_group_exchange_check_seconds_total", "Exchange time in checks and host to device copies.", cs.check);
        counter("strix_batch_step_seconds_total", "Wall time of the forward steps.", step_seconds);
        if (spec && st.spec_published) {
            counter("strix_dspark_windows_total", "DSpark windows (steps of a request with drafts).", ss.windows);
            m << "# HELP strix_dspark_depth_reached_total Drafts verified at each depth (after every earlier draft was correct).\n"
                 "# TYPE strix_dspark_depth_reached_total counter\n";
            for (std::size_t j = 0; j < ss.reached.size(); ++j) m << "strix_dspark_depth_reached_total{depth=\"" << j + 1U << "\"} " << ss.reached[j] << '\n';
            m << "# HELP strix_dspark_depth_hit_total Drafts correct at each depth.\n# TYPE strix_dspark_depth_hit_total counter\n";
            for (std::size_t j = 0; j < ss.hit.size(); ++j) m << "strix_dspark_depth_hit_total{depth=\"" << j + 1U << "\"} " << ss.hit[j] << '\n';
        }
        return m.str();
    };
    // Construct logical ownership before starting HTTP or native request work.
    std::function<void(serve::SessionRuntime&)> native_turn;
    std::function<void()> native_failed;
    std::function<void()> native_stop_http;
    bool native_drained = false;
    strix::deepseek41::HttpSessionOwner request_owner(queue, a.context, a.slots,
        [&](serve::SessionRuntime& r) { native_turn(r); }, [&] { return native_drained; },
        [&] { if (native_failed) native_failed(); },
        [&] { if (state.failed.load() && native_stop_http) native_stop_http(); },
        vision_stack != nullptr, engine_samples);
    auto& runtime = request_owner.runtime();
    const auto request = [&](const Running& r) -> const serve::TakenJob& {
        return r.owner.valid() ? runtime.inspect(r.owner) : runtime.inspect(r.pending);
    };
    // DS41 request ownership binding ends.
    std::atomic<std::uint32_t> parked_imports{0};
    const std::uint32_t effective_import_parked = (!a.rtx_prefill_url.empty() && !a.import_parked_set)
        ? std::max<std::uint32_t>(a.slots, 1U)
        : std::max<std::uint32_t>(a.import_parked, 1U);
    const std::string_view default_rtx_handoff_path = strix::ds41::default_rtx_prefill_handoff_path(a.rtx_prefill_v1);
    std::shared_ptr<serve::RtxPrefillClient> rtx_prefill;
    if (!a.rtx_prefill_url.empty()) {
        serve::RtxPrefillOffloadConfig rcfg;
        rcfg.url = a.rtx_prefill_url;
        rcfg.min_tokens = a.rtx_prefill_min_tokens;
        rcfg.handoff_url = a.rtx_prefill_handoff;
        rcfg.handoff_api_key = config.api_key;
        const bool use_v2_handoff = !a.rtx_prefill_v1 &&
            (a.rtx_prefill_handoff.empty() || strix::ds41::handoff_url_uses_v2(a.rtx_prefill_handoff));
        if (use_v2_handoff) {
            rcfg.handoff_protocol = "v2";
            // Auto-downgrade to monolithic v1 if the remote prefill service is v1-only, unless
            // --import-state-identity is enforced (v1 does not check state identity).
            rcfg.auto_v1_fallback = a.import_state_identity.empty();
        }
        rtx_prefill = std::make_shared<serve::RtxPrefillClient>(std::move(rcfg));
        auto prev = std::move(config.prepare_job);
        config.prepare_job = [prev = std::move(prev), rtx_prefill, &parked_imports, effective_import_parked](
                                 const serve::HttpRequest& req, const serve::Json& body, serve::GenerationJob& job) {
            if (prev) prev(req, body, job);
            // DS41 imported state carries a greedy token only; skip sampled, vision, session, cancelled or short requests.
            if (job.embeds || !job.session_id.empty() || job.sampling.temperature != 0.0 || job.sampling.history ||
                (job.client_gone && job.client_gone())) return;
            if (job.prompt.size() < rtx_prefill->min_tokens()) return;
            // Decline offload while parked import slots are at capacity so another request's unclaimed state is not evicted.
            if (parked_imports.load(std::memory_order_relaxed) >= effective_import_parked) return;
            (void)rtx_prefill->try_prefill(job.prompt, job.prompt.size(), job.max_tokens);
        };
    }
    serve::ApiService api(config, tokenizer, queue, a.context, engine_samples);
    // The listener config of the family's own binary; strix-serve applies its own and then configure below.
    serve::HttpServerConfig http;
    http.bind_address = a.http_bind;
    http.port = static_cast<std::uint16_t>(a.http_port);
    http.max_connections = a.max_connections;
    if (rtx_prefill) {
        http.reserved_connections = 4U;
        http.reserved_route_prefix = "/admin/import-state";
    }
    ImportBox imports;
    auto imports_v2 = make_import_v2_store(a, state, imports);
    SessionBox session_jobs;
    // Set by the owner's stopped hook (after a failed run) or the drain; the shared lifecycle then stops the listener.
    std::atomic<bool> http_stop{false};
    bool http_stopped = false;
    native_stop_http = [&] {
        if (!http_stopped) {
            if (state.failed.load()) api.wait_for_failed_health(std::chrono::seconds(2));
            http_stopped = true;
            http_stop.store(true);
        }
    };
    // --import-frames PORT: the frames import listener lives as long as this function (destroyed on every exit path)
    std::unique_ptr<strix::deepseek41::pieces::FramesImportListener> frames;
    bool native_serving = false;  // true once the listener is bound and READY went out (earlier failures propagate unchanged)
    serve::NativeLoopService::Bindings http_bindings;
    http_bindings.handle = [&](const serve::HttpRequest& http_request, serve::HttpResponseWriter& response) {
        if (strix::deepseek41::sched::session_admin_route(a.session_ram_bytes != 0, http_request.path))
            return handle_session(a, config, session_jobs, http_request, response);
        if (http_request.path == "/admin/import-state") return handle_import(a, config, state, imports, http_request, response);
        if (strix::ds41::handle_state_transfer_v2_route(*imports_v2, config.api_key, state.draining.load() || state.failed.load(), http_request, response))
            return;
        api.handle(http_request, response);
    };
    http_bindings.configure = [&](serve::HttpServerConfig& c) {
        if (a.http_bind_set) c.bind_address = a.http_bind;
        if (a.http_port_set) c.port = static_cast<std::uint16_t>(a.http_port);
        c.max_connections = a.max_connections;
        if (rtx_prefill) {
            c.reserved_connections = std::max(c.reserved_connections, 4U);
            c.reserved_route_prefix = "/admin/import-state";
            rtx_prefill->validate_handoff_for_bind(c.bind_address, default_rtx_handoff_path);
        }
    };
    http_bindings.listening = [&](const serve::HttpServerConfig& bound, std::uint16_t port) {
        if (rtx_prefill) rtx_prefill->set_default_handoff_origin(bound.bind_address, port, default_rtx_handoff_path);
        if (a.import_frames_port != 0U) {
            frames = std::make_unique<strix::deepseek41::pieces::FramesImportListener>(
                static_cast<std::uint16_t>(a.import_frames_port),
                [&](strix::handoff::Session& s, strix::deepseek41::pieces::FramesImportListener& lis) { frames_import_session(a, state, imports, s, lis); });
            std::cerr << "strix serve: import frames listener on port " << frames->port() << std::endl;
        }
        api.set_state("ready");
        std::cerr << "strix serve: listening on " << bound.bind_address << ':' << port << " model " << a.model_id << std::endl;
        {
            if (dspark_free_before != 0U) log_dspark_resident(0U, dspark_free_before, fwd.device_memory().first);
            serve::Json ready = serve::Json::object();
            ready.set("event", serve::Json("READY"));
            ready.set("rank", serve::Json(0));
            ready.set("http", serve::Json(bound.bind_address + ":" + std::to_string(port)));
            ready.set("model", serve::Json(a.model_id));
            ready.set("slots", serve::Json(static_cast<std::uint64_t>(a.slots)));
            ready.set("context", serve::Json(static_cast<std::uint64_t>(a.context)));
            ready.set("group_id", serve::Json(a.group_id));
            ready.set("epoch", serve::Json(a.epoch));
            event(ready);
        }
        native_serving = true;
    };
    http_bindings.stop_requested = [&] { return http_stop.load(); };
    serve::NativeLoopService http_service(runtime, std::move(http_bindings));
    // Serves HTTP while the owner's control turns run on this thread; returns when the owner stops.
    const auto native_run = [&] { serve::serve_native_loop(http, http_service, scoped); };

    std::vector<std::uint32_t> pending_commits;  // rank 0's commits of the last step (rank 1 applies them first)
    const auto take_commits = [&](Control& c) {
        if (spec && a.dspark_ranks == 2U) {  // the commits no draft round carried (a round carries those made before it)
            pending_commits = spec->take_commits();
        }
        c.commits = static_cast<std::uint32_t>(pending_commits.size());
        for (std::size_t i = 0; i < pending_commits.size(); ++i) c.commit[i] = pending_commits[i];
        pending_commits.clear();
    };
    // where rank 0's decode loop spends its time (stderr every 100 steps and at the end)
    struct Profile {
        std::uint64_t steps = 0;
        double plan = 0.0, control = 0.0, step = 0.0, finish = 0.0;
        Clock::time_point last_end;
        // gaps between steps: busy (a request running) vs idle (none running: startup, client turnaround, next prompt)
        strix::serve::StepGapLedger gaps;
        // steps by row count (1..16) and by requests running (0..8+), and the steps whose drafting was allowed
        std::array<std::uint64_t, 17> by_rows{};
        std::array<std::uint64_t, 9> by_running{};
        std::uint64_t drafts_allowed = 0;
        void count(std::size_t rows, std::size_t in_flight, bool allowed) {
            ++by_rows[std::min<std::size_t>(rows, 16U)];
            ++by_running[std::min<std::size_t>(in_flight, 8U)];
            drafts_allowed += allowed ? 1U : 0U;
        }
        static std::string hist(std::span<const std::uint64_t> h) {
            std::string s;
            for (std::size_t i = 0; i < h.size(); ++i)
                if (h[i] != 0U) s += (s.empty() ? "" : ",") + std::to_string(i) + ":" + std::to_string(h[i]);
            return s.empty() ? "-" : s;
        }
        void print(const strix::deepseek41::BatchSpeculator* sp) const {
            const double n = static_cast<double>(steps);
            const auto& g = gaps.totals();
            std::fprintf(stderr, "loop profile: %llu steps; per step ms: plan %.2f, control %.2f, step %.2f, finish %.2f, between steps %.2f"
                         " (busy gaps %llu, %.2f ms each); idle %.2f s over %llu gaps (no request running, not per step)",
                         static_cast<unsigned long long>(steps), plan * 1e3 / n, control * 1e3 / n, step * 1e3 / n, finish * 1e3 / n,
                         g.busy_s * 1e3 / n, static_cast<unsigned long long>(g.busy_gaps), strix::serve::StepGapLedger::Totals::per(g.busy_s, g.busy_gaps),
                         g.idle_s, static_cast<unsigned long long>(g.idle_gaps));
            if (sp) {
                const auto& st = sp->stats();
                const auto& c = sp->controller().costs();
                std::fprintf(stderr, "; dspark: %llu drafted steps, draft %.1f s total, plan %.1f s, finish %.1f s, windows %llu, plain rows %llu,"
                             " drafts %llu accepted of %llu (cooperative %llu), lookup windows %llu (%llu accepted of %llu, host %.1f ms); costs ms plain[1..4] %.1f %.1f %.1f %.1f"
                             " row %.2f draft %.2f round %.2f coop %.2f",
                             static_cast<unsigned long long>(st.drafted_steps), st.draft_seconds, st.plan_seconds, st.finish_seconds,
                             static_cast<unsigned long long>(st.windows), static_cast<unsigned long long>(st.plain_rows),
                             static_cast<unsigned long long>(st.drafts_accepted), static_cast<unsigned long long>(st.drafts_verified),
                             static_cast<unsigned long long>(st.coop_drafts), static_cast<unsigned long long>(st.lookup_windows), static_cast<unsigned long long>(st.lookup_accepted),
                             static_cast<unsigned long long>(st.lookup_verified), st.lookup_seconds * 1e3, c.plain[1] * 1e3, c.plain[2] * 1e3, c.plain[3] * 1e3, c.plain[4] * 1e3,
                             c.row * 1e3, c.draft * 1e3, c.round * 1e3, c.coop * 1e3);
            }
            std::fprintf(stderr, "; steps by rows %s, by running %s, drafts allowed %llu; %s\n", hist(by_rows).c_str(), hist(by_running).c_str(),
                         static_cast<unsigned long long>(drafts_allowed), plans_since_ready().c_str());
        }
    } prof;
    // STRIX_SERVE_RECEIPT=1: one "serve run" line per busy window (shared whole-run receipt; clock reads the loop
    // already makes, plus one per prompt unit)
    const bool run_on = serve::cycle_receipt_enabled();
    serve::RunWindow run_window;
    const auto run_ns = [](Clock::time_point t) {
        return static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
    };
    const std::string run_identity = run_on ? "engine=deepseek41-pair draft=" + std::string(a.dspark.empty() ? "off" : "on") + " draft_max_inflight=" +
        std::to_string(a.dspark_max_inflight) + " context=" + std::to_string(a.context) + " slots=" + std::to_string(a.slots) +
        " prefill=" + (a.device_prefill ? "device" : "rows") : std::string{};
    std::vector<std::unique_ptr<Running>> running;
    std::vector<std::uint32_t> free_slots;
    for (std::uint32_t s = a.slots; s-- > 0U;) free_slots.push_back(s);
    std::uint32_t pending_resets = 0;
    std::uint32_t pending_snaps = 0;  // session snapshots rank 0 took after the last step (rank 1 takes them on the next control)
    std::vector<std::uint32_t> pool_ops;              // KV pool operations since the last step (sent to rank 1)
    std::deque<serve::PendingSession> pool_waiting;         // taken from the queue, waiting for room in the KV pool (FIFO)
    const auto publish_pool = [&] {
        if (!a.pool) return;
        const auto bytes = fwd.pool_free_bytes();
        const std::lock_guard lock(state.mutex);
        state.kv_bytes_free = bytes;
    };
    const auto pool_reserve = [&](std::uint32_t slot, std::uint32_t positions) {
        const bool ok = fwd.reserve(slot, positions);
        publish_pool(); // reserve may release an older range even when it fails
        return ok;
    };
    const auto pool_release = [&](std::uint32_t slot) {
        if (a.pool == 0U) return;
        fwd.release(slot);
        publish_pool();
        pool_ops.push_back(kPoolRelease << 30U | slot << 24U);
    };
    std::deque<Parked> parked;  // imported states waiting for their request (oldest first)
    auto last_round = Clock::now();
    // Local call and rank-1 command share the same transaction. Completion is acknowledged
    // before a captured turn is reported complete or a restored slot becomes schedulable.
    const auto session_call = [&](const serve::Json &message, std::uint32_t slot,
                                  serve::CacheWrites writes = serve::CacheWrites{serve::CacheRetention::server_policy})
                                  -> std::optional<SessionCheckpoint> {
        Control c;
        c.command = static_cast<std::uint32_t>(Command::session);
        c.pslot = slot;
        c.cache_writes = writes.bit(0U);
        take_commits(c);
        c.snaps = pending_snaps;
        pending_snaps = 0;
        if (pool_ops.size() > std::size(c.op))
            throw std::runtime_error("too many session pool operations");
        c.ops = static_cast<std::uint32_t>(pool_ops.size());
        std::copy(pool_ops.begin(), pool_ops.end(), c.op);
        pool_ops.clear();
        const auto text = message.dump();
        SessionBytes bytes(text.begin(), text.end());
        c.prefix_bytes = bytes.size();
        (void)exchange(fwd, c);
        transfer_state(fwd, bytes, nullptr);
        std::optional<SessionCheckpoint> restored;
        std::string error;
        dog.pause(true);
        try {
            restored = session_operation(a, fwd, *sessions, message, slot, 0U, writes);
        } catch (const std::exception &e) {
            error = e.what();
        }
        dog.pause(false);
        Control ack;
        ack.command = static_cast<std::uint32_t>(Command::heartbeat);
        const auto peer_ack = exchange(fwd, ack);
        dog.progress();
        last_round = Clock::now();
        // world 1: the ack is this rank's own (no peer to refuse)
        if (!error.empty() || (!a.single() && peer_ack.pkey != 1))
            throw std::runtime_error(error.empty() ? "session operation refused on peer" : error);
        return restored;
    };
    const auto finish = [&](std::size_t i, const std::string& reason, const std::string& error) {
        auto& r = *running[i];
        serve::GenerationStats st;
        st.prompt_tokens = r.seq.prompt.size();
        r.account.report(st);  // every request (the prefill rate); imported reported as a field only when observed
        st.generated_tokens = r.seq.generated.size();
        st.cycles = r.seq.generated.size();
        const auto now = Clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>((r.has_first ? r.first_token : now) - r.start).count();
        st.decode_ms = r.has_first ? std::chrono::duration<double, std::milli>(now - r.first_token).count() : 0.0;
        st.finish = reason;
        st.sampling = "greedy";
        serve::record_job_sampling(st, r.sampler.get());
        st.proposed = r.proposed;
        st.accepted = r.accepted;
        if (request(r).job.observation_complete() && r.has_first)
            st.first_token_ms = std::chrono::duration<double, std::milli>(r.first_token - request(r).submitted).count();
        std::string session_error = error;
        if (sessions && r.writes.allowed() && !request(r).job.session_id.empty() && error.empty() && reason != "cancelled" && !r.seq.generated.empty()) {
            auto message = serve::Json::object();
            message.set("op", serve::Json("capture"));
            message.set("id", serve::Json(request(r).job.session_id));
            message.set("generation", serve::Json(strix::deepseek41::session_generation()));
            message.set("pending", serve::Json(static_cast<std::uint64_t>(r.seq.generated.back())));
            message.set("emitted", serve::Json(r.session_emitted + r.seq.generated.size()));
            const auto& table = request(r).job.embeds;
            auto history = table ? strix::vision::image_cache_key(r.seq.prompt, table) : r.seq.prompt;
            history.insert(history.end(), r.seq.generated.begin(), r.seq.generated.end() - 1);
            auto ids = serve::Json::array();
            for (auto t : history)
                ids.push(serve::Json(static_cast<std::uint64_t>(t)));
            message.set("history", std::move(ids));
            try {
                session_call(message, r.seq.slot, r.writes);
            } catch (const std::exception &e) {
                session_error = e.what();
            }
        }
        if (!request(r).job.session_id.empty() && !session_error.empty()) {
            const auto failure = serve::session_failure(session_error);
            st.error_status = failure.status;
            st.error_code = failure.code;
        }
        runtime.complete_native(r.owner, st, session_error);
        pool_release(r.seq.slot);
        free_slots.push_back(r.seq.slot);
        running.erase(running.begin() + static_cast<std::ptrdiff_t>(i));
        if (running.empty()) prof.gaps.mark_idle();
        if (run_on && run_window.open()) {
            if (reason == "cancelled") run_window.cancel();
            if (running.empty()) {
                const auto receipt = run_window.close(run_ns(Clock::now()));
                std::fprintf(stderr, "%s\n", serve::format_run_receipt(receipt, run_identity).c_str());
            }
        }
        const std::lock_guard lock(state.mutex);
        state.busy = static_cast<std::uint32_t>(running.size());
    };
    const auto run_commit = [&](Running& r) {
        const auto& job = request(r).job;
        return r.run_tokens.commit(run_window, r.seq.slot, r.seq.generated, r.published, job.max_tokens, job.stop_tokens);
    };
    // publish the new tokens, then end the requests that are done
    const auto publish = [&] {
        for (std::size_t i = running.size(); i-- > 0U;) {
            auto& r = *running[i];
            if (r.seq.generated.size() == r.published) continue;
            {  // a window emits several tokens: the ones after a stop token or past max_tokens are dropped
                auto& g = r.seq.generated;
                const auto& stops = request(r).job.stop_tokens;
                g.resize(serve::retained_output_end(g, r.published, request(r).job.max_tokens, stops));
            }
            if (!r.has_first) {
                r.has_first = true;
                r.first_token = Clock::now();
            }
            const std::span<const std::uint32_t> fresh(r.seq.generated.data() + r.published, r.seq.generated.size() - r.published);
            r.published = r.seq.generated.size();
            const bool more = runtime.publish(r.owner, fresh, true, true);
            const auto& stops = request(r).job.stop_tokens;
            const bool stop = std::find(stops.begin(), stops.end(), fresh.back()) != stops.end();
            if (!more) finish(i, "cancelled", {});
            else if (stop) finish(i, "stop", {});
            else if (r.seq.generated.size() >= request(r).job.max_tokens) finish(i, "length", {});
            else if (r.seq.position + 1U >= a.context) finish(i, "context", {});
        }
    };
    // a parked state's slot back to the free ones
    const auto sync_parked = [&] {
        parked_imports.store(static_cast<std::uint32_t>(parked.size()), std::memory_order_relaxed);
    };
    const auto unpark_oldest = [&] {
        const auto p = parked.front();
        parked.pop_front();
        sync_parked();
        pool_release(p.slot);
        free_slots.push_back(p.slot);
        std::fprintf(stderr, "import: parked state of slot %u (position %u) dropped\n", p.slot, p.position);
    };
    // POST /admin/import-state: the state into a free slot on both ranks (rank 1 gets the command with the pending pool
    // operations, then the bytes), parked for the request that continues it
    const auto import_one = [&](ImportJob& j) {
        ImportResult res;
        res.queue_seconds = std::chrono::duration<double>(Clock::now() - j.queued).count();
        const auto& st = j.state;
        const auto fallback = [&](const std::string& reason) {
            res.status = 503;
            res.error = reason;
            res.fallback = "pair";
            j.done.set_value(std::move(res));
        };
        const auto deadline = j.queued + std::chrono::milliseconds(a.import_timeout_ms);
        const auto cancelled = [&] {
            if (Clock::now() >= deadline) (void)j.publication.cancel();
            return j.publication.cancelled();
        };
        if (cancelled() || (!pair_import_commit && !j.publication.begin_commit()))
            return fallback("the queued import was cancelled");
        while (!parked.empty() && parked.size() >= effective_import_parked) unpark_oldest();
        if (free_slots.empty() && !parked.empty()) unpark_oldest();
        if (free_slots.empty()) return fallback("no free slot for the state");
        const std::uint32_t slot = free_slots.back();
        std::uint32_t want = 0;
        if (a.pool != 0U) {
            want = static_cast<std::uint32_t>(strix::serve::reservation_positions(pool_rule(a.context), st.position, j.reserve_tokens));
            if (!pair_import_commit) {
                if (!pool_reserve(slot, want)) return fallback("the KV pool has no room for the state");
                pool_ops.push_back(kPoolReserve << 30U | slot << 24U | want);
            }
        }
        const auto t0 = Clock::now();
        Control c;
        c.command = static_cast<std::uint32_t>(Command::import_state);
        if (pool_ops.size() > std::size(c.op)) throw std::runtime_error("too many KV pool operations in one round");
        c.ops = static_cast<std::uint32_t>(pool_ops.size());
        std::copy(pool_ops.begin(), pool_ops.end(), c.op);
        pool_ops.clear();
        c.pslot = slot;
        c.prefix_bytes = j.bytes.size();
        c.pkey = j.digest;
        if (pair_import_commit) {
            c.pflags = kImportPairCommit;
            c.plen = st.position;
            c.presume = want;
        }
        c.snaps = pending_snaps;  // rank 1 takes the last step's session snapshots before the import may reuse a slot
        pending_snaps = 0;
        take_commits(c);  // rank 1 applies commits at every control block (before it stages the last step's rows)
        (void)exchange(fwd, c);
        auto t1 = t0;
        const auto relay = [&] {
            transfer_state(fwd, j.bytes, nullptr);
            dog.progress();
            t1 = Clock::now();
        };
        const auto restore = [&] {
            if (a.pool == 0U) fwd.reset(slot);
            fwd.import_state(slot, st);
        };
        if (pair_import_commit) {
            const auto declined = staged_pair_import(comm, dog, c, 0U, [&] {
                if (cancelled()) throw std::runtime_error("the receiver cancelled before relay");
                if (a.pool != 0U && !pool_reserve(slot, want))
                    throw std::runtime_error("the local KV pool has no room for the state");
            }, relay, [&] {
                if (cancelled()) throw std::runtime_error("the receiver cancelled before restore");
                restore();
                if (cancelled() || !j.publication.begin_commit())
                    throw std::runtime_error("the receiver cancelled before commit");
            }, [&] {
                if (a.pool != 0U) {
                    fwd.release(slot);  // the peer releases its own reservation
                    publish_pool();
                } else fwd.reset(slot);
            });
            if (!declined.empty()) {
                last_round = Clock::now();
                return fallback(declined);
            }
        } else {
            relay();
            restore();
        }
        free_slots.pop_back();
        pending_resets &= ~(1U << slot);  // a reset still pending from a request that left before its first step
        if (stage) stage->import_state(slot, st);
        if (spec) spec->forget(slot);  // its drafting contexts no longer in step on both ranks
        if (prefill) prefill->on_prefill(slot, st.tokens);
        Control ack;
        ack.command = static_cast<std::uint32_t>(Command::heartbeat);
        const auto acked = exchange(fwd, ack);  // rank 1 answers with the digest it imported
        dog.progress();
        last_round = Clock::now();
        if (!a.single() && acked.pkey != j.digest) throw std::runtime_error("imported state: rank 1 did not import the same state");
        res.slot = slot;
        res.replicate_seconds = std::chrono::duration<double>(t1 - t0).count();
        res.device_seconds = std::chrono::duration<double>(last_round - t1).count();
        Parked p;
        p.slot = slot;
        p.position = st.position;
        p.next_token = st.next_token;
        p.tokens = st.tokens;
        p.sha256 = j.sha256;
        parked.push_back(std::move(p));
        sync_parked();
        std::fprintf(stderr, "import: slot %u position %u next token %u, %zu bytes, digest %s, sha256 %.16s..; queue %.4f s, to rank 1 %.4f s, import %.4f s\n",
                     slot, st.position, st.next_token, j.bytes.size(), hex16(j.digest).c_str(), j.sha256.c_str(), res.queue_seconds,
                     res.replicate_seconds, res.device_seconds);
        j.done.set_value(res);
    };
    // the parked state a prompt continues (the longest one whose tokens begin the prompt and whose slot has room)
    const auto match_parked = [&](const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string &session_id,
                                  bool sample = false) -> std::ptrdiff_t {
        std::ptrdiff_t best = -1;
        for (std::size_t i = 0; i < parked.size(); ++i) {
            const auto& p = parked[i];
            if (p.session_id != session_id)
                continue;
            // A suffix with new images must take device prefill, never the text step loop.
            if (prompt.size() > p.position && strix::session::count_embed_ids(std::span(prompt).subspan(p.position))) continue;
            if (sample && prompt.size() == p.position) continue;  // imported state has a greedy token and no logits
            if (!session_id.empty() && (prompt.size() <= p.position || prompt[p.position] != p.next_token))
                continue;
            if (prompt.size() < p.position || !std::equal(p.tokens.begin(), p.tokens.end(), prompt.begin())) continue;
            if (a.pool != 0U && fwd.capacity(p.slot) < std::min<std::uint64_t>(a.context, prompt.size() + std::uint64_t{max_tokens} + 1U)) continue;
            if (best < 0 || p.position > parked[static_cast<std::size_t>(best)].position) best = static_cast<std::ptrdiff_t>(i);
        }
        return best;
    };
    // the device prefill of a request's prompt on both ranks (rank 1 gets the command with the pending resets and pool
    // operations, then the prompt); as_task (STRIX_DS41_SERVE_SCHED=interleave): only started, its units follow
    // --vision: per slot, what the image prefill's frame cost (the receipt line of prefill_done)
    struct ImageLog { std::uint64_t bytes = 0; double ms = 0.0; std::uint32_t spans = 0; };
    std::vector<ImageLog> image_log(a.slots);
    strix::pair::EmbedFrameLedger frame_ledger;  // what rank 1 holds of the image rows (rank 1: EmbedFrameReceiver)
    const auto prefill_done = [&](Running& r, const PrefillOutcome& o, const strix::deepseek41::PrefixLookup& hit, bool disk_failed,
                                  Clock::time_point t0) {
        const auto& prompt = r.seq.prompt;
        const auto& job_embeds = request(r).job.embeds;
        const auto plen = static_cast<std::uint32_t>(prompt.size());
        r.seq.position = plen;
        r.seq.fed = prompt.size();
        r.seq.generated.assign(1U, o.next_token);
        r.device_prefill = false;
        if (stage) {  // the split decode: layers [0, cut) of the prefilled state go to the FRONT's slot
            auto st = fwd.export_state(r.seq.slot);
            st.tokens.assign(prompt.begin(), prompt.end());
            st.next_token = o.next_token;
            stage->import_state(r.seq.slot, st);
        }
        if (spec) spec->imported(r.seq.slot, job_embeds ? real_prompt(prompt, job_embeds, fwd.model().config.hidden_size) : prompt, plen, o.next_token,
                                 o.seed.streams, o.seed.rows, fwd.stream());
        if (job_embeds) {
            const auto rows = static_cast<std::uint64_t>(strix::session::count_embed_ids(prompt));
            const auto& il = image_log.at(r.seq.slot);
            std::fprintf(stderr, "vision: slot %u rows %llu spans %u frame_bytes %llu frame_ms %.3f prefill_s %.3f\n", r.seq.slot,
                         static_cast<unsigned long long>(rows), il.spans, static_cast<unsigned long long>(il.bytes), il.ms, o.prefill_seconds);
        }
        r.account.resumed(o.resume);
        const double total = std::chrono::duration<double>(Clock::now() - t0).count();
        std::fprintf(stderr, "prefill slot %u: %u tokens, resume %u (shared %u%s), %u pieces, %u inserted; token %u logits_fnv %016llx; %.3f s (state %.3f, "
                     "prefill %.3f [inserts %.3f], slot import %.3f, control + prompt %.3f)",
                     r.seq.slot, plen, o.resume, hit.shared, o.resume && hit.disk ? ", from disk" : "", o.pieces, o.inserted, o.next_token,
                     static_cast<unsigned long long>(o.logits), total, o.state_seconds, o.prefill_seconds, o.insert_seconds, o.handoff_seconds, total - o.seconds);
        if (prefill->disk_bytes() != 0U)
            std::fprintf(stderr, " disk read %.1f MB in %.3f s (%.2f GB/s)", static_cast<double>(prefill->disk_bytes()) / 1e6, prefill->disk_seconds(),
                         prefill->disk_seconds() > 0.0 ? static_cast<double>(prefill->disk_bytes()) / prefill->disk_seconds() / 1e9 : 0.0);
        if (disk_failed) std::fprintf(stderr, " DISK READ FAILED on a rank: path forgotten, ran as a miss");
        if (!o.route.empty()) std::fprintf(stderr, " route %s", o.route.c_str());
        if (prefill_log_enabled()) std::fprintf(stderr, " state_fnv %016llx", static_cast<unsigned long long>(o.state_fnv));
        if (o.group_n != 0U) std::fprintf(stderr, " group %u/%u contract %u class %#x", o.group_k, o.group_n, strix::ds41::kGroupContractVersion, o.group_class);
        std::fprintf(stderr, "\n");
        const std::lock_guard lock(state.mutex);
        ++state.prefills;
        state.prefill_tokens += plen;
        state.cached_tokens += o.resume;
        state.prefill_seconds += total;
        state.cache = prefill->cache_stats();
    };
    struct ActiveTask {  // interleave: the prefill running in units (one at a time: DevicePrefill holds one sequence)
        Running* r = nullptr;
        std::unique_ptr<SlotPrefill::Task> task;
        strix::deepseek41::PrefixLookup hit;
        bool disk_failed = false;
        Clock::time_point t0;
        std::uint32_t units = 0, steps_between = 0;
        double unit_max = 0.0, unit_sum = 0.0;
    };
    std::optional<ActiveTask> active;
    const auto finish_task = [&] {
        auto& at = *active;
        const auto o = at.task->finish();
        prefill->on_prefill(at.r->seq.slot, at.task->cache_prompt(), at.task->skip_history() || o.d1);
        last_round = Clock::now();
        prefill_done(*at.r, o, at.hit, at.disk_failed, at.t0);
        if (sched.log)
            std::fprintf(stderr, "sched: prefill slot %u done in %u units (max %.3f s, sum %.3f s; longest resumable step %.1f ms), %u decode steps between, %.3f s wall\n", at.r->seq.slot,
                         at.units, at.unit_max, at.unit_sum, at.task->step_max_ms(), at.steps_between, std::chrono::duration<double>(Clock::now() - at.t0).count());
        active.reset();
    };
    const auto device_prefill = [&](Running& r, bool as_task) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        const auto& prompt = r.seq.prompt;
        const auto t0 = Clock::now();
        const auto& embeds = request(r).job.embeds;  // null: a text prompt (everything image below is skipped)
        const bool image = embeds != nullptr;
        const bool sample = r.sampler != nullptr;
        // The default scheduler issues a task even when this tick will drain the whole piece.
        // No other request can be admitted between this lookup and its first run_unit below.
        const bool idle_whole = as_task && !image && running.size() == 1U &&
            prefill->aligned_prefix(static_cast<std::uint32_t>(prompt.size())) &&
            strix::deepseek41::sched::whole_idle_tick(sched, prompt.size());
        const auto image_key = image && prefill->has_cache() ? strix::vision::image_cache_key(prompt, embeds) : std::vector<std::uint32_t>{};
        const auto& cache_prompt = image_key.empty() ? prompt : image_key;
        auto hit = prefill->lookup(cache_prompt, sample, image || (as_task && !idle_whole));
        const bool plan_capture = prefill->has_cache();
        Control c;
        c.command = static_cast<std::uint32_t>(Command::prefill);
        c.resets = pending_resets;
        if (pool_ops.size() > std::size(c.op)) throw std::runtime_error("too many KV pool operations in one round");
        c.ops = static_cast<std::uint32_t>(pool_ops.size());
        std::copy(pool_ops.begin(), pool_ops.end(), c.op);
        pool_ops.clear();
        c.pslot = r.seq.slot;
        c.plen = static_cast<std::uint32_t>(prompt.size());
        c.presume = hit.resume;
        c.pshared = hit.shared;
        c.pkey = hit.key;
        // the stable and ephemeral prefixes in blocks (only the in-run RAM snapshots use them); rank 1 plans the same snapshot points
        const std::uint32_t stable = a.prefix_inrun ? std::min<std::uint32_t>(request(r).job.stable_prefix, static_cast<std::uint32_t>(prompt.size())) : 0U;
        const std::uint32_t stable_blocks = std::min<std::uint32_t>(stable / a.prefix_block, 0xFFFFFFU);
        const std::uint32_t ephemeral = a.prefix_inrun ? std::min<std::uint32_t>(request(r).job.ephemeral_prefix, static_cast<std::uint32_t>(prompt.size())) : 0U;
        const std::uint32_t ephemeral_blocks = std::min<std::uint32_t>(ephemeral / a.prefix_block, 0xFFFFFFU);
        c.cache_writes = r.writes.bit(0U);
        c.pflags = (plan_capture ? 1U : 0U) | (as_task ? kPrefillTask : 0U) | (image ? kPrefillEmbeds : 0U) |
                   (sample ? kPrefillSample : 0U) | (idle_whole ? kPrefillIdleWhole : 0U) | (stable_blocks << kPrefillHintShift);
        c.reserved_prefill[1] = ephemeral_blocks;
        c.snaps = pending_snaps;
        pending_snaps = 0;
        take_commits(c);
        (void)exchange(fwd, c);
        for (std::uint32_t s = 0; s < a.slots; ++s)
            if ((pending_resets >> s) & 1U) {
                fwd.reset(s);
                if (stage) stage->reset(s);
                prefill->on_reset(s);
            }
        pending_resets = 0;
        send_prompt(fwd, prompt, nullptr);
        if (image) {  // the rows of the prompt's spans (only those rank 1 does not hold), right after the prompt
            const auto tf = Clock::now();
            const auto frame = strix::pair::encode_embed_frame(*embeds, prompt, frame_ledger, &strix::dist::crc32c);
            transfer_frame(fwd, frame, nullptr);
            auto& il = image_log.at(r.seq.slot);
            std::set<std::uint32_t> handles;
            for (const auto id : prompt)
                if (strix::session::is_embed_id(id)) handles.insert(strix::session::embed_handle(id));
            il.bytes = frame.size();
            il.spans = static_cast<std::uint32_t>(handles.size());
            il.ms = std::chrono::duration<double, std::milli>(Clock::now() - tf).count();
        }
        dog.pause(true);
        bool disk_failed = false;
        const bool ok = prefill->prepare(cache_prompt, hit);
        if (prefill->has_cache()) {  // every cached prefill: the same entry on both ranks, or the same miss
            Control ack;
            ack.command = static_cast<std::uint32_t>(Command::prefill);
            ack.pflags = strix::deepseek41::prefix_lookup_vote(ok, true);
            const auto answer = exchange(fwd, ack);  // the peer may still be reading its files: the watchdog stays paused
            disk_failed = strix::deepseek41::prefix_lookup_verdict(ack.pflags, answer.pflags) == strix::deepseek41::PrefixLookupVerdict::forget;
            hit = prefill->settle(cache_prompt, hit, ack.pflags, answer.pflags);
        }
        const bool capture = prefill->has_cache() && hit.resume < prompt.size() && prompt.size() >= a.prefix_block;
        const auto insert = r.writes.capture(capture && prefill->admit(static_cast<std::uint32_t>(prompt.size()), plan_capture));
        if (as_task) {
            active.emplace();
            active->r = &r;
            active->task = prefill->begin(r.seq.slot, prompt, hit, insert, stable_blocks * a.prefix_block, embeds,
                                          sample, r.sampler.get(), idle_whole, image_key, ephemeral_blocks * a.prefix_block);
            active->hit = hit;
            active->disk_failed = disk_failed;
            active->t0 = t0;
            dog.pause(false);
            last_round = Clock::now();
            if (active->task->done()) finish_task();  // the whole prompt was cached (rank 1 finishes it too)
            return;
        }
        const auto o = prefill->run(r.seq.slot, prompt, hit, insert, stable_blocks * a.prefix_block, embeds, sample, r.sampler.get(), nullptr, image_key,
                                    ephemeral_blocks * a.prefix_block);
        prefill->on_prefill(r.seq.slot, cache_prompt, (image && image_key.empty()) || o.d1);
        dog.pause(false);
        last_round = Clock::now();
        prefill_done(r, o, hit, disk_failed, t0);
    };
    // PFFIX (a): several short waiting prompts = ONE group pass on both ranks (members chosen by serve::plan_prefill_group).
    // One control exchange announces the group (pslot = n), one message carries slot + length of each member, then each
    // prompt; rank 1 runs the same SlotPrefill::run_group. Members are cache misses by construction (the caller only
    // offers prompts shorter than one cache block), so no prepare / disk acknowledgement is needed. A throw propagates
    // exactly like a solo device_prefill failure (native_failed ends every running request).
    const auto device_prefill_group = [&](const std::vector<Running*>& members) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        const auto t0 = Clock::now();
        const auto n = static_cast<std::uint32_t>(members.size());
        const bool plan_capture = prefill->has_cache();
        Control c;
        c.command = static_cast<std::uint32_t>(Command::prefill_group);
        c.resets = pending_resets;
        if (pool_ops.size() > std::size(c.op)) throw std::runtime_error("too many KV pool operations in one round");
        c.ops = static_cast<std::uint32_t>(pool_ops.size());
        std::copy(pool_ops.begin(), pool_ops.end(), c.op);
        pool_ops.clear();
        c.pslot = n;
        c.pflags = plan_capture ? 1U : 0U;
        for (std::uint32_t m = 0; m < n; ++m) {
            c.cache_writes |= members[m]->writes.bit(m);
            if (members[m]->sampler) c.prefix_bytes |= std::uint64_t{1} << m;
        }
        c.snaps = pending_snaps;
        pending_snaps = 0;
        take_commits(c);
        (void)exchange(fwd, c);
        for (std::uint32_t s = 0; s < a.slots; ++s)
            if ((pending_resets >> s) & 1U) {
                fwd.reset(s);
                if (stage) stage->reset(s);
                prefill->on_reset(s);
            }
        pending_resets = 0;
        std::vector<std::uint32_t> info(std::size_t{n} * 2U);
        std::vector<SlotPrefill::GroupMember> gm(n);
        for (std::uint32_t m = 0; m < n; ++m) {
            info[std::size_t{m} * 2U] = members[m]->seq.slot;
            info[std::size_t{m} * 2U + 1U] = static_cast<std::uint32_t>(members[m]->seq.prompt.size());
            gm[m] = {members[m]->seq.slot, &members[m]->seq.prompt, members[m]->sampler != nullptr, members[m]->sampler.get()};
        }
        send_group_info(fwd, info, true);
        {  // the members' prompts back to back in one prompt transfer (rank 1 splits them by the lengths above)
            std::vector<std::uint32_t> joined;
            for (const auto* m : members) joined.insert(joined.end(), m->seq.prompt.begin(), m->seq.prompt.end());
            send_prompt(fwd, joined, nullptr);
        }
        dog.pause(true);
        std::vector<bool> insert_flags(n, false);
        std::vector<strix::deepseek41::PrefixLookup> hits(n);
        for (std::uint32_t m = 0; m < n; ++m) {
            hits[m] = prefill->lookup(members[m]->seq.prompt);  // a miss by construction; same call on rank 1
            if (hits[m].resume != 0U) throw std::runtime_error("prefill group: a member has a cache resume");
            const auto plen = static_cast<std::uint32_t>(members[m]->seq.prompt.size());
            const bool capture = prefill->has_cache() && plen >= a.prefix_block;
            insert_flags[m] = members[m]->writes.capture(capture && prefill->admit(plen, plan_capture)).publish;
        }
        const auto outs = prefill->run_group(gm, insert_flags);
        for (std::uint32_t m = 0; m < n; ++m) prefill->on_prefill(gm[m].slot, members[m]->seq.prompt);
        dog.pause(false);
        last_round = Clock::now();
        for (std::uint32_t m = 0; m < n; ++m) prefill_done(*members[m], outs[m], hits[m], false, t0);
    };
    // interleave: the active task's next unit on both ranks (budget_rows 0: up to its next default piece end)
    // A resumable task stopped inside a piece continues that piece, including while idle.
    const auto run_unit = [&](std::uint32_t budget_rows, bool decoding) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        auto& at = *active;
        // A voted D1 chain yields between pieces. A resumable native task cannot consume its state.
        if (at.task->d1_chain()) budget_rows = 0U;
        const std::uint32_t end = at.task->mid_piece() ? at.task->piece_end()
                                                       : strix::deepseek41::sched::next_unit_end(at.task->rows(), at.task->default_ends(), budget_rows, kMinRows);
        const bool others_waiting = std::any_of(running.begin(), running.end(), [&](const auto& r) { return r->device_prefill && r.get() != at.r; });
        const std::uint32_t budget = at.task->d1_chain() ? 0U : strix::deepseek41::sched::tick_budget(sched, decoding, others_waiting,
            [&](double ms) { return at.task->units_within(ms); });
        Control c;
        c.command = static_cast<std::uint32_t>(Command::prefill_unit);
        take_commits(c);  // rank 1 applies commits at every control block
        c.pend = end;
        c.pbudget = budget;
        c.snaps = pending_snaps;
        pending_snaps = 0;
        const auto t0 = Clock::now();
        const std::uint32_t from = at.task->rows();
        (void)exchange(fwd, c);
        dog.pause(true);
        const bool done = strix::deepseek41::sched::apply_unit(*at.task, end, budget, false) == strix::deepseek41::sched::UnitResult::complete;
        dog.pause(false);
        check_unit(fwd, 0U, {done, at.task->rows(), at.task->unit_position()});
        last_round = Clock::now();
        const double dt = std::chrono::duration<double>(last_round - t0).count();
        {
            const std::lock_guard lock(state.mutex);
            state.scheduler_max_unit_ms = std::max(state.scheduler_max_unit_ms, at.task->unit_max_ms());
        }
        ++at.units;
        at.unit_max = std::max(at.unit_max, dt);
        at.unit_sum += dt;
        if (sched.log) std::fprintf(stderr, "sched: unit slot %u rows %u..%u (%u) %.3f s\n", at.r->seq.slot, from, at.task->rows(), at.task->rows() - from, dt);
        if (done) finish_task();
    };
    const auto abort_task = [&] {
        Control c;
        c.command = static_cast<std::uint32_t>(Command::prefill_unit);
        take_commits(c);  // rank 1 applies commits at every control block
        c.pflags = kPrefillAbort;
        c.snaps = pending_snaps;
        pending_snaps = 0;
        (void)exchange(fwd, c);
        dog.progress();
        last_round = Clock::now();
        if (sched.log) std::fprintf(stderr, "sched: prefill task of slot %u aborted at row %u%s\n", active->r->seq.slot, active->task->rows(),
                                    active->task->mid_piece() ? " (cancelled at boundary)" : "");
        dog.pause(true);
        (void)strix::deepseek41::sched::apply_unit(*active->task, 0U, 0U, true);
        {
            const std::lock_guard lock(state.mutex);
            ++state.prefill_cancellations;
        }
        dog.pause(false);
        active.reset();
    };
    // a running request that waits for its device prefill continues a parked (imported) state instead
    const auto take_parked = [&](Running& r, std::size_t m) {
        if (active && active->r == &r) abort_task();
        const auto p = parked[m];
        parked.erase(parked.begin() + static_cast<std::ptrdiff_t>(m));
        sync_parked();
        pool_release(r.seq.slot);
        free_slots.push_back(r.seq.slot);
        r.seq.slot = p.slot;
        r.session_emitted = p.session_emitted;
        r.seq.position = p.position;
        r.seq.fed = p.position;
        r.device_prefill = false;
        r.account.continued(p.position);  // usage.prompt_tokens_details.cached_tokens reports them (none read again)
        if (r.seq.prompt.size() == p.position) r.seq.generated.assign(1U, p.next_token);
        if (run_on) run_window.restored(run_ns(Clock::now()), run_commit(r));
        std::fprintf(stderr, "import: request of %zu prompt tokens waiting for its prefill continues the state in slot %u (position %u)\n",
                     r.seq.prompt.size(), p.slot, p.position);
    };
    // one batch step of `seqs` on both ranks, then the new tokens published
    double step_ema = 0.0;  // seconds per step (recent), for the deferred admission's W
    Clock::time_point decode_gap_from = Clock::now();  // throughput policy: when the decoding requests last advanced
    bool due_yield_prefill = false;  // one-shot progress guarantee after an overdue decode preempted prefill
    // STRIX_DS41_SERVE_STEP_TRACE=1: one stderr line per decode step, device prefill and held step (ms since start)
    const bool step_trace = ::strix::levers::raw("STRIX_DS41_SERVE_STEP_TRACE") != nullptr && std::string(::strix::levers::raw("STRIX_DS41_SERVE_STEP_TRACE")) == "1";
    const auto trace_t0 = Clock::now();
    const auto trace_ms = [&](Clock::time_point t) { return std::chrono::duration<double, std::milli>(t - trace_t0).count(); };
    bool worked = false;  // a step or a prefill since the last quiesce (GPU-direct: a receive may be posted early)
    const bool comm_direct = comm != nullptr && comm->device_exchange() != nullptr;
    strix::deepseek41::serve_observe::StepDraftTally<BatchSequence> tally;  // drafts per request of a step
    std::array<serve::WindowPrice, BatchForward::extended_max_rows + 1U> prices{};
    const bool balanced = a.dspark_window == "balanced";
    // the next step's rows of `seqs` (DSpark windows or plain rows)
    const auto plan_seqs = [&](std::vector<BatchSequence*>& seqs) {
        strix::deepseek41::PlannedStep planned;
        if (spec) {  // a window never emits past max_tokens or the context
            // All planners select a subsequence of running, including parity groups.
            std::array<std::uint32_t, BatchForward::extended_max_rows> limits;
            if (seqs.size() > limits.size()) throw std::logic_error("too many DSpark lanes");
            auto remaining = std::span(limits).first(seqs.size());
            std::size_t next = 0;
            for (const auto& r : running) {
                if (next == seqs.size()) break;
                if (&r->seq != seqs[next]) continue;
                const auto max_tokens = request(*r).job.max_tokens;
                const std::uint64_t left = max_tokens > r->seq.generated.size() ? max_tokens - r->seq.generated.size() : 1U;
                const std::uint64_t room = a.context > r->seq.position + 1U ? a.context - r->seq.position - 1U : 1U;
                auto& limit = remaining[next++];
                limit = static_cast<std::uint32_t>(std::max<std::uint64_t>(1U, std::min(left, room)));
                // At saturation, price one extra row per participating lane.
                if (balanced && serve::balanced_width(seqs.size()))
                    limit = std::min(limit, 2U);  // one verified draft per lane
            }
            if (next != seqs.size()) throw std::logic_error("unordered DSpark step");
            // Only participating lanes consume verify rows.
            bool allow = a.dspark_max_inflight == 0U || seqs.size() <= a.dspark_max_inflight;
            if (balanced && allow && serve::balanced_width(seqs.size())) {
                const bool fresh = std::any_of(seqs.begin(), seqs.end(), [](const auto* q) { return q->generated.size() == 1U; });
                allow = prices[seqs.size()].admit(seqs.size(), fwd.row_limit(), fresh);
            }
            spec->allow_drafts(allow);
            planned = spec->plan(seqs, remaining);
        } else {
            planned = strix::deepseek41::plan_step(seqs, a.prompt_rows, fwd.row_limit());
        }
        return planned;
    };
    // pre (split decode, groups in flight): a plan made (and submitted to the FRONT) earlier, its DSpark state parked
    const auto batch_step = [&](std::vector<BatchSequence*>& seqs, const strix::deepseek41::PlannedStep* pre = nullptr,
                                const std::shared_ptr<strix::deepseek41::BatchSpeculator::ParkedPlan>& parked_plan = {}) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        worked = true;
        const bool armed = serve::observe_armed();  // one load per step for communication diagnostics
        const auto t_loop = Clock::now();
        prof.gaps.step_begin(t_loop);
        strix::deepseek41::PlannedStep planned;
        if (pre) {
            planned = *pre;
            if (spec) spec->resume(parked_plan);
        } else {
            planned = plan_seqs(seqs);
        }
        const auto& plan = planned;
        std::array<strix::TokenSampler*, 64> samplers{};
        for (const auto& r : running) samplers.at(r->seq.slot) = r->sampler.get();
        const auto sampled_rows = serve::sampling_row_mask(plan.rows, plan.emits, samplers);
        std::uint64_t sampled_slots = 0;
        for (std::size_t row = 0; row < plan.rows.size(); ++row) {
            const auto slot = plan.rows[row].slot;
            if (sampled_rows.test(row) && slot < std::numeric_limits<std::uint64_t>::digits)
                sampled_slots |= std::uint64_t{1} << slot;
        }
        const auto run_work = run_on ? serve::run_step_work(plan.owner, [&](std::uint32_t i) { return seqs[i]->reading_prompt(); })
                                    : serve::RunStepWork{};
        const auto t_planned = Clock::now();
        prof.plan += std::chrono::duration<double>(t_planned - t_loop).count();
        Control c;
        c.command = static_cast<std::uint32_t>(Command::step);
        c.rows = static_cast<std::uint32_t>(plan.rows.size());
        c.pend = spec ? spec->lookup_window_slots() : 0U;  // step: the slots whose window came from prompt lookup
        strix::deepseek41::serve_control::set_sampled_mask(c, serve::sampling_row_wire_mask64(sampled_rows));
        // On a step, plen tags a verified continuation. Prompt rows do not emit in pairs.
        for (std::size_t i = 1; i < plan.rows.size(); ++i)
            if (plan.owner[i] == plan.owner[i - 1] && plan.emits[i] && plan.emits[i - 1]) c.plen = 1U;
        c.resets = pending_resets;
        c.snaps = pending_snaps;
        pending_snaps = 0;
        for (const auto& row : plan.rows)  // decode never consumes virtual ids (image rows live in the prefill only)
            if (strix::session::is_embed_id(row.token)) throw std::logic_error("batch step: a virtual (image) id reached a step row");
        const auto first_rows = std::min<std::size_t>(plan.rows.size(), BatchForward::max_rows);
        std::copy_n(plan.rows.begin(), first_rows, c.row);
        if (plan.rows.size() > first_rows) std::copy(plan.rows.begin() + static_cast<std::ptrdiff_t>(first_rows), plan.rows.end(), c.extra_rows);
        if (pool_ops.size() > std::size(c.op)) throw std::runtime_error("too many KV pool operations in one round");
        c.ops = static_cast<std::uint32_t>(pool_ops.size());
        std::copy(pool_ops.begin(), pool_ops.end(), c.op);
        pool_ops.clear();
        take_commits(c);
        (void)exchange(fwd, c);
        for (std::uint32_t s = 0; s < a.slots; ++s)
            if ((pending_resets >> s) & 1U) {
                fwd.reset(s);
                if (stage) stage->reset(s);
                if (prefill) prefill->on_reset(s);
            }
        pending_resets = 0;
        const auto t0 = Clock::now();
        prof.control += std::chrono::duration<double>(t0 - t_planned).count();
        if (stage && !pre) stage->submit(plan.rows);
        const strix::exec::GraphRouteScope target_route(c.plen ? strix::exec::GraphRoute::speculative_target
                                                              : strix::exec::GraphRoute::plain);
        const auto& tokens = stage ? stage->step(plan.rows)
                                   : fwd.step(plan.rows, strix::deepseek41::serve_control::sampled_mask(c), samplers);
        if (a.decode_logits_fnv) {
            std::vector<float> logits(fwd.model().config.vocab_size);
            for (std::uint32_t row = 0; row < tokens.size(); ++row) {
                fwd.read_target_logits(row, {}, logits);
                std::fprintf(stderr, "decode row %u token %u logits_fnv %016llx\n", row, tokens[row],
                             static_cast<unsigned long long>(fnv_floats(logits)));
            }
        }
        step_tokens.add(tokens);
        step_profile.add(fwd.last_stats());
        dog.progress();
        last_round = Clock::now();
        hetero_step_seconds = std::chrono::duration<double>(last_round - t0).count();
        prof.count(plan.rows.size(), running.size(), spec && (a.dspark_max_inflight == 0U || seqs.size() <= a.dspark_max_inflight));
        std::uint32_t decode = 0;
        for (std::size_t r = 0; r < plan.rows.size(); ++r) decode += seqs[plan.owner[r]]->reading_prompt() ? 0U : 1U;
        std::vector<BatchRow> kept_rows;
        std::vector<std::uint32_t> kept_tokens;
        std::size_t emitted_count = seqs.size();
        if (spec) {  // verify the windows, commit, advance the sequences; the rows the commits dropped leave the history
            tally.begin(seqs, plan.owner);
            const auto commits = spec->finish(seqs, tokens);
            // Usage belongs to the request even when dashboard sampling is off.
            // Prompt lookup has separate counters in the speculator.
            for (std::size_t i = 0; i < seqs.size(); ++i) {
                const auto d = tally.after(i, *seqs[i]);
                const auto slot = seqs[i]->slot;
                const auto neural = spec->neural_proposals(slot, d.proposed);
                emitted_count += d.accepted;
                if (!neural) continue;
                for (auto& r : running) {
                    if (&r->seq != seqs[i]) continue;
                    r->proposed += neural;
                    r->accepted += std::min(neural, d.accepted);
                    break;
                }
            }
            std::array<std::uint32_t, 64> kept{}, seen{};
            kept.fill(0xFFFFFFFFU);
            for (const auto& [slot, k] : commits) {
                kept.at(slot) = k;
                pending_commits.push_back(slot << 16U | k);
                if (stage) stage->commit(slot, k);  // the FRONT drops the window's rejected rows with the slot's next step
            }
            kept_rows.reserve(plan.rows.size());
            kept_tokens.reserve(tokens.size());
            for (std::size_t r = 0; r < plan.rows.size(); ++r) {
                const auto slot = plan.rows[r].slot;
                if (seen.at(slot)++ >= kept[slot]) continue;
                kept_rows.push_back(plan.rows[r]);
                kept_tokens.push_back(tokens[r]);
                if (sampled_rows.test(r)) {
                    const bool drafted = r + 1U < plan.rows.size() && plan.rows[r + 1U].slot == slot;
                    samplers[slot]->count(strix::TokenDecision{tokens[r], drafted, drafted && plan.rows[r + 1U].token == tokens[r]});
                }
            }
        }
        if (prefill) {  // session snapshots: slots now at a block boundary, taken before any of them finishes
            // A snapshot's pending token can seed a subsequent greedy request.
            std::uint32_t writable = 0;
            for (const auto& r : running) writable |= static_cast<std::uint32_t>(r->writes.bit(r->seq.slot));
            const auto boundaries = spec ? prefill->on_step(kept_rows, kept_tokens) : prefill->on_step(plan.rows, tokens);
            const auto cand = serve::CacheWrites::boundaries(boundaries, writable, static_cast<std::uint32_t>(sampled_slots));
            if (cand != 0U) {
                Control snap;
                snap.command = static_cast<std::uint32_t>(Command::heartbeat);
                snap.snaps = cand;
                take_commits(snap);
                (void)exchange(fwd, snap);
                prefill->snapshot(cand);  // both ranks admit before either exports
                dog.progress();
            }
        }
        if (!spec) {
            strix::deepseek41::apply_step(seqs, plan, tokens);
            for (std::size_t row = 0; row < plan.rows.size(); ++row)
                if (sampled_rows.test(row))
                    samplers[plan.rows[row].slot]->count(strix::TokenDecision{tokens[row]});
        }
        prof.step += std::chrono::duration<double>(last_round - t0).count();
        prof.finish += std::chrono::duration<double>(Clock::now() - last_round).count();
        prof.last_end = Clock::now();
        prof.gaps.step_end(prof.last_end);
        if (balanced && serve::balanced_width(seqs.size()) && decode == plan.rows.size() && !pre)
            prices.at(seqs.size()).observe(decode > seqs.size(), std::chrono::duration<double>(prof.last_end - t_loop).count(), emitted_count);
        if (run_on) {  // the step interval is the forward; planning, control and the commit work are host control
            std::uint64_t emitted = 0;
            for (const auto* seq : seqs)
                for (auto& r : running)
                    if (&r->seq == seq) { emitted += run_commit(*r); break; }
            run_window.planned_step(run_ns(t0), run_ns(last_round), run_work, emitted);
            run_window.host_control(run_ns(t0) - run_ns(t_loop) + run_ns(prof.last_end) - run_ns(last_round));
        }
        if (++prof.steps % 100U == 0U) prof.print(spec.get());
        const double dt = std::chrono::duration<double>(last_round - t0).count();
        step_ema = step_ema == 0.0 ? dt : 0.8 * step_ema + 0.2 * dt;  // the deferred admission's W
        if (step_trace) {
            std::size_t generated = 0;
            for (const auto* q : seqs) generated += q->generated.size();
            std::fprintf(stderr, "steptrace step t %.1f running %zu seqs %zu rows %zu decode %u plan_ms %.2f step_ms %.2f end %.1f gen %zu\n",
                         trace_ms(t_loop), running.size(), seqs.size(), plan.rows.size(), decode,
                         std::chrono::duration<double, std::milli>(t_planned - t_loop).count(), dt * 1e3, trace_ms(Clock::now()), generated);
        }
        // a status or metrics read asked for fresh copies (one relaxed load per step otherwise); the pool's free list
        // changes on this thread only, so its scan runs here, before the lock
        const bool wanted = state.stats_wanted.load(std::memory_order_relaxed);
        std::uint64_t pool_free = 0;
        if (wanted) {
            state.stats_wanted.store(false, std::memory_order_relaxed);
            if (a.pool != 0U) pool_free = fwd.pool_free_positions();
        }
        {
            const std::lock_guard lock(state.mutex);
            ++state.steps;
            state.rows += plan.rows.size();
            state.decode_rows += decode;
            state.prompt_rows += plan.rows.size() - decode;
            state.step_seconds += dt;
            if (comm && (armed || wanted)) state.comm = comm->stats();  // unarmed: one branch; the copy only when a read asked for it
            if (wanted) state.pool_free = pool_free;
            if (spec) {
                state.spec = spec->stats();
                state.spec_published = true;
            }
        }
        publish();
    };
    // split decode, --hetero-groups 2: the plans in flight (submitted to the FRONT, in step order)
    struct HeteroGroup {
        std::uint32_t parity = 0;
        std::vector<std::uint32_t> slots;  // the group's requests at plan time, in `running` order
        strix::deepseek41::PlannedStep plan;
        std::shared_ptr<strix::deepseek41::BatchSpeculator::ParkedPlan> parked;
    };
    std::deque<HeteroGroup> in_flight;
    const auto group_seqs = [&](std::uint32_t parity) {  // the decoding requests of a group (slot parity), `running` order
        std::vector<BatchSequence*> v;
        for (auto& r : running)
            if (!r->device_prefill && r->seq.slot % 2U == parity) v.push_back(&r->seq);
        return v;
    };
    const auto plan_group = [&](std::uint32_t parity) {  // plan, submit to the FRONT, park
        auto seqs = group_seqs(parity);
        if (seqs.empty()) return;
        HeteroGroup g;
        g.parity = parity;
        for (const auto* q : seqs) g.slots.push_back(q->slot);
        g.plan = plan_seqs(seqs);
        stage->submit(g.plan.rows);
        if (spec) g.parked = spec->park();
        in_flight.push_back(std::move(g));
    };
    const auto step_group = [&](bool replan) {  // the oldest plan in flight; then (replan) the group's next plan
        auto g = std::move(in_flight.front());
        in_flight.pop_front();
        std::vector<BatchSequence*> seqs;
        for (const auto slot : g.slots)
            for (auto& r : running)
                if (r->seq.slot == slot && !r->device_prefill) seqs.push_back(&r->seq);
        if (seqs.size() != g.slots.size()) throw std::logic_error("split decode: a request of a plan in flight left before its step");
        batch_step(seqs, &g.plan, g.parked);
        if (replan) plan_group(g.parity);
    };
    const auto hetero_flush = [&] {  // every plan in flight runs (before anything changes the slots or the requests)
        while (!in_flight.empty()) step_group(false);
    };
    const bool hetero_pipeline = stage != nullptr && a.hetero_groups == 2U;
    const auto decode_step = [&](std::vector<BatchSequence*>& seqs) {  // one step of the decoding requests
        if (!hetero_pipeline) {
            batch_step(seqs);
            return;
        }
        // every group with decoding requests has its plan in flight (a group alone: its plan only). A group that gets its
        // first decoding request while the other one is in flight (its prefill ended meanwhile) is planned here, behind
        // the plans in flight: measured C2, it waited for the other request to finish (TTFT p50 2.7 s).
        for (const std::uint32_t parity : {0U, 1U})
            if (std::none_of(in_flight.begin(), in_flight.end(), [&](const HeteroGroup& g) { return g.parity == parity; })) plan_group(parity);
        if (in_flight.empty()) return;
        step_group(true);
    };
    // deferred admission (STRIX_DS41_SERVE_SCHED=defer): taken jobs waiting to be admitted, and the ones admitted again
    struct Deferred {
        serve::PendingSession job;
        Clock::time_point taken;
    };
    std::deque<Deferred> deferred, admit_ready;
    const auto device_path = [&](const std::vector<std::uint32_t>& prompt, bool image = false) {
        // an image prompt always takes the device prefill (--prefill-min does not apply: its rows exist only there)
        return prefill != nullptr && prompt.size() >= (image ? kMinRows : std::max(a.prefill_min, kMinRows));
    };
    const auto decide = [&](const std::vector<std::uint32_t>& prompt, double waited) {
        std::uint32_t decoding = 0;
        std::vector<std::uint64_t> remaining;
        for (const auto& r : running)
            if (!r->device_prefill) {
                ++decoding;
                const auto g = r->seq.generated.size();
                remaining.push_back(request(*r).job.max_tokens > g ? request(*r).job.max_tokens - g : 0U);
            }
        const double W = strix::deepseek41::sched::wait_estimate(remaining, step_ema > 0.0 ? step_ema : 0.06);
        const auto d = strix::deepseek41::sched::admit(sched, prompt.size(), decoding, waited, W, state.draining.load());
        using strix::deepseek41::sched::Admit;
        if (sched.log && (d == Admit::defer ? waited == 0.0 : (d != Admit::idle || waited > 0.0)))
            std::fprintf(stderr, "sched: %s request of %zu tokens after %.3f s: %u decoding, cost N x T_dev %.2f s vs W %.2f s\n",
                         strix::deepseek41::sched::admit_name(d), prompt.size(), waited, decoding,
                         decoding * strix::deepseek41::sched::tdev_seconds(sched, prompt.size()), W);
        return d;
    };
    std::uint64_t session_hits = 0, session_misses = 0, session_refusals = 0;
    std::string failure;
    enum class ControlPhase { before_admission, admission };
    ControlPhase control_phase = ControlPhase::before_admission;
    bool imported_first = false;
    native_failed = [&] {
        try { throw; }
        catch (const std::exception& e) { failure = e.what(); }
        catch (...) { failure = "engine failure"; }
        if (comm) comm->transport().abort_pair({0U, strix::pair::FailureReason::worker}, "DeepSeek pair worker failed");
        state.failed.store(true);
        api.set_state("failed");
        while (!running.empty()) finish(running.size() - 1U, "length", "engine failure: " + failure);
    };
    native_turn = [&](serve::SessionRuntime&) {
        if (control_phase == ControlPhase::before_admission) {
            if (sessions) {
                std::deque<std::shared_ptr<SessionJob>> jobs;
                {
                    const std::lock_guard lock(session_jobs.mutex);
                    jobs.swap(session_jobs.jobs);
                }
                for (auto &j : jobs) {
                    auto out = serve::Json::object();
                    const auto refused_before = sessions->stats().refused;
                    int status = 200;
                    try {
                        const auto op = j->message.find("op")->as_string();
                        if (op == "list") {
                            std::map<std::string, serve::Json> rows;
                            for (const auto &id : sessions->list()) {
                                if (std::any_of(running.begin(), running.end(), [&](const auto& r) { return request(*r).job.session_id == id; })) continue;
                                const auto info = sessions->inspect(id);
                                const auto &c = info.checkpoint;
                                auto row = serve::Json::object();
                                row.set("id", serve::Json(id));
                                row.set("position", serve::Json(c.frontier.consumed));
                                row.set("consumed", serve::Json(c.frontier.consumed));
                                row.set("pending", c.frontier.pending_valid ? serve::Json(static_cast<std::uint64_t>(c.frontier.pending)) : serve::Json());
                                row.set("bytes", serve::Json(info.bytes));
                                row.set("emitted", serve::Json(c.frontier.emitted));
                                row.set("state", serve::Json(info.ram ? "parked" : "disk"));
                                row.set("durability", serve::Json(info.disk ? "disk" : "ram"));
                                auto engine = serve::Json::object(); engine.set("generation", serve::Json(c.generation));
                                row.set("engine", std::move(engine)); rows.insert_or_assign(id, std::move(row));
                            }
                            for (const auto& p : parked)
                                serve::session_inventory_live(rows, p.session_id, p.position, p.next_token, p.session_emitted, false);
                            for (const auto& r : running) {
                                const auto position = active && active->r == r.get() ? active->task->rows() : r->seq.position;
                                std::optional<std::uint32_t> pending;  // not a conditional: gcc 14 -O3 reports the empty arm as maybe-uninitialized
                                if (!r->seq.generated.empty()) pending = r->seq.generated.back();
                                serve::session_inventory_live(rows, request(*r).job.session_id, position, pending,
                                    r->session_emitted + r->seq.generated.size(), true);
                            }
                            auto ids = serve::Json::array();
                            for (auto& [id, row] : rows) ids.push(std::move(row));
                            out.set("sessions", std::move(ids));
                        } else if (op != "stats") {
                            const auto id = j->message.find("id")->as_string();
                            if (std::any_of(running.begin(), running.end(), [&](const auto &r) { return request(*r).job.session_id == id; }))
                                throw std::runtime_error("session has an active turn");
                            const auto names = sessions->list();
                            if (std::find(names.begin(), names.end(), id) == names.end())
                                throw std::runtime_error("session_not_found");
                            const bool restore = op == "resume";
                            auto command = j->message;
                            if (restore) {
                                // Explicit resume admits a validated host checkpoint. Device import
                                // waits for the next named request, so parked sessions hold no
                                // extra device-resident copy outside the RAM budget.
                                command.set("op", serve::Json(sessions->inspect(id).ram ? "ram_checkpoint" : "host_restore"));
                            } else if (op != "delete" && !sessions->inspect(id).ram) {
                                auto load = serve::Json::object(); load.set("id", serve::Json(id));
                                load.set("op", serve::Json("host_restore")); session_call(load, 0);
                            }
                            session_call(command, 0);
                            if (restore) {
                                const auto info = sessions->inspect(id);
                                auto engine = serve::Json::object();
                                engine.set("position", serve::Json(info.checkpoint.frontier.consumed));
                                engine.set("generation", serve::Json(info.checkpoint.generation));
                                out.set("engine", std::move(engine));
                            }
                            if (op == "park" || op == "delete") {
                                for (auto it = parked.begin(); it != parked.end();) {
                                    if (it->session_id == id) {
                                        pool_release(it->slot);
                                        free_slots.push_back(it->slot);
                                        it = parked.erase(it);
                                    } else
                                        ++it;
                                }
                                sync_parked();
                            }
                            out.set("id", serve::Json(id));
                            out.set(op == "delete" ? "deleted" : "parked", serve::Json(true));
                        }
                        if (op == "stats") {
                            const auto st = sessions->stats();
                            out.set("ram_bytes", serve::Json(st.bytes));
                            out.set("ram_budget", serve::Json(a.session_ram_bytes));
                            out.set("parked", serve::Json(st.entries));
                            out.set("disk_bytes", serve::Json(sessions->disk_bytes()));
                            out.set("hits", serve::Json(session_hits)); out.set("misses", serve::Json(session_misses));
                            out.set("refusals", serve::Json(session_refusals + st.refused));
                        }
                    } catch (const std::exception &e) {
                        if (sessions->stats().refused == refused_before) ++session_refusals;
                        const auto error = serve::session_failure(e.what());
                        status = error.status; out = serve::session_error(error.code, e.what());
                    }
                    j->done.set_value({status, out.dump()});
                }
            }
            {  // imported states, between steps
                std::deque<std::shared_ptr<ImportJob>> jobs;
                {
                    const std::lock_guard lock(imports.mutex);
                    jobs.swap(imports.jobs);
                }
                if (hetero_pipeline && !jobs.empty()) hetero_flush();
                for (auto& j : jobs) {
                    try {
                        import_one(*j);
                    } catch (...) {
                        ImportResult res;
                        res.status = 500;
                        res.error = "the import failed on the engine";
                        j->done.set_value(res);
                        throw;
                    }
                }
            }
            const bool stopping = stop_requested().load();
            if (hetero_pipeline && (stopping || state.draining.load())) hetero_flush();
            if (stopping && !state.draining.load()) config.on_drain();
            if (state.draining.load())  // deferred jobs end with the drain (as the ones waiting for pool room)
                for (auto* d : {&deferred, &admit_ready})
                    for (; !d->empty(); d->pop_front()) {
                        serve::GenerationStats st;
                        st.prompt_tokens = runtime.inspect(d->front().job).job.prompt.size();
                        st.finish = "cancelled";
                        runtime.refuse_pending(d->front().job, st, "draining");
                    }
            if (stopping && running.empty()) { native_drained = true; return; }  // SIGINT/SIGTERM: drained
            if (sched.mode == strix::deepseek41::sched::Mode::defer)  // deferred jobs: cancelled, continuing a parked state, or admitted now
                for (auto it = deferred.begin(); it != deferred.end();) {
                    const auto& job = runtime.inspect(it->job).job;
                    if (runtime.pending_cancelled(it->job)) {
                        serve::GenerationStats st;
                        st.prompt_tokens = job.prompt.size();
                        st.finish = "cancelled";
                        runtime.refuse_pending(it->job, st, {});
                        it = deferred.erase(it);
                        continue;
                    }
                    const bool imported = !job.embeds && !parked.empty() && match_parked(job.prompt, job.max_tokens, job.session_id, job.sampling.temperature > 0.0 || job.sampling.history) >= 0;
                    if (imported && sched.log) std::fprintf(stderr, "sched: deferred request of %zu tokens continues an imported state\n", job.prompt.size());
                    if (imported || decide(job.prompt, std::chrono::duration<double>(Clock::now() - it->taken).count()) !=
                                        strix::deepseek41::sched::Admit::defer) {
                        admit_ready.push_back(std::move(*it));
                        it = deferred.erase(it);
                    } else {
                        ++it;
                    }
                }
            // admission between steps: oldest queued jobs into free slots
            imported_first = false;
            control_phase = ControlPhase::admission;
        }
        if (control_phase == ControlPhase::admission) {
            // One candidate per owner turn; yielding performs no native work.
            // The cursor resumes this SAME admission sweep before decode/admin.
            const auto admit_one = [&]() -> bool {
                std::optional<serve::PendingSession> job;
                bool from_queue = false;
                Clock::time_point taken = Clock::now();
                if (!pool_waiting.empty()) {
                    job = std::move(pool_waiting.front());
                    pool_waiting.pop_front();
                } else if (!admit_ready.empty()) {
                    job = std::move(admit_ready.front().job);
                    taken = admit_ready.front().taken;
                    admit_ready.pop_front();
                } else {
                    if (runtime.reserve_fifo(false, sched.short_first)) job = runtime.hold_reservation();
                    from_queue = true;
                }
                if (!job) return false;
                if (hetero_pipeline) hetero_flush();  // the new request may take a slot: the plans in flight first
                if (from_queue) taken = Clock::now();
                auto r = std::make_unique<Running>(runtime.inspect(*job).job.cache_retention);
                r->pending = *job;
                r->start = taken;
                const auto& pending_job = request(*r).job;
                const auto& prompt = pending_job.prompt;
                const bool sample = pending_job.sampling.temperature > 0.0 || pending_job.sampling.history;
                const auto promote = [&] {
                    r->sampler = serve::make_job_sampler(pending_job.sampling, a.sampler_options);
                    r->owner = runtime.promote(r->pending).state;
                    r->pending = {};
                };
                if (prompt.empty() || prompt.size() + 1U >= a.context) {
                    serve::GenerationStats st;
                    st.prompt_tokens = prompt.size();
                    st.finish = "context";
                    runtime.refuse_pending(r->pending, st, "prompt is empty or fills the context");
                    return true;
                }
                const bool image = request(*r).job.embeds != nullptr;  // the prompt holds virtual ids (--vision)
                if (image) {
                    const char* why = !device_path(prompt, true) ? "an image prompt needs the device prefill path (--prefill-path device) and at least 9 prompt tokens"
                                      : stage != nullptr ? "image input is not available with the hetero (split decode) path" : nullptr;
                    if (why != nullptr) {
                        serve::GenerationStats st;
                        st.prompt_tokens = prompt.size();
                        st.finish = "cancelled";
                        st.error_status = 400;
                        st.error_code = "image_unsupported";
                        runtime.refuse_pending(r->pending, st, why);
                        return true;
                    }
                }
                const auto session_key = image && !pending_job.session_id.empty()
                    ? strix::vision::image_cache_key(prompt, pending_job.embeds) : std::vector<std::uint32_t>{};
                const auto& transcript = session_key.empty() ? prompt : session_key;
                if (!request(*r).job.session_id.empty()) {
                    const auto &id = request(*r).job.session_id;
                    if (std::any_of(running.begin(), running.end(), [&](const auto &run) { return request(*run).job.session_id == id; })) {
                        serve::GenerationStats st; st.finish = "cancelled";
                        st.error_status = 409; st.error_code = "session_incompatible";
                        runtime.refuse_pending(r->pending, st, "session has an active turn"); return true;
                    }
                    if (match_parked(transcript, request(*r).job.max_tokens, id) < 0) {
                        // A changed transcript is a normal miss. Release stale staged slots.
                        for (auto it = parked.begin(); it != parked.end();) {
                            if (it->session_id == id) { pool_release(it->slot); free_slots.push_back(it->slot); it = parked.erase(it); }
                            else ++it;
                        }
                        sync_parked();
                        bool reserved = false;
                        std::uint32_t slot = 0;
                        try {
                            const auto info = sessions->inspect(id);
                            auto command = serve::Json::object(); command.set("id", serve::Json(id));
                            command.set("op", serve::Json(info.ram ? "lookup" : "lookup_disk"));
                            const auto c = session_call(command, 0, r->writes);
                            if (strix::deepseek41::session_prompt_extends(*c, transcript) && !free_slots.empty() &&
                                !strix::session::count_embed_ids(std::span(prompt).subspan(c->attention.position))) {
                                slot = free_slots.back();
                                if (a.pool && !pool_reserve(slot, a.context)) throw std::runtime_error("session_budget");
                                reserved = true;
                                if (a.pool) pool_ops.push_back(kPoolReserve << 30U | slot << 24U | a.context);
                                command.set("op", serve::Json(info.ram ? "resume" : "restore"));
                                const auto restored = session_call(command, slot, r->writes);
                                free_slots.pop_back(); pending_resets &= ~(1U << slot);
                                if (prefill) prefill->on_prefill(slot, restored->attention.tokens);
                                Parked p; p.slot = slot; p.position = restored->attention.position;
                                p.next_token = restored->attention.next_token; p.tokens = restored->attention.tokens;
                                p.session_id = id; p.session_emitted = restored->frontier.emitted;
                                parked.push_back(std::move(p)); reserved = false;
                                sync_parked();
                            }
                        } catch (const std::exception &) {
                            if (reserved) pool_release(slot);
                            // Explicit resume reports validation errors; chat lookup falls back to prefill.
                        }
                    }
                    if (match_parked(transcript, request(*r).job.max_tokens, id) >= 0) ++session_hits;
                    else ++session_misses;
                }
                if (const auto m = parked.empty() || (image && session_key.empty()) ? -1 : match_parked(transcript, pending_job.max_tokens, pending_job.session_id, sample);
                    m >= 0) {  // continues an imported state
                    promote();
                    const auto p = parked[static_cast<std::size_t>(m)];
                    parked.erase(parked.begin() + m);
                    sync_parked();
                    r->seq.slot = p.slot;
                    r->session_emitted = p.session_emitted;
                    r->seq.prompt = prompt;
                    r->seq.position = p.position;
                    r->seq.fed = p.position;
                    r->account.continued(p.position);  // usage.prompt_tokens_details.cached_tokens reports them
                    if (prompt.size() == p.position) {
                        r->seq.generated.assign(1U, p.next_token);
                        imported_first = true;
                    }
                    std::fprintf(stderr, "import: request of %zu prompt tokens continues the state in slot %u (position %u)\n", prompt.size(), p.slot,
                                 p.position);
                    if (!request(*r).job.session_id.empty()) runtime.notify_admitted(r->owner);
                    running.push_back(std::move(r));
                    if (run_on) {
                        const auto now = run_ns(Clock::now());
                        run_window.request(now);
                        run_window.restored(now, run_commit(*running.back()));
                    }
                    worked = true;
                    const std::lock_guard lock(state.mutex);
                    state.busy = static_cast<std::uint32_t>(running.size());
                    ++state.admitted;
                    return true;
                }
                if (sched.mode == strix::deepseek41::sched::Mode::defer && from_queue && device_path(prompt, image) &&
                    decide(prompt, 0.0) == strix::deepseek41::sched::Admit::defer) {  // its prefill would stall the decoding requests: wait
                    deferred.push_back({r->pending, taken});
                    return true;
                }
                if (free_slots.empty()) unpark_oldest();  // a parked state gives its slot to a request that needs one
                if (a.pool != 0U) {  // room for the prompt and every token it may generate, or wait (FIFO)
                    const auto want = static_cast<std::uint32_t>(strix::serve::reservation_positions(pool_rule(a.context), prompt.size(), request(*r).job.max_tokens));
                    if (!pool_reserve(free_slots.back(), want)) {
                        if (want > a.pool) {  // never fits
                            serve::GenerationStats st;
                            st.prompt_tokens = prompt.size();
                            st.finish = "context";
                            runtime.refuse_pending(r->pending, st, "prompt + max_tokens exceed the KV pool");
                            return true;
                        }
                        pool_waiting.push_front(r->pending);
                        return false;
                    }
                    pool_ops.push_back(kPoolReserve << 30U | free_slots.back() << 24U | want);
                }
                promote();
                r->seq.slot = free_slots.back();
                free_slots.pop_back();
                r->seq.prompt = prompt;
                r->device_prefill = device_path(prompt, image);
                if (spec && !r->device_prefill) spec->start(r->seq.slot, prompt);  // device prefill: imported() after it
                pending_resets |= 1U << r->seq.slot;
                if (!request(*r).job.session_id.empty()) runtime.notify_admitted(r->owner);
                running.push_back(std::move(r));
                if (run_on) run_window.request(run_ns(Clock::now()));
                worked = true;
                const std::lock_guard lock(state.mutex);
                state.busy = static_cast<std::uint32_t>(running.size());
                ++state.admitted;
                return true;
            };
            if (!state.draining.load() && (!free_slots.empty() || !parked.empty()) && admit_one()) return;
            control_phase = ControlPhase::before_admission;
        }
            if (state.draining.load())  // taken jobs still waiting for pool room end with the drain
                for (; !pool_waiting.empty(); pool_waiting.pop_front()) {
                    serve::GenerationStats st;
                    st.prompt_tokens = runtime.inspect(pool_waiting.front()).job.prompt.size();
                    st.finish = "cancelled";
                    runtime.refuse_pending(pool_waiting.front(), st, "draining");
                }
            if (imported_first) publish();  // the first token of a request that continues an imported state is known
            // cancelled requests leave before the step
            if (hetero_pipeline && !in_flight.empty())
                for (const auto& r : running)
                    if (runtime.ticket_cancelled(r->owner)) {
                        hetero_flush();
                        break;
                    }
            for (std::size_t i = running.size(); i-- > 0U;)
                if (runtime.ticket_cancelled(running[i]->owner)) {
                    if (active && active->r == running[i].get()) abort_task();
                    finish(i, "cancelled", {});
                }
            if (sched.mode == strix::deepseek41::sched::Mode::interleave && prefill) {
                // a request waiting for its prefill whose state was imported meanwhile (e.g. prefilled on another device)
                bool swapped = false;
                if (!parked.empty())
                    for (auto& r : running)
                        if (r->device_prefill && !request(*r).job.embeds)
                            if (const auto m = match_parked(r->seq.prompt, request(*r).job.max_tokens, request(*r).job.session_id, r->sampler != nullptr); m >= 0) {
                                take_parked(*r, static_cast<std::size_t>(m));
                                swapped = true;
                            }
                if (swapped) publish();
                // the decode gap starts when requests are ready to step, not while nothing decodes
                if (std::none_of(running.begin(), running.end(), [](const auto& r) { return !r->device_prefill; })) decode_gap_from = Clock::now();
                // due-first (serve::DecodeDeadline, STRIX_SERVE_DUE_FIRST_MS): decode_gap_from survives a terminal unit,
                // a cancellation and every admission, so an overdue decode step runs before the next prefill start (task
                // begin, direct short prefill or group) and before an admit-first hold; that step restarts the clock.
                // A one-shot yield prevents prefill starvation when due_ms is shorter than inter-tick overhead.
                bool decode_due = false;
                if (sched.due_first.enabled()) {
                    const bool yield_now = std::exchange(due_yield_prefill, false);
                    if (!yield_now) {
                        const auto decoding_now = static_cast<std::size_t>(std::count_if(running.begin(), running.end(), [](const auto& r) { return !r->device_prefill; }));
                        decode_due = sched.due_first.due(decoding_now, std::chrono::duration<double, std::milli>(Clock::now() - decode_gap_from).count());
                        if (decode_due && step_trace) std::fprintf(stderr, "steptrace due t %.1f seqs %zu\n", trace_ms(Clock::now()), decoding_now);
                    }
                }
                bool prefilled_now = false;
                if (!active && !decode_due) {
                    std::vector<Running*> waiting;
                    for (auto& r : running)
                        if (r->device_prefill) waiting.push_back(r.get());
                    std::stable_sort(waiting.begin(), waiting.end(), [&](const auto* a0, const auto* b0) {
                        return request(*a0).submitted < request(*b0).submitted;
                    });
                    if (!waiting.empty()) {
                        // A short-first pick in the middle discards all older candidates.
                        // Preserve FIFO for an idle burst eligible for a shared pass.
                        const bool idle_group = waiting.size() == running.size() && waiting.size() > 1U &&
                            group_policy.groups() && group_capacity.members >= 2U &&
                            waiting.front()->seq.prompt.size() < group_policy.short_rows;
                        const auto pick = serve::select_waiting(waiting, sched.short_first && !idle_group,
                            [](const auto* r) { return r->seq.prompt.size(); },
                            [](auto* r) -> std::uint32_t& { return r->prefill_overtakes; });
                        auto& r = *waiting[pick];
                        const auto t_pf = (run_on || step_trace) ? Clock::now() : Clock::time_point{};
                        // Long groups are indivisible. Once a decoder is live,
                        // leave long arrivals on the resumable task path.
                        const auto group_limit = idle_group ? group_policy.short_rows : sched.min_rows;
                        std::vector<Running*> group;
                        if (group_policy.groups() && group_capacity.members >= 2U && r.seq.prompt.size() < group_limit) {
                            std::vector<serve::GroupCandidate> cands;
                            // The selected head may have overtaken older requests. Only later
                            // arrivals may accompany it; retain indices in the original queue.
                            for (std::size_t i = pick; i < waiting.size(); ++i) {
                                const auto* q = waiting[i];
                                if (q->seq.prompt.empty() || q->seq.prompt.size() >= group_limit || runtime.ticket_cancelled(q->owner)) continue;
                                if (prefill->has_cache() && q->seq.prompt.size() >= a.prefix_block) continue;
                                const auto rows = static_cast<std::uint32_t>(q->seq.prompt.size());
                                // DAYAUDIT 3: the group message carries no EmbedFrame and GroupMember no embeddings
                                const bool image = request(*q).job.embeds != nullptr;
                                static bool group_image_noted = false;  // the image decline is printed once (one serving loop per process)
                                if (image && !std::exchange(group_image_noted, true))
                                    serve::report_prefill_group_refusal(serve::kGroupImageDecline);
                                cands.push_back({i, rows, i, prefill->route_class(rows), image});
                            }
                            const bool decoding = std::any_of(running.begin(), running.end(), [](const auto& q) { return !q->device_prefill; });
                            const double gap_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode_gap_from).count();
                            const double budget = decoding ? sched.admit_first.max_decode_gap_ms - gap_ms : std::numeric_limits<double>::infinity();
                            if (cands.size() >= 2U && cands.front().id == pick) {
                                std::vector<std::uint64_t> ids;
                                if (const char* why = serve::plan_prefill_group(cands, group_policy,
                                        serve::PrefillGroupCost{sched.tdev_a * 1e3, sched.tdev_b * 1e3}, budget,
                                        group_capacity, ids)) serve::report_prefill_group_refusal(why);
                                serve::limit_prefill_overtakes(ids, waiting,
                                    [](auto* q) -> std::uint32_t& { return q->prefill_overtakes; });
                                if (ids.size() >= 2U)
                                    for (const auto id : ids) group.push_back(waiting.at(static_cast<std::size_t>(id)));
                            }
                        }
                        if (group.size() >= 2U) device_prefill_group(group);
                        else device_prefill(r, r.seq.prompt.size() >= sched.min_rows);
                        if (run_on) {  // a group pass is ONE prompt unit carrying every member's prompt and first token
                            std::uint64_t unit_tokens = 0, unit_emitted = 0;
                            if (group.size() >= 2U)
                                for (auto* q : group) {
                                    unit_tokens += q->seq.prompt.size();
                                    unit_emitted += run_commit(*q);
                                }
                            else {
                                unit_tokens = r.seq.prompt.size();
                                unit_emitted = run_commit(r);
                            }
                            run_window.admission(run_ns(t_pf), run_ns(Clock::now()), active ? 0U : unit_tokens, unit_emitted);
                        }
                        if (step_trace && group.size() >= 2U)
                            std::fprintf(stderr, "steptrace prefill_group t %.1f members %zu end %.1f\n", trace_ms(t_pf), group.size(), trace_ms(Clock::now()));
                        if (step_trace)
                            std::fprintf(stderr, "steptrace prefill t %.1f slot %u tokens %zu end %.1f task %d\n", trace_ms(t_pf), r.seq.slot,
                                         r.seq.prompt.size(), trace_ms(Clock::now()), active ? 1 : 0);
                        prefilled_now = true;
                        if (!active) publish();
                    }
                }
                // one decode step of the requests that decode (or read their prompt in rows), then one unit of the prefill
                std::vector<BatchSequence*> seqs;
                for (auto& r : running)
                    if (!r->device_prefill) seqs.push_back(&r->seq);
                // admit-first (serve::AdmitFirst, selected by the live concurrency): prompts that wait for their prefill go
                // before the next decode step, on the same prefill path and units, so the tokens are the same. A request
                // still in the queue after a prefill counts once: the loop admits it before the others step.
                const std::size_t queued = sched.admit_first.select == serve::AdmitFirst::Select::never ? 0U : static_cast<std::size_t>(queue.snapshot().queued);
                const auto waiting_prefill = static_cast<std::size_t>(std::count_if(running.begin(), running.end(), [](const auto& r) { return r->device_prefill; }));
                const double gap_now_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode_gap_from).count();
                const bool decode_due_hold = decode_due || sched.due_first.due(seqs.size(), gap_now_ms);
                const bool hold = !decode_due_hold && sched.admit_first.prompt_before_decode(running.size() + queued, waiting_prefill + (prefilled_now && queued != 0U ? 1U : 0U),
                    seqs.size(), gap_now_ms);
                if (hold) {
                    if (run_on) run_window.hold();
                    if (step_trace) std::fprintf(stderr, "steptrace hold t %.1f seqs %zu waiting %zu queued %zu\n", trace_ms(Clock::now()), seqs.size(), waiting_prefill, queued);
                } else if (!seqs.empty()) {
                    decode_step(seqs);
                    decode_gap_from = Clock::now();
                    if (decode_due && !active && waiting_prefill != 0U) due_yield_prefill = true;
                    if (active) ++active->steps_between;
                }
                if (active) {
                    // phase B (resumable): the default pieces, a few units per tick; else pieces of unit_rows rows
                    Running* const unit_of = active->r;
                    const auto t_unit = run_on ? Clock::now() : Clock::time_point{};
                    run_unit(strix::deepseek41::sched::row_budget(sched, seqs.empty()), !seqs.empty());
                    if (run_on)  // a piece of a resumable prefill; the last piece carries the prompt and its first token
                        run_window.admission(run_ns(t_unit), run_ns(Clock::now()), active ? 0U : unit_of->seq.prompt.size(), run_commit(*unit_of));
                    if (!active) publish();  // its first token
                    return;
                }
                if (!running.empty()) return;
            } else {
                // device prefills of the admitted prompts, then their first tokens
                bool prefilled = false;
                for (auto& r : running)
                    if (r->device_prefill) {
                        const auto t_pf = run_on ? Clock::now() : Clock::time_point{};
                        device_prefill(*r, false);
                        if (run_on) run_window.admission(run_ns(t_pf), run_ns(Clock::now()), r->seq.prompt.size(), run_commit(*r));
                        prefilled = true;
                    }
                if (prefilled) {
                    publish();
                    return;  // admit again, then step the requests that are decoding
                }
            }
            if (running.empty()) {
                if (worked && comm_direct) {  // going idle: both ranks consume an early-posted GPU receive (driver DMA deadline)
                    Control q;
                    q.command = static_cast<std::uint32_t>(Command::quiesce);
                    q.snaps = pending_snaps;
                    pending_snaps = 0;
                    take_commits(q);
                    (void)exchange(fwd, q);
                    fwd.quiesce();
                    dog.progress();
                    last_round = Clock::now();
                    worked = false;
                }
                if (std::chrono::duration<double>(Clock::now() - last_round).count() > 1.0) {  // keep rank 1 (and the link) alive
                    Control hb;
                    hb.command = static_cast<std::uint32_t>(Command::heartbeat);
                    hb.snaps = pending_snaps;
                    pending_snaps = 0;
                    take_commits(hb);
                    (void)exchange(fwd, hb);
                    dog.progress();
                    last_round = Clock::now();
                }
                // Idle: a submit wakes the loop at once (was a 2 ms poll); the cap bounds how late the drain flag and
                // other-thread state are seen, and the heartbeat deadline keeps its 1 s cadence. Work that is queued
                // but not admitted (draining) keeps the 2 ms poll so the loop never spins.
                if (queue.has_queued_work()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                else (void)queue.wait_work_until(std::min(last_round + std::chrono::seconds(1), Clock::now() + std::chrono::milliseconds(20)));
                return;
            }
            std::vector<BatchSequence*> seqs;
            for (auto& r : running) seqs.push_back(&r->seq);
            decode_step(seqs);
    };
    try {
        native_run();
    } catch (...) {
        if (!native_serving) throw;  // bind / READY failures propagate as they always did
        try {
            throw;
        } catch (const std::exception& e) {
            failure = e.what();
        } catch (...) {
            failure = "engine failure";
        }
    }
    if (!failure.empty()) {
        if (comm) comm->transport().abort_pair({0U, strix::pair::FailureReason::worker}, "DeepSeek pair worker failed");
        state.failed.store(true);
        api.set_state("failed");
        while (!running.empty()) finish(running.size() - 1U, "length", "engine failure: " + failure);
    } else {
        if (prof.steps != 0U) prof.print(spec.get());
        Control bye;
        bye.command = static_cast<std::uint32_t>(Command::shutdown);
        take_commits(bye);
        try {
            (void)exchange(fwd, bye);
        } catch (const std::exception& e) {
            failure = std::string("shutdown of rank 1: ") + e.what();
        }
    }
    native_stop_http();
    queue.shutdown();
    if (!failure.empty()) poisoned(0U, failure);
}

// --prefill-rows auto (the pair default): the largest piece of 32768 / 16384 / 8192 / 4096 rows (at most the context) that both
// ranks admit after the batch forward's weights (sched::auto_prefill_rows: the piece's scratch, the prefill's own weights
// from the tensor inventory, the drafter's peak on a drafting rank and a margin, against min(device free, MemAvailable)),
// else 2048 when that fits; both ranks take the smaller choice, and when either rank fits no piece both refuse before
// READY with the numbers (an explicit --prefill-rows N skips the check). Emulation (both ranks in one process, one device) keeps 2048. OFF: an
// explicit --prefill-rows N. Pair, context 49152, fresh prompts: 16384 vs 2048 rows, 8,399 tokens 14.57 -> 10.34 s,
// 32,499 tokens 60.8 -> 39.1 s, the same logits and tokens.
serve::PrefillAdmission auto_prefill_rows(const Args& a, BatchForward& fwd, strix::dist::Communicator* comm, std::uint32_t rank) {
    namespace sc = strix::deepseek41::sched;
    std::uint32_t rows = std::max<std::uint32_t>(32U, std::min(sc::kAutoPrefillFallback, a.context / 8U * 8U));
    sc::AutoPrefillRoom room;
    std::uint32_t requested = 0;
    if (a.transport != "emulate") {
        room.device_free = fwd.device_memory().first;
        room.mem_available = mem_available_mb() << 20U;
        auto o = slot_prefill_options(a, fwd, comm, rank);
        o.max_rows = std::min(sc::kAutoPrefillRows[0], a.context);
        room.row_split = o.world == 2U && o.row_split;  // world 1 holds every row's residual streams
        // + the group pass's member states (0 unless STRIX_SERVE_PREFILL_GROUP groups): allocated at construction like
        // the own weights, outside prefill_piece_bytes (one-sequence buffers only)
        room.own_weights = strix::deepseek41::DevicePrefill::owned_weight_bytes(a.model, o, &room.hybrid_scratch) + strix::deepseek41::DevicePrefill::group_state_bytes(o);
        if (a.vision_peak) room.own_weights += a.vision_peak(rank, a.context);
        // the drafter is already loaded (its host copy freed): device free and MemAvailable include it, no reservation
        room.wide_pieces = sc::auto_wide_pieces([](const char* k) {
            const char* v = strix::envcfg::lookup_unrecorded(k);
            return v ? std::string(v) : std::string();
        });
        // the tier's whole-prompt band (FAST / TURBO: D1 up to 32,768 rows; TURBO R256 up to 8,192) asks for that capacity first
        requested = strix::deepseek41::pair_defaults::whole_prompt_capacity(
            strix::deepseek41::pair_defaults::whole_prompt_band(strix::deepseek41::pair_defaults::profile_resolution()), a.context);
        if (room.wide_pieces && requested > sc::kAutoPrefillRows[0]) {
            o.max_rows = requested / 8U * 8U;
            room.whole_row_savings = strix::deepseek41::DevicePrefill::whole_prompt_row_savings(o);
            if (room.whole_row_savings)
                std::fprintf(stderr, "rank %u: W4A4 whole-prompt rows=%u base_scratch=%llu split_row_savings=%llu\n",
                             rank, o.max_rows, static_cast<unsigned long long>(sc::prefill_piece_bytes(o.max_rows, a.context, room.row_split)),
                             static_cast<unsigned long long>(room.whole_row_savings));
        }
        rows = sc::auto_prefill_rows(a.context, room, requested);
    }
    const serve::PrefillRowVote mine{rows, room.mem_available};
    serve::PrefillRowVote peer{};
    fwd.exchange_host(std::as_bytes(std::span{&mine, 1}), std::as_writable_bytes(std::span{&peer, 1}));
    const auto admission = serve::PrefillAdmission::paired(rank, mine, peer, requested, sc::kAutoPrefillRows[0]);
    const auto agreed = static_cast<std::uint32_t>(admission.admitted);
    const double g = 1073741824.0;
    std::fprintf(stderr, "rank %u: --prefill-rows auto -> %u (this rank %u: device free %.1f, MemAvailable %.1f GiB; reserved own weights %.2f, "
                 "drafter %.1f, margin %.1f GiB)%s\n", rank, agreed, rows, static_cast<double>(room.device_free) / g,
                 static_cast<double>(room.mem_available) / g, static_cast<double>(room.own_weights) / g, static_cast<double>(room.drafter) / g,
                 static_cast<double>(room.margin) / g, a.transport == "emulate" ? " [emulate: fixed]" : "");
    if (agreed == 0U)  // both ranks see the same min: both refuse here, before the drafter loads and before READY
        throw std::runtime_error("--prefill-rows auto: no prefill piece fits on " + std::string(rows == 0U ? "this rank" : "the peer rank") +
                                 " (even " + std::to_string(std::max<std::uint32_t>(32U, std::min(sc::kAutoPrefillFallback, a.context / 8U * 8U))) +
                                 " rows need more than min(device free, MemAvailable) less the reserved weights, drafter and margin above);"
                                 " free memory, lower --context, or pass an explicit --prefill-rows N");
    return admission;
}

#include "deepseek41_deploy.inc"

// Device-side DSpark binding. The shared cohort buys and verifies the rows;
// this object only maintains the drafter's own context from target taps.
namespace cohort_dspark = strix::ds41::dspark;

// The drafter holds contexts and kept-row staging only for the slots this rank owns (ds41_cohort_dspark.hpp): a rank
// of a two-drafter pair allocates half of them, addressed by the slot's rank-local index.
struct CohortDspark {
    using Owned = strix::deepseek41::serve::OwnedDraftSlots;
    CohortDspark(BatchForward& fwd, const cohort_dspark::Weights& weights, const Owned& owned, const std::string& vocabulary,
                 cohort_dspark::DeviceDrafter::Options opts = {}, strix::dist::Communicator* comm = nullptr,
                 std::uint32_t rank = 0U, std::uint32_t world = 1U)
        : device(weights, opts), taps(device, owned.count(), tap_width(fwd), fwd.stream()), contexts(device, taps, owned, vocabulary) {
        device.set_sequences(owned.count());
        if (world == 2U) {
            if (comm == nullptr) throw std::logic_error("cohort DSpark EP: missing communicator");
            device.set_rank(rank, 2U, [comm, ep_seq = std::uint32_t{0}](void* stream, const void* local, void* remote, std::size_t bytes) mutable {
                comm->exchange(static_cast<hipStream_t>(stream), local, remote, bytes,
                               strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::half_sum), 0x4453U, ep_seq++});
                comm->transport().note_peer_response();
            });
        }
    }

    static std::size_t tap_width(const BatchForward& fwd) {
        const auto& c = fwd.model().config;
        return std::size_t{c.hc_mult} * c.hidden_size;
    }
    cohort_dspark::DeviceDrafter device;
    cohort_dspark::DeviceTapStaging taps;
    strix::deepseek41::serve::CohortDraftContexts<cohort_dspark::DeviceDrafter, cohort_dspark::DeviceTapStaging> contexts;
};

// --serve-route cohort: the shared serving path. The engine operations of the DeepSeek cohort decoder
// (src/deepseek41/serve/ds41_cohort.hpp) over this rank's batch forward and device prefill; every call is collective on
// the pair (rank 0's ReplicatedCohort sends each call before making it, rank 1's follow_cohort makes the same call).
struct CohortEngineOps {
    CohortEngineOps(BatchForward& forward, SlotPrefill& prefill, Watchdog& watchdog, const Args& a,
                    CohortDspark* local_drafter, std::uint32_t rank_id, std::uint32_t ranks)
        : fwd(forward), device(prefill), dog(watchdog), context(a.context),
          room(forward, a.pool, pool_rule(a.context)), pool_bytes(a.pool ? forward.pool_bytes() : 0U), hist(a.slots),
          d1_prefix(a.slots), d1_nonreusable(a.slots),
          logits(forward, forward.model().config.vocab_size, a.slots), sample_batch(forward, logits, rank_id == 0U),
          drafter(local_drafter), rank(rank_id), draft_ranks(ranks) {
        step_rows.reserve(fwd.row_limit());
        refresh_pool();
    }

    BatchForward& fwd;
    SlotPrefill& device;
    std::unique_ptr<SlotPrefill::Task> task;  // prefill_begin: the open stepped prompt task
    std::vector<std::uint32_t> task_prompt;
    std::uint32_t task_slot = 0;
    Watchdog& dog;
    std::uint32_t context = 0;
    // KV room per request follows the allocator: any pool (requested, or the wide cohort's automatic one) reserves
    // prompt + max_tokens + 1 positions per request, whatever the slot count is against the step's row limit.
    serve::CohortSlotRoom<BatchForward> room;
    const std::uint64_t pool_bytes;
    std::atomic<std::uint64_t> pool_free_bytes{0};
    std::vector<std::vector<std::uint32_t>> hist;  // the ids each slot's state holds, positions [0, position)
    std::vector<bool> d1_prefix;       // only the paired ordinary D1 route may re-enter D1 on a continuation
    std::vector<bool> d1_nonreusable;  // bounded replay / W4A4: slot state cannot be published to the prefix cache
    std::vector<BatchRow> step_rows;
    const bool trace_steps = strix::env_flag_default_off("STRIX_SERVE_STEP_TRACE");
    StepProfile profile{};  // the native route's per-row-count step profile (printed at stop)
    // time between consecutive steps: busy gaps split into DSpark drafting, prompt prefill and the host residual (the
    // shared scheduler's own cost per step); idle gaps (no slot reserved, or 1 s and longer) kept apart
    strix::serve::StepGapLedger gaps;
    std::vector<bool> active;  // slots reserved and not yet released
    std::size_t active_n = 0;
    serve::FinalLogitRows<BatchForward> logits;
    // the round's sampled rows and a sampled window in one forward call each (CohortDecoderConfig::sample_batch)
    strix::deepseek41::serve::CohortSampleBatch<BatchForward, serve::FinalLogitRows<BatchForward>> sample_batch;
    CohortDspark* drafter = nullptr;  // this rank's slots only
    std::uint32_t rank = 0;
    std::uint32_t draft_ranks = 0;
    std::atomic<std::uint64_t> draft_calls{0}, draft_batches{0}, draft_exchanges{0};
    std::atomic<double> draft_seconds{0.0}, draft_exchange_seconds{0.0};

    [[nodiscard]] bool owns_draft(std::uint32_t slot) const { return drafter && drafter->contexts.owns(slot); }
    void seed(std::uint32_t slot, const strix::deepseek41::DevicePrefill::DraftSeed& seed_rows) {
        if (owns_draft(slot)) drafter->contexts.seed(slot, hist.at(slot), seed_rows, fwd.stream());
    }
    void keep_rows(std::uint32_t slot, std::uint32_t first, std::uint32_t count, std::uint32_t) {
        if (owns_draft(slot)) drafter->contexts.keep(slot, fwd.captured_streams(), first, count, fwd.stream());
    }
    static bool grouped_preparation() {
        static const bool group_prep = strix::envcfg::flag("STRIX_DS41_DSPARK_GROUP_PREP", false, strix::EnvFlagMatch::exact);
        return group_prep;
    }
    std::uint64_t single_grouped = 0;
    cohort_dspark::Draft draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t position,
                               std::uint32_t depth) {
        if (!owns_draft(slot) || hist.at(slot).size() != position)
            throw std::logic_error("cohort DSpark: draft without local committed target rows");
        const auto start = Clock::now();
        // A lone live slot still has only one copy of its draft rings. Keep
        // the owner protocol and settle tap and vocabulary uploads together.
        const bool grouped = active_n == 1U && grouped_preparation();
        auto out = drafter->contexts.draft(slot, hist[slot], anchor, depth, grouped);
        if (grouped) ++single_grouped;
        const auto end = Clock::now();
        gaps.add(strix::serve::StepGapLedger::Work::draft, start, end);
        draft_seconds.fetch_add(std::chrono::duration<double>(end - start).count(), std::memory_order_relaxed);
        draft_calls.fetch_add(1U, std::memory_order_relaxed);
        draft_batches.fetch_add(1U, std::memory_order_relaxed);
        return out;
    }
    std::vector<cohort_dspark::Draft> draft_batch(std::span<const strix::spec::pair_round::SlotDraft> lanes) {
        static const bool enabled = strix::envcfg::flag("STRIX_DS41_DSPARK_BATCH_REPLY", true, strix::EnvFlagMatch::exact);
        std::vector<cohort_dspark::Draft> out;
        if (!enabled || lanes.size() < 2U) {
            out.reserve(lanes.size());
            for (const auto& lane : lanes) out.push_back(draft(lane.slot, lane.anchor, lane.position, lane.room));
            return out;
        }
        for (const auto& lane : lanes) {
            if (!owns_draft(lane.slot) || hist.at(lane.slot).size() != lane.position)
                throw std::logic_error("cohort DSpark: draft without local committed target rows");
        }
        const auto start = Clock::now();
        std::vector<cohort_dspark::DeviceDrafter::DraftRequest> requests;
        requests.reserve(lanes.size());
        // STRIX_DS41_DSPARK_GROUP_PREP=1: the lanes' kept rows and new ids reach their contexts as one device group
        // (one dependency on the target stream, one host wait) instead of the waits of prepare_draft per lane.
        const bool group_prep = grouped_preparation();
        if (group_prep) {
            std::vector<strix::deepseek41::serve::DraftLaneView> views;
            views.reserve(lanes.size());
            for (const auto& lane : lanes) views.push_back({lane.slot, hist[lane.slot], lane.anchor});
            std::vector<std::uint32_t> at(lanes.size());
            drafter->contexts.prepare_drafts(views, at);
            for (std::size_t i = 0; i < lanes.size(); ++i) requests.push_back({at[i], lanes[i].anchor, lanes[i].room});
        } else {
            for (const auto& lane : lanes)  // the drafter addresses the slot's rank-local context
                requests.push_back({drafter->contexts.prepare_draft(lane.slot, hist[lane.slot], lane.anchor), lane.anchor, lane.room});
        }
        out = drafter->device.draft_batch(requests);
        const auto end = Clock::now();
        gaps.add(strix::serve::StepGapLedger::Work::draft, start, end);
        draft_seconds.fetch_add(std::chrono::duration<double>(end - start).count(), std::memory_order_relaxed);
        draft_calls.fetch_add(lanes.size(), std::memory_order_relaxed);
        draft_batches.fetch_add(1U, std::memory_order_relaxed);
        return out;
    }
    void exchange_drafts(std::span<const std::byte> out, std::span<std::byte> in) {
        const auto start = Clock::now();
        fwd.exchange_host(out, in);
        draft_exchange_seconds.fetch_add(std::chrono::duration<double>(Clock::now() - start).count(),
                                         std::memory_order_relaxed);
        draft_exchanges.fetch_add(1U, std::memory_order_relaxed);
    }
    std::uint32_t sample(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        return logits.sample(row, position, rank == 0U ? &sampler : nullptr);
    }
    std::uint32_t sample_window_row(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t position) {
        return fwd.sample_decode_token(row, position, rank == 0U ? &sampler : nullptr);
    }
    void sample_rows(std::span<serve::CohortSample> rows) { sample_batch.rows(rows); }
    void sample_window_rows(std::uint32_t first, strix::TokenSampler& sampler, std::uint64_t position, std::span<std::uint32_t> picks) {
        sample_batch.window(first, sampler, position, picks);
    }

    void refresh_pool() {
        if (pool_bytes) pool_free_bytes.store(fwd.pool_free_bytes(), std::memory_order_relaxed);
    }
    void bind_slot(std::uint32_t slot, std::span<const std::uint32_t> traits) {
        if (traits.size() != 1U) throw std::invalid_argument("cohort route: invalid KV reservation");
        room.bind(slot, traits.front());
        refresh_pool();
    }
    void reserve(std::uint32_t slot) {
        room.reserve(slot);
        refresh_pool();
        hist.at(slot).clear();
        d1_prefix.at(slot) = false;
        d1_nonreusable.at(slot) = false;
        if (active.size() <= slot) active.resize(static_cast<std::size_t>(slot) + 1U, false);
        if (!active[slot]) active[slot] = true, ++active_n;
    }
    void release(std::uint32_t slot) {
        room.release(slot);
        refresh_pool();
        hist.at(slot).clear();
        d1_prefix.at(slot) = false;
        d1_nonreusable.at(slot) = false;
        if (slot < active.size() && active[slot]) {
            active[slot] = false;
            if (--active_n == 0U) gaps.mark_idle();
        }
    }
    void with_decode_overlap(serve::DecodeOverlap& overlap, const serve::DecodeOverlap::Forward& forward) {
        overlap.bind_stream(fwd.stream(), forward);
    }
    std::span<const std::uint32_t> step(std::span<const strix::deepseek41::serve::CohortRow> r) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        step_rows.clear();
        logits.step(r);
        for (const auto& row : r) {
            step_rows.push_back(BatchRow{row.slot, row.token});
            hist.at(row.slot).push_back(row.token);
        }
        gaps.step_begin(Clock::now());
        const auto& t = fwd.step(step_rows);
        gaps.step_end(Clock::now());
        profile.add(fwd.last_stats());
        dog.progress();
        return t;
    }
    void commit(std::uint32_t slot, std::uint32_t kept) {
        fwd.commit(slot, kept);
        hist.at(slot).resize(fwd.position(slot));
    }
    [[nodiscard]] std::uint32_t route_class(std::uint64_t rows) const {
        return device.route_class(static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, context)));
    }
    // Grouped whole prompts into fresh reserved slots: ONE DevicePrefill::run_group pass (the private lead's group).
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        const auto start = Clock::now();
        std::vector<SlotPrefill::GroupMember> members(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& history = hist.at(slots[i]);
            history.assign(prompts[i].begin(), prompts[i].end());
            members[i].slot = slots[i];
            members[i].prompt = &history;
        }
        const auto outs = device.run_group(members, std::vector<bool>(slots.size(), false), logits.prompts(slots.size()));
        for (std::size_t i = 0; i < slots.size(); ++i) {
            firsts[i] = outs.at(i).next_token;
            seed(slots[i], outs[i].seed);
        }
        gaps.add(strix::serve::StepGapLedger::Work::prefill, start, Clock::now());
        dog.progress();
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        auto& h = hist.at(slot);
        if (h.size() != at) throw std::logic_error("cohort route: prefill out of step with the slot");
        const auto start = Clock::now();
        struct Timed {  // the prefill's time inside the open gap (a lead segment's step closes and reopens it)
            strix::serve::StepGapLedger& g;
            Clock::time_point from;
            ~Timed() { g.add(strix::serve::StepGapLedger::Work::prefill, from, Clock::now()); }
        } timed{gaps, start};
        if (at == 0U) {  // a fresh prompt: the device prefill in its default pieces (no prefix cache on this route)
            const std::vector<std::uint32_t> prompt(tokens.begin(), tokens.end());
            const auto out = device.run(slot, prompt, strix::deepseek41::PrefixLookup{}, {}, 0U, {}, false, nullptr,
                                        &logits.prompt());
            h = prompt;
            d1_prefix.at(slot) = out.reusable_d1;
            d1_nonreusable.at(slot) = out.d1 && !out.reusable_d1;
            const auto before_seed = trace_steps ? Clock::now() : start;
            seed(slot, out.seed);
            if (trace_steps) {
                const auto end = Clock::now();
                std::fprintf(stderr, "cohort fresh rank=%u slot=%u rows=%zu prefill_host_ms=%.3f seed_host_ms=%.3f\n",
                             rank, slot, tokens.size(), std::chrono::duration<double, std::milli>(before_seed - start).count(),
                             std::chrono::duration<double, std::milli>(end - before_seed).count());
            }
            dog.progress();
            return out.next_token;
        }
        // after a restored state: step rows up to the next window boundary (the device prefill continues a state only
        // there), then the device prefill continues the slot's state with the rest
        constexpr std::uint32_t window = BatchForward::max_rows;
        std::uint32_t next = 0;
        strix::deepseek41::DevicePrefill::DraftSeed tail;
        std::size_t used = 0;
        const auto lead = static_cast<std::size_t>((window - at % window) % window);
        if (lead != 0U) {
            used = std::min(lead, tokens.size());
            std::vector<strix::deepseek41::serve::CohortRow> seg;
            for (std::size_t i = 0; i < used; ++i) seg.push_back({slot, tokens[i]});
            const auto t = step(seg);
            next = t.back();
            logits.select_last_prompt_row();
            if (owns_draft(slot) && used == tokens.size())
                tail = {fwd.captured_streams(), static_cast<std::uint32_t>(used), static_cast<std::uint32_t>(at)};
        }
        if (used < tokens.size()) {
            const auto rest = tokens.subspan(used);
            const auto out = device.continue_slot(slot, h, rest, logits.prompt(), d1_prefix.at(slot),
                                                  [this] { dog.progress(); });
            d1_prefix.at(slot) = out.reusable_d1;
            d1_nonreusable.at(slot) = out.d1 && !out.reusable_d1;
            if (!out.route.empty())
                std::fprintf(stderr, "cohort prefill slot %u: resume %u, route %s\n", slot, out.resume, out.route.c_str());
            next = out.next_token;
            tail = out.seed;
            h.insert(h.end(), rest.begin(), rest.end());
            dog.progress();
        }
        seed(slot, tail);
        return next;
    }
    // Stepped prompts (bounded pieces beside decoding lanes, strix/serve/stepped_prompt.hpp): the whole prompt's device
    // prefill task (the default piece plan, route pin and look-ahead of the whole prompt, as prefill() runs it) is run
    // piece by piece as the decoder's pieces arrive; between two calls the batch forward decodes the other slots. The
    // last piece's finish imports the state into the slot, so the slot, the seed and the first id are prefill()'s.
    void prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> prompt) {
        if (task) throw std::logic_error("cohort route: one stepped prefill task at a time");
        if (!hist.at(slot).empty()) throw std::logic_error("cohort route: a stepped prompt starts in a fresh slot");
        task_prompt.assign(prompt.begin(), prompt.end());
        task = device.begin(slot, task_prompt, strix::deepseek41::PrefixLookup{}, {});
        task_slot = slot;
    }
    bool prefill_advance(std::uint32_t slot, std::uint64_t rows, std::uint32_t& next) {
        strix::device::LinuxDpmBoostGuard::Lease boost(decode_power());
        if (!task || task_slot != slot) throw std::logic_error("cohort route: no stepped prefill task on the slot");
        while (!task->done() && task->rows() < rows) {
            (void)task->step(strix::deepseek41::sched::next_unit_end(task->rows(), task->default_ends(), 0U, kMinRows), 0U);
            dog.progress();
        }
        if (!task->done()) return false;
        const auto out = task->finish(&logits.prompt());
        task.reset();
        hist.at(slot) = task_prompt;
        d1_prefix.at(slot) = out.reusable_d1;
        d1_nonreusable.at(slot) = out.d1 && !out.reusable_d1;
        seed(slot, out.seed);
        dog.progress();
        next = out.next_token;
        return true;
    }
    void prefill_cancel(std::uint32_t slot) {
        if (task && task_slot == slot) task.reset();
    }
    // The cohort checkpoint stays in the rank's KV owner. Keep its origin beside
    // canonical attention bytes, independent of the native prefix cache's block keys.
    struct Checkpoint {
        strix::deepseek41::AttentionState state;
        bool d1;
    };
    strix::session::RankState capture(std::uint32_t slot) {
        if (d1_nonreusable.at(slot)) return {};  // P1-7: never publish bounded-replay / W4A4 slot states
        auto st = fwd.export_state(slot);
        st.tokens = hist.at(slot);
        const std::uint64_t bytes = st.bytes() + st.tokens.size() * 4U;
        return {std::make_shared<const Checkpoint>(std::move(st), d1_prefix.at(slot)), bytes + sizeof(bool)};
    }
    bool restore(std::uint32_t slot, const strix::session::RankState& state, std::uint64_t rows) {
        const auto& saved = *static_cast<const Checkpoint*>(state.owner.get());
        const auto& st = saved.state;
        if (st.position != rows || st.tokens.size() != rows || fwd.capacity(slot) <= st.position) return false;
        fwd.import_state(slot, st);
        hist.at(slot) = st.tokens;
        d1_prefix.at(slot) = saved.d1;
        d1_nonreusable.at(slot) = false;
        return true;
    }
    bool fork_slot(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
        if (src == dst || d1_nonreusable.at(src)) return false;
        if (fwd.position(src) != rows || hist.at(src).size() != rows || fwd.capacity(dst) <= rows) return false;
        fwd.copy_slot(src, dst);
        hist.at(dst) = hist.at(src);
        d1_prefix.at(dst) = d1_prefix.at(src);
        d1_nonreusable.at(dst) = false;
        return true;
    }
};

void serve_cohort(Args a, BatchForward& fwd, strix::dist::Communicator& comm, Watchdog& dog, const PrefillFactory& make_prefill,
                  std::uint32_t rank, const serve::ServiceFactory::ServeScoped* scoped = nullptr,
                  std::optional<serve::CohortReplicaOwner> owner = std::nullopt) {
    namespace dsv = strix::deepseek41::serve;
    if (!a.device_prefill || !a.vision.empty() || !a.hetero_listen.empty() || a.import_frames_port != 0U ||
        !a.rtx_prefill_url.empty() || a.session_explicit)
        throw std::invalid_argument("--serve-route cohort serves text requests on the device prefill path: no --vision, "
                                    "--hetero-listen, --import-frames, --rtx-prefill or session options on this route");
    const auto draft_ranks = a.cohort_lane_spec ? a.dspark_ranks : 0U;
    const auto route = serve::decode_route_name(a.decode_route);
    if (draft_ranks != 0U) dog.pause(true);
    const bool ep_dspark = cohort_dspark_ep(a);
    std::unique_ptr<CohortDspark> drafter;
    if (const auto contexts = dspark_context_slots(a, rank); contexts != 0U) {  // a rank that owns no slot loads none
        const std::uint16_t* shared_embd = fwd.token_embd_device();
        auto dopts = dspark_options(a, rank);
        dopts.shared_token_embd = shared_embd;
        // EP2 cohort: both ranks own every slot and make the same collective calls with the same histories, so an
        // explicit STRIX_DS41_DSPARK_SHORTLIST=1 may keep the shortlist domain on the split head (checked per draft).
        dopts.replicated_history = ep_dspark;
        dopts.default_batch_one_pass = contexts >= 2U;
        const auto weights = cohort_dspark::load_weights(a.model, a.dspark, shared_embd != nullptr, !a.native_experts.empty());
        if (can_borrow_split_output(a)) {
            dopts.shared_output = fwd.base_output_device(weights->weights.output.bytes.size(), /*split_head=*/true,
                                                         &dopts.shared_output_first, &dopts.shared_output_count);
        } else if (a.single()) {
            dopts.shared_output = fwd.base_output_device(weights->weights.output.bytes.size());
        }
        const auto free_before = fwd.device_memory().first;
        const auto owned = ep_dspark ? CohortDspark::Owned(a.slots, 1U, 0U) : CohortDspark::Owned(a.slots, draft_ranks, rank);
        drafter = std::make_unique<CohortDspark>(fwd, weights->weights, owned, a.dspark_vocab, dopts, &comm, rank, ep_dspark ? 2U : 1U);
        log_dspark_memory(rank, weights->weights, a, free_before, fwd.device_memory().first, dopts);
        if (ep_dspark)
            std::fprintf(stderr, "rank %u: cohort DSpark EP2 (%u experts [%u..%u), shared token_embd=%u, shared output=%u, %u of %u slots)\n",
                         rank, dopts.expert_count, dopts.expert_first, dopts.expert_first + dopts.expert_count,
                         shared_embd != nullptr ? 1U : 0U, !dopts.shared_output.empty() ? 1U : 0U, contexts, a.slots);
        else
            std::fprintf(stderr, "rank %u: cohort DSpark contexts %u of %u slots (owner-local, drafter ranks %u, shared token_embd=%u)\n",
                         rank, contexts, a.slots, draft_ranks, shared_embd != nullptr ? 1U : 0U);
    }
    auto prefill = make_prefill(a);
    if (!prefill) throw std::logic_error("cohort route: no device prefill");
    // grouped prompts (limits sized to one device pass, route_group_policy): both ranks agree the pair minimum at the
    // same point as lead() / follow() (before warm-up)
    const auto& group_policy = route_group_policy(a);
    const auto group_pair = pair_group_agreement(fwd, group_policy,
                                                 serve::qualify_fast(prefill->group_capacity(), group_policy,
                                                                     strix::ds41::kGroupFastQualified));
    warm_up(a, fwd, prefill.get(), nullptr, dog, rank);
    CohortEngineOps ops(fwd, *prefill, dog, a, drafter.get(), rank, draft_ranks);
    const auto print_profile = [&ops, rank] {
        ops.profile.print(rank);
        if (ops.drafter) {
            const auto stats = ops.drafter->device.shortlist_stats();
            std::fprintf(stderr, "rank %u: cohort DSpark C1 grouped %llu, shortlist %s domain %u drafts %llu full %llu\n",
                         rank, static_cast<unsigned long long>(ops.single_grouped), stats.reason, stats.domain,
                         static_cast<unsigned long long>(stats.shortlist_drafts), static_cast<unsigned long long>(stats.full_drafts));
        }
        const auto& g = ops.gaps.totals();
        using Gap = strix::serve::StepGapLedger::Totals;
        std::fprintf(stderr, "rank %u: cohort route between steps %.2f ms over %llu busy gaps (draft %.2f, prefill %.2f, host %.2f ms per gap);"
                     " idle %.2f s over %llu gaps (no slot reserved or >= 1 s, not per step)\n", rank,
                     Gap::per(g.busy_s, g.busy_gaps), static_cast<unsigned long long>(g.busy_gaps), Gap::per(g.draft_s, g.busy_gaps),
                     Gap::per(g.prefill_s, g.busy_gaps), Gap::per(g.host_s(), g.busy_gaps), g.idle_s,
                     static_cast<unsigned long long>(g.idle_gaps));
        std::fprintf(stderr, "rank %u: cohort DSpark calls %llu total_ms %.2f pair_exchanges %llu pair_ms %.2f\n", rank,
                     static_cast<unsigned long long>(ops.draft_calls.load()), 1e3 * ops.draft_seconds.load(),
                     static_cast<unsigned long long>(ops.draft_exchanges.load()), 1e3 * ops.draft_exchange_seconds.load());
        if (ops.drafter) {
            const auto sl = ops.drafter->device.shortlist_stats();
            const auto bs = ops.drafter->device.batch_stats();
            std::fprintf(stderr, "rank %u: cohort DSpark shortlist on=%u reason=%s domain=%u drafts=%llu full=%llu; "
                         "batch one_pass=%llu serial=%llu passes=%llu reason=%s\n", rank, sl.on ? 1U : 0U, sl.reason,
                         sl.domain, static_cast<unsigned long long>(sl.shortlist_drafts),
                         static_cast<unsigned long long>(sl.full_drafts),
                         static_cast<unsigned long long>(bs.batched_calls),
                         static_cast<unsigned long long>(bs.serial_calls),
                         static_cast<unsigned long long>(bs.passes), bs.reason);
        }
    };
    dsv::CohortDecoderConfig cc;
    cc.slots = a.slots;
    cc.capacity = a.context;
    cc.row_limit = fwd.row_limit();
    cc.window_rows = BatchForward::max_rows;
    cc.max_draft = a.no_spec ? 0U : BatchForward::max_rows - 1U;
    cc.rank = rank;
    cc.draft_ranks = draft_ranks;
    cc.coop_draft = ep_dspark;
    cc.sample_batch = a.cohort_sample_batch;
    std::fprintf(stderr, "rank %u: cohort sampled rows %s (STRIX_DS41_COHORT_SAMPLE_BATCH=%u)\n", rank,
                 a.cohort_sample_batch ? "batched: one gather, decision and publish per round and per window" : "one call per row",
                 a.cohort_sample_batch ? 1U : 0U);
    cc.local_slot_proposal_rounds = serve::local_slot_proposal_rounds_enabled();
    cc.keep_draft_probes = strix::spec::continuous_draft_probes_enabled();
    cc.decode_route = a.decode_route;
    cc.expert_window = strix::ds41::dspark::expert_window(a.dspark_window);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (!a.native_experts.empty()) cc.native_price = [&fwd] { return fwd.native_price(); };
#endif
    cc.native_calibration = strix::envcfg::flag("STRIX_DS41_DSPARK_CALIB", serve_warm_on());
    cc.draft_live = draft_ranks != 0U ? a.dspark_max_inflight : 0U;
    cc.context_draft = !a.no_spec && strix::envcfg::flag("STRIX_DS41_LOOKUP", true);
    cc.price_mixed_rows = draft_ranks != 0U && strix::serve::mixed_row_cost_enabled(true);
    cc.dynamic_draft_gate = draft_ranks != 0U &&
                            strix::envcfg::flag("STRIX_DS41_COHORT_DYNAMIC_DRAFT_GATE", false, strix::EnvFlagMatch::exact);
    if (draft_ranks != 0U && a.dspark_window.starts_with("fixed:")) {
        cc.native_fixed_rows = static_cast<std::uint32_t>(a.dspark_window.back() - '0');
        cc.max_draft = cc.native_fixed_rows - 1U;
    }
    if (a.prefix_cache_mb != 0U && a.prefix_block % BatchForward::max_rows == 0U) cc.prefix_block = a.prefix_block;
    cc.group = group_pair.capacity;
    cc.group_policy = group_pair.policy;
    auto local = dsv::make_ds41_cohort(ops, cc);
    // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
    const auto phase = serve::co_forward_phase_program(strix::deepseek41::pair_defaults::profile_resolution().profile, {});
    local->set_phase_program(phase);
    serve::print_co_forward_receipt(stderr, "deepseek41", phase, local->forward_prompt_rows().phase_programs);
    // The normal launcher supplies a sharded pair. Only a separate, complete
    // worker binding can install an endpoint and owner loop on each rank.
    const auto execution = execution_identity(a, fwd.hybrid_head_identity());
    if (owner && (owner->generation != a.epoch || owner->worker.group != a.group_id ||
                  owner->worker.tier != strix::deepseek41::pair_defaults::profile_resolution().profile))
        throw std::invalid_argument("DeepSeek cohort ownership: worker generation, group or tier mismatch");
    auto* endpoint = owner ? &owner->endpoint : nullptr;
    auto replica = dsv::ds41_cohort_replica(cc, a.prefix_cache_mb << 20U, comm.transport(), execution, std::move(owner));
    // GPU-direct: a receive posted early for a guessed next exchange must not outlive an idle period (the driver's DMA
    // deadline resets the host interface): both ranks quiesce at each idle keepalive and after the last message, as the
    // native lead's quiesce command does when it goes idle.
    const bool comm_direct = comm.device_exchange() != nullptr;
    if (comm_direct) replica.on_keepalive = [&fwd] { fwd.quiesce(); };
    std::fprintf(stderr, "rank %u: cohort route (shared decoder) slots %u rows %u window %u drafts %u retain %llu MiB group %s "
                         "(members %llu, rows %llu, short rows %u)\n", rank,
                 cc.slots, cc.row_limit, cc.window_rows, cc.max_draft, static_cast<unsigned long long>(a.prefix_cache_mb),
                 cc.group.members >= 2U ? "auto" : "off", static_cast<unsigned long long>(cc.group.members),
                 static_cast<unsigned long long>(cc.group.rows), cc.group_policy.short_rows);
    const char* const draft_mode = draft_ranks != 0U ? "dspark" :
        (cc.max_draft != 0U && cc.context_draft ? "lookup" : "off");
    const auto lookup_max_live = cc.context_draft ? strix::serve::lookup_draft_max_live() : 0U;
    std::fprintf(stderr, "rank %u: cohort speculation %s (drafter ranks %u, live limit %u, lookup max live %u, mixed row pricing %u, dynamic draft gate %u)\n",
                 rank, draft_mode, draft_ranks, cc.draft_live, lookup_max_live, cc.price_mixed_rows ? 1U : 0U,
                 cc.dynamic_draft_gate ? 1U : 0U);
    const auto coop = dspark_coop(a);
    if (ep_dspark) {
        std::fprintf(stderr, "rank %u: cohort DSpark coop requested %u effective 1 (EP2 routed experts + TP2 split head)\n",
                     rank, coop.requested ? 1U : 0U);
    } else {
        std::fprintf(stderr, "rank %u: cohort DSpark coop requested %u effective %u%s%s\n", rank, coop.requested ? 1U : 0U,
                     coop.effective ? 1U : 0U, coop.effective ? "" : " reason=", coop.reason);
        if (coop.declined())
            strix::profile::record_decline({"STRIX_DS41_DSPARK_COOP", ::strix::levers::raw("STRIX_DS41_DSPARK_COOP"), "0",
                strix::profile::DeclineOrigin::conflict,
                strix::profile::decline_regime("decode", a.context, a.slots, {}, rank), coop.reason}, std::cerr);
    }
    if (rank != 0U) {
        dog.pause(true);  // idle waits for rank 0 are not rounds; the forward's own exchanges keep their deadlines
        serve::Json ready = serve::Json::object();
        ready.set("event", serve::Json("READY"));
        ready.set("rank", serve::Json(1));
        ready.set("group_id", serve::Json(a.group_id));
        ready.set("epoch", serve::Json(a.epoch));
        ready.set("route", serve::Json(std::string(route)));
        event(ready);
        const auto rounds = serve::follow_cohort(*local, comm.transport(), replica);
        if (comm_direct) fwd.quiesce();
        print_profile();
        std::fprintf(stderr, "rank %u: cohort route STOPPED after %llu messages\n", rank, static_cast<unsigned long long>(rounds));
        return;
    }
    serve::ReplicatedCohort pair(*local, comm.transport(), replica);
    const auto tokenizer = serve::BpeTokenizer::load_gguf(a.model);
    serve::GenerationQueue queue(a.max_queue);
    serve::CohortSessionHooks hooks;
    hooks.shared_thinking_budget = true;
    if (replica.handoff) pair.bind_handoff(hooks, queue);
    // P1-7: CohortEngineOps::Checkpoint carries the reusable-D1 bit and hooks.retention.identity hashes
    // the resolved profile (EXACT/FAST/TURBO are already isolated). Do not disable Prefix Cache for
    // prompts >= 4096 under FAST/TURBO; only decline when decoder replay is forced or the prefill route
    // declares itself fresh_only (e.g. W4A4). Bounded-replay outputs are guarded at capture() time.
    const auto* replay = strix::envcfg::text("STRIX_DS41_DECODER_REPLAY");
    const bool forced_replay = replay && *replay && std::string_view(replay) != "0";
    const serve::PrefixCompatibility compatibility{forced_replay ? 1U : 0U};
    hooks.prepare = [options = a.sampler_options, &room = ops.room, compatibility, &prefill](
                        const serve::GenerationJob&, serve::CohortRequest& request) {
        request.sampler_options = options;
        compatibility.constrain(request, prefill->prompt_route(request.prompt));
        if (prefill->prefix_route(request.prompt) == strix::deepseek41::DevicePrefill::PrefixRoute::fresh_only)
            request.reuse = request.retain = request.retain_resident_reply = false;
        if (room.pooled()) request.traits = {room.request_positions(request.prompt.size(), request.max_tokens)};
    };
    hooks.scheduler_admin = true;
    hooks.scheduler_metrics = true;
    hooks.idle = [&pair, &fwd, comm_direct] {
        pair.keepalive();
        if (comm_direct) fwd.quiesce();  // rank 1 quiesces at the same point (ReplicaOptions::on_keepalive)
    };
    hooks.idle_interval = std::chrono::milliseconds(250);
    if (a.prefix_cache_mb != 0U) {
        hooks.retention.identity = {a.model_id, strix::deepseek41::pair_defaults::profile_json().empty() ? "default" : "profile-" + hex16(fnv(strix::deepseek41::pair_defaults::profile_json())),
                                    "ds41-attention-state-v1-l" + std::to_string(a.layers) + "-c" + std::to_string(a.context), 1};
        hooks.retention.policy.max_entries = 64;
        hooks.retention.policy.max_bytes = a.prefix_cache_mb << 20U;
    }
    // Bounded prompt pieces beside decoding lanes (stepped device prefill tasks); a co-forward phase program keeps
    // whole prompts (its pieces ride the verify step instead).
    cc.prompt_piece_rows = phase.enabled ? 0U : a.piece_rows();
    auto scheduling = dsv::ds41_cohort_scheduling(cc);
    if (ops.room.pooled()) {
        scheduling.request_fits = [&room = ops.room](const serve::CohortRequest& request) {
            return request.traits.empty() || room.fits(request.traits.front());
        };
    }
    scheduling.trace_steps = ops.trace_steps;
    std::fprintf(stderr, "rank %u: cohort prompt pieces: %s rows=%u share=%.1f%s\n", rank,
                 scheduling.prompt_slice_decoding != 0U ? "on" : "off", scheduling.prompt_slice_decoding,
                 scheduling.prompt_share,
                 scheduling.prompt_slice_decoding != 0U ? "" : phase.enabled ? " reason=co-forward"
                 : cc.prompt_piece_rows == 0U || cc.prompt_piece_rows >= cc.capacity ? " reason=one-piece" : " reason=off-switch");
    if (scheduling.lane_speculation.enabled) local->bind_lanes(std::make_unique<dsv::Ds41LaneDraft>(pair, scheduling));
    serve::CohortSession cohort(queue, pair, std::move(scheduling), std::move(hooks));
    serve::ApiConfig config;
    configure_pair_http(config, a, tokenizer->eos_token(), fwd.expert_tp(), true);
    cohort.configure_api(config);
    config.enforce_anthropic_thinking_budget = config.engine_thinking_budget;
    // Only the forward owner reads the allocator. A detachable worker supplies
    // its own reservation-aware snapshot, including queued shadow capacity.
    const auto capacity = [&queue, &ops, slots = a.slots, positions = a.pool] {
        const auto q = queue.snapshot();
        if (positions) return serve::pooled_kv_capacity(slots, q.running, q.queued,
            ops.pool_free_bytes.load(std::memory_order_relaxed), ops.pool_bytes, positions);
        return serve::fixed_slot_capacity(slots, q.running, q.queued, std::nullopt);
    };
    if (endpoint) config.deployment.cluster = endpoint->cluster;
    bind_worker_status(config.deployment, a, execution, endpoint ? endpoint->capacity_provider : capacity);
    config.on_drain = [&queue] { queue.shutdown(); };  // queued requests end, new ones are refused; running ones finish
    config.route_data = [existing = std::move(config.route_data), &ops](const serve::HttpRequest& request)
        -> std::optional<serve::Json> {
        auto out = existing ? existing(request) : std::nullopt;
        if (!out || !ops.drafter || request.method != "GET" || request.path != "/stats") return out;
        auto draft = serve::Json::object();
        draft.set("rank", serve::Json(static_cast<std::uint64_t>(ops.rank)));
        draft.set("draft_calls", serve::Json(ops.draft_calls.load(std::memory_order_relaxed)));
        draft.set("draft_batches", serve::Json(ops.draft_batches.load(std::memory_order_relaxed)));
        draft.set("draft_seconds", serve::Json(ops.draft_seconds.load(std::memory_order_relaxed)));
        draft.set("draft_exchanges", serve::Json(ops.draft_exchanges.load(std::memory_order_relaxed)));
        draft.set("draft_exchange_seconds", serve::Json(ops.draft_exchange_seconds.load(std::memory_order_relaxed)));
        out->set("dspark", std::move(draft));
        return out;
    };
    config.capabilities_extra = [existing = std::move(config.capabilities_extra), coop,
                                 admission = a.prefill_admission, draft_mode, cc, route, pool = a.pool](serve::Json& out) {
        if (existing) existing(out);
        out.set("decode_route", serve::Json(std::string(route)));
        out.set("pool_positions", serve::Json(static_cast<std::uint64_t>(pool)));
        admission.record(out, "whole_prompt_prefill");
        auto draft = serve::Json::object();
        draft.set("mode", serve::Json(draft_mode));
        draft.set("ranks", serve::Json(static_cast<std::uint64_t>(cc.draft_ranks)));
        draft.set("rows_per_forward", serve::Json(static_cast<std::uint64_t>(cc.row_limit)));
        draft.set("max_draft", serve::Json(static_cast<std::uint64_t>(cc.max_draft)));
        draft.set("max_inflight", serve::Json(static_cast<std::uint64_t>(cc.draft_live)));
        out.set("cohort_sample_batch", serve::Json(cc.sample_batch));
        draft.set("mixed_row_pricing", serve::Json(cc.price_mixed_rows));
        draft.set("cooperative", dspark_coop_json(coop));  // STRIX_DS41_DSPARK_COOP: requested vs what this route executes
        out.set("cohort_speculation", std::move(draft));
    };
    serve::ApiService api(config, tokenizer, queue, a.context, true);
    serve::HttpServerConfig http;
    http.bind_address = a.http_bind;
    http.port = static_cast<std::uint16_t>(a.http_port);
    http.max_connections = a.max_connections;
    std::atomic<bool> done{false};
    std::thread stopper;  // started once the listener is bound; joined on every exit path
    serve::NativeLoopService::Bindings http_bindings;
    http_bindings.handle = [&](const serve::HttpRequest& r, serve::HttpResponseWriter& w) { api.handle(r, w); };
    http_bindings.configure = [&](serve::HttpServerConfig& c) {
        if (a.http_bind_set) c.bind_address = a.http_bind;
        if (a.http_port_set) c.port = static_cast<std::uint16_t>(a.http_port);
        c.max_connections = a.max_connections;
    };
    http_bindings.listening = [&](const serve::HttpServerConfig& bound, std::uint16_t port) {
        stopper = std::thread([&] {
            while (!done.load() && !stop_requested().load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            queue.shutdown();
        });
        dog.pause(true);  // the shared owner waits for work in the queue; the pair heartbeat is hooks.idle
        api.set_state("ready");
        std::cerr << "strix serve: listening on " << bound.bind_address << ':' << port << " model " << a.model_id << " route " << route << std::endl;
        {
            serve::Json ready = serve::Json::object();
            ready.set("event", serve::Json("READY"));
            ready.set("rank", serve::Json(0));
            ready.set("http", serve::Json(bound.bind_address + ":" + std::to_string(port)));
            ready.set("model", serve::Json(a.model_id));
            ready.set("slots", serve::Json(static_cast<std::uint64_t>(a.slots)));
            ready.set("context", serve::Json(static_cast<std::uint64_t>(a.context)));
            ready.set("group_id", serve::Json(a.group_id));
            ready.set("epoch", serve::Json(a.epoch));
            ready.set("route", serve::Json(std::string(route)));
            event(ready);
        }
    };
    serve::NativeLoopService http_service(cohort.runtime(), std::move(http_bindings));
    const auto finish = [&] {
        done.store(true);
        if (stopper.joinable()) stopper.join();
    };
    try {
        serve::serve_native_loop(http, http_service, scoped);
    } catch (...) {
        api.set_state("failed");
        finish();
        throw;
    }
    pair.close();
    if (comm_direct) fwd.quiesce();  // rank 1 too, after its last message
    finish();
    print_profile();
    if (const auto* home = cohort.lane_store()) {
        const auto st = home->stats();
        std::fprintf(stderr, "rank 0: cohort home entries %llu hits %llu misses %llu restored rows %llu checkpoints %llu kept %llu\n",
                     static_cast<unsigned long long>(st.entries), static_cast<unsigned long long>(st.hits),
                     static_cast<unsigned long long>(st.misses), static_cast<unsigned long long>(st.restored_rows),
                     static_cast<unsigned long long>(st.checkpoints), static_cast<unsigned long long>(st.terminal_kept));
    }
}

void run_in_process_pair(const Args& a, const serve::ServiceFactory::ServeScoped* scoped);

void run_rank(Args a, std::uint32_t rank, std::unique_ptr<strix::dist::Transport> transport,
              std::unique_ptr<strix::dist::DeviceExchange> direct = nullptr, const serve::ServiceFactory::ServeScoped* scoped = nullptr) {
    std::optional<bool> replica_serves;  // set when both ranks agreed on --pair-mode replica: does this node serve?
    const auto caps = a.transport == "emulate" ? std::uint16_t{0} : strix::dist::all_transport_capabilities;
    // One abort scope from the first exchange to the startup decision: a rank that refuses tells its peer instead
    // of leaving it in an exchange. Order: deployment plan (final context and slots), the common hello (it carries
    // the requested --pair-mode, so ranks that disagree fail there), then the pair-mode decision on those values.
    try {
        if (a.deploy_spec) resolve_live_deployment(a, rank, transport.get());
        a.pool = resolved_pool(a);
        a.draft_sha256 = draft_identity(a);
        a.assets = {strix::sha256_file_content(a.model),
                    serve_producer(a, strix::ds41::expert_tp::decode_enabled(strix::ds41::expert_tp::ranks, strix::ds41::expert_tp::inter, false),
                                   a.draft_sha256)};
        constexpr std::array<std::string_view, 10> fields{
            "group or deployment", "epoch", "layers or KV pool", "execution or prefix flags", "prefix RAM budget",
            "prefix disk budget", "prefix block or reach", "step or prefill rows", "DSpark seed or inflight limit", "heterogeneous cut or groups"};
        // world 1 has no peer: its own offers are the group's (no hello on the wire)
        const auto peer = a.single() ? hello(a, rank, caps, false)
                                     : strix::pair::exchange_hello(hello(a, rank, caps, direct != nullptr),
                                           [&](auto out, auto in) { transport->exchange(out, in); }, fields);
        agree_session_limits(a, peer);
        if (a.pair_mode) {
            const auto exchange = [&](auto out, auto in) { transport->exchange(out, in); };
            const auto devices = strix::deploy::exchange_pair_facts(rank, strix::deploy::probe_device(), exchange);
            const auto decision = deepseek_pair_mode(a, devices);
            strix::pair::agree_mode(decision, a.model_id, exchange);
            strix::pair::receipt_mode(std::cerr, decision);
            if (!decision.effective) throw std::invalid_argument("--pair-mode: " + decision.reason);
            // Never run a mode the receipt did not name: split (this pair) or replica (run_in_process_pair below).
            if (*decision.effective == strix::pair::StartupMode::replica) replica_serves = decision.replicas[rank];
            else if (*decision.effective != strix::pair::StartupMode::split)
                throw std::invalid_argument("--pair-mode: the HIP DeepSeek serve executes split or replica");
        }
    } catch (const std::exception& e) {
        if (transport) transport->abort_pair({rank, strix::pair::FailureReason::protocol}, e.what());
        throw;
    }
    if (replica_serves) {
        // Both ranks agreed on replica: release the link; each admitted node serves the whole model with both ranks of
        // the split program in this process (same arithmetic, so the split pair's tokens), its own HTTP endpoint behind
        // a replica router. The deployment plan described the two-node split: its context and slots stay applied.
        direct.reset();
        transport.reset();
        if (!*replica_serves) {
            std::fprintf(stderr, "rank %u: pair-mode replica: this node is idle (the whole model is not admitted here)\n", rank);
            return;
        }
        Args local = a;
        local.transport = "emulate";
        local.pair_mode.reset();
        local.deploy_spec.reset();
        local.deployment_plan.reset();
        std::fprintf(stderr, "rank %u: pair-mode replica: serving both ranks of the split program in this process\n", rank);
        run_in_process_pair(local, scoped);
        return;
    }
    // the device prefill exchanges a chunk's MoE half sums (<= 21 MB) in one message. world 1: no communicator (the
    // forward and the prefill hold every expert; BatchForward::exchange_host answers this rank's own message).
    std::unique_ptr<strix::dist::Communicator> comm_owner;
    if (!a.single())
        comm_owner = std::make_unique<strix::dist::Communicator>(strix::dist::Group{rank, 2U, a.epoch, fnv(a.group_id)}, std::move(transport),
                                                                 std::move(direct), a.device_prefill ? std::size_t{22} << 20U : std::size_t{4} << 20U);
    strix::dist::Communicator* const comm = comm_owner.get();
    std::fprintf(stderr, "rank %u: dist %s\n", rank, comm ? comm->transport_name().c_str() : "single (world 1)");
    Watchdog dog(rank, a.peer_timeout);
    dog.pause(true);  // loading the weights is not a round
    if (a.transport != "emulate") strix::core::q8_lane_residency_budget().defer_until_capacity();
    auto fwd_options = forward_options(a, comm, rank);
    bool price_pending = BatchForward::resolved_row_limit().wide();
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    price_pending |= !a.native_experts.empty() && !a.prefill_rows_auto && a.device_prefill;
#endif
    if (price_pending) fwd_options.resident_pending = pending_residency(a, rank);
    BatchForward fwd(a.model, fwd_options);
    std::fprintf(stderr, "rank %u: weights %.2f GiB loaded in %.1f s, %u slots of %u positions (%.1f MiB state each), workspace %.1f MiB\n", rank,
                 static_cast<double>(fwd.weight_bytes()) / 1073741824.0, fwd.load_seconds(), a.slots, a.context,
                 static_cast<double>(fwd.state_bytes_per_slot()) / 1048576.0, static_cast<double>(fwd.workspace_bytes()) / 1048576.0);
    if (const auto id = fwd.trellis_identity(); !id.empty())
        std::fprintf(stderr, "rank %u: trellis %s, %.1f MiB (+ %.1f MiB library workspaces)\n", rank, id.c_str(),
                     static_cast<double>(fwd.trellis_bytes()) / 1048576.0, static_cast<double>(fwd.trellis_library_bytes()) / 1048576.0);
    // the device prefill is sized and created by lead() / follow() after the drafter (both ranks at the same point), so
    // --prefill-rows auto sees the memory the drafter keeps instead of reserving its load peak
    const PrefillFactory make_prefill = [&dog, &fwd, comm, rank](Args& admitted) {
        std::unique_ptr<SlotPrefill> prefill;
        if (!admitted.device_prefill) return prefill;
        dog.pause(true);
        // Construct the device owner from the same route-local admission
        // that scheduling and the HTTP capabilities callback will consume.
        admitted.prefill_admission = admitted.prefill_rows_auto ? auto_prefill_rows(admitted, fwd, comm, rank)
                                                                 : serve::PrefillAdmission::fixed(admitted.prefill_rows);
        admitted.prefill_rows = static_cast<std::uint32_t>(admitted.prefill_admission.admitted);
        const auto before = fwd.device_memory().first;
        prefill = std::make_unique<SlotPrefill>(admitted, fwd, comm, rank);
        std::fprintf(stderr, "rank %u: device prefill of %u-row pieces (capacity %u rows): device free %.2f GiB lower (scratch estimate %.2f GiB + own weights %.2f GiB)\n", rank, admitted.piece_rows(), admitted.prefill_rows,
                     (static_cast<double>(before) - static_cast<double>(fwd.device_memory().first)) / 1073741824.0,
                     static_cast<double>(strix::deepseek41::sched::prefill_piece_bytes(admitted.prefill_rows, admitted.context, !admitted.single())) / 1073741824.0,
                     static_cast<double>(prefill->weight_bytes()) / 1073741824.0);
        prefill->set_moe_chunk_rows(strix::deepseek41::sched::options_from_env(true).moe_chunk_rows);  // phase B tasks (both ranks)
        // The tier's band against the served geometry (startup facts; each request still decides and its prefill line
        // carries "route"): a decline is printed here, never silent.
        if (const auto band = strix::deepseek41::pair_defaults::whole_prompt_band(strix::deepseek41::pair_defaults::profile_resolution());
            band.max != 0U) {
            auto o = slot_prefill_options(admitted, fwd, comm, rank);
            o.max_rows = admitted.prefill_rows;
            const std::uint32_t top = std::min(band.max, admitted.context);
            std::string why = strix::deepseek41::pair_defaults::prefill_profile_decline(
                strix::deepseek41::pair_defaults::profile_resolution(), o, top, strix::device::hip_cost_device_identity(), true);
            const bool piece_vote = strix::deepseek41::pair_defaults::profile_resolution().is_turbo() &&
                admitted.prefill_rows >= strix::deepseek41::pair_defaults::kD1PieceMinRows &&
                admitted.prefix_dir.empty() && admitted.session_dir.empty();
            if (why.empty() && admitted.prefill_rows < top && !piece_vote)
                why = "capacity " + std::to_string(admitted.prefill_rows) + " rows below the band's " + std::to_string(top) + ": longer prompts are cut";
            if (why.empty() && !admitted.session_dir.empty()) why = "session directory: band prompts keep the previous route";
            if (why.empty() && !admitted.prefix_dir.empty() && (!admitted.prefix_inrun || admitted.prefix_inrun_reach))
                why = "prefix directory requires aligned in-run snapshots for D1";
            std::fprintf(stderr, "rank %u: served prefill band %u..%u tokens: %s%s\n", rank, band.min, top,
                         why.empty() ? "geometry admitted" : "DECLINED: ", why.c_str());
            if (!why.empty())
                strix::profile::record_decline({"served-prefill-band", std::to_string(band.min) + ".." + std::to_string(top),
                                                "previous prefill route", strix::profile::DeclineOrigin::load,
                                                strix::profile::decline_regime("prefill", top, 1U), why},
                                               std::cerr);
        }
        dog.pause(false);
        return prefill;
    };
    dog.pause(false);
    std::unique_ptr<strix::ds41::hetero::Stage> stage;
    std::uint64_t hetero_exchanges = 0;
    if (!a.hetero_listen.empty()) {
        strix::ds41::hetero::StageOptions so;
        so.cut = a.hetero_cut;
        so.rank = rank;
        so.world = 2U;
        so.listen = a.hetero_listen;
        so.token_file = a.hetero_token;
        so.slots = a.slots;
        so.engine = "strix-deepseek41-serve";
        if (!comm) throw std::logic_error("--hetero-listen is a pair route");
        stage = std::make_unique<strix::ds41::hetero::Stage>(fwd, so, [comm, &hetero_exchanges](std::span<const std::byte> out, std::span<std::byte> in) {
            comm->exchange_host(out, in, strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4842U, hetero_exchanges++});
        });
        dog.pause(true);  // the FRONT may still be loading
        stage->connect();
        if (rank == 0U && stage->front_positions() < a.context)
            throw std::invalid_argument("--hetero-listen: the FRONT holds " + std::to_string(stage->front_positions()) + " positions per slot, --context is " +
                                        std::to_string(a.context));
        dog.pause(false);
    }
    StepTokenDigest step_tokens;
    StepProfile step_profile;
    const strix::dist::PairAbortOnUnwind abort_on_failure(comm ? &comm->transport() : nullptr, rank);
    if (a.cohort()) {
        if (!comm) throw std::logic_error("--transport single: the cohort route is a pair route");
        serve_cohort(a, fwd, *comm, dog, make_prefill, rank, scoped);
        serve::Json stopped = serve::Json::object();
        stopped.set("event", serve::Json("STOPPED"));
        stopped.set("rank", serve::Json(static_cast<std::uint64_t>(rank)));
        event(stopped);
        return;
    }
    strix::exec::RouteCounters target_counts;
    const strix::exec::RouteCounterScope count_target(strix::exec::route_counters_enabled() ? &target_counts : nullptr);
    if (rank == 0U) lead(a, fwd, comm, dog, make_prefill, stage.get(), step_tokens, step_profile, scoped);
    else follow(a, fwd, *comm, dog, make_prefill, stage.get(), step_tokens, step_profile);
    if (strix::exec::route_counters_enabled())
        std::fprintf(stderr, "strix-route-counters/v1 %s\n", serve::route_counters_json(target_counts, 0U).dump().c_str());
    if (stage) stage->close();
    std::fprintf(stderr, "rank %u: %s\n", rank, plans_since_ready().c_str());
    std::fprintf(stderr, "rank %u: step tokens %llu digest %016llx\n", rank, static_cast<unsigned long long>(step_tokens.tokens),
                 static_cast<unsigned long long>(step_tokens.hash));
    step_profile.print(rank);
    serve::Json stopped = serve::Json::object();
    stopped.set("event", serve::Json("STOPPED"));
    stopped.set("rank", serve::Json(static_cast<std::uint64_t>(rank)));
    event(stopped);
}

// The expert partition the serve forward will select (BatchForward: ds41::expert_tp::decode_enabled over two ranks),
// before any device work. main() sets the serve default (off) before every inspection path.
bool serve_expert_tp_requested() {
    namespace tp = strix::ds41::expert_tp;
    return tp::decode_enabled(tp::ranks, tp::inter, false);
}

void describe(const Args& a) {
    namespace fs = std::filesystem;
    serve::Json out = serve::Json::object();
    out.set("schema", serve::Json("strix/engine-capabilities-v1"));
    out.set("engine", serve::Json("strix-deepseek41-serve"));
    out.set("executable_sha256", serve::Json(executable_sha256()));
    serve::Json model = serve::Json::object();
    model.set("id", serve::Json(a.model_id));
    model.set("architecture", serve::Json("deepseek41"));
    model.set("file", serve::Json(fs::path(a.model).filename().string()));
    model.set("bytes", serve::Json(static_cast<std::uint64_t>(fs::file_size(a.model))));
    out.set("model", std::move(model));
    serve::Json modes = serve::Json::array();
    serve::Json mode = serve::Json::object();
    mode.set("name", serve::Json(a.single() ? "single" : a.tp ? "ep2-tp" : "ep2"));
    mode.set("world", serve::Json(static_cast<std::uint64_t>(a.world)));
    // What the two-rank forward of this launch would run (the serve default keeps the exact partition; an expert-TP
    // request, STRIX_DS41_EXPERT_TP=1, changes the bits and is named as such).
    mode.set("layer_span_prefill", serve::Json(a.layer_span_prefill));
    mode.set("hybrid_proposer", serve::Json(a.hybrid_proposer));
    mode.set("numerical_profile", serve::Json(strix::ds41::pipe::describe_numerical_profile(serve_expert_tp_requested())));
    if (const auto ns = strix::ds41::trellis_weights_namespace(); !ns.empty()) mode.set("trellis", serve::Json(ns));
    mode.set("transports", serve::Json(serve::Json::Array{serve::Json("usb4_host_auto"), serve::Json("usb4_gpu_auto")}));
    serve::Json ranks = serve::Json::array();
    // --dspark: the drafter on rank 0, and on rank 1 too with --dspark-ranks 2 (weights, scratch, a.slots contexts, staging)
    std::shared_ptr<const strix::ds41::dspark::LoadedWeights> dw;
    if (!a.dspark.empty()) dw = strix::ds41::dspark::load_weights(a.model, a.dspark, plans_borrowed_embedding(a));
    for (std::uint32_t r = 0; r < a.world; ++r) {
        const auto f = Ds41FootprintProvider(a).native_footprint(a.context, a.slots, r, a.world);
        serve::Json mem = serve::Json::object();
        mem.set("rank", serve::Json(static_cast<std::uint64_t>(r)));
        mem.set("resident_weights_bytes", serve::Json(f.weights));
        mem.set("state_bytes_per_slot", serve::Json(f.state_per_slot));
        mem.set("workspace_bytes", serve::Json(f.workspace));
        mem.set("kv_pool_bytes", serve::Json(f.pool));
        if (f.trellis != 0U) mem.set("trellis_bytes", serve::Json(f.trellis));  // + the library workspaces (queried at load)
        if (f.hybrid != 0U) mem.set("hybrid_rot_lut_bytes", serve::Json(f.hybrid));
        std::uint64_t dspark = 0;
        if (const auto contexts = dspark_context_slots(a, r); dw && contexts != 0U) {
            const auto dopts = dspark_options(a, r);
            const auto df = strix::ds41::dspark::DeviceDrafter::footprint(dw->weights, contexts, dopts);
            mem.set("dspark_weights_bytes", serve::Json(df.weights));
            mem.set("dspark_scratch_bytes", serve::Json(df.scratch));
            mem.set("dspark_contexts", serve::Json(static_cast<std::uint64_t>(contexts)));
            mem.set("dspark_context_bytes", serve::Json(df.contexts));
            mem.set("dspark_staging_bytes", serve::Json(strix::deepseek41::BatchSpeculator::staging_bytes(contexts)));
            dspark = dspark_footprint_bytes(dw->weights, a, r, nullptr, dopts);
        }
        // the target (BatchForward::footprint) + the drafter; the trellis library workspaces and hipMalloc rounding are not in it
        mem.set("total_bytes", serve::Json(f.weights + f.state_per_slot * a.slots + f.workspace + f.pool + f.trellis + f.hybrid + dspark));
        ranks.push(std::move(mem));
    }
    mode.set("memory", std::move(ranks));
    mode.set("context_tokens", serve::Json(static_cast<std::uint64_t>(a.context)));
    mode.set("slots", serve::Json(static_cast<std::uint64_t>(a.slots)));
    mode.set("max_slots", serve::Json(static_cast<std::uint64_t>(BatchForward::configured_row_limit())));
    modes.push(std::move(mode));
    out.set("modes", std::move(modes));
    serve::Json api = serve::Json::object();
    api.set("openai", serve::Json(true));
    api.set("anthropic", serve::Json(true));
    serve::Json sampling = serve::Json::array();
    sampling.push(serve::Json("greedy"));
    if (a.hetero_listen.empty()) sampling.push(serve::Json("sample"));
    api.set("sampling", std::move(sampling));
    api.set("endpoints", serve::Json(serve::Json::Array{serve::Json("/v1/chat/completions"), serve::Json("/v1/completions"), serve::Json("/v1/messages"),
                                                        serve::Json("/v1/models"), serve::Json("/health"), serve::Json("/metrics"),
                                                        serve::Json("/api/status"), serve::Json("/admin/drain"), serve::Json("/tokenize"),
                                                        serve::Json("/detokenize")}));
    out.set("api", std::move(api));
    out.set("argv_template", serve::Json(serve::Json::Array{serve::Json("{executable}"), serve::Json("{model}"), serve::Json("--group-manifest"),
                                                            serve::Json("{manifest}")}));
    out.set("events", serve::Json(serve::Json::Array{serve::Json("READY"), serve::Json("POISONED"), serve::Json("STOPPED")}));
    std::printf("%s\n", out.dump().c_str());
}

}  // namespace

// Global-scope body (unqualified names resolve as they did in main); run_serve below is the exported entry.
static int serve_main(int argc, char** argv, const strix::serve::ServiceFactory::ServeScoped* scoped) try {
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << "strix-deepseek41-serve MODEL.gguf --rank 0|1 --transport T | --transport single\n"
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                     "  --decode-logits-fnv (single native qualification, includes host readback)\n"
                     "  --layer-span-prefill | --no-layer-span-prefill (default on with native device prefill)\n"
                     "  --hip-hit-graphs (capture native all-hit projections, default off)\n"
                     "  --native-experts DIR/desc.json (b17, single or EP2) [--ooo-subset|--no-ooo-subset]\n"
                     "  --residency-seed FILE --residency-save FILE --pin-experts L:E[,L:E...] (global IDs)\n"
                     "  --weight-dirs LIST --vram-total-gib N --ram-total-gib N --max-pinned-gib N\n"
#endif
                     "  --prefix-ring-mb M [--prefix-ring-dir DIR] (128-token blocks, 512 MiB by default, 0 disables)\n"
                     "  --hybrid-proposer | --no-hybrid-proposer (native DSpark, default off)\n"
                     "  --pair-mode auto|replica|split|disaggregate --print-effective-config\n"
                     "  --vision VISION.gguf|CHECKPOINT_DIR [--rot-lut-pack PACK]\n"
                     "  --context N --slots N --deploy FILE|auto [--deploy-check]\n";
        return 0;
    }
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared one and prints the "device:" receipt line. Without a declaration the single integrated
    // GPU of a node keeps working (declared=implicit).
    strix::device::bind_hip_main(argc, argv);
    (void)decode_power();
    // Sampling environment (retired counter identity, acceptance switches): refused before any rank starts protocol work.
    // The pair verifier accepts a proposal only when it equals the sampled target token: an explicit rejection
    // acceptance is refused on every rank here, before protocol work, never replaced after admission.
    const auto sampler_options = strix::validate_sampling_startup_environment_only(strix::SampledAcceptance::coupled,
        "the DeepSeek pair verifier");
    const std::vector<std::string> user_args(argv + 1, argv + argc);
    const bool session_explicit = strix::deepseek41::pair_defaults::serve_sessions_requested(
        user_args, ::strix::levers::raw("STRIX_SESSION_CACHE"));
    const bool route_explicit = std::ranges::find(user_args, "--serve-route") != user_args.end();
    const bool pair_import_commit = strix::envcfg::flag("STRIX_HANDOFF_PAIR_COMMIT", true);
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--print-effective-config") {
            std::cout << "handoff pair_commit " << (pair_import_commit ? "on" : "off") << '\n';
            break;
        }
    // The usual defaults inspection exits before the model footprint is known.
    // Keep that route for invocations that did not ask for pair inspection.
    const bool print_pair = std::ranges::find(user_args, "--print-effective-config") != user_args.end() &&
        std::ranges::any_of(user_args, strix::pair::is_mode_option);
    std::vector<char*> live_args;
    if (print_pair) {
        for (int i = 0; i < argc; ++i)
            if (std::string_view(argv[i]) != "--print-effective-config") live_args.push_back(argv[i]);
        argc = static_cast<int>(live_args.size());
        live_args.push_back(nullptr);
        argv = live_args.data();
    }
    const strix::deepseek41::pair_defaults::Effective production_defaults(strix::deepseek41::pair_defaults::App::serve, argc, argv, strix::deepseek41::pair_defaults::this_build());  // before any option or env read
    // The dist layer's own deadlines below the serve watchdog (120 s): a rare stall ends in the communicator's state
    // report (collective in flight, phase, per-stream bytes) instead of a bare POISONED. An explicit value wins.
    (void)::setenv("STRIX_DIST_USB4_TIMEOUT_MS", "60000", 0);
    (void)::setenv("STRIX_DIST_WAIT_TIMEOUT_MS", "60000", 0);
    Args a;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    bool explicit_prefill_rows = false;
#endif
    a.pair_import_commit = pair_import_commit;
    a.sampler_options = sampler_options;
    a.session_explicit = session_explicit;
    bool tp_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        const auto next = [&] {
            if (i + 1 >= argc) throw std::invalid_argument(s + " needs a value");
            return std::string(argv[++i]);
        };
        const auto u32 = [&] { return static_cast<std::uint32_t>(std::stoul(next())); };
        if (s == "--deploy") a.deploy = next();
        else if (s == "--deploy-check") a.deploy_check = true;
        else if (strix::pair::is_mode_option(s)) strix::pair::take_mode(a.pair_mode, s, next);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        else if (s == "--layer-span-prefill") a.span_request = true;
        else if (s == "--no-layer-span-prefill") a.span_request = false;
        else if (s == "--ooo-subset") a.ooo_subset = true;
        else if (s == "--no-ooo-subset") a.ooo_subset = false;
        else if (strix::tier::takes_value(s)) a.tier_options.parse_flag(s, next());
        else if (s == "--hip-hit-graphs") a.hip_hit_graphs = true;
        else if (s == "--native-experts") {
            a.native_experts = next();
            if (a.native_experts.empty()) throw std::invalid_argument("--native-experts needs a b17 descriptor");
        }
#endif
        else if (s == "--hybrid-proposer") a.hybrid_proposer = true;
        else if (s == "--no-hybrid-proposer") a.hybrid_proposer = false;
        else if (s == "--rank") a.rank = u32();
        else if (s == "--transport") a.transport = next();
        else if (s == "--group-manifest") a.manifest = next();
        else if (s == "--layers") a.layers = u32();
        else if (s == "--context") a.context = u32();
        else if (s == "--slots") a.slots = u32();
        else if (s == "--pool-positions") { a.pool = u32(); a.pool_explicit = true; }
        else if (s == "--prompt-rows") a.prompt_rows = u32();
        else if (s == "--dspark") a.dspark = next();
        else if (s == "--no-dspark" || strix::session::speculation_opt_out_argument(s)) a.dspark.clear(), a.no_spec = true;
        else if (s == "--dspark-window") a.dspark_window = next();
        else if (s == "--dspark-vocab") a.dspark_vocab = next();
        else if (s == "--dspark-ranks") a.dspark_ranks = u32();
        else if (s == "--no-graphs") a.allow_graphs = false;
        else if (s == "--decode-logits-fnv") a.decode_logits_fnv = true;
        else if (s == "--dspark-max-inflight") a.dspark_max_inflight = u32();
        else if (s == "--dspark-seed-rows") a.dspark_seed_rows = u32();
        else if (s == "--hetero-listen") a.hetero_listen = next();
        else if (s == "--hetero-token-file") a.hetero_token = next();
        else if (s == "--hetero-cut") a.hetero_cut = u32();
        else if (s == "--hetero-groups") {
            a.hetero_groups = u32();
            if (a.hetero_groups != 1U && a.hetero_groups != 2U) throw std::invalid_argument("--hetero-groups is 1 or 2");
        }
        else if (s == "--dense-u6-onfly" || s.starts_with("--dense-u6-onfly=")) {
            // opt-in onfly U6 dense weights (strix/ds41_dense_u6.hpp): the load reads STRIX_DS41_DENSE_U6
            const std::string v = s.size() > 16U ? s.substr(17) : std::string("1");
            if (v != "1" && v != "head" && v != "0" && v != "off") throw std::invalid_argument("--dense-u6-onfly[=head|off]");
            (void)::setenv("STRIX_DS41_DENSE_U6", v == "off" ? "0" : v.c_str(), 1);
        }
        else if (s == "--tp-attention") a.tp = tp_set = true;
        else if (s == "--no-tp-attention") a.tp = false, tp_set = true;
        else if (s == "--engram-direct") a.engram_direct = true;
        else if (s == "--engram-mapped") a.engram_direct = false;
        else if (s == "--http-bind") { a.http_bind = next(); a.http_bind_set = true; }
        else if (s == "--http-port") { a.http_port = u32(); a.http_port_set = true; }
        else if (s == "--http-api-key-file") a.api_key_file = next();
        else if (s == "--http-max-queue") a.max_queue = u32();
        else if (s == "--http-max-connections") a.max_connections = u32();
        else if (s == "--serve-route") a.decode_route = serve::parse_decode_route(next());
        else if (s == "--default-thinking") {
            const auto v = next();
            if (v != "on" && v != "off") throw std::invalid_argument(s + " requires on|off");
            a.default_thinking = v == "on";
        }
        else if (s == "--http-sampling") {
            const auto v = next();
            if (v != "reject" && v != "greedy") throw std::invalid_argument(s + " requires reject|greedy");
            a.http_sampling_greedy = v == "greedy";
        }
        else if (s == "--http-responses" || s == "--http-capabilities" || s == "--http-stream-receipts") {
            const auto v = next();
            if (v != "on" && v != "off") throw std::invalid_argument(s + " requires on|off");
            (s == "--http-responses" ? a.http_responses : s == "--http-capabilities" ? a.http_capabilities : a.http_stream_receipts) = v == "on";
        }
        else if (s == "--http-sse-progress-interval") {
            const auto v = next();
            std::size_t used = 0;
            a.http_sse_progress_interval = std::stod(v, &used);
            if (used != v.size() || !std::isfinite(a.http_sse_progress_interval) || a.http_sse_progress_interval < 0.0)
                throw std::invalid_argument("--http-sse-progress-interval needs seconds >= 0");
        }
        else if (s == "--http-sse-keepalive") {
            const auto v = next();
            std::size_t used = 0;
            a.http_sse_keepalive = std::stod(v, &used);
            if (used != v.size() || !std::isfinite(a.http_sse_keepalive) || a.http_sse_keepalive < 0.0)
                throw std::invalid_argument("--http-sse-keepalive needs seconds >= 0");
        }
        else if (s == "--model-id") a.model_id = next();
        else if (s == "--default-max-tokens") a.default_max_tokens = u32();
        else if (s == "--skeleton-planner-tokens") {
            const auto value = next();
            std::uint32_t limit = 0;
            const auto end = value.data() + value.size();
            const auto [ptr, error] = std::from_chars(value.data(), end, limit);
            if (error != std::errc{} || ptr != end || !limit)
                throw std::invalid_argument(s + " requires a positive 32-bit integer");
            a.skeleton_planner_tokens = limit;
        }
        else if (s == "--allow-remote-planner") a.allow_remote_planner = true;
        else if (s == "--planner-url") {
            const auto url = next();
            if (const auto err = serve::validate_api_planner_url(url, /*allow_remote=*/true, url); !err.empty())
                throw std::invalid_argument(s + ": " + err);
            a.planner_url = url;
        }
        else if (s == "--import-parked") { a.import_parked = u32(); a.import_parked_set = true; }
        else if (s == "--import-timeout-ms") {
            a.import_timeout_ms = u32();
            if (a.import_timeout_ms == 0U || a.import_timeout_ms > 300000U)
                throw std::invalid_argument("--import-timeout-ms expects 1..300000");
        }
        else if (s == "--import-frames") a.import_frames_port = u32();
        else if (s == "--import-state-identity") {
            a.import_state_identity = next();
            if (a.import_state_identity.empty() || a.import_state_identity.size() > 256U)
                throw std::invalid_argument("--import-state-identity expects 1..256 characters");
        }
        else if (s == "--rtx-prefill") {
            const auto url = next();
            (void)serve::parse_http_url(url);
            a.rtx_prefill_url = url;
        } else if (s == "--rtx-prefill-handoff") {
            const auto url = next();
            (void)serve::parse_http_url(url);
            a.rtx_prefill_handoff = url;
        } else if (s == "--rtx-prefill-min-tokens") {
            a.rtx_prefill_min_tokens = u32();
            if (a.rtx_prefill_min_tokens == 0U) throw std::invalid_argument("--rtx-prefill-min-tokens must be positive");
        } else if (s == "--rtx-prefill-v1") {
            a.rtx_prefill_v1 = true;
        }
        else if (s == "--connect-timeout") a.connect_timeout = static_cast<unsigned>(std::stoul(next()));
        else if (s == "--peer-timeout") a.peer_timeout = static_cast<unsigned>(std::stoul(next()));
        else if (s == "--describe-json") a.describe_parts = true;
        else if (s == "--describe-capabilities-json") a.describe = true;
        else if (s == "--prefill-path") {
            const auto v = next();
            if (v != "rows" && v != "device") throw std::invalid_argument("--prefill-path is rows or device");
            a.device_prefill = v == "device";
        }
        else if (s == "--prefill-rows") {
            const auto v = next();
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            explicit_prefill_rows = true;
#endif
            a.prefill_rows_auto = v == "auto";
            if (!a.prefill_rows_auto) a.prefill_rows = static_cast<std::uint32_t>(std::stoul(v));
        }
        else if (s == "--prefill-min") a.prefill_min = u32();
        else if (s == "--vision") a.vision = next();
        else if (s == "--session-cache-dir")
            a.session_dir = next();
        else if (s == "--session-cache-mb")
            a.session_ram_bytes = std::stoull(next()) << 20U;
        else if (s == "--session-ram-bytes") a.session_ram_bytes = std::stoull(next());
        else if (s == "--session-max-parked") a.session_max_parked = std::stoull(next());
        else if (s == "--session-disk-bytes") a.session_disk_bytes = std::stoull(next());
        else if (a.parse(s, strix::deepseek41::ServeCachePolicy::takes_value(s) ? next() : std::string{})) {}
        else if (a.model.empty()) a.model = s;
        else throw std::invalid_argument("unknown argument " + s);
    }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (a.ooo_subset && a.native_experts.empty()) throw std::invalid_argument("--ooo-subset requires --native-experts");
    if (a.native_experts.empty() && !a.tier_options.empty())
        throw std::invalid_argument("tier options require --native-experts");
    if (!a.native_experts.empty() && !explicit_prefill_rows) a.prefill_rows_auto = true;
#endif
    if (a.model.empty()) throw std::invalid_argument("usage: strix-deepseek41-serve MODEL.gguf --rank R --transport T | --group-manifest FILE | --describe-json | --deploy FILE|auto [--deploy-check]");
    if (!a.manifest.empty()) {
        const std::uint32_t slots_before_manifest = a.slots;
        apply_manifest(a);
        if (slots_before_manifest != 1U && a.slots == 1U && !a.native_experts.empty() &&
            !a.dspark.empty() && !a.hybrid_proposer && a.dspark_window.empty()) {
            a.dspark.clear();
            std::fprintf(stderr, "serve DSpark off (manifest --slots 1 with --native-experts: drafter memory evicts disk-tiered experts; pass --dspark to force)\n");
        }
    }
    if (a.transport == "single") a.world = 1U;  // world 1: one process, every expert, no peer
    // TP attention is a two-rank form: world 1 resolves it off unless --tp-attention was given (then refused below).
    if (a.single() && !tp_set) a.tp = false;
    if (a.cohort() && !route_explicit && a.pool != 0U && a.slots <= BatchForward::configured_row_limit()) {
        a.decode_route = serve::DecodeRoute::native;
        std::fprintf(stderr, "serve route: native (manifest KV pool)\n");
    }
    if (a.no_spec || strix::session::speculation_environment_requested_off()) {
        a.dspark.clear();
        a.no_spec = true;
    }
    // Lane speculation follows the shared regime (serve::lane_spec_switch): on by default on the cohort route with a
    // drafter, rounds wider than kLaneSpecRegimeMaxLive stay plain; STRIX_DS41_LANE_SPEC=0 is the off switch.
    a.cohort_lane_spec = a.cohort() && !a.dspark.empty() && strix::serve::lane_spec_switch("STRIX_DS41_LANE_SPEC", true);
    a.cohort_sample_batch = a.cohort() && strix::envcfg::flag("STRIX_DS41_COHORT_SAMPLE_BATCH", false, strix::EnvFlagMatch::exact);
    if (a.cohort_lane_spec && strix::serve::lane_spec_by_regime("STRIX_DS41_LANE_SPEC") &&
        a.dspark_max_inflight == UINT32_MAX)
        a.dspark_max_inflight = strix::serve::lane_spec_regime_max_live();
    const auto expert = strix::ds41::dspark::expert_window(a.dspark_window);
    if (expert.bytes_per_second != 0.0 && (a.world != 2U || a.dspark.empty() || a.no_spec || a.decode_route == serve::DecodeRoute::cohort ||
                                    (a.cohort() && !a.cohort_lane_spec)))
        throw std::invalid_argument("expert:GBps needs two-rank DSpark on the native or automatic singleton route");
    if (a.dspark_window == "balanced" && a.slots > strix::serve::drafting_lanes(BatchForward::configured_row_limit()))
        throw std::invalid_argument("balanced windows require two rows per slot (STRIX_DS41_BATCH_ROWS=16 for eight slots)");
    if (a.dspark_window == "balanced" && (a.cohort() || a.dspark.empty() || !a.hetero_listen.empty()))
        throw std::invalid_argument("balanced windows require native DSpark without split groups");
    if (a.cohort_lane_spec) {
        if (a.dspark_ranks < 1U || a.dspark_ranks > 2U) throw std::invalid_argument("--dspark-ranks is 1 or 2");
        if (expert.bytes_per_second == 0.0 && a.dspark_window != "controller" &&
            (a.dspark_window.size() != 7U || !a.dspark_window.starts_with("fixed:") ||
             a.dspark_window.back() < '2' || a.dspark_window.back() > '6'))
            throw std::invalid_argument("--dspark-window is controller, expert:GBps (automatic singleton) or fixed:2..6");
    }
    if (a.deploy_check && a.deploy.empty()) a.deploy = "auto";
    if (!a.vision.empty()) {
        if (!a.device_prefill) throw std::invalid_argument("--vision needs --prefill-path device");
        namespace ds = strix::deepseek41;
        // A split follower receives rows only. Placement needs the full two-rank
        // census on each node, since either node can become a replica.
        if (a.rank != 0 && !a.pair_mode && a.deploy.empty() && a.transport != "emulate") {
            const auto width = ds::validate_target(ds::read_file(a.model)).config.hidden_size;
            a.vision_peak = [width](std::uint32_t, std::uint32_t rows) {
                return ds::vision_splice_peak(rows, width) + strix::pair::kEmbedFrameLedgerBytes;
            };
        } else {
            const auto header = strix::gguf::read_file(a.vision, ds::vision_reader_limits());
            const auto cfg = ds::validate_vision(header).config;
            const auto cache = strix::vision::EmbedCache::budget_from_env();
            a.vision_peak = [cfg, bytes = header.file_size, cache](std::uint32_t rank, std::uint32_t rows) -> std::uint64_t {
                if (rank) return ds::vision_splice_peak(rows, cfg.projection_size) + strix::pair::kEmbedFrameLedgerBytes;
                const auto m = ds::vision_memory(ds::VisionAdapter(cfg, std::string(64, '0')), rows);
                return m.device_once() + m.pinned_host + bytes + cache;
            };
        }
    }
    // A served device prefill borrows the batch forward's experts. Resolve the
    // partition before footprint inspection, placement and either rank's load.
    // P1-1: enable Expert-TP2 by default under non-baseline FAST/TURBO while keeping EXACT bit-identical
    // to ds41-exact-v1 (EP2); STRIX_DS41_EXPERT_TP=0/1 always overrides explicitly.
    namespace tp = strix::ds41::expert_tp;
    {
        const char* base = strix::envcfg::text("STRIX_DS41_BASELINE");
        const bool baseline_on = base != nullptr && *base != '\0' && base[0] != '0';
        const auto& resolved = strix::deepseek41::pair_defaults::profile_resolution();
        // STRIX_DS41_K2_EXPERTS=1: two ranks bind the trellis bank expert parallel (whole experts per rank), so expert TP
        // defaults off there (an explicit STRIX_DS41_EXPERT_TP=1 is refused by the batch forward's load).
        bool whole_experts = !strix::ds41::k2::pack_from_env().empty();
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (!a.native_experts.empty() && a.world == 2) whole_experts = true;
#endif
        tp::set_decode_default(!baseline_on && !whole_experts && (resolved.profile == strix::profile::Name::fast || resolved.is_turbo()));
    }
    if (a.device_prefill) {
        const auto* forced = strix::envcfg::text("STRIX_DS41_PREFILL_EXPERT_TP");
        if (tp::prefill_mode(tp::decode_enabled(tp::ranks, tp::inter, false), forced ? forced : "", true, false))
            tp::set_packed(0);
    }
    if (!a.deploy.empty()) prepare_deployment(a);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (a.hip_hit_graphs && a.native_experts.empty())
        throw std::invalid_argument("--hip-hit-graphs requires --native-experts");
    const bool span_available = !a.native_experts.empty() && a.device_prefill;
    if (a.span_request.value_or(false) && !span_available)
        throw std::invalid_argument("--layer-span-prefill requires --native-experts and device prefill");
    a.layer_span_prefill = a.span_request.value_or(span_available);
    // Price one full prompt piece before sizing the native cache. Late auto
    // sizing otherwise reserves drafter space even for target-only decode.
    // An explicit --prefill-rows auto retains late admission.
    if (!explicit_prefill_rows && a.layer_span_prefill && a.single() && !a.cohort() &&
        a.no_spec && a.slots == 1U && a.context >= 8192U && a.context < 16384U &&
        ::strix::env_flag_default_off("STRIX_DS41_DECODE_LRU")) {
        a.prefill_rows = 8192U;
        a.prefill_rows_auto = false;
    }
#endif
    if (a.hybrid_proposer && (a.cohort() || a.dspark.empty()))
        throw std::invalid_argument("--hybrid-proposer requires native serving with --dspark");
    if (a.session_ram_bytes && a.session_ram_bytes < (16ULL << 20U) + std::uint64_t{a.context} * 2048ULL) {
        a.session_ram_bytes = 0; a.session_dir.clear();
        std::fprintf(stderr, "session cache: off (effective manifest context exceeds RAM budget)\n");
    }
    if (a.decode_logits_fnv && (!a.single() || !a.hetero_listen.empty() || a.cohort()))
        throw std::invalid_argument("--decode-logits-fnv requires single native serving");
    apply_cache_profile(a);
    {
        const char* baseline = strix::envcfg::text("STRIX_DS41_BASELINE");
        a.copy_windows = a.dspark.empty() && !a.no_spec && a.slots <= strix::ds41::dspark::BatchWindowController::max_requests &&
            !a.prefix_session && (!baseline || !*baseline || baseline[0] == '0') &&
            !strix::session::speculation_environment_off(strix::envcfg::text("STRIX_DS41_LOOKUP")) &&
            strix::deepseek41::pair_defaults::resolve_dspark_settings().arbiter;
    }
    // Keep the path on either replica candidate. Only lead() loads the tower.
    if (a.rank != 0 && !a.pair_mode && a.transport != "emulate") a.vision.clear();
    if (a.deploy_check && !print_pair) {
        // Pair inspection needs the orchestrator's measured peer entry; never invented.
        const auto plan = strix::deploy::resolve(*a.deploy_spec,
            strix::deploy::inspection_devices(*a.deploy_spec, a.rank, strix::deploy::probe_device()), Ds41FootprintProvider(a));
        std::printf("%s\n", plan.to_json().c_str());
        return plan.refused ? 2 : 0;
    }
    std::fprintf(stderr, "prefix policy: profile %s, host %llu MiB/rank, block %u, reserve %llu MiB after predicted allocations, inrun %u reach %u, before-tail %u, session %u, disk %s limit %s\n",
                 a.cache_profile.c_str(), static_cast<unsigned long long>(a.prefix_cache_mb), a.prefix_block,
                 static_cast<unsigned long long>(a.prefix_reserve_mb), a.prefix_inrun ? 1U : 0U, a.prefix_inrun_reach,
                 a.prefix_before_tail ? 1U : 0U, a.prefix_session ? 1U : 0U, a.prefix_dir.empty() ? "off" : "explicit",
                 a.prefix_dir.empty() ? "disabled" : a.prefix_disk_mb == 0U ? "unlimited per tier (numeric zero)" : (std::to_string(a.prefix_disk_mb) + " MiB").c_str());
    if (!a.prefix_dir.empty()) {
        const auto quota = strix::deepseek41::prefix_disk_quota_bytes(a.prefix_disk_mb);
        const std::string q = quota == UINT64_MAX ? std::string("unlimited") : std::to_string(quota >> 20U) + " MiB";
        std::fprintf(stderr, "prefix disk guard: service directory quota %s, queued payloads 128 MiB, free-space floor 16384 MiB; disk promotion off\n", q.c_str());
    }
    if (a.slots == 0U || a.slots > max_serve_slots(a))
        throw std::invalid_argument("--slots exceeds the route's limit (64 shared cohort slots or the native step row limit)");
    a.pool = resolved_pool(a);
    if (a.dspark_max_inflight == UINT32_MAX) a.dspark_max_inflight = strix::serve::drafting_lanes(BatchForward::configured_row_limit());
    if (a.slots > strix::deepseek41::serve_observe::kMaxStepOwners)  // the per-step draft accounting covers every slot
        throw std::invalid_argument("--slots exceeds the per-step draft accounting limit (64)");
    if (a.prompt_rows == 0U || a.prompt_rows > BatchForward::max_rows) throw std::invalid_argument("--prompt-rows must be in 1..8");
    if (a.rank > 1U) throw std::invalid_argument("--rank is 0 or 1");
    if (a.single()) {
        // world 1: one process serves the whole model; the pair-only routes and placements are refused by name
        if (a.rank != 0U) throw std::invalid_argument("--transport single: the only rank is 0");
        if (a.cohort()) throw std::invalid_argument("--transport single: the cohort route is a pair route; use --serve-route native");
        if (a.pair_mode) throw std::invalid_argument("--transport single: --pair-mode needs two measured nodes");
        if (!a.hetero_listen.empty()) throw std::invalid_argument("--transport single: --hetero-listen is a pair route");
        if (a.tp) throw std::invalid_argument("--transport single: tensor-parallel attention is a two-rank form");
        if (!a.dspark.empty() && a.dspark_ranks != 1U) {
            std::fprintf(stderr, "dspark: --transport single drafts on its only rank (--dspark-ranks 1)\n");
            a.dspark_ranks = 1U;
        }
    }
    if (a.prefill_rows < 32U || a.prefill_rows % 8U != 0U) throw std::invalid_argument("--prefill-rows must be a multiple of 8, at least 32");
    if (a.prefix_block == 0U || a.prefix_block % 8U != 0U) throw std::invalid_argument("--prefix-block must be a positive multiple of 8");
    if (a.prefix_cache_mb != 0U && !a.device_prefill) throw std::invalid_argument("--prefix-cache-mb needs --prefill-path device");
    (void)strix::deepseek41::sched::options_from_env(a.device_prefill);  // STRIX_DS41_SERVE_SCHED: checked before connect / load
    (void)prefill_group_policy();  // STRIX_SERVE_PREFILL_GROUP*: checked before connect / load
    if (a.prefix_inrun && a.prefix_cache_mb == 0U) throw std::invalid_argument("--prefix-inrun-snapshots needs --prefix-cache-mb (or --cache-profile agent)");
    if (a.prefix_session && !a.dspark.empty())
        throw std::invalid_argument("--prefix-session-snapshots is not exact with --dspark (verify-window rows leave another state than the prefill)");
    if (a.describe_parts && !a.deploy_check) {
        strix::deepseek41::EngineDescribeOptions o;
        o.engine_name = "strix-deepseek41-serve";
        o.backend = "hip";
        o.roles = {"whole"};
        o.parts.numerics = std::string(strix::ds41::pipe::stage_numeric_identity(serve_expert_tp_requested()));
        o.max_positions = a.context;
        serve::Json launch = serve::Json::object();
        launch.set("whole", serve::Json(serve::Json::Array{serve::Json("{executable}"), serve::Json("{model}"), serve::Json("--group-manifest"),
                                                          serve::Json("{manifest}")}));
        o.argv_template = launch;
        o.notes = "HTTP serving on rank 0 of the ep2-tp group; --describe-capabilities-json gives the memory per rank";
        std::printf("%s\n", strix::deepseek41::describe_engine_file(a.model, o).c_str());
        return 0;
    }
    if ((!a.prefix_dir.empty() || a.prefix_disk_mb != 0U || a.prefix_before_tail || a.prefix_session) && a.prefix_cache_mb == 0U)
        throw std::invalid_argument("--prefix-cache-dir / --prefix-cache-disk-mb / --prefix-before-tail / --prefix-session-snapshots need --prefix-cache-mb");
    if (a.prefix_disk_mb != 0U && a.prefix_dir.empty()) throw std::invalid_argument("--prefix-cache-disk-mb needs --prefix-cache-dir");
    if (a.cohort() && (!a.prefix_dir.empty() || a.prefix_disk_mb != 0U))
        throw std::invalid_argument("--prefix-cache-dir and --prefix-cache-disk-mb require --serve-route native");
    if (!a.hetero_listen.empty() && !a.rtx_prefill_url.empty())
        throw std::invalid_argument("--rtx-prefill cannot be combined with --hetero-listen");
    if (a.rtx_prefill_v1 && strix::ds41::handoff_url_uses_v2(a.rtx_prefill_handoff))
        throw std::invalid_argument("--rtx-prefill-v1 cannot be combined with a /v2 --rtx-prefill-handoff URL");
    if (!a.rtx_prefill_url.empty() && (!scoped || a.http_bind_set))
        serve::RtxPrefillClient::validate_handoff_for_bind(
            a.rtx_prefill_url, a.rtx_prefill_handoff, a.http_bind,
            strix::ds41::default_rtx_prefill_handoff_path(a.rtx_prefill_v1));
    if (!a.hetero_listen.empty() && a.hetero_token.empty()) throw std::invalid_argument("--hetero-listen needs --hetero-token-file");
    if (!a.hetero_listen.empty() && a.prefix_cache_mb != 0U)
        throw std::invalid_argument("--hetero-listen does not take the prefix cache (the pair does not keep layers [0, cut) of a split request)");
    if (!a.hetero_listen.empty() && a.device_prefill) {
        std::fprintf(stderr, "hetero-listen: TAIL holds layers [%u, %u); switching prefill path from device to split rows through FRONT (avoids loading FRONT layers on TAIL)\n",
                     a.hetero_cut, a.layers);
        a.device_prefill = false;
    }
    if (print_pair) {
        const auto local = strix::deploy::probe_device();
        const auto spec = a.deploy_spec ? *a.deploy_spec : strix::deploy::Spec{};
        const auto devices = strix::pair::mode_inspection_devices(spec, a.rank, local);
        // The live order (run_rank): the deployment plan first, then the decision on the plan's geometry, so a
        // manifest that admits another context or slot count is inspected exactly as it will execute.
        std::optional<strix::deploy::Plan> plan;
        if (a.deploy_spec) {
            plan = strix::deploy::resolve(spec, strix::deploy::inspection_devices(spec, a.rank, local), Ds41FootprintProvider(a));
            if (!plan->refused) {
                const auto g = strix::pair::plan_geometry(*plan);
                a.context = g.context; a.slots = g.slots;
            }
        }
        const auto decision = deepseek_pair_mode(a, devices, plan ? &*plan : nullptr);
        auto config = serve::Json::object();
        config.set("pair_mode", strix::pair::mode_json(decision));
        if (plan) config.set("deployment", serve::parse_json(plan->to_json()));
        config.set("dspark_cooperative", dspark_coop_json(dspark_coop(a)));
        config.set("cohort_sample_batch", serve::Json(a.cohort_sample_batch));
        std::cout << config.dump() << '\n';
        return strix::pair::inspection_status(decision);  // 0 exactly when run_rank starts a mode
    }
    if (a.describe && !a.deploy_check) {
        describe(a);
        return 0;
    }
    strix::LoaderCapture loader_capture(a.session_ram_bytes != 0 || !a.prefix_dir.empty());
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    if (a.transport == "emulate") {  // both ranks in this process over the in-memory pair (one-node tests, few layers)
        if (a.pair_mode) throw std::invalid_argument("--pair-mode needs two measured nodes");
        run_in_process_pair(a, scoped);
        return 0;
    }
    if (a.single()) {  // world 1: no link to open
        std::fprintf(stderr, "single (world 1): no peer\n");
        run_rank(a, 0U, nullptr, nullptr, scoped);
        return 0;
    }
    ::alarm(a.connect_timeout);
    auto opened = strix::dist::open_pair(a.transport, a.rank, {std::chrono::seconds(a.connect_timeout), strix::dist::all_transport_capabilities, true});
    auto transport = std::move(opened.host);
    ::alarm(0);
    std::fprintf(stderr, "connected (%s)\n", transport->name().c_str());
    std::printf("connected (%s)\n", transport->name().c_str());
    std::fflush(stdout);
    run_rank(a, a.rank, std::move(transport), std::move(opened.direct), scoped);
    return 0;
} catch (const strix::session::kv_precision::RequestError& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 2;
} catch (const std::exception& e) {
    serve::Json ev = serve::Json::object();
    ev.set("event", serve::Json("POISONED"));
    ev.set("reason", serve::Json(std::string(e.what())));
    std::printf("%s\n", ev.dump().c_str());
    std::fflush(stdout);
    std::cerr << "error: " << e.what() << '\n';
    return 2;
}

namespace {
// Both ranks of the split program in this process over the in-memory pair: `--transport emulate` (one-node tests) and
// the --pair-mode replica executor. Rank 0 serves HTTP.
void run_in_process_pair(const Args& a, const serve::ServiceFactory::ServeScoped* scoped) {
    strix::core::q8_lane_residency_budget().defer_until_capacity();
    auto [t0, t1] = strix::dist::memory_pair();
    std::exception_ptr failure;
    std::thread peer([&, t = std::move(t1)]() mutable {
        try {
            run_rank(a, 1U, std::move(t));
        } catch (...) {
            failure = std::current_exception();
        }
    });
    try {
        run_rank(a, 0U, std::move(t0), nullptr, scoped);
    } catch (...) {
        peer.join();
        throw;
    }
    peer.join();
    if (failure) std::rethrow_exception(failure);
}
}  // namespace

int strix::deepseek41::run_serve(int argc, char** argv, const strix::serve::ServiceFactory::ServeScoped* scoped) {
    return serve_main(argc, argv, scoped);
}

void strix::deepseek41::install_session_service(strix::serve::ServiceFactories& factories) {
    factories.install("deepseek41", strix::serve::native_entry_factory("strix-deepseek41-serve", run_serve, {}, strix::SampledAcceptance::coupled));
}
