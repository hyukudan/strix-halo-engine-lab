// Qwen3.8-Flash-Next serving on an RTX card: the node's OpenAI/Anthropic API front end (strix::serve: chat template,
// GGUF BPE tokenizer, SSE, /tokenize, /health) over the CUDA engine (qwen_prefill::Prefill). Greedy decode; every
// committed token is bit-identical to the Strix Halo node's dense-A8 decode, with or without MTP drafts, under the exact
// (default) profile. `--profile fast` (bundle qwen-cuda-fast-bundle-v1) is not bit-identical: its FAST experts
// (gsq-iq-bf16mma-cuda-v1) also run in the decode step and MTP verify windows, so they change generated-token logits; its
// hc_mma / qsa_mma forms run only on prefill blocks and act on decode through the prompt's K/V and recurrent state.
//
//   strix-cuda-qwen-serve --model M.gguf --tables DIR --rope-table rope_cs.bin [--mtp-sidecar S.gguf --draft-vocab V.bin]
//       [--max-positions 32768] [--bind 127.0.0.1] [--port 8080] [--api-key-file F] [--model-id ID]
//       [--mtp-depth 7] [--min-p P (default 0.7, in [0,1])] [--max-queue 64] [--http-slots 16] [--prefill-chunk 1024|auto] [--prefill-overlap-rows 1024]
//       [--admit-grace-ms 2] [--cohort-depth fair|max] [--slot-margin-mib 2048] [--block-rows N] [--mtp-defer-prompt on|off]
//       [--http-anthropic-thinking-budget enforce|note]
//       [--expert-residency auto|full|tiered] [--vram-budget-gib N] [--expert-promotion-mib N] [--print-effective-config]
//       [--prefix-cache on|off] [--prefix-cache-block 256] [--prefix-cache-stride 16384] [--prefix-cache-root on|off]
//       [--prefix-cache-intermediate-limit N]
//       [--prefix-cache-host-mb N] [--prefix-cache-vram-mb 0] [--reply-cache on|off] [--reply-cache-mb 2048]
// Context cap: --max-positions P is the largest session (KV/index/pooled + MTP cache, 31,616 B per position + 233 MB).
// Each request reserves its own session: prompt + max_tokens + 16 positions, rounded to --session-granule (256), capped
// at P (cuda_qwen_serve_policy.hpp over strix/serve/session_reservation.hpp; --session-reserve max: every session at P).
// Admission (plan_admission): an idle session that holds the request is reused as is; else a new session is built while
// cudaMemGetInfo free VRAM >= its bytes + --slot-margin-mib (env STRIX_QRTX_SLOT_MARGIN_MIB, default 2048: the WDDM
// fallback engaged at ~1.4 GiB free), else an idle session is re-sized or idle sessions are released; else the request
// waits (FIFO, head of line) for a running one to end (never a WDDM system-memory spill). So the slot count follows the
// free memory and the requests' sizes; --http-slots is only its upper bound. Every engine allocation also refuses past
// the card (strix/cuda/vram_guard.hpp). --block-rows N: one engine block size of N
// rows instead of 1024/2048/4096/8192 (whole-prompt prefill when nothing decodes; less activation memory).
// Prefill while others decode (decode first): chunks of --prefill-chunk rows (default 1024) between the decode steps.
// STRIX_QRTX_PREFILL_OVERLAP=1 runs the chunks on a second stream beside the steps (opt-in); --prefill-chunk auto sizes
// them from a fitted chunk time model (STRIX_QRTX_PREFILL_AUTO_K: target chunk time in decode steps, default 1).
// --http-slots N (default 16, up to 64 with explicit wide windows; env STRIX_QRTX_HTTP_SLOTS): up to N requests decode together. Each scheduler step gathers
// every decoding request into cohort verify windows (<= 8 rows: one row per request first, the spare rows to the MTP
// draft chains, cuda_qwen_cohort_plan.hpp); a new request is prefilled in chunks of --prefill-chunk rows between the
// steps (whole prompt blocks when nothing decodes). Every request's tokens equal it running alone.
// --http-slots 1 or STRIX_QRTX_COHORT=0: the old serialized path (one request at a time, generate() to completion).
// Token-block prefix checkpoints restore exact prompt state before the remaining prefill rows.
#include "strix/token_sampling.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include "strix/deploy/memory_plan.hpp"
#include "cuda_qwen_prefix_cache.hpp"
#include "strix/serve/prefix_mark_options.hpp"
#include "strix/spec/mtp/mtp_depth_host.hpp"
#include "strix/qwen35/mtp/mtp_draft_profiles.hpp"
#include "cuda_qwen_serve_policy.hpp"
#include "strix/env_flags.hpp"
#include "strix/cuda/qwen_cohort.hpp"
#include "strix/cuda/qwen_options.hpp"
#include "strix/cuda/qwen_prefill.hpp"
#include "strix/residency/residency_cli.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/constraint_selection.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/prefix_join.hpp"
#include "strix/serve/request_fields.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/cuda/qwen_exp_shape.hpp"
#include "strix/spec/selector/declared_arms.hpp"
#include "strix/serve/short_first.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "strix/preflight.hpp"
#include "strix/cuda/qwen_image_cohort.hpp"
#include "strix/cuda/qwen_image_prompt.hpp"
#if defined(STRIX_QWEN_VISION_SERVE)
#include "qwen/vision/qwen_serve_vision.hpp"
#include "strix/vision/encoder_cuda.hpp"
#endif
#if defined(STRIX_QWEN_CUDA_DFLASH)
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/mtp/mtp_window_controller.hpp"
#include "strix/spec/target_tap.hpp"
#endif
#include "strix/qwen_weight_packs.hpp"

// The node's preflight (src/preflight.cpp) is POSIX-only; it is reached only through ApiConfig::health_record, which this
// server does not set.
std::string strix::render_preflight(const PreflightObservation&, const PreflightAssessment&) { return "{}"; }

namespace qp = strix::cuda::qwen_prefill;
namespace qx = strix::cuda::qwen_exp;
namespace qc = strix::cuda::qwen_cohort;
namespace qic = strix::cuda::qwen_image_cohort;
namespace px = strix::cuda::qwen_prefix;
namespace qo = strix::cuda::qwen_options;
namespace serve = strix::serve;
namespace sp = strix::spec;
using Clock = std::chrono::steady_clock;

namespace {

struct SamplingBinding {
    decltype(&cuda_qwen_serve::make_job_sampler) make = nullptr;
    qc::SampleRow decide = nullptr;
};

// Enable when the standalone server links the shared host sampler.
#if defined(STRIX_CUDA_QWEN_HOST_SAMPLING)
constexpr SamplingBinding kSampling{cuda_qwen_serve::make_job_sampler, cuda_qwen_serve::decide_on_host};
#else
constexpr SamplingBinding kSampling{};
#endif

const char* unsupported_sampled_field(const serve::GenerationJob& job, bool cohort) {
    if (job.sampling.temperature == 0.0 && !job.sampling.history) return nullptr;
    if (job.constraint) {
        if (job.constraint->thinking) return "thinking_policy";
        if (job.constraint->program) return "response_format";
        if (job.constraint->logprobs) return "logprobs";
        if (job.constraint->transform.presence != 0) return "presence_penalty";
        if (job.constraint->transform.frequency != 0) return "frequency_penalty";
        if (job.constraint->transform.repetition != 1) return "repetition_penalty";
        if (!job.constraint->transform.bias.empty()) return "logit_bias";
    }
    if (job.ngram_draft.value_or(false)) return "ngram_draft";
    if (job.tool_draft.value_or(false)) return "tool_draft";
    if (job.ngram_peers.value_or(false)) return "ngram_peers";
    if (job.copy_rows) return "copy_rows";
    if (job.draft_depth_max) return "draft_depth_max";
    if (!cohort && job.window_rows) return "window_rows";
    return nullptr;
}

// The pending token occupies one verify row outside the request's draft limit.
std::uint64_t dflash_rows(const serve::GenerationJob& job, std::uint32_t max_block) {
    return job.draft_depth_max
        ? std::min<std::uint64_t>(max_block, std::uint64_t{job.draft_depth_max} + 1U)
        : max_block;
}

// The bound device's memory budget (strix/device/budget.hpp: --device-profile NAME or the entry's profile /
// memory_gib; 0 = no cap). Free memory is what the budget leaves after everything already on the card, so a smaller
// profile sees the slot count and the refusals a card of that size would.
std::uint64_t g_budget_bytes = 0;


std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

struct Options {
    qp::Config engine;                          // from the shared parser (qwen_options.hpp), serve role applied
    strix::TokenSamplerOptions sampler_options{};
    std::string effective_config;               // --print-effective-config: JSON, printed instead of serving
    px::Settings prefix;
    std::string bind = "127.0.0.1", api_key_file, model_id{qx::kShape.name};
    std::string vision;  // --vision MMPROJ.gguf: image_url content parts (Qwen4 projector, shared media bridge)
    bool vision_tensor_cores = false;  // --vision-tensor-cores: opt-in CUDA tensor-core vision tower (default off until gated)
    bool vision_prepare = false;       // --vision-prepare: opt-in start-time projector/workspace prepare + warm-up (default off)
    std::string dflash_dir;            // --dflash DIR: DFlash-2 block drafter directory (config.json + model.safetensors)
    std::string dflash_tap;            // --dflash-tap block-input|stream0|mean (empty = model default)
    std::uint32_t dflash_block = 0;    // --dflash-block B: optional draft block cap (>= 2; 0 = model/checkpoint default)
    strix::profile::Name resolved_profile = strix::profile::Name::standard;
    std::vector<std::string> prompt_files;
    std::optional<std::uint32_t> generate;
    int port = 8080;
    std::uint32_t mtp_depth = 7, max_queue = 64;
    float min_p = 0.7F;                         // resolved draft min-p (strix/mtp_draft_profiles.hpp, CUDA)
    std::optional<float> min_p_explicit;        // --min-p: always wins (0 is a real value)
    std::string_view min_p_source;              // explicit | profile | unprofiled
    std::string_view min_p_profile = "none";    // registry draft profile keyed on the sidecar SHA-256
    std::uint32_t http_slots = std::max(16U, std::min(qc::window_rows_default(), qc::kMaxWindowSessions)), admit_grace_ms = 2;
    // --prefix-cache-inflight on|off: a prompt sharing a prefix with a prompt still prefilling waits for the producer's
    // checkpoint at the shared block boundary and restores it (shared strix::serve prefix join; needs the prefix cache).
    // --prefill-short-first on|off: at each chunk boundary the prefilling request with the fewest remaining rows runs
    // the next chunk (shared select_waiting, at most kMaxQueueOvertakes overtaking chunks per request); off = oldest.
    // Both change only which rows run when: every request's tokens are unchanged (restore and chunking contracts).
    // Preserve the legacy scheduling path unless explicitly enabled and qualified on CUDA hardware.
    bool prefix_inflight = false, prefill_short_first = false;
    static constexpr std::uint32_t kDefaultPrefillChunk = 1024U;
    std::uint32_t prefill_chunk = kDefaultPrefillChunk;        // rows per prefill chunk while others decode; 0 = auto (fitted, see chunk_done)
    std::uint32_t prefill_overlap_rows = 1024;  // largest chunk on the prefill stream (overlap); its scratch is sized to it
    bool prefill_overlap = false;               // STRIX_QRTX_PREFILL_OVERLAP=1: chunks on a second stream beside the steps
    bool prefill_poll = false;                  // STRIX_QRTX_PREFILL_POLL=1 (overlap): decode steps keep running until the chunk
                                                // completes (cudaEventQuery), then it joins at the next step boundary
    double prefill_auto_k = 1.0;                // auto: target chunk time = k decode steps
    std::string cohort_depth = "fair";
    std::uint32_t slot_margin_mib = 2048;       // free VRAM that must remain after a new slot's session
    bool print_effective_config = false;        // resolve (GGUF header + live card/host numbers), print, exit: no model load
    // --http-anthropic-thinking-budget enforce|note (as the HIP server): Anthropic thinking.budget_tokens becomes the
    // request's thinking budget (enforce) or is noted as not enforced (note, default). strix.thinking_policy requests
    // are always enforced (the shared selection over the verified rows' argmax).
    bool anthropic_thinking_budget_enforce = false;
    cuda_qwen_serve::SessionPolicy session;    // per-request session capacity (one resolver for both serve paths)
};

Options parse(int argc, char** argv) {
    Options o;
    std::optional<std::uint64_t> intermediate_limit;
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_PREFIX_CACHE")) o.prefix.enabled = v[0] != '0';
    if (const char* v = strix::envcfg::text("STRIX_QRTX_REPLY_CACHE")) o.prefix.reply = v[0] != '0';
    qo::Request request;  // common engine + profile options; serve differences are named in resolve()
    request.inputs.regime = strix::profile::startup_prefill_regime();  // no request length or admitted device yet
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_HTTP_SLOTS")) o.http_slots = static_cast<std::uint32_t>(std::stoul(v));
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_SLOT_MARGIN_MIB")) o.slot_margin_mib = static_cast<std::uint32_t>(std::stoul(v));
    strix::residency::CliOptions residency_cli;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        const auto mib = [&]() -> std::uint64_t {
            const auto value = next();
            std::size_t end = 0;
            if (value.empty() || value[0] == '-') throw std::invalid_argument(a + " requires nonnegative MiB");
            const auto n = std::stoull(value, &end);
            if (end != value.size() || n > (std::numeric_limits<std::uint64_t>::max() >> 21U))
                throw std::invalid_argument(a + " budget out of range");
            return n << 20U;
        };
        const auto cache_count = [&]() -> std::uint32_t {
            const auto value = next();
            std::size_t end = 0;
            if (value.empty() || value[0] == '-') throw std::invalid_argument(a + " requires nonnegative tokens");
            const auto count = std::stoull(value, &end);
            if (end != value.size() || count > UINT32_MAX) throw std::invalid_argument(a + " token count out of range");
            return static_cast<std::uint32_t>(count);
        };
        if (qo::take(argc, argv, i, request)) continue;
        if (a == "--prefix-cache") {
            const auto value = next();
            if (value != "on" && value != "off") throw std::invalid_argument("--prefix-cache is on or off");
            o.prefix.enabled = value == "on";
        }
        else if (a == "--prefix-cache-block") o.prefix.block = cache_count();
        else if (a == "--prefix-cache-stride") o.prefix.stride = cache_count();
        else if (a == serve::kPrefixIntermediateOption) {
            if (intermediate_limit) throw std::invalid_argument("duplicate --prefix-cache-intermediate-limit");
            intermediate_limit = serve::parse_prefix_intermediate_limit(next());
        }
        else if (a == "--prefix-cache-root") {
            const auto value = next();
            if (value != "on" && value != "off") throw std::invalid_argument("--prefix-cache-root is on or off");
            o.prefix.root = value == "on";
        }
        else if (a == "--prefix-cache-inflight" || a == "--prefill-short-first") {
            const auto value = next();
            if (value != "on" && value != "off") throw std::invalid_argument(a + " is on or off");
            (a == "--prefix-cache-inflight" ? o.prefix_inflight : o.prefill_short_first) = value == "on";
        }
        else if (a == "--prefix-cache-host-mb") o.prefix.host_bytes = mib();
        else if (a == "--reply-cache") {
            const auto value = next();
            if (value != "on" && value != "off") throw std::invalid_argument("--reply-cache is on or off");
            o.prefix.reply = value == "on";
        }
        else if (a == "--reply-cache-mb") o.prefix.reply_bytes = mib();
        else if (a == "--prefix-cache-vram-mb") o.prefix.vram_bytes = mib();
        else if (a == "--bind") o.bind = next();
        else if (a == "--port") o.port = std::stoi(next());
        else if (a == "--api-key-file") o.api_key_file = next();
        else if (a == "--model-id") o.model_id = next();
        else if (a == "--prompt-ids") o.prompt_files.push_back(next());
        else if (a == "--generate") o.generate = cache_count();
        else if (a == "--mtp-depth") o.mtp_depth = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--min-p") {
            const auto value = next();
            std::size_t end = 0;
            const float v = std::stof(value, &end);
            if (end != value.size()) throw std::invalid_argument("--min-p needs a number");
            o.min_p_explicit = v;
        }
        else if (a == "--max-queue") o.max_queue = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--session-granule") o.session.granule = std::stoull(next());
        else if (a == "--session-reserve") {
            const auto v = next();
            if (v != "request" && v != "max") throw std::invalid_argument("--session-reserve request|max");
            o.session.per_request = v == "request";
        }
        else if (a == "--http-slots") o.http_slots = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--prefill-chunk") { const auto v = next(); o.prefill_chunk = v == "auto" ? 0U : static_cast<std::uint32_t>(std::stoul(v)); }
        else if (a == "--prefill-overlap-rows") o.prefill_overlap_rows = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--admit-grace-ms") o.admit_grace_ms = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--cohort-depth") o.cohort_depth = next();
        else if (a == "--http-anthropic-thinking-budget") {
            const auto v = next();
            if (v != "enforce" && v != "note") throw std::invalid_argument("--http-anthropic-thinking-budget requires enforce|note");
            o.anthropic_thinking_budget_enforce = v == "enforce";
        }
        else if (strix::residency::consume_cli_arg(a, next, residency_cli)) {}
        else if (a == "--slot-margin-mib") o.slot_margin_mib = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--vision") o.vision = next();
        else if (a == "--vision-tensor-cores") o.vision_tensor_cores = true;
        else if (a == "--vision-prepare") o.vision_prepare = true;
        else if (a == "--dflash") o.dflash_dir = next();
        else if (a == "--dflash-tap") {
            const auto v = next();
            if (v != "block-input" && v != "stream0" && v != "mean")
                throw std::invalid_argument("--dflash-tap requires block-input, stream0 or mean");
            o.dflash_tap = v;
        }
        else if (a == "--dflash-block") {
            const auto v = static_cast<std::uint32_t>(qo::number(a, next()));
            if (v < 2U) throw std::invalid_argument("--dflash-block must be >= 2");
            o.dflash_block = v;
        }
        else throw std::invalid_argument("unknown option " + a);
    }
    if (o.dflash_dir.empty() && (!o.dflash_tap.empty() || o.dflash_block != 0U))
        throw std::invalid_argument("--dflash-tap / --dflash-block require --dflash DIR");
    if (o.mtp_depth == 0 && request.engine.mtp_sidecar_gguf.empty()) request.no_mtp = true;
    request.auto_mtp = cuda_qwen_serve::should_enable_auto_mtp(request.no_mtp, o.mtp_depth) && request.auto_mtp;
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_COHORT"); v && v[0] == '0') o.http_slots = 1;
    if (o.http_slots == 0) throw std::invalid_argument("--http-slots must be >= 1");
    const auto resolved = [&] {
        try {
            return qo::resolve(request, qo::Entry::serve);
        } catch (const strix::session::Qwen4DrafterRefusal&) {
            // Under --dflash without a companion MTP sidecar beside the model, fall back cleanly to
            // DFlash-2 + ContextDraft lookup rather than refusing startup.
            if (o.dflash_dir.empty() || !request.engine.mtp_sidecar_gguf.empty()) throw;
            request.auto_mtp = false;
            request.no_mtp = true;
            return qo::resolve(request, qo::Entry::serve);
        }
    }();
    o.engine = resolved.config;
    o.resolved_profile = resolved.resolution.profile;
    {
        // The draft min-p is keyed on the resolved sidecar's SHA-256 (the same registry profile as HIP), read through
        // the profile's CUDA column (the legacy 0.7 until an RTX receipt qualifies another value).
        const auto* profile = strix::session::mtp_drafter_profile_of(o.engine.mtp_sidecar_gguf);
        const auto r = strix::resolve_mtp_draft_min_probability(o.min_p_explicit, profile, strix::MtpDraftBackend::cuda);
        o.min_p = r.value;
        o.min_p_source = r.source;
        o.min_p_profile = profile != nullptr ? profile->name : std::string_view("none");
    }
    if (!request.print_effective_config) {
        for (const auto& n : resolved.resolution.notices()) std::cerr << n << std::endl;
        std::cerr << "strix-cuda-qwen-serve: arithmetic " << resolved.contract << std::endl;
    }
    if (request.print_effective_config) {
        auto config = serve::parse_json(qo::effective_config_json(resolved));
        if (!o.engine.model_gguf.empty()) {
            const auto admission = strix::qwen_packs::admit_model(o.engine.model_gguf,
                strix::qwen_packs::expert_arithmetic_name(o.engine.expert_arithmetic));
            config.set("weight_pack", strix::weight_pack::to_json(admission));
            if (const auto ple_projection = strix::qwen_packs::read_model_ple_projection_label(o.engine.model_gguf);
                ple_projection.labelled) {
                auto label = serve::Json::object();
                label.set("label", ple_projection.label);
                label.set("pairs", static_cast<std::uint64_t>(ple_projection.pairs));
                label.set("refused", strix::qwen_packs::ple_projection_refusal(
                                         ple_projection, {!o.engine.turbo_namespace.empty(), false}));
                config.set("ple_projection_pack", std::move(label));
            }
        }
        o.effective_config = config.dump();
    }
    o.engine.residency = strix::residency::finish_cli(residency_cli);  // flags win over STRIX_EXPERT_RESIDENCY / STRIX_VRAM_BUDGET_GIB
    o.print_effective_config = request.print_effective_config;
    if (o.generate && (o.prompt_files.empty() || *o.generate == 0U))
        throw std::invalid_argument("--generate requires --prompt-ids and a positive token count");
    if (o.prompt_files.size() > o.max_queue)
        throw std::invalid_argument("--prompt-ids count exceeds --max-queue");
    if (const char* v = strix::envcfg::text("STRIX_QRTX_SESSION_RESERVE")) o.session.per_request = std::string(v) != "max";
    if (const int g = strix::envcfg::integer("STRIX_QRTX_SESSION_GRANULE", 0); g > 0) o.session.granule = static_cast<std::uint64_t>(g);
    if (o.session.granule == 0) throw std::invalid_argument("--session-granule must be >= 1");
    o.session.max_positions = o.engine.max_positions;
    o.engine.session_positions = static_cast<std::uint32_t>(cuda_qwen_serve::initial_positions(o.session));
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_PREFILL_OVERLAP")) o.prefill_overlap = v[0] == '1';
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_PREFILL_POLL")) o.prefill_poll = v[0] == '1';
    if (const char* v = ::strix::levers::raw("STRIX_QRTX_PREFILL_AUTO_K")) o.prefill_auto_k = std::stod(v);
    if (!(o.prefill_auto_k > 0)) throw std::invalid_argument("STRIX_QRTX_PREFILL_AUTO_K must be > 0");
    if (o.prefill_overlap_rows < 16) throw std::invalid_argument("--prefill-overlap-rows must be >= 16");
    if (o.cohort_depth != "fair" && o.cohort_depth != "max") throw std::invalid_argument("--cohort-depth is fair or max");
    px::validate_block(o.prefix.block);
    if (o.prefix.stride && o.prefix.stride % o.prefix.block)
        throw std::invalid_argument("--prefix-cache-stride must be 0 or a multiple of --prefix-cache-block");
    o.prefix.max_intermediate = intermediate_limit ? intermediate_limit : serve::prefix_intermediate_limit();
    return o;
}

// Adapter for an already-prefilled session on the serialized serve route.
class QwenGreedyLane final : public serve::CohortBackend, public sp::ChainDrafter {
public:
    QwenGreedyLane(qp::Prefill& engine, std::uint64_t pos, std::uint32_t depth, float min_p, bool copy,
                   std::optional<qp::SessionId> slot = {})
        : engine_(engine), position_(pos), depth_(depth), min_p_(min_p), copy_(copy), slot_(slot) {}
    void resume(std::uint64_t position) { position_ = position; }

    [[nodiscard]] std::uint32_t lanes() const override { return 1U; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return qc::kWindowRows; }
    [[nodiscard]] std::uint32_t max_positions() const override { return engine_.max_positions(); }
    void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {
        throw std::logic_error("serialized Qwen lane expects a prefilled session");
    }
    void release(std::uint32_t) override {}
    void verify(std::span<const serve::CohortGroup>, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        auto result = slot_
            ? std::move(engine_.verify_cohort({{*slot_, tokens.data(), static_cast<std::uint32_t>(tokens.size()), position_}}).front())
            : engine_.verify(tokens.data(), static_cast<std::uint32_t>(tokens.size()), position_);
        if (!result.ok) {
            engine_.commit_cohort({0U});
            throw std::runtime_error(result.error);
        }
        if (result.argmax.size() < top.size()) throw std::logic_error("Qwen verify returned too few rows");
        std::copy_n(result.argmax.begin(), top.size(), top.begin());
        next_ = std::move(result.argmax);
    }
    void commit(std::span<const std::uint32_t> keep) override {
        if (slot_) engine_.commit_cohort({keep.front()});
        else engine_.commit(keep.front());
        position_ += keep.front();
        pending_ = next_[keep.front() - 1U];
        const auto session = slot_.value_or(0);
        if (depth_ != 0U && engine_.mtp_deferred(session)) engine_.mtp_settle(session);
    }

    [[nodiscard]] sp::ChainDrafter* lane_chain_drafter(std::uint32_t, std::uint32_t anchor, std::uint64_t) override {
        pending_ = anchor;
        return depth_ ? this : nullptr;
    }
    [[nodiscard]] std::vector<sp::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                           std::uint64_t position) override {
        return sp::bind_declared_arms(qx::kDrafterArms,
            [&](std::string_view name) { return name == "mtp" ? lane_chain_drafter(lane, anchor, position) : nullptr; });
    }
    void tune_lane_speculation(sp::BlockConfig& config) const override {
        config.copy = copy_;
        config.chain_max_k = std::max(depth_, 1U);
    }
    // Keep the lane's selector and history across rounds. Only the current chain is capped.
    void plan_draft(std::uint32_t depth, float min_p) {
        draft_limit_ = std::min(depth_, depth);
        min_p_ = min_p;
        drafted_ = 0;
    }
    [[nodiscard]] std::uint32_t drafted() const { return drafted_; }
    void draft(std::span<const std::uint32_t>, std::uint32_t depth, std::vector<std::uint32_t>& out) override {
        out.clear();
        const auto session = slot_.value_or(0);
        depth = std::min(depth, draft_limit_);
        if (depth && !engine_.mtp_deferred(session)) out = engine_.draft(session, pending_, depth, min_p_).tokens;
        drafted_ = static_cast<std::uint32_t>(out.size());
    }
    void accept(std::span<const std::uint32_t>) override {}  // the engine advances the draft context at target commit

private:
    qp::Prefill& engine_;
    std::uint64_t position_;
    std::uint32_t depth_, pending_ = 0, draft_limit_ = depth_, drafted_ = 0;
    float min_p_;
    bool copy_;
    std::optional<qp::SessionId> slot_;
    std::vector<std::uint32_t> next_;
};

std::string read_key(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read --api-key-file");
    std::string key;
    std::getline(f, key);
    while (!key.empty() && (key.back() == '\r' || key.back() == ' ')) key.pop_back();
    return key;
}

std::array<std::uint8_t, 32> image_axis() {
#if defined(STRIX_QWEN_VISION_SERVE)
    return strix::qwen_vision::qwen4_rotary_axis();
#else
    return {};
#endif
}
std::uint64_t image_pool_group() {
#if defined(STRIX_QWEN_VISION_SERVE)
    return strix::qwen_vision::qwen4_pool_group();
#else
    return 1;
#endif
}
// The image prompt plan of a request with image parts (empty for text). Rejections come back as GenerationRequestError
// (400): an invalid image prompt, or a build without the vision serving libraries. On success job.prompt holds the
// vocabulary ids (the same count as the virtual ids).
strix::vision::ImagePromptPlan plan_request_image(serve::GenerationJob& job, serve::GenerationStats& st, std::uint64_t context) {
    strix::vision::ImagePromptPlan plan;
    if (!job.embeds) return plan;
#if defined(STRIX_QWEN_VISION_SERVE)
    try {
        plan = strix::vision::plan_image_prompt(job.prompt, job.embeds, strix::qwen_vision::qwen4_image_prompt_binding(), context);
    } catch (const std::invalid_argument& ex) {
        st.error_status = 400; st.error_code = "invalid_request_error";
        throw serve::GenerationRequestError(st, ex.what());
    }
    job.prompt = plan.tokens;
#else
    (void)context;
    st.error_status = 400; st.error_code = "invalid_request_error";
    throw serve::GenerationRequestError(st, "image input is not built into this server");
#endif
    return plan;
}

// Device bytes an image prompt's hooks allocate on its session (Prefill::image_bytes; 0 for a text prompt). Admission
// adds them to the margin of a new or re-sized session and checks them against the free memory on a reused one, so an
// image request that does not fit waits or is declined; text admission is unchanged (0 bytes).
std::uint64_t image_prompt_bytes(const qp::Prefill& e, const strix::vision::ImagePromptPlan& plan) {
    return plan.empty() ? 0U : e.image_bytes(plan.image_rows(), !plan.positions.empty());
}
bool image_fits(std::uint64_t free, std::uint64_t margin, std::uint64_t image) {
    return image == 0 || (free >= margin && free - margin >= image);
}

// DFlash-2 resident block drafter binding for CUDA Qwen serving (--dflash DIR). Owns a dedicated non-blocking
// CUDA stream (required for STRIX_DFLASH_GRAPH=1 capture/replay), lends token_embd.weight and output.weight in place
// from Prefill, and implements qp::TapObserver to capture strictly live target rows into PostMixState.
#if defined(STRIX_QWEN_CUDA_DFLASH)
class CudaQwenDflash final : public qp::TapObserver {
public:
    CudaQwenDflash(qp::Prefill& engine, const Options& o)
        : hidden_(engine.hidden_size()), streams_(engine.stream_count()) {
        const auto err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("--dflash: create drafter stream: ") + cudaGetErrorString(err));
        try {
            std::string_view tap_name = o.dflash_tap;
            if (tap_name.empty() && qx::kShape.name == strix::model_data::qwen4_35b_a3b::name)
                tap_name = strix::model_data::qwen4_35b_a3b::drafter::policy::block_drafter_tap;
            sp::TargetTapPoint point = sp::TargetTapPoint::post_mix_stream0;
            if (tap_name == "block-input") point = sp::TargetTapPoint::block_input;
            else if (tap_name == "mean") point = sp::TargetTapPoint::post_mix_stream_mean;

            const auto embed = engine.embed_table();
            const auto head = engine.head_table();
            sp::dflash::PostMixDrafterBinding b;
            b.directory = o.dflash_dir;
            b.tier = o.resolved_profile;
            b.schedule = strix::profile::drafter::post_mix_schedule(b.tier, false);
            b.hidden = hidden_;
            b.streams = streams_;
            b.target_layers = engine.layer_count();
            b.vocab = engine.vocab_size();
            b.max_positions = engine.max_positions();
            b.tap_point = point;
            b.embed = embed.data;
            b.embed_rows = embed.rows;
            b.embed_ggml_type = embed.ggml_type;
            b.head_table = head.data;
            b.head_ggml_type = head.ggml_type;
            b.stream = stream_;
            if (qx::kShape.name == strix::model_data::qwen4_35b_a3b::name) {
                namespace policy = strix::model_data::qwen4_35b_a3b::drafter::policy::block_shortlist;
                b.shortlist.vocab = b.vocab;
                b.shortlist.static_rows = static_cast<std::uint32_t>(policy::static_rows);
                b.shortlist.dynamic_rows = static_cast<std::uint32_t>(policy::dynamic_rows);
                b.shortlist.control[0] = {static_cast<std::uint32_t>(policy::control_begin),
                                          static_cast<std::uint32_t>(policy::control_end)};
                b.shortlist.control_ranges = 1U;
                b.pressure = {static_cast<unsigned>(policy::miss_window), static_cast<unsigned>(policy::miss_trigger)};
                b.shortlist_default = policy::default_on;
            }
            const std::uint32_t route_cap = std::min<std::uint32_t>(
                o.dflash_block != 0U ? o.dflash_block : qc::kWindowRows,
                std::min<std::uint32_t>(engine.window_capacity(),
                    static_cast<std::uint32_t>(sp::OnlineStepCostModel::kMaxWidthBuckets)));
            const bool width_adapt = strix::mtp_external_width_adapt_default();
            const char* const burst_control = strix::levers::raw("STRIX_MTP_BURST_DEPTH");
            const bool burst_off = burst_control != nullptr && std::string_view(burst_control) == "0";
            const bool burst_on = burst_control != nullptr && std::string_view(burst_control) != "0";
            if (qx::kShape.name == strix::model_data::qwen4_35b_a3b::name && route_cap >= 2U) {
                namespace burst = strix::model_data::qwen4_35b_a3b::drafter::policy::burst;
                sp::dflash::WidthPlannerConfig cfg;
                cfg.block = std::min<std::uint32_t>({static_cast<std::uint32_t>(burst::max_block), route_cap, sp::kVerifyOptMaxBlock});
                cfg.lanes = 1U;
                cfg.solo_verify_rows = cfg.block;
                cfg.max_total_rows = route_cap;
                cfg.context_block_tokens = static_cast<std::uint32_t>(burst::context_block_tokens);
                cfg.burst.b8_to_b16_promote = static_cast<std::uint32_t>(burst::b8_to_b16_promote);
                cfg.burst.b16_hold_min = static_cast<std::uint32_t>(burst::b16_hold_min);
                cfg.burst.b4_enter_ema = burst::b4_enter_ema;
                cfg.burst.b4_recover_min = static_cast<std::uint32_t>(burst::b4_recover_min);
                cfg.burst.ema_alpha = burst::ema_alpha;
                cfg.burst.initial_ema = burst::initial_ema;
                cfg.micro_tree.max_total_rows = cfg.block;
                cfg.micro_tree.min_free_rows = cfg.block;
                cfg.micro_tree.max_branch_rows = cfg.block;
                cfg.micro_tree.max_log_margin = 1.0;
                cfg.micro_tree.min_top2_mass = 1.0;
                cfg.cost.ema_alpha = burst::cost_ema_alpha;
                cfg.cost.width_bucket_count = route_cap;
                for (std::uint32_t rows = 1U; rows <= route_cap; ++rows) cfg.cost.width_buckets[rows - 1U] = rows;
                constexpr std::size_t n_anchors = sizeof(burst::cost_ctx_anchors) / sizeof(burst::cost_ctx_anchors[0]);
                cfg.cost.ctx_anchor_count = n_anchors;
                for (std::size_t i = 0; i < n_anchors; ++i)
                    cfg.cost.ctx_anchors[i] = static_cast<std::uint32_t>(burst::cost_ctx_anchors[i]);
                cfg.cost.shape_base_ms = burst::cost_shape[0];
                cfg.cost.shape_per_row_ms = burst::cost_shape[1];
                cfg.cost.shape_per_ctx_block_ms = burst::cost_shape[2];
                cfg.cost.draft_ms = burst::cost_shape[3];
                cfg.cost.overhead_ms = burst::cost_shape[4];
                cfg.survival.tail_step_slope = burst::tail_step_slope;
                b.width_planner = cfg;
                b.pass_max_block = static_cast<std::uint32_t>(burst::max_block);
                b.width_adapt = width_adapt;
                b.width_cut = burst_on || (width_adapt && !burst_off);
                b.pass_carry = b.width_adapt && !burst_off && strix::mtp_external_pass_carry_default();
            }
            drafter_ = std::make_unique<sp::dflash::PostMixDrafter>(b);
            proposer_ = drafter_->block_proposer();
            // The serve route selects among ContextDraft copy-first, DFlash-2, and MTP externally;
            // keep burst gears + logistic width_cut active without SourceArbiter misattributing
            // copy-first / wide-copy cycles to MTP and shutting off DFlash-2.
            if (b.width_adapt) (void)proposer_->sampling(0.0, 0ULL, true);
            const auto& c = drafter_->config();
            const std::uint32_t model_default_cuda =
                qx::kShape.name == strix::model_data::qwen4_35b_a3b::name
                    ? static_cast<std::uint32_t>(
                          strix::model_data::qwen4_35b_a3b::drafter::policy::block_default_rows::cuda)
                    : 0U;
            max_block_ = cuda_qwen_serve::default_dflash_block_rows(
                c.block, engine.window_capacity(), model_default_cuda, b.width_cut, o.dflash_block);
            if (max_block_ < 2U)
                throw std::invalid_argument("--dflash: effective block size must be >= 2");
            std::string taps;
            for (const auto l : c.target_layers) taps += (taps.empty() ? "" : ",") + std::to_string(l);
            std::cerr << "strix-dflash-binding/v1 arm=speculation layers=" << c.layers << " block=" << max_block_
                      << " native_block=" << c.block << " max_candidates=" << (max_block_ - 1U)
                      << " causal=" << (c.causal_block ? 1 : 0) << " taps=" << taps
                      << " tap_point=" << sp::target_tap_point_name(point)
                      << " context_rows=" << drafter_->context_rows()
                      << " embedding=" << sp::dflash::post_mix_table_name(embed.ggml_type) << "-in-place"
                      << " head=" << sp::dflash::post_mix_table_name(head.ggml_type) << "-in-place\n";
            publish_status_snapshot();
        } catch (...) {
            proposer_.reset();
            drafter_.reset();
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
            throw;
        }
    }

    ~CudaQwenDflash() override {
        try {
            if (drafter_) {
                std::cerr << "strix-dflash-speculation/v1 " << drafter_->block_stats().json() << '\n';
                std::cerr << "strix-dflash-head/v1 " << drafter_->head_json()
                          << " block_rows_tapped=" << block_rows_tapped_ << '\n';
            }
        } catch (...) {}
        proposer_.reset();
        drafter_.reset();
        if (stream_) {
            (void)cudaStreamSynchronize(stream_);
            (void)cudaStreamDestroy(stream_);
        }
    }
    CudaQwenDflash(const CudaQwenDflash&) = delete;
    CudaQwenDflash& operator=(const CudaQwenDflash&) = delete;

    [[nodiscard]] bool tap_block_input() const noexcept override {
        return drafter_->tap_point() == sp::TargetTapPoint::block_input;
    }
    [[nodiscard]] bool taps(std::uint32_t layer) const noexcept override { return drafter_->taps(layer); }
    void set_prompt_floor(std::uint64_t prompt_rows) noexcept {
        const std::uint64_t keep = drafter_->context_rows();
        prompt_floor_ = (drafter_->tap_tail() && keep != 0U && prompt_rows > keep) ? (prompt_rows - keep) : 0U;
    }
    void begin_sequence(std::uint64_t prompt_rows) noexcept override {
        set_prompt_floor(prompt_rows);
        proposer_->begin_sequence();
    }
    void capture(std::uint32_t layer, const void* data, std::uint64_t first_position, std::uint32_t rows,
                 unsigned element_bytes, bool block_input, bool is_window, void* producer_stream) override {
        if (rows == 0U) return;
        const std::uint64_t row_bytes = std::uint64_t{hidden_} * (block_input ? 1U : streams_) * element_bytes;
        const auto base = reinterpret_cast<std::uintptr_t>(data);
        if (is_window) {
            for (std::uint32_t r = 0U; r < rows; ++r) {
                drafter_->capture_step_row({layer, first_position + r, base + std::size_t{r} * row_bytes, row_bytes,
                                            element_bytes, 1ULL, producer_stream});
            }
            drafter_->finish_step();
            return;
        }
        const auto plan = sp::dflash::prefill_tap_rows(first_position, rows, drafter_->context_rows(), prompt_floor_);
        if (plan.sequence_start) {
            drafter_->capture_step_row({layer, first_position, base, row_bytes, element_bytes, 1ULL, producer_stream});
            ++block_rows_tapped_;
        }
        for (std::uint32_t r = plan.first; r < rows; ++r) {
            drafter_->capture_step_row({layer, first_position + r, base + std::size_t{r} * row_bytes, row_bytes,
                                        element_bytes, 1ULL, producer_stream});
        }
        drafter_->finish_step();
        block_rows_tapped_ += rows - plan.first;
    }
    void commit_through(std::uint64_t end) override { (void)drafter_->commit_through(end); }
    void rollback(std::uint64_t) noexcept override {
        proposer_->abandoned();
        try { publish_status_snapshot(); } catch (...) {}
    }

    void start_request(std::span<const std::uint32_t> prompt) {
        begin_sequence(prompt.size() > 0U ? prompt.size() - 1U : 0U);
        drafter_->context_tokens(prompt);
        publish_status_snapshot();
    }
    [[nodiscard]] bool propose(std::uint32_t pending, std::uint64_t position, std::uint32_t max_candidates,
                               std::vector<std::uint32_t>& out) {
        out.clear();
        proposal_.clear();
        const auto depth = std::min(max_candidates, max_block_ - 1U);
        if (depth == 0U) return false;
        proposer_->propose(pending, position, depth, proposal_);
        out = proposal_.tokens;
        return !out.empty();
    }
    void committed(const sp::BlockCycle& cycle) {
        proposer_->committed(cycle);
        if (status_wanted_.load(std::memory_order_relaxed) &&
            status_wanted_.exchange(false, std::memory_order_relaxed)) {
            try { publish_status_snapshot(); } catch (...) {}
        }
    }
    void abandoned() noexcept {
        proposer_->abandoned();
        status_wanted_.store(false, std::memory_order_relaxed);
        try { publish_status_snapshot(); } catch (...) {}
    }
    [[nodiscard]] std::uint32_t max_block() const noexcept { return max_block_; }
    [[nodiscard]] std::string status_json() const {
        status_wanted_.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(status_mutex_);
        return status_snapshot_;
    }
    [[nodiscard]] std::string finish_status_json() {
        status_wanted_.store(false, std::memory_order_relaxed);
        try { publish_status_snapshot(); } catch (...) {}
        std::lock_guard<std::mutex> lock(status_mutex_);
        return status_snapshot_;
    }

private:
    void publish_status_snapshot() {
        auto json = std::string("{\"enabled\":true,\"block\":") + std::to_string(max_block_) +
                    ",\"tap_point\":\"" + sp::target_tap_point_name(drafter_->tap_point()) +
                    "\",\"stats\":" + drafter_->block_stats().json() + ",\"head\":" + drafter_->head_json() + "}";
        std::lock_guard<std::mutex> lock(status_mutex_);
        status_snapshot_ = std::move(json);
    }

    std::uint32_t hidden_ = 0U, streams_ = 0U, max_block_ = 2U;
    std::uint64_t prompt_floor_ = 0U, block_rows_tapped_ = 0U;
    cudaStream_t stream_ = nullptr;
    std::unique_ptr<sp::dflash::PostMixDrafter> drafter_;
    std::shared_ptr<sp::BlockProposer> proposer_;
    sp::BlockProposal proposal_;
    mutable std::atomic<bool> status_wanted_{false};
    mutable std::mutex status_mutex_;
    std::string status_snapshot_;
};
#else
class CudaQwenDflash final : public qp::TapObserver {
public:
    [[nodiscard]] bool tap_block_input() const noexcept override { return true; }
    [[nodiscard]] bool taps(std::uint32_t) const noexcept override { return false; }
    void capture(std::uint32_t, const void*, std::uint64_t, std::uint32_t, unsigned, bool, bool, void*) override {}
    void set_prompt_floor(std::uint64_t) noexcept {}
    void begin_sequence(std::uint64_t) noexcept override {}
    void commit_through(std::uint64_t) override {}
    void rollback(std::uint64_t) noexcept override {}
    void start_request(std::span<const std::uint32_t>) {}
    [[nodiscard]] bool propose(std::uint32_t, std::uint64_t, std::uint32_t, std::vector<std::uint32_t>&) { return false; }
    void committed(const sp::BlockCycle&) {}
    void abandoned() noexcept {}
    [[nodiscard]] std::uint32_t max_block() const noexcept { return 1U; }
    [[nodiscard]] std::string status_json() const { return "{\"enabled\":false}"; }
    [[nodiscard]] std::string finish_status_json() { return "{\"enabled\":false}"; }
};
#endif

struct ScopedTapAttach {
    qp::Prefill& engine;
    qp::SessionId session;
    bool active = false;
    ScopedTapAttach(qp::Prefill& e, qp::SessionId s, qp::TapObserver* obs) : engine(e), session(s), active(obs != nullptr) {
        if (active) engine.set_tap_observer(session, obs);
    }
    ~ScopedTapAttach() {
        if (active) {
            try { engine.set_tap_observer(session, nullptr); } catch (...) {}
        }
    }
    ScopedTapAttach(const ScopedTapAttach&) = delete;
    ScopedTapAttach& operator=(const ScopedTapAttach&) = delete;
};

class CudaQwenEngine final : public serve::GenerationEngine {
public:
    CudaQwenEngine(qp::Prefill& engine, const Options& o, px::Cache& cache, serve::ArgmaxConstraintRequests& constraints,
                   CudaQwenDflash* dflash = nullptr)
        : e_(engine), o_(o), cache_(cache), constraints_(constraints), dflash_(dflash) {}

    serve::GenerationStats generate(serve::GenerationJob& job) override {
        serve::GenerationStats st;
        st.prompt_tokens = job.prompt.size();
        // Image prompts (--vision): the virtual ids resolve to vocabulary ids and the shared CUDA image hooks (rows
        // splice, per-row rotary) live for this request only. The prefix cache keys an image prompt by
        // vision::image_cache_key (image digest and positions mixed into every row before the native rows), so it
        // shares a prefix only with the same images at the same positions and never with a text prompt.
        const strix::vision::ImagePromptPlan image_plan = plan_request_image(job, st, o_.engine.max_positions);
        std::vector<std::uint32_t> image_key;
        if (!image_plan.empty()) image_key = strix::vision::image_cache_key(image_plan);
        const std::vector<std::uint32_t>& cache_key = image_plan.empty() ? job.prompt : image_key;
        std::optional<strix::TokenSampler> sampler;
        if (job.sampling.temperature != 0.0 || job.sampling.history) {
            if (!supports_sampling()) {
                st.error_status = 400; st.error_code = "invalid_request_error";
                throw serve::GenerationRequestError(st, "temperature: sampling is unavailable in this build");
            }
            if (const auto* field = unsupported_sampled_field(job, false)) {
                st.error_status = 400; st.error_code = "invalid_request_error";
                throw serve::GenerationRequestError(st, std::string(field) + " is unavailable with sampling");
            }
            sampler = kSampling.make(job, o_.sampler_options);
            st.sampling = "sampling-v1";
        }
        // A request policy (thinking budget): selected on the host from each verified row's argmax (shared
        // select_greedy_window); null = the plain greedy rule below, unchanged.
        std::shared_ptr<serve::ConstraintSelection> selection;
        std::unique_ptr<strix::MtpSelectionTransaction> transaction;
        if (job.constraint) {
            try { selection = constraints_.make(job.constraint); }
            catch (const std::invalid_argument& ex) {
                st.error_status = 400; st.error_code = "unsupported_constraint";
                throw serve::GenerationRequestError(st, ex.what());
            }
            transaction = selection->window_transaction();
        }
        const auto t0 = Clock::now();
        const std::uint64_t n = job.prompt.size();
        const std::uint64_t cap = o_.engine.max_positions;
        if (n < 2) throw serve::GenerationRequestError(st, "prompt needs at least 2 tokens");
        if (n >= cap) { st.error_status = 400; st.error_code = "context_length_exceeded"; throw serve::GenerationRequestError(st, "prompt longer than the context"); }
        {
            // the same resolver and planner as the cohort admission (one slot: session 0, pinned)
            const auto need = cuda_qwen_serve::request_positions(o_.session, n, job.max_tokens);
            std::size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess) { (void)cudaGetLastError(); free = 0; }
            const std::vector<serve::SlotSession> one{{false, true, true, e_.capacity(0), e_.session_bytes(0)}};
            const std::uint64_t margin = std::uint64_t{o_.slot_margin_mib} << 20U;
            const std::uint64_t image = image_prompt_bytes(e_, image_plan);
            auto plan = serve::plan_admission(one, need, [&](std::uint64_t p) { return e_.session_bytes_at(p); }, free,
                                              margin + image);
            if (plan.action == serve::AdmitAction::reuse && !image_fits(free, margin, image)) {
                plan.action = serve::AdmitAction::reject;
                plan.why = "image prompt hooks need " + std::to_string(image >> 20U) + " MiB above the margin";
            }
            if (plan.action == serve::AdmitAction::resize) e_.reserve_session(0, need);
            else if (plan.action != serve::AdmitAction::reuse) {
                st.error_status = 503;
                st.error_code = "insufficient_device_memory";
                throw serve::GenerationRequestError(st, "request does not fit device memory: " + plan.why);
            }
        }
        // bound after admission counted its bytes; cleared when the request ends
        const qp::ScopedImagePrompt image_scope(e_, image_plan, image_axis(), image_pool_group());
        const bool use_dflash = dflash_ != nullptr && !sampler && qc::speculation_enabled();
        const ScopedTapAttach dflash_scope(e_, 0, use_dflash ? dflash_ : nullptr);
        if (use_dflash) dflash_->start_request(job.prompt);
        if (job.on_progress) job.on_progress({serve::GenerationPhase::prefill, 0, 0, n});
        double prefix_restore_ms = 0, prefix_capture_ms = 0;
        if (!cache_.enabled()) e_.run(job.prompt, n - 1, [](const qp::Piece&) {});
        else {
            auto prefilled = cache_.restore(e_, 0, cache_key, prefix_restore_ms);
            st.cached_tokens = prefilled;
            const auto points = cache_.plan(job, prefilled);
            while (prefilled < n - 1) {
                const auto rows = px::clip_chunk(prefilled, UINT32_MAX, points.stops);
                prefilled = e_.prefill_chunk(0, job.prompt, n - 1, prefilled, rows);
                if (job.cache_retention != serve::CacheRetention::no_store && points.publishes(prefilled))
                    prefix_capture_ms += cache_.capture(e_, 0, cache_key, prefilled, points.intermediate(prefilled));
            }
        }
        const auto t1 = Clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (job.on_progress) job.on_progress({serve::GenerationPhase::decode, n, 0, n});
        // The greedy draft verifier cannot accept drafts losslessly for a sampled request.
        const bool mtp = qc::speculation_enabled() && !sampler && !o_.engine.mtp_sidecar_gguf.empty() && o_.mtp_depth > 0;
        std::uint32_t depth = o_.mtp_depth;
        if (job.draft_depth_max) depth = std::min(depth, job.draft_depth_max);
        std::uint32_t pending = job.prompt[n - 1];
        std::uint64_t pos = n - 1;
        st.finish = "length";
        bool first = true;
        std::vector<std::uint32_t> emitted;
        const auto deliver = [&](std::span<const std::uint32_t> verified) {
            std::vector<std::uint32_t> out;
            bool stopped = false;
            for (const auto id : verified) {
                if (st.generated_tokens + out.size() == job.max_tokens) break;
                out.push_back(id);
                if (std::find(job.stop_tokens.begin(), job.stop_tokens.end(), id) != job.stop_tokens.end()) {
                    stopped = true;
                    break;
                }
            }
            if (first && job.observed) st.first_token_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            first = false;
            st.generated_tokens += out.size();
            emitted.insert(emitted.end(), out.begin(), out.end());
            if (job.on_tokens && !job.on_tokens(out)) { st.finish = "cancelled"; return false; }
            if (stopped) { st.finish = "stop"; return false; }
            return true;
        };
        const bool copy = qc::speculation_enabled() && job.ngram_draft.value_or(qc::context_mode_default() != qc::ContextMode::off);
        const qc::ContextMode ctx_mode = !job.ngram_draft ? qc::context_mode_default()
            : !*job.ngram_draft ? qc::ContextMode::off
            : qc::context_mode_default() != qc::ContextMode::off ? qc::context_mode_default() : qc::ContextMode::first;
        std::unique_ptr<qc::ContextDraft> dflash_ctx;
        if (use_dflash && cuda_qwen_serve::should_build_context_draft(
                sampler.has_value(), qc::speculation_enabled(), ctx_mode != qc::ContextMode::off)) {
            dflash_ctx = std::make_unique<qc::ContextDraft>(ctx_mode);
            dflash_ctx->drafter.reset(std::span<const std::uint32_t>(job.prompt.data(), n - 1));
        }
        QwenGreedyLane lane(e_, pos, mtp ? std::min(depth, qc::kWindowRows - 1U) : 0U, o_.min_p, copy);
        std::optional<serve::LaneSpeculator> speculator;
        serve::CohortConfig::LaneSpeculation lane_config;
        if (!use_dflash && !sampler && !transaction && (mtp || copy)) {
            speculator.emplace(lane, 0U, lane_config, lane.rows_per_forward());
            speculator->start(pending, job.prompt);
        }
        // Measured-cost depth controller (STRIX_MTP_CONTROLLER=depth, shared with the HIP engine): picks the draft depth
        // and the verified rows per window; committed ids are unchanged (greedy verify, row-count invariant).
        strix::MtpDepthHost dh(o_.mtp_depth, o_.min_p, mtp && strix::mtp_depth_controller_enabled());
        while (st.generated_tokens < job.max_tokens) {
            if (pos + 1 >= cap) { st.finish = "context"; break; }
            if (speculator) {
                sp::StepParams params;
                params.remaining = params.max_rows = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>({cap - pos, job.max_tokens - st.generated_tokens, lane.rows_per_forward()}));
                params.context = pos;
                if (job.stop_tokens.size() == 1U) params.eos = job.stop_tokens.front();
                std::vector<std::uint32_t> out;
                const auto record = speculator->step(out, params);
                if (out.empty()) throw std::logic_error("Qwen lane verify emitted no token");
                ++st.cycles;
                st.proposed += record.proposed;
                st.accepted += record.accepted;
                pos += out.size();
                if (!deliver(out)) break;
                continue;
            }
            const auto tw = Clock::now();
            std::vector<std::uint32_t> rows{pending};
            std::vector<float> probs;
            bool dflash_proposed = false;
            bool copy_first = false;
            std::uint32_t model_prefix = 0U;
            // Config::defer_prompt_mtp: the prompt's MTP rows are not computed yet; they only feed drafts, so this step
            // verifies the pending token alone and enqueues them after the verify
            const bool defer_step = mtp && e_.mtp_deferred(0);
            const auto dflash_budget = use_dflash
                ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                      {cap - pos, job.max_tokens - st.generated_tokens, dflash_rows(job, dflash_->max_block())}))
                : 1U;
            if (dflash_ctx) {
                dflash_ctx->copy_first = false;
                std::vector<std::uint32_t> copy_tokens;
                std::vector<double> acceptance;
                const auto h0 = Clock::now();
                if (dflash_budget <= 1U) {
                    (void)dflash_ctx->drafter.begin_cycle(pending, {}, 0, 0, acceptance, o_.min_p);
                } else {
                    const std::uint32_t max_rows_left = static_cast<std::uint32_t>(std::max<std::uint64_t>(
                        std::min<std::uint64_t>({cap - pos, job.max_tokens - st.generated_tokens,
                                                 e_.window_capacity(), qc::kMaxWindowRows}), 1U));
                    const std::uint32_t req_wide = std::min(job.copy_rows ? job.copy_rows : qc::copy_rows_default(),
                                                            e_.window_capacity());
                    const std::uint32_t wide_rows = qc::clamp_wide_copy_rows(req_wide, max_rows_left);
                    const int sw = qc::copy_wide_switch();
                    const bool wide_on = job.copy_rows ? wide_rows > qc::kWindowRows
                        : sw < 0 ? qc::copy_wide_pays(wide_rows, qc::copy_wide_model()) : sw == 1;
                    bool wide = false;
                    if (wide_on && wide_rows > qc::kWindowRows && dflash_ctx->copy_edit) {
                        copy_tokens = dflash_ctx->drafter.propose_wide(pending, wide_rows - 1U, qc::copy_wide_accept_default());
                        wide = !copy_tokens.empty();
                    }
                    if (!wide) {
                        copy_tokens = dflash_ctx->drafter.begin_copy_cycle(
                            pending, dflash_budget - 1U, acceptance, o_.min_p, dflash_ctx->mtp_expected);
                        if (copy_tokens.size() > dflash_budget - 1U) copy_tokens.resize(dflash_budget - 1U);
                    }
                }
                dflash_ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
                if (!copy_tokens.empty()) {
                    copy_first = true;
                    dflash_ctx->copy_first = true;
                    ++dflash_ctx->copy_first_steps;
                    dflash_ctx->context_rows += copy_tokens.size();
                    rows.insert(rows.end(), copy_tokens.begin(), copy_tokens.end());
                    st.ngram_rows += copy_tokens.size();
                }
            }
            if (use_dflash && !copy_first) {
                if (dflash_budget > 1U) {
                    std::vector<std::uint32_t> cand;
                    dflash_proposed = dflash_->propose(pending, pos, dflash_budget - 1U, cand);
                    if (dflash_proposed) {
                        rows.insert(rows.end(), cand.begin(), cand.end());
                        model_prefix = static_cast<std::uint32_t>(cand.size());
                        st.proposed += cand.size();
                    }
                }
            }
            if (!copy_first && !dflash_proposed && mtp && !defer_step) {
                const std::uint32_t want = dh.on() ? dh.plan(depth) : depth;
                const auto td = Clock::now();
                const auto d = e_.draft(pending, want, dh.on() ? dh.min_p() : o_.min_p);
                if (dh.on()) {
                    dh.note_draft(want,
                                  std::chrono::duration<double, std::milli>(Clock::now() - td).count());
                    probs = d.probability;
                    if (probs.size() > d.tokens.size()) probs.resize(d.tokens.size());
                }
                rows.insert(rows.end(), d.tokens.begin(), d.tokens.end());
                model_prefix = static_cast<std::uint32_t>(d.tokens.size());
                st.proposed += d.tokens.size();
            }
            if (dflash_ctx && !copy_first && dflash_budget > 1U) {
                const auto draft_span = std::span<const std::uint32_t>(rows).subspan(1);
                std::vector<double> acceptance;
                const auto h0 = Clock::now();
                auto ext = dflash_ctx->drafter.begin_cycle(
                    pending, draft_span, draft_span.size(), dflash_budget - 1U, acceptance, o_.min_p, 0.0);
                if (!dflash_ctx->deliver_extension) { dflash_ctx->drafter.discard_selection(); ext.clear(); }
                dflash_ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
                if (!ext.empty()) {
                    const std::size_t kept = std::min<std::size_t>(dflash_ctx->drafter.kept_drafts(), draft_span.size());
                    if (kept < draft_span.size()) st.proposed -= draft_span.size() - kept;
                    rows.resize(1U + kept);
                    for (std::size_t idx = 0; idx < ext.size() && rows.size() < dflash_budget; ++idx) rows.push_back(ext[idx]);
                    const std::size_t added = (rows.size() - 1U) - kept;
                    ++dflash_ctx->extended_steps;
                    dflash_ctx->context_rows += added;
                    st.ngram_rows += added;
                    model_prefix = static_cast<std::uint32_t>(kept);
                }
            }
            const auto room = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows.size(), cap - pos));
            rows.resize(room);
            bool selected = false;
            if (!copy_first && !dflash_proposed && dh.on() && !defer_step) {
                probs.resize(std::min<std::size_t>(probs.size(), rows.size() - 1));
                if (probs.size() + 1 == rows.size()) {
                    const auto before = rows.size();
                    rows.resize(dh.select(probs));
                    st.proposed -= before - rows.size();
                    model_prefix = static_cast<std::uint32_t>(rows.size() - 1U);
                    selected = true;
                }  // 1 = serial step
            }
            const auto r = e_.verify(rows.data(), static_cast<std::uint32_t>(rows.size()), pos, sampler.has_value());
            std::uint32_t keep = 1;
            // The window's tokens: argmax[0, keep), or the request policy's selection (a forced closure ends it).
            std::span<const std::uint32_t> verified(r.argmax.data(), rows.size());
            strix::GreedyWindowSelection chosen;
            std::uint32_t sampled_id = 0;
            if (sampler) {
                try {
                    sampled_id = kSampling.decide(*sampler, r.logits, pos + 1U);
                } catch (...) {
                    e_.commit(0);
                    throw;
                }
                verified = std::span<const std::uint32_t>(&sampled_id, 1U);
            } else if (transaction) {
                try {
                    chosen = strix::select_greedy_window(*transaction, std::span<const std::uint32_t>(rows).subspan(1), verified);
                } catch (const strix::MtpSelectionError& ex) {
                    e_.commit(0);  // undo the window (exact); the request ends with the refusal
                    if (use_dflash) dflash_->abandoned();
                    if (defer_step) e_.mtp_settle(0);
                    st.error_status = 400; st.error_code = "constraint_failure";
                    throw serve::GenerationRequestError(st, ex.what());
                }
                keep = static_cast<std::uint32_t>(chosen.ids.size());
                verified = chosen.ids;
            } else {
                keep += static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(
                    std::span<const std::uint32_t>(rows).subspan(1), verified));
            }
            e_.commit(keep);
            const std::uint32_t verified_drafts = rows.size() > 0U ? static_cast<std::uint32_t>(rows.size() - 1U) : 0U;
            const std::uint32_t model_verified = std::min(model_prefix, verified_drafts);
            const std::uint32_t model_accepted = std::min(model_verified, keep - 1U);
            const std::uint32_t ctx_accepted = (keep - 1U) - model_accepted;
            if (use_dflash) {
                const bool dflash_cycle = dflash_proposed && model_verified > 0U;
                dflash_->committed({pending, pos, verified.first(keep),
                                    dflash_cycle ? model_verified : verified_drafts,
                                    dflash_cycle ? model_accepted : keep - 1U, dflash_cycle});
            }
            if (dflash_ctx) {
                const auto h0 = Clock::now();
                dflash_ctx->drafter.finish_cycle(verified.first(keep), verified_drafts, keep - 1U);
                dflash_ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
                if (verified_drafts > 0U) {
                    dflash_ctx->accept_s = 0.9 * dflash_ctx->accept_s + static_cast<double>(keep - 1U);
                    dflash_ctx->accept_t = 0.9 * dflash_ctx->accept_t +
                        static_cast<double>((keep - 1U) + (keep - 1U < verified_drafts ? 1U : 0U));
                }
                if (dflash_ctx->copy_first) {
                    dflash_ctx->context_accepted += keep - 1U;
                    if (rows.size() > qc::kWindowRows) {
                        ++dflash_ctx->wide_steps;
                        dflash_ctx->wide_rows += verified_drafts;
                        dflash_ctx->wide_accepted += keep - 1U;
                    }
                } else if (dflash_budget > 1U) {
                    dflash_ctx->mtp_expected = dflash_ctx->mtp_expected < 0.0
                        ? static_cast<double>(model_accepted)
                        : 0.75 * dflash_ctx->mtp_expected + 0.25 * static_cast<double>(model_accepted);
                }
            }
            if (chosen.receipt) chosen.receipt->publish();
            if (defer_step) e_.mtp_settle(0);  // no host wait; the next draft reads them in stream order
            if (dh.on()) {
                if (selected) dh.finish(static_cast<std::uint32_t>(rows.size()), keep - 1,
                    std::chrono::duration<double, std::milli>(Clock::now() - tw).count());
                else dh.skip();
            }
            ++st.cycles;
            st.accepted += model_accepted;
            st.ngram_accepted += ctx_accepted;
            pos += keep;
            pending = verified[keep - 1];
            if (!deliver(verified.first(keep))) break;
        }
        st.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
        if (st.finish != "cancelled") cache_.capture_reply(e_, 0, cache_key, emitted);
        char head[200];
        std::snprintf(head, sizeof(head), "{\"engine\":\"cuda-qwen-a8\",\"mtp_depth\":%u,\"tokens_per_cycle\":%.3f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"ids\":[",
                      mtp ? depth : 0U, st.cycles ? static_cast<double>(st.generated_tokens) / static_cast<double>(st.cycles) : 0.0,
                      st.prefill_ms, st.decode_ms);
        std::string extra = head;
        for (std::size_t i = 0; i < emitted.size() && i < 4096; ++i) extra += (i ? "," : "") + std::to_string(emitted[i]);
        extra += ']';
        if (speculator && speculator->selector())
            extra += ",\"speculation_selector\":" + serve::Json(sp::selector_receipt(*speculator->selector())).dump();
        extra += ",\"prefix_cached\":" + std::to_string(st.cached_tokens) + ",\"prefix_restore_ms\":" + std::to_string(prefix_restore_ms)
            + ",\"prefix_capture_ms\":" + std::to_string(prefix_capture_ms) + ",\"draft_chain\":" + e_.draft_stats();
        if (use_dflash) extra += ",\"dflash\":" + dflash_->finish_status_json();
        extra += "}";
        st.engine_extra.emplace_back("rtx", extra);
        if (selection) st.constraint = selection->verdict(st.finish, (mtp || use_dflash) ? "mtp-host" : "serial-host");
        return st;
    }
    [[nodiscard]] std::uint64_t context_tokens() const override { return o_.engine.max_positions; }
    [[nodiscard]] bool supports_sampling() const override { return kSampling.make != nullptr; }

private:
    qp::Prefill& e_;
    const Options& o_;
    px::Cache& cache_;
    serve::ArgmaxConstraintRequests& constraints_;
    CudaQwenDflash* dflash_ = nullptr;
};

// Continuous batching over up to http_slots requests (one engine session each): between scheduler steps it admits
// queued requests into free slots; each step runs one cohort decode step over every decoding request (qc::step: drafts,
// packed windows, greedy acceptance), then one prefill chunk of the oldest request still prefilling (decode first).
// The tokens a request emits, its stop rule and its receipts follow CudaQwenEngine::generate() exactly.
class CohortServer {
public:
    CohortServer(qp::Prefill& engine, const Options& o, serve::GenerationQueue& queue, px::Cache& cache,
                 serve::ArgmaxConstraintRequests& constraints, CudaQwenDflash* dflash = nullptr)
        : e_(engine), o_(o), queue_(queue), cache_(cache), constraints_(constraints), dflash_(dflash) {
        prompt_groups_ = serve::PrefillGroupPolicy::from_env([](const char* name) {
            const auto* value = strix::envcfg::text(name);
            return std::string(value ? value : "");
        }, serve::PrefillGroupPolicy::Mode::automatic, serve::PrefillGroupPolicy::kDefaultMaxRows + 1U);
        const auto tall = e_.prefill_group_capacity(qp::kFixedPrefillGroupRows + 1U);
        const auto width = o_.prefill_chunk != 0U ? o_.prefill_chunk : Options::kDefaultPrefillChunk;
        prompt_groups_ = prompt_groups_.sized_to_pass_if_requested(
            std::min(width, static_cast<std::uint32_t>(tall.rows)));
        serve::report_prefill_group(prompt_groups_, tall, o_.http_slots);
        mtp_ = qc::speculation_enabled() && !o_.engine.mtp_sidecar_gguf.empty() && o_.mtp_depth > 0;
        if (mtp_ && qc::round_cost_enabled()) round_costs_.resize(o.http_slots + 1U);
        dh_ = std::make_unique<strix::MtpDepthHost>(std::min<std::uint32_t>(o_.mtp_depth, qc::kWindowRows - 1U), o_.min_p, mtp_ && strix::mtp_depth_controller_enabled());
        if (o_.prefill_overlap) e_.enable_prefill_overlap(o_.prefill_overlap_rows);
        // slot 0 is the engine's session 0 (re-sized per request, never released); the others get theirs at admission
        for (std::uint32_t i = 0; i < o.http_slots; ++i) {
            slots_.push_back(Slot{});
            slots_.back().has_session = i == 0;
        }
        const auto vr = vram();
        const auto at = [&](std::uint64_t p) { return e_.session_bytes_at(p) >> 20U; };
        std::cerr << "strix-cuda-qwen-serve: VRAM after load " << (vr.first >> 20U) << " MiB free of " << (vr.second >> 20U)
                  << " MiB; sessions " << cuda_qwen_serve::describe(o_.session) << ": " << at(1280) << " MiB at 1280 positions, "
                  << at(o_.engine.max_positions) << " MiB at " << o_.engine.max_positions << "; slot margin " << o_.slot_margin_mib
                  << " MiB; up to " << o_.http_slots << " slots, as many as the free memory holds" << std::endl;
        max_chunk_ = o_.prefill_overlap ? e_.prefill_overlap_rows() : 1024U;
        if (o_.prefill_overlap && o_.prefill_chunk > max_chunk_)
            std::cerr << "strix-cuda-qwen-serve: --prefill-chunk " << o_.prefill_chunk << " capped at " << max_chunk_
                      << " rows (--prefill-overlap-rows) for overlapped chunks" << std::endl;
    }

    void run(bool until_drained = false) {
        using strix::levers::RequestScope;
        const RequestScope scope(*queue_.request_levers(), RequestScope::Layer::startup);
        for (;;) {
            // All survivors have published their step tokens before a released session is reused.
            if (dflash_released_ && !inflight_ && !queue_.stopping()) handoff_dflash();
            if (!dflash_released_ || queue_.stopping()) admit(!until_drained);
            if (until_drained && queue_.drained()) return;
            if (queue_.stopping()) {
                if (inflight_) {  // the chunk in flight completes before its request is finished
                    try { (void)e_.prefill_wait(); } catch (...) {}
                    inflight_ = nullptr;
                }
                for (auto& s : slots_) if (s.job) finish(s, "server shutting down", "cancelled");
                if (held_) {
                    serve::GenerationStats st;
                    st.finish = "cancelled";
                    queue_.finish(*held_, st, "server shutting down");
                    held_.reset();
                }
                return;
            }
            bool any = false;
            for (auto& s : slots_) any = any || s.job.has_value();
            if (!any) continue;  // take() woke for a control request
            // Decode first. Compatible prompt chunks share a synchronous pass after decode. A single chunk can run
            // on the prefill stream while other sessions decode. Wait mode: one decode step, then wait for the chunk. Poll
            // mode: decode steps keep running and the chunk is polled after each; it joins at the next step boundary once
            // complete; the loop blocks on it only when no session can decode.
            auto prefill = inflight_ ? std::vector<Slot*>{} : next_prefills(decoding());
            if (prefill.size() == 1 && e_.prefill_overlap() && decoding()) {
                Slot* slot = prefill.front();
                if (slot->job->ticket->cancelled()) { finish(*slot, {}, "cancelled"); slot = nullptr; }
                if (slot) {
                    try {
                        const auto rows = px::clip_chunk(slot->prefilled, prefill_limit(true), slot->marks.stops);
                        e_.prefill_chunk_async(slot->session, slot->job->job.prompt, slot->n - 1, slot->prefilled, rows);
                        slot->launched = slot->prefilled + rows;
                        inflight_ = slot;
                        inflight_steps_ = 0;
                    } catch (const std::exception& ex) {
                        finish(*slot, ex.what(), "length");
                    }
                }
                prefill.clear();
            }
            const bool stepped = decoding();
            if (stepped) {
                decode_step();
                if (inflight_) ++inflight_steps_;
            }
            if (inflight_) {
                std::optional<qp::PrefillChunk> r;
                const bool block = dflash_released_ || !o_.prefill_poll || !decoding();
                const auto tw = Clock::now();
                try {
                    r = block ? std::optional<qp::PrefillChunk>(e_.prefill_wait()) : e_.prefill_poll();
                } catch (const std::exception& ex) {
                    Slot* slot = inflight_;
                    inflight_ = nullptr;
                    finish(*slot, ex.what(), "length");
                    continue;
                }
                if (block) inflight_->prefill_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
                if (r) {
                    Slot* slot = inflight_;
                    inflight_ = nullptr;
                    slot->overlap_steps += inflight_steps_;
                    chunk_done(*slot, r->length, r->gpu_ms, true);
                }
            } else if (prefill.size() > 1 || !stepped || !e_.prefill_overlap()) {
                prefill_step(prefill, stepped);
            }
        }
    }

private:
    using Clock = std::chrono::steady_clock;
    enum class Phase { prefill, decode };
    struct Slot {
        qp::SessionId session = 0;
        bool has_session = false, refused = false;  // refused: unused (admission plans memory per request)
        double admit_free_mib = 0;                  // cudaMemGetInfo free VRAM when the request was admitted
        std::optional<serve::TakenJob> job;
        Phase phase = Phase::prefill;
        std::uint64_t n = 0, prefilled = 0;
        px::Cache::Plan marks = {};
        double prefix_restore_ms = 0, prefix_capture_ms = 0;
        qc::Stream stream;
        std::optional<strix::TokenSampler> sampler{};
        std::unique_ptr<QwenGreedyLane> lane;
        std::unique_ptr<serve::LaneSpeculator> lane_spec;
        std::unique_ptr<qc::ContextDraft> ctx;  // context copy/n-gram drafter of this request (STRIX_QRTX_CONTEXT_DRAFT)
        // the drafter over the prompt, built on a worker while the prompt prefills (14-22 ms of host work at 8K that
        // otherwise sits between the prefill and the first token); taken when the slot starts decoding
        std::future<std::unique_ptr<qc::ContextDraft>> ctx_build;
        // the request's policy (thinking budget): selection state and its window transaction (qc::Stream::selection)
        std::shared_ptr<serve::ConstraintSelection> selection;
        std::unique_ptr<strix::MtpSelectionTransaction> transaction;
        serve::GenerationStats st;
        Clock::time_point t0, t_decode;
        double prefill_gpu_ms = 0;   // overlapped chunks: GPU time on the prefill stream (events)
        double prefill_sync_ms = 0;  // chunks between steps / whole blocks: host wall time
        std::uint32_t prefill_chunks = 0, grouped_chunks = 0, overlapped_chunks = 0, overlap_steps = 0;
        double prefill_wait_ms = 0;  // overlap: host time blocked waiting for a chunk (wait mode, or nothing could decode)
        std::vector<std::uint32_t> emitted;
        std::uint64_t rows = 0, window_sessions = 0, max_window_sessions = 0, window_rows = 0;
        bool first = true;
        // In-flight prefix join (shared strix::serve directory): prefix_entry while this prompt may serve joins; while
        // it waits, the producer's entry (a lease), lane and wait record; join_boundary stays for the receipt.
        std::uint64_t prefix_entry = 0, join_entry = 0, join_boundary = 0;
        std::uint32_t join_lane = 0;
        serve::PrefixJoinWait join;
        std::uint64_t launched = 0;   // overlap: prefilled + the rows of this slot's chunk on the prefill stream
        std::uint32_t overtakes = 0;  // chunks of other requests chosen before this one (short first)
        // Image prompt (--vision): the hooks bound to this slot's session until its rows pass the boundary, and the
        // prefix cache key (vision::image_cache_key, as CudaQwenEngine::generate); empty key: a text prompt.
        std::unique_ptr<qp::ScopedImagePrompt> image{};
        std::vector<std::uint32_t> image_key{};
        std::uint64_t image_bytes = 0;  // device bytes of the image hooks (admission)
    };
    // The prefix cache key of a slot's prompt.
    static const std::vector<std::uint32_t>& cache_key(const Slot& s) {
        return s.image_key.empty() ? s.job->job.prompt : s.image_key;
    }
    // Rows of the session from here on are under its image prompt's overrides (0: none, or released).
    static std::uint64_t image_boundary(const Slot& s) { return s.image ? s.image->boundary() : 0U; }
    // Rows past the boundary are native: the session's hooks are dropped (frees the gathered table and the rows).
    static void image_settle(Slot& s) noexcept {
        if (!s.image || s.phase != Phase::decode || qic::below(s.image->boundary(), s.stream.position)) return;
        try { s.image->release(); } catch (...) {}
        s.image.reset();
        s.image_bytes = 0;
    }

    // Free/total VRAM. Tiered residency: the engine was sized to a budget, so the server never fills the card beyond it:
    // free = min(card free, budget - what this process holds (engine + extra sessions)), total = the budget.
    std::pair<std::uint64_t, std::uint64_t> vram() const {
        std::size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) { (void)cudaGetLastError(); return {0, 0}; }
        const unsigned live = live_slots();
        std::uint64_t used = e_.engine_device_bytes() + (live > 1U ? live - 1U : 0U) * e_.session_bytes();
        for (const auto& x : slots_) used += x.image_bytes;  // image prompt hooks (0 for text)
        const auto view = strix::residency::live_budget_view({total, free}, g_budget_bytes, e_.card_budget_bytes(), used);
        return {view.free, view.total};
    }
    unsigned live_slots() const {
        unsigned n = 0;
        for (const auto& x : slots_) n += x.has_session ? 1U : 0U;
        return n;
    }

    // Requests that never reach a slot (the checks start() makes, before any memory is planned for them).
    bool reject_early(serve::TakenJob& t) {
        serve::GenerationStats st;
        st.prompt_tokens = t.job.prompt.size();
        std::string error;
        if (t.ticket && t.ticket->cancelled()) {
            st.finish = "cancelled";
            queue_.finish(t, st);
            return true;
        }
        if (t.job.prompt.size() < 2) error = "prompt needs at least 2 tokens";
        else if (t.job.prompt.size() >= o_.engine.max_positions) {
            st.error_status = 400;
            st.error_code = "context_length_exceeded";
            error = "prompt longer than the context";
        }
        else if ((t.job.sampling.temperature != 0.0 || t.job.sampling.history) && !kSampling.make) {
            st.error_status = 400;
            st.error_code = "invalid_request_error";
            error = "temperature: sampling is unavailable in this build";
        }
        else if (const auto* field = unsupported_sampled_field(t.job, true)) {
            st.error_status = 400;
            st.error_code = "invalid_request_error";
            error = std::string(field) + " is unavailable with sampling";
        }
        else if (t.job.constraint && !serve::ArgmaxConstraintRequests::admits(*t.job.constraint)) {
            st.error_status = 400;
            st.error_code = "unsupported_constraint";
            error = "this engine selects from each row's argmax only: response_format, logprobs and logit transforms are not executed";
        }
        if (error.empty()) return false;
        queue_.finish(t, st, error);
        return true;
    }

    void refuse(serve::TakenJob& t, const std::string& why) {
        serve::GenerationStats st;
        st.prompt_tokens = t.job.prompt.size();
        st.error_status = 503;
        st.error_code = "insufficient_device_memory";
        queue_.finish(t, st, why);
    }

    // Place `t` by the shared planner (strix/serve/session_reservation.hpp): reuse an idle session that holds it, build
    // one, or re-size one, after releasing idle sessions when needed. false: it waits for a running request to end.
    bool place(serve::TakenJob& t) {
        const auto need = cuda_qwen_serve::request_positions(o_.session, t.job.prompt.size(), t.job.max_tokens);
        std::vector<serve::SlotSession> view(slots_.size());
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const auto& x = slots_[i];
            view[i] = {x.job.has_value(), x.has_session, i == 0, x.has_session ? e_.capacity(x.session) : 0U,
                       x.has_session ? e_.session_bytes(x.session) : 0U};
        }
        const std::uint64_t margin = std::uint64_t{o_.slot_margin_mib} << 20U;
        const std::uint64_t image = image_prompt_bytes(e_, held_image_);
        const std::uint64_t free = vram().first;
        auto plan = serve::plan_admission(view, need, [&](std::uint64_t p) { return e_.session_bytes_at(p); }, free,
                                          margin + image);
        if (plan.action == serve::AdmitAction::reuse && !image_fits(free, margin, image)) {
            // the idle session holds the positions but not the image hooks: wait for a running request, else decline
            const bool busy = std::ranges::any_of(slots_, [](const Slot& x) { return x.job.has_value(); });
            plan.action = busy ? serve::AdmitAction::wait : serve::AdmitAction::reject;
            plan.why = "image prompt hooks need " + std::to_string(image >> 20U) + " MiB above the margin, free " +
                       std::to_string(free >> 20U) + " MiB";
        }
        if (plan.action == serve::AdmitAction::wait) {
            if (!held_logged_)
                std::cerr << "strix-cuda-qwen-serve: request waits (" << plan.why << "); " << live_slots() << " sessions" << std::endl;
            held_logged_ = true;
            return false;
        }
        held_logged_ = false;
        if (plan.action == serve::AdmitAction::reject) {
            refuse(t, "request does not fit device memory: " + plan.why);
            return true;
        }
        auto& slot = slots_[plan.slot];
        try {
            for (const auto r : plan.release) {
                e_.destroy_session(slots_[r].session);
                slots_[r].has_session = false;
            }
            if (plan.action == serve::AdmitAction::resize) e_.reserve_session(slot.session, need);
            else if (plan.action == serve::AdmitAction::build) {
                slot.session = e_.create_session(need);
                slot.has_session = true;
            }
        } catch (const std::exception& ex) {
            // an allocation the observation allowed failed: a re-sized slot keeps no session (session 0: the smallest)
            std::cerr << "strix-cuda-qwen-serve: session of " << need << " positions failed (" << ex.what() << ")" << std::endl;
            if (plan.action == serve::AdmitAction::resize) recover_resize(slot);
            bool busy = false;
            for (const auto& x : slots_) busy = busy || x.job.has_value();
            if (busy) return false;
            refuse(t, std::string("session allocation failed: ") + ex.what());
            return true;
        }
        if (plan.action != serve::AdmitAction::reuse) {
            const auto after = vram();
            std::cerr << "strix-cuda-qwen-serve: slot " << plan.slot << " " << serve::admit_action_name(plan.action) << ": "
                      << plan.why << "; " << live_slots() << " sessions, VRAM free " << (after.first >> 20U) << " MiB" << std::endl;
        }
        start(slot, std::move(t));
        return true;
    }

    // A request taken but not placed yet (no memory for its session) heads the line: nothing is taken before it (FIFO).
    void admit(bool wait) {
        bool woke = false;
        for (;;) {
            bool free_slot = false, busy = false;
            for (const auto& x : slots_) {
                free_slot = free_slot || !x.job;
                busy = busy || x.job.has_value();
            }
            if (!free_slot) return;
            if (!held_) {
                auto taken = queue_.take(wait && !busy);
                if (!taken && wait && woke && o_.admit_grace_ms > 0) {
                    // requests that arrive together (a client burst) join the same first step instead of waiting behind
                    // the first one's whole-prompt prefill. A deadline, not sleep_for: with the default Windows timer a
                    // 2 ms sleep lasts a whole tick (~15.6 ms), all of it inside the first request's TTFT.
                    const auto until = Clock::now() + std::chrono::milliseconds(o_.admit_grace_ms);
                    while (Clock::now() < until) std::this_thread::yield();
                    woke = false;
                    taken = queue_.take(false);
                }
                if (!taken) return;
                woke = woke || !busy;
                if (reject_early(*taken) || !plan_held_image(*taken)) continue;
                held_ = std::move(taken);
            } else if (held_->ticket && held_->ticket->cancelled()) {
                serve::GenerationStats st;
                st.prompt_tokens = held_->job.prompt.size();
                st.finish = "cancelled";
                queue_.finish(*held_, st);
                held_.reset();
                held_image_ = {};
                held_logged_ = false;
                continue;
            }
            if (!place(*held_)) return;
            held_.reset();
        }
    }
    std::optional<serve::TakenJob> held_;
    strix::vision::ImagePromptPlan held_image_;  // the image plan of held_ (empty: text), made before its placement
    bool held_logged_ = false;

    // Image parts: the plan is made before placement, so admission counts its hooks' bytes; an invalid image prompt
    // ends the request (400). false: finished here.
    bool plan_held_image(serve::TakenJob& t) {
        held_image_ = {};
        serve::GenerationStats st;
        st.prompt_tokens = t.job.prompt.size();
        try {
            held_image_ = plan_request_image(t.job, st, o_.engine.max_positions);
        } catch (const serve::GenerationRequestError& ex) {
            queue_.finish(t, st, ex.what());
            return false;
        }
        return true;
    }

    void start(Slot& s, serve::TakenJob taken) {
        const strix::vision::ImagePromptPlan image_plan = std::move(held_image_);
        held_image_ = {};
        s = Slot{s.session, s.has_session, s.refused};
        s.admit_free_mib = static_cast<double>(vram().first) / 1048576.0;
        s.job = std::move(taken);
        auto& job = s.job->job;
        s.t0 = Clock::now();
        s.st.prompt_tokens = job.prompt.size();
        s.n = job.prompt.size();
        const std::uint64_t cap = o_.engine.max_positions;
        std::string error;
        if (s.n < 2) error = "prompt needs at least 2 tokens";
        else if (s.n >= cap) {
            s.st.error_status = 400;
            s.st.error_code = "context_length_exceeded";
            error = "prompt longer than the context";
        }
        if (!error.empty()) {
            queue_.finish(*s.job, s.st, error);
            s.job.reset();
            return;
        }
        // Image prompt: the same plan, hooks and prefix key as CudaQwenEngine::generate, bound to this slot's session only
        // (the other sessions of the cohort stay native).
        try {
            if (!image_plan.empty()) {
                s.image = std::make_unique<qp::ScopedImagePrompt>(e_, s.session, image_plan, image_axis(), image_pool_group());
                s.image_key = strix::vision::image_cache_key(image_plan);
                s.image_bytes = image_prompt_bytes(e_, image_plan);
            }
        } catch (const std::exception& ex) {
            s.image.reset();
            queue_.finish(*s.job, s.st, std::string("image prompt: ") + ex.what());
            s.job.reset();
            return;
        }
        if (job.sampling.temperature != 0.0 || job.sampling.history) {
            try {
                s.sampler = kSampling.make(job, o_.sampler_options);
            } catch (const std::invalid_argument& ex) {
                s.st.error_status = 400;
                s.st.error_code = "invalid_request_error";
                queue_.finish(*s.job, s.st, ex.what());
                s.job.reset();
                s.image.reset();
                s.image_bytes = 0;
                return;
            }
            s.st.sampling = "sampling-v1";
        }
        // request field "ngram_draft" (shared serve API): false = no context drafter for this request, true = the
        // configured mode (first when the server's is off); unset = the server's mode
        const qc::ContextMode mode = !job.ngram_draft ? context_mode_
            : !*job.ngram_draft ? qc::ContextMode::off : context_mode_ != qc::ContextMode::off ? context_mode_ : qc::ContextMode::first;
        if (cuda_qwen_serve::should_build_context_draft(
                s.sampler.has_value(), qc::speculation_enabled(), mode != qc::ContextMode::off)) {
            // the drafter's context is what the session holds; the pending (last prompt) token joins at the first step
            s.ctx_build = std::async(std::launch::async,
                [mode, prompt = std::vector<std::uint32_t>(job.prompt.begin(), job.prompt.begin() + static_cast<std::ptrdiff_t>(s.n - 1))] {
                    auto c = std::make_unique<qc::ContextDraft>(mode);
                    c->drafter.reset(std::span<const std::uint32_t>(prompt.data(), prompt.size()));
                    return c;
                });
        }
        if (dflash_ && !dflash_owner_ && !s.sampler && qc::speculation_enabled()) {
            e_.set_tap_observer(s.session, dflash_);
            dflash_owner_ = &s;
            dflash_->start_request(job.prompt);
        }
        s.prefilled = cache_.restore(e_, s.session, cache_key(s), s.prefix_restore_ms);
        s.st.cached_tokens = s.prefilled;
        s.marks = cache_.plan(job, s.prefilled);
        join_or_announce(s);
        if (job.on_progress) job.on_progress({serve::GenerationPhase::prefill, s.prefilled, 0, s.n});
    }

    void recover_resize(Slot& slot) {
        if (slot.session == 0) {
            try { e_.reserve_session(0, cuda_qwen_serve::initial_positions(o_.session)); } catch (...) {}
        } else {
            try { e_.destroy_session(slot.session); } catch (...) {}
            slot.has_session = false;
        }
    }

    void handoff_dflash() {
        Slot& scratch = *dflash_released_;
        dflash_released_ = nullptr;
        if (!qc::speculation_enabled()) return;
        // Prefer a decoding lane. Image rows cannot be reconstructed from token ids alone.
        for (const auto phase : {Phase::decode, Phase::prefill}) {
            for (auto& s : slots_) {
                if (!s.job || s.phase != phase || s.sampler || !s.image_key.empty() ||
                    s.job->ticket->cancelled() || s.join_entry) continue;
                auto history = s.job->job.prompt;
                history.insert(history.end(), s.emitted.begin(), s.emitted.end());
                const auto end = phase == Phase::decode ? s.stream.position : s.prefilled;
                if (end >= history.size() || (phase == Phase::decode &&
                    (end + 1U != history.size() || history.back() != s.stream.pending))) continue;
                // Replay only committed rows on the idle session. Never rewind the live KV,
                // recurrent state or selection transaction. The pending anchor is excluded.
                try {
                    dflash_->start_request(history);
                    if (end) {
                        if (e_.capacity(scratch.session) < end) {
                            // reserve_session frees the old rows before allocating their replacement.
                            const auto current = e_.session_bytes(scratch.session);
                            const auto required = e_.session_bytes_at(end);
                            const auto growth = required > current ? required - current : 0U;
                            const auto margin = std::uint64_t{o_.slot_margin_mib} << 20U;
                            const auto free = vram().first;
                            if (free < margin || growth > free - margin) {
                                dflash_->abandoned();
                                return;
                            }
                            try { e_.reserve_session(scratch.session, end); }
                            catch (const std::exception& ex) {
                                recover_resize(scratch);
                                dflash_->abandoned();
                                std::cerr << "DFlash replay allocation failed: " << ex.what() << '\n';
                                return;
                            }
                        }
                        ScopedTapAttach taps(e_, scratch.session, dflash_);
                        e_.run(scratch.session, history, end, [](const qp::Piece&) {});
                        e_.set_tap_observer(scratch.session, nullptr);
                        taps.active = false;
                    }
                    // Replay begins a sequence of only end rows. Keep its taps for the remaining prompt.
                    if (phase == Phase::prefill) dflash_->set_prompt_floor(s.n - 1U);
                    e_.set_tap_observer(s.session, dflash_);
                    dflash_owner_ = &s;
                    return;
                } catch (const std::exception& ex) {
                    dflash_->abandoned();
                    std::cerr << "DFlash handoff skipped: " << ex.what() << '\n';
                }
            }
        }
    }

    bool decoding() const {
        for (const auto& s : slots_) if (s.job && s.phase == Phase::decode) return true;
        return false;
    }
    std::uint32_t lane_of(const Slot& s) const { return static_cast<std::uint32_t>(&s - slots_.data()); }
    // In-flight prefix join (shared strix::serve::choose_prefix_join, block-grid boundary trait): a prompt sharing a
    // prefix with a prompt still prefilling asks that producer for a checkpoint at the deepest shared block boundary it
    // has not run yet and waits for it; otherwise it serves joins itself. Restore = bit-identical checkpoint.
    void join_or_announce(Slot& s) {
        // image prompts restore their content-keyed prefixes only (no in-flight join either way)
        if (!o_.prefix_inflight || !cache_.enabled() || !s.image_key.empty()) return;
        const auto& prompt = s.job->job.prompt;
        const auto choice = serve::choose_prefix_join(inflight_dir_, {}, prompt, s.prefilled,
            [&](const serve::PrefixMatch& m, std::uint32_t lane) -> std::uint64_t {
                if (lane >= slots_.size()) return 0;
                const Slot& p = slots_[lane];
                if (&p == &s || !p.job || p.phase != Phase::prefill || p.prefix_entry != m.entry) return 0;
                const std::uint64_t frontier = inflight_ == &p ? p.launched : p.prefilled;
                return serve::prefix_join_block_boundary(m.tokens, s.n, p.n, frontier, o_.prefix.block);
            });
        if (choice && inflight_dir_.acquire(choice.entry)) {
            Slot& p = slots_[choice.lane];
            auto& stops = p.marks.stops;
            const auto at = std::lower_bound(stops.begin(), stops.end(), choice.boundary);
            if (at == stops.end() || *at != choice.boundary) stops.insert(at, choice.boundary);
            s.join_entry = choice.entry;
            s.join_lane = choice.lane;
            s.join = {choice.entry, choice.boundary};
            s.join_boundary = choice.boundary;
            return;
        }
        if (s.job->job.cache_retention != serve::CacheRetention::no_store)
            s.prefix_entry = inflight_dir_.announce({}, prompt, lane_of(s));
    }
    // True while s waits for its producer's checkpoint (the capture is synchronous: it exists once the producer has
    // prefilled to the boundary). On release (checkpoint taken, or the producer ended, was cancelled or failed) the
    // prompt restores the longest checkpoint again and serves joins itself.
    bool join_waiting(Slot& s) {
        if (!s.join_entry) return false;
        const Slot& p = slots_[s.join_lane];
        const bool cancelled = s.job->ticket->cancelled();  // released at once: the pick finishes it
        if (!cancelled &&
            s.join.pending(p.prefix_entry, p.job.has_value(), p.phase == Phase::prefill, p.prefilled >= s.join.boundary))
            return true;
        inflight_dir_.release(s.join_entry);
        s.join_entry = 0;
        s.join = {};
        if (cancelled) return false;
        auto& job = s.job->job;
        double ms = 0;
        s.prefilled = cache_.restore(e_, s.session, job.prompt, ms);  // the session holds exactly the restored rows
        s.prefix_restore_ms += ms;
        s.st.cached_tokens = s.prefilled;
        s.marks = cache_.plan(job, s.prefilled);
        if (job.cache_retention != serve::CacheRetention::no_store)
            s.prefix_entry = inflight_dir_.announce({}, job.prompt, lane_of(s));
        if (job.on_progress) job.on_progress({serve::GenerationPhase::prefill, s.prefilled, 0, s.n});
        return false;
    }
    void end_prefix_entries(Slot& s) noexcept {
        if (s.prefix_entry) { inflight_dir_.withdraw(s.prefix_entry); s.prefix_entry = 0; }
        if (s.join_entry) { inflight_dir_.release(s.join_entry); s.join_entry = 0; }
    }
    // Choose the next prefill group at a chunk boundary. Waiting joiners are left out. Short first: the fewest
    // remaining rows, admission order on ties, a request overtaken kMaxQueueOvertakes times goes next (shared
    // select_waiting); off: the oldest. Only the order of whole chunks changes, each request's chunks stay its own.
    std::vector<Slot*> next_prefills(bool busy) {
        std::vector<Slot*> lanes;
        for (auto& s : slots_)
            if (s.job && s.phase == Phase::prefill && !join_waiting(s)) lanes.push_back(&s);
        std::stable_sort(lanes.begin(), lanes.end(),
                         [](const Slot* a, const Slot* b) { return a->job->started < b->job->started; });
        const auto pick = serve::select_waiting(lanes, o_.prefill_short_first,
            [](const Slot* s) { return s->n - 1 - s->prefilled; },
            [](Slot* s) -> std::uint32_t& { return s->overtakes; });
        if (pick == lanes.size()) return {};
        Slot* const first = lanes[pick];
        // a chunk under an image prompt's overrides runs alone (one gathered table and splice per block)
        if (!prompt_groups_.groups() || first->job->ticket->cancelled() || !qic::groupable(image_boundary(*first), first->prefilled))
            return {first};
        const auto max_rows = prefill_limit(busy);
        std::vector<serve::GroupCandidate> candidates;
        const auto offer = [&](const Slot& s) {
            const auto rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                s.n - 1 - s.prefilled, px::clip_chunk(s.prefilled, max_rows, s.marks.stops)));
            candidates.push_back({lane_of(s), rows, candidates.size(), rows <= qp::kFixedPrefillGroupRows ? 0U : 1U});
        };
        offer(*first);
        const auto capacity = e_.prefill_group_capacity(candidates.front().rows);
        for (Slot* s : lanes)
            if (s != first && !s->job->ticket->cancelled() && qic::groupable(image_boundary(*s), s->prefilled)) offer(*s);
        std::vector<std::uint64_t> group;
        if (const char* why = serve::plan_prefill_group(candidates, prompt_groups_, {},
                std::numeric_limits<double>::infinity(), capacity, group);
            why != nullptr && candidates.size() > 1U) serve::report_prefill_group_refusal(why);
        std::vector<Slot*> selected;
        for (auto lane : group) selected.push_back(&slots_[lane]);
        return selected;
    }
    // Rows of the next chunk while others decode: --prefill-chunk N, or auto. Auto fits chunk_ms = a + b * rows (the fixed
    // per-chunk cost a matters: a per-row rate measured on small chunks would shrink the chunks without end) by least squares
    // with exponential forgetting over the chunks that ran beside decode steps, and solves a + b * rows = k * step_ms.
    // Sizes: first 256, second 512 (two sizes for the fit), then the solution, a multiple of 16 in
    // [max(256, the first size), max_chunk_].
    std::uint32_t next_chunk_rows(bool overlap) const {
        const std::uint32_t cap = overlap ? max_chunk_ : std::numeric_limits<std::uint32_t>::max();
        return std::min(cap, o_.prefill_chunk ? o_.prefill_chunk : auto_rows_);
    }
    void fit_chunk_time(double rows, double ms) {
        constexpr double keep = 0.8;  // forgetting factor per observation
        fit_[0] = keep * fit_[0] + 1.0;
        fit_[1] = keep * fit_[1] + rows;
        fit_[2] = keep * fit_[2] + rows * rows;
        fit_[3] = keep * fit_[3] + ms;
        fit_[4] = keep * fit_[4] + rows * ms;
        ++fit_n_;
        const std::uint32_t floor_rows = 256U, top = std::max(floor_rows, max_chunk_);
        if (fit_n_ == 1) { auto_rows_ = std::min(512U, top); return; }  // a second size for the fit
        const double det = fit_[0] * fit_[2] - fit_[1] * fit_[1];
        if (!(det > 1e-6 * fit_[0] * fit_[2]) || step_ms_ <= 0) return;
        const double b = (fit_[0] * fit_[4] - fit_[1] * fit_[3]) / det;
        const double a = (fit_[3] - b * fit_[1]) / fit_[0];
        fit_a_ = a;
        fit_b_ = b;
        if (!(b > 0)) return;
        const double want = (o_.prefill_auto_k * step_ms_ - a) / b;
        const double lo = std::max<double>(floor_rows, first_rows_), hi = std::max<double>(lo, top);
        auto_rows_ = static_cast<std::uint32_t>(std::clamp(want, lo, hi)) / 16U * 16U;
    }
    void chunk_done(Slot& s, std::uint64_t length, double ms, bool overlapped, bool grouped = false) {
        const auto rows = static_cast<double>(length - s.prefilled);
        if (!grouped && o_.prefill_chunk == 0 && rows > 0 && ms > 0 && decoding()) {  // auto learns from chunks beside decode steps
            if (first_rows_ == 0) first_rows_ = static_cast<std::uint32_t>(rows);
            fit_chunk_time(rows, ms);
        }
        s.prefilled = length;
        const auto& job = s.job->job;
        const bool live_joiner = s.prefix_entry && std::ranges::any_of(slots_, [&](const Slot& waiter) {
            return waiter.job && waiter.join_entry == s.prefix_entry && waiter.join.boundary == length &&
                !waiter.job->ticket->cancelled();
        });
        if (!s.job->ticket->cancelled() && job.cache_retention != serve::CacheRetention::no_store &&
            (s.marks.publishes(length) || live_joiner))
            s.prefix_capture_ms += cache_.capture(e_, s.session, cache_key(s), length,
                                                !live_joiner && s.marks.intermediate(length));
        (overlapped ? s.prefill_gpu_ms : s.prefill_sync_ms) += ms;
        ++s.prefill_chunks;
        s.grouped_chunks += grouped ? 1U : 0U;
        s.overlapped_chunks += overlapped ? 1U : 0U;
        if (s.job->ticket->cancelled()) { finish(s, {}, "cancelled"); return; }
        if (s.prefilled < s.n - 1) {
            if (job.on_progress) job.on_progress({serve::GenerationPhase::prefill, s.prefilled, 0, s.n});
            return;
        }
        s.t_decode = Clock::now();
        s.st.prefill_ms = std::chrono::duration<double, std::milli>(s.t_decode - s.t0).count();
        if (job.on_progress) job.on_progress({serve::GenerationPhase::decode, s.n, 0, s.n});
        s.phase = Phase::decode;
        end_prefix_entries(s);  // prompt done: it serves no further join (its end checkpoint is in the cache)
        s.ctx = s.ctx_build.valid() ? s.ctx_build.get() : nullptr;  // built in start() (same mode, same prompt)
        s.stream = qc::Stream{s.session, job.prompt[s.n - 1], s.n - 1, job.draft_depth_max, s.ctx.get(), job.copy_rows, job.window_rows};
        if (s.sampler) s.stream.sampler = &*s.sampler;
        if (job.constraint) {  // admitted by reject_early (argmax-decidable policy)
            s.selection = constraints_.make(job.constraint);
            s.transaction = s.selection->window_transaction();
            s.stream.selection = s.transaction.get();
        }
        s.st.finish = "length";
        image_settle(s);
        if (job.max_tokens == 0) finish(s, {}, "length");
    }

    std::uint32_t prefill_limit(bool busy) const {
        return busy ? next_chunk_rows(e_.prefill_overlap()) : std::numeric_limits<std::uint32_t>::max();
    }

    void prefill_step(std::vector<Slot*>& slots, bool busy) {
        std::erase_if(slots, [&](Slot* slot) {
            if (!slot->job->ticket->cancelled()) return false;
            finish(*slot, {}, "cancelled");
            return true;
        });
        if (slots.empty()) return;
        const auto chunk = prefill_limit(busy);
        const auto tc = Clock::now();
        if (slots.size() == 1U) {
            auto& s = *slots.front();
            std::uint64_t length = 0;
            try {
                length = e_.prefill_chunk(s.session, s.job->job.prompt, s.n - 1, s.prefilled,
                                          px::clip_chunk(s.prefilled, chunk, s.marks.stops));
            } catch (const std::exception& ex) {
                finish(s, ex.what(), "length");
                return;
            }
            chunk_done(s, length, std::chrono::duration<double, std::milli>(Clock::now() - tc).count(), false);
            return;
        }
        std::vector<qp::PrefillMember> members;
        members.reserve(slots.size());
        for (const Slot* s : slots) {
            const auto rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                s->n - 1 - s->prefilled, px::clip_chunk(s->prefilled, chunk, s->marks.stops)));
            members.push_back({s->session, s->job->job.prompt, s->n - 1, s->prefilled, rows});
        }
        try {
            e_.prefill_group(members);
        } catch (const std::exception& ex) {
            for (auto* s : slots) finish(*s, ex.what(), "length");
            return;
        }
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - tc).count();
        for (std::size_t i = 0; i < slots.size(); ++i)
            chunk_done(*slots[i], members[i].from + members[i].rows, ms, false, true);
    }

    qc::StreamStep step_lone(Slot& s, qc::Stream& stream, std::uint32_t depth, float min_p) {
        const auto& job = s.job->job;
        if (!s.lane) {
            auto cap = std::min(o_.mtp_depth, qc::kWindowRows - 1U);
            if (job.draft_depth_max) cap = std::min(cap, job.draft_depth_max);
            s.lane = std::make_unique<QwenGreedyLane>(e_, stream.position, mtp_ ? cap : 0U, min_p,
                                                      s.ctx != nullptr, stream.session);
            s.lane_spec = std::make_unique<serve::LaneSpeculator>(*s.lane, 0U,
                serve::CohortConfig::LaneSpeculation{}, s.lane->rows_per_forward());
        }
        s.lane->plan_draft(depth, min_p);
        if (!s.lane_spec->active()) {
            auto history = job.prompt;
            history.insert(history.end(), s.emitted.begin(), s.emitted.end());
            s.lane->resume(stream.position);
            s.lane_spec->start(stream.pending, history);
        }
        sp::StepParams params;
        params.remaining = params.max_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>({o_.engine.max_positions - stream.position, job.max_tokens - s.st.generated_tokens,
                                     s.lane->rows_per_forward()}));
        params.context = stream.position;
        if (job.stop_tokens.size() == 1U) params.eos = job.stop_tokens.front();
        qc::StreamStep step;
        const auto record = s.lane_spec->step(step.tokens, params);
        if (step.tokens.empty()) throw std::logic_error("Qwen lane verify emitted no token");
        step.rows = step.window_rows = record.rows;
        step.window_sessions = 1;
        step.drafted = s.lane->drafted();
        if (record.source == sp::Source::lookup) {
            step.context_proposed = record.proposed;
            step.context_accepted = record.accepted;
        } else {
            step.mtp_proposed = record.proposed;
            step.mtp_accepted = record.accepted;
        }
        if (s.ctx) {
            // Preserve lookup history when a second lane joins the packed round.
            std::vector<double> unused;
            (void)s.ctx->drafter.begin_cycle(stream.pending, {}, 0, 0, unused, o_.min_p);
            s.ctx->drafter.finish_cycle(step.tokens);
        }
        stream.pending = step.tokens.back();
        stream.position += step.tokens.size();
        return step;
    }

    qc::StreamStep step_dflash(Slot& s, qc::Stream& stream) {
        const auto& job = s.job->job;
        const auto cap = std::min<std::uint64_t>(o_.engine.max_positions, e_.capacity(stream.session));
        const auto remaining = job.max_tokens > s.st.generated_tokens ? job.max_tokens - s.st.generated_tokens : 1U;
        const auto room = static_cast<std::uint32_t>(
            std::min<std::uint64_t>({cap - stream.position, remaining, dflash_rows(job, dflash_->max_block())}));
        std::vector<std::uint32_t> rows{stream.pending};
        bool proposed = false;
        bool copy_first = false;
        std::uint32_t model_prefix = 0U;
        if (s.ctx) {
            s.ctx->copy_first = false;
            std::vector<std::uint32_t> copy_tokens;
            std::vector<double> acceptance;
            const auto h0 = Clock::now();
            if (room <= 1U) {
                (void)s.ctx->drafter.begin_cycle(stream.pending, {}, 0, 0, acceptance, o_.min_p);
            } else {
                const std::uint32_t max_rows_left = static_cast<std::uint32_t>(std::max<std::uint64_t>(
                    std::min<std::uint64_t>({cap - stream.position, remaining, e_.window_capacity(), qc::kMaxWindowRows}), 1U));
                const std::uint32_t req_wide = std::min(stream.copy_rows ? stream.copy_rows : qc::copy_rows_default(),
                                                        e_.window_capacity());
                const std::uint32_t wide_rows = qc::clamp_wide_copy_rows(req_wide, max_rows_left);
                const int sw = qc::copy_wide_switch();
                const bool wide_on = stream.copy_rows ? wide_rows > qc::kWindowRows
                    : sw < 0 ? qc::copy_wide_pays(wide_rows, qc::copy_wide_model()) : sw == 1;
                bool wide = false;
                if (wide_on && wide_rows > qc::kWindowRows && s.ctx->copy_edit) {
                    copy_tokens = s.ctx->drafter.propose_wide(stream.pending, wide_rows - 1U, qc::copy_wide_accept_default());
                    wide = !copy_tokens.empty();
                }
                if (!wide) {
                    copy_tokens = s.ctx->drafter.begin_copy_cycle(
                        stream.pending, room - 1U, acceptance, o_.min_p, s.ctx->mtp_expected);
                    if (copy_tokens.size() > room - 1U) copy_tokens.resize(room - 1U);
                }
            }
            s.ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
            if (!copy_tokens.empty()) {
                copy_first = true;
                s.ctx->copy_first = true;
                ++s.ctx->copy_first_steps;
                s.ctx->context_rows += copy_tokens.size();
                rows.insert(rows.end(), copy_tokens.begin(), copy_tokens.end());
            }
        }
        if (!copy_first && room > 1U) {
            std::vector<std::uint32_t> cand;
            proposed = dflash_->propose(stream.pending, stream.position, room - 1U, cand);
            if (proposed) {
                rows.insert(rows.end(), cand.begin(), cand.end());
                model_prefix = static_cast<std::uint32_t>(cand.size());
            }
        }
        if (!copy_first && !proposed && mtp_ && room > 1U && !e_.mtp_deferred(stream.session)) {
            const auto depth = std::min<std::uint32_t>(o_.mtp_depth, std::min(room - 1U, qc::kWindowRows - 1U));
            if (depth > 0U) {
                const auto d = e_.draft(stream.session, stream.pending, depth, o_.min_p);
                rows.insert(rows.end(), d.tokens.begin(), d.tokens.end());
                model_prefix = static_cast<std::uint32_t>(d.tokens.size());
            }
        }
        if (s.ctx && !copy_first && room > 1U) {
            const auto draft_span = std::span<const std::uint32_t>(rows).subspan(1);
            std::vector<double> acceptance;
            const auto h0 = Clock::now();
            auto ext = s.ctx->drafter.begin_cycle(
                stream.pending, draft_span, draft_span.size(), room - 1U, acceptance, o_.min_p, 0.0);
            if (!s.ctx->deliver_extension) { s.ctx->drafter.discard_selection(); ext.clear(); }
            s.ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
            if (!ext.empty()) {
                const std::size_t kept = std::min<std::size_t>(s.ctx->drafter.kept_drafts(), draft_span.size());
                rows.resize(1U + kept);
                for (std::size_t idx = 0; idx < ext.size() && rows.size() < room; ++idx) rows.push_back(ext[idx]);
                ++s.ctx->extended_steps;
                s.ctx->context_rows += (rows.size() - 1U) - kept;
                model_prefix = static_cast<std::uint32_t>(kept);
            }
        }
        const auto verified_res = e_.verify_cohort(
            {{stream.session, rows.data(), static_cast<std::uint32_t>(rows.size()), stream.position}}, false);
        const auto& r = verified_res.front();
        qc::StreamStep step;
        step.rows = step.window_rows = static_cast<std::uint32_t>(rows.size());
        step.window_sessions = 1U;
        if (!r.ok) {
            e_.commit_cohort({0U});
            dflash_->abandoned();
            step.failed = true;
            step.error = r.error;
            return step;
        }
        std::uint32_t keep = 1U;
        std::span<const std::uint32_t> verified(r.argmax.data(), rows.size());
        strix::GreedyWindowSelection chosen;
        if (s.transaction) {
            try {
                chosen = strix::select_greedy_window(*s.transaction, std::span<const std::uint32_t>(rows).subspan(1), verified);
            } catch (const strix::MtpSelectionError& ex) {
                e_.commit_cohort({0U});
                dflash_->abandoned();
                step.failed = true;
                step.error = std::string("constraint selection: ") + ex.what();
                return step;
            }
            keep = static_cast<std::uint32_t>(chosen.ids.size());
            verified = chosen.ids;
        } else {
            keep += static_cast<std::uint32_t>(strix::spec::greedy_matching_prefix(
                std::span<const std::uint32_t>(rows).subspan(1), verified));
        }
        e_.commit_cohort({keep});
        if (chosen.receipt) chosen.receipt->publish();
        const std::uint32_t verified_drafts = rows.size() > 0U ? static_cast<std::uint32_t>(rows.size() - 1U) : 0U;
        const std::uint32_t model_verified = std::min(model_prefix, verified_drafts);
        const std::uint32_t model_accepted = std::min(model_verified, keep - 1U);
        const bool dflash_cycle = proposed && model_verified > 0U;
        dflash_->committed({stream.pending, stream.position, verified.first(keep),
                            dflash_cycle ? model_verified : verified_drafts,
                            dflash_cycle ? model_accepted : keep - 1U, dflash_cycle});
        step.tokens.assign(verified.begin(), verified.begin() + keep);
        step.drafted = model_verified;
        step.mtp_proposed = model_verified;
        step.context_proposed = verified_drafts - model_verified;
        step.mtp_accepted = model_accepted;
        step.context_accepted = (keep - 1U) - model_accepted;
        if (s.ctx) {
            const auto h0 = Clock::now();
            s.ctx->drafter.finish_cycle(step.tokens, verified_drafts, keep - 1U);
            s.ctx->host_us += std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
            if (verified_drafts > 0U) {
                s.ctx->accept_s = 0.9 * s.ctx->accept_s + static_cast<double>(keep - 1U);
                s.ctx->accept_t = 0.9 * s.ctx->accept_t +
                    static_cast<double>((keep - 1U) + (keep - 1U < verified_drafts ? 1U : 0U));
            }
            if (s.ctx->copy_first) {
                s.ctx->context_accepted += keep - 1U;
                if (rows.size() > qc::kWindowRows) {
                    ++s.ctx->wide_steps;
                    s.ctx->wide_rows += verified_drafts;
                    s.ctx->wide_accepted += keep - 1U;
                }
            } else if (room > 1U) {
                s.ctx->mtp_expected = s.ctx->mtp_expected < 0.0
                    ? static_cast<double>(model_accepted)
                    : 0.75 * s.ctx->mtp_expected + 0.25 * static_cast<double>(model_accepted);
            }
        }
        stream.position += keep;
        stream.pending = step.tokens.back();
        return step;
    }

    void decode_step() {
        std::vector<Slot*> live;
        std::vector<qc::Stream> streams;
        qc::SampleRow sample_row = nullptr;
        for (auto& s : slots_) {
            if (!s.job || s.phase != Phase::decode) continue;
            live.push_back(&s);
            streams.push_back(s.stream);
            const std::uint64_t remaining_tokens =
                s.job->job.max_tokens > s.st.generated_tokens ? s.job->job.max_tokens - s.st.generated_tokens : 0U;
            streams.back().tokens_left = static_cast<std::uint32_t>(std::min<std::uint64_t>(UINT32_MAX, remaining_tokens));
            if (s.sampler) sample_row = kSampling.decide;
        }
        if (live.empty()) return;
        qc::StepOptions opt;
        opt.sample_row = sample_row;
        opt.mtp = mtp_;
        opt.depth = std::min<std::uint32_t>(o_.mtp_depth, qc::kWindowRows - 1U);
        opt.min_p = dh_->on() ? dh_->min_p() : o_.min_p;
        const bool lone = dh_->on() && mtp_ && live.size() == 1 && !opt.sample_row && !inflight_;
        if (lone) opt.depth = dh_->plan(opt.depth);
        opt.policy = qc::depth_policy_of(o_.cohort_depth);
        opt.max_positions = o_.engine.max_positions;
        if (!round_costs_.empty()) opt.round_cost = &round_costs_[live.size()];
        std::vector<qc::StreamStep> r;
        const auto ts = Clock::now();
        try {
            const bool dflash_lone = cuda_qwen_serve::can_step_dflash_lone(
                dflash_ != nullptr, live.size(), live.front() == dflash_owner_,
                opt.sample_row != nullptr, inflight_ == dflash_owner_);
            const bool lane = !dflash_lone && live.size() == 1U && !opt.sample_row && !inflight_ &&
                !live.front()->transaction && !streams.front().copy_rows && !streams.front().window_rows &&
                (mtp_ || live.front()->ctx);
            if (dflash_lone) {
                r.push_back(step_dflash(*live.front(), streams.front()));
            } else if (lane) {
                r.push_back(step_lone(*live.front(), streams.front(), opt.depth, opt.min_p));
            } else {
                const auto dflash_idx = std::find(live.begin(), live.end(), dflash_owner_);
                const std::uint32_t dflash_pending = dflash_idx != live.end()
                    ? streams[static_cast<std::size_t>(dflash_idx - live.begin())].pending : 0U;
                const std::uint64_t dflash_pos = dflash_idx != live.end()
                    ? streams[static_cast<std::size_t>(dflash_idx - live.begin())].position : 0U;
                for (auto* slot : live) if (slot->lane_spec) slot->lane_spec->suspend();
                // A session below its image prompt's boundary verifies alone (eager, its own gathered table); the
                // others share one window as before. Text cohorts are one window, unchanged.
                std::vector<std::uint64_t> bounds, positions;
                for (std::size_t i = 0; i < live.size(); ++i) {
                    bounds.push_back(image_boundary(*live[i]));
                    positions.push_back(streams[i].position);
                }
                const auto parts = qic::windows(bounds, positions);
                if (parts.size() == 1U) {
                    r = qc::step(e_, streams, opt);
                } else {
                    r.resize(live.size());
                    for (const auto& part : parts) {
                        std::vector<qc::Stream> sub;
                        for (const auto i : part) sub.push_back(streams[i]);
                        qc::StepOptions po = opt;
                        po.round_cost = round_costs_.empty() ? nullptr : &round_costs_[part.size()];
                        auto pr = qc::step(e_, sub, po);
                        for (std::size_t k = 0; k < part.size(); ++k) {
                            streams[part[k]] = sub[k];
                            r[part[k]] = std::move(pr[k]);
                        }
                    }
                }
                if (dflash_ && dflash_idx != live.end()) {
                    const auto idx = static_cast<std::size_t>(dflash_idx - live.begin());
                    if (r[idx].failed) dflash_->abandoned();
                    else if (!r[idx].tokens.empty())
                        dflash_->committed({dflash_pending, dflash_pos, r[idx].tokens,
                                            r[idx].rows > 0U ? r[idx].rows - 1U : 0U,
                                            static_cast<std::uint32_t>(r[idx].tokens.size() - 1U), false});
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
            step_ms_ = step_ms_ > 0 ? 0.5 * step_ms_ + 0.5 * ms : ms;
        } catch (const std::exception& ex) {
            e_.abort_cohort();
            for (auto* s : live) finish(*s, std::string("engine failure: ") + ex.what(), "length");
            return;
        }
        const std::uint64_t cap = o_.engine.max_positions;
        for (std::size_t i = 0; i < live.size(); ++i) {
            Slot& s = *live[i];
            auto& job = s.job->job;
            const auto& step = r[i];
            s.stream = streams[i];
            if (step.failed) {  // only this request: its window was undone and the other sessions re-ran alone
                std::cerr << "strix-cuda-qwen-serve: request failed in decode: " << step.error << std::endl;
                finish(s, step.error, "length");
                continue;
            }
            // Context windows do not measure predictor acceptance or its whole-step cost.
            if (lone && step.drafted > 0 && step.context_proposed == 0) dh_->finish_fixed(opt.depth, step.mtp_accepted, std::chrono::duration<double, std::milli>(Clock::now() - ts).count(),
                                        step.drafted == opt.depth && step.mtp_proposed == opt.depth && step.rows == opt.depth + 1U);
            ++s.st.cycles;
            s.st.proposed += step.mtp_proposed;
            s.st.accepted += step.mtp_accepted;
            s.st.ngram_rows += step.context_proposed;
            s.st.ngram_accepted += step.context_accepted;
            s.rows += step.rows;
            s.window_sessions += step.window_sessions;
            s.max_window_sessions = std::max<std::uint64_t>(s.max_window_sessions, step.window_sessions);
            s.window_rows += step.window_rows;
            std::vector<std::uint32_t> out;
            bool stopped = false;
            for (const auto t : step.tokens) {
                if (s.st.generated_tokens + out.size() >= job.max_tokens) break;
                out.push_back(t);
                if (std::find(job.stop_tokens.begin(), job.stop_tokens.end(), t) != job.stop_tokens.end()) { stopped = true; break; }
            }
            if (s.first && job.observed)
                s.st.first_token_ms = std::chrono::duration<double, std::milli>(Clock::now() - s.job->submitted).count();
            s.first = false;
            s.st.generated_tokens += out.size();
            s.emitted.insert(s.emitted.end(), out.begin(), out.end());
            if (job.on_tokens && !job.on_tokens(out)) { finish(s, {}, "cancelled"); continue; }
            if (stopped) { finish(s, {}, "stop"); continue; }
            if (s.st.generated_tokens >= job.max_tokens) { finish(s, {}, "length"); continue; }
            if (s.stream.position + 1 >= cap) { finish(s, {}, "context"); continue; }
            image_settle(s);
        }
    }

    void finish(Slot& s, const std::string& error, const char* why) {
        auto& st = s.st;
        st.finish = why;
        if (s.selection) st.constraint = s.selection->verdict(why, (mtp_ || (dflash_ && dflash_owner_ == &s)) ? "mtp-host" : "serial-host");
        s.stream.selection = nullptr;
        s.transaction.reset();
        s.selection.reset();
        if (s.phase == Phase::decode)
            st.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - s.t_decode).count();
        const double queue_ms = std::chrono::duration<double, std::milli>(s.job->started - s.job->submitted).count();
        const double steps = st.cycles ? static_cast<double>(st.cycles) : 1.0;
        char head[1280];
        std::snprintf(head, sizeof(head),
            "{\"engine\":\"cuda-qwen-a8\",\"mtp_depth\":%u,\"tokens_per_cycle\":%.3f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
            "\"queue_ms\":%.2f,\"http_slots\":%u,\"prefill_chunks\":%u,\"overlapped_chunks\":%u,\"overlap_steps\":%u,\"prefill_wait_ms\":%.2f,\"prefill_overlap_gpu_ms\":%.2f,\"prefill_sync_ms\":%.2f,\"steps\":%llu,"
            "\"rows_per_step\":%.3f,\"cohort_sessions\":%.3f,\"cohort_sessions_max\":%llu,\"window_rows\":%.3f,\"prefill_auto_rows\":%u,\"prefill_fit_a_ms\":%.3f,\"prefill_fit_b_ms_per_row\":%.5f,"
            "\"max_positions\":%u,\"session_positions\":%llu,\"session_mib\":%.1f,\"admit_free_vram_mib\":%.1f,\"live_slots\":%u,\"ids\":[",
            mtp_ && !s.sampler ? o_.mtp_depth : 0U, st.cycles ? static_cast<double>(st.generated_tokens) / static_cast<double>(st.cycles) : 0.0,
            st.prefill_ms, st.decode_ms, queue_ms, o_.http_slots, s.prefill_chunks, s.overlapped_chunks, s.overlap_steps, s.prefill_wait_ms, s.prefill_gpu_ms, s.prefill_sync_ms,
            static_cast<unsigned long long>(st.cycles), static_cast<double>(s.rows) / steps, static_cast<double>(s.window_sessions) / steps,
            static_cast<unsigned long long>(s.max_window_sessions), static_cast<double>(s.window_rows) / steps, o_.prefill_chunk ? o_.prefill_chunk : auto_rows_, fit_a_, fit_b_,
            o_.engine.max_positions, static_cast<unsigned long long>(e_.capacity(s.session)),
            static_cast<double>(e_.session_bytes(s.session)) / 1048576.0, s.admit_free_mib, live_slots());
        std::string extra = head;
        for (std::size_t i = 0; i < s.emitted.size() && i < 4096; ++i) extra += (i ? "," : "") + std::to_string(s.emitted[i]);
        extra += "]";
        if (s.lane_spec && s.lane_spec->selector())
            extra += ",\"speculation_selector\":" + serve::Json(sp::selector_receipt(*s.lane_spec->selector())).dump();
        if (s.ctx) extra += std::string(",\"context_draft\":\"") + qc::context_mode_name(s.ctx->mode) + "\",\"copy_first_steps\":" +
            std::to_string(s.ctx->copy_first_steps) + ",\"context_extended_steps\":" + std::to_string(s.ctx->extended_steps) +
            ",\"context_rows\":" + std::to_string(s.ctx->context_rows) + ",\"copy_first_accepted\":" + std::to_string(s.ctx->context_accepted) +
            ",\"context_host_us\":" + std::to_string(static_cast<long long>(s.ctx->host_us)) +
            ",\"copy_wide_steps\":" + std::to_string(s.ctx->wide_steps) + ",\"copy_wide_rows\":" + std::to_string(s.ctx->wide_rows) +
            ",\"copy_wide_accepted\":" + std::to_string(s.ctx->wide_accepted);
        extra += ",\"prefix_cached\":" + std::to_string(st.cached_tokens) + ",\"prefix_restore_ms\":" + std::to_string(s.prefix_restore_ms)
            + ",\"prefix_capture_ms\":" + std::to_string(s.prefix_capture_ms) + ",\"prefix_join\":" + std::to_string(s.join_boundary)
            + ",\"grouped_prefill_chunks\":" + std::to_string(s.grouped_chunks)
            + ",\"prefill_overtakes\":" + std::to_string(s.overtakes) + ",\"draft_chain\":" + e_.draft_stats();
        if (dflash_ && dflash_owner_ == &s) extra += ",\"dflash\":" + dflash_->finish_status_json();
        extra += "}";
        st.engine_extra.emplace_back("rtx", extra);
        if (dflash_owner_ == &s) {
            try { e_.set_tap_observer(s.session, nullptr); } catch (...) {}
            dflash_owner_ = nullptr;
            dflash_released_ = &s;
        }
        if (error.empty() && s.phase == Phase::decode && st.finish != "cancelled")
            cache_.capture_reply(e_, s.session, cache_key(s), s.emitted);
        end_prefix_entries(s);
        queue_.finish(*s.job, std::move(st), error);
        s.stream.sampler = nullptr;
        s.sampler.reset();
        s.image.reset();  // clears the session's image hooks (if still bound) before the slot is reused
        s.image_key.clear();
        s.image_bytes = 0;
        s.job.reset();
        s.phase = Phase::prefill;
    }

    qp::Prefill& e_;
    const Options& o_;
    serve::GenerationQueue& queue_;
    px::Cache& cache_;
    serve::ArgmaxConstraintRequests& constraints_;
    CudaQwenDflash* dflash_ = nullptr;
    Slot* dflash_owner_ = nullptr;
    Slot* dflash_released_ = nullptr;
    std::vector<Slot> slots_;
    bool mtp_ = false;
    std::vector<qc::DraftRoundCost> round_costs_;
    serve::PrefillGroupPolicy prompt_groups_;
    const qc::ContextMode context_mode_ = qc::context_mode_default();
    std::unique_ptr<strix::MtpDepthHost> dh_;  // measured-cost lone-stream depth (STRIX_MTP_CONTROLLER=depth)
    std::uint32_t max_chunk_ = 1024, auto_rows_ = 256, first_rows_ = 0, fit_n_ = 0, inflight_steps_ = 0;
    Slot* inflight_ = nullptr;  // overlap: the slot whose chunk is on the prefill stream
    // Prompts still prefilling that may serve a join (lane = slot index); joins need >= 256 shared tokens.
    serve::PrefixDirectory inflight_dir_{64, 256};
    double step_ms_ = 0, fit_[5] = {0, 0, 0, 0, 0}, fit_a_ = 0, fit_b_ = 0;
};

int run_prompt_files(const Options& options, std::size_t vocab, const std::vector<std::uint32_t>& stop,
                     serve::GenerationQueue& queue, CudaQwenEngine& adapter, CohortServer* cohort) {
    std::vector<std::shared_ptr<serve::GenerationTicket>> tickets;
    tickets.reserve(options.prompt_files.size());
    for (const auto& path : options.prompt_files) {
        std::ifstream input(path);
        if (!input) throw std::invalid_argument("cannot read --prompt-ids file " + path);
        serve::GenerationJob job;
        job.max_tokens = options.generate.value_or(256U);
        job.stop_tokens = stop;
        for (std::string word; input >> word;) {
            std::uint32_t id = 0;
            const auto* end = word.data() + word.size();
            const auto parsed = std::from_chars(word.data(), end, id);
            if (parsed.ec != std::errc{} || parsed.ptr != end || id >= vocab)
                throw std::invalid_argument("invalid token ID in --prompt-ids file " + path);
            if (job.prompt.size() + 1U >= options.engine.max_positions)
                throw std::invalid_argument("--prompt-ids file exceeds the context: " + path);
            job.prompt.push_back(id);
        }
        if (input.bad() || job.prompt.size() < 2U)
            throw std::invalid_argument("--prompt-ids file requires at least two readable token IDs: " + path);
        auto ticket = queue.submit(std::move(job));
        if (!ticket) throw std::runtime_error("could not queue --prompt-ids request");
        tickets.push_back(std::move(ticket));
    }

    queue.begin_drain();
    if (cohort) cohort->run(true);
    else queue.run(adapter, [&](const serve::GenerationStats&) {
        if (queue.drained()) queue.shutdown();
    });

    int status = 0;
    for (const auto& ticket : tickets) {
        bool done = false;
        const auto tokens = ticket->wait(std::chrono::milliseconds(0), done);
        if (!done) throw std::logic_error("generation queue drained with an unfinished request");
        auto ids = serve::Json::array();
        for (const auto id : tokens) ids.push(static_cast<std::uint64_t>(id));
        const auto stats = ticket->stats();
        auto result = serve::Json::object();
        result.set("token_ids", std::move(ids));
        result.set("finish", stats.finish);
        result.set("prefill_ms", stats.prefill_ms);
        result.set("decode_ms", stats.decode_ms);
        if (const auto error = ticket->error(); !error.empty()) {
            result.set("error", error);
            status = 1;
        }
        std::cout << result.dump() << '\n';
    }
    return status;
}

}  // namespace

int main(int argc, char** argv) {
    // --help answers before any device or file is touched (post-install smoke: the binary and its DLLs load).
    {
        if (strix::device::wants_help(argc, argv)) {
            std::cout << "usage: strix-cuda-qwen-serve --model FIRST_PART.gguf --tables DIR --rope-table FILE\n"
                         "         [--kv-ram-gib N] [--kv-disk-dir DIR]\n"
                         "         [--mtp-sidecar FILE | --no-mtp] [--draft-vocab FILE] [--bind ADDR] [--port N]\n"
                         "         [--dflash DIR [--dflash-tap block-input|stream0|mean] [--dflash-block B]]\n"
                         "         [--api-key-file FILE] [--prefix-cache on|off] [--devices FILE | --device-id ID]\n"
                         "         [--prompt-ids FILE ... [--generate N]]\n"
                         "Serves Qwen3.8-Flash-Next from one CUDA GPU (OpenAI and Anthropic APIs, /health).\n"
                         "With --prompt-ids, generates once for each token file and prints one JSON result per file.\n"
                         "Every option and default: docs/models/qwen3.8/rtx-serve.md\n";
            return 0;
        }
    }
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared card, restricts the process to the chosen one and prints the "device:" receipt line.
    try {
        const auto device_cli = strix::device::take_command_line(argc, argv);
        const auto sampler_options = strix::validate_sampling_startup_environment();
        auto o = parse(argc, argv);
        o.sampler_options = sampler_options;
        strix::device::Request device_request;
        device_request.select = device_cli.select;
        const auto& bound = strix::device::bind_cuda(std::move(device_request), device_cli.devices_path);
        // ONE budget resolver (strix/device/budget.hpp), as every route: the bound profile caps the admission view
        // (budget_view) and, through qp::plan_residency (the same route_budget), the residency plan, so the engine,
        // --print-effective-config (vram_cap_bytes / vram_cap_source) and admission plan to one cap; a tighter
        // --vram-budget-gib still wins. This route has a host / file expert tier, so the residency plan, not a
        // weights-only check, decides whether the model fits.
        const auto budget = strix::device::route_budget(bound, {});
        g_budget_bytes = budget.device_bytes;
        if (budget.device_capped()) std::cerr << "strix-cuda-qwen-serve: memory budget " << budget.json() << std::endl;
        if (o.print_effective_config) {
            // No model load: the residency decision from the GGUF headers and the live card/host numbers.
            const auto plan = qp::plan_residency(o.engine);
            std::cout << o.effective_config.substr(0, o.effective_config.size() - 1) << ",\"model\":\"" << o.engine.model_gguf << "\",\"max_positions_requested\":" << o.engine.max_positions
                      << ",\"residency\":" << plan.json << "}" << std::endl;
            return plan.decision.ok ? 0 : 3;
        }
        std::cerr << "strix-cuda-qwen-serve: loading " << o.engine.model_gguf << std::endl;
        qp::Prefill engine(o.engine);
        if (!engine.has_mtp()) {
            o.engine.mtp_sidecar_gguf.clear();
            o.engine.draft_vocab.clear();
        }
        if (!o.engine.mtp_sidecar_gguf.empty() && o.mtp_depth > 0) std::cerr << "strix-cuda-qwen-serve: " << strix::mtp_depth_state_line(o.min_p) << ", mtp_depth=" << o.mtp_depth
            << ", min_p_source=" << o.min_p_source << ", draft_profile=" << o.min_p_profile
            << ", context_draft=" << qc::context_mode_name(qc::context_mode_default())
            << ", copy_rows=" << qc::copy_rows_default() << ", copy_wide=" << (qc::copy_wide_switch() < 0 ? "auto" : qc::copy_wide_switch() ? "on" : "off")
            << " (effective " << ((qc::copy_wide_switch() < 0 ? qc::copy_wide_pays(qc::copy_rows_default(), qc::copy_wide_model()) : qc::copy_wide_switch() == 1) ? "on" : "off")
            << ": wide " << qc::copy_wide_model().wide_ms << " ms vs 8-row " << qc::copy_wide_model().narrow_a_ms + 8 * qc::copy_wide_model().narrow_b_ms
            << " ms), copy_wide_accept=" << qc::copy_wide_accept_default()
            << ", context_draft_effective=" << qc::context_mode_name(qc::context_mode_default())
            << ", context_draft_applicable=" << (o.http_slots > 1 ? "cohort" : "single lane") << std::endl;
        o.engine.max_positions = engine.max_positions();  // resolved limit for admission, cache and capabilities
        std::cerr << "strix-cuda-qwen-serve: loaded " << engine.describe() << std::endl;
        std::unique_ptr<CudaQwenDflash> dflash;
        if (!o.dflash_dir.empty()) {
#if defined(STRIX_QWEN_CUDA_DFLASH)
            dflash = std::make_unique<CudaQwenDflash>(engine, o);
#else
            throw std::invalid_argument("--dflash: built without strix_spec_dflash_post_mix_cuda (configure with -DSTRIX_CUDA_CORE=ON)");
#endif
        }
        if (budget.device_capped()) {
            // Measured after the load: what is on the card + one session + margin must fit the budget (the shared plan).
            std::size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo failed");
            strix::deploy::RouteNeeds needs;
            needs.route = "qwen-serve";
            needs.session_fixed = engine.session_bytes();
            // weights + context, as measured (session 0 is already allocated and is counted as a slot below)
            needs.weights_resident = total - free > needs.session_fixed ? total - free - needs.session_fixed : 0;
            needs.slots = o.http_slots;
            needs.margin_bytes = std::uint64_t{o.slot_margin_mib} << 20U;
            auto view = budget;
            view.physical_device_bytes = total;
            const auto plan = strix::deploy::plan_memory(view, needs);
            std::cerr << "strix-cuda-qwen-serve: memory plan " << plan.json() << std::endl;
            if (plan.refused) {
                std::cerr << "strix-cuda-qwen-serve: refusing to start: " << plan.refusal << std::endl;
                return 2;
            }
        }
        const auto tokenizer = serve::BpeTokenizer::load_gguf(o.engine.model_gguf);
        serve::ApiConfig config;
        config.model_id = o.model_id;
        config.prefix_intermediate_limit = o.prefix.max_intermediate;
        config.prefix_mark_block = o.prefix.enabled ? o.prefix.block : 0U;
        config.http_slots = o.http_slots;
        config.api_key = read_key(o.api_key_file);
        config.engine_description = o.http_slots > 1
            ? "cuda-qwen-a8 (RTX, node-exact dense A8 decode, MTP verify windows, multi-session cohort windows)"
            : "cuda-qwen-a8 (RTX, node-exact dense A8 decode, MTP verify windows)";
        config.engine_progress = true;
        config.stop_tokens.push_back(tokenizer->eos_token());
        if (const auto end = tokenizer->find("<|endoftext|>"); end != UINT32_MAX) config.stop_tokens.push_back(end);
        std::sort(config.stop_tokens.begin(), config.stop_tokens.end());
        config.stop_tokens.erase(std::unique(config.stop_tokens.begin(), config.stop_tokens.end()), config.stop_tokens.end());
        // Thinking budgets (strix.thinking_policy thinking-budget-v1; Anthropic budget_tokens with
        // --http-anthropic-thinking-budget enforce): the shared selection forces the closure on the verified rows'
        // argmax (select_greedy_window), the HIP server's rule. No response_format / logprobs / logit transforms here.
        serve::ArgmaxConstraintRequests constraints(tokenizer);
        const bool mtp_windows = qc::speculation_enabled() && !o.engine.mtp_sidecar_gguf.empty() && o.mtp_depth > 0;
        const bool dflash_windows = qc::speculation_enabled() && dflash != nullptr;
        config.engine_thinking_budget = serve::thinking_closure_usable(*tokenizer, config.stop_tokens);
        config.enforce_anthropic_thinking_budget = o.anthropic_thinking_budget_enforce;
        config.constraint_execution_routes = {(mtp_windows || dflash_windows) ? "mtp-host" : "serial-host"};
        serve::GenerationQueue queue(o.max_queue);
        {
            if (const auto weights_id = qo::content_weights_id(o.engine.model_gguf, o.engine.turbo_pack); !weights_id.empty()) {
                const std::string_view tier_word = o.resolved_profile == strix::profile::Name::standard
                    ? std::string_view("exact")
                    : std::string_view(strix::profile::name(o.resolved_profile));
                const std::string levers = qo::serve_execution_levers(
                    o.engine, engine.weight_pack_id(), mtp_windows, dflash_windows, !o.vision.empty(),
                    o.vision_tensor_cores);
                serve::bind_worker_execution_identity(config.deployment, "qwen3.8", weights_id, tier_word, levers);
            } else {
                std::cerr << "strix-cuda-qwen-serve: warning: content-based weights identity unavailable; "
                             "omitting execution_identity so router admission refuses\n";
            }
            const std::uint64_t max_pos = std::max<std::uint64_t>(1U, o.engine.max_positions);
            const std::uint64_t base_bytes = engine.session_bytes_at(0U);
            const std::uint64_t max_bytes = engine.session_bytes_at(max_pos);
            const std::uint64_t kv_per_token = max_bytes > base_bytes
                ? (max_bytes - base_bytes + max_pos - 1U) / max_pos
                : 0U;
            config.deployment.capacity_provider = [&queue, slots = std::uint64_t{o.http_slots}, kv_per_token,
                                                   margin_bytes = std::uint64_t{o.slot_margin_mib} << 20U] {
                const auto q = queue.snapshot();
                serve::ServeCapacity cap{slots, q.running, std::nullopt, q.queued};
                std::size_t free_vram = 0, total_vram = 0;
                if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
                    cap.kv_bytes_free = free_vram > margin_bytes ? static_cast<std::uint64_t>(free_vram - margin_bytes) : 0U;
                    if (kv_per_token != 0U) {
                        cap.kv_bytes_per_token = kv_per_token;
                        cap.kv_bytes_total = static_cast<std::uint64_t>(total_vram);
                    }
                }
                return cap;
            };
        }
        px::Cache prefix_cache(o.engine, o.prefix);
        config.state_cache_stats = [&prefix_cache] { return prefix_cache.stats_json(); };
        // /api/status names the bound device (id, UUID, PCI, attach) next to the prefix cache counters.
        const std::string device_json = strix::device::receipt_json(strix::device::bind_cuda());
        CudaQwenDflash* dflash_ptr = dflash.get();
        config.status_extra = [&prefix_cache, device_json, &engine, &o, mtp_windows, dflash_windows, dflash_ptr](serve::Json& status) {
            status.set("expert_residency", serve::parse_json(engine.residency_json()));
            status.set("expert_residency_receipt", serve::parse_json(engine.residency_receipt_json()));
            status.set("moe_window_rows_receipt", serve::parse_json(engine.moe_rows_receipt_json()));
            status.set("expert_dispatch", qo::expert_dispatch_json(o.engine, engine.weight_pack_id(), engine.native_experts(), engine.moe_rows()));
            status.set("prefix_cache", serve::parse_json(prefix_cache.stats_json()));
            status.set("device", serve::parse_json(device_json));
            status.set("speculation", mtp_windows || dflash_windows ||
                (qc::speculation_enabled() && qc::context_mode_default() != qc::ContextMode::off));
            status.set("lane_speculation", mtp_windows && o.http_slots > 1U && qc::round_cost_enabled());
            if (dflash_ptr) status.set("dflash", serve::parse_json(dflash_ptr->status_json()));
        };
        CudaQwenEngine adapter(engine, o, prefix_cache, constraints, dflash_ptr);
        std::optional<CohortServer> cohort;  // --http-slots > 1: continuous batching; 1: the serialized queue.run path
        if (o.http_slots > 1) {
            cohort.emplace(engine, o, queue, prefix_cache, constraints, dflash_ptr);
            std::cerr << "strix-cuda-qwen-serve: " << o.http_slots << " slots (cohort decode), sessions "
                      << cuda_qwen_serve::describe(o.session) << ", prefill chunk "
                      << (o.prefill_chunk ? std::to_string(o.prefill_chunk) + " rows" : std::string("auto"))
                      << (o.prefill_overlap ? ", overlapped on a prefill stream (max " + std::to_string(o.prefill_overlap_rows) + " rows, " +
                                                  (o.prefill_poll ? "polled: decode steps run until it completes)" : "one step then wait)")
                                            : std::string(", between steps"))
                      << ", draft depth "
                      << o.cohort_depth << ", lane speculation "
                      << (mtp_windows && qc::round_cost_enabled() ? "on" : "off") << std::endl;
        }
        if (!o.prompt_files.empty())
            return run_prompt_files(o, tokenizer->vocab_size(), config.stop_tokens, queue, adapter,
                                    cohort ? &*cohort : nullptr);
        config.sampling_policy = "reject";
        if (adapter.supports_sampling()) {
            config.prepare_job = [cohort_enabled = cohort.has_value()](const serve::HttpRequest&, const serve::Json&,
                                                                     serve::GenerationJob& job) {
                if (const auto* field = unsupported_sampled_field(job, cohort_enabled))
                    throw serve::RequestFieldError(field, std::string(field) + " is unavailable with sampling");
            };
        }
#if defined(STRIX_QWEN_VISION_SERVE)
        std::unique_ptr<strix::qwen_vision::ServeVisionStack> vision_stack;
        if (!o.vision.empty()) {
            vision_stack = strix::qwen_vision::make_serve_vision_stack(o.vision,
                [&tokenizer](const std::string& text) { return tokenizer->encode(text); }, static_cast<std::uint32_t>(engine.hidden_size()),
                config.vision.media.limits,
                [tensor_cores = o.vision_tensor_cores](const strix::vision::EncoderConfig& c, const strix::vision::EncoderWeights& w) -> std::unique_ptr<strix::vision::EncoderBackend> {
                    std::string why;
                    if (!strix::vision::cuda_supported(c, &why)) throw std::runtime_error("--vision: tower not supported on the device: " + why);
                    strix::vision::CudaEncoderOptions opt;
                    opt.tensor_cores = tensor_cores;
                    auto e = std::make_unique<strix::vision::CudaEncoder>(c, opt);
                    e->load(w);
                    return e;
                },
                o.vision_prepare);
            config.vision.adapters = {vision_stack->bridge};
            config.vision.on_epoch = [](std::uint64_t) {};  // image prefixes are keyed by content (image_cache_key)
            std::cerr << "strix-cuda-qwen-serve: vision on (" << vision_stack->encoder->arithmetic() << " tower)" << std::endl;
        }
#else
        if (!o.vision.empty()) throw std::invalid_argument("--vision: built without the Qwen vision serving libraries");
#endif
        serve::ApiService api(config, tokenizer, queue, o.engine.max_positions, adapter.supports_sampling());
        serve::HttpServerConfig http;
        http.bind_address = o.bind;
        http.port = static_cast<std::uint16_t>(o.port);
        serve::HttpServer server(http, [&api](const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
            api.handle(request, response);
        });
        server.listen();
        api.set_state("ready");
        std::cerr << "strix-cuda-qwen-serve: listening on " << o.bind << ':' << server.port() << " model " << config.model_id << std::endl;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::atomic<bool> finished{false};
        std::thread http_thread([&server] { server.serve(); });
        std::thread watcher([&] {
            while (!finished.load() && !g_stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            server.stop();
            queue.shutdown();
        });
        if (cohort) cohort->run();
        else queue.run(adapter);
        finished.store(true);
        watcher.join();
        http_thread.join();
        std::cerr << "strix-cuda-qwen-serve: stopped" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strix-cuda-qwen-serve: " << e.what() << std::endl;
        return 1;
    }
}
