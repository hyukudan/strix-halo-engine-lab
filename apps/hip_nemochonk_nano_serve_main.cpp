// Single-rank HTTP worker for NemoChonk-Nano-95B (GGUF) behind strix-router DP2 replicas.
// Reuses strix::serve (ApiService, GenerationQueue, SerialSessionOwner, HttpServer,
// bind_worker_execution_identity) and strix::nemochonk::gguf_nano::NanoRunner.
// Does not define any device kernels or roll a custom HTTP server.

#include "../src/models/nemochonk/gguf_nano_adapter.cuh"
#include "../src/models/nemochonk/nano_cohort_backend.hpp"
#include "strix/env_flags.hpp"
#include "strix/models/nemochonk/nano_launch_defaults.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/serial_session_owner.hpp"
#include "strix/serve/tokenizer.hpp"
#include "strix/tokenizer/tekken.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef __HIPCC__
#define STRIX_NANO_SERVE_API(name) hip##name
#else
#define STRIX_NANO_SERVE_API(name) cuda##name
#endif

namespace strix::nemochonk::nano_serve {

namespace gn = strix::nemochonk::gguf_nano;
namespace gpu = strix::exec::gpu_rows;
namespace sv = strix::serve;
using Clock = std::chrono::steady_clock;

namespace {

std::atomic<bool> g_stop_requested{false};

extern "C" void handle_stop_signal(int) {
    g_stop_requested.store(true, std::memory_order_release);
}

std::string read_api_key(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read --api-key-file: " + path);
    std::string key((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
    if (key.empty()) throw std::invalid_argument("--api-key-file is empty");
    return key;
}

class TekkenApiTokenizer final : public sv::ApiTokenizer {
public:
    TekkenApiTokenizer(strix::tokenizer::Tekken tekken, std::uint32_t eos_id)
        : tekken_(std::move(tekken)), eos_id_(eos_id) {}

    std::vector<std::uint32_t> encode(std::string_view text, bool) const override {
        return tekken_.encode(text);
    }

    std::string decode(std::span<const std::uint32_t> tokens, bool skip_control) const override {
        return tekken_.decode(tokens, !skip_control);
    }

    std::string token_bytes(std::uint32_t token) const override {
        return tekken_.decode(std::span<const std::uint32_t>(&token, 1), true);
    }

    std::size_t vocab_size() const override {
        return tekken_.size();
    }

    std::uint32_t find(std::string_view text) const override {
        try {
            return tekken_.special(text);
        } catch (...) {
            return UINT32_MAX;
        }
    }

    std::uint32_t eos_token() const override {
        return eos_id_;
    }

    const strix::tokenizer::Tekken& raw() const noexcept { return tekken_; }

private:
    strix::tokenizer::Tekken tekken_;
    std::uint32_t eos_id_;
};

class NanoHttpEngine final : public sv::GenerationEngine {
public:
    NanoHttpEngine(gn::NanoRunner& runner, std::uint64_t context_tokens, std::uint32_t eos_id, unsigned copy_max = 0U)
        : runner_(runner), context_(context_tokens), eos_id_(eos_id), copy_max_(copy_max) {}

    sv::GenerationStats generate(sv::GenerationJob& job) override {
        if (failed_.load(std::memory_order_acquire)) {
            throw std::runtime_error("Nano engine failed during an earlier request; restart the worker");
        }
        if (job.prompt.empty() || job.prompt.size() >= context_) {
            throw std::invalid_argument("prompt is empty or fills the context");
        }
        if (job.max_tokens == 0U) {
            throw std::invalid_argument("max_tokens must be positive");
        }

        sv::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        stats.sampling = "greedy";

        if (job.on_admitted) job.on_admitted();

        try {
            const auto t_start = Clock::now();
            runner_.reset_recurrent_state();

            const bool copy = runner_.mtp_drafter && strix::envcfg::nano_copy_ngram(1U);
            strix::lookup::HistoryCopyRing history;
            if (copy) history.append(job.prompt);
            unsigned pos = 0U;
            const unsigned chunk = std::max(1U, runner_.prefill_chunk);
            for (std::size_t off = 0; off < job.prompt.size(); off += chunk) {
                if (job.client_gone && job.client_gone()) {
                    stats.finish = "cancelled";
                    stats.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                    return stats;
                }
                const auto t = static_cast<unsigned>(std::min<std::size_t>(chunk, job.prompt.size() - off));
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(runner_.pf.d_tok_ids->p, job.prompt.data() + off,
                                                     t * sizeof(unsigned), STRIX_NANO_SERVE_API(MemcpyHostToDevice),
                                                     runner_.stream));
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(runner_.d_pos.p, &pos, sizeof(unsigned),
                                                     STRIX_NANO_SERVE_API(MemcpyHostToDevice), runner_.stream));
                runner_.forward_batch_device(t, runner_.d_pos.p, false);
                if (runner_.mtp_drafter) runner_.warm_mtp_chunk(pos, t);
                pos += t;
            }

            runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
            unsigned next_id = 0U;
            unsigned bad = 0U;
            gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(&next_id, runner_.d_batch_best_id.p, sizeof(unsigned),
                                                 STRIX_NANO_SERVE_API(MemcpyDeviceToHost), runner_.stream));
            gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(&bad, runner_.bad_flag.p, sizeof(unsigned),
                                                 STRIX_NANO_SERVE_API(MemcpyDeviceToHost), runner_.stream));
            gpu::check(STRIX_NANO_SERVE_API(StreamSynchronize)(runner_.stream));
            if (bad) throw std::runtime_error("non-finite logits on prefill");

            const auto t_decode = Clock::now();
            stats.prefill_ms = std::chrono::duration<double, std::milli>(t_decode - t_start).count();

            auto is_stop = [&](std::uint32_t tok) {
                if (tok == eos_id_) return true;
                return std::find(job.stop_tokens.begin(), job.stop_tokens.end(), tok) != job.stop_tokens.end();
            };

            stats.finish = "length";
            auto emit = [&](std::uint32_t tok) {
                ++stats.generated_tokens;
                next_id = tok;
                if (job.on_tokens && !job.on_tokens(std::span<const std::uint32_t>(&tok, 1)))
                    stats.finish = "cancelled";
                else if (is_stop(tok)) stats.finish = "stop";
                else if (pos >= context_) stats.finish = "context";
            };
            ++stats.cycles;
            emit(next_id);
            while (stats.finish == "length" && stats.generated_tokens < job.max_tokens && pos < context_) {
                ++stats.cycles;
                if (runner_.mtp_drafter && context_ - pos >= 2U && job.max_tokens - stats.generated_tokens >= 2U) {
                    const unsigned remaining = static_cast<unsigned>(
                        std::min<std::uint64_t>(job.max_tokens - stats.generated_tokens, context_ - pos));
                    const unsigned max_copy_k = (copy && copy_max_) ? std::min(copy_max_, remaining - 1U) : 0U;
                    const auto proposal = (copy && max_copy_k)
                        ? strix::lookup::propose_history_copy(history, next_id, max_copy_k)
                        : strix::lookup::HistoryCopyProposal{};
                    const unsigned K = proposal.count ? proposal.count : 1U;
                    unsigned draft[strix::lookup::max_draft];
                    unsigned target[strix::lookup::max_draft + 1U];
                    const unsigned accepted = verify_round(
                        pos, next_id, K, draft, target, copy ? &history : nullptr,
                        proposal.count ? &proposal : nullptr);
                    for (unsigned i = 0U; i < accepted && stats.finish == "length"; ++i) {
                        if (copy) history.append(draft[i]);
                        ++pos;
                        emit(draft[i]);
                    }
                    if (stats.finish == "length" && stats.generated_tokens < job.max_tokens && pos < context_) {
                        ++pos;
                        emit(target[accepted]);
                    }
                    continue;
                }
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(runner_.pf.d_tok_ids->p, &next_id, sizeof(unsigned),
                                                     STRIX_NANO_SERVE_API(MemcpyHostToDevice), runner_.stream));
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(runner_.d_pos.p, &pos, sizeof(unsigned),
                                                     STRIX_NANO_SERVE_API(MemcpyHostToDevice), runner_.stream));
                if (runner_.use_graph) {
                    runner_.decode_graph.launch(runner_.stream, [&]() {
                        runner_.forward_batch_device(1U, runner_.d_pos.p, false);
                        runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
                    });
                } else {
                    runner_.forward_batch_device(1U, runner_.d_pos.p, false);
                    runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
                }
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(&next_id, runner_.d_batch_best_id.p, sizeof(unsigned),
                                                     STRIX_NANO_SERVE_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(&bad, runner_.bad_flag.p, sizeof(unsigned),
                                                     STRIX_NANO_SERVE_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_SERVE_API(StreamSynchronize)(runner_.stream));
                if (bad) throw std::runtime_error("non-finite logits at decode step " + std::to_string(stats.generated_tokens));
                ++pos;
                emit(next_id);
            }

            stats.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_decode).count();
            return stats;
        } catch (...) {
            failed_.store(true, std::memory_order_release);
            throw;
        }
    }

    [[nodiscard]] std::uint64_t context_tokens() const override { return context_; }
    [[nodiscard]] bool supports_sampling() const override { return false; }
    [[nodiscard]] bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }

private:
    unsigned verify_round(unsigned pos, unsigned token, unsigned K,
                          unsigned (&draft)[strix::lookup::max_draft],
                          unsigned (&target)[strix::lookup::max_draft + 1U],
                          strix::lookup::HistoryCopyRing* history,
                          const strix::lookup::HistoryCopyProposal* candidate) {
        auto& r = runner_;
        const unsigned prev = pos - 1U;
        unsigned bad = 0U;
        auto upload = [&](unsigned* dst, const unsigned& value) {
            gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(dst, &value, sizeof(unsigned),
                       STRIX_NANO_SERVE_API(MemcpyHostToDevice), r.stream));
        };
        auto download = [&](unsigned* dst, const unsigned* src, size_t bytes) {
            gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(dst, src, bytes,
                       STRIX_NANO_SERVE_API(MemcpyDeviceToHost), r.stream));
        };
        upload(r.d_token_id.p, token);
        upload(r.d_pos.p, prev);
        const bool copied = history && r.try_history_copy(*history, token, K, false, candidate);
        if (!copied) {
            auto round = [&]() { r.mtp_round_body(K, false); };
            if (r.use_graph) r.mtp_graphs[K].launch(r.stream, round);
            else round();
        }
        download(draft, r.d_draft_ids.p, K * sizeof(unsigned));
        download(target, r.d_batch_best_id.p, (K + 1U) * sizeof(unsigned));
        download(&bad, r.bad_flag.p, sizeof(bad));
        gpu::check(STRIX_NANO_SERVE_API(StreamSynchronize)(r.stream));
        if (bad) throw std::runtime_error("non-finite logits during MTP verify");

        unsigned accepted = 0U;
        while (accepted < K && draft[accepted] == target[accepted]) ++accepted;
        if (accepted < K) r.restore_gdp_snap(accepted);
        if (candidate) {
            r.warm_verified_copy(accepted, r.pf.h_all->p, false);
        } else if (accepted == K) {
            // The accepted draft also needs a KV entry before the next round.
            upload(r.d_pos.p, pos + K - 1U);
            r.warm_mtp_kv_batch(1U, r.pf.d_tok_ids->p + K,
                                r.pf.h_all->p + std::size_t(K - 1U) * r.cfg.hidden,
                                r.d_pos.p, false);
        }
        const float* h = r.pf.h_all->p + std::size_t(accepted) * r.cfg.hidden;
        gpu::check(STRIX_NANO_SERVE_API(MemcpyAsync)(r.mtp_prev_h.p, h, r.cfg.hidden * sizeof(float),
                   STRIX_NANO_SERVE_API(MemcpyDeviceToDevice), r.stream));
        return accepted;
    }

    gn::NanoRunner& runner_;
    std::uint64_t context_;
    std::uint32_t eos_id_;
    unsigned copy_max_;
    std::atomic<bool> failed_{false};
};

struct ServeOptions {
    std::string model_dir;
    std::vector<std::string> shard_paths;
    std::string tokenizer_path;
    std::string bind = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_id = "nemochonk_nano_95b";
    std::string profile = nano_launch::default_profile;
    std::string api_key_file;
    unsigned ctx = 8192;
    unsigned slots = 1;
    unsigned prefill_chunk = nano_launch::base_chunk;
    unsigned default_max_tokens = 256;
    unsigned max_queue = 64;
    unsigned screen_bits = 0;
    int device = 0;
    bool use_graph = true;
    bool no_mtp = false;
    std::string mtp_path;
    bool prefill_chunk_set = false;
    bool dense_fmt_set = false;
    bool head_fmt_set = false;
    bool screen_bits_set = false;
    gn::DenseFmt dense_fmt = gn::DenseFmt::BF16;
    gn::HeadFmt head_fmt = gn::HeadFmt::Auto;
};

void print_usage(std::ostream& out) {
    out << "strix-hip-nemochonk-nano-serve (DP2 replica HTTP worker)\n"
        << "  --model <dir>             Directory containing Nano-95B GGUF shards\n"
        << "  --shard <file>            Explicit GGUF shard path (repeatable)\n"
        << "  --tokenizer <tekken.json> Tokenizer JSON (default: <model>/tekken.json)\n"
        << "  --bind <addr>             Listen address (default: 127.0.0.1)\n"
        << "  --port <port>             Listen port (default: 8080)\n"
        << "  --model-id <id>           Public model id (default: nemochonk_nano_95b)\n"
        << "  --profile <exact|fast|turbo> Profile tier (default: " << nano_launch::default_profile << ")\n"
        << "  --ctx <tokens>            Context capacity (default: 8192)\n"
        << "  --slots <n>               Concurrent HTTP decode slots, 1..64 (default: 1 = serial)\n"
        << "  --prefill-chunk <tokens>  Prefill chunk size (default: 8192 on gfx1151 with ctx >=8192 and >=16 GiB free, else 4096 if >=5 GiB free, else 2048, capped at --ctx)\n"
        << "  --max-tokens <tokens>     Default max_tokens (default: 256)\n"
        << "  --max-queue <n>           Queue depth cap (default: 64)\n"
        << "  --dense-fmt <fmt>         Dense weight format override\n"
        << "  --head-fmt <fmt>          Output head format override\n"
        << "  --screen-bits <n>         Screened head bits override\n"
        << "  --device <idx>            GPU device index (default: 0)\n"
        << "  --mtp <path>              Override MTP sidecar (HTTP MTP requires --slots 1)\n"
        << "  --no-mtp, --target-only   Disable MTP loading and drafting\n"
        << "  --no-graph                Disable HIP/CUDA decode graph capture\n"
        << "  --api-key-file <path>     Optional bearer API key file\n";
}

ServeOptions parse_args(int argc, char** argv) {
    ServeOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
            return argv[++i];
        };
        if (arg == "--model" || arg == "--model-dir") opts.model_dir = next();
        else if (arg == "--shard") opts.shard_paths.push_back(next());
        else if (arg == "--tokenizer") opts.tokenizer_path = next();
        else if (arg == "--bind" || arg == "--host") opts.bind = next();
        else if (arg == "--port") {
            const unsigned long p = std::stoul(next());
            if (p > 65535UL) throw std::invalid_argument("invalid --port");
            opts.port = static_cast<std::uint16_t>(p);
        } else if (arg == "--model-id") opts.model_id = next();
        else if (arg == "--profile") opts.profile = next();
        else if (arg == "--ctx") opts.ctx = static_cast<unsigned>(std::stoul(next()));
        else if (arg == "--slots") {
            const unsigned long s = std::stoul(next());
            if (s < 1UL || s > static_cast<unsigned long>(NanoCohortBackend::kMaxSlots)) {
                throw std::invalid_argument("invalid --slots (expected 1..64)");
            }
            opts.slots = static_cast<unsigned>(s);
        }
        else if (arg == "--prefill-chunk") { opts.prefill_chunk = static_cast<unsigned>(std::stoul(next())); opts.prefill_chunk_set = true; }
        else if (arg == "--max-tokens") opts.default_max_tokens = static_cast<unsigned>(std::stoul(next()));
        else if (arg == "--max-queue") opts.max_queue = static_cast<unsigned>(std::stoul(next()));
        else if (arg == "--dense-fmt") { opts.dense_fmt = gn::parse_dense_fmt(next()); opts.dense_fmt_set = true; }
        else if (arg == "--head-fmt") { opts.head_fmt = gn::parse_head_fmt(next()); opts.head_fmt_set = true; }
        else if (arg == "--screen-bits") { opts.screen_bits = static_cast<unsigned>(std::stoul(next())); opts.screen_bits_set = true; }
        else if (arg == "--device") opts.device = std::stoi(next());
        else if (arg == "--mtp") opts.mtp_path = next();
        else if (arg == "--no-mtp" || arg == "--target-only") opts.no_mtp = true;
        else if (arg == "--no-graph") opts.use_graph = false;
        else if (arg == "--api-key-file") opts.api_key_file = next();
        else if (arg == "--help" || arg == "-h") {
            print_usage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    // Apply verified tier defaults matching strix-nemochonk-run (explicit flags always win).
    if (opts.profile == "exact") {
        gn::validate_exact_gdp();
        if (!opts.dense_fmt_set) opts.dense_fmt = gn::DenseFmt::BF16;
        if (!opts.head_fmt_set || opts.head_fmt == gn::HeadFmt::Auto) opts.head_fmt = gn::HeadFmt::BF16;
        if (!opts.screen_bits_set) opts.screen_bits = 8U;
    } else if (opts.profile == "fast") {
        if (!opts.dense_fmt_set) opts.dense_fmt = gn::DenseFmt::Q8_0;
        if (!opts.head_fmt_set) opts.head_fmt = gn::HeadFmt::Q8_0;
        if (!opts.screen_bits_set) opts.screen_bits = 6U;
    } else if (opts.profile == "turbo") {
        if (!opts.dense_fmt_set) opts.dense_fmt = gn::DenseFmt::IU4;
        if (!opts.head_fmt_set) opts.head_fmt = gn::HeadFmt::IU4;
    } else {
        throw std::invalid_argument("invalid --profile (expected exact|fast|turbo): " + opts.profile);
    }
    nano_launch::validate_exact(opts.profile, gn::dense_fmt_name(opts.dense_fmt), gn::head_fmt_name(opts.head_fmt));
    const bool allow_k1 = opts.slots > 1U && !opts.no_mtp && strix::envcfg::nano_http_k1();
    if (opts.no_mtp) opts.mtp_path.clear();
    if (opts.slots > 1U && !allow_k1 && !opts.mtp_path.empty())
        throw std::invalid_argument("--mtp requires serial HTTP (--slots 1)");

    if (!opts.model_dir.empty()) {
        auto found = gn::discover_gguf_shards(opts.model_dir);
        opts.shard_paths.insert(opts.shard_paths.end(), found.begin(), found.end());
    }
    if (opts.shard_paths.empty()) {
        throw std::invalid_argument("no GGUF shards found (supply --model or --shard)");
    }
    const bool eligible = nano_launch::http_mtp_eligible(opts.profile, opts.slots, opts.no_mtp, allow_k1);
    if (eligible && opts.mtp_path.empty())
        opts.mtp_path = gn::discover_mtp_for_model(opts.model_dir, opts.shard_paths);
    nano_launch::validate_http_mtp(opts.slots, !opts.mtp_path.empty());
    nano_launch::validate_drafts(opts.profile, opts.slots, opts.mtp_path.empty() ? 0U : 1U);
    if (opts.tokenizer_path.empty() && !opts.model_dir.empty()) {
        const auto candidate = std::filesystem::path(opts.model_dir) / "tekken.json";
        if (std::filesystem::exists(candidate)) opts.tokenizer_path = candidate.string();
    }
    if (opts.tokenizer_path.empty()) {
        throw std::invalid_argument("tokenizer missing (supply --tokenizer <tekken.json>)");
    }
    return opts;
}

void apply_default_prefill_chunk(gn::NanoRunner& runner, unsigned ctx, bool prefill_chunk_set) {
#ifdef __HIPCC__
    constexpr auto backend = nano_launch::Backend::hip;
    const bool large_chunk_target = !prefill_chunk_set && gn::is_gfx1151_wave32();
#else
    constexpr auto backend = nano_launch::Backend::cuda;
    constexpr bool large_chunk_target = false;
#endif
    std::size_t free_b = 0, total_b = 0;
    if (!prefill_chunk_set && runner.ep_world == 1U)
        gpu::check(STRIX_NANO_SERVE_API(MemGetInfo)(&free_b, &total_b));
    runner.prefill_chunk = nano_launch::prefill_chunk(
        backend, runner.ep_world, ctx, free_b, prefill_chunk_set, runner.prefill_chunk, large_chunk_target);
    if (!prefill_chunk_set && runner.ep_world == 1U && ctx > runner.prefill_chunk &&
        runner.prefill_chunk == nano_launch::base_chunk)
        std::cerr << "strix serve: nemochonk nano prefill_chunk falling back to " << runner.prefill_chunk
                  << " (free_vram=" << (free_b >> 20) << " MiB)" << std::endl;
}

std::string compute_weights_identity(const std::vector<std::string>& shards) {
    std::vector<strix::ModelContentFile> files;
    files.reserve(shards.size());
    for (const auto& path : shards) {
        const std::filesystem::path p(path);
        files.push_back({p.filename().string(), p});
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
        return a.logical_name < b.logical_name;
    });
    return strix::model_content_identity_hex(strix::build_model_content_identity(files));
}

std::string compute_file_identity(const std::string& path) {
    const std::filesystem::path p(path);
    const strix::ModelContentFile f{p.filename().string(), p};
    return strix::model_content_identity_hex(
        strix::hash_single_model_content_file(f, strix::FileHashPolicy::cached).content_identity);
}

} // namespace

int run(int argc, char** argv) {
    const ServeOptions opts = parse_args(argc, argv);

    gpu::check(STRIX_NANO_SERVE_API(SetDevice)(opts.device));

    gn::GgufSet set;
    for (std::size_t i = 0; i < opts.shard_paths.size(); ++i) {
        set.parse_shard(opts.shard_paths[i], i == 0, false);
    }
    if (!set.all_intact()) throw std::runtime_error("GGUF shard bounds check failed");

    gn::NanoRunner runner(set.cfg, opts.ctx, opts.use_graph, /*max_batch=*/std::max(16U, opts.slots));
    runner.local_gdp_heads = set.cfg.gdp_heads;
    runner.local_attn_heads = set.cfg.attn_heads;
    runner.prefill_chunk = std::max(1U, opts.prefill_chunk);
    const unsigned copy_max = (opts.slots == 1U && !opts.mtp_path.empty() && strix::envcfg::nano_copy_ngram(1U))
        ? strix::envcfg::number<unsigned>("STRIX_NANO_COPY_MAX", 7U, 0U, strix::lookup::max_draft)
        : 0U;
    const unsigned mtp_draft_cap = opts.mtp_path.empty() ? 0U : std::max(1U, copy_max);
    const char* rot_raw = strix::envcfg::lookup_unrecorded("STRIX_NANO_SCREEN_HEAD_ROT");
    const bool rot_explicit = (rot_raw != nullptr && rot_raw[0] != '\0');
    bool rotate_head = false;
    if (rot_explicit) {
        rotate_head = strix::envcfg::flag("STRIX_NANO_SCREEN_HEAD_ROT", false, strix::EnvFlagMatch::exact);
        if (rotate_head &&
            !gn::NanoScreenHead::admits_rotation(opts.profile, opts.slots, opts.head_fmt == gn::HeadFmt::IU4,
                                                 /*use_external=*/false, mtp_draft_cap)) {
            throw std::invalid_argument("Rotated head requires TURBO single-request IU4 AR or native MTP K=1..7");
        }
    }
#ifdef __HIPCC__
    runner.route_combine_fast = opts.profile == "turbo" && set.cfg.experts == 512U && set.cfg.top_k == 10U &&
                                set.cfg.latent == 768U && strix::envcfg::flag("STRIX_NANO_ROUTE_COMBINE_FAST", true) &&
                                gn::gfx1151_wave32();
    // Match HIP CLI dispatch before scratch sizing and graph capture.
    // The enabled() helpers still honor explicit environment overrides.
    if (opts.profile == "turbo" && gn::is_gfx1151_wave32()) {
        // W13-208 L1P_SIG verified TURBO prefill defaults (all opt-out via =0).
        gn::dense_iu4a4_turbo_default() = (opts.dense_fmt == gn::DenseFmt::IU4);
        gn::gdp_direct_pf_turbo_default() = true;
        gn::gdp6_epilogue_turbo_default() = true;
        gn::gdp_xconv_fp16_turbo_default() = true;
        gn::gdp_qkv_fp16_turbo_default() = gn::dense_iu4a4_enabled() &&
            gn::gdp6_epilogue_enabled() && gn::gdp_direct_pf_enabled();
    }
    gn::t8_q8_1_turbo_default() = opts.profile == "turbo";
    gn::moe_q8_1_turbo_default() = opts.profile == "turbo";
    hipDeviceProp_t prop{};
    gpu::check(STRIX_NANO_SERVE_API(GetDeviceProperties)(&prop, opts.device));
    runner.init_q8_fast(opts.profile, opts.dense_fmt, prop);
    if (opts.profile == "turbo") {
        // Resolve once before capture. 1 selects the two-wave trial, 8 the wider CTA (default on gfx1151 TURBO).
        const int mode = strix::envcfg::choice("STRIX_NANO_SHARED_DOWN_FAST", {"0", "1", "2", "8"},
                                               gn::is_gfx1151_wave32() ? 3 : 0);
        const bool sparse = strix::envcfg::flag("STRIX_NANO_SHARED_DOWN_SPARSE", false);
        if (strix::envcfg::flag("STRIX_NANO_SHARED_DOWN_COL", false)) {
            if (!gn::is_gfx1151_wave32() || opts.dense_fmt != gn::DenseFmt::IU4 || runner.local_shexp_inter != 4096U)
                throw std::invalid_argument("shared down column mode requires gfx1151 Wave32, IU4 and local K=4096");
            runner.shared_down_mode = gn::NanoRunner::DownMode::column;
        } else if ((sparse || mode) && gn::is_gfx1151_wave32()) {
            using Down = strix::core::iu4_retile::K4096Mode;
            runner.shared_down_mode = sparse ? Down::sparse : (mode == 3 ? Down::eight : Down::two);
        }
    }
#endif

    runner.split_kv_enabled = nano_launch::split_kv(
        opts.profile, strix::envcfg::lookup_unrecorded("STRIX_NANO_SPLIT_KV"),
        opts.profile == "exact" && gn::wmma_decode_enabled());
    const bool beta_alpha_a4_default = (opts.profile == "turbo") && gn::dense_iu4a4_enabled();
    const bool beta_alpha_a4 = strix::envcfg::nano_gdp_beta_alpha_a4(beta_alpha_a4_default);
    if (beta_alpha_a4 && (opts.profile == "exact" || !gn::dense_iu4a4_enabled())) {
        throw std::invalid_argument("STRIX_NANO_GDP_BETA_ALPHA_A4=1 requires fast/turbo and STRIX_NANO_DENSE_IU4A4=1");
    }
    if (gn::dense_iu4a4_enabled() && opts.dense_fmt != gn::DenseFmt::IU4) {
        throw std::runtime_error("STRIX_NANO_DENSE_IU4A4=1 requires --dense-fmt iu4");
    }
#ifdef __HIPCC__
    if (gn::gdp_qkv_fp16_enabled() && (opts.profile == "exact" || !gn::dense_iu4a4_enabled() ||
                                       !gn::gdp6_epilogue_enabled() || !gn::gdp_direct_pf_enabled())) {
        throw std::invalid_argument("STRIX_NANO_GDP_QKV_FP16=1 requires fast/turbo, STRIX_NANO_DENSE_IU4A4=1, "
                                    "STRIX_NANO_GDP6_EPILOGUE=1 and STRIX_NANO_GDP_DIRECT_PF=1");
    }
#endif
    if (gn::bf16_band128_enabled()) {
        throw std::invalid_argument(
            "STRIX_NANO_BF16_BAND128 is not supported by hip_nemochonk_nano_serve "
            "(HTTP worker does not call pack_all_dense_bf16_band128); unset it or set STRIX_NANO_BF16_BAND128=0");
    }

    const bool keep_dead_indexer = (strix::envcfg::lookup_unrecorded("STRIX_NANO_KEEP_DEAD_INDEXER") != nullptr) ||
                                   (strix::envcfg::lookup_unrecorded("STRIX_NANO_INDEXER_FORCE") != nullptr);
    runner.skip_indexer = !keep_dead_indexer;
#ifdef __HIPCC__
    const bool turbo_gfx1151 = (opts.profile == "turbo") && gn::gfx1151_wave32();
    const bool dsa_topk_default = turbo_gfx1151 && runner.ep_world == 1U && opts.slots == 1U &&
        runner.local_attn_heads == 16U && runner.cfg.head_dim == 256U &&
        !strix::envcfg::lookup_unrecorded("STRIX_NANO_ATTN_SCALAR");
    if (strix::envcfg::flag("STRIX_NANO_DSA_TOPK", dsa_topk_default, strix::EnvFlagMatch::exact)) {
        runner.skip_indexer = gn::nano_dsa::skip_indexer(runner.cfg, opts.ctx, keep_dead_indexer);
        runner.dsa_topk = opts.ctx > runner.cfg.idx_top_k;
        if (runner.dsa_topk && (opts.profile == "exact" || runner.ep_world != 1U || opts.slots != 1U ||
            runner.local_attn_heads != 16U || runner.cfg.head_dim != 256U || !gn::gfx1151_wave32() ||
            strix::envcfg::lookup_unrecorded("STRIX_NANO_ATTN_SCALAR")))
            throw std::invalid_argument("STRIX_NANO_DSA_TOPK requires non-exact single-stream, single-rank gfx1151 wave32 WMMA 16x256 prefill");
    }
    runner.dsa_selected_64 = runner.dsa_topk &&
        strix::envcfg::nano_dsa_selected_64(turbo_gfx1151);
    runner.moe_regw = strix::envcfg::flag("STRIX_NANO_MOE_REGW",
        turbo_gfx1151 && runner.ep_world == 1U && runner.prefill_mode != gn::NanoRunner::PrefillMode::ring,
        strix::EnvFlagMatch::exact);
    runner.moe_regw_fast_up16 = opts.profile != "exact" &&
        strix::envcfg::flag("STRIX_NANO_MOE_REGW_FAST_UP16", opts.profile == "turbo", strix::EnvFlagMatch::exact);
    if (runner.moe_regw && opts.profile == "exact")
        throw std::invalid_argument("STRIX_NANO_MOE_REGW is unqualified for --profile exact");
    runner.store.regw_admitted = runner.moe_regw;
#endif

    for (std::size_t i = 0; i < set.shards.size(); ++i) {
        runner.store.load_shard_fast(set, i, /*ep_rank=*/0U, /*ep_world=*/1U, /*tp2_moe=*/false);
    }
#ifdef __HIPCC__
    runner.moe_regw = runner.store.regw_admitted;
#endif
    runner.init_layers(set);
#ifdef __HIPCC__
    const bool adaptive_splits = nano_launch::hip_adaptive_splits(
        opts.profile, opts.slots, gn::is_gfx1151_wave32(), runner.split_kv_enabled,
        strix::envcfg::lookup_unrecorded("STRIX_ATTN_ALPHA_SKIP") ||
            strix::envcfg::lookup_unrecorded("STRIX_ATTN_SPLIT_MERGE_SHARE"),
        nano_launch::AdaptiveSplits::automatic);
    for (auto &entry : runner.attn_cache) entry.second->adaptive_splits = adaptive_splits;
#else
    const bool adaptive_splits = false;
#endif
    if (!opts.mtp_path.empty()) {
        runner.load_mtp(opts.mtp_path);
        if (!runner.mtp_drafter) throw std::runtime_error("MTP sidecar did not load");
#ifndef __HIPCC__
        runner.fuse_verify = opts.profile == "turbo" && strix::envcfg::nano_gdp_fuse_verify();
#endif
    }
    const bool http_k1 = opts.slots > 1U && runner.mtp_drafter != nullptr;
    const unsigned snapshot_rows = runner.mtp_drafter ? (std::max(1U, copy_max) + 1U) : 1U;
    const unsigned verify_rows = runner.mtp_drafter ? std::max(snapshot_rows, 2U * opts.slots) : 1U;
    if (runner.mtp_drafter) {
        runner.ensure_gdp_snaps(snapshot_rows);
    }

    // Non-destructive pair-down packing: HTTP serving runs repeated prefill+decode cycles,
    // so keep original B17 tensors alive (never call nano_w2_pair_sparse::rotate()).
    bool pair_down_prepared = false;
    if (opts.slots == 1U && runner.ep_world == 1U && !runner.tp2_moe) {
        gn::prepare_pair_down(runner.store, set.cfg.experts, runner.stream);
        if (runner.mtp_drafter)
            gn::prepare_pair_down(runner.mtp_drafter->store, runner.mtp_drafter->cfg.experts, runner.stream);
        pair_down_prepared = gn::nano_w2_pair_sparse::enabled() && gn::pair_device_admitted();
    }

    const bool compact = runner.mtp_drafter && gn::compact_mtp_drafter(opts.profile);
    const auto draft_fmt = compact ? gn::DenseFmt::IU4 : gn::DenseFmt::BF16;
    const unsigned shortlist_k = compact ? gn::kDraftShortlist : 0U;
#ifdef __HIPCC__
    if (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_SOA")) {
        runner.store.split_all_mxfp4_to_soa(runner.stream, "Main");
        if (runner.mtp_drafter) runner.mtp_drafter->store.split_all_mxfp4_to_soa(runner.stream, "MTP");
    }
    bool a4_from_bf16 = false;
    if (opts.dense_fmt != gn::DenseFmt::BF16) {
        const bool is_turbo = (opts.profile == "turbo");
        const bool build_a4 = gn::dense_iu4a4_enabled() && opts.dense_fmt == gn::DenseFmt::IU4;
        a4_from_bf16 = build_a4 && strix::envcfg::flag("STRIX_NANO_A4_FROM_BF16", is_turbo);
        // Dense quantization replaces the BF16 buffers used by the direct image builder.
        if (a4_from_bf16)
            runner.store.build_all_a4w4_dense<true>(runner.stream, "Main", runner.local_gdp_heads, runner.cfg.hidden,
                                                    is_turbo, is_turbo);
        runner.store.quantize_all_dense(opts.dense_fmt, runner.stream, "Main");
        if (runner.shared_down_mode == gn::NanoRunner::DownMode::column) runner.prepare_down_columns();
        if (build_a4 && !a4_from_bf16)
            runner.store.build_all_a4w4_dense<false>(runner.stream, "Main", runner.local_gdp_heads, runner.cfg.hidden,
                                                     is_turbo, is_turbo);
    }
    const gn::HeadFmt eff_head_fmt =
        (opts.head_fmt == gn::HeadFmt::Auto)
            ? (opts.dense_fmt != gn::DenseFmt::BF16 ? gn::HeadFmt::Q8_0 : gn::HeadFmt::BF16)
            : opts.head_fmt;
    unsigned eff_screen_bits = opts.screen_bits;
    if (eff_head_fmt == gn::HeadFmt::IU4) {
        runner.store.quantize_output_head_iu4(runner.stream, set.cfg.vocab);
        runner.use_iu4_head = true;
    } else if (eff_head_fmt == gn::HeadFmt::Q8_0) {
        runner.store.quantize_output_head_q8(runner.stream, set.cfg.vocab);
        if (!opts.screen_bits_set) eff_screen_bits = 6U;
    }
    gn::setup_mtp_drafter(runner, set, draft_fmt, shortlist_k, {});
    apply_default_prefill_chunk(runner, opts.ctx, opts.prefill_chunk_set);
    runner.ensure_prefill_scratch(std::max(runner.prefill_chunk, verify_rows));
    if (opts.slots >= 2U) {
        // Initialize multi-slot before init_screened_head so the screened head sizes for opts.slots.
        runner.init_multislot(opts.slots, /*with_mtp=*/http_k1);
    }
    runner.init_screened_head(eff_screen_bits);
    if (http_k1 && runner.screened_head && runner.screened_head->max_lanes < verify_rows)
        throw std::runtime_error("HTTP K=1 exceeds screened head capacity");
    const bool hc_f16_out = gn::NanoRunner::hc_f16_out_enabled();
#else
    const bool a4_from_bf16 = false;
    const gn::HeadFmt eff_head_fmt = opts.head_fmt;
    const unsigned eff_screen_bits = opts.screen_bits;
    gn::setup_mtp_drafter(runner, set, draft_fmt, shortlist_k, {});
    apply_default_prefill_chunk(runner, opts.ctx, opts.prefill_chunk_set);
    runner.ensure_prefill_scratch(std::max(runner.prefill_chunk, verify_rows));
    if (opts.slots >= 2U) {
        runner.init_multislot(opts.slots, /*with_mtp=*/http_k1);
    }
    const bool hc_f16_out = false;
#endif
    if (!rot_explicit) {
#ifdef __HIPCC__
        constexpr unsigned rot_max_drafts = 7U; // T=1..8
#else
        constexpr unsigned rot_max_drafts = 3U; // T=1..4
#endif
        const auto& out_w = runner.store.req("output.weight");
        const bool rot_shape = runner.cfg.hidden == strix::core::screen_head_rot::width &&
                               runner.cfg.vocab == strix::core::screen_head_rot::rows &&
                               out_w.dtype == gn::GgmlType::IU4_G64_SOA &&
                               out_w.dev &&
                               out_w.dev->n == strix::core::screen_head_rot::rows *
                                                   (strix::core::screen_head_rot::width / 2 +
                                                    strix::core::screen_head_rot::width / 32);
        const bool auto_rot = gn::NanoRunner::rot_device_supported() && rot_shape && runner.ep_world == 1U &&
                              opts.profile == "turbo" && opts.slots == 1U && eff_head_fmt == gn::HeadFmt::IU4 &&
                              mtp_draft_cap <= rot_max_drafts;
        rotate_head = auto_rot;
        strix::envcfg::record("STRIX_NANO_SCREEN_HEAD_ROT", rot_raw, auto_rot ? "1" : "0");
    }
    if (rotate_head) {
        runner.init_rotated();
    } else {
        runner.init_iu4_greedy(opts.profile, opts.slots);
    }
    gpu::check(STRIX_NANO_SERVE_API(DeviceSynchronize)());

#ifdef STRIX_NANO_USE_HIPBLAS
    const bool use_hipblas = true;
#else
    const bool use_hipblas = false;
#endif

    auto tekken = strix::tokenizer::Tekken(opts.tokenizer_path);
    auto tokenizer = std::make_shared<TekkenApiTokenizer>(std::move(tekken), set.cfg.eos_id);
    const std::string tok_identity = compute_file_identity(opts.tokenizer_path);

    sv::ApiConfig config;
    config.model_id = opts.model_id;
    config.engine_description = "NemoChonk-Nano-95B GGUF HTTP worker (DP2 replica)";
    config.profile_name = opts.profile;
    config.default_max_tokens = opts.default_max_tokens;
    config.api_key = read_api_key(opts.api_key_file);
    config.stop_tokens = {set.cfg.eos_id};
    config.sampling_policy = "reject";
    config.request_timings = true;
    config.http_slots = (opts.slots >= 2U) ? opts.slots : 1U;

    // Minimal Tekken chat handler: refuse multi-turn/system/tools explicitly rather than mis-rendering under a Qwen template.
    config.prepare_chat = [tokenizer](const sv::Json& body) -> sv::ApiChatPrompt {
        const auto* tools = body.find("tools");
        if (tools && !tools->is_null() && !(tools->is_array() && tools->as_array().empty())) {
            throw std::invalid_argument("nemochonk-nano-serve: tools are not supported on /v1/chat/completions");
        }
        const auto* msgs = body.find("messages");
        if (!msgs || !msgs->is_array() || msgs->as_array().size() != 1U) {
            throw std::invalid_argument(
                "nemochonk-nano-serve: /v1/chat/completions supports only a single user message without tools; use /v1/completions");
        }
        const auto& m = msgs->as_array()[0];
        const auto* role = m.find("role");
        const auto* content = m.find("content");
        if (!role || !role->is_string() || role->as_string() != "user" || !content || !content->is_string()) {
            throw std::invalid_argument(
                "nemochonk-nano-serve: /v1/chat/completions requires one string user message; use /v1/completions");
        }
        sv::ApiChatPrompt prompt;
        prompt.tokens = tokenizer->raw().chat(content->as_string(), "high", {});
        return prompt;
    };

    // Prepend BOS on /v1/completions when missing (models/nemochonk_nano_95b.toml: add_bos_token = true).
    const std::uint32_t bos_id = set.cfg.bos_id;
    config.prepare_job = [bos_id](const sv::HttpRequest& req, const sv::Json&, sv::GenerationJob& job) {
        if (req.path == "/v1/completions" && (job.prompt.empty() || job.prompt.front() != bos_id)) {
            job.prompt.insert(job.prompt.begin(), bos_id);
        }
    };

    auto weights = opts.shard_paths;
    if (runner.mtp_drafter) weights.push_back(opts.mtp_path);
    const std::string weights_hex = compute_weights_identity(weights);
    std::ostringstream levers;
#ifdef __HIPCC__
    const bool route_combine_fast_on = runner.route_combine_fast;
    const int shared_down_mode_val = static_cast<int>(runner.shared_down_mode);
    const bool gdp_direct_pf_on = gn::gdp_direct_pf_enabled();
    const bool gdp6_epilogue_on = gn::gdp6_epilogue_enabled();
    const bool gdp_xconv_fp16_on = gn::gdp_xconv_fp16_enabled();
    const bool gdp_qkv_fp16_on = gn::gdp_qkv_fp16_enabled();
    const bool moe_regw_on = runner.moe_regw;
    const bool moe_regw_fast_up16_on = runner.moe_regw_fast_up16;
    const bool dsa_topk_on = runner.dsa_topk;
    const bool dsa_selected_64_on = runner.dsa_selected_64;
#else
    const bool route_combine_fast_on = false;
    const int shared_down_mode_val = 0;
    const bool gdp_direct_pf_on = false;
    const bool gdp6_epilogue_on = false;
    const bool gdp_xconv_fp16_on = false;
    const bool gdp_qkv_fp16_on = false;
    const bool moe_regw_on = false;
    const bool moe_regw_fast_up16_on = false;
    const bool dsa_topk_on = false;
    const bool dsa_selected_64_on = false;
#endif
    levers << "dfmt=" << gn::dense_fmt_name(opts.dense_fmt)
           << ",hfmt=" << gn::head_fmt_name(eff_head_fmt)
           << ",screen_bits=" << eff_screen_bits
           << ",rot=" << (runner.rotated ? 1 : 0)
           << ",iu4_greedy=" << (runner.iu4_greedy ? 1 : 0)
           << ",w2_pair_sparse=" << (pair_down_prepared ? 1 : 0)
           << ",mtp=" << (runner.mtp_drafter ? 1 : 0)
           << ",copy_max=" << copy_max
           << ",draft_fmt=" << (runner.mtp_drafter ? gn::dense_fmt_name(draft_fmt) : "off")
           << ",draft_shortlist_k=" << runner.draft_shortlist_k
           << ",split_kv=" << (runner.split_kv_enabled ? 1 : 0)
           << ",adaptive_splits=" << (adaptive_splits ? 1 : 0)
           << ",skip_idx=" << (runner.skip_indexer ? 1 : 0)
           << ",dsa_topk=" << (dsa_topk_on ? 1 : 0)
           << ",dsa_selected_64=" << (dsa_selected_64_on ? 1 : 0)
           << ",sd_mode=" << shared_down_mode_val
           << ",rc=" << (route_combine_fast_on ? 1 : 0)
           << ",dense_iu4a4=" << (gn::dense_iu4a4_enabled() ? 1 : 0)
           << ",a4_from_bf16=" << (a4_from_bf16 ? 1 : 0)
           << ",gdp_direct_pf=" << (gdp_direct_pf_on ? 1 : 0)
           << ",gdp6_epilogue=" << (gdp6_epilogue_on ? 1 : 0)
           << ",gdp_xconv_fp16=" << (gdp_xconv_fp16_on ? 1 : 0)
           << ",gdp_qkv_fp16=" << (gdp_qkv_fp16_on ? 1 : 0)
           << ",beta_alpha_a4=" << (beta_alpha_a4 ? 1 : 0)
           << ",moe_regw=" << (moe_regw_on ? 1 : 0)
           << ",moe_regw_fast_up16=" << (moe_regw_fast_up16_on ? 1 : 0)
           << ",hc_f16_out=" << (hc_f16_out ? 1 : 0)
           << ",t8_q8_1=" << gn::t8_q8_1_enabled()
           << ",moe_q8_1=" << gn::moe_q8_1_enabled()
           << ",wmma_decode=" << (gn::wmma_decode_enabled() ? 1 : 0)
           << ",bf16_band128=" << (gn::bf16_band128_enabled() ? 1 : 0)
           << ",prefill_chunk=" << runner.prefill_chunk
           << ",ctx=" << opts.ctx
           << ",hipblas=" << (use_hipblas ? 1 : 0)
           << ",router_bias=score"
           << ",tok=" << tok_identity;
    if (opts.slots >= 2U) {
        levers << ",slots=" << opts.slots;
    }
    sv::bind_worker_execution_identity(config.deployment, "nemochonk", weights_hex, opts.profile, levers.str());

    sv::GenerationQueue queue(opts.max_queue);
    const unsigned capacity_slots = (opts.slots >= 2U) ? opts.slots : 1U;
    config.deployment.capacity_provider = [&queue, capacity_slots] {
        const auto q = queue.snapshot();
        return sv::fixed_slot_capacity(capacity_slots, q.running, q.queued, std::nullopt);
    };
    const int gpu_device = opts.device;
    config.device_memory_provider = [&runner, gpu_device] {
        sv::DeviceMemoryStatus mem;
        std::size_t free_b = 0, total_b = 0;
        if (STRIX_NANO_SERVE_API(SetDevice)(gpu_device) == STRIX_NANO_SERVE_API(Success) &&
            STRIX_NANO_SERVE_API(MemGetInfo)(&free_b, &total_b) == STRIX_NANO_SERVE_API(Success)) {
            mem.device_total_bytes = total_b;
            mem.device_free_bytes = free_b;
            mem.device_used_bytes = total_b >= free_b ? total_b - free_b : 0U;
        }
        mem.weights_bytes = runner.store.total_bytes;
        if (runner.mtp_drafter) mem.weights_bytes += runner.mtp_drafter->store.total_bytes;
        return std::optional<sv::DeviceMemoryStatus>(mem);
    };
    config.status_extra = [&runner, &opts, draft_fmt, eff_head_fmt, eff_screen_bits, hc_f16_out, use_hipblas,
                           adaptive_splits, pair_down_prepared, copy_max, route_combine_fast_on, shared_down_mode_val,
                           a4_from_bf16, gdp_direct_pf_on, gdp6_epilogue_on, gdp_xconv_fp16_on, gdp_qkv_fp16_on,
                           beta_alpha_a4, moe_regw_on, moe_regw_fast_up16_on, dsa_topk_on,
                           dsa_selected_64_on](sv::Json& status) {
        status.set("model_family", sv::Json("nemochonk"));
        status.set("ctx", sv::Json(static_cast<std::uint64_t>(opts.ctx)));
        status.set("prefill_chunk", sv::Json(static_cast<std::uint64_t>(runner.prefill_chunk)));
        status.set("split_kv", sv::Json(runner.split_kv_enabled));
        status.set("adaptive_splits", sv::Json(adaptive_splits));
        status.set("skip_indexer", sv::Json(runner.skip_indexer));
        status.set("dsa_topk", sv::Json(dsa_topk_on));
        status.set("dsa_selected_64", sv::Json(dsa_selected_64_on));
        status.set("rot_head", sv::Json(runner.rotated != nullptr));
        status.set("iu4_greedy", sv::Json(runner.iu4_greedy != nullptr));
        status.set("w2_pair_sparse", sv::Json(pair_down_prepared));
        status.set("copy_max", sv::Json(static_cast<std::uint64_t>(copy_max)));
        status.set("shared_down_mode", sv::Json(static_cast<std::uint64_t>(shared_down_mode_val)));
        status.set("route_combine_fast", sv::Json(route_combine_fast_on));
        status.set("dense_iu4a4", sv::Json(gn::dense_iu4a4_enabled()));
        status.set("a4_from_bf16", sv::Json(a4_from_bf16));
        status.set("gdp_direct_pf", sv::Json(gdp_direct_pf_on));
        status.set("gdp6_epilogue", sv::Json(gdp6_epilogue_on));
        status.set("gdp_xconv_fp16", sv::Json(gdp_xconv_fp16_on));
        status.set("gdp_qkv_fp16", sv::Json(gdp_qkv_fp16_on));
        status.set("beta_alpha_a4", sv::Json(beta_alpha_a4));
        status.set("moe_regw", sv::Json(moe_regw_on));
        status.set("moe_regw_fast_up16", sv::Json(moe_regw_fast_up16_on));
        status.set("hc_f16_out", sv::Json(hc_f16_out));
        status.set("t8_q8_1", sv::Json(gn::t8_q8_1_enabled()));
        status.set("moe_q8_1", sv::Json(gn::moe_q8_1_enabled()));
        status.set("wmma_decode", sv::Json(gn::wmma_decode_enabled()));
        status.set("bf16_band128", sv::Json(gn::bf16_band128_enabled()));
        status.set("hipblas", sv::Json(use_hipblas));
        status.set("dense_fmt", sv::Json(std::string(gn::dense_fmt_name(opts.dense_fmt))));
        status.set("head_fmt", sv::Json(std::string(gn::head_fmt_name(eff_head_fmt))));
        status.set("screen_bits", sv::Json(static_cast<std::uint64_t>(eff_screen_bits)));
        status.set("multislot_k1_supported", sv::Json(nano_launch::http_multislot_k1_supported));
        status.set("mtp", sv::Json(runner.mtp_drafter != nullptr));
        status.set("draft_fmt", sv::Json(std::string(runner.mtp_drafter ? gn::dense_fmt_name(draft_fmt) : "off")));
        status.set("draft_shortlist_k", sv::Json(static_cast<std::uint64_t>(runner.draft_shortlist_k)));
        status.set("use_graph", sv::Json(runner.use_graph));
        if (opts.slots >= 2U) {
            status.set("slots", sv::Json(static_cast<std::uint64_t>(opts.slots)));
        }
    };

    std::unique_ptr<NanoHttpEngine> serial_engine;
    std::unique_ptr<sv::SerialSessionOwner> serial_owner;
    std::unique_ptr<NanoCohortBackend> cohort_backend;
    std::unique_ptr<sv::CohortSession> cohort_session;
    sv::SessionRuntime* runtime_ptr = nullptr;
    if (opts.slots >= 2U) {
        cohort_backend = std::make_unique<NanoCohortBackend>(runner, opts.slots, opts.ctx);
        // A plain backend cannot propose drafts or commit two-row windows.
        if (http_k1 && (!cohort_backend->device_drafts() ||
                        cohort_backend->max_round_verify_rows() < verify_rows))
            throw std::runtime_error("Nano cohort backend lacks HTTP K=1 device drafts or verifier capacity");
        sv::CohortConfig cohort_cfg;
        cohort_cfg.context_draft = false;
        cohort_cfg.max_draft = http_k1 ? 1U : 0U;
        cohort_cfg.prompt_slice = opts.ctx;
        cohort_cfg.prompt_group = sv::PrefillGroupPolicy::from_process_env(sv::PrefillGroupPolicy::Mode::off);
        cohort_cfg.forward_prompts = false;
        cohort_cfg.burst_one_pass = false;
        cohort_session = std::make_unique<sv::CohortSession>(queue, *cohort_backend, std::move(cohort_cfg));
        cohort_session->configure_api(config);
        runtime_ptr = &cohort_session->runtime();
    } else {
        serial_engine = std::make_unique<NanoHttpEngine>(runner, opts.ctx, set.cfg.eos_id, copy_max);
        serial_owner = std::make_unique<sv::SerialSessionOwner>(queue, *serial_engine);
        runtime_ptr = &serial_owner->runtime();
    }
    sv::ApiService api(config, sv::ApiTokenizerBinding(tokenizer), queue, opts.ctx, /*engine_samples=*/false);

    sv::HttpServerConfig http_cfg;
    http_cfg.bind_address = opts.bind;
    http_cfg.port = opts.port;

    sv::HttpServer server(http_cfg, [&api](const sv::HttpRequest& req, sv::HttpResponseWriter& writer) {
        api.handle(req, writer);
    });

    g_stop_requested.store(false, std::memory_order_release);
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);

    std::once_flag shutdown_once;
    const auto shutdown_all = [&] {
        std::call_once(shutdown_once, [&] {
            runtime_ptr->shutdown();
            queue.shutdown();
            server.stop();
        });
    };

    server.listen();
    api.set_state("ready");
    std::cerr << "strix serve: nemochonk nano listening on " << opts.bind << ':' << server.port()
              << " model " << opts.model_id;
    if (opts.slots >= 2U) {
        std::cerr << " slots=" << opts.slots << " (cohort)";
    }
    std::cerr << std::endl;

    std::exception_ptr owner_error;
    std::thread owner_thread([&] {
        try {
            gpu::check(STRIX_NANO_SERVE_API(SetDevice)(gpu_device));
            runtime_ptr->run();
        } catch (...) {
            owner_error = std::current_exception();
        }
        shutdown_all();
    });

    std::atomic<bool> stopper_done{false};
    std::thread stopper([&] {
        while (!stopper_done.load(std::memory_order_acquire)) {
            const bool engine_failed = serial_engine && serial_engine->failed();
            if (g_stop_requested.load(std::memory_order_acquire) || engine_failed) {
                if (engine_failed) {
                    try { api.set_state("failed"); } catch (...) {}
                }
                shutdown_all();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    server.serve();
    shutdown_all();
    stopper_done.store(true, std::memory_order_release);
    if (stopper.joinable()) stopper.join();
    if (owner_thread.joinable()) owner_thread.join();

    if (owner_error) std::rethrow_exception(owner_error);
    if (serial_engine && serial_engine->failed()) {
        throw std::runtime_error("strix serve: nemochonk nano stopped after an engine failure");
    }
    std::cerr << "strix serve: nemochonk nano stopped" << std::endl;
    return 0;
}

} // namespace strix::nemochonk::nano_serve

int main(int argc, char** argv) {
    try {
        return strix::nemochonk::nano_serve::run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "strix-hip-nemochonk-nano-serve: " << e.what() << std::endl;
        return 1;
    }
}
