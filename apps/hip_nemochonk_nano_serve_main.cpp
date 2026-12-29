// Single-rank HTTP worker for NemoChonk-Nano-95B (GGUF) behind strix-router DP2 replicas.
// Reuses strix::serve (ApiService, GenerationQueue, SerialSessionOwner, HttpServer,
// bind_worker_execution_identity) and strix::nemochonk::gguf_nano::NanoRunner.
// Does not define any device kernels or roll a custom HTTP server.

#include "../src/models/nemochonk/gguf_nano_adapter.cuh"
#include "../src/models/nemochonk/nano_cohort_backend.hpp"
#include "strix/env_flags.hpp"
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

bool parse_strict_flag(const char* name, bool default_value) {
    const char* raw = strix::envcfg::lookup_unrecorded(name);
    if (raw == nullptr || raw[0] == '\0') return default_value;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) return true;
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) return false;
    throw std::invalid_argument(std::string(name) + "=" + raw + ": expected 0|1|false|true|off|on");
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
    NanoHttpEngine(gn::NanoRunner& runner, std::uint64_t context_tokens, std::uint32_t eos_id)
        : runner_(runner), context_(context_tokens), eos_id_(eos_id) {}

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

            std::uint32_t emitted = next_id;
            ++stats.generated_tokens;
            ++stats.cycles;
            stats.finish = "length";

            if (job.on_tokens && !job.on_tokens(std::span<const std::uint32_t>(&emitted, 1))) {
                stats.finish = "cancelled";
            } else if (is_stop(emitted)) {
                stats.finish = "stop";
            } else if (pos >= context_) {
                stats.finish = "context";
            }

            for (std::uint32_t step = 1;
                 stats.finish == "length" && step < job.max_tokens && pos < context_;
                 ++step) {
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
                if (bad) throw std::runtime_error("non-finite logits at decode step " + std::to_string(step));

                ++pos;
                ++stats.generated_tokens;
                ++stats.cycles;
                emitted = next_id;
                if (job.on_tokens && !job.on_tokens(std::span<const std::uint32_t>(&emitted, 1))) {
                    stats.finish = "cancelled";
                } else if (is_stop(emitted)) {
                    stats.finish = "stop";
                } else if (pos >= context_) {
                    stats.finish = "context";
                }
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
    gn::NanoRunner& runner_;
    std::uint64_t context_;
    std::uint32_t eos_id_;
    std::atomic<bool> failed_{false};
};

struct ServeOptions {
    std::string model_dir;
    std::vector<std::string> shard_paths;
    std::string tokenizer_path;
    std::string bind = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_id = "nemochonk_nano_95b";
    std::string profile = "fast";
    std::string api_key_file;
    unsigned ctx = 8192;
    unsigned slots = 1;
    unsigned prefill_chunk = 2048;
    unsigned default_max_tokens = 256;
    unsigned max_queue = 64;
    unsigned screen_bits = 0;
    int device = 0;
    bool use_graph = true;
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
        << "  --profile <exact|fast|turbo> Profile tier (default: fast)\n"
        << "  --ctx <tokens>            Context capacity (default: 8192)\n"
        << "  --slots <n>               Concurrent HTTP decode slots, 1..64 (default: 1 = serial)\n"
        << "  --prefill-chunk <tokens>  Prefill chunk size (default: 4096 if >=5 GiB free VRAM, else 2048, capped at --ctx)\n"
        << "  --max-tokens <tokens>     Default max_tokens (default: 256)\n"
        << "  --max-queue <n>           Queue depth cap (default: 64)\n"
        << "  --dense-fmt <fmt>         Dense weight format override\n"
        << "  --head-fmt <fmt>          Output head format override\n"
        << "  --screen-bits <n>         Screened head bits override\n"
        << "  --device <idx>            GPU device index (default: 0)\n"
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
        if (!opts.head_fmt_set) opts.head_fmt = gn::HeadFmt::BF16;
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
    if (opts.profile == "exact" && opts.slots > 8U) {
        throw std::invalid_argument("--slots > 8 is disallowed under --profile exact (matching CLI T > 8 guard)");
    }

    if (!opts.model_dir.empty()) {
        auto found = gn::discover_gguf_shards(opts.model_dir);
        opts.shard_paths.insert(opts.shard_paths.end(), found.begin(), found.end());
    }
    if (opts.shard_paths.empty()) {
        throw std::invalid_argument("no GGUF shards found (supply --model or --shard)");
    }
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
    if (prefill_chunk_set || runner.ep_world != 1U) return;
    // DP2/adaptive deployments should pin --prefill-chunk explicitly so replica identities don't depend on free VRAM.
    // Match CLI admission in gguf_nano_adapter.cuh (ep_world == 1) with a 5 GiB threshold to cover
    // the screened head (~0.55 GiB) allocated after this check and first-prefill buffers (~0.3 GiB).
    constexpr std::size_t kChunk4096MinFreeBytes = 5ULL << 30;
    std::size_t free_b = 0, total_b = 0;
    gpu::check(STRIX_NANO_SERVE_API(MemGetInfo)(&free_b, &total_b));
    const unsigned ctx_cap = std::max(1U, ctx);
    if (free_b >= kChunk4096MinFreeBytes) {
        runner.prefill_chunk = std::min(4096U, ctx_cap);
    } else {
        runner.prefill_chunk = std::min(2048U, ctx_cap);
        if (ctx_cap > 2048U) {
            std::cerr << "strix serve: nemochonk nano prefill_chunk falling back to " << runner.prefill_chunk
                      << " (free_vram=" << (free_b >> 20) << " MiB < "
                      << (kChunk4096MinFreeBytes >> 20) << " MiB headroom required for 4096)"
                      << std::endl;
        }
    }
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
    runner.prefill_chunk = std::max(1U, opts.prefill_chunk);
#ifdef __HIPCC__
    hipDeviceProp_t prop{};
    gpu::check(STRIX_NANO_SERVE_API(GetDeviceProperties)(&prop, opts.device));
    runner.init_q8_fast(opts.profile, opts.dense_fmt, prop);
#endif

    const bool split_kv_default = (opts.profile == "fast" || opts.profile == "turbo");
    runner.split_kv_enabled = parse_strict_flag("STRIX_NANO_SPLIT_KV", split_kv_default);
    if (opts.profile == "exact" && runner.split_kv_enabled) {
        throw std::invalid_argument("STRIX_NANO_SPLIT_KV=1 is disallowed under --profile exact");
    }
    if (opts.profile == "exact" && gn::wmma_decode_enabled()) {
        throw std::invalid_argument("STRIX_NANO_WMMA_DECODE=1 is disallowed under --profile exact");
    }
    if (gn::dense_iu4a4_enabled()) {
        throw std::invalid_argument(
            "STRIX_NANO_DENSE_IU4A4 is not supported by hip_nemochonk_nano_serve "
            "(HTTP worker does not call build_all_a4w4_dense); unset it or set STRIX_NANO_DENSE_IU4A4=0");
    }
    if (gn::bf16_band128_enabled()) {
        throw std::invalid_argument(
            "STRIX_NANO_BF16_BAND128 is not supported by hip_nemochonk_nano_serve "
            "(HTTP worker does not call pack_all_dense_bf16_band128); unset it or set STRIX_NANO_BF16_BAND128=0");
    }

    const bool force_indexer = (strix::envcfg::lookup_unrecorded("STRIX_NANO_INDEXER_FORCE") != nullptr);
    runner.skip_indexer = !force_indexer && (opts.ctx <= set.cfg.idx_top_k);

    for (std::size_t i = 0; i < set.shards.size(); ++i) {
        runner.store.load_shard_fast(set, i, /*ep_rank=*/0U, /*ep_world=*/1U, /*tp2_moe=*/false);
    }
    runner.init_layers(set);

#ifdef __HIPCC__
    if (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_SOA")) {
        runner.store.split_all_mxfp4_to_soa(runner.stream, "Main");
    }
    if (opts.dense_fmt != gn::DenseFmt::BF16) {
        runner.store.quantize_all_dense(opts.dense_fmt, runner.stream, "Main");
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
    apply_default_prefill_chunk(runner, opts.ctx, opts.prefill_chunk_set);
    runner.ensure_prefill_scratch(runner.prefill_chunk);
    if (opts.slots >= 2U) {
        // Initialize multi-slot before init_screened_head so the screened head sizes for opts.slots.
        runner.init_multislot(opts.slots, /*with_mtp=*/false);
    }
    runner.init_screened_head(eff_screen_bits);
    const bool hc_f16_out = gn::NanoRunner::hc_f16_out_enabled();
#else
    const gn::HeadFmt eff_head_fmt = opts.head_fmt;
    const unsigned eff_screen_bits = opts.screen_bits;
    apply_default_prefill_chunk(runner, opts.ctx, opts.prefill_chunk_set);
    runner.ensure_prefill_scratch(runner.prefill_chunk);
    if (opts.slots >= 2U) {
        runner.init_multislot(opts.slots, /*with_mtp=*/false);
    }
    const bool hc_f16_out = false;
#endif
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
    config.sampling_policy = "greedy";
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

    const std::string weights_hex = compute_weights_identity(opts.shard_paths);
    std::ostringstream levers;
    levers << "dfmt=" << gn::dense_fmt_name(opts.dense_fmt)
           << ",hfmt=" << gn::head_fmt_name(eff_head_fmt)
           << ",screen_bits=" << eff_screen_bits
           << ",split_kv=" << (runner.split_kv_enabled ? 1 : 0)
           << ",skip_idx=" << (runner.skip_indexer ? 1 : 0)
           << ",hc_f16_out=" << (hc_f16_out ? 1 : 0)
           << ",wmma_decode=" << (gn::wmma_decode_enabled() ? 1 : 0)
           << ",bf16_band128=" << (gn::bf16_band128_enabled() ? 1 : 0)
           << ",prefill_chunk=" << runner.prefill_chunk
           << ",ctx=" << opts.ctx
           << ",hipblas=" << (use_hipblas ? 1 : 0)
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
        return std::optional<sv::DeviceMemoryStatus>(mem);
    };
    config.status_extra = [&runner, &opts, eff_head_fmt, eff_screen_bits, hc_f16_out, use_hipblas](sv::Json& status) {
        status.set("model_family", sv::Json("nemochonk"));
        status.set("ctx", sv::Json(static_cast<std::uint64_t>(opts.ctx)));
        status.set("prefill_chunk", sv::Json(static_cast<std::uint64_t>(runner.prefill_chunk)));
        status.set("split_kv", sv::Json(runner.split_kv_enabled));
        status.set("skip_indexer", sv::Json(runner.skip_indexer));
        status.set("hc_f16_out", sv::Json(hc_f16_out));
        status.set("wmma_decode", sv::Json(gn::wmma_decode_enabled()));
        status.set("bf16_band128", sv::Json(gn::bf16_band128_enabled()));
        status.set("hipblas", sv::Json(use_hipblas));
        status.set("dense_fmt", sv::Json(std::string(gn::dense_fmt_name(opts.dense_fmt))));
        status.set("head_fmt", sv::Json(std::string(gn::head_fmt_name(eff_head_fmt))));
        status.set("screen_bits", sv::Json(static_cast<std::uint64_t>(eff_screen_bits)));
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
        sv::CohortConfig cohort_cfg;
        cohort_cfg.context_draft = false;
        cohort_cfg.max_draft = 0U;
        cohort_cfg.prompt_slice = opts.ctx;
        cohort_cfg.forward_prompts = false;
        cohort_cfg.burst_one_pass = false;
        cohort_session = std::make_unique<sv::CohortSession>(queue, *cohort_backend, std::move(cohort_cfg));
        cohort_session->configure_api(config);
        runtime_ptr = &cohort_session->runtime();
    } else {
        serial_engine = std::make_unique<NanoHttpEngine>(runner, opts.ctx, set.cfg.eos_id);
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
