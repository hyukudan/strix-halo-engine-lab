// strix-hy4-cuda-rank: Live 42-layer Hy4 / Hy4.1-flash-INT4 CUDA forward, parity oracle checker,
// coherent text generator, and RTX PRO 6000 Blackwell (sm_120a) decode/prefill benchmark.

#include "cuda/models/hy4/hy4_cuda_forward.hpp"
#include "hy4/ref/hy4_host_ref.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/hy4_chat.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace strix::hy4::cuda_backend;

double to_gib(std::uint64_t bytes) noexcept { return static_cast<double>(bytes) / static_cast<double>(1ULL << 30U); }
double to_mib(std::uint64_t bytes) noexcept { return static_cast<double>(bytes) / static_cast<double>(1ULL << 20U); }

std::vector<std::uint32_t> parse_u32_csv(std::string_view text) {
    std::vector<std::uint32_t> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        auto end = text.find(',', pos);
        if (end == std::string_view::npos) end = text.size();
        const auto tok = text.substr(pos, end - pos);
        if (!tok.empty()) out.push_back(static_cast<std::uint32_t>(std::stoul(std::string(tok))));
        pos = end + 1U;
    }
    return out;
}

struct LogitMetrics {
    double cosine = 0.0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    std::uint32_t top1_a = 0;
    std::uint32_t top1_b = 0;
    bool top1_match = false;
};

LogitMetrics compare_logits(const float* a, const float* b, std::size_t n) {
    LogitMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0, max_a = 0.0;
    float best_a = -1e38F, best_b = -1e38F;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double diff = std::fabs(va - vb);
        if (diff > max_a) max_a = diff;
        sum_abs += diff;
        if (a[i] > best_a) { best_a = a[i]; m.top1_a = static_cast<std::uint32_t>(i); }
        if (b[i] > best_b) { best_b = b[i]; m.top1_b = static_cast<std::uint32_t>(i); }
    }
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.max_abs = max_a;
    m.mean_abs = n ? (sum_abs / static_cast<double>(n)) : 0.0;
    m.top1_match = (m.top1_a == m.top1_b);
    return m;
}

// Adapter exposing the GPU-loaded DeviceTensors + Engram RowReader directly to the CPU HostRef oracle
// so --verify-oracle checks GPU vs HostRef on the EXACT same checkpoint bytes (1L..4L).
class CudaScaffoldOracleWeights final : public strix::hy4::Weights {
public:
    explicit CudaScaffoldOracleWeights(const Hy4CudaForwardScaffold& scaffold)
        : scaffold_(scaffold), cfg_(scaffold.config()) {}

    const std::vector<float>& tensor(const std::string& name) override {
        if (const auto it = cache_.find(name); it != cache_.end()) return it->second;
        const auto* dt = scaffold_.find_tensor(name);
        if (!dt || !dt->data) throw std::out_of_range("oracle adapter: missing tensor " + name);
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(dt->byte_size));
        if (!raw.empty()) {
            const cudaError_t e = cudaMemcpy(raw.data(), dt->data, raw.size(), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) throw std::runtime_error("oracle adapter: D2H copy failed for " + name);
        }
        std::vector<float> out = decode_buffer(*dt, raw);
        return cache_.emplace(name, std::move(out)).first->second;
    }

    std::vector<float> row(const std::string& name, std::uint64_t r) override {
        if (name == "per_layer_token_embd.weight") {
            return read_engram_row(r);
        }
        const auto* dt = scaffold_.find_tensor(name);
        if (!dt || !dt->data) throw std::out_of_range("oracle adapter: missing tensor " + name);
        const std::uint64_t width = dt->dims.at(0);
        if (dt->encoding == strix::hy4::TensorEncoding::int4_g128) {
            const std::size_t rb = strix::weight::int4_g128::row_block_bytes(static_cast<std::size_t>(width));
            std::vector<std::uint8_t> raw(rb);
            const cudaError_t e = cudaMemcpy(raw.data(), static_cast<const std::uint8_t*>(dt->data) + r * rb,
                                             rb, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) throw std::runtime_error("oracle adapter: D2H row failed for " + name);
            return decode_int4_g128_row(raw.data(), static_cast<std::size_t>(width));
        }
        const auto& full = tensor(name);
        return std::vector<float>(full.begin() + static_cast<std::ptrdiff_t>(r * width),
                                  full.begin() + static_cast<std::ptrdiff_t>((r + 1U) * width));
    }

private:
    static std::vector<float> decode_int4_g128_row(const std::uint8_t* p, std::size_t width) {
        std::vector<float> out(width);
        const std::size_t groups = width / strix::weight::int4_g128::kGroupSize;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint8_t* bp = p + g * strix::weight::int4_g128::kRowBlockBytes;
            float scale = 0.0F;
            std::memcpy(&scale, bp, sizeof(float));
            const std::uint8_t* nibs = bp + 4U;
            for (std::size_t w = 0; w < 16U; ++w) {
                const std::uint32_t word = strix::weight::int4_g128::read_u32_le(nibs + w * 4U);
                for (std::size_t j = 0; j < 8U; ++j) {
                    const int q = static_cast<int>((word >> (4U * j)) & 0xFU) - 8;
                    out[g * 128U + w * 8U + j] = static_cast<float>(q) * scale;
                }
            }
        }
        return out;
    }

    static std::vector<float> decode_buffer(const DeviceTensor& dt, const std::vector<std::uint8_t>& raw) {
        std::size_t elems = 1U;
        for (const auto d : dt.dims) elems *= static_cast<std::size_t>(d);
        std::vector<float> out(elems);
        if (dt.encoding == strix::hy4::TensorEncoding::f32 || dt.ggml_type == 0U) {
            std::memcpy(out.data(), raw.data(), elems * sizeof(float));
        } else if (dt.encoding == strix::hy4::TensorEncoding::bf16 || dt.ggml_type == 30U) {
            for (std::size_t i = 0; i < elems; ++i) {
                const std::uint32_t lo = raw[2U * i];
                const std::uint32_t hi = raw[2U * i + 1U];
                const std::uint32_t bits = (lo | (hi << 8U)) << 16U;
                std::memcpy(&out[i], &bits, sizeof(float));
            }
        } else if (dt.encoding == strix::hy4::TensorEncoding::q8_0 || dt.ggml_type == 8U) {
            const std::size_t blocks = elems / 32U;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* bp = raw.data() + b * 34U;
                const std::uint16_t d_bits = static_cast<std::uint16_t>(bp[0]) |
                                             (static_cast<std::uint16_t>(bp[1]) << 8U);
                const float d = strix::weight::ieee_half::decode(d_bits);
                for (std::size_t j = 0; j < 32U; ++j) {
                    out[b * 32U + j] = d * static_cast<float>(static_cast<std::int8_t>(bp[2U + j]));
                }
            }
        } else {
            throw std::runtime_error("oracle adapter: unsupported encoding for " + dt.name);
        }
        return out;
    }

    std::vector<float> read_engram_row(std::uint64_t flat_row) const {
        auto* reader = scaffold_.engram_reader();
        if (!reader) throw std::runtime_error("oracle adapter: Engram reader not initialized");
        const auto& et = scaffold_.engram_tables();
        std::uint32_t table_idx = 0U;
        std::uint64_t local_row = flat_row;
        if (et.multi_table()) {
            std::uint64_t base = 0ULL;
            for (std::size_t i = 0; i < et.tables.size(); ++i) {
                if (flat_row < base + et.tables[i].rows) {
                    table_idx = static_cast<std::uint32_t>(i);
                    local_row = flat_row - base;
                    break;
                }
                base += et.tables[i].rows;
            }
        }
        const std::size_t rb = et.row_format.bytes();
        std::vector<std::uint8_t> raw(rb);
        const std::array<strix::engram::RowRequest, 1> req{{table_idx, local_row}};
        reader->read(req, raw);
        std::vector<float> out(cfg_.engram_dim);
        for (std::uint32_t j = 0; j < cfg_.engram_dim; ++j) {
            const std::uint32_t lo = raw[2U * j];
            const std::uint32_t hi = raw[2U * j + 1U];
            const std::uint32_t bits = (lo | (hi << 8U)) << 16U;
            std::memcpy(&out[j], &bits, sizeof(float));
        }
        return out;
    }

    const Hy4CudaForwardScaffold& scaffold_;
    strix::hy4::Config cfg_;
    std::unordered_map<std::string, std::vector<float>> cache_;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --model <path> [options]\n"
                 "  --model <path>              HF checkpoint directory / index JSON / GGUF\n"
                 "  --prompt <text>             Text prompt (encoded via HF tokenizer)\n"
                 "  --chat                      Wrap --prompt in Hy4 chat template (no_think)\n"
                 "  --think                     With --chat, enable thinking (effort=high)\n"
                 "  --ids <id1,id2,...>         Explicit comma-separated prompt token IDs\n"
                 "  --gen <n>                   Greedy tokens to generate (default: 64)\n"
                 "  --ignore-eos                Do not stop early on EOS token\n"
                 "  --depth <n>                 Truncate to first N layers (default: 0 = all 42L)\n"
                 "  --context <n>               KV cache context capacity (default: 4096)\n"
                 "  --chunk <n>                 Max prefill chunk rows <= 128 (default: 128)\n"
                 "  --device <idx>              CUDA device index (default: 0)\n"
                 "  --threads <n>               Weight loader worker threads (default: 8)\n"
                 "  --no-dfly                   Do not load DFly2 v4.1 sidecar\n"
                 "  --no-engram                 Disable Engram injection\n"
                 "  --engram-cache-mib <n>      Override Engram CLOCK cache budget in MiB\n"
                 "  --no-mma1                   Use coalesced Q8_0 F32 GEMV instead of MMA1 in prefill\n"
                 "  --timing                    Enable per-stage GPU timing breakdown\n"
                 "  --verify-oracle             Compare CUDA vs CPU HostRef oracle (best with --depth 1..4)\n"
                 "  --verify-rows-check <R>     Verify R-row union forward_rows vs R sequential step() calls\n"
                 "  --prefill-bench <L1,L2,...> Benchmark prefill tok/s at given prompt lengths (e.g. 256,1024,2048)\n",
                 argv0);
}

}  // namespace

int main(int argc, char** argv) {
    ForwardOptions opts{};
    opts.loader.load_dfly = false;  // Default off for pure 42L trunk rank unless explicitly kept
    std::string prompt_text;
    std::string ids_csv;
    bool use_chat = false;
    bool use_think = false;
    std::uint32_t gen_tokens = 64U;
    bool ignore_eos = false;
    bool verify_oracle = false;
    std::uint32_t verify_rows_check = 0U;
    std::vector<std::uint32_t> prefill_bench_lens;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto next = [&](const char* flag) -> std::string_view {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return std::string_view(argv[++i]);
        };
        if (arg == "--model") {
            opts.loader.checkpoint_path = std::filesystem::path(next("--model"));
        } else if (arg == "--prompt") {
            prompt_text = std::string(next("--prompt"));
        } else if (arg == "--chat") {
            use_chat = true;
        } else if (arg == "--think") {
            use_think = true;
        } else if (arg == "--ids") {
            ids_csv = std::string(next("--ids"));
        } else if (arg == "--gen") {
            gen_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next("--gen"))));
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--depth") {
            opts.loader.depth = static_cast<std::uint32_t>(std::stoul(std::string(next("--depth"))));
        } else if (arg == "--context") {
            opts.context = static_cast<std::uint32_t>(std::stoul(std::string(next("--context"))));
        } else if (arg == "--chunk") {
            opts.max_chunk_rows = static_cast<std::uint32_t>(std::stoul(std::string(next("--chunk"))));
        } else if (arg == "--device") {
            opts.loader.device_index = std::stoi(std::string(next("--device")));
        } else if (arg == "--threads") {
            opts.loader.loader_threads = static_cast<unsigned>(std::stoul(std::string(next("--threads"))));
        } else if (arg == "--load-dfly") {
            opts.loader.load_dfly = true;
        } else if (arg == "--no-dfly") {
            opts.loader.load_dfly = false;
        } else if (arg == "--no-engram") {
            opts.enable_engram = false;
        } else if (arg == "--engram-cache-mib") {
            opts.engram_cache_bytes = std::stoull(std::string(next("--engram-cache-mib"))) << 20U;
        } else if (arg == "--no-mma1") {
            opts.q8_prefill_mma1 = false;
        } else if (arg == "--timing") {
            opts.timing = true;
        } else if (arg == "--verify-oracle") {
            verify_oracle = true;
        } else if (arg == "--verify-rows-check") {
            verify_rows_check = static_cast<std::uint32_t>(std::stoul(std::string(next("--verify-rows-check"))));
        } else if (arg == "--prefill-bench") {
            prefill_bench_lens = parse_u32_csv(next("--prefill-bench"));
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opts.loader.checkpoint_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    try {
        std::printf("=== strix-hy4-cuda-rank (Hy4.1-flash-INT4 CUDA Forward) ===\n");
        std::printf("checkpoint: %s\n", opts.loader.checkpoint_path.string().c_str());

        Hy4CudaForward fwd(opts);
        const auto& sc = fwd.scaffold();
        const auto& sum = sc.summary();
        const auto mem0 = fwd.query_memory_usage();

        std::printf("gpu[%d]: %s (sm_%d%d, pci=%s)\n", sum.device_index, sum.device_name.c_str(),
                    sum.sm_major, sum.sm_minor, sum.pci_bus_id.c_str());
        std::printf("model: active_layers=%u/%u hidden=%u vocab=%u experts=%u top_k=%u context=%u chunk=%u\n",
                    fwd.active_layers(), fwd.config().layers, fwd.config().hidden, fwd.config().vocab,
                    fwd.config().experts, fwd.config().top_k, fwd.context(), opts.max_chunk_rows);
        std::printf("load: %.2f s (%.2f GB/s) | weights=%.3f GiB | kv=%.1f MiB | ws=%.1f MiB | nvml_used=%.3f/%.3f GiB (free=%.3f GiB) | rss=%.1f MiB\n",
                    sum.total_seconds, sum.total_gb_per_s, to_gib(sum.total_resident_bytes()),
                    to_mib(mem0.kv_cache_bytes), to_mib(mem0.workspace_bytes),
                    to_gib(mem0.nvml_used_bytes), to_gib(mem0.nvml_total_bytes), to_gib(mem0.nvml_free_bytes),
                    to_mib(mem0.host_rss_bytes));
        std::fflush(stdout);

        // Load tokenizer if available (for --prompt encoding and output decoding).
        std::shared_ptr<const strix::serve::BpeTokenizer> tok;
        std::uint32_t eos_id = 120025U;
        std::uint32_t bos_id = 120000U;
        if (sc.hf_assets().has_value()) {
            eos_id = sc.hf_assets()->eos_token_id;
            bos_id = sc.hf_assets()->bos_token_id;
        }
        try {
            tok = strix::hy4::load_hy4_tokenizer(opts.loader.checkpoint_path);
        } catch (const std::exception& e) {
            if (!prompt_text.empty()) {
                throw std::runtime_error(std::string("failed to load tokenizer for --prompt: ") + e.what());
            }
        }

        // Resolve prompt token IDs.
        std::vector<std::uint32_t> prompt_ids;
        if (!ids_csv.empty()) {
            prompt_ids = parse_u32_csv(ids_csv);
        } else if (!prompt_text.empty()) {
            std::string encoded_input = prompt_text;
            if (use_chat) {
                strix::serve::Json::Object msg;
                msg.emplace_back("role", strix::serve::Json("user"));
                msg.emplace_back("content", strix::serve::Json(prompt_text));
                strix::serve::Json::Array msgs;
                msgs.emplace_back(std::move(msg));
                strix::serve::ChatTemplateInput ci{};
                ci.messages = strix::serve::Json(std::move(msgs));
                ci.add_generation_prompt = true;
                ci.enable_thinking = use_think;
                ci.reasoning_effort = use_think ? "high" : "no_think";
                const auto dialect = sc.hf_assets().has_value()
                    ? sc.hf_assets()->chat_dialect
                    : strix::serve::Hy4ChatDialect{};
                encoded_input = strix::serve::render_hy4_chat(ci, dialect);
            }
            prompt_ids = tok->encode(encoded_input, true);
            if (prompt_ids.empty() || (!use_chat && prompt_ids.front() != bos_id)) {
                prompt_ids.insert(prompt_ids.begin(), bos_id);
            }
        } else {
            prompt_ids = {bos_id, 1000U, 2000U, 3000U};
        }

        // ---- 1. Optional CPU HostRef Oracle Verification (--verify-oracle) ----
        if (verify_oracle) {
            std::printf("\n[Oracle Parity Check: CUDA vs CPU HostRef (%u layers, %zu prompt tokens)]\n",
                        fwd.active_layers(), prompt_ids.size());
            std::fflush(stdout);
            strix::hy4::set_ref_threads(std::max(1U, opts.loader.loader_threads));
            const auto ref_cfg = fwd.config().truncated(fwd.active_layers());
            CudaScaffoldOracleWeights oracle_w(sc);
            strix::hy4::HostRef ref(ref_cfg, oracle_w);

            fwd.reset();
            std::uint32_t matches = 0U;
            double min_cos = 1.0, worst_max_abs = 0.0;
            for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
                const std::uint32_t id = prompt_ids[i];
                const auto& ref_logits = ref.step(id);
                const auto& gpu_logits = fwd.step(id);
                const auto m = compare_logits(gpu_logits.data(), ref_logits.data(), fwd.config().vocab);
                if (m.top1_match) ++matches;
                min_cos = std::min(min_cos, m.cosine);
                worst_max_abs = std::max(worst_max_abs, m.max_abs);
                std::printf("  pos=%2zu in=%6u | gpu_top1=%6u ref_top1=%6u [%s] | cos=%.7f max_abs=%.5f mean_abs=%.6f\n",
                            i, id, m.top1_a, m.top1_b, m.top1_match ? "MATCH" : "DIFF",
                            m.cosine, m.max_abs, m.mean_abs);
                std::fflush(stdout);
            }
            std::printf("  oracle_summary: top1=%u/%zu min_cos=%.7f max_abs=%.5f\n",
                        matches, prompt_ids.size(), min_cos, worst_max_abs);
            std::fflush(stdout);
        }

        // ---- 2. Optional Verify-Union Check (--verify-rows-check R) ----
        if (verify_rows_check >= 2U) {
            const std::uint32_t R = std::min<std::uint32_t>(verify_rows_check, 8U);
            std::printf("\n[Verify-Union Parity Check: R=%u forward_rows vs R sequential step()]\n", R);
            std::vector<std::uint32_t> test_seq = prompt_ids;
            while (test_seq.size() < std::size_t{R} + 4U) {
                test_seq.push_back(static_cast<std::uint32_t>(100U + test_seq.size() * 7U));
            }
            const std::size_t prefix_len = test_seq.size() - R;
            const std::span<const std::uint32_t> prefix(test_seq.data(), prefix_len);
            const std::span<const std::uint32_t> tail(test_seq.data() + prefix_len, R);

            // Reference: prefix + R sequential step().
            fwd.reset();
            (void)fwd.prefill(prefix, opts.max_chunk_rows, false);
            std::vector<std::vector<float>> seq_logits(R);
            for (std::uint32_t r = 0; r < R; ++r) {
                seq_logits[r] = fwd.step(tail[r]);
            }

            // Test: prefix + forward_rows(R) (exercises int4_g128::enqueue_moe_union!).
            fwd.reset();
            (void)fwd.prefill(prefix, opts.max_chunk_rows, false);
            const auto tv0 = std::chrono::steady_clock::now();
            fwd.forward_rows(tail, true);
            const double union_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            const auto& u_logits = fwd.rows_logits();
            const auto u_greedy = fwd.rows_greedy();
            std::uint32_t u_matches = 0U;
            double min_cos = 1.0, worst_abs = 0.0;
            for (std::uint32_t r = 0; r < R; ++r) {
                const auto m = compare_logits(u_logits.data() + std::size_t{r} * fwd.config().vocab,
                                              seq_logits[r].data(), fwd.config().vocab);
                if (m.top1_match && u_greedy[r] == m.top1_b) ++u_matches;
                min_cos = std::min(min_cos, m.cosine);
                worst_abs = std::max(worst_abs, m.max_abs);
            }
            fwd.commit_rows(R);
            std::printf("  verify_union R=%u: top1=%u/%u min_cos=%.8f max_abs=%.6f wall=%.2f ms (%.2f ms/row)\n",
                        R, u_matches, R, min_cos, worst_abs, union_ms, union_ms / static_cast<double>(R));
            std::fflush(stdout);
        }

        // ---- 3. Generation & Live Decode Benchmark ----
        if (gen_tokens > 0U) {
            fwd.reset();
            const auto engram_before_pf = fwd.engram_stats();
            const auto tp0 = std::chrono::steady_clock::now();
            std::uint32_t next_tok = fwd.prefill(prompt_ids, opts.max_chunk_rows, false);
            const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            std::vector<std::uint32_t> generated;
            generated.reserve(gen_tokens);
            generated.push_back(next_tok);

            const auto engram_before_dec = fwd.engram_stats();
            const auto td0 = std::chrono::steady_clock::now();
            double sum_embed = 0, sum_eio = 0, sum_egpu = 0, sum_attn = 0, sum_ffn = 0, sum_head = 0;
            std::uint32_t decode_steps = 0U;
            for (std::uint32_t step = 1U; step < gen_tokens; ++step) {
                if (!ignore_eos && next_tok == eos_id) break;
                if (fwd.position() + 1U >= fwd.context()) break;
                next_tok = fwd.step_greedy(next_tok);
                generated.push_back(next_tok);
                ++decode_steps;
                if (opts.timing) {
                    const auto& tm = fwd.last_timing();
                    sum_embed += tm.embed;
                    sum_eio += tm.engram_io;
                    sum_egpu += tm.engram_gpu;
                    sum_attn += tm.attention;
                    sum_ffn += tm.ffn;
                    sum_head += tm.head;
                }
            }
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            const auto engram_after_dec = fwd.engram_stats();

            std::printf("\n[Generation & Decode Benchmark]\n");
            std::printf("  prompt_tokens=%zu prefill_ms=%.2f (%.1f tok/s)\n",
                        prompt_ids.size(), pf_ms,
                        pf_ms > 0.0 ? (1000.0 * static_cast<double>(prompt_ids.size()) / pf_ms) : 0.0);
            const double ms_per_tok = decode_steps > 0U ? (dec_ms / static_cast<double>(decode_steps)) : 0.0;
            const double tok_per_s = ms_per_tok > 0.0 ? (1000.0 / ms_per_tok) : 0.0;
            std::printf("  decode_steps=%u decode_ms=%.2f -> %.2f ms/tok (%.2f tok/s)\n",
                        decode_steps, dec_ms, ms_per_tok, tok_per_s);
            if (opts.timing && decode_steps > 0U) {
                const double inv = 1.0 / static_cast<double>(decode_steps);
                std::printf("  stage_avg_ms: embed=%.3f engram_io=%.3f engram_gpu=%.3f attn=%.3f ffn=%.3f head=%.3f\n",
                            sum_embed * inv, sum_eio * inv, sum_egpu * inv, sum_attn * inv, sum_ffn * inv, sum_head * inv);
            }
            if (engram_before_dec.has_value() && engram_after_dec.has_value()) {
                const auto d_hits = engram_after_dec->payload_hits - engram_before_dec->payload_hits;
                const auto d_misses = engram_after_dec->payload_misses - engram_before_dec->payload_misses;
                const double hr = (d_hits + d_misses) > 0U
                    ? (100.0 * static_cast<double>(d_hits) / static_cast<double>(d_hits + d_misses)) : 0.0;
                std::printf("  engram_decode: hits=%llu misses=%llu hit_rate=%.2f%% (total_hits=%llu total_misses=%llu)\n",
                            static_cast<unsigned long long>(d_hits), static_cast<unsigned long long>(d_misses), hr,
                            static_cast<unsigned long long>(engram_after_dec->payload_hits),
                            static_cast<unsigned long long>(engram_after_dec->payload_misses));
            }
            (void)engram_before_pf;

            std::printf("  generated_ids[%zu]:", generated.size());
            for (std::size_t i = 0; i < std::min<std::size_t>(generated.size(), 32U); ++i) {
                std::printf(" %u", generated[i]);
            }
            if (generated.size() > 32U) std::printf(" ...");
            std::printf("\n");
            if (tok) {
                std::printf("\n--- Generated Text ---\n%s\n--- End Generated Text ---\n",
                            tok->decode(generated).c_str());
            }
            std::fflush(stdout);
        }

        // ---- 4. Prefill Throughput Benchmark (--prefill-bench) ----
        if (!prefill_bench_lens.empty()) {
            std::printf("\n[Prefill Throughput Benchmark (chunk=%u, mma1=%d)]\n",
                        opts.max_chunk_rows, opts.q8_prefill_mma1 ? 1 : 0);
            for (const std::uint32_t len : prefill_bench_lens) {
                if (len == 0U || len >= fwd.context()) {
                    std::printf("  p%u: skipped (exceeds context=%u)\n", len, fwd.context());
                    continue;
                }
                std::vector<std::uint32_t> synth(len);
                synth[0] = bos_id;
                for (std::uint32_t i = 1U; i < len; ++i) {
                    // Realistic token mix across common vocab range (avoids pad_token).
                    synth[i] = 100U + ((i * 7919U + 104729U) % 50000U);
                }

                // Cold pass
                fwd.reset();
                const auto e0 = fwd.engram_stats();
                const auto tc0 = std::chrono::steady_clock::now();
                const std::uint32_t tok_cold = fwd.prefill(synth, opts.max_chunk_rows, true);
                const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                const std::vector<float> cold_logits = fwd.last_logits();
                const auto e1 = fwd.engram_stats();

                // Warm pass (Engram CLOCK cache warm)
                fwd.reset();
                const auto tw0 = std::chrono::steady_clock::now();
                const std::uint32_t tok_warm = fwd.prefill(synth, opts.max_chunk_rows, true);
                const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                const auto e2 = fwd.engram_stats();

                const auto cmp = compare_logits(cold_logits.data(), fwd.last_logits().data(), fwd.config().vocab);
                const double cold_tps = cold_ms > 0.0 ? (1000.0 * static_cast<double>(len) / cold_ms) : 0.0;
                const double warm_tps = warm_ms > 0.0 ? (1000.0 * static_cast<double>(len) / warm_ms) : 0.0;
                double cold_hr = 0.0, warm_hr = 0.0;
                if (e0 && e1 && e2) {
                    const auto ch = e1->payload_hits - e0->payload_hits, cm = e1->payload_misses - e0->payload_misses;
                    const auto wh = e2->payload_hits - e1->payload_hits, wm = e2->payload_misses - e1->payload_misses;
                    if (ch + cm > 0U) cold_hr = 100.0 * static_cast<double>(ch) / static_cast<double>(ch + cm);
                    if (wh + wm > 0U) warm_hr = 100.0 * static_cast<double>(wh) / static_cast<double>(wh + wm);
                }
                std::printf("  p%-4u | cold=%7.2f ms (%7.1f tok/s, engram_hit=%5.1f%%) | warm=%7.2f ms (%7.1f tok/s, engram_hit=%5.1f%%) | next=%u",
                            len, cold_ms, cold_tps, cold_hr, warm_ms, warm_tps, warm_hr, tok_warm);
                if (tok_cold != tok_warm || cmp.max_abs > 0.0) {
                    std::printf(" [cold=%u cos=%.8f max_abs=%.6f]", tok_cold, cmp.cosine, cmp.max_abs);
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }

        // ---- 5. Final Memory & Engram Summary ----
        const auto mem1 = fwd.query_memory_usage();
        std::printf("\n[Peak Memory & Engram Summary]\n");
        std::printf("  nvml_gddr7: used=%.3f GiB / %.3f GiB (free=%.3f GiB) | kv=%.1f MiB | ws=%.1f MiB\n",
                    to_gib(mem1.nvml_used_bytes), to_gib(mem1.nvml_total_bytes), to_gib(mem1.nvml_free_bytes),
                    to_mib(mem1.kv_cache_bytes), to_mib(mem1.workspace_bytes));
        std::printf("  host_ram:   rss=%.2f MiB | peak_rss=%.2f MiB\n",
                    to_mib(mem1.host_rss_bytes), to_mib(mem1.host_peak_rss_bytes));
        if (const auto es = fwd.engram_stats()) {
            const auto tot = es->payload_hits + es->payload_misses;
            const double hr = tot > 0U ? (100.0 * static_cast<double>(es->payload_hits) / static_cast<double>(tot)) : 0.0;
            std::printf("  engram:     hits=%llu misses=%llu hit_rate=%.2f%% cache_rows=%llu cache_mem=%.2f GiB\n",
                        static_cast<unsigned long long>(es->payload_hits),
                        static_cast<unsigned long long>(es->payload_misses), hr,
                        static_cast<unsigned long long>(es->cache_capacity),
                        to_gib(es->cache_storage_bytes));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hy4-cuda-rank error: %s\n", e.what());
        return 1;
    }
}
