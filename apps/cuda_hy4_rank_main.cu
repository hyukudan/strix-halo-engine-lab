// strix-hy4-cuda-rank: Live 42-layer Hy4 / Hy4.1-flash-INT4 CUDA forward, parity oracle checker,
// coherent text generator, and RTX PRO 6000 Blackwell (sm_120a) decode/prefill benchmark.

#include "cuda/models/hy4/hy4_cuda_forward.hpp"
#include "hy4/ref/hy4_host_ref.hpp"
#include "strix/env_flags.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/hy4_chat.hpp"
#include "strix/spec/auto_verify_pricing.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/spec/verify/greedy_continuation.hpp"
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
#include <fstream>
#include <iostream>
#include <limits>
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

std::vector<double> parse_f64_csv(std::string_view text) {
    std::vector<double> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        auto end = text.find(',', pos);
        if (end == std::string_view::npos) end = text.size();
        const auto tok = text.substr(pos, end - pos);
        if (!tok.empty()) out.push_back(std::stod(std::string(tok)));
        pos = end + 1U;
    }
    return out;
}

class CudaDflyBlockForward final : public strix::spec::BlockForward {
public:
    explicit CudaDflyBlockForward(Hy4CudaForward& f) : f_(f) {}

    void forward(const strix::spec::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) override {
        const auto policy = f_.dfly_policy();
        if (req.prefix != 0U && !policy.prefix_in_block) {
            throw std::logic_error("hy4 cuda dfly: prefix rows not enabled");
        }
        const std::size_t expected_rows = req.k == 0U ? 0U : std::size_t{strix::spec::rows_needed(policy, req.prefix, req.k)};
        if (req.k == 0U || req.ids.size() != expected_rows || req.ids.size() < std::size_t{1U} + req.prefix) {
            throw std::logic_error("hy4 cuda dfly: invalid block request shape");
        }
        proposals.resize(req.k);
        if (f_.dfly_confidence()) confidence.resize(req.k);
        float* const conf = confidence.empty() ? nullptr : confidence.data();
        const auto prefix = req.prefix != 0U ? req.ids.subspan(1U, req.prefix) : std::span<const std::uint32_t>{};
        f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf, prefix);
    }

    void accept(std::span<const std::uint32_t> emitted) override {
        if (emitted.empty()) throw std::logic_error("hy4 cuda dfly: accept without emitted ids");
    }

private:
    Hy4CudaForward& f_;
};

class CudaVerifyTarget final : public strix::spec::VerifyTarget {
public:
    explicit CudaVerifyTarget(Hy4CudaForward& f) : f_(f) {}

    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        const auto t0 = std::chrono::steady_clock::now();
        stepped_ = tokens.size() == 1U;
        if (stepped_) greedy.assign(1U, f_.step_greedy(tokens.front()));
        else f_.forward_rows(tokens, false);
        verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (stepped_) return;
        const auto g = f_.rows_greedy();
        const auto R = static_cast<std::uint32_t>(tokens.size());
        if (g.size() < R) throw std::logic_error("hy4 cuda spec: verify greedy row count mismatch");
        greedy.assign(g.begin(), g.begin() + R);
    }

    void commit(std::uint32_t k) override {
        if (stepped_) {
            if (k != 1U) throw std::logic_error("hy4 cuda spec: a one-row window commits one row");
            stepped_ = false;
            return;
        }
        f_.commit_rows(k);
    }
    [[nodiscard]] double verify_ms() const noexcept { return verify_ms_; }

private:
    Hy4CudaForward& f_;
    bool stepped_ = false;  // step_greedy commits the single row itself
    double verify_ms_ = 0.0;
};

struct CudaSpecSummary final : strix::spec::RoundSink {
    std::vector<std::uint32_t> ids;
    std::array<std::uint64_t, 9> rows_hist{};
    std::uint64_t passes = 0ULL;
    std::uint64_t proposed = 0ULL;
    std::uint64_t accepted = 0ULL;
    std::uint64_t dfly_blocks = 0ULL;
    double dfly_ms = 0.0;
    double verify_ms = 0.0;
    double wall_ms = 0.0;
    double plain_probe_ms = 0.0;
    std::vector<double> verify_curve;

    void round(const strix::spec::RoundRecord& row) override {
        ++passes;
        if (row.rows < rows_hist.size()) ++rows_hist[row.rows];
        proposed += row.k;
        accepted += row.accepted;
    }
};

strix::device::Profile build_cuda_device_profile(const Hy4CudaForwardScaffold& sc) {
    const auto& sum = sc.summary();
    strix::device::Profile p{};
    p.vendor = "nvidia";
    p.memory_bytes = sum.nvml_available ? sum.nvml_total_bytes : sum.vram_total_bytes;
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, sum.device_index) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, sum.device_index) == cudaSuccess &&
        mem_clock_khz > 0 && bus_width_bits > 0) {
        // Peak GDDR / HBM memory bandwidth: 2 (DDR) * clock_Hz * (bus_bits / 8) / 1e9 GB/s.
        p.memory_gbytes_ps = 2.0 * static_cast<double>(mem_clock_khz) * 1e3 *
                             (static_cast<double>(bus_width_bits) / 8.0) / 1e9;
    }
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, sum.device_index) == cudaSuccess && sms > 0) {
        p.units = static_cast<std::uint32_t>(sms);
    }
    p.unmeasured = !(p.memory_gbytes_ps > 0.0);
    return p;
}

strix::spec::AutoVerifyPricing build_auto_pricing(const Hy4CudaForward& fwd,
                                                  std::optional<double> plain_probe_ms,
                                                  std::uint32_t max_rows) {
    const auto& sc = fwd.scaffold();
    const auto& sum = sc.summary();
    const auto& cfg = fwd.config();
    const auto& layers = sc.layers();

    std::uint32_t moe_layers = 0U;
    std::uint32_t indexed_layers = 0U;
    std::uint32_t sliding_layers = 0U;
    for (const auto& lw : layers) {
        if (!lw.dense) ++moe_layers;
        if (lw.indexed) ++indexed_layers;
        else ++sliding_layers;
    }

    const std::uint64_t routed_bytes = sum.int4_g128.bytes;
    const std::uint64_t emb_bytes = (sc.globals().token_embd != nullptr) ? sc.globals().token_embd->byte_size : 0ULL;
    const std::uint64_t fixed_bytes = (sum.trunk_requested_bytes > routed_bytes + emb_bytes)
        ? (sum.trunk_requested_bytes - routed_bytes - emb_bytes) : 0ULL;
    const std::uint64_t row_lat_bytes = static_cast<std::uint64_t>(cfg.kv_lora + cfg.qk_rope) * 2ULL;  // BF16 576
    const std::uint64_t per_row_kv =
        static_cast<std::uint64_t>(sliding_layers) * std::min<std::uint32_t>(cfg.window, 512U) * row_lat_bytes +
        static_cast<std::uint64_t>(indexed_layers) * 1024ULL * row_lat_bytes;

    strix::spec::TargetResidentBytes tb{};
    tb.fixed_weight_bytes = fixed_bytes;
    tb.per_row_kv_bytes = per_row_kv;
    tb.expert_bytes = strix::spec::bytes_per_routed_expert(routed_bytes, cfg.experts, moe_layers);
    tb.experts = cfg.experts;
    tb.top_k = cfg.top_k;
    tb.moe_layers = moe_layers;

    std::uint64_t draft_flush_bytes = sum.dfly_requested_bytes;
    std::uint64_t draft_step_bytes = 0ULL;
    if (sc.has_dfly()) {
        const auto& dw = *sc.dfly();
        if (dw.shared_base_head && dw.lm_head_int4 == nullptr && sc.globals().output != nullptr) {
            draft_flush_bytes += sc.globals().output->byte_size;
        }
        if (dw.lc_gate_e != nullptr) draft_step_bytes += dw.lc_gate_e->byte_size;
        if (dw.lc_up_e != nullptr) draft_step_bytes += dw.lc_up_e->byte_size;
        if (dw.lc_down != nullptr) draft_step_bytes += dw.lc_down->byte_size;
        if (dw.lc_out != nullptr) draft_step_bytes += dw.lc_out->byte_size;
    }

    const bool whole_g = fwd.whole_graphs_active();
    const std::uint32_t draft_flush_launches = whole_g ? 5U : 130U;
    const std::uint32_t draft_step_launches = whole_g ? 0U : 16U;
    const std::uint32_t verify_launches = whole_g ? (fwd.engram_stats().has_value() ? 5U : 1U) : 130U;

    const auto moe_bytes = strix::spec::derive_moe_verify_bytes(tb);
    const auto draft_bytes = strix::spec::derive_drafter_cost_bytes(
        draft_flush_bytes, draft_step_bytes, draft_flush_launches, draft_step_launches);
    const auto dev_profile = build_cuda_device_profile(sc);

    strix::spec::PricingCalibration cal{};
    cal.bw_efficiency = 0.85;
    cal.launch_overhead_us = 4.0;
    cal.verify_launches = verify_launches;
    return strix::spec::resolve_auto_verify_pricing(moe_bytes, draft_bytes, dev_profile, max_rows,
                                                    plain_probe_ms, nullptr, cal);
}

// Capture can recur for new verify widths. Host capture can overlap device
// work, so subtracting it from wall time would overstate replay throughput.
void report_capture(const Hy4CudaForward& fwd, double before, const char* route) {
    const double ms = fwd.graph_capture_ms() - before;
    if (ms > 0.0) {
        std::printf("  %s capture_ms=%.3f (host capture + instantiate included in wall time, cold tok/s)\n",
                    route, ms);
    }
}

CudaSpecSummary run_dfly_spec_decode(Hy4CudaForward& fwd, std::span<const std::uint32_t> prompt,
                                     std::uint32_t anchor, std::uint32_t gen_tokens, std::uint32_t eos_id,
                                     bool ignore_eos, std::span<const double> explicit_verify_ms,
                                     std::optional<double> explicit_draft_flush_ms, double draft_step_seed_ms) {
    constexpr std::uint32_t kMaxVerifyRows = 8U;
    constexpr std::array<double, 7> kDflySurvival{0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};

    const auto plain_probe = strix::spec::probe_verify_step(fwd, anchor, explicit_verify_ms);
    const auto pricing = build_auto_pricing(fwd, plain_probe, kMaxVerifyRows);
    const double plain_ms = plain_probe.value_or(
        !explicit_verify_ms.empty() ? explicit_verify_ms.front() : pricing.verify_curve.front());
    std::vector<double> verify_curve = pricing.verify_curve;
    if (!explicit_verify_ms.empty()) {
        if (explicit_verify_ms.size() < kMaxVerifyRows) {
            throw std::invalid_argument("--verify-ms needs at least " + std::to_string(kMaxVerifyRows) + " values");
        }
        verify_curve.assign(explicit_verify_ms.begin(), explicit_verify_ms.begin() + kMaxVerifyRows);
    }
    const double draft_flush_ms = explicit_draft_flush_ms.value_or(pricing.draft_costs.flush_ms);
    const double draft_step_ms = explicit_draft_flush_ms.has_value() ? draft_step_seed_ms : pricing.draft_costs.step_ms;

    const auto policy = strix::spec::block_chain::override_block_policy(fwd.dfly_policy(), 0U, kMaxVerifyRows);
    CudaDflyBlockForward block_fwd(fwd);
    strix::spec::ParallelBlockDrafter drafter(policy, block_fwd);
    drafter.start(anchor, fwd.position());

    auto tune_base = [&](strix::spec::BlockConfig& c) {
        c.arbiter.windows.clear();
        for (std::uint32_t w = 1U; w <= kMaxVerifyRows; ++w) c.arbiter.windows.push_back(w);
        c.copy = true;
        c.hybrid = true;
        c.chain_max_k = kMaxVerifyRows - 1U;
        c.chain_seed_step_ms = draft_step_ms;
        c.chain_seed_flush_ms = draft_flush_ms;
        c.fixed_costs = true;
        c.learn_chain_costs = true;
        c.suffix_tail.enabled = strix::envcfg::flag("STRIX_HY4_SPEC_SUFFIX_TAIL", true);
        c.suffix_tail.min_match = 3U;
    };

    strix::spec::ChainArm block_arm{&drafter, "dfly", 0.0, true};
    block_arm.available = [&fwd, policy](std::uint64_t position, std::uint32_t width) {
        const std::uint32_t draft_rows = strix::spec::block_chain::arm_draft_rows(policy, width);
        return draft_rows != 0U && fwd.dfly_room(position, draft_rows);
    };
    block_arm.tune = [tune_base, policy, draft_flush_ms, draft_step_ms](strix::spec::BlockConfig& c) {
        tune_base(c);
        c = strix::spec::parallel_block_config(policy, draft_flush_ms, std::move(c), draft_step_ms);
    };
    block_arm.seed = [&verify_curve, &kDflySurvival](strix::spec::BlockDrafter& d) {
        d.seed_verify_curve(std::span<const double>(verify_curve), kMaxVerifyRows);
        d.seed_chain_survival(std::span<const double>(kDflySurvival), 2.0);
    };

    strix::spec::ChainArm fallback_arm{nullptr, "lookup"};
    fallback_arm.available = [room = block_arm.available](std::uint64_t position, std::uint32_t width) {
        return !room(position, width);
    };
    fallback_arm.probe_max_tokens = 1.5;

    const std::array<strix::spec::ChainArm, 2> arms{block_arm, fallback_arm};
    std::vector<std::optional<strix::spec::BlockDrafter>> arm_drafters(arms.size());
    strix::spec::ArmSelector selector{};
    for (std::size_t i = 0; i < arms.size(); ++i) {
        strix::spec::BlockSetup setup{};
        setup.max_rows = kMaxVerifyRows;
        setup.tune = tune_base;
        setup.seed = [&verify_curve](strix::spec::BlockDrafter& d) {
            d.seed_verify_curve(std::span<const double>(verify_curve), kMaxVerifyRows);
        };
        strix::spec::bind_chain_arm(setup, arms[i], arms[i].chain);
        auto& bd = strix::spec::make_block_drafter(arm_drafters[i], setup);
        (void)selector.add(bd, arms[i].name, arms[i].probe_min_tokens, arms[i].available, arms[i].wins_ties,
                           arms[i].probe_max_tokens);
    }

    CudaVerifyTarget target(fwd);
    CudaSpecSummary res{};
    res.plain_probe_ms = plain_ms;
    res.verify_curve = verify_curve;

    const std::uint64_t blocks0 = fwd.dfly_blocks();
    const double df_ms0 = fwd.dfly_ms();
    const std::uint64_t pos0 = fwd.position();
    const strix::SerialTokenContinuationRequest req{
        anchor, pos0, fwd.config().vocab, std::min<std::uint64_t>(pos0 + gen_tokens, fwd.context()),
        gen_tokens, eos_id, !ignore_eos};

    const double capture_before = fwd.graph_capture_ms();
    const auto t0 = std::chrono::steady_clock::now();
    res.ids = strix::spec::execute_block_token_continuation(req, prompt, selector, target, kMaxVerifyRows, {},
                                                            strix::spec::RowRule{}, &res)
                  .generated_tokens;
    res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    report_capture(fwd, capture_before, "dfly");
    res.dfly_blocks = fwd.dfly_blocks() - blocks0;
    res.dfly_ms = fwd.dfly_ms() - df_ms0;
    res.verify_ms = target.verify_ms();
    return res;
}

struct PlainDecodeSummary {
    std::vector<std::uint32_t> ids;
    std::uint32_t decode_steps = 0U;
    double decode_ms = 0.0;
    double sum_embed = 0.0, sum_eio = 0.0, sum_egpu = 0.0, sum_attn = 0.0, sum_ffn = 0.0, sum_head = 0.0;
};

PlainDecodeSummary run_plain_decode(Hy4CudaForward& fwd, std::uint32_t anchor, std::uint32_t gen_tokens,
                                    std::uint32_t eos_id, bool ignore_eos, bool timing) {
    PlainDecodeSummary res{};
    res.ids.reserve(gen_tokens);
    res.ids.push_back(anchor);
    std::uint32_t next_tok = anchor;
    const double capture_before = fwd.graph_capture_ms();
    const auto td0 = std::chrono::steady_clock::now();
    for (std::uint32_t step = 1U; step < gen_tokens; ++step) {
        if (!ignore_eos && next_tok == eos_id) break;
        if (fwd.position() + 1U >= fwd.context()) break;
        next_tok = fwd.step_greedy(next_tok);
        res.ids.push_back(next_tok);
        ++res.decode_steps;
        if (timing) {
            const auto& tm = fwd.last_timing();
            res.sum_embed += tm.embed;
            res.sum_eio += tm.engram_io;
            res.sum_egpu += tm.engram_gpu;
            res.sum_attn += tm.attention;
            res.sum_ffn += tm.ffn;
            res.sum_head += tm.head;
        }
    }
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    report_capture(fwd, capture_before, "plain");
    return res;
}

std::vector<std::uint32_t> encode_prompt(const Hy4CudaForwardScaffold& sc,
                                         const std::shared_ptr<const strix::serve::BpeTokenizer>& tok,
                                         const std::string& text, bool use_chat, bool use_think,
                                         std::uint32_t bos_id) {
    std::string encoded_input = text;
    if (use_chat) {
        strix::serve::Json::Object msg;
        msg.emplace_back("role", strix::serve::Json("user"));
        msg.emplace_back("content", strix::serve::Json(text));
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
    auto ids = tok->encode(encoded_input, true);
    if (ids.empty() || (!use_chat && ids.front() != bos_id)) {
        ids.insert(ids.begin(), bos_id);
    }
    return ids;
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
        std::uint64_t row_idx = r;
        if (!dt) {
            constexpr std::string_view kGateSuffix = ".ffn_gate_exps.weight";
            constexpr std::string_view kUpSuffix = ".ffn_up_exps.weight";
            const bool is_gate = name.ends_with(kGateSuffix);
            const bool is_up = name.ends_with(kUpSuffix);
            if (is_gate || is_up) {
                const std::size_t suf_len = is_up ? kUpSuffix.size() : kGateSuffix.size();
                const std::string fused_name = name.substr(0U, name.size() - suf_len) + ".ffn_gate_up_exps.weight";
                dt = scaffold_.find_tensor(fused_name);
                if (dt && dt->dims.size() >= 2U && (dt->dims[1] % 2ULL) == 0ULL) {
                    const std::uint64_t per_half = dt->dims[1] / 2ULL;
                    const std::uint64_t expert = r / per_half;
                    const std::uint64_t local_o = r % per_half;
                    row_idx = expert * dt->dims[1] + (is_up ? per_half : 0ULL) + local_o;
                }
            }
        }
        if (!dt || !dt->data) throw std::out_of_range("oracle adapter: missing tensor " + name);
        const std::uint64_t width = dt->dims.at(0);
        if (dt->encoding == strix::hy4::TensorEncoding::int4_g128) {
            const std::size_t rb = strix::weight::int4_g128::row_block_bytes(static_cast<std::size_t>(width));
            std::vector<std::uint8_t> raw(rb);
            const cudaError_t e = cudaMemcpy(raw.data(), static_cast<const std::uint8_t*>(dt->data) + row_idx * rb,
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
                 "  --prompts-file <path>       TSV file (Name<TAB>ThinkFlag<TAB>Prompt) for multi-workload benchmark\n"
                 "  --chat                      Wrap --prompt in Hy4 chat template (no_think)\n"
                 "  --think                     With --chat, enable thinking (effort=high)\n"
                 "  --ids <id1,id2,...>         Explicit comma-separated prompt token IDs\n"
                 "  --gen <n>                   Greedy tokens to generate (default: 64)\n"
                 "  --ignore-eos                Do not stop early on EOS token\n"
                 "  --depth <n>                 Truncate to first N layers (default: 0 = all 42L)\n"
                 "  --context <n>               KV cache context capacity (default: 4096)\n"
                 "  --slots <n>                 Concurrent KV/indexer slots (default: 1)\n"
                 "  --bench-cohort              Benchmark batched multi-slot forward_cohort() + exactness vs serial C1\n"
                 "  --cohort-sizes <c1,c2,...>  Cohort sizes to sweep in --bench-cohort (default: --slots value)\n"
                 "  --cohort-verify-slots <n>   Slots to check vs serial C1 in --bench-cohort (default: min(C,4); all with --verify-exact)\n"
                 "  --cohort-prompt-len <n>     Synthetic heterogeneous prompt length center for --bench-cohort (e.g. 2050 for sparse DSA)\n"
                 "  --prefill-chunk <n>         Max prefill chunk rows 1..2048 (default: 0 = auto from free VRAM; alias: --chunk)\n"
                 "  --profile <tier>            Prefill operand tier: exact|default|fast|turbo (default: turbo; fast/turbo admits tall-prefill IMMA)\n"
                 "  --baseline                  Alias for --profile exact\n"
                 "  --device <idx>              CUDA device index (default: 0)\n"
                 "  --threads <n>               Weight loader worker threads (default: 8)\n"
                 "  --dfly <auto|off|path>      DFly2 v4.1 drafter (default: auto; 'off' for plain decode)\n"
                 "  --no-dfly                   Alias for --dfly off\n"
                 "  --dfly-confidence <on|off>  Enable/disable DFly2 confidence head trimming (default: on)\n"
                 "  --verify-ms <v1,...,v8>     Explicit RTX verify curve ms for R=1..8\n"
                 "  --draft-seed-ms <ms>        Override auto-priced DFly2 draft block flush ms\n"
                 "  --verify-exact              Also run plain decode and assert ids_equal=1 vs DFly2\n"
                 "  --bench-curve               Benchmark R=1..8 verify_union + DFly2 k=1..7 block latency\n"
                 "  --no-graphs                 Disable segmented CUDA Graphs (A/B toggle)\n"
                 "  --no-dfly-mma1              Use FP32 instead of BF16 MMA1 for DFly2 LM head\n"
                 "  --no-engram                 Disable Engram injection\n"
                 "  --engram-cache-mib <n>      Override Engram CLOCK cache budget in MiB\n"
                 "  --no-mma1                   Disable Tensor Core MMA1 (use FP32/Q8 GEMV & SM-split router rollback)\n"
                 "  --timing                    Enable per-stage GPU timing breakdown\n"
                 "  --verify-oracle             Compare CUDA vs CPU HostRef oracle (best with --depth 1..4)\n"
                 "  --verify-rows-check <R>     Verify R-row union forward_rows vs R sequential step() calls\n"
                 "  --prefill-bench <L1,L2,...> Benchmark prefill tok/s at given prompt lengths (e.g. 256,1024,2048)\n",
                 argv0);
}

}  // namespace

int main(int argc, char** argv) {
    ForwardOptions opts{};
    opts.prefill_tier = strix::exec::PrefillTier::turbo;
    opts.loader.load_dfly = true;  // Default ON: auto-discover DFly2 v4.1 sidecar (--dfly off rollback)
    std::string prompt_text;
    std::string prompts_file;
    std::string ids_csv;
    bool use_chat = false;
    bool use_think = false;
    std::uint32_t gen_tokens = 64U;
    bool ignore_eos = false;
    bool verify_oracle = false;
    bool verify_exact = false;
    bool bench_curve = false;
    bool bench_cohort = false;
    std::uint32_t cohort_verify_slots = 0U;
    std::uint32_t cohort_prompt_len = 0U;
    std::vector<std::uint32_t> cohort_sizes;
    std::uint32_t verify_rows_check = 0U;
    std::vector<std::uint32_t> prefill_bench_lens;
    std::vector<double> explicit_verify_ms;
    std::optional<double> explicit_draft_flush_ms;
    double draft_step_seed_ms = 0.55;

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
        } else if (arg == "--prompts-file") {
            prompts_file = std::string(next("--prompts-file"));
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
        } else if (arg == "--slots") {
            opts.slots = static_cast<std::uint32_t>(std::stoul(std::string(next("--slots"))));
        } else if (arg == "--bench-cohort") {
            bench_cohort = true;
        } else if (arg == "--cohort-sizes") {
            cohort_sizes = parse_u32_csv(next("--cohort-sizes"));
        } else if (arg == "--cohort-verify-slots") {
            cohort_verify_slots = static_cast<std::uint32_t>(std::stoul(std::string(next("--cohort-verify-slots"))));
        } else if (arg == "--cohort-prompt-len") {
            cohort_prompt_len = static_cast<std::uint32_t>(std::stoul(std::string(next("--cohort-prompt-len"))));
        } else if (arg == "--prefill-chunk" || arg == "--chunk") {
            opts.max_chunk_rows = static_cast<std::uint32_t>(std::stoul(std::string(next("--prefill-chunk"))));
        } else if (arg == "--profile" || arg.starts_with("--profile=")) {
            const std::string_view val = arg.starts_with("--profile=") ? arg.substr(10U) : next("--profile");
            const auto parsed = strix::exec::parse_prefill_tier(val);
            if (!parsed.has_value()) {
                std::fprintf(stderr, "Invalid --profile '%.*s' (expected exact|default|fast|turbo)\n",
                             static_cast<int>(val.size()), val.data());
                return 2;
            }
            opts.prefill_tier = *parsed;
        } else if (arg == "--baseline") {
            opts.prefill_tier = strix::exec::PrefillTier::exact;
        } else if (arg == "--device") {
            opts.loader.device_index = std::stoi(std::string(next("--device")));
        } else if (arg == "--threads") {
            opts.loader.loader_threads = static_cast<unsigned>(std::stoul(std::string(next("--threads"))));
        } else if (arg == "--dfly") {
            const auto val = next("--dfly");
            if (val == "off" || val == "0" || val == "none") {
                opts.loader.load_dfly = false;
                opts.loader.dfly_shard.clear();
            } else if (val == "auto" || val == "on" || val == "1") {
                opts.loader.load_dfly = true;
                opts.loader.dfly_shard.clear();
            } else {
                opts.loader.load_dfly = true;
                opts.loader.dfly_shard = std::filesystem::path(val);
            }
        } else if (arg == "--load-dfly") {
            opts.loader.load_dfly = true;
        } else if (arg == "--no-dfly") {
            opts.loader.load_dfly = false;
            opts.loader.dfly_shard.clear();
        } else if (arg == "--dfly-confidence") {
            const auto val = next("--dfly-confidence");
            opts.loader.dfly_confidence = !(val == "off" || val == "0" || val == "false");
        } else if (arg == "--verify-ms") {
            explicit_verify_ms = parse_f64_csv(next("--verify-ms"));
        } else if (arg == "--draft-seed-ms") {
            explicit_draft_flush_ms = std::stod(std::string(next("--draft-seed-ms")));
        } else if (arg == "--verify-exact") {
            verify_exact = true;
        } else if (arg == "--bench-curve") {
            bench_curve = true;
        } else if (arg == "--no-graphs") {
            opts.enable_cuda_graphs = false;
        } else if (arg == "--no-dfly-mma1") {
            opts.dfly_lm_head_mma1 = false;
        } else if (arg == "--no-engram") {
            opts.enable_engram = false;
        } else if (arg == "--engram-cache-mib") {
            opts.engram_cache_bytes = std::stoull(std::string(next("--engram-cache-mib"))) << 20U;
        } else if (arg == "--no-mma1") {
            opts.q8_prefill_mma1 = false;
            opts.dfly_lm_head_mma1 = false;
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
    if (opts.loader.depth > 0U && opts.loader.depth < 42U) {
        opts.loader.load_dfly = false;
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
        std::printf("model: active_layers=%u/%u hidden=%u vocab=%u experts=%u top_k=%u context=%u slots=%u chunk=%u\n",
                    fwd.active_layers(), fwd.config().layers, fwd.config().hidden, fwd.config().vocab,
                    fwd.config().experts, fwd.config().top_k, fwd.context(), fwd.slots(), fwd.max_chunk_rows());
        std::printf("load: %.2f s (%.2f GB/s) | weights=%.3f GiB (trunk=%.3f nvfp4=%.3f dfly=%.3f) | kv=%.1f MiB | ws=%.1f MiB | nvml_used=%.3f/%.3f GiB (free=%.3f GiB) | rss=%.1f MiB\n",
                    sum.total_seconds, sum.total_gb_per_s, to_gib(sum.total_resident_bytes()),
                    to_gib(sum.trunk_requested_bytes - sum.nvfp4_dense_bytes), to_gib(sum.nvfp4_dense_bytes),
                    to_gib(sum.dfly_requested_bytes),
                    to_mib(mem0.kv_cache_bytes), to_mib(mem0.workspace_bytes),
                    to_gib(mem0.nvml_used_bytes), to_gib(mem0.nvml_total_bytes), to_gib(mem0.nvml_free_bytes),
                    to_mib(mem0.host_rss_bytes));
        std::printf("features: profile=%.*s mma1_r2=%d dfly_head_mma1=%d dfly_int4_head=%d fused_gu=%d screened_head=%d r1_dp4a=%d fused_hc=%d parallel_csr=%d(blocks=%u) prefill_imma=%d prefill_q8_imma=%d q8_split=%d(%zu) graphs=%d whole_graphs=%d\n",
                    static_cast<int>(strix::exec::prefill_tier_name(fwd.prefill_tier()).size()),
                    strix::exec::prefill_tier_name(fwd.prefill_tier()).data(),
                    fwd.mma1_r2_active() ? 1 : 0, opts.dfly_lm_head_mma1 ? 1 : 0,
                    fwd.dfly_int4_head_active() ? 1 : 0, fwd.moe_fused_gate_up_active() ? 1 : 0,
                    fwd.screened_head_active() ? 1 : 0, fwd.r1_dp4a_active() ? 1 : 0,
                    fwd.fused_hc_expand_active() ? 1 : 0, fwd.parallel_csr_active() ? 1 : 0,
                    fwd.csr_max_blocks(), fwd.prefill_imma_active() ? 1 : 0,
                    fwd.prefill_q8_imma_active() ? 1 : 0,
                    fwd.prefill_q8_split_pack_active() ? 1 : 0, fwd.q8_split_pack_tensors(),
                    opts.enable_cuda_graphs ? 1 : 0, fwd.whole_graphs_active() ? 1 : 0);
        if (verify_exact && fwd.mma1_r2_active()) {
            std::printf("verify-exact: mma1_r2=1 can change multi-row arithmetic vs --no-mma1. "
                        "Any ID difference still fails. Use --no-mma1 to isolate the effect.\n");
        }
        if (fwd.has_dfly()) {
            std::printf("dfly: %s\n", fwd.dfly_summary_line().c_str());
        } else {
            std::printf("dfly: off (plain decode, graphs=%d)\n", opts.enable_cuda_graphs ? 1 : 0);
        }
        std::fflush(stdout);

        // Load tokenizer if available (for --prompt / --prompts-file encoding and output decoding).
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
            if (!prompt_text.empty() || !prompts_file.empty()) {
                throw std::runtime_error(std::string("failed to load tokenizer: ") + e.what());
            }
        }

        // Resolve prompt token IDs.
        std::vector<std::uint32_t> prompt_ids;
        if (!ids_csv.empty()) {
            prompt_ids = parse_u32_csv(ids_csv);
        } else if (!prompt_text.empty()) {
            prompt_ids = encode_prompt(sc, tok, prompt_text, use_chat, use_think, bos_id);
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
            (void)fwd.prefill(prefix, fwd.max_chunk_rows(), false);
            std::vector<std::vector<float>> seq_logits(R);
            for (std::uint32_t r = 0; r < R; ++r) {
                seq_logits[r] = fwd.step(tail[r]);
            }

            // Test: prefix + forward_rows(R) (exercises int4_g128::enqueue_moe_union!).
            fwd.reset();
            (void)fwd.prefill(prefix, fwd.max_chunk_rows(), false);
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

        // ---- 2b. Optional Verify-Curve & DFly2 Block Micro-Benchmark (--bench-curve) ----
        if (bench_curve) {
            std::printf("\n[RTX Verify Curve R=1..8 & DFly2 Block Latency Micro-Benchmark (graphs=%d)]\n",
                        opts.enable_cuda_graphs ? 1 : 0);
            std::vector<std::uint32_t> prefix(32U);
            prefix[0] = bos_id;
            for (std::uint32_t i = 1U; i < 32U; ++i) prefix[i] = 100U + i * 31U;
            std::array<std::uint32_t, 8> probe_toks{1010U, 2020U, 3030U, 4040U, 5050U, 6060U, 7070U, 8080U};
            std::vector<double> measured_curve(8U, 0.0);
            for (std::uint32_t R = 1U; R <= 8U; ++R) {
                std::vector<double> samples;
                for (int rep = 0; rep < 5; ++rep) {
                    fwd.reset();
                    (void)fwd.prefill(prefix, fwd.max_chunk_rows(), false);
                    const auto tv0 = std::chrono::steady_clock::now();
                    fwd.forward_rows(std::span<const std::uint32_t>(probe_toks.data(), R), false);
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    fwd.commit_rows(R);
                    if (rep >= 2) samples.push_back(ms);
                }
                std::sort(samples.begin(), samples.end());
                measured_curve[R - 1U] = samples[samples.size() / 2U];
                std::printf("  verify R=%u: median=%.2f ms (min=%.2f max=%.2f) -> %.1f tok/s ceiling\n",
                            R, measured_curve[R - 1U], samples.front(), samples.back(),
                            1000.0 * static_cast<double>(R) / measured_curve[R - 1U]);
                std::fflush(stdout);
            }
            const auto auto_p = build_auto_pricing(fwd, measured_curve[0], 8U);
            std::printf("  auto_pricing (eff=%.0f GB/s): R1..8 =", auto_p.effective_gbps);
            for (double v : auto_p.verify_curve) std::printf(" %.2f", v);
            std::printf(" ms | draft flush=%.2f step=%.3f ms\n",
                        auto_p.draft_costs.flush_ms, auto_p.draft_costs.step_ms);
            std::fflush(stdout);
            if (fwd.has_dfly()) {
                fwd.reset();
                const std::uint32_t anc = fwd.prefill(prefix, fwd.max_chunk_rows(), false);
                for (std::uint32_t k : {1U, 3U, 5U, 7U}) {
                    std::vector<std::uint32_t> out(k);
                    std::vector<float> conf(k);
                    std::vector<double> samples;
                    for (int rep = 0; rep < 6; ++rep) {
                        const auto td0 = std::chrono::steady_clock::now();
                        fwd.dfly_block(anc, fwd.position(), k, out.data(), fwd.dfly_confidence() ? conf.data() : nullptr);
                        const double ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        if (rep >= 2) samples.push_back(ms);
                    }
                    std::sort(samples.begin(), samples.end());
                    std::printf("  dfly   k=%u: median=%.3f ms (min=%.3f max=%.3f) conf0=%.3f\n",
                                k, samples[samples.size() / 2U], samples.front(), samples.back(),
                                fwd.dfly_confidence() ? conf[0] : -1.0F);
                    std::fflush(stdout);
                }
            }
        }

        // ---- 2c. Multi-Workload Benchmark Suite (--prompts-file) ----
        if (!prompts_file.empty() && gen_tokens > 0U) {
            std::ifstream pin(prompts_file);
            if (!pin) throw std::runtime_error("cannot open --prompts-file " + prompts_file);
            std::printf("\n[Multi-Workload Benchmark Suite (gen=%u, dfly=%d, conf=%d, graphs=%d, verify_exact=%d)]\n",
                        gen_tokens, fwd.has_dfly() ? 1 : 0, fwd.dfly_confidence() ? 1 : 0,
                        opts.enable_cuda_graphs ? 1 : 0, verify_exact ? 1 : 0);
            std::string line;
            bool all_exact = true;
            while (std::getline(pin, line)) {
                if (line.empty() || line[0] == '#') continue;
                const auto tab1 = line.find('\t');
                if (tab1 == std::string::npos) continue;
                const auto tab2 = line.find('\t', tab1 + 1U);
                std::string name = line.substr(0U, tab1);
                bool row_think = use_think;
                std::string ptext;
                if (tab2 != std::string::npos) {
                    const std::string tflag = line.substr(tab1 + 1U, tab2 - tab1 - 1U);
                    row_think = (tflag == "1" || tflag == "think" || tflag == "true");
                    ptext = line.substr(tab2 + 1U);
                } else {
                    ptext = line.substr(tab1 + 1U);
                }
                const auto pids = encode_prompt(sc, tok, ptext, use_chat, row_think, bos_id);

                PlainDecodeSummary plain{};
                if (!fwd.has_dfly() || verify_exact) {
                    fwd.reset();
                    const std::uint32_t anc_p = fwd.prefill(pids, fwd.max_chunk_rows(), false);
                    plain = run_plain_decode(fwd, anc_p, gen_tokens, eos_id, ignore_eos, false);
                }

                if (fwd.has_dfly()) {
                    fwd.reset();
                    const std::uint32_t anc_d = fwd.prefill(pids, fwd.max_chunk_rows(), false);
                    const auto spec = run_dfly_spec_decode(fwd, pids, anc_d, gen_tokens, eos_id, ignore_eos,
                                                           explicit_verify_ms, explicit_draft_flush_ms, draft_step_seed_ms);
                    const std::uint32_t emitted = spec.ids.size() > 1U ? static_cast<std::uint32_t>(spec.ids.size() - 1U) : 0U;
                    const double dfly_tps = spec.wall_ms > 0.0 ? (1000.0 * static_cast<double>(emitted) / spec.wall_ms) : 0.0;
                    const double plain_tps = (plain.decode_steps > 0U && plain.decode_ms > 0.0)
                        ? (1000.0 * static_cast<double>(plain.decode_steps) / plain.decode_ms) : 0.0;
                    const double E = spec.passes > 0U ? (static_cast<double>(emitted) / static_cast<double>(spec.passes)) : 0.0;
                    const double acc_pct = spec.proposed > 0U
                        ? (100.0 * static_cast<double>(spec.accepted) / static_cast<double>(spec.proposed)) : 0.0;
                    const double draft_ms_blk = spec.dfly_blocks > 0U
                        ? (spec.dfly_ms / static_cast<double>(spec.dfly_blocks)) : 0.0;
                    const double verify_ms_pass = spec.passes > 0U
                        ? (spec.verify_ms / static_cast<double>(spec.passes)) : 0.0;
                    bool eq = true;
                    std::size_t first_diff = 0U;
                    if (verify_exact) {
                        eq = (spec.ids == plain.ids);
                        if (!eq) {
                            all_exact = false;
                            const std::size_t lim = std::min(spec.ids.size(), plain.ids.size());
                            while (first_diff < lim && spec.ids[first_diff] == plain.ids[first_diff]) ++first_diff;
                        }
                    }
                    std::printf("  %-16s | p=%3zu gen=%3u | plain=%6.2f tok/s | dfly=%6.2f tok/s (%4.2fx) | E=%.3f acc=%5.1f%% (%llu/%llu) | draft=%.2f ms/blk verify=%.2f ms/pass | ids_equal=%d | rows",
                                name.c_str(), pids.size(), emitted, plain_tps, dfly_tps,
                                plain_tps > 0.0 ? (dfly_tps / plain_tps) : 0.0, E, acc_pct,
                                static_cast<unsigned long long>(spec.accepted),
                                static_cast<unsigned long long>(spec.proposed),
                                draft_ms_blk, verify_ms_pass, eq ? 1 : 0);
                    for (std::size_t r = 1; r < spec.rows_hist.size(); ++r) {
                        if (spec.rows_hist[r] > 0U) std::printf(" R%zu:%llu", r, static_cast<unsigned long long>(spec.rows_hist[r]));
                    }
                    if (!eq) {
                        std::printf(" [DIFF@step=%zu pos=%zu plain=%u spec=%u]",
                                    first_diff, pids.size() + first_diff,
                                    first_diff < plain.ids.size() ? plain.ids[first_diff] : 0U,
                                    first_diff < spec.ids.size() ? spec.ids[first_diff] : 0U);
                    }
                    std::printf("\n");
                    std::fflush(stdout);
                } else {
                    const double plain_tps = (plain.decode_steps > 0U && plain.decode_ms > 0.0)
                        ? (1000.0 * static_cast<double>(plain.decode_steps) / plain.decode_ms) : 0.0;
                    std::printf("  %-16s | p=%3zu gen=%3u | plain=%6.2f tok/s (%.2f ms/tok)\n",
                                name.c_str(), pids.size(), plain.decode_steps, plain_tps,
                                plain.decode_steps > 0U ? (plain.decode_ms / static_cast<double>(plain.decode_steps)) : 0.0);
                    std::fflush(stdout);
                }
            }
            if (verify_exact && !all_exact) {
                std::fprintf(stderr, "ERROR: ids_equal=0 mismatch detected in multi-workload suite!\n");
                return 3;
            }
        }

        // ---- 2d. Multi-Slot Batched Cohort Benchmark (--slots N --bench-cohort) ----
        if (bench_cohort) {
            if (cohort_sizes.empty()) {
                cohort_sizes.push_back(fwd.slots());
            }
            std::uint32_t max_c = 1U;
            for (const std::uint32_t c : cohort_sizes) {
                if (c == 0U || c > fwd.slots()) {
                    throw std::invalid_argument("--cohort-sizes entry outside 1..--slots");
                }
                max_c = std::max(max_c, c);
            }
            const std::uint32_t c_gen = std::max<std::uint32_t>(gen_tokens, 2U);
            const std::uint32_t max_verify = verify_exact
                ? max_c
                : (cohort_verify_slots > 0U ? std::min(cohort_verify_slots, max_c) : std::min<std::uint32_t>(max_c, 4U));

            static constexpr std::array<const char*, 16> kCohortPromptBank{
                "Write a concise C++20 implementation of an intrusive LRU cache with O(1) get and put operations.",
                "Explain why Multi-Head Latent Attention (MLA) drastically reduces KV cache footprint compared to GQA.",
                "Derive the closed-form solution for the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0=1, a_1=4.",
                "List five practical techniques to maximize memory bandwidth utilization on Blackwell GDDR7 GPUs.",
                "Summarize the key differences between sliding window attention and deepseek sparse indexed attention.",
                "Write a Python function that parses a CSV stream with quoted commas and escaped quotes without csv module.",
                "Compare INT4 group-128 symmetric quantization against FP8 E4M3 for Mixture-of-Experts routed weights.",
                "Explain how CUDA Graphs eliminate WDDM kernel launch overhead during autoregressive LLM decoding.",
                "Provide a short step-by-step proof that the harmonic series diverges using Cauchy condensation.",
                "Design a lock-free single-producer single-consumer ring buffer in C++20 with acquire-release semantics.",
                "Describe the role of rotary positional embeddings (RoPE) and why interleaved pairs preserve relative phase.",
                "Write a minimal SQL query to compute a 7-day rolling average of daily active users per region.",
                "Explain how speculative decoding preserves exact greedy output distribution while accelerating decode.",
                "Outline an algorithm to find all strongly connected components of a directed graph in linear time.",
                "Compare radix top-k selection against bitonic sort for selecting 512 active groups on a GPU.",
                "Write a brief technical note on managing VRAM fragmentation using 256-byte aligned slab arenas."
            };

            std::vector<std::vector<std::uint32_t>> slot_prompts(max_c);
            for (std::uint32_t s = 0U; s < max_c; ++s) {
                if (cohort_prompt_len > 0U) {
                    const std::uint32_t base = (cohort_prompt_len > 10U) ? (cohort_prompt_len - 10U) : 1U;
                    const std::uint32_t plen = base + (s % 8U) * 7U;
                    slot_prompts[s].resize(plen);
                    slot_prompts[s][0] = bos_id;
                    for (std::uint32_t j = 1U; j < plen; ++j) {
                        slot_prompts[s][j] = 100U + (((s + 1U) * 997U + j * 131U) % 40000U);
                    }
                } else if (tok) {
                    const std::string ptxt =
                        "Request #" + std::to_string(s + 1U) + " (slot " + std::to_string(s) + "): " +
                        kCohortPromptBank[s % kCohortPromptBank.size()] +
                        ((s & 1U) ? " Keep the answer structured and precise." : " Include one concrete example.");
                    slot_prompts[s] = encode_prompt(sc, tok, ptxt, use_chat, use_think, bos_id);
                } else {
                    const std::uint32_t plen = 24U + (s % 16U) * 3U;
                    slot_prompts[s].resize(plen);
                    slot_prompts[s][0] = bos_id;
                    for (std::uint32_t j = 1U; j < plen; ++j) {
                        slot_prompts[s][j] = 100U + (((s + 1U) * 997U + j * 131U) % 40000U);
                    }
                }
                if (slot_prompts[s].size() + c_gen + 2U > fwd.context()) {
                    throw std::out_of_range("cohort prompt + gen exceeds context");
                }
            }

            std::printf("\n[Multi-Slot Batched Cohort Benchmark (slots=%u, context=%u, gen=%u, graphs=%d, mma1=%d, verify_slots=%u)]\n",
                        fwd.slots(), fwd.context(), c_gen, opts.enable_cuda_graphs ? 1 : 0,
                        opts.q8_prefill_mma1 ? 1 : 0, max_verify);
            std::fflush(stdout);

            // 1. Warmup + serial C1 baseline (timing on slot 0 + exact reference sequences & step-0 logits for 0..max_verify-1).
            {
                fwd.reset();
                const std::uint32_t w_anc = fwd.prefill_slot(0U, slot_prompts[0], fwd.max_chunk_rows(), false);
                std::uint32_t wt = w_anc;
                for (std::uint32_t w = 0U; w < 2U; ++w) wt = fwd.step_greedy(wt);
            }
            double c1_tps = 0.0;
            double c1_step_ms = 0.0;
            std::vector<std::vector<std::uint32_t>> ref_ids(max_verify);
            std::vector<std::vector<float>> ref_logits0(max_verify);
            for (std::uint32_t s = 0U; s < max_verify; ++s) {
                fwd.reset();
                const std::uint32_t anc = fwd.prefill_slot(0U, slot_prompts[s], fwd.max_chunk_rows(), false);
                ref_ids[s].reserve(c_gen);
                ref_ids[s].push_back(anc);
                std::uint32_t cur = anc;
                const auto td0 = std::chrono::steady_clock::now();
                for (std::uint32_t st = 1U; st < c_gen; ++st) {
                    cur = fwd.step_greedy(cur);
                    ref_ids[s].push_back(cur);
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                if (s == 0U) {
                    c1_step_ms = ms / static_cast<double>(c_gen - 1U);
                    c1_tps = c1_step_ms > 0.0 ? (1000.0 / c1_step_ms) : 0.0;
                }
                // Also capture step-0 FP32 logits for exact cosine / max_abs comparison.
                fwd.reset();
                const std::uint32_t anc_l = fwd.prefill_slot(0U, slot_prompts[s], fwd.max_chunk_rows(), false);
                ref_logits0[s] = fwd.step(anc_l);
            }
            const auto mem_c1 = fwd.query_memory_usage();
            std::printf("  serial C=1  | agg=%7.2f tok/s | per_slot=%6.2f tok/s | scale=1.00x | step=%6.2f ms | ref_slots=%u | nvml=%.3f/%.3f GiB\n",
                        c1_tps, c1_tps, c1_step_ms, max_verify,
                        to_gib(mem_c1.nvml_used_bytes), to_gib(mem_c1.nvml_total_bytes));
            std::fflush(stdout);

            // 2. Sweep requested cohort sizes using batched forward_cohort().
            bool all_cohort_exact = true;
            for (const std::uint32_t C : cohort_sizes) {
                std::vector<std::uint32_t> slot_ids(C);
                for (std::uint32_t r = 0U; r < C; ++r) slot_ids[r] = r;

                // Warmup pass (captures segmented CUDA Graphs for N=C).
                {
                    fwd.reset();
                    std::vector<std::uint32_t> cur(C);
                    for (std::uint32_t r = 0U; r < C; ++r) {
                        cur[r] = fwd.prefill_slot(r, slot_prompts[r], fwd.max_chunk_rows(), false);
                    }
                    for (std::uint32_t w = 0U; w < 2U; ++w) {
                        const auto nxt = fwd.forward_cohort(slot_ids, cur, false);
                        cur.assign(nxt.begin(), nxt.end());
                    }
                }

                // Timed steady-state cohort decode pass.
                fwd.reset();
                std::vector<std::uint32_t> cur(C);
                std::vector<std::vector<std::uint32_t>> coh_ids(C);
                for (std::uint32_t r = 0U; r < C; ++r) {
                    cur[r] = fwd.prefill_slot(r, slot_prompts[r], fwd.max_chunk_rows(), false);
                    coh_ids[r].reserve(c_gen);
                    coh_ids[r].push_back(cur[r]);
                }

                const auto tc0 = std::chrono::steady_clock::now();
                for (std::uint32_t st = 1U; st < c_gen; ++st) {
                    const auto nxt = fwd.forward_cohort(slot_ids, cur, false);
                    for (std::uint32_t r = 0U; r < C; ++r) {
                        cur[r] = nxt[r];
                        coh_ids[r].push_back(nxt[r]);
                    }
                }
                const double coh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                const std::uint32_t dec_steps = c_gen - 1U;
                const double step_ms = coh_ms / static_cast<double>(dec_steps);
                const double agg_tps = coh_ms > 0.0 ? (1000.0 * static_cast<double>(dec_steps * C) / coh_ms) : 0.0;
                const double per_slot_tps = agg_tps / static_cast<double>(C);
                const double scale = c1_tps > 0.0 ? (agg_tps / c1_tps) : 0.0;

                // Exactness check vs serial C1 (greedy sequence match + step-0 logit cosine / max_abs).
                const std::uint32_t v_cnt = std::min(C, max_verify);
                std::uint64_t tok_match = 0ULL;
                std::uint64_t tok_total = 0ULL;
                std::uint32_t slots_exact = 0U;
                for (std::uint32_t s = 0U; s < v_cnt; ++s) {
                    bool seq_eq = (coh_ids[s].size() == ref_ids[s].size());
                    const std::size_t n = std::min(coh_ids[s].size(), ref_ids[s].size());
                    for (std::size_t j = 0U; j < n; ++j) {
                        ++tok_total;
                        if (coh_ids[s][j] == ref_ids[s][j]) {
                            ++tok_match;
                        } else {
                            seq_eq = false;
                        }
                    }
                    if (seq_eq) ++slots_exact;
                }

                // Step-0 logit parity check.
                fwd.reset();
                for (std::uint32_t r = 0U; r < C; ++r) {
                    cur[r] = fwd.prefill_slot(r, slot_prompts[r], fwd.max_chunk_rows(), false);
                }
                (void)fwd.forward_cohort(slot_ids, cur, true);
                const auto& coh_logits0 = fwd.last_logits();
                double min_cos = 1.0;
                double worst_abs = 0.0;
                std::uint32_t step0_top1_match = 0U;
                for (std::uint32_t s = 0U; s < v_cnt; ++s) {
                    const auto m = compare_logits(
                        coh_logits0.data() + std::size_t{s} * fwd.config().vocab,
                        ref_logits0[s].data(), fwd.config().vocab);
                    min_cos = std::min(min_cos, m.cosine);
                    worst_abs = std::max(worst_abs, m.max_abs);
                    if (m.top1_match) ++step0_top1_match;
                }
                const auto mem_c = fwd.query_memory_usage();

                if (slots_exact != v_cnt) all_cohort_exact = false;
                std::printf("  cohort C=%-2u | agg=%7.2f tok/s | per_slot=%6.2f tok/s | scale=%5.2fx | step=%6.2f ms | "
                            "exact=%llu/%llu (slots=%u/%u top1_0=%u/%u cos=%.7f max_abs=%.5f) | nvml=%.3f/%.3f GiB\n",
                            C, agg_tps, per_slot_tps, scale, step_ms,
                            static_cast<unsigned long long>(tok_match),
                            static_cast<unsigned long long>(tok_total),
                            slots_exact, v_cnt, step0_top1_match, v_cnt, min_cos, worst_abs,
                            to_gib(mem_c.nvml_used_bytes), to_gib(mem_c.nvml_total_bytes));
                std::fflush(stdout);
            }
            if (verify_exact && !all_cohort_exact) {
                std::fprintf(stderr, "ERROR: cohort exactness mismatch detected with --verify-exact!\n");
                return 3;
            }
        }

        // ---- 3. Single-Prompt Generation & Live Decode Benchmark ----
        if (gen_tokens > 0U && prompts_file.empty() && !bench_cohort) {
            fwd.reset();
            const auto tp0 = std::chrono::steady_clock::now();
            const std::uint32_t first_tok = fwd.prefill(prompt_ids, fwd.max_chunk_rows(), false);
            const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            std::vector<std::uint32_t> generated;
            if (fwd.has_dfly() && gen_tokens > 1U && prompt_ids.size() + gen_tokens + 8U <= fwd.context() && !opts.timing) {
                const auto engram_before_dec = fwd.engram_stats();
                const auto spec = run_dfly_spec_decode(fwd, prompt_ids, first_tok, gen_tokens, eos_id, ignore_eos,
                                                       explicit_verify_ms, explicit_draft_flush_ms, draft_step_seed_ms);
                const auto engram_after_dec = fwd.engram_stats();
                generated = spec.ids;
                const std::uint32_t emitted = generated.size() > 1U ? static_cast<std::uint32_t>(generated.size() - 1U) : 0U;
                const double tok_per_s = spec.wall_ms > 0.0 ? (1000.0 * static_cast<double>(emitted) / spec.wall_ms) : 0.0;
                const double E = spec.passes > 0U ? (static_cast<double>(emitted) / static_cast<double>(spec.passes)) : 0.0;
                const double acc_pct = spec.proposed > 0U
                    ? (100.0 * static_cast<double>(spec.accepted) / static_cast<double>(spec.proposed)) : 0.0;

                std::printf("\n[Generation & DFly2 v4.1 Speculative Decode Benchmark]\n");
                std::printf("  prompt_tokens=%zu prefill_ms=%.2f (%.1f tok/s)\n",
                            prompt_ids.size(), pf_ms,
                            pf_ms > 0.0 ? (1000.0 * static_cast<double>(prompt_ids.size()) / pf_ms) : 0.0);
                std::printf("  emitted=%u passes=%llu wall_ms=%.2f -> %.2f tok/s | E=%.3f | acc=%.1f%% (%llu/%llu)\n",
                            emitted, static_cast<unsigned long long>(spec.passes), spec.wall_ms, tok_per_s, E, acc_pct,
                            static_cast<unsigned long long>(spec.accepted),
                            static_cast<unsigned long long>(spec.proposed));
                std::printf("  dfly_blocks=%llu draft_ms=%.2f (%.2f ms/blk) | verify_ms=%.2f (%.2f ms/pass) | plain_probe=%.2f ms | rows",
                            static_cast<unsigned long long>(spec.dfly_blocks), spec.dfly_ms,
                            spec.dfly_blocks > 0U ? (spec.dfly_ms / static_cast<double>(spec.dfly_blocks)) : 0.0,
                            spec.verify_ms,
                            spec.passes > 0U ? (spec.verify_ms / static_cast<double>(spec.passes)) : 0.0,
                            spec.plain_probe_ms);
                for (std::size_t r = 1; r < spec.rows_hist.size(); ++r) {
                    if (spec.rows_hist[r] > 0U) std::printf(" R%zu:%llu", r, static_cast<unsigned long long>(spec.rows_hist[r]));
                }
                std::printf("\n");

                if (verify_exact) {
                    fwd.reset();
                    const std::uint32_t plain_first = fwd.prefill(prompt_ids, fwd.max_chunk_rows(), false);
                    const auto plain = run_plain_decode(fwd, plain_first, gen_tokens, eos_id, ignore_eos, false);
                    const bool eq = (plain.ids == spec.ids);
                    const double plain_tps = (plain.decode_steps > 0U && plain.decode_ms > 0.0)
                        ? (1000.0 * static_cast<double>(plain.decode_steps) / plain.decode_ms) : 0.0;
                    std::printf("  exact_check: ids_equal=%d | plain=%.2f tok/s vs dfly=%.2f tok/s (%.2fx)\n",
                                eq ? 1 : 0, plain_tps, tok_per_s, plain_tps > 0.0 ? (tok_per_s / plain_tps) : 0.0);
                    if (!eq) {
                        for (std::size_t k = 0; k < std::min(plain.ids.size(), spec.ids.size()); ++k) {
                            if (plain.ids[k] != spec.ids[k]) {
                                std::fprintf(stderr, "ERROR: first mismatch at step %zu: plain=%u dfly=%u\n",
                                             k, plain.ids[k], spec.ids[k]);
                                break;
                            }
                        }
                        return 3;
                    }
                }
                if (engram_before_dec.has_value() && engram_after_dec.has_value()) {
                    const auto d_hits = engram_after_dec->payload_hits - engram_before_dec->payload_hits;
                    const auto d_misses = engram_after_dec->payload_misses - engram_before_dec->payload_misses;
                    const double hr = (d_hits + d_misses) > 0U
                        ? (100.0 * static_cast<double>(d_hits) / static_cast<double>(d_hits + d_misses)) : 0.0;
                    std::printf("  engram_decode: hits=%llu misses=%llu hit_rate=%.2f%%\n",
                                static_cast<unsigned long long>(d_hits), static_cast<unsigned long long>(d_misses), hr);
                }
            } else {
                const auto engram_before_dec = fwd.engram_stats();
                const auto plain = run_plain_decode(fwd, first_tok, gen_tokens, eos_id, ignore_eos, opts.timing);
                const auto engram_after_dec = fwd.engram_stats();
                generated = plain.ids;

                std::printf("\n[Generation & Decode Benchmark]\n");
                std::printf("  prompt_tokens=%zu prefill_ms=%.2f (%.1f tok/s)\n",
                            prompt_ids.size(), pf_ms,
                            pf_ms > 0.0 ? (1000.0 * static_cast<double>(prompt_ids.size()) / pf_ms) : 0.0);
                const double ms_per_tok = plain.decode_steps > 0U ? (plain.decode_ms / static_cast<double>(plain.decode_steps)) : 0.0;
                const double tok_per_s = ms_per_tok > 0.0 ? (1000.0 / ms_per_tok) : 0.0;
                std::printf("  decode_steps=%u decode_ms=%.2f -> %.2f ms/tok (%.2f tok/s)\n",
                            plain.decode_steps, plain.decode_ms, ms_per_tok, tok_per_s);
                if (opts.timing && plain.decode_steps > 0U) {
                    const double inv = 1.0 / static_cast<double>(plain.decode_steps);
                    std::printf("  stage_avg_ms: embed=%.3f engram_io=%.3f engram_gpu=%.3f attn=%.3f ffn=%.3f head=%.3f\n",
                                plain.sum_embed * inv, plain.sum_eio * inv, plain.sum_egpu * inv,
                                plain.sum_attn * inv, plain.sum_ffn * inv, plain.sum_head * inv);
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
            }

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
            const std::uint32_t chunk_sz = fwd.max_chunk_rows();
            std::printf("\n[Prefill Throughput Benchmark (profile=%.*s, chunk=%u, prefill_imma=%d, parallel_csr=%d, mma1=%d)]\n",
                        static_cast<int>(strix::exec::prefill_tier_name(fwd.prefill_tier()).size()),
                        strix::exec::prefill_tier_name(fwd.prefill_tier()).data(),
                        chunk_sz, fwd.prefill_imma_active() ? 1 : 0,
                        fwd.parallel_csr_active() ? 1 : 0, opts.q8_prefill_mma1 ? 1 : 0);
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
                const std::uint32_t tok_cold = fwd.prefill(synth, chunk_sz, true);
                const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                const std::vector<float> cold_logits = fwd.last_logits();
                const auto e1 = fwd.engram_stats();

                // Warm pass (Engram CLOCK cache warm)
                fwd.reset();
                const auto tw0 = std::chrono::steady_clock::now();
                const std::uint32_t tok_warm = fwd.prefill(synth, chunk_sz, true);
                const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                const std::vector<float> warm_logits = fwd.last_logits();
                const auto warm_tm = fwd.last_timing();
                const auto e2 = fwd.engram_stats();

                const auto cmp = compare_logits(cold_logits.data(), warm_logits.data(), fwd.config().vocab);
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
                if (verify_exact && fwd.prefill_imma_active()) {
                    fwd.set_prefill_imma(false);
                    fwd.reset();
                    const auto ti0 = std::chrono::steady_clock::now();
                    const std::uint32_t tok_base = fwd.prefill(synth, chunk_sz, true);
                    const double base_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    const auto cmp_base = compare_logits(warm_logits.data(), fwd.last_logits().data(), fwd.config().vocab);
                    const double base_tps = base_ms > 0.0 ? (1000.0 * static_cast<double>(len) / base_ms) : 0.0;
                    fwd.set_prefill_imma(true);
                    std::printf(" | vs_no_imma: %7.2f ms (%7.1f tok/s, %.2fx) next=%u(%s) cos=%.7f max_abs=%.5f mean_abs=%.6f",
                                base_ms, base_tps, warm_ms > 0.0 ? (base_ms / warm_ms) : 0.0,
                                tok_base, (tok_base == tok_warm) ? "MATCH" : "DIFF",
                                cmp_base.cosine, cmp_base.max_abs, cmp_base.mean_abs);
                } else if (verify_exact && chunk_sz > 128U) {
                    fwd.reset();
                    const auto tr0 = std::chrono::steady_clock::now();
                    const std::uint32_t tok_128 = fwd.prefill(synth, 128U, true);
                    const double ref128_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                    const auto cmp128 = compare_logits(warm_logits.data(), fwd.last_logits().data(), fwd.config().vocab);
                    const double ref128_tps = ref128_ms > 0.0 ? (1000.0 * static_cast<double>(len) / ref128_ms) : 0.0;
                    std::printf(" | vs_c128: %7.2f ms (%7.1f tok/s, %.2fx) next=%u(%s) cos=%.7f max_abs=%.5f mean_abs=%.6f",
                                ref128_ms, ref128_tps, warm_ms > 0.0 ? (ref128_ms / warm_ms) : 0.0,
                                tok_128, (tok_128 == tok_warm) ? "MATCH" : "DIFF",
                                cmp128.cosine, cmp128.max_abs, cmp128.mean_abs);
                }
                std::printf("\n");
                if (opts.timing) {
                    std::printf("    timing_ms: total=%.2f | embed=%.2f engram_io=%.2f engram_gpu=%.2f | "
                                "attn=%.2f (proj=%.2f head_q8=%.2f mla=%.2f) | "
                                "ffn=%.2f (moe=%.2f dense=%.2f) | head=%.2f\n",
                                warm_tm.total, warm_tm.embed, warm_tm.engram_io, warm_tm.engram_gpu,
                                warm_tm.attention, warm_tm.attn_proj, warm_tm.attn_head_q8, warm_tm.attn_mla,
                                warm_tm.ffn, warm_tm.ffn_moe, warm_tm.ffn_dense, warm_tm.head);
                }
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
