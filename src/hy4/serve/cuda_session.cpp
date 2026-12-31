#include "hy4/serve/session_service.hpp"

#include "cuda/models/hy4/hy4_cuda_forward.hpp"
#include "hy4/hy4_speculation.hpp"
#include "hy4/serve/lane_request.hpp"
#ifdef STRIX_HY4_SERVE_VISION
#include "hy4/serve/hy4_serve_vision.hpp"
#ifdef STRIX_HY4_SERVE_VISION_CUDA
#include "strix/vision/encoder_cuda.hpp"
#endif
#endif
#include "strix/env_flags.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/media.hpp"
#include "strix/serve/tokenizer.hpp"
#include "strix/spec/auto_verify_pricing.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/weight_pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::hy4::serve {
namespace {

namespace cb = ::strix::hy4::cuda_backend;

inline constexpr std::uint32_t kMaxCudaVerifyRows = 8U;
inline constexpr std::array<double, 7> kCudaDflySurvival{0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};

#if defined(STRIX_HY4_SERVE_VISION) && defined(STRIX_HY4_SERVE_VISION_CUDA)
std::unique_ptr<vision::EncoderBackend> make_cuda_tower(
    vision::VisionAdapter& adapter, const vision::EncoderWeights& weights, vision::TowerLazyLoad& lazy) {
    const vision::EncoderConfig config = adapter.config();
    vision::validate(config, weights);
    std::string why;
    if (!vision::cuda_supported(config, &why))
        throw std::runtime_error("--vision: the tower is not supported on CUDA: " + why);
    auto encoder = std::make_unique<vision::CudaEncoder>(config, vision::CudaEncoderOptions{});
    if (vision::resident_from_env()) {
        encoder->load(weights);
        const bool warm_up = envcfg::flag("STRIX_VISION_WARMUP", true);
        const vision::PrepareReport r = vision::prepare_backend(adapter, *encoder, weights, warm_up);
        const std::string warm = warm_up
            ? std::to_string(r.warmup_rows) + " rows " + std::to_string(static_cast<long>(r.warmup_ms)) + " ms"
            : "off";
        std::fprintf(stderr,
                     "vision (cuda): resident tower + %zu projector panels, workspace for %u rows, %.1f MiB on the "
                     "device (%.0f ms); warm-up %s\n",
                     r.linears, r.reserved_rows, static_cast<double>(encoder->device_bytes()) / 1048576.0,
                     r.prepare_ms, warm.c_str());
    } else {
        vision::CudaEncoder* const runner = encoder.get();
        const vision::EncoderWeights* const w = &weights;
        lazy.load = [runner, w] { runner->load(*w); };
        lazy.rollback = [runner] { runner->unload(); };
    }
    return encoder;
}
#endif

#ifdef STRIX_HY4_SERVE_VISION
struct CudaImagePlanEntry {
    std::uint64_t request_id = 0;
    vision::ImagePromptPlan plan;
};

struct CudaImageState {
    PromptEmbeds embeds;
    std::array<std::uint8_t, 32> axis{};
    std::unordered_map<const session::EmbedTable*, CudaImagePlanEntry> plans;
    std::unordered_map<std::uint64_t, const session::EmbedTable*> by_request;

    explicit CudaImageState(const VisionConfig& cfg) : embeds(cfg), axis(::strix::hy4::mrope_axis(cfg)) {}
};
#endif

class CudaDflyBlockForward final : public spec::BlockForward {
public:
    explicit CudaDflyBlockForward(cb::Hy4CudaForward& forward) : forward_(forward) {}

    void forward(const spec::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) override {
        const auto policy = forward_.dfly_policy();
        if (req.prefix != 0U && !policy.prefix_in_block)
            throw std::logic_error("hy4 cuda dfly: prefix rows not enabled");
        const std::size_t expected_rows =
            req.k == 0U ? 0U : std::size_t{spec::rows_needed(policy, req.prefix, req.k)};
        if (req.k == 0U || req.ids.size() != expected_rows || req.ids.size() < std::size_t{1U} + req.prefix)
            throw std::logic_error("hy4 cuda dfly: invalid block request shape");
        proposals.resize(req.k);
        if (forward_.dfly_confidence()) confidence.resize(req.k);
        float* const conf = confidence.empty() ? nullptr : confidence.data();
        const auto prefix = req.prefix != 0U ? req.ids.subspan(1U, req.prefix) : std::span<const std::uint32_t>{};
        forward_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf,
                            prefix);
    }

    void accept(std::span<const std::uint32_t> emitted) override {
        if (emitted.empty()) throw std::logic_error("hy4 cuda dfly: accept without emitted ids");
    }

private:
    cb::Hy4CudaForward& forward_;
};

device::Profile build_cuda_device_profile(const cb::Hy4CudaForwardScaffold& sc) {
    const auto& sum = sc.summary();
    device::Profile p{};
    p.vendor = "nvidia";
    p.memory_bytes = sum.nvml_available ? sum.nvml_total_bytes : sum.vram_total_bytes;
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, sum.device_index) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, sum.device_index) == cudaSuccess &&
        mem_clock_khz > 0 && bus_width_bits > 0) {
        p.memory_gbytes_ps = 2.0 * static_cast<double>(mem_clock_khz) * 1e3 *
                             (static_cast<double>(bus_width_bits) / 8.0) / 1e9;
    }
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, sum.device_index) == cudaSuccess && sms > 0) {
        p.units = static_cast<std::uint32_t>(sms);
    }
    p.unmeasured = !(p.memory_gbytes_ps > 0.0);
    return p;
}

spec::AutoVerifyPricing build_auto_pricing(const cb::Hy4CudaForward& fwd, std::optional<double> plain_probe_ms,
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
    const std::uint64_t fixed_bytes =
        (sum.trunk_requested_bytes > routed_bytes + emb_bytes) ? (sum.trunk_requested_bytes - routed_bytes - emb_bytes)
                                                               : 0ULL;
    const std::uint64_t row_lat_bytes = static_cast<std::uint64_t>(cfg.kv_lora + cfg.qk_rope) * 2ULL;
    const std::uint64_t per_row_kv =
        static_cast<std::uint64_t>(sliding_layers) * std::min<std::uint32_t>(cfg.window, 512U) * row_lat_bytes +
        static_cast<std::uint64_t>(indexed_layers) * 1024ULL * row_lat_bytes;

    spec::TargetResidentBytes tb{};
    tb.fixed_weight_bytes = fixed_bytes;
    tb.per_row_kv_bytes = per_row_kv;
    tb.expert_bytes = spec::bytes_per_routed_expert(routed_bytes, cfg.experts, moe_layers);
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

    const auto moe_bytes = spec::derive_moe_verify_bytes(tb);
    const auto draft_bytes =
        spec::derive_drafter_cost_bytes(draft_flush_bytes, draft_step_bytes, draft_flush_launches, draft_step_launches);
    const auto dev_profile = build_cuda_device_profile(sc);

    spec::PricingCalibration cal{};
    cal.bw_efficiency = 0.85;
    cal.launch_overhead_us = 4.0;
    cal.verify_launches = verify_launches;
    return spec::resolve_auto_verify_pricing(moe_bytes, draft_bytes, dev_profile, max_rows, plain_probe_ms, nullptr,
                                             cal);
}

class CudaCohortBackend final : public sv::CohortBackend {
public:
    CudaCohortBackend(cb::Hy4CudaForward& forward, bool speculative
#ifdef STRIX_HY4_SERVE_VISION
                      , CudaImageState* image_state
#endif
                      )
        : forward_(forward),
          lanes_(forward.slots()),
          vocab_(forward.config().vocab),
          max_verify_rows_(std::min<std::uint32_t>(kMaxCudaVerifyRows, std::max<std::uint32_t>(1U, forward.max_chunk_rows()))),
          speculative_(speculative && lanes_ == 1U && max_verify_rows_ > 1U),
          dfly_forward_(forward),
#ifdef STRIX_HY4_SERVE_VISION
          image_state_(image_state),
#endif
          prefill_top_(lanes_, 0U),
          lane_needs_logits_(lanes_, false),
          lane_logits_(lanes_) {
    }

    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return lanes_ == 1U ? (speculative_ ? max_verify_rows_ : 1U) : lanes_; }
    std::uint32_t max_positions() const override { return forward_.context(); }
    bool prefill_emits_first() const override { return true; }
    sv::PromptPieceRule prompt_piece_rule() const override { return {slice_alignment_, 0U}; }

    void configure_prefill(sv::CohortConfig& config) {
        config.prompt_slice = forward_.context();
        if (lanes_ <= 1U) return;
        const auto cap = envcfg::number<std::uint32_t>("STRIX_HY4_CUDA_PREFILL_SLICE", 0U);
        if (cap == 0U) return;
        // prefill_slot(..., 0) commits position, KV and Engram token history per max_chunk_rows()
        // block. Yield only between those blocks, leaving the original final tail intact.
        const auto chunk = forward_.max_chunk_rows();
        if (cap % chunk != 0U)
            throw std::invalid_argument("STRIX_HY4_CUDA_PREFILL_SLICE must be a multiple of the resolved CUDA chunk (" +
                                        std::to_string(chunk) + " rows)");
        if (cap >= config.prompt_slice) return;
        slice_alignment_ = chunk;
        config.prompt_slice_decoding = cap;
    }
    bool supports_final_logits() const override { return true; }
    bool reads_window_rows() const override { return lanes_ == 1U; }
    bool reads_host_window_rows() const override { return lanes_ == 1U; }

    std::uint32_t max_window(std::uint32_t lane) const override {
        if (lanes_ > 1U || !speculative_) return 1U;
        return speculative_window(forward_.position(lane), max_verify_rows_, forward_.context());
    }

    std::uint32_t prefill_top(std::uint32_t lane) override { return prefill_top_.at(lane); }

    void bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler) override {
        if (sampler) lane_needs_logits_.at(lane) = true;
    }

    void bind_score_selection(std::uint32_t lane) override { lane_needs_logits_.at(lane) = true; }

#ifdef STRIX_HY4_SERVE_VISION
    bool supports_embed_rows() const override { return image_state_ != nullptr; }

    void bind_lane_embeds(std::uint32_t lane, std::shared_ptr<const session::EmbedTable> table) override {
        if (lane >= lanes_) throw std::out_of_range("hy4 cuda serve: lane out of range");
        if (lanes_ == 1U) discard_pending();
        // Reset any stale sequence state before binding the new image plan so prefill(..., first=true) preserves it.
        if (forward_.position(lane) != 0U) forward_.reset_slot(lane);
        if (!table || !image_state_) {
            forward_.clear_slot_image(lane);
            return;
        }
        const auto it = image_state_->plans.find(table.get());
        if (it == image_state_->plans.end()) {
            forward_.clear_slot_image(lane);
            return;
        }
        forward_.bind_slot_image(lane, it->second.plan, image_state_->axis);
        image_state_->by_request.erase(it->second.request_id);
        image_state_->plans.erase(it);
    }
#endif

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        prefill_impl(lane, tokens, first, true);
    }

    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const sv::CohortPrefillScope& scope) override {
        prefill_impl(lane, tokens, first, scope.final);
    }

    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.empty()) return;
        if (lanes_ == 1U) {
            if (groups.size() != 1U || groups.front().lane != 0U)
                throw std::logic_error("hy4 cuda serve: single-slot forward requires one verify group");
            discard_pending();
            const bool use_rows = tokens.size() > 1U || groups.front().reads_scores;
            if (use_rows) {
                forward_.forward_rows(tokens, groups.front().reads_scores);
                const auto greedy = forward_.rows_greedy();
                if (greedy.size() < tokens.size())
                    throw std::logic_error("hy4 cuda serve: forward_rows greedy count mismatch");
                std::copy_n(greedy.begin(), tokens.size(), top.begin());
                pending_verify_ = true;
                pending_rows_ = static_cast<std::uint32_t>(tokens.size());
            } else {
                top.front() = forward_.step_greedy(tokens.front());
            }
            return;
        }

        // Multi-slot batched decode: 1 token per active lane via Hy4CudaForward::forward_cohort.
        cohort_slots_.clear();
        cohort_tokens_.clear();
        cohort_slots_.reserve(groups.size());
        cohort_tokens_.reserve(groups.size());
        bool any_scores = false;
        std::size_t off = 0U;
        for (const auto& g : groups) {
            if (g.rows != 1U)
                throw std::logic_error("hy4 cuda serve: multi-slot cohort requires 1 row per active group");
            if (off >= tokens.size())
                throw std::logic_error("hy4 cuda serve: cohort token span shorter than groups");
            cohort_slots_.push_back(g.lane);
            cohort_tokens_.push_back(tokens[off]);
            any_scores = any_scores || g.reads_scores;
            off += g.rows;
        }
        const auto greedy = forward_.forward_cohort(cohort_slots_, cohort_tokens_, any_scores);
        if (greedy.size() < groups.size())
            throw std::logic_error("hy4 cuda serve: forward_cohort greedy count mismatch");
        for (std::size_t i = 0U; i < groups.size(); ++i) top[i] = greedy[i];
        if (any_scores) {
            const auto& logits = forward_.last_logits();
            if (logits.size() < groups.size() * std::size_t{vocab_})
                throw std::logic_error("hy4 cuda serve: forward_cohort logits size mismatch");
            for (std::size_t i = 0U; i < groups.size(); ++i) {
                if (!groups[i].reads_scores) continue;
                auto& dst = lane_logits_.at(groups[i].lane);
                const auto* src = logits.data() + i * std::size_t{vocab_};
                dst.assign(src, src + vocab_);
            }
        }
    }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        if (lanes_ == 1U && pending_verify_) {
            return read_row_logits(lane, pending_rows_ - 1U);
        }
        return lane_logits_.at(lane);
    }

    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t row) override {
        if (lanes_ == 1U && pending_verify_) {
            const auto& logits = forward_.rows_logits();
            const std::size_t offset = std::size_t{row} * vocab_;
            if (row >= pending_rows_ || offset + vocab_ > logits.size())
                throw std::logic_error("hy4 cuda serve: row logits out of range");
            return std::span<const float>(logits.data() + offset, vocab_);
        }
        if (row != 0U) throw std::logic_error("hy4 cuda serve: row > 0 without pending verify");
        return lane_logits_.at(lane);
    }

    void commit(std::span<const std::uint32_t> keep) override {
        if (lanes_ == 1U && pending_verify_) {
            forward_.commit_rows(keep.front());
            pending_verify_ = false;
            pending_rows_ = 0U;
        }
    }

    void discard_verify() override { discard_pending(); }

    void release(std::uint32_t lane) override {
        if (lanes_ == 1U) {
            discard_pending();
            dfly_chain_.reset();
        }
        forward_.reset_slot(lane);
        prefill_top_.at(lane) = 0U;
        lane_needs_logits_.at(lane) = false;
        lane_logits_.at(lane).clear();
    }

    std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                std::uint64_t position) override {
        if (lane != 0U || lanes_ != 1U || !speculative_ || !forward_.has_dfly()) return {};
        ensure_pricing(anchor);
        const auto base = forward_.dfly_policy();
        const auto policy = spec::block_chain::override_block_policy(
            base, std::min(base.block, max_verify_rows_), max_verify_rows_);
        dfly_chain_.emplace(policy, dfly_forward_);
        dfly_chain_->enable_logit_offset();
        dfly_chain_->start(anchor, position);

        const double flush_ms = pricing_->draft_costs.flush_ms;
        const double step_ms = pricing_->draft_costs.step_ms;
        const auto verify_curve = pricing_->verify_curve;
        const std::uint32_t max_verify_rows = max_verify_rows_;

        spec::ChainArm block{&*dfly_chain_, "dfly", 0.0, true};
        block.available = [fwd = &forward_, policy](std::uint64_t pos, std::uint32_t width) {
            const std::uint32_t draft_rows = spec::block_chain::arm_draft_rows(policy, width);
            return draft_rows != 0U && fwd->dfly_room(pos, draft_rows);
        };
        block.tune = [policy, flush_ms, step_ms, max_verify_rows](spec::BlockConfig& c) {
            tune_base_config(c, flush_ms, step_ms, max_verify_rows);
            c = spec::parallel_block_config(policy, flush_ms, std::move(c), step_ms);
        };
        block.seed = [verify_curve, cost = pricing_->verify_cost, max_verify_rows](spec::BlockDrafter& d) {
            d.seed_verify_curve(std::span<const double>(verify_curve), max_verify_rows);
            d.bind_moe_fit(cost);
            d.seed_chain_survival(std::span<const double>(kCudaDflySurvival), 2.0);
        };

        spec::ChainArm fallback{nullptr, "lookup"};
        fallback.available = [room = block.available](std::uint64_t pos, std::uint32_t width) {
            return !room(pos, width);
        };
        fallback.probe_max_tokens = 1.5;
        return {std::move(block), std::move(fallback)};
    }

    void tune_lane_speculation(spec::BlockConfig& config) const override {
        if (!pricing_) return;
        tune_base_config(config, pricing_->draft_costs.flush_ms, pricing_->draft_costs.step_ms, max_verify_rows_);
    }

    void seed_lane_speculation(spec::BlockDrafter& drafter) const override {
        if (!pricing_) return;
        drafter.bind_moe_fit(pricing_->verify_cost);
        drafter.seed_verify_curve(std::span<const double>(pricing_->verify_curve), max_verify_rows_);
    }

private:
    static void tune_base_config(spec::BlockConfig& c, double flush_ms, double step_ms, std::uint32_t max_verify_rows) {
        c.arbiter.windows.clear();
        for (std::uint32_t w = 1U; w <= max_verify_rows; ++w) c.arbiter.windows.push_back(w);
        c.copy = true;
        c.hybrid = true;
        c.chain_max_k = max_verify_rows - 1U;
        c.chain_seed_step_ms = step_ms;
        c.chain_seed_flush_ms = flush_ms;
        c.fixed_costs = true;
        c.learn_chain_costs = true;
        c.suffix_tail.enabled = strix::envcfg::flag("STRIX_HY4_SPEC_SUFFIX_TAIL", true);
        c.suffix_tail.min_match = 3U;
    }

    void discard_pending() {
        if (!pending_verify_) return;
        forward_.commit_rows(0U);
        pending_verify_ = false;
        pending_rows_ = 0U;
    }

    void ensure_pricing(std::uint32_t anchor) {
        if (pricing_) return;
        std::optional<double> probe_ms;
        if (forward_.position(0U) < forward_.context()) {
            probe_ms = spec::probe_verify_step(forward_, anchor);
        }
        pricing_ = build_auto_pricing(forward_, probe_ms, max_verify_rows_);
    }

    void prefill_impl(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first, bool is_final) {
        if (lanes_ == 1U) {
            discard_pending();
            dfly_chain_.reset();
        }
        if (first && forward_.position(lane) != 0U) forward_.reset_slot(lane);
        const bool need_logits = is_final && lane_needs_logits_.at(lane);
        const std::uint32_t greedy = forward_.prefill_slot(lane, tokens, 0U, need_logits);
        prefill_top_.at(lane) = greedy;
        if (need_logits) {
            lane_logits_.at(lane) = forward_.last_logits();
        } else if (is_final) {
            lane_logits_.at(lane).clear();
        }
    }

    cb::Hy4CudaForward& forward_;
    std::uint32_t lanes_ = 1U;
    std::uint32_t slice_alignment_ = 0U;
    std::uint32_t vocab_ = 0U;
    std::uint32_t max_verify_rows_ = kMaxCudaVerifyRows;
    bool speculative_ = false;
    bool pending_verify_ = false;
    std::uint32_t pending_rows_ = 0U;
    CudaDflyBlockForward dfly_forward_;
    std::optional<spec::ParallelBlockDrafter> dfly_chain_;
    std::optional<spec::AutoVerifyPricing> pricing_;
#ifdef STRIX_HY4_SERVE_VISION
    CudaImageState* image_state_ = nullptr;
#endif
    std::vector<std::uint32_t> prefill_top_;
    std::vector<bool> lane_needs_logits_;
    std::vector<std::vector<float>> lane_logits_;
    std::vector<std::uint32_t> cohort_slots_;
    std::vector<std::uint32_t> cohort_tokens_;
};

struct CudaServeState {
#ifdef STRIX_HY4_SERVE_VISION
    std::shared_ptr<VisionStack> vision_stack;
    std::unique_ptr<CudaImageState> image_state;
#endif
    cb::ForwardOptions options;
    cb::Hy4CudaForward forward;
    CudaCohortBackend backend;

    CudaServeState(cb::ForwardOptions opts, bool speculative
#ifdef STRIX_HY4_SERVE_VISION
                   , std::shared_ptr<VisionStack> vision
#endif
                   )
        :
#ifdef STRIX_HY4_SERVE_VISION
          vision_stack(std::move(vision)),
          image_state(vision_stack ? std::make_unique<CudaImageState>(vision_stack->model) : nullptr),
#endif
          options(std::move(opts)),
          forward(options),
          backend(forward, speculative
#ifdef STRIX_HY4_SERVE_VISION
                  , image_state.get()
#endif
                  ) {
    }
};

}  // namespace

SessionAssets load_cuda_service(const Options& options, const PackFacts& pack) {
    if (options.pair_cut != 0U)
        throw std::invalid_argument("hy4_flash CUDA serve does not support --pair-cut yet");
    if (options.tensor_pair)
        throw std::invalid_argument("hy4_flash CUDA serve does not support --tp2 yet");
    if (options.prefix_cache_mb != 0U || options.sessions)
        throw std::invalid_argument("hy4_flash CUDA serve does not support --prefix-cache-mb / --sessions yet");

    const auto context = effective_context(options, pack);
    if (context == 0U || context > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("hy4_flash serve needs a valid --ctx or pack context_length");

    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        throw std::runtime_error("hy4_flash CUDA serve could not query the selected CUDA device");

    const auto decode = served_decode(options, pack);
    const auto tier = options.profile.profile.value_or(::strix::profile::Name::standard);
    const bool exact = (tier == ::strix::profile::Name::standard);

    const bool explicit_dfly = !options.dfly.empty() && options.dfly != "off";
    if (!decode.speculation.enabled && explicit_dfly)
        throw std::invalid_argument("--dfly needs speculative decode");

    const bool spec_disabled_for_slots = decode.speculation.enabled && options.slots > 1U;
    if (spec_disabled_for_slots) {
        // Intentional gate: Hy4CudaForward::forward_cohort() executes 1 token per active slot without
        // multi-row per-slot verify/rollback, and forward_rows()/dfly_block() operate on slot 0 only.
        std::cerr << "hy4 cuda serve warning: speculative decode disabled"
                  << (explicit_dfly ? " (ignoring --dfly " + options.dfly + ")" : "")
                  << " because --slots " << options.slots
                  << " > 1: CUDA multi-slot forward_cohort executes 1 token per active slot without "
                     "multi-row verify/rollback (use --slots 1 for DFly2/lookup speculation, or pass "
                     "--no-mtp / STRIX_MTP=0 for plain multi-slot decode without this warning)\n";
    }
    const bool spec_disabled_for_prompt_rows =
        decode.speculation.enabled && options.slots == 1U && options.prompt_rows && *options.prompt_rows == 1U;
    const bool speculative = decode.speculation.enabled && options.slots == 1U && !spec_disabled_for_prompt_rows;

    cb::ForwardOptions fwd_opts{};
    fwd_opts.loader.checkpoint_path = options.gguf;
    fwd_opts.loader.device_index = device;
    fwd_opts.context = static_cast<std::uint32_t>(context);
    fwd_opts.slots = options.slots;
    if (options.prompt_rows && *options.prompt_rows > 0U)
        fwd_opts.max_chunk_rows = std::min<std::uint32_t>(*options.prompt_rows, cb::kMaxChunkRows);
    if (spec_disabled_for_prompt_rows) {
        std::cerr << "hy4 cuda serve warning: speculative decode disabled"
                  << (explicit_dfly ? " (ignoring --dfly " + options.dfly + ")" : "")
                  << " because --prompt-rows 1 clamps max_verify_rows to 1\n";
    } else if (speculative && options.prompt_rows && *options.prompt_rows > 0U && *options.prompt_rows < kMaxCudaVerifyRows) {
        std::cerr << "hy4 cuda serve warning: clamping max_verify_rows to " << *options.prompt_rows
                  << " to match --prompt-rows " << *options.prompt_rows << '\n';
    }
    fwd_opts.prefill_tier = exact ? exec::PrefillTier::exact
                                  : (tier == ::strix::profile::Name::turbo ? exec::PrefillTier::turbo
                                                                           : exec::PrefillTier::fast);

    // Resolve DFly2 sidecar policy matching hip_session.cpp.
    const auto block_policy = options.block_drafter_policy_enabled
        ? ::strix::hy4::BlockDrafterPolicy{*options.block_drafter_policy_enabled, options.block_drafter_policy_sidecar}
        : ::strix::hy4::block_drafter_policy(options.model_id);
    if (!speculative || options.dfly == "off") {
        fwd_opts.loader.load_dfly = false;
    } else if (!options.dfly.empty() && options.dfly != "beside") {
        fwd_opts.loader.load_dfly = true;
        fwd_opts.loader.dfly_shard = options.dfly;
    } else if (!block_policy.block) {
        if (options.dfly == "beside")
            throw std::invalid_argument("--dfly beside is disabled by this model's drafter policy (block=false)");
        fwd_opts.loader.load_dfly = false;
    } else {
        std::filesystem::path dfly_path;
        if (auto found = cb::discover_dfly_shard(options.gguf)) {
            dfly_path = std::move(*found);
        } else {
            const auto resolved = resolve_block_drafter(options.dfly, options.gguf, true, block_policy);
            if (resolved.enabled()) dfly_path = resolved.path;
        }
        if (!dfly_path.empty()) {
            fwd_opts.loader.load_dfly = true;
            fwd_opts.loader.dfly_shard = std::move(dfly_path);
        } else if (options.dfly == "beside") {
            throw std::invalid_argument("--dfly beside needs a DFly2 shard beside the pack");
        } else {
            fwd_opts.loader.load_dfly = false;
        }
    }

    std::vector<std::filesystem::path> parts;
    if (::strix::hy4::is_hf_checkpoint_path(options.gguf)) {
        parts.emplace_back(options.gguf);
    } else {
        for (const auto& part : weight_pack::gguf_parts(options.gguf)) parts.emplace_back(part);
    }
    const auto model = build_model_content_identity(::strix::hy4::hy4_model_content_files(parts));
    std::string execution_identity = sv::worker_execution_identity(
        "hy4", model_content_identity_hex(model),
        options.profile.profile ? ::strix::profile::name(*options.profile.profile) : "default",
        "backend=cuda|route=one-node");

    auto tokenizer = std::make_shared<sv::BpeApiTokenizer>(::strix::hy4::load_hy4_tokenizer(options.gguf));

#ifdef STRIX_HY4_SERVE_VISION
    std::shared_ptr<VisionStack> vision_stack;
    if (!options.vision.empty()) {
        const std::filesystem::path vision_path =
            (options.vision == "auto") ? std::filesystem::path(options.gguf) : std::filesystem::path(options.vision);
        vision::TowerRequest tower_req;
#ifdef STRIX_HY4_SERVE_VISION_CUDA
        tower_req.device_linked = true;
#endif
        tower_req.reference_tier = exact;
        tower_req.cpu = vision::tower_cpu_from_env();
        vision::DeviceTowerFactory device_factory;
#ifdef STRIX_HY4_SERVE_VISION_CUDA
        device_factory = &make_cuda_tower;
#endif
        const sv::media::Limits media_limits;
        vision::DecodeLimits decode_limits;
        decode_limits.max_bytes = media_limits.max_image_bytes;
        decode_limits.max_pixels = media_limits.max_pixels;
        vision_stack = make_vision_stack_from_path(
            vision_path, [tok = tokenizer](const std::string& text) { return tok->encode(text, true); }, decode_limits,
            tower_req, device_factory, VisionRecipe{}, pack.dialect.suffix);
        std::cerr << "hy4 cuda serve vision on (" << vision_stack->encoder->arithmetic() << " tower: "
                  << vision_stack->tower.reason << ")\n";
        execution_identity += "|vision=" + vision_stack->bridge->identity();
    }
#else
    if (!options.vision.empty())
        throw std::invalid_argument("--vision: built without Hy4 vision serving libraries");
#endif

    auto state = std::make_shared<CudaServeState>(std::move(fwd_opts), speculative
#ifdef STRIX_HY4_SERVE_VISION
                                                  , vision_stack
#endif
    );

    std::cerr << "hy4 cuda serve device=" << device << " (" << prop.name << " sm_" << prop.major << prop.minor
              << ") slots=" << state->forward.slots() << " ctx=" << state->forward.context()
              << " speculation="
              << (speculative ? (state->forward.has_dfly() ? "dfly+lookup" : "lookup")
                              : (spec_disabled_for_slots ? "off (disabled: slots>1)"
                                 : (spec_disabled_for_prompt_rows ? "off (disabled: prompt-rows=1)" : "off")))
              << '\n';

    SessionAssets assets;
    assets.tokenizer = std::move(tokenizer);
    assets.execution_identity = std::move(execution_identity);
    assets.cohort = &state->backend;
    state->backend.configure_prefill(assets.cohort_config);
    assets.cohort_config.context_draft = false;  // LaneSpeculator owns lookup.
    assets.cohort_config.lane_speculation.enabled = speculative;
    assets.cohort_config.sampled_drafts = speculative;
    assets.cohort_config.max_draft = 0U;
    assets.cohort_config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    assets.context_tokens = state->options.context;
    assets.vocab = state->forward.config().vocab;

#ifdef STRIX_HY4_SERVE_VISION
    if (state->vision_stack && state->image_state) {
        assets.vision_adapter = std::shared_ptr<sv::ApiMediaAdapter>(state->vision_stack,
                                                                     state->vision_stack->bridge.get());
        assets.vision_arithmetic = state->vision_stack->encoder->arithmetic();
        assets.vision_on_epoch = [](std::uint64_t) {};
        auto* img_state = state->image_state.get();
        const std::uint64_t max_pos = state->options.context;
        assets.prepare_embeds = [img_state, max_pos](const sv::GenerationJob& job, sv::CohortRequest& request) {
            if (!job.embeds) return;
            auto plan = img_state->embeds.plan(job.prompt, job.embeds, max_pos);
            request.embeds = job.embeds;
            request.prompt = plan.tokens;
            img_state->plans[job.embeds.get()] = {request.id, std::move(plan)};
            img_state->by_request[request.id] = job.embeds.get();
        };
        assets.withdraw_embeds = [img_state](std::uint64_t request_id) {
            const auto it = img_state->by_request.find(request_id);
            if (it == img_state->by_request.end()) return;
            img_state->plans.erase(it->second);
            img_state->by_request.erase(it);
        };
    }
#endif

    assets.owner = std::move(state);
    return assets;
}

}  // namespace strix::hy4::serve
