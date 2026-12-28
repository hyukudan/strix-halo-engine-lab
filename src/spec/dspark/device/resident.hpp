#pragma once

#include "markov_head_device.hpp"
#include "core/resident_greedy.hpp"
#include "ops/glu/swiglu_rows.hpp"
#include "spec/draft/compact_picker_device.hpp"
#include "spec/dspark/device/resident_context.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "serve/speculative_round.hpp"
#include "strix/head_argmax.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/draft/pick_confidence.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/head_argmax.cuh"
#endif

#include <cstdio>
#include <memory>

namespace strix::spec::dspark {

// Request-owned binding. The verifier controls target publication; the shared
// controller supplies the next anchor and the number of proposals to read.
template <class Traits, class Target>
class Resident final : public spec::ChainDrafter {
    using D = typename Traits::Checkpoint;
    using Taps = typename Traits::Taps;
    static constexpr unsigned kHiddenWidth = Traits::hidden_width;
    static constexpr unsigned kKvWidth = Traits::kv_width;
    static constexpr unsigned kKvHeads = Traits::kv_heads;
    using Context = ResidentContext<Traits>;
    using Weights = ResidentWeights<Traits>;
    using Ops = DeviceRows<Traits>;
    static constexpr unsigned kHeadWidth = Traits::head_width;
    static constexpr unsigned kQueryHeads = Traits::query_heads;
    static constexpr unsigned kQueryWidth = Traits::query_width;
    static constexpr unsigned kVocabulary = Traits::vocabulary;
    static constexpr unsigned kOutputVocabulary = Traits::output_vocabulary;
    static constexpr unsigned kMaxContext = Traits::max_context;
    static constexpr float kLogitSoftcap = Traits::logit_softcap;
    static constexpr unsigned rank = D::markov_rank;
    static constexpr unsigned recurrent_width = 2U * rank;
    static constexpr unsigned context_width = 2U * kHiddenWidth;
    static constexpr unsigned affine_width = recurrent_width + context_width;
    static constexpr unsigned affine_outputs = 3U * rank;
    static constexpr unsigned max_drafts = D::block - 1U;

    struct LaneJob {
        unsigned slot, anchor, position, count;
        Context* context;
        std::span<const std::uint16_t> taps;
    };

public:
    Resident(Target target, unsigned positions, const std::string& path, unsigned lane_slots = 1U,
             unsigned cohort_rows = 0U)
        : target_(std::move(target)), stream_(target_.stream()), weights_(path, stream_), context_(positions, weights_),
          lane_slots_(lane_slots), batch_lanes_(spec::block_batch_capacity(lane_slots, std::max(cohort_rows, target_.max_rows()), D::block)),
          row_window_(target_.row_window()), forward_binding_(*this), controller_(D::policy(), forward_binding_), hidden_(block_rows() * kHiddenWidth),
          normalized_(hidden_.span().size()),
          branch_(hidden_.span().size()), query_(block_rows() * kQueryWidth), attended_(query_.span().size()),
          key_(block_rows() * kKvWidth), value_(key_.span().size()), gate_(block_rows() * D::intermediate),
          up_(gate_.span().size()), zero_(kHeadWidth), failure_(1U), features_(proposal_rows() * context_width),
          context_affine_(proposal_rows() * affine_outputs), recurrent_affine_(std::size_t{batch_lanes_} * affine_outputs),
          recurrent_(std::size_t{batch_lanes_} * recurrent_width), latent_(std::size_t{batch_lanes_} * rank),
          context_matrix_(affine_outputs * context_width), recurrent_matrix_(affine_outputs * recurrent_width),
          folded_(std::size_t{kOutputVocabulary} * rank), bias_(kOutputVocabulary),
          scores_(proposal_rows() * kOutputVocabulary), correction_(std::size_t{batch_lanes_} * kOutputVocabulary),
#if defined(__HIPCC__)
          pick_scratch_(static_cast<std::size_t>(hip_greedy_rows_scratch_bytes(1U, kOutputVocabulary))),
          pick_reply_(1U),
#else
          pick_scratch_(head_argmax::default_chunks(kOutputVocabulary)),
#endif
          picks_(proposal_rows()), pick_confidence_(proposal_rows()) {
        device::native::clear(zero_.data(), zero_.span().size_bytes(), stream_);
        const auto* affine = weights_.get("markov_head.rnn_proj.weight");
        transform(context_matrix_.span().size(),
                  core::markov_device::CopyAffineSlice{affine, context_matrix_.data(), affine_width, context_width,
                                                       recurrent_width});
        transform(recurrent_matrix_.span().size(),
                  core::markov_device::CopyAffineSlice{affine, recurrent_matrix_.data(), affine_width, recurrent_width, 0U});
        // The folded head depends only on weights: build it here, at load, not in the first draft round (it is a
        // 201K x (rank + 1) x 2,304 FP64 dot product, seconds on gfx1151, which landed inside the timed decode).
        fold();
        // Set up on the same stream as the target. Failed setup ends this request.
        device::native::synchronize(stream_);
    }

#if defined(__HIPCC__)
    ~Resident() override {
        if (!solo_graph_stats_) return;
        const auto& work = solo_graphs_.submissions();
        std::fprintf(stderr, "strix-decode-graph/v1 route=dspark enabled=%u captures=%u "
                             "host_graph_launches=%llu graph_nodes=%llu graph_rows=%llu\n",
            static_cast<unsigned>(solo_graphs_enabled_), solo_graphs_.instantiations(),
            static_cast<unsigned long long>(work.launches), static_cast<unsigned long long>(work.nodes),
            static_cast<unsigned long long>(work.rows));
    }
#endif

    void start(std::uint32_t anchor, std::uint32_t position) {
        const auto taps = target_.committed_taps();
        if (taps.size() != Taps::elements(position))
            throw std::logic_error("invalid resident DSpark start frontier");
        context_.bind(target_.slot0_sequence());
        controller_.start(anchor, position);
    }

    using RoundOffer = spec::LaneDraftOffer;

    [[nodiscard]] static constexpr unsigned resident_block() { return D::block; }
    [[nodiscard]] static constexpr unsigned resident_context_window() { return 0U; }
    [[nodiscard]] unsigned projected_tap_frontier() const {
        return context_.projected(target_.slot0_sequence());
    }

    [[nodiscard]] exec::DraftGraphInput stage_resident_context(
        const exec::ResidentDraftVerifyInput& input, unsigned, const TokenSampler* sampler, bool /*graph_io*/ = false) {
        if (input.frontier == 0U || input.tap_frontier != projected_tap_frontier() ||
            input.lease.generation != target_.slot0_sequence() || input.lease.slot != 0U)
            throw std::invalid_argument("invalid resident DSpark context binding");
        if (sampler && !compact_picker_) compact_picker_ = std::make_unique<spec::CompactDraftPicker>();
        start(input.anchor, input.frontier);
        device::native::clear(failure_.data(), sizeof(unsigned), stream_);
        return context_.stage(target_.committed_taps(), target_, target_.max_rows(), failure_.data(), stream_);
    }

    void publish_resident_context(const exec::DraftGraphInput& input) { context_.publish(input); }

    [[nodiscard]] spec::ResidentBlockProposals enqueue_block_proposals(const exec::ResidentDraftVerifyInput* input,
        const exec::DraftGraphInput* context, unsigned count, const TokenSampler* sampler,
        spec::ResidentBlockProposalStorage storage) {
        const auto entries = std::size_t{count} * spec::CompactDraftPicker::support_size;
        if (!input || !context || count == 0U || count > max_drafts || (sampler &&
            (!compact_picker_ || !storage.batch || storage.tokens.size() < entries || storage.probabilities.size() < entries)))
            throw std::invalid_argument("invalid resident DSpark proposal binding");
        context_.enqueue(context, target_, failure_.data(), stream_);
        enqueue_block_rows(0U, 0U, input);
        enqueue_proposals(count, 0U, false, {}, input, sampler, storage);
        if (sampler) transform(1U, spec::PublishCompactDraft{input, failure_.data(), storage.batch, count});
        return {picks_.data(), failure_.data(), storage.batch};
    }

    void admit_round_lane(unsigned slot, unsigned context_rows) {
        if (slot >= lane_slots_) throw std::invalid_argument("invalid DSpark draft KV slot");
        (void)lane_context(slot, context_rows);
    }

    // Serving startup: every extra slot's context, unbound; admission binds it.
    void reserve_round_lanes(unsigned slots, unsigned context_rows) {
        const auto count = std::min(slots, lane_slots_);
        if (count < 2U) return;
        if (slot_contexts_.size() < count - 1U) slot_contexts_.resize(count - 1U);
        for (auto& context : std::span(slot_contexts_).first(count - 1U))
            if (!context) context = std::make_unique<Context>(context_rows, weights_);
    }

    [[nodiscard]] bool has_round_lane(unsigned slot) const {
        return slot == 0U || (slot <= slot_contexts_.size() && slot_contexts_[slot - 1U] != nullptr);
    }

    [[nodiscard]] unsigned resident_round_contexts() const {
        return static_cast<unsigned>(std::ranges::count_if(slot_contexts_, [](const auto& owner) {
            return owner != nullptr;
        }));
    }

    void release_round_lane(unsigned slot) {
        if (slot == 0U || !has_round_lane(slot)) return;
        device::native::synchronize(stream_);
        round_jobs_.clear();
        slot_contexts_[slot - 1U].reset();
    }

    bool reserve_round_inputs(std::span<serve::CohortProposal> lanes) {
        if (failed_ || resident_inputs_declined_ || lanes.empty() || lanes.size() > lane_slots_ ||
            std::ranges::any_of(lanes, [&](const auto& lane) { return lane.lane >= lane_slots_; })) return false;
        try {
            if (!resident_takes_) resident_takes_.emplace(lane_slots_);
            prepare_round_jobs(lanes);
        } catch (const std::runtime_error&) {
            resident_inputs_declined_ = true;
            return false;
        }
        if (round_jobs_.size() != lanes.size()) return false;
        const auto takes = resident_takes_->host();
        std::ranges::fill(takes, RoundDraftTake{});
        for (std::uint32_t i = 0; i < lanes.size(); ++i) {
            const auto& job = round_jobs_[i];
            const auto sequence = target_.cohort_tap_sequence(job.slot);
            takes[job.slot] = {{sequence, job.position, job.anchor, job.count, true}, i};
            lanes[i].room = job.count;
        }
        return true;
    }

    void enqueue_resident_round() {
        resident_draft_transaction([&] {
            round_replies_.start_device(round_jobs_.size(), max_drafts, lane_slots_);
            for_each_block_batch(std::span<const LaneJob>(round_jobs_), batch_lanes_,
                [&](auto batch, std::size_t first) { draft_lane_pass(batch, first, false); });
        }, [&] {
            failed_ = true;
            try { device::native::synchronize(stream_); } catch (...) {}
        });
    }

    [[nodiscard]] serve::ResidentRoundInputs resident_round_inputs() const {
        // These picks were submitted at the committed frontier of this round.
        return {resident_takes_->device(), nullptr, round_replies_.device_rows().data(), max_drafts, kOutputVocabulary};
    }

    void finish_resident_round_inputs(std::span<const ::strix::session::SlotRows> windows,
                                      std::span<const std::uint32_t> usable, bool consumed) noexcept {
        if (!consumed) return;
        for (std::size_t i = 0; i < windows.size(); ++i)
            if (usable[i] < windows[i].rows) failed_ = true;
    }

    void draft_slots(std::span<const serve::CohortProposal> lanes,
                     std::vector<RoundOffer>& proposals, bool confidence) {
        prepare_round_jobs(lanes);
        if (round_jobs_.empty()) return;
        for (const auto& job : round_jobs_)
            if (proposals.size() <= job.slot) proposals.resize(std::size_t{job.slot} + 1U);
        const auto jobs = std::span<const LaneJob>(round_jobs_);
        const auto forward = [&](auto batch, std::size_t first) { draft_lane_pass(batch, first, confidence); };
        const auto publish = [&](std::size_t i, const LaneJob& job) {
            round_replies_.offer(i, job.count, kOutputVocabulary, confidence, proposals[job.slot]);
        };
        resident_draft_transaction([&] {
            if (resident_runtime_enabled()) {
                round_replies_.collect(jobs, batch_lanes_, max_drafts, stream_, forward, publish);
            } else {
                round_replies_.start(jobs.size(), max_drafts);
                for_each_block_batch(jobs, batch_lanes_, forward);
                round_replies_.read(stream_);
                for (std::size_t i = 0; i < jobs.size(); ++i) publish(i, jobs[i]);
            }
        }, [&] {
            for (const auto& job : jobs) proposals[job.slot] = {};
            failed_ = true;
            try { device::native::synchronize(stream_); } catch (...) {}
        });
    }

    [[nodiscard]] unsigned batch_lanes() const noexcept { return batch_lanes_; }

    [[nodiscard]] bool failed() const noexcept { return failed_; }
    [[nodiscard]] std::span<const float> last_confidence() const noexcept { return controller_.last_confidence(); }

    // Device view for parity checks after a completed single-sequence draft.
    [[nodiscard]] std::span<const float> markov_feature_row() const { return {context_.markov(), kHiddenWidth}; }

    void draft(std::span<const std::uint32_t> prefix, std::uint32_t count, std::vector<std::uint32_t>& out) override {
        if (failed_) throw std::logic_error("invalid resident DSpark session");
        if (controller_.anchor_pos() > kMaxContext - D::block) {
            out.clear();
            return;
        }
        try {
            controller_.draft(prefix, count, out);
        } catch (...) {
            failed_ = true;
            try { device::native::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

    void accept(std::span<const std::uint32_t> emitted) override { controller_.accept(emitted); }
    [[nodiscard]] bool defer_draft() noexcept override { return controller_.defer_draft(); }
    void price_verify(const spec::Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) override {
        controller_.price_verify(arbiter, context, price);
    }

private:
    void prepare_round_jobs(std::span<const serve::CohortProposal> lanes) {
        round_jobs_.clear();
        const auto context_rows = target_.cohort_draft_tap_rows();
        for (const auto& lane : lanes) {
            const auto count = std::min(lane.room, spec::max_drafts(controller_.policy(), 0U));
            if (count == 0U || lane.output != serve::CohortOutput::greedy || lane.pending >= kVocabulary ||
                lane.position > std::min(context_rows, kMaxContext - D::block)) continue;
            const auto position = static_cast<unsigned>(lane.position);
            const auto taps = target_.cohort_committed_taps(lane.lane, position);
            if (taps.empty()) continue;
            auto& context = lane_context(lane.lane, context_rows);
            round_jobs_.push_back({lane.lane, lane.pending, position, count, &context, taps});
        }
    }

    // Context is caught up lazily from the target, including lookup-only and
    // serial rounds. This callback runs after the target commits.
    class ForwardBinding final : public spec::BlockForward {
    public:
        explicit ForwardBinding(Resident& owner) : owner_(owner) {}
        void forward(const spec::BlockRequest& request, std::vector<std::uint32_t>& proposals,
                     std::vector<float>& confidence) override {
            owner_.forward(request, proposals, confidence);
        }
        void accept(std::span<const std::uint32_t>) override {}
    private:
        Resident& owner_;
    };

    template <class Transform>
    void transform(std::size_t count, Transform operation) {
        device::native::check(core::pointwise::elements(count, operation, stream_), "enqueue DSpark transform");
    }

    void project(const float* input, unsigned width, unsigned rows, const std::uint16_t* weights,
                 unsigned outputs, float* output, bool round = true) {
        const std::array view{core::Bf16RowProjection{weights, outputs, output, round}};
        target_.dense(input, width, rows, view);
    }

    [[nodiscard]] std::size_t block_rows() const { return std::size_t{batch_lanes_} * D::block; }
    [[nodiscard]] std::size_t proposal_rows() const { return std::size_t{batch_lanes_} * max_drafts; }

    Context& lane_context(unsigned slot, unsigned context_rows) {
        const auto sequence = target_.cohort_tap_sequence(slot);
        if (slot == 0U) {
            context_.bind(sequence);
            return context_;
        }
        if (slot_contexts_.size() < slot) slot_contexts_.resize(slot);
        auto& context = slot_contexts_[slot - 1U];
        if (!context) context = std::make_unique<Context>(context_rows, weights_);
        context->bind(sequence);
        return *context;
    }

    void residual_norm(const std::uint16_t* gain, unsigned rows) {
        const auto elements = std::size_t{rows} * kHiddenWidth;
        transform(elements, core::pointwise::Add{hidden_.data(), branch_.data(), normalized_.data()});
        transform(elements, core::row_transforms::CopyBf16Round{normalized_.data(), hidden_.data()});
        Ops::rms(normalized_.data(), gain, normalized_.data(), rows, kHiddenWidth, stream_);
    }

    void run_layer(unsigned layer, unsigned anchor, std::span<const LaneJob> lanes = {},
                   const std::uint32_t* device_anchor = nullptr) {
        const auto blocks = lanes.empty() ? 1U : static_cast<unsigned>(lanes.size());
        const auto rows = blocks * D::block;
        const auto prefix = "layers." + std::to_string(layer) + ".";
        const auto get = [&](std::string_view suffix) { return weights_.get(prefix + std::string(suffix)); };
        const std::array qkv{
            core::Bf16RowProjection{get("self_attn.q_proj.weight"), kQueryWidth, query_.data(), true},
            core::Bf16RowProjection{get("self_attn.k_proj.weight"), kKvWidth, key_.data(), true},
            core::Bf16RowProjection{get("self_attn.v_proj.weight"), kKvWidth, value_.data(), true}};
        target_.dense(normalized_.data(), kHiddenWidth, rows, qkv);
        const auto window = D::window(layer);
        const auto* q_gain = get("self_attn.q_norm.weight");
        const auto* k_gain = get("self_attn.k_norm.weight");
        // A device anchor (resident capture) binds the single-slot block only.
        const auto* anchor_ptr = lanes.empty() ? device_anchor : nullptr;
        for (unsigned block = 0U; block < blocks; ++block) {
            const auto row = std::size_t{block} * D::block;
            const auto q = row * kQueryWidth, kv = row * kKvWidth;
            const auto position = lanes.empty() ? anchor : lanes[block].position;
            auto& context = lanes.empty() ? context_ : *lanes[block].context;
            Ops::norm_rotary(query_.data() + q, q_gain, D::block, kQueryHeads, position, stream_, anchor_ptr);
            Ops::norm_rotary(key_.data() + kv, k_gain, D::block, kKvHeads, position, stream_, anchor_ptr);
            Ops::attend(window, row_window_ && window != 0U, position, context.cache(layer),
                query_.data() + q, key_.data() + kv, value_.data() + kv, attended_.data() + q, zero_.data(),
                failure_.data(), stream_, anchor_ptr);
        }
        transform(std::size_t{rows} * kQueryWidth, core::row_transforms::Bf16Round{attended_.data()});
        project(attended_.data(), kQueryWidth, rows, get("self_attn.o_proj.weight"), kHiddenWidth, branch_.data());
        residual_norm(get("post_attention_layernorm.weight"), rows);
        const std::array gate_up{
            core::Bf16RowProjection{get("mlp.gate_proj.weight"), D::intermediate, gate_.data(), true},
            core::Bf16RowProjection{get("mlp.up_proj.weight"), D::intermediate, up_.data(), true}};
        target_.dense(normalized_.data(), kHiddenWidth, rows, gate_up);
        transform(std::size_t{rows} * D::intermediate, ops::glu::Bf16SwiGluProduct{gate_.data(), up_.data()});
        project(gate_.data(), D::intermediate, rows, get("mlp.down_proj.weight"), kHiddenWidth, branch_.data());
        const auto* next = layer + 1U < D::layers
            ? weights_.get("layers." + std::to_string(layer + 1U) + ".input_layernorm.weight") : weights_.get("norm.weight");
        residual_norm(next, rows);
    }

    void fold() {
        using namespace core::markov_device;
        const auto* weight = weights_.get("markov_head.hidden_out.weight");
        const auto* bias = weights_.get("markov_head.hidden_out.bias");
        const auto run = [&](auto head) {
            transform(std::size_t{kOutputVocabulary} * (rank + 1U),
                Fold{head, weight, bias, folded_.data(), bias_.data(), kHiddenWidth, rank});
        };
        target_.with_fold_head(run);
    }

    void pick(float* scores, std::uint32_t* token) {
#if defined(__HIPCC__)
        const ExecutionBufferAddress logits{{}, reinterpret_cast<std::uintptr_t>(scores), kOutputVocabulary * sizeof(float), 0U};
        const ExecutionBufferAddress scratch{{}, reinterpret_cast<std::uintptr_t>(pick_scratch_.data()),
                                             pick_scratch_.span().size_bytes(), 0U};
        enqueue_hip_greedy_rows_device(std::span(&logits, 1U), kOutputVocabulary, scratch, pick_reply_.data(), stream_);
        transform(1U, core::StoreGreedyReplyToken{pick_reply_.data(), token});
#else
        namespace argmax = strix::cuda::core::head_argmax;
        const auto chunks = head_argmax::default_chunks(kOutputVocabulary);
        device::native::check(argmax::pick_rows({scores, 0U, kOutputVocabulary, 1U, 0U, chunks, pick_scratch_.data()},
            argmax::EmitIndexOrNone{token}, stream_), "select DSpark proposal");
#endif
    }

    void enqueue_proposals(unsigned depth, std::uint32_t anchor, bool confidence,
                           std::span<const LaneJob> lanes = {}, const exec::ResidentDraftVerifyInput* input = nullptr,
                           const TokenSampler* sampler = nullptr, spec::ResidentBlockProposalStorage storage = {}) {
        if ((input || sampler) && !lanes.empty()) throw std::invalid_argument("resident DSpark capture binds one slot");
        using namespace core::markov_device;
        constexpr auto hidden_bytes = kHiddenWidth * sizeof(float);
        const auto blocks = lanes.empty() ? 1U : static_cast<unsigned>(lanes.size());
        for (unsigned lane = 0; lane < blocks; ++lane) {
            const auto* hidden = normalized_.data() + (std::size_t{lane} * D::block + 1U) * kHiddenWidth;
            const auto* markov = lanes.empty() ? context_.markov() : lanes[lane].context->markov();
            for (unsigned j = 0; j < depth; ++j) {
                auto* feature_row = features_.data() + (std::size_t{lane} * depth + j) * context_width;
                device::native::copy(feature_row, hidden + j * kHiddenWidth, hidden_bytes,
                               device::native::device_to_device, stream_);
                device::native::copy(feature_row + kHiddenWidth, markov, hidden_bytes, device::native::device_to_device, stream_);
            }
            if (blocks > 1U)
                device::native::copy(branch_.data() + std::size_t{lane} * depth * kHiddenWidth, hidden,
                               depth * hidden_bytes, device::native::device_to_device, stream_);
        }
        const auto k = blocks * depth;
        project(features_.data(), context_width, k, context_matrix_.data(), affine_outputs, context_affine_.data(), false);
        const auto* head_rows = blocks > 1U ? branch_.data() : normalized_.data() + kHiddenWidth;
        target_.head(head_rows, scores_.span(), k);
        device::native::clear(recurrent_.data(), std::size_t{blocks} * recurrent_width * sizeof(float), stream_);

        const auto* table = weights_.get("markov_head.markov_w1.weight");
        const auto* affine_bias = weights_.get("markov_head.rnn_proj.bias");
        // Steps within a lane are causal. Each recurrent and folded-head
        // projection takes the same step from all lanes in this pass.
        for (unsigned j = 0; j < depth; ++j) {
            for (unsigned lane = 0; lane < blocks; ++lane) {
                auto* next = picks_.data() + std::size_t{lane} * depth + j;
                const auto token = lanes.empty() ? anchor : lanes[lane].anchor;
                transform(rank, PreviousEmbedding{table, j == 0U ? nullptr : next - 1U, token,
                    kVocabulary, rank, recurrent_.data() + std::size_t{lane} * recurrent_width + rank,
                    input ? &input->anchor : nullptr});
            }
            project(recurrent_.data(), recurrent_width, blocks, recurrent_matrix_.data(),
                    affine_outputs, recurrent_affine_.data(), false);
            for (unsigned lane = 0; lane < blocks; ++lane) {
                const auto row = std::size_t{lane} * depth + j;
                transform(rank, Gate{context_affine_.data() + row * affine_outputs,
                    recurrent_affine_.data() + std::size_t{lane} * affine_outputs, affine_bias,
                    recurrent_.data() + std::size_t{lane} * recurrent_width, latent_.data() + std::size_t{lane} * rank, rank});
            }
            project(latent_.data(), rank, blocks, folded_.data(), kOutputVocabulary, correction_.data(), false);
            for (unsigned lane = 0; lane < blocks; ++lane) {
                const auto row = std::size_t{lane} * depth + j;
                auto* next = picks_.data() + row;
                auto* scores = scores_.data() + row * kOutputVocabulary;
                transform(kOutputVocabulary, ComposeHead{scores, correction_.data() + std::size_t{lane} * kOutputVocabulary,
                                                          bias_.data(), kLogitSoftcap});
                if (sampler)
                    compact_picker_->enqueue(scores, kOutputVocabulary, j, next, input, *sampler, storage.batch,
                                             storage.tokens.data(), storage.probabilities.data(), failure_.data(), stream_);
                else pick(scores, next);
                if (confidence) {
                    transform(kConfidenceChunks, spec::pick_confidence::PickConfidencePartials{
                        scores, kOutputVocabulary, spec::pick_confidence::kChunk, pick_partials_.data()});
                    transform(1U, spec::pick_confidence::PickConfidence{scores, next, pick_partials_.data(),
                        kOutputVocabulary, kConfidenceChunks, pick_confidence_.data() + row});
                }
            }
        }
    }

    void embed_block(unsigned token, float* output, const exec::ResidentDraftVerifyInput* input = nullptr) {
        const auto embed = target_.embed_table();
        if (input) {
            const spec::dflash::row_ops::EmbedBlock row{embed.data(), 0U, 0U, kHiddenWidth, output};
            transform(kHiddenWidth, spec::dflash::row_ops::AtResidentAnchor{row, input});
        } else {
            transform(kHiddenWidth, core::row_transforms::WidenRepeatedBf16Row{
                embed.data() + std::size_t{token} * kHiddenWidth, output, kHiddenWidth});
        }
        transform(max_drafts * kHiddenWidth, core::row_transforms::WidenRepeatedBf16Row{
            weights_.get("mask_embed"), output + kHiddenWidth, kHiddenWidth});
        Ops::rms(output, target_.embed_norm().data(), output,
                                1U, kHiddenWidth, stream_);
    }

    void draft_lane_pass(std::span<const LaneJob> lanes, std::size_t first_lane, bool confidence) {
        tap_lanes_.clear();
        for (const auto& lane : lanes) tap_lanes_.push_back({lane.context, lane.taps});
        device::native::clear(failure_.data(), sizeof(unsigned), stream_);
        Context::refresh_batch(tap_lanes_, target_, target_.max_rows(), failure_.data(), stream_);
        for (std::size_t i = 0; i < lanes.size(); ++i)
            embed_block(lanes[i].anchor, hidden_.data() + i * D::block * kHiddenWidth);
        const auto depth = std::ranges::max(lanes, {}, &LaneJob::count).count;
        const auto blocks = static_cast<unsigned>(lanes.size());
        Ops::rms(hidden_.data(), weights_.get("layers.0.input_layernorm.weight"), normalized_.data(),
                                blocks * D::block, kHiddenWidth, stream_);
        for (unsigned layer = 0; layer < D::layers; ++layer) run_layer(layer, 0U, lanes);
        enqueue_proposals(depth, 0U, confidence, lanes);

        round_replies_.enqueue(first_lane, blocks, depth, picks_.data(),
                               confidence ? pick_confidence_.data() : nullptr, failure_.data(), stream_);
    }

    void enqueue_block_rows(unsigned token, unsigned anchor, const exec::ResidentDraftVerifyInput* input = nullptr) {
        embed_block(token, hidden_.data(), input);
        Ops::rms(hidden_.data(), weights_.get("layers.0.input_layernorm.weight"), normalized_.data(),
                                D::block, kHiddenWidth, stream_);
        for (unsigned layer = 0; layer < D::layers; ++layer) run_layer(layer, anchor, {}, input ? &input->frontier : nullptr);
    }

    void enqueue_block(const spec::BlockRequest& request, bool confidence) {
        const auto taps = target_.committed_taps();
        if (request.anchor_pos == 0U || request.anchor_pos != taps.size() / Taps::width ||
            request.anchor_pos > kMaxContext - D::block || request.ids.size() != D::block || request.prefix != 0U ||
            request.k == 0U || request.k > max_drafts || request.ids.front() >= kVocabulary)
            throw std::invalid_argument("invalid resident DSpark block");
        device::native::clear(failure_.data(), sizeof(unsigned), stream_);
        context_.refresh(taps, target_, target_.max_rows(), failure_.data(), stream_);
        const auto token = request.ids.front();
        const auto position = static_cast<unsigned>(request.anchor_pos);
#if defined(__HIPCC__)
        if constexpr (requires(const Target& target) { target.admits_draft_graph(); target.graph_identity(); }) {
            if (solo_graphs_enabled_ && target_.admits_draft_graph()) {
                // The context refresh above keeps its eager projection widths.
                // The block reads the anchor and frontier from its replay input.
                const SoloGraphKey key{request.k, confidence, target_.graph_identity(), serve::launch_epoch()};
                const exec::ResidentDraftVerifyInput input{.lease = {}, .frontier = position, .anchor = token};
                const exec::GraphRouteScope route(exec::GraphRoute::draft);
                if (solo_graphs_.try_launch(stream_, key, input, request.k,
                        [&](const exec::ResidentDraftVerifyInput* descriptor) {
                            enqueue_block_rows(0U, 0U, descriptor);
                            enqueue_proposals(request.k, 0U, confidence, {}, descriptor);
                        })) return;
            }
        }
#endif
        enqueue_block_rows(token, position);
        enqueue_proposals(request.k, token, confidence);
    }

    void forward(const spec::BlockRequest& request, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) {
        enqueue_block(request, true);
        proposals.resize(request.k);
        confidence.resize(request.k);
        device::native::copy(proposals.data(), picks_.data(), request.k * sizeof(std::uint32_t), device::native::device_to_host, stream_);
        device::native::copy(confidence.data(), pick_confidence_.data(), request.k * sizeof(float), device::native::device_to_host, stream_);
        device::native::copy(&completed_failure_, failure_.data(), sizeof(completed_failure_), device::native::device_to_host, stream_);
        device::native::synchronize(stream_);
        if (completed_failure_ || std::ranges::any_of(proposals, [](unsigned id) { return id >= kOutputVocabulary; }))
            throw std::runtime_error("DSpark rejected non-finite attention or proposal logits");
    }

    Target target_;
    device::native::Stream stream_;
    Weights weights_;
    std::unique_ptr<spec::CompactDraftPicker> compact_picker_;
    Context context_;
    unsigned lane_slots_, batch_lanes_;
    std::vector<LaneJob> round_jobs_;
    std::optional<serve::SpeculativeRoundHostBuffer<RoundDraftTake>> resident_takes_;
    bool resident_inputs_declined_ = false;
    std::vector<typename Context::TapLane> tap_lanes_;
    spec::ResidentBlockReplies round_replies_;
    std::vector<std::unique_ptr<Context>> slot_contexts_;
    // Local layers use a block-anchored context window by default.
    const bool row_window_;
    ForwardBinding forward_binding_;
    spec::ParallelBlockDrafter controller_;
    device::native::Buffer<float> hidden_, normalized_, branch_, query_, attended_, key_, value_, gate_, up_;
    device::native::Buffer<std::uint16_t> zero_;
    device::native::Buffer<unsigned> failure_;
    device::native::Buffer<float> features_, context_affine_, recurrent_affine_, recurrent_, latent_;
    device::native::Buffer<std::uint16_t> context_matrix_, recurrent_matrix_, folded_, bias_;
    device::native::Buffer<float> scores_, correction_;
#if defined(__HIPCC__)
    device::native::Buffer<std::uint8_t> pick_scratch_;
    device::native::Buffer<HipGreedyRowsReply> pick_reply_;
#else
    device::native::Buffer<head_argmax::Pick> pick_scratch_;
#endif
    device::native::Buffer<std::uint32_t> picks_;
    static constexpr unsigned kConfidenceChunks = spec::pick_confidence::chunks(kOutputVocabulary);
    device::native::Buffer<float> pick_partials_{std::size_t{2U} * kConfidenceChunks}, pick_confidence_;
    unsigned completed_failure_{};
    bool failed_{};
#if defined(__HIPCC__)
    struct SoloGraphKey {
        unsigned depth;
        bool confidence;
        std::uint64_t target_identity;
        std::uint64_t launch_epoch;
        bool operator==(const SoloGraphKey&) const = default;
    };
    const bool solo_graphs_enabled_ = serve::resolve_forward_graph_opt_in("STRIX_DSPARK_GRAPH");
    const bool solo_graph_stats_ = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
    serve::DescriptorForwardGraphs<exec::ResidentDraftVerifyInput, SoloGraphKey, max_drafts> solo_graphs_;
#endif
};

}  // namespace strix::spec::dspark
