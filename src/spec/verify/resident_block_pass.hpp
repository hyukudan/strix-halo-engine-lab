#pragma once

#include "core/resident_greedy.hpp"
#include "serve/speculative_graph.hpp"
#include "strix/device/runtime.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/spec/selector/drafting.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#if defined(__HIPCC__)
#include "strix/hip_token_sampling_device.hpp"
#else
#include "strix/cuda/token_sampling_device.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace strix::spec {

namespace resident_block_detail {

namespace gpu = device::native;
#if defined(__HIPCC__)
using Sampler = HipTokenSamplerDevice;
inline constexpr auto prepare_verify = hip_prepare_resident_verify;
inline constexpr auto decide_greedy = hip_decide_resident_greedy;
#else
using Sampler = CudaTokenSamplerDevice;
inline constexpr auto prepare_verify = cuda_prepare_resident_verify;
inline constexpr auto decide_greedy = cuda_decide_resident_greedy;
#endif

template <class T>
struct Pinned {
    Pinned() {
        void* address{};
#if defined(__HIPCC__)
        gpu::check(hipHostMalloc(&address, sizeof(T)), "allocate resident pass staging");
#else
        gpu::check(cudaMallocHost(&address, sizeof(T)), "allocate resident pass staging");
#endif
        data = std::construct_at(static_cast<T*>(address));
    }
    ~Pinned() {
#if defined(__HIPCC__)
        (void)hipHostFree(data);
#else
        (void)cudaFreeHost(data);
#endif
    }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    T* data;
};

// Only the CUDA binding opts in to captured host transfers.
[[nodiscard]] inline bool graph_io_requested() {
#if defined(__HIPCC__)
    return false;
#else
    return envcfg::flag("STRIX_RESIDENT_PASS_GRAPH_IO", false, EnvFlagMatch::exact);
#endif
}

class CompletionEvent {
public:
    CompletionEvent() {
#if defined(__HIPCC__)
        gpu::check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), "create resident pass completion");
#else
        gpu::check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync),
                   "create resident pass completion");
#endif
    }
    ~CompletionEvent() {
#if defined(__HIPCC__)
        (void)hipEventDestroy(event_);
#else
        (void)cudaEventDestroy(event_);
#endif
    }
    CompletionEvent(const CompletionEvent&) = delete;
    CompletionEvent& operator=(const CompletionEvent&) = delete;

    void wait(gpu::Stream stream) {
#if defined(__HIPCC__)
        gpu::check(hipEventRecord(event_, stream), "record resident pass completion");
        gpu::check(hipEventSynchronize(event_), "wait for resident pass completion");
#else
        gpu::check(cudaEventRecord(event_, stream), "record resident pass completion");
        gpu::check(cudaEventSynchronize(event_), "wait for resident pass completion");
#endif
    }

private:
#if defined(__HIPCC__)
    hipEvent_t event_{};
#else
    cudaEvent_t event_{};
#endif
};

struct CheckVerifyFlags {
    const unsigned* flags;
    std::size_t count;
    exec::ResidentDraftVerifyOutput* reply;
    __device__ void operator()(std::size_t) const {
        for (std::size_t i = 0U; i < count; ++i) {
            if (flags[i] == 0U) continue;
            *reply = {};
            return;
        }
    }
};

// A stopped or rejected round can still have a captured successor already
// submitted. Put those throwaway writes after the entire current window.
struct BoundPreviewInput {
    SpeculativeFrontier* next;
    unsigned width;

    __device__ void operator()(std::size_t) const {
        if (next->active) return;
        auto& verify = next->verify;
        verify.frontier += width;
        verify.tap_frontier = verify.frontier;
        verify.remaining = width;
    }
};

struct HistoryStream {
    float* destination;
    const float* checkpoint;
    const float* tape;
    unsigned rows, width;
};

struct RebuildHistory {
    const HistoryStream* streams;
    const exec::ResidentDraftVerifyOutput* reply;
    std::size_t stride;
    unsigned width;

    __device__ void operator()(std::size_t index) const {
        const auto keep = reply->keep;
        if (keep == 0U || keep >= width) return;
        const auto& stream = streams[index / stride];
        const auto i = index % stride;
        const auto n = std::size_t{stream.rows} * stream.width;
        if (i >= n) return;
        stream.destination[i] = session::resident_history_value(stream.checkpoint, stream.tape, n, stream.width, keep, i);
    }
};

}  // namespace resident_block_detail

// One workspace and ordered stream own every address captured here. The
// caller stages state before submission and observes the compact reply before
// reusing the input or publishing its frontier.
class ResidentBlockPass {
    using HistoryStream = resident_block_detail::HistoryStream;
    using Sampler = resident_block_detail::Sampler;
public:
    struct Input {
        exec::ResidentDraftVerifyInput verify;
        exec::DraftGraphInput context;
    };

    using Output = exec::ResidentDraftVerifyOutput;

    struct LookaheadInput {
        ResidentBlockProposals proposals;
        bool warm;
    };

    ResidentBlockPass(device::native::Stream stream, unsigned vocabulary, std::size_t stride, unsigned width,
                      bool sampled, bool graph)
        : stream_(stream), stride_(stride), vocabulary_(vocabulary), graph_enabled_(graph),
          graph_io_(graph && resident_block_detail::graph_io_requested()),
          scores_(stride * width), greedy_(sampled ? nullptr : std::make_unique<core::ResidentGreedy>(width, vocabulary)),
          sampler_(sampled ? std::make_unique<Sampler>(vocabulary, width) : nullptr),
          sampled_batch_(sampled ? 1U : 0U),
          choice_ids_(sampled ? std::size_t{width - 1U} * resident_draft_max_support : 0U),
          choice_probabilities_(choice_ids_.span().size()) {}

    ~ResidentBlockPass() {
        discard_preview_reply();
        if (lookahead_ && lookahead_->copy) lookahead_->copy->drain();
        if (tail_pending_) {
            try { device::native::synchronize(stream_); } catch (...) {}
        }
    }

    [[nodiscard]] bool enable_lookahead() {
        if (!graph_enabled_ || lookahead_unavailable_ || !serve::forward_graphs_enabled() ||
            !serve::speculative_graph_lookahead_enabled()) return false;
        if (!lookahead_) {
            try {
                auto candidate = std::make_unique<Lookahead>();
                candidate->ready.reserve();
                if (serve::decode_advance_enabled()) {
                    try {
                        candidate->copy = std::make_unique<serve::SpeculativeReplyCopy>();
                    } catch (const std::exception&) {
                        // The original in-stream reply remains usable.
                    }
                }
                lookahead_ = std::move(candidate);
            } catch (const std::exception&) {
                lookahead_unavailable_ = true;
                return false;
            }
        }
        return true;
    }

    void set_lookahead_active(bool active) noexcept { reply_ahead_ = active; }
    [[nodiscard]] bool captures_io() const noexcept { return graph_io_ || reply_ahead_; }
    [[nodiscard]] bool preview_pending() const noexcept { return preview_ && preview_->pending; }

    [[nodiscard]] const Output& consume_preview() {
        if (!preview_pending()) throw std::logic_error("resident verify preview has no reply");
        preview_->copy.wait();
        preview_->pending = false;
        tail_pending_ = false;
        return *preview_->host.data;
    }

    void discard_preview_reply() noexcept {
        if (preview_pending()) {
            preview_->copy.drain();
            preview_->pending = false;
        }
    }
    [[nodiscard]] exec::StepBlock* target_step() const { return &metadata_.data()->step; }
    [[nodiscard]] std::span<float> logits() const { return scores_.span(); }
    [[nodiscard]] core::ResidentGreedy* greedy_head() const noexcept { return greedy_.get(); }
    void use_forward_picks(bool enabled) noexcept { forward_picks_ = enabled; }
    [[nodiscard]] bool uses_forward_picks() const noexcept { return forward_picks_; }

    template <class State>
    void bind_history(const State& state, std::span<const float> checkpoint) {
        if (history_) return;  // this pass is bound to one physical slot
        state.visit_resident_history(checkpoint, [&](float* dst, const float* base, const float* tape,
                                                       unsigned rows, unsigned width) {
            host_history_.push_back({dst, base, tape, rows, width});
            history_stride_ = std::max(history_stride_, std::size_t{rows} * width);
        });
        history_ = std::make_unique<device::native::Buffer<HistoryStream>>(host_history_.size());
        device::native::copy(history_->data(), host_history_.data(), history_->span().size_bytes(),
                             device::native::host_to_device, stream_);
    }

    template <class Propose, class Forward>
    void submit(const Input& input, unsigned width, unsigned draft_block, const void* drafter, std::uint64_t binding,
                const TokenSampler* sampler, std::span<const unsigned> flags, Propose&& propose, Forward&& forward,
                const LookaheadInput* lookahead = nullptr, bool preview_admitted = false) {
        if (width < 2U || width > exec::kResidentDraftVerifyRows || width > scores_.span().size() / stride_ || !history_ ||
            ((sampler != nullptr) != (sampler_ != nullptr)))
            throw std::invalid_argument("invalid resident block pass binding");
        discard_preview_reply();
        const ResidentBlockProposalStorage storage{choice_ids_.span(), choice_probabilities_.span(), sampled_batch_.data()};
        const auto decide = [&](const exec::ResidentDraftVerifyInput* verify, const ResidentBlockProposals& proposal,
                                Output* result) {
            resident_block_detail::prepare_verify({
                .input = verify, .greedy_proposals = sampler ? nullptr : proposal.ids,
                .sampled_proposals = proposal.batch, .draft_failure = proposal.failure,
                .metadata = metadata_.data(), .width = width, .draft_block = draft_block,
                .greedy_count = width - 1U,
            }, stream_);
            forward();
            if (sampler) {
                sampler_->enqueue_resident(sampler->policy(), sampler->options().acceptance,
                    {verify, metadata_.data(), proposal.batch, scores_.data(), stride_, width, result}, stream_);
            } else {
                if (!forward_picks_) enqueue_greedy(width);
#if defined(__HIPCC__)
                greedy_->export_device_tokens(width, greedy_indices_.data(), stream_);
#endif
                resident_block_detail::decide_greedy(verify, metadata_.data(), greedy_tokens(), result, stream_);
            }
            device::native::check(core::pointwise::resident_elements(1U,
                resident_block_detail::CheckVerifyFlags{flags.data(), flags.size(), result}, stream_),
                "check resident target flags");
            if (history_stride_ != 0U)
                device::native::check(core::pointwise::resident_elements(history_stride_ * host_history_.size(),
                    resident_block_detail::RebuildHistory{history_->data(), result, history_stride_, width},
                    stream_), "rebuild resident verify history");
        };
        if (lookahead) {
            const LookaheadBinding ahead_key{drafter, binding, draft_block, flags.data(), flags.size(), forward_picks_,
                sampler ? sampler->policy() : TokenSamplingPolicy{},
                sampler ? sampler->options().acceptance : SampledAcceptance::coupled,
                sampler ? sampler->options().argmax_draft_below : 0.0F};
            auto& chain = *lookahead_;
            auto& slot = chain.graphs[width - 1U];
            const bool warm = lookahead->warm && slot.matches(ahead_key);
            auto* next = chain.frontier.data();
            auto proposal = lookahead->proposals;
            proposal.batch = storage.batch;
            auto* next_graph = preview_admitted && !sampler && chain.copy
                ? prepare_preview(width, ahead_key, [&] { decide(&next->verify, proposal, preview_->device.data()); })
                : nullptr;
            if (!warm) {
                if (tail_pending_) device::native::synchronize(stream_);
                slot.bind(ahead_key);
                *chain.seed.data = {input.verify, input.context, true};
                device::native::copy(next, chain.seed.data, sizeof(*next), device::native::host_to_device, stream_);
                propose(&next->verify, &next->context, storage);
            }
            auto work = [&] {
                decide(&next->verify, proposal, output_.data());
                serve::advance_speculative_frontier({&next->verify, &next->context, output_.data(), next,
                                                     width, draft_block}, stream_);
                if (!chain.copy) copy_reply(stream_, output_.data());
                chain.ready.record(stream_, slot.graph.capturing());
                propose(&next->verify, &next->context, storage);
            };
            tail_pending_ = true;
            const exec::GraphRouteScope route(exec::GraphRoute::resident_lookahead);
            if (!slot.graph.try_launch_resident(stream_, width, work)) {
                work();
                ++eager_passes_;
                eager_rows_ += width;
            }
            if (chain.copy)
                chain.copy->submit(chain.ready, [&](auto stream) { copy_reply(stream, output_.data()); });
            if (next_graph) {
                device::native::check(core::pointwise::elements(1U,
                    resident_block_detail::BoundPreviewInput{next, width}, stream_), "bound speculative replay input");
                preview_->pending = true;
                next_graph->launch(stream_);
                preview_->ready.record(stream_, false);
                preview_->copy.submit(preview_->ready, [&](auto transfer) {
                    device::native::copy(preview_->host.data, preview_->device.data(), sizeof(Output),
                                         device::native::device_to_host, transfer);
                });
            }
            chain.reused_drafts += static_cast<std::uint64_t>(warm);
            return;
        }

        const auto work = [&](const Input* device_input) {
            decide(&device_input->verify, propose(&device_input->verify, &device_input->context, storage), output_.data());
            if (graph_io_) copy_reply(stream_, output_.data());
        };
        if (graph_enabled_) {
            const GraphBinding key{drafter, binding, width, draft_block, flags.data(), flags.size(), forward_picks_,
                sampler ? sampler->policy() : TokenSamplingPolicy{},
                sampler ? sampler->options().acceptance : SampledAcceptance::coupled,
                sampler ? sampler->options().argmax_draft_below : 0.0F};
            const exec::GraphRouteScope route(exec::GraphRoute::resident_verify);
            if (graphs_.try_launch(stream_, key, input, width, work)) return;
        }
        *eager_staging_.data = input;
        device::native::copy(eager_input_.data(), eager_staging_.data, sizeof(input),
                             device::native::host_to_device, stream_);
        work(eager_input_.data());
        ++eager_passes_;
        eager_rows_ += width;
    }

    void enqueue_reply() {
        if (!reply_ahead_ && !graph_io_) copy_reply(stream_, output_.data());
    }
    void wait() {
        if (reply_ahead_) {
            if (lookahead_->copy) lookahead_->copy->wait();
            else lookahead_->ready.wait();
        } else {
            completion_.wait(stream_);
            tail_pending_ = false;
        }
    }
    [[nodiscard]] const Output& reply() const { return *reply_.data; }
    [[nodiscard]] std::uint64_t eager_passes() const { return eager_passes_; }
    [[nodiscard]] std::uint64_t eager_rows() const { return eager_rows_; }
    [[nodiscard]] std::uint64_t graph_launches() const { return graph_submissions().launches; }
    [[nodiscard]] exec::StepGraphSubmissions graph_submissions() const {
        auto total = graphs_.submissions();
        if (lookahead_) {
            const auto ahead = graph_submissions(lookahead_->graphs);
            total.launches += ahead.launches;
            total.rows += ahead.rows;
            total.nodes += ahead.nodes;
        }
        return total;
    }
    [[nodiscard]] unsigned graph_captures() const {
        return graphs_.instantiations() + (lookahead_ ? graph_captures(lookahead_->graphs) : 0U);
    }
    [[nodiscard]] std::uint64_t lookahead_launches() const {
        return lookahead_ ? graph_submissions(lookahead_->graphs).launches : 0U;
    }
    [[nodiscard]] std::uint64_t lookahead_reused_drafts() const { return lookahead_ ? lookahead_->reused_drafts : 0U; }

private:
    void copy_reply(device::native::Stream stream, const Output* source) {
        device::native::copy(reply_.data, source, sizeof(Output), device::native::device_to_host, stream);
    }

    void enqueue_greedy(unsigned width) {
        const auto rows = scores_.span().first(std::size_t{width - 1U} * stride_ + vocabulary_);
#if defined(__HIPCC__)
        greedy_->enqueue_rows(rows, width, stride_, stream_);
#else
        greedy_->enqueue_rows(rows, width, stride_, stream_, false);
#endif
    }
    [[nodiscard]] const std::uint32_t* greedy_tokens() const {
#if defined(__HIPCC__)
        return greedy_indices_.data();
#else
        return greedy_->step_program_device_token();
#endif
    }

    struct GraphBinding {
        const void* drafter;
        std::uint64_t binding;
        unsigned width;
        unsigned draft_block;
        const unsigned* flags;
        std::size_t flag_count;
        bool forward_picks;
        TokenSamplingPolicy policy;
        SampledAcceptance mode;
        float argmax;

        bool operator==(const GraphBinding& other) const {
            return drafter == other.drafter && binding == other.binding &&
                width == other.width && draft_block == other.draft_block &&
                flags == other.flags && flag_count == other.flag_count && forward_picks == other.forward_picks &&
                same_token_transform(policy, other.policy) && mode == other.mode && argmax == other.argmax;
        }
    };

    // The lookahead chain replays a resident round without a descriptor upload: its own slots.
    struct LookaheadBinding {
        const void* drafter;
        std::uint64_t identity;
        unsigned draft_block;
        const unsigned* flags;
        std::size_t flag_count;
        bool forward_picks;
        TokenSamplingPolicy policy;
        SampledAcceptance mode;
        float argmax;

        bool operator==(const LookaheadBinding& other) const {
            return drafter == other.drafter && identity == other.identity && draft_block == other.draft_block &&
                   flags == other.flags && flag_count == other.flag_count && forward_picks == other.forward_picks && same_token_transform(policy, other.policy) &&
                   mode == other.mode && argmax == other.argmax;
        }
    };

    struct GraphSlot {
        device::native::BasicStepGraph<Input> graph;
        std::optional<LookaheadBinding> key;

        [[nodiscard]] bool matches(const LookaheadBinding& binding) const { return key && *key == binding; }
        void bind(const LookaheadBinding& binding) {
            if (matches(binding)) return;
            graph.reset();
            key = binding;
        }
    };
    using GraphSlots = std::array<GraphSlot, exec::kResidentDraftVerifyRows>;

    static exec::StepGraphSubmissions graph_submissions(const GraphSlots& slots) {
        exec::StepGraphSubmissions total{};
        for (const auto& slot : slots) {
            const auto& work = slot.graph.submissions();
            total.launches += work.launches;
            total.rows += work.rows;
            total.nodes += work.nodes;
        }
        return total;
    }
    static unsigned graph_captures(const GraphSlots& slots) {
        unsigned captures = 0U;
        for (const auto& slot : slots) captures += slot.graph.instantiations();
        return captures;
    }

    struct Lookahead {
        device::native::Buffer<SpeculativeFrontier> frontier{1U};
        resident_block_detail::Pinned<SpeculativeFrontier> seed;
        serve::SpeculativeReplyFence ready;
        std::unique_ptr<serve::SpeculativeReplyCopy> copy;
        GraphSlots graphs;
        std::uint64_t reused_drafts = 0U;
    };

    struct Preview {
        struct Slot {
            serve::ForwardGraph graph;
            std::optional<LookaheadBinding> binding;
        };

        Preview() { ready.reserve(); }
        device::native::Buffer<Output> device{1U};
        resident_block_detail::Pinned<Output> host;
        serve::SpeculativeReplyFence ready;
        serve::SpeculativeReplyCopy copy;
        std::array<Slot, exec::kResidentDraftVerifyRows> graphs;
        bool pending = false;
    };

    template <class Work>
    serve::ForwardGraph* prepare_preview(unsigned width, const LookaheadBinding& binding, Work work) {
        if (preview_unavailable_) return nullptr;
        if (!preview_) {
            try {
                preview_ = std::make_unique<Preview>();
            } catch (const std::exception&) {
                preview_unavailable_ = true;
                return nullptr;
            }
        }
        auto& slot = preview_->graphs[width - 1U];
        if (slot.binding != binding) {
            slot.binding = binding;
            bool capturing = false;
            const exec::GraphRouteScope route(exec::GraphRoute::resident_preview);
            if (!slot.graph.record(stream_, capturing, work)) {
#if defined(__HIPCC__)
                (void)hipGetLastError();
#else
                (void)cudaGetLastError();
#endif
                return nullptr;
            }
        }
        return slot.graph.installed() ? &slot.graph : nullptr;
    }

    device::native::Stream stream_;
    std::size_t stride_;
    unsigned vocabulary_;
    bool graph_enabled_;
    bool graph_io_;
    device::native::Buffer<float> scores_;
    std::unique_ptr<core::ResidentGreedy> greedy_;
    std::unique_ptr<Sampler> sampler_;
#if defined(__HIPCC__)
    device::native::Buffer<std::uint32_t> greedy_indices_{exec::kResidentDraftVerifyRows};
#endif
    device::native::Buffer<ResidentTokenDraftBatch> sampled_batch_;
    device::native::Buffer<std::uint32_t> choice_ids_;
    device::native::Buffer<double> choice_probabilities_;
    device::native::Buffer<session::ResidentVerifyMetadata> metadata_{1U};
    device::native::Buffer<Output> output_{1U};
    device::native::Buffer<Input> eager_input_{1U};
    resident_block_detail::Pinned<Input> eager_staging_;
    resident_block_detail::Pinned<Output> reply_;
    resident_block_detail::CompletionEvent completion_;
    std::unique_ptr<device::native::Buffer<HistoryStream>> history_;
    std::vector<HistoryStream> host_history_;
    std::size_t history_stride_ = 0U;
    serve::DescriptorForwardGraphs<Input, GraphBinding, exec::kResidentDraftVerifyRows> graphs_;
    std::unique_ptr<Lookahead> lookahead_;
    std::unique_ptr<Preview> preview_;
    bool preview_unavailable_ = false;
    bool lookahead_unavailable_ = false;
    bool forward_picks_ = false;
    bool reply_ahead_ = false;
    bool tail_pending_ = false;
    std::uint64_t eager_passes_ = 0U;
    std::uint64_t eager_rows_ = 0U;
};

// A slot owner binds the target's state and one drafter. Geometry and
// request leases select the pass before any GPU work is submitted.
class ResidentBlockOwner {
public:
    void discard_lookahead() noexcept {
        prefetched_ = {};
        for (auto& pass : passes_)
            if (pass) pass->discard_preview_reply();
    }

    template <class Target, class Draft>
    [[nodiscard]] exec::ResidentDraftVerifyOutput step(Target& target, Draft& draft,
        unsigned anchor, unsigned first, unsigned room, std::span<const unsigned> stops, TokenSampler* sampler,
        bool served_block = false) {
        using Clock = std::chrono::steady_clock;
        const auto context = target.resident_draft_context();
        const auto block = draft.resident_block();
        const auto capacity = std::bit_floor(std::min({block, target.max_verify_rows(), exec::kResidentDraftVerifyRows}));
        auto width = std::bit_floor(std::min(capacity, room));
        constexpr bool supports_preview = requires(Target& target_binding) {
            target_binding.admits_resident_preview(first, width);
            target_binding.resident_preview_pending();
            target_binding.mark_resident_preview();
            target_binding.adopt_resident_preview(first, width);
            target_binding.discard_resident_preview();
        };
        const auto previous = std::exchange(prefetched_, Prefetched{});
        if (stops.size() > exec::kStepMaxStops || first >= context || block > context - first ||
            !target.admits_resident_draft_width(first, width)) {
            if constexpr (supports_preview) target.discard_resident_preview();
            discard_lookahead();
            return {};
        }
        const auto lease = target.resident_draft_lease(++pass_id_);
        RoundDepth* prices = nullptr;
        bool probe = false;
        if constexpr (requires {
                          target.decode_committed_row(anchor, std::span<float>{});
                          target.admits_resident_width_pricing(first, width);
                      }) {
            // Probing new widths can discard the next draft produced by the
            // current width's resident graph. Keep the incumbent width in auto.
            if (served_block && !sampler && served_block_adaptive_width_enabled(false) &&
                target.admits_resident_width_pricing(first, width)) {
                if (lease.generation != depth_generation_) {
                    depth_prices_ = {};
                    depth_generation_ = lease.generation;
                }
                auto& band = depth_prices_[context_bin(first)];
                static constexpr std::array<std::uint32_t, 3> depths{1U, 3U, 7U};
                if (!band) band.emplace(depths);
                prices = &*band;
                const auto choice = prices->choose(true, 1.0, width - 1U);
                width = choice.depth + 1U;
                probe = choice.probe;
            }
        }
        static const bool trace = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_TRACE", false, EnvFlagMatch::exact);
        const auto started = prices || trace ? Clock::now() : Clock::time_point{};
        const auto observe = [&](const Output& reply, bool steady) {
            if (!prices && !trace) return;
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            // Terminal truncation and graph creation don't estimate steady decode rate.
            const bool priced = steady && reply.keep != 0U && !reply.stop && reply.keep < room;
            if (prices && priced) prices->observe(width - 1U, static_cast<double>(reply.keep - 1U), ms);
            if (trace)
                std::fprintf(stderr, "strix-resident-verify-width/v1 context=%u rows=%u proposed=%u accepted=%u "
                    "emitted=%u probe=%u steady=%u cycle_ms=%.4f\n", first, width, reply.proposed, reply.accepted,
                    reply.keep, probe ? 1U : 0U, priced ? 1U : 0U, ms);
        };
        if constexpr (requires { target.decode_committed_row(anchor, std::span<float>{}); }) {
            if (width == 1U) {
                if constexpr (supports_preview) target.discard_resident_preview();
                discard_lookahead();
                Output reply{.lease = lease, .frontier = first + 1U, .keep = 1U,
                    .status = exec::ResidentDraftVerifyStatus::committed};
                reply.ids[0] = target.decode_committed_row(anchor, {});
                reply.stop = std::ranges::find(stops, reply.ids[0]) != stops.end();
                // A switch away from lookahead may still wait for its speculative tail.
                observe(reply, previous.drafter == nullptr);
                return reply;
            }
        }
        const auto mode = sampler ? 1U : 0U;
        auto& pass = passes_[mode];
        if (!pass)
            pass.emplace(target.resident_draft_stream(), target.scored_vocab(), Target::kLogitPitch, capacity,
                         sampler != nullptr, exec::resident_draft_graph_requested());
        last_pass_ = &*pass;
        const auto captures = prices || trace ? pass->graph_captures() : 0U;
        exec::ResidentDraftVerifyInput input{
            .lease = lease,
            .rng_key = sampler ? speculation_rng_detail::identity_key(sampler->rng_identity()) : 0U,
            .frontier = first, .anchor = anchor, .context = context, .remaining = room,
            .tap_frontier = draft.projected_tap_frontier(), .window = draft.resident_context_window(),
            .stop_count = static_cast<unsigned>(stops.size()),
        };
        std::ranges::copy(stops, input.stops.ids);
        constexpr bool can_lookahead = requires(Draft& d) {
            d.resident_proposal_view();
            d.supports_captured_context();
            d.publish_resident_lookahead(0U, 0U);
        };
        std::optional<ResidentBlockPass::LookaheadInput> ahead;
        if constexpr (can_lookahead) {
            if (draft.supports_captured_context() && pass->enable_lookahead()) {
                const bool warm = previous.drafter == &draft && previous.pass == &*pass &&
                    matches_speculative_frontier(previous.frontier, input, width);
                ahead.emplace(ResidentBlockPass::LookaheadInput{draft.resident_proposal_view(), warm});
            }
        }
        bool use_preview = false;
        bool submit_preview = false;
        if constexpr (supports_preview) {
            use_preview = ahead && ahead->warm && !sampler &&
                target.resident_preview_pending() && pass->preview_pending();
            if (!use_preview) {
                target.discard_resident_preview();
                for (auto& previous_pass : passes_)
                    if (previous_pass) previous_pass->discard_preview_reply();
                // The served block already replays the target and the next draft in one graph.
                submit_preview = !served_block && ahead && !sampler && target.admits_resident_preview(first, width);
            }
        }
        pass->set_lookahead_active(ahead.has_value());
        session::ResidentVerifyTransaction transaction(input);
        exec::DraftGraphInput taps{};
        const auto verify = [&]() -> const exec::ResidentDraftVerifyOutput& {
            if constexpr (supports_preview) {
                if (use_preview) {
                    transaction.submit();
                    const auto& reply = pass->consume_preview();
                    if (!transaction.observe(reply)) throw std::runtime_error("invalid advanced resident verify reply");
                    target.adopt_resident_preview(first, width);
                    return reply;
                }
            }
            taps = ahead && ahead->warm ? previous.frontier.context
                                      : draft.stage_resident_context(input, width - 1U, sampler, pass->captures_io());
            const auto submit = [&](const auto& forward) {
                pass->submit({input, taps}, width, block, &draft, target.resident_draft_identity(), sampler,
                    target.resident_verify_flags(),
                    [&](const exec::ResidentDraftVerifyInput* verify_input, const exec::DraftGraphInput* draft_context,
                        ResidentBlockProposalStorage storage) {
                        return draft.enqueue_block_proposals(verify_input, draft_context, width - 1U, sampler, storage);
                    }, forward, ahead ? &*ahead : nullptr, submit_preview);
                if constexpr (supports_preview) {
                    if (pass->preview_pending()) target.mark_resident_preview();
                }
            };
            target.stage_resident_draft(*pass, submit, first, width, transaction, served_block);
            if (!ahead || !ahead->warm) draft.publish_resident_context(taps);
            return pass->reply();
        };
        const auto commit = [&](const exec::ResidentDraftVerifyOutput& reply) {
            const auto& committed = transaction.commit(reply.keep, reply.stop,
                [&](unsigned keep) { target.publish_resident_draft(keep); });
            if constexpr (can_lookahead) {
                if (ahead && !use_preview) {
                    const auto next = next_speculative_frontier(input, taps, reply, width, block);
                    if (next.active) {
                        draft.publish_resident_lookahead(first, next.verify.frontier);
                        prefetched_ = {next, &draft, &*pass};
                    }
                }
            }
            if (sampler) count_decisions(*sampler, committed);
            auto& counters = committed_[mode];
            counters.proposed += committed.proposed;
            counters.accepted += committed.accepted;
            counters.emitted += committed.keep;
            counters.screened += static_cast<unsigned long long>(pass->uses_forward_picks());
            return committed;
        };
        const auto retire = [&] { target.retire_resident_draft(); };
        const auto reply = resident_runtime_enabled() ? settle_resident_draft(verify, commit, retire)
            : resident_draft_transaction([&] { return commit(verify()); }, retire);
        if (prices || trace) observe(reply, captures == pass->graph_captures());
        return reply;
    }

    void report(const char* source) const {
        if (!last_pass_) return;
        std::fprintf(stderr, "strix-resident-draft/v1 source=%s captures=%u graph_launches=%llu eager_passes=%llu\n",
            source, last_pass_->graph_captures(), static_cast<unsigned long long>(last_pass_->graph_launches()),
            static_cast<unsigned long long>(last_pass_->eager_passes()));
        for (unsigned mode = 0U; mode < passes_.size(); ++mode) {
            if (!passes_[mode]) continue;
            const auto& pass = *passes_[mode];
            const auto graph = pass.graph_submissions();
            const auto& counters = committed_[mode];
            std::fprintf(stderr, "strix-resident-pass-stats/v1 source=%s captures=%u graph_launches=%llu eager_passes=%llu "
                "mode=%s graph_io=%d graph_nodes=%llu graph_rows=%llu eager_rows=%llu "
                "proposed=%llu accepted=%llu emitted=%llu lookahead_launches=%llu lookahead_reused_drafts=%llu "
                "screened_passes=%llu\n",
                source, pass.graph_captures(), static_cast<unsigned long long>(graph.launches),
                static_cast<unsigned long long>(pass.eager_passes()), mode == 0U ? "greedy" : "sampled", pass.captures_io(),
                static_cast<unsigned long long>(graph.nodes), static_cast<unsigned long long>(graph.rows),
                static_cast<unsigned long long>(pass.eager_rows()), counters.proposed, counters.accepted, counters.emitted,
                static_cast<unsigned long long>(pass.lookahead_launches()),
                static_cast<unsigned long long>(pass.lookahead_reused_drafts()), counters.screened);
        }
    }

private:
    using Output = exec::ResidentDraftVerifyOutput;

    static void count_decisions(TokenSampler& sampler, const exec::ResidentDraftVerifyOutput& reply) {
        for (unsigned row = 0U; row < reply.proposed; ++row) sampler.count_draft();
        const auto first = std::uint64_t{reply.frontier} - reply.keep + 1U;
        const bool trace = sampler.rng_digest().has_value();
        for (unsigned row = 0U; row < reply.keep; ++row) {
            const bool drafted = row < reply.proposed;
            if (trace) (void)sampler.uniforms(first + row, drafted);
            sampler.count({.token = reply.ids[row], .drafted = drafted, .accepted = row < reply.accepted});
        }
    }

    struct Counters {
        unsigned long long proposed{}, accepted{}, emitted{}, screened{};
    };
    struct Prefetched {
        SpeculativeFrontier frontier{};
        const void* drafter = nullptr;
        const ResidentBlockPass* pass = nullptr;
    };
    std::array<std::optional<ResidentBlockPass>, 2> passes_;
    std::array<Counters, 2> committed_{};
    const ResidentBlockPass* last_pass_ = nullptr;
    Prefetched prefetched_;
    std::uint64_t pass_id_ = 0U;
    std::uint64_t depth_generation_ = 0U;
    std::array<std::optional<RoundDepth>, context_bins> depth_prices_;
};

}  // namespace strix::spec
