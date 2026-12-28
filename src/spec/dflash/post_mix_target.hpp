#pragma once
// Resident target adapter for a model whose drafter taps are one H-wide row per tapped layer of a multi-stream
// residual (spec::TargetTapPoint: stream 0 of the post-mix rows, their mean over the streams, or the collapsed input
// row of the next layer's first block; PostMixFacts::point, stream 0 unless the binding declares another) and whose
// embedding and head are checkpoint matrices already resident on the device (row_ops::TableRows: Q8_0, Q5_1, Q4_K,
// Q6_K, BF16, FP16 or FP32 rows). The adapter lends those bytes: no BF16 copy of either table is made (the embedding
// rows and the head read the blocks in place: row_ops::TableEmbedBlock, Q8HeadRows for a Q8_0 head, TableHeadRows for
// the others). A head held in another resident image (spec::dflash::DraftHead, PostMixFacts::head) scores the
// proposal rows instead of the stored head.
//
// The state object owns what the drafter reads and the target does not keep: the committed tap plane
// (BF16 [slot][taps * hidden], flat or ring) and its failure word. A target writes it per computed row and commits it by
// its frontier (the bookkeeping is spec::dflash::PostMixTapLedger, strix/spec/dflash/post_mix_ledger.hpp):
//   capture(layer, rows, element_bytes, position, stream)   the tap row of the layer (the declared point), for every
//                                                            tapped layer;
//                                                            rows ahead of the frontier (a verify window, a prompt
//                                                            block) are stored and wait for their commit
//   commit(position) / commit_through(end)                   the target committed the position / every position below
//                                                            `end`; positions after `end` are dropped
// The drafter reads the plane rows of its sliding context only (PostMixFacts::window rows before the anchor), so the
// plane is windowed: a committed position without all of its taps does not close it, it raises the ledger's base, and
// serves(anchor) holds again once the held rows cover the anchor's window (a tiled prompt block taps its last rows
// only, prefill_tap_rows; a restored prefix taps none). A value that does not store finite closes the plane until the
// next sequence (closed() names the reason). A draft is never produced from taps that are not the committed ones.
// Taps arrive on the target's producer streams and the drafter reads on its own: order_producers() makes the drafter's
// stream wait for each producer's queued taps with an event (no device-wide drain), and healthy() reads the failure
// word into pinned memory only when a tap was stored since its last read.
//
// Shortlist passes (STRIX_DFLASH_SHORTLIST_HEAD, strix/spec/dflash/shortlist_head.hpp) score the candidates into the
// logit plane and mask every other id (score_shortlist): the static ids, the control ids and the hot-rare slots read
// their head rows in place (or through the DraftHead's row window and packed tail), so no BF16 image of the head is
// built and a candidate's logit is the full head's logit for that id.
//
// Model facts (hidden, streams, layer count, vocabulary, the two tables, the plane capacity, the shortlist policy)
// come from the binding; nothing of one model is compiled in. CUDA and HIP.
// Home: shared (src/spec/dflash).
#include "core/gemv_rows.hpp"
#include "spec/dflash/dflash_resident.hpp"
#include "serve/resident_dense_rows.hpp"
#include "strix/spec/dflash/draft_head.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/post_mix_capture.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/block/window_tap.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::spec::dflash {

struct PostMixFacts {
    std::uint32_t hidden = 0U, streams = 0U, target_layers = 0U, vocab = 0U;
    std::vector<std::uint32_t> tap_layers;     // the drafter's capture layers, in plane order
    // Which H-wide row of a tapped layer the plane stores (strix/spec/target_tap.hpp).
    TargetTapPoint point = TargetTapPoint::post_mix_stream0;
    std::uint32_t max_positions = 0U;          // logical position limit
    // Plane rows before an anchor a draft reads (the drafter's sliding context; 0: every row, a strict plane).
    std::uint32_t window = 0U;
    unsigned dense_rows = 16U;                 // rows of one dense launch (the tight-row height)
    // Shortlist head policy of the model (STRIX_DFLASH_SHORTLIST_HEAD). Unset: the lever is refused by name.
    shortlist::Geometry shortlist{};
    shortlist::PressureConfig pressure{};
    // Optional images of the drafter's projection matrices, owned by the binding (nullptr: the BF16 weights).
    PackedProjector* projector = nullptr;
    // Optional head image the proposal rows are scored through, owned by the binding (nullptr: the stored head).
    DraftHead* head = nullptr;
    // Optional width planner policy of the model (strix/spec/dflash/width_planner.hpp); the block and the lane slots
    // are the drafter's own. Unset: the drafter binds no planner.
    std::optional<WidthPlannerConfig> width_planner;
    // Draft-pass graph replay of the resident drafter over this target (PostMixTarget::graph_context_rows /
    // graph_identity). False: every pass is eager (the drafter's graph path declines this target by width).
    // It needs a drafter stream of the binding's own: a state on the default (null) stream declines it by name.
    bool draft_graph = false;
    bool tap_batch = false;
    unsigned tap_ring = 0U;                    // 0: flat, else a power of two covering the live window + write
    [[nodiscard]] unsigned tap_slots() const noexcept { return tap_ring ? tap_ring : max_positions; }
};

class PostMixState {
    using Stream = device_ops::gpu::Stream;

public:
    PostMixState(PostMixFacts facts, Stream stream)
        : facts_(std::move(facts)),
          contract_(TargetTapContract::at(facts_.point, facts_.hidden, facts_.streams, facts_.tap_layers)),
          stream_(stream), plane_(plane_elements(facts_, contract_)), failure_(1U), failure_host_(1U),
          fence_(stream), ledger_(contract_.tap_count(), facts_.max_positions, facts_.tap_ring),
          batch_(facts_.tap_batch ? std::min(facts_.tap_slots(), core::rows::RowIndex32::max_rows(contract_.hidden)) : 1U) {
        if (facts_.tap_layers.size() > 32U) throw std::invalid_argument("post-mix taps: more than 32 tapped layers");
        // block_input reads the layer after the tapped one: that layer must exist.
        if (facts_.point == TargetTapPoint::block_input)
            for (const auto layer : facts_.tap_layers)
                if (layer + 1U >= facts_.target_layers)
                    throw std::invalid_argument("post-mix taps: block_input taps a layer with no next layer");
        // The runtime records a graph only on a stream of the caller's own. Asked for on the default stream, the
        // draft graph is declined here, by name, and every pass stays eager: no recording is tried and refused.
        if (facts_.draft_graph && stream_ == Stream{}) {
            facts_.draft_graph = false;
            std::fprintf(stderr, "strix-dflash-graph/v1 route=draft effective=0 reason=default-stream detail=\"the "
                                 "draft graph was requested, but the binding gave the drafter no stream of its own "
                                 "(PostMixDrafterBinding::stream) and the default stream records no graph; every "
                                 "pass stays eager\"\n");
        }
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
    }
    PostMixState(const PostMixState&) = delete;
    PostMixState& operator=(const PostMixState&) = delete;
    ~PostMixState() = default;

    [[nodiscard]] const PostMixFacts& facts() const noexcept { return facts_; }
    [[nodiscard]] const TargetTapContract& contract() const noexcept { return contract_; }
    [[nodiscard]] Stream stream() const noexcept { return stream_; }
    [[nodiscard]] bool taps(std::uint32_t layer) const noexcept { return contract_.tap_index(layer).has_value(); }
    [[nodiscard]] std::uint64_t committed() const noexcept { return ledger_.committed(); }
    [[nodiscard]] std::uint64_t base() const noexcept { return ledger_.base(); }
    [[nodiscard]] std::uint64_t generation() const noexcept { return ledger_.generation(); }
    void begin_sequence() noexcept { ledger_.begin_sequence(); }
    [[nodiscard]] const std::string& closed() const noexcept { return ledger_.closed(); }
    // The plane is committed exactly to `anchor` and holds the rows a draft anchored there reads.
    [[nodiscard]] bool serves(std::uint64_t anchor) const noexcept { return ledger_.serves(anchor, facts_.window); }
    // Why serves(anchor) is false (empty when it is true).
    [[nodiscard]] std::string unserved(std::uint64_t anchor) const {
        if (!ledger_.closed().empty()) return ledger_.closed();
        if (ledger_.committed() != anchor) return "the committed taps do not reach the anchor";
        return serves(anchor) ? std::string() : std::string("the committed taps do not cover the drafter's context");
    }

    // The tap row of `layer` at `position` from one source row, enqueued on `producer` (the stream that wrote the
    // row). The source is the layer's post-mix row [streams][hidden] for the post-mix points and the next layer's
    // block input row [hidden] for block_input. element_bytes: 2 = BF16 rows (bit copy; the mean widens, sums and
    // encodes), 4 = FP32 rows (RNE).
    void capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position, Stream producer) {
        const auto bytes = std::uint64_t{contract_.hidden} * contract_.source_streams() * element_bytes;
        capture_run({{layer, position, reinterpret_cast<std::uintptr_t>(mixed), bytes, element_bytes, 0U, producer},
                     static_cast<std::size_t>(bytes), 1U});
    }
    void capture_step_row(const PostMixTapRow& row) {
        batch_.push(row, [&](const PostMixTapRun& run) { capture_run(run); });
    }
    void finish_step() {
        batch_.flush([&](const PostMixTapRun& run) { capture_run(run); });
    }
    [[nodiscard]] std::uint64_t tap_launches() const noexcept { return launches_; }
    [[nodiscard]] std::uint64_t tap_rows() const noexcept { return stored_; }
    [[nodiscard]] std::uint64_t pitched_launches() const noexcept { return pitched_; }

private:
    void capture_run(const PostMixTapRun& run) {
        try {
            enqueue_run(run);
        } catch (...) {
            // A failed stream dependency or launch must not publish the pending layer masks.
            ledger_.close("a tap launch failed");
            throw;
        }
    }

    void enqueue_run(const PostMixTapRun& run) {
        const auto& [layer, first, address, bytes, element_bytes, generation, stream] = run.first;
        const auto producer = static_cast<Stream>(stream);
        const auto index = contract_.tap_index(layer);
        if (!index) throw std::invalid_argument("post-mix taps: the layer is not tapped");
        if (!address || (element_bytes != sizeof(std::uint16_t) && element_bytes != sizeof(float)) ||
            bytes / element_bytes != std::uint64_t{contract_.hidden} * contract_.source_streams())
            throw std::invalid_argument("post-mix taps: wrong source row geometry");
        const auto span = ledger_.capture_rows(*index, first, run.count);
        if (span.skip == run.count) return;
        const auto position = first + span.skip;
        const auto count = run.count - span.skip;
        const auto mixed = address + span.skip * run.pitch;
        // Even a flat plane shares the failure word. A late clear on one stream must not erase a
        // nonfinite input observed on another. Only switching writers needs a device-side edge.
        fence_.order_writer(producer, [&](Stream prior) {
            const auto& event = producer_event(prior);
            event.record(prior);
            device_ops::gpu::StreamEvent::depend(producer, event.get());
        });
        fence_.note(producer);
        // A new sequence: a failure of the previous one does not close this one. The clear precedes the copy on the
        // producer stream.
        if (span.restart) device_ops::gpu::clear(failure_.data(), sizeof(unsigned), producer);
        const auto launch = [&](const auto& op) {
            if (const auto* window = WindowTap::current()) {
                if (position < window->first || position >= facts_.max_positions)
                    throw std::invalid_argument("post-mix target tap is outside the window");
                if (!window->replay) device_ops::transform(op.elements,
                    LiveTap<decltype(op.copy)>{op.copy, window->position, position - window->first,
                                               facts_.max_positions}, producer, "post-mix retained tap");
            } else if (!facts_.tap_batch && !facts_.tap_ring) {
                device_ops::transform(op.elements, op.copy, producer, "post-mix target tap");
            } else {
                const target_tap::PitchedTapCopy planned{op.copy, run.pitch / element_bytes, op.elements};
                device_ops::transform(op.elements, planned, producer, "post-mix pitched target tap");
                if (count > 1U && run.pitch != bytes) ++pitched_;
            }
            ++launches_;
            stored_ += count;
        };
        const auto copy = [&](const auto* rows) {
            if (contract_.point == TargetTapPoint::post_mix_stream_mean)
                launch(target_tap::copy_post_mix_stream_mean(contract_, facts_.target_layers, layer, rows, count,
                    plane_.data(), position, facts_.tap_ring, failure_.data()));
            else
                launch(target_tap::copy_post_mix_stream0(contract_, facts_.target_layers, layer, rows, count,
                    plane_.data(), position, facts_.tap_ring, failure_.data()));
        };
        if (element_bytes == sizeof(std::uint16_t)) copy(reinterpret_cast<const std::uint16_t*>(mixed));
        else copy(reinterpret_cast<const float*>(mixed));
    }

public:
    // `position` is committed by the target (the serial route's per-row commit).
    void commit(std::uint64_t position) { (void)commit_through(position + 1U); }
    // Every position below `end` is committed; positions after it are dropped. False: the plane is closed.
    bool commit_through(std::uint64_t end) { return ledger_.commit_through(end, facts_.window); }

    // Stream order of the committed taps before a drafter read: the drafter's stream waits (a device-side event wait)
    // for the work each producer stream queued up to now, so every tap enqueued before this call precedes every later
    // launch on the drafter's stream. No host wait and no device-wide drain: other streams keep running.
    void order_producers() {
        fence_.order([&](Stream producer) {
            const auto& event = producer_event(producer);
            event.record(producer);
            device_ops::gpu::StreamEvent::depend(stream_, event.get());
        });
    }

    // The plane serves no draft once a tap did not store finite. Orders the producers, then reads the failure word
    // into pinned memory on the drafter's stream when a tap was stored since its last read (a word read clean stays
    // clean until the next tap: no readback and no wait). The wait covers the drafter's stream up to the readback.
    // every_call: read the word on every call (the incumbent order, STRIX_DFLASH_TAP_DEVICE_SYNC=1).
    [[nodiscard]] bool healthy(bool every_call = false) {
        if (!ledger_.closed().empty()) return false;
        order_producers();
        if (ledger_.awaiting_store()) return true;  // the word still belongs to the preceding request
        if (!every_call && !fence_.stale()) return true;
        unsigned* const word = failure_host_.span().data();
        device_ops::gpu::copy(word, failure_.data(), sizeof(unsigned), device_ops::gpu::device_to_host, stream_);
        device_ops::gpu::synchronize(stream_);
        fence_.read();
        if (*word != 0U) ledger_.close("a tap value does not store finite");
        return ledger_.closed().empty();
    }

    // Draft-pass graph binding (PostMixTarget). The drafter pads a captured context tail to its block: every dense
    // form this target binds keeps a live row's bits at any call height up to the tight-row limit (on HIP, the BF16
    // tight rows of serve::enqueue_resident_hip_dense with packed = false and a PackedProjector's short-row schedule;
    // on CUDA, the fixed-order short rows of cuda_core::enqueue_bf16_dense_rows), so a padded launch stores the eager
    // launch's bits. 0 (no graph) unless the binding admits the draft graph.
    [[nodiscard]] unsigned graph_context_rows() const noexcept {
        if (facts_.tap_ring && contract_.tap_width() > UINT32_MAX / core::gemv_rows::max_rows) return 0U;
        return facts_.draft_graph ? core::gemv_rows::max_rows : 0U;
    }
    // Every device address a captured pass reads through this target: the lent tables, the head image, the projector
    // images and the plane. Fixed for the state's lifetime, so a recorded graph never outlives them.
    [[nodiscard]] std::uint64_t graph_identity() const noexcept {
        std::uint64_t hash = 14695981039346656037ULL;
        const auto mix = [&](std::uint64_t word) {
            for (unsigned byte = 0U; byte < 8U; ++byte) {
                hash ^= (word >> (byte * 8U)) & 0xffU;
                hash *= 1099511628211ULL;
            }
        };
        mix(reinterpret_cast<std::uintptr_t>(embed_.bytes));
        mix(reinterpret_cast<std::uintptr_t>(head_.bytes));
        mix(static_cast<std::uint64_t>(embed_.format) << 32U | static_cast<std::uint64_t>(head_.format));
        mix(reinterpret_cast<std::uintptr_t>(facts_.head));
        mix(reinterpret_cast<std::uintptr_t>(facts_.projector));
        mix(reinterpret_cast<std::uintptr_t>(plane_.data()));
        mix(std::uint64_t{facts_.vocab} << 32U | facts_.hidden);
        mix(facts_.dense_rows);
        if (facts_.tap_ring) mix(facts_.tap_ring);
        return hash == 0U ? 1U : hash;
    }

    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        const auto rows = std::min<std::uint64_t>(ledger_.committed(), facts_.tap_slots());
        return {plane_.data(), static_cast<std::size_t>(rows) * contract_.tap_width()};
    }

    // The target's own tables, lent in place. The stored head may be absent when the binding holds a head image
    // (PostMixFacts::head), which must then have the target's shape.
    void bind_tables(row_ops::TableRows embed, row_ops::TableRows head) {
        if (!embed.valid() || embed.width != facts_.hidden || embed.rows < facts_.vocab)
            throw std::invalid_argument("post-mix target: the embedding is not a [vocab][hidden] table");
        if (facts_.head != nullptr) {
            if (facts_.head->rows() != facts_.vocab || facts_.head->width() != facts_.hidden ||
                facts_.head->max_rows() == 0U)
                throw std::invalid_argument("post-mix target: the head image is not [vocab][hidden]");
        } else if (!head.valid() || head.width != facts_.hidden || head.rows != facts_.vocab) {
            throw std::invalid_argument("post-mix target: the head is not a [vocab][hidden] table");
        }
        embed_ = embed;
        head_ = head;
        bound_ = true;
    }
    [[nodiscard]] bool tables_bound() const noexcept { return bound_; }
    [[nodiscard]] row_ops::TableRows embed() const noexcept { return embed_; }
    [[nodiscard]] row_ops::TableRows head() const noexcept { return head_; }

    // Raw head logits [count][vocab] of `count` hidden rows.
    void score(const float* rows, unsigned count, float* logits) {
        score_slice(rows, count, 0U, facts_.vocab, logits);
    }
    void score_slice(const float* rows, unsigned count, unsigned begin, unsigned size, float* logits) {
        if (!size || begin >= facts_.vocab || size > facts_.vocab - begin)
            throw std::invalid_argument("invalid draft head slice");
        if (auto* image = facts_.head) {
            for (unsigned first = 0U; first < count;) {
                const auto take = std::min(count - first, image->max_rows());
                image->score(rows + std::size_t{first} * facts_.hidden, take, begin, size,
                             logits + std::size_t{first} * size, stream_);
                first += take;
            }
            return;
        }
        auto part = head_;
        part.bytes += row_ops::TableRows::row_bytes(part.format, part.width) * begin;
        part.rows = size;
        // One pass over the table per launch of up to Q8HeadRows::kRows hidden rows (a block's proposals: one launch).
        row_ops::q8_head_launches(count, [&](unsigned first, unsigned take) {
            const float* hidden = rows + std::size_t{first} * part.width;
            float* out = logits + std::size_t{first} * part.rows;
            if (part.format == row_ops::TableFormat::q8_0)
                device_ops::transform(part.rows, row_ops::Q8HeadRows{part.q8(), hidden, out, take}, stream_,
                                      "post-mix target Q8_0 head rows");
            else
                device_ops::transform(part.rows, row_ops::TableHeadRows{part, hidden, out, take}, stream_,
                                      "post-mix target head rows");
        });
    }

    // Shortlist plane (the drafter that binds the shortlist head calls these). bind: the slot -> id map of the tail
    // candidates, every slot empty. False: the geometry is unset or the head image keeps no tail.
    [[nodiscard]] bool shortlist_bind() {
        auto geometry = facts_.shortlist;
        geometry.vocab = facts_.vocab;
        if (!geometry.valid()) return false;
        if (tail_ids_) return true;
        if (facts_.head != nullptr && !facts_.head->reserve_tail(geometry.tail_rows(), stream_)) return false;
        const auto rows = std::size_t{geometry.tail_rows()};
        tail_ids_ = std::make_unique<device_ops::gpu::Buffer<std::uint32_t>>(rows);
        tail_updates_ = std::make_unique<device_ops::gpu::Buffer<shortlist::TailUpdate>>(rows);
        const std::vector<std::uint32_t> empty(rows, shortlist::kNoToken);
        device_ops::gpu::copy(tail_ids_->data(), empty.data(), empty.size() * sizeof(std::uint32_t),
                              device_ops::gpu::host_to_device, stream_);
        device_ops::gpu::synchronize(stream_);  // the list is pageable host memory
        return true;
    }
    // Tail rows to rewrite (distinct rows): the candidate id of each, and its head row in the head image's tail.
    void shortlist_update(std::span<const shortlist::TailUpdate> rows) {
        if (!tail_ids_) throw std::logic_error("post-mix target: the shortlist plane is not bound");
        if (rows.empty()) return;
        device_ops::gpu::copy(tail_updates_->data(), rows.data(), rows.size_bytes(), device_ops::gpu::host_to_device,
                              stream_);
        device_ops::transform(rows.size(),
            row_ops::StoreShortlistTailIds<shortlist::TailUpdate>{tail_updates_->data(), tail_ids_->data()}, stream_,
            "post-mix target shortlist ids");
        if (auto* image = facts_.head)
            for (const auto& row : rows)
                if (row.token != shortlist::kNoToken) image->set_tail_row(row.row, row.token, stream_);
        // The update list is pageable host memory: drain before it is reused. New rare ids are infrequent.
        device_ops::gpu::synchronize(stream_);
    }
    // Head logits of the shortlist candidates of `count` hidden rows into the plane [count][vocab]; every other id
    // holds row_ops::shortlist_masked_logit().
    void score_shortlist(const float* rows, unsigned count, float* logits) {
        if (!tail_ids_) throw std::logic_error("post-mix target: the shortlist plane is not bound");
        const auto& geometry = facts_.shortlist;
        const row_ops::ShortlistIds ids{geometry.static_rows, geometry.tail_rows(), facts_.vocab, tail_ids_->data()};
        device_ops::transform(std::size_t{count} * (ids.vocab - ids.static_rows),
                              row_ops::MaskShortlistTail{logits, ids.static_rows, ids.vocab}, stream_,
                              "post-mix target shortlist mask");
        if (auto* image = facts_.head) {
            reserve_shortlist_scores(std::min(count, image->max_rows()), ids);
            for (unsigned first = 0U; first < count;) {
                const auto take = std::min(count - first, image->max_rows());
                const float* hidden = rows + std::size_t{first} * facts_.hidden;
                float* out = logits + std::size_t{first} * ids.vocab;
                image->score_shortlist(hidden, take, ids.static_rows, static_scores_->data(), tail_scores_->data(), stream_);
                device_ops::transform(std::size_t{take} * ids.static_rows,
                    row_ops::ScatterShortlistStatic{static_scores_->data(), out, ids.static_rows, ids.vocab}, stream_,
                    "post-mix target shortlist static scores");
                device_ops::transform(std::size_t{take} * ids.tail_rows,
                    row_ops::ScatterShortlistTail{tail_scores_->data(), out, ids}, stream_,
                    "post-mix target shortlist tail scores");
                first += take;
            }
            return;
        }
        row_ops::q8_head_launches(count, [&](unsigned first, unsigned take) {
            const float* hidden = rows + std::size_t{first} * head_.width;
            float* out = logits + std::size_t{first} * head_.rows;
            if (head_.format == row_ops::TableFormat::q8_0)
                device_ops::transform(ids.candidates(),
                    row_ops::Q8ShortlistHeadRows{row_ops::Q8HeadRows{head_.q8(), hidden, out, take}, ids}, stream_,
                    "post-mix target Q8_0 shortlist head rows");
            else
                device_ops::transform(ids.candidates(),
                    row_ops::TableShortlistHeadRows{row_ops::TableHeadRows{head_, hidden, out, take}, ids}, stream_,
                    "post-mix target shortlist head rows");
        });
    }

    [[nodiscard]] serve::DeviceSideStream& side_stream() noexcept { return side_; }

    template<class Copy>
    struct LiveTap {
        Copy task;
        const std::uint64_t* position;
        std::uint64_t offset, capacity;
        __device__ void operator()(std::size_t i) const {
            task.at(i, *position + offset, capacity);
        }
    };

private:
    // One reusable event per producer stream (the producers are the target's long-lived streams).
    [[nodiscard]] const device_ops::gpu::StreamEvent& producer_event(Stream producer) {
        for (const auto& entry : producer_events_)
            if (entry.first == producer) return *entry.second;
        auto event = std::make_unique<device_ops::gpu::StreamEvent>(false);
        const auto& ref = *event;
        producer_events_.emplace_back(producer, std::move(event));
        return ref;
    }
    [[nodiscard]] static std::size_t plane_elements(const PostMixFacts& facts, const TargetTapContract& contract) {
        contract.validate(facts.target_layers);
        if (facts.vocab == 0U || facts.max_positions == 0U || facts.dense_rows == 0U)
            throw std::invalid_argument("post-mix target: unset vocabulary, plane capacity or dense rows");
        if (facts.tap_ring && (facts.window == 0U || facts.window >= facts.tap_ring ||
            !attn::cache_rows::is_pow2(facts.tap_ring) || facts.tap_ring > facts.max_positions))
            throw std::invalid_argument("post-mix target: invalid bounded tap geometry");
        if (facts.tap_slots() > SIZE_MAX / contract.bytes_per_token())
            throw std::invalid_argument("post-mix target: tap allocation overflows");
        return std::size_t{facts.tap_slots()} * contract.tap_width();
    }
    // Compact score buffers of a head image's shortlist pass. Growth waits for the stream: a queued launch may
    // still read the old buffers.
    void reserve_shortlist_scores(unsigned rows, const row_ops::ShortlistIds& ids) {
        if (rows <= score_rows_) return;
        device_ops::gpu::synchronize(stream_);
        static_scores_ = std::make_unique<device_ops::gpu::Buffer<float>>(std::size_t{rows} * ids.static_rows);
        tail_scores_ = std::make_unique<device_ops::gpu::Buffer<float>>(std::size_t{rows} * ids.tail_rows);
        score_rows_ = rows;
    }
    PostMixFacts facts_;
    TargetTapContract contract_;
    Stream stream_;
    device_ops::gpu::Buffer<std::uint16_t> plane_;
    device_ops::gpu::Buffer<unsigned> failure_;
    resident_block_detail::PinnedRows<unsigned> failure_host_;  // the failure word's readback
    PostMixProducerFence<Stream> fence_;
    std::vector<std::pair<Stream, std::unique_ptr<device_ops::gpu::StreamEvent>>> producer_events_;
    std::unique_ptr<device_ops::gpu::Buffer<std::uint32_t>> tail_ids_;       // shortlist: tail slot -> id
    std::unique_ptr<device_ops::gpu::Buffer<shortlist::TailUpdate>> tail_updates_;
    std::unique_ptr<device_ops::gpu::Buffer<float>> static_scores_, tail_scores_;  // a head image's compact scores
    unsigned score_rows_ = 0U;
    row_ops::TableRows embed_{}, head_{};
    bool bound_ = false;
    serve::DeviceSideStream side_;
    PostMixTapLedger ledger_;
    PostMixTapBatch batch_;
    std::uint64_t launches_ = 0U, stored_ = 0U, pitched_ = 0U;
};

// The handle the resident drafter owns (the Target adapter concept of dflash_resident.hpp).
class PostMixTarget {
public:
    explicit PostMixTarget(std::shared_ptr<PostMixState> state) : state_(std::move(state)) {
        if (!state_ || !state_->tables_bound()) throw std::invalid_argument("post-mix target: the tables are not bound");
    }

    [[nodiscard]] device_ops::gpu::Stream stream() const { return state_->stream(); }
    [[nodiscard]] unsigned max_rows() const { return state_->facts().dense_rows; }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections,
               device_ops::gpu::Stream stream) {
#if defined(__HIPCC__)
        const serve::ResidentDensePolicy policy{};
        for (unsigned first = 0U; first < rows;) {  // tight-row slices; each writes the same row image
            const auto take = std::min(rows - first, max_rows());
            slice_.assign(projections.begin(), projections.end());
            for (std::size_t i = 0U; i < slice_.size(); ++i)
                slice_[i].output = projections[i].output + std::size_t{first} * projections[i].outputs;
            device_ops::check(serve::enqueue_resident_hip_dense(policy, input + std::size_t{first} * width, width, take,
                                                                slice_, max_outputs(projections), stream),
                              "post-mix target dense rows");
            first += take;
        }
#else
        for (unsigned first = 0U; first < rows;) {  // tight-row slices; each writes the same row image
            const auto take = std::min(rows - first, max_rows());
            const float* const in = input + std::size_t{first} * width;
            slice_.assign(projections.begin(), projections.end());
            for (std::size_t i = 0U; i < slice_.size(); ++i)
                slice_[i].output = projections[i].output + std::size_t{first} * projections[i].outputs;
            device_ops::check(core::for_each_bf16_projection_group<cuda_core::kMaxBf16RowProjections>(
                slice_, cudaSuccess, [&](std::span<const core::Bf16RowProjection> group) -> cudaError_t {
                    const cuda_core::Bf16DenseRowGroup dense_group{in, width, group};
                    if (cuda_core::detail::valid_bf16_dense_row_group(dense_group, take, true)) {
                        return cuda_core::enqueue_bf16_dense_rows(in, width, take, group, stream,
                                                                  cuda_core::DenseArith::mma3, nullptr);
                    }
                    for (const auto& p : group) {
                        const cuda_core::DenseWeight weight{p.weights, cuda_core::WeightFormat::bf16, p.outputs, width};
                        if (const auto status = cuda_core::dense_rows(weight, in, p.output, take, nullptr, stream,
                                                                      cuda_core::DenseArith::fp32);
                            status != cudaSuccess)
                            return status;
                        if (p.round_bf16) {
                            if (const auto status = core::pointwise::elements(
                                    std::size_t{take} * p.outputs, core::row_transforms::Bf16Round{p.output}, stream);
                                status != cudaSuccess)
                                return status;
                        }
                    }
                    return cudaSuccess;
                }), "post-mix target dense rows");
            first += take;
        }
#endif
    }
    [[nodiscard]] serve::DeviceSideStream& side_stream() const noexcept { return state_->side_stream(); }
    [[nodiscard]] row_ops::TableRows embed_rows() const { return state_->embed(); }
    [[nodiscard]] const std::uint16_t* embed_table() const { return nullptr; }  // unused: embed_rows() is the table
    [[nodiscard]] const std::uint16_t* embed_norm() const { return nullptr; }
    [[nodiscard]] static float embed_eps() { return 0.0F; }
    void head(const float* rows, unsigned count, float* logits) { state_->score(rows, count, logits); }
    void head_slice(const float* rows, unsigned count, unsigned begin, unsigned size, float* logits) {
        state_->score_slice(rows, count, begin, size, logits);
    }
    [[nodiscard]] unsigned vocab_out() const { return state_->facts().vocab; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const { return state_->committed_taps(); }
    [[nodiscard]] unsigned tap_ring() const noexcept { return state_->facts().tap_ring; }
    [[nodiscard]] bool serves_taps(std::uint64_t position) const noexcept { return state_->serves(position); }
    [[nodiscard]] TargetTapContract tap_contract() const { return state_->contract(); }

    [[nodiscard]] shortlist::Geometry shortlist_geometry() const {
        auto geometry = state_->facts().shortlist;
        geometry.vocab = vocab_out();
        return geometry;
    }
    [[nodiscard]] shortlist::PressureConfig shortlist_pressure() const { return state_->facts().pressure; }
    // The shortlist plane of the resident drafter (dflash_resident.hpp, bind_shortlist_head).
    [[nodiscard]] bool shortlist_plane_bind() const { return state_->shortlist_bind(); }
    void shortlist_plane_update(std::span<const shortlist::TailUpdate> rows) const { state_->shortlist_update(rows); }
    void head_shortlist(const float* rows, unsigned count, float* logits) const {
        state_->score_shortlist(rows, count, logits);
    }
    // The model's width planner policy (nullopt: the drafter binds no planner).
    [[nodiscard]] std::optional<WidthPlannerConfig> width_planner_policy() const {
        return state_->facts().width_planner;
    }
    [[nodiscard]] PackedProjector* draft_projector() const noexcept { return state_->facts().projector; }
    // Draft-pass graph binding of the resident drafter (dflash_resident.hpp try_graph, GraphRoute::draft): the padded
    // context width (0: every pass eager) and the identity of the bindings a captured pass reads.
    [[nodiscard]] unsigned graph_context_rows() const noexcept { return state_->graph_context_rows(); }
    [[nodiscard]] std::uint64_t graph_identity() const noexcept { return state_->graph_identity(); }

private:
#if defined(__HIPCC__)
    [[nodiscard]] static unsigned max_outputs(std::span<const core::Bf16RowProjection> projections) {
        unsigned outputs = 1U;
        for (const auto& projection : projections) outputs = std::max(outputs, projection.outputs);
        return outputs;
    }
#endif

    std::shared_ptr<PostMixState> state_;
    std::vector<core::Bf16RowProjection> slice_;
};

}  // namespace strix::spec::dflash
