#pragma once

#include "core/residual_image_pool.hpp"
#include "exec/hip_decode_small_ops.hpp"

#include "inkling2_mini_calibration.hpp"
#include "inkling2_mini_dspark_taps.hpp"
#include "inkling2_mini_messages.hpp"
#include "inkling2_mini_state.hpp"
#include "strix/lowprec/contract.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#include "strix/serve/step_stage_clock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::inkling2 {

using MiniConstRows = std::span<const float>;
using MiniMutableRows = std::span<float>;

using MiniResidentChunk = session::KvAppendChunk;
using MiniResidentSessionState = session::KvStore::RowAppendState<MiniSessionStatePlan>;
using MiniResidentVisitState = MiniResidentSessionState::VisitRows;
using MiniResidentAppendGroup = MiniResidentSessionState::AppendGroup;

struct MiniResidentAttentionGroup {
    MiniResidentChunk chunk;
    MiniResidentVisitState state;
    // For a staged paged visit, state.kv holds the slab plane bases.
    const lowprec::KvQRowSelection* kv_pages = nullptr;
    unsigned paged_first_row{};
    // Prompt rows of a kept prompt window inside a verify pass (session AppendGroup::prompt_window).
    bool prompt_window = false;
};

enum class MiniConvolutionStream : unsigned { key, value, attention, moe };

struct MiniResidentForwardWorkspace {
    std::span<float> activations;
    std::span<float> convolution_checkpoint;
    std::span<std::uint16_t> kv_checkpoint;
    std::span<std::uint16_t> draft_taps{};
    bool bounded_taps = false;
    void* tap_owner = nullptr;
    std::span<std::uint16_t> (*resolve_taps)(void*, const MiniResidentSessionState*) = nullptr;
};

inline constexpr unsigned kMiniResidentImages = 16;

inline constexpr std::size_t mini_resident_activation_elements(unsigned rows) {
    constexpr auto per_row = std::size_t{kMiniResidentImages} * kHiddenWidth;
    if (rows == 0 || rows > kMaxContext || per_row > std::numeric_limits<std::size_t>::max() / sizeof(float) / rows) {
        throw std::invalid_argument("invalid Mini resident activation workspace geometry");
    }
    return rows * per_row;
}

// The transient rows a visit cut carries (pair prefill seam, strix/pair/layer_pipeline.hpp): what the walk holds just
// before visit `visit` and reads at or after it. Arena image indices (ChunkForward carves them in this order): 0 hidden,
// 1 core entry, 2..5 residual blocks, 6..7 previous-pass message bank. The counters are the walk's at that point.
struct MiniSeamLayout {
    unsigned block_count = 0, entry_blocks = 0, count = 0;
    std::array<unsigned, 8> images{};
    [[nodiscard]] constexpr std::size_t row_bytes() const { return std::size_t{count} * kHiddenWidth * sizeof(float); }
};
inline constexpr unsigned kMiniSeamEntryImage = 1, kMiniSeamFirstBlockImage = 2, kMiniSeamFirstBankImage = 6;
constexpr MiniSeamLayout mini_seam_layout(unsigned visit) {
    if (visit == 0U || visit >= kLogicalVisits) throw std::out_of_range("Mini seam: a cut lies strictly inside the walk");
    constexpr auto order = MiniLayers::schedule();
    unsigned count = 0, entry = 0;
    bool bank = false;
    for (unsigned at = 0; at < visit; ++at) {
        const auto v = order[at];
        if (v.physical_layer == kCoreFirst) {
            if (v.pass == 0U) entry = count;
            else { bank = true; count = entry; }
        }
        if (starts_residual_block(v)) ++count;
    }
    const auto here = order[visit];
    const bool pass_start = here.physical_layer == kCoreFirst && here.pass != 0U;   // captures a new bank itself
    const bool restores_later = visit > kCoreFirst && visit <= kCoreFirst + (kCorePasses - 1U) * MiniLayers::core_width;
    MiniSeamLayout out;
    out.block_count = count;
    out.entry_blocks = entry;
    out.images[out.count++] = 0U;
    if (restores_later) out.images[out.count++] = kMiniSeamEntryImage;
    for (unsigned b = 0; b < count; ++b) out.images[out.count++] = kMiniSeamFirstBlockImage + b;
    if (bank && !pass_start && visit < MiniLayers::core_end_visit) {
        out.images[out.count++] = kMiniSeamFirstBankImage;
        out.images[out.count++] = kMiniSeamFirstBankImage + 1U;
    }
    return out;
}
static_assert(mini_seam_layout(24).count == 6U && mini_seam_layout(24).block_count == 2U);

inline constexpr std::size_t mini_resident_max_kv_checkpoint_elements() {
    return MiniSessionStatePlan(kMaxContext, 1U).kv_checkpoint_elements();
}

// Short checkpoint names used by the backend of layer_input(). On a repeated
// pass, gate the FP32 residual with the message before applying this norm.
inline constexpr std::string_view mini_input_norm_suffix(LayerVisit visit, MessagePath path) {
    if (path == MessagePath::moe) return "mlp_norm.weight";
    if (!is_full_attention(visit.physical_layer)) return "attn_norm.weight";
    switch (path) {
        case MessagePath::query: return "q_input_norm.weight";
        case MessagePath::key: return "k_input_norm.weight";
        case MessagePath::value: return "v_input_norm.weight";
        case MessagePath::moe: break;
    }
    throw std::invalid_argument("invalid Mini input path");
}

inline constexpr std::string_view mini_controller_path(MessagePath path) {
    switch (path) {
        case MessagePath::query: return "attn";
        case MessagePath::key: return "k";
        case MessagePath::value: return "v";
        case MessagePath::moe: return "mlp";
    }
    throw std::invalid_argument("invalid Mini controller path");
}

// One device chunk, including decode (rows=1). All callbacks enqueue on the
// same stream, throw on admission/enqueue failure, and retain no host span
// descriptors or names. Arithmetic lives in backend kernels. finish() waits for prior
// work and reports device errors. The returned hidden rows are usable only on
// success. Input/output, persistent state and scratch allocations are disjoint.
template <class Backend>
class MiniResidentForward {
public:
    MiniResidentForward(Backend& backend, MiniResidentSessionState& session, MiniResidentForwardWorkspace workspace)
        : backend_(backend), session_(&session), workspace_(workspace) {}
    MiniResidentForward(Backend& backend, MiniResidentForwardWorkspace workspace)
        : backend_(backend), workspace_(workspace) {}

    // Dense slots beyond the target frontier are private to append/verify.
    // A partial verify commit replays the kept positions into the same slots.
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        if (workspace_.draft_taps.empty()) return {};
        if (!session_) throw std::logic_error("Mini resident tap frontier needs a session");
        if (session_->poisoned()) throw std::logic_error("invalid Mini resident tap frontier");
        const auto elements = MiniDSparkTapPlan::elements(session_->committed());
        if (workspace_.bounded_taps && elements > workspace_.draft_taps.size()) return {};
        return workspace_.draft_taps.first(elements);
    }

    // Inputs are already embed-normalized and BF16-rounded, widened to FP32.
    // An optional finalizer may enqueue a head projection before the state
    // commits. It receives the enqueue-ordered final hidden rows. The optional
    // validator consumes the completed reply after finish() and before commit.
    template <class Finalize = std::nullptr_t, class Validate = std::nullptr_t,
              class Prepare = std::nullptr_t, class AfterSubmit = std::nullptr_t, class Submit = std::nullptr_t>
    void append(MiniResidentChunk chunk, MiniConstRows embeddings, MiniMutableRows output,
                Finalize finalize = nullptr, Validate validate = nullptr,
                Prepare prepare = nullptr, AfterSubmit after_submit = nullptr, bool stage = false, Submit submit = nullptr) {
        if (!session_) throw std::logic_error("Mini contiguous append needs a session");
        session_->require_append(chunk);
        const auto activation_elements = mini_resident_activation_elements(chunk.rows);
        const auto image_elements = activation_elements / kMiniResidentImages;
        if (embeddings.size() != image_elements || output.size() != image_elements ||
            workspace_.activations.size() < activation_elements) {
            throw std::invalid_argument("incomplete Mini resident forward workspace or output");
        }
        const auto plane = workspace_.draft_taps;
        auto taps = plane;
        if (!taps.empty()) {
            const auto offset = MiniDSparkTapPlan::elements(chunk.first_position);
            const auto length = MiniDSparkTapPlan::elements(chunk.rows);
            if (workspace_.bounded_taps) {
                taps = offset >= taps.size() ? std::span<std::uint16_t>{}
                                            : taps.subspan(offset, std::min(length, taps.size() - offset));
            } else {
                if (offset > taps.size() || length > taps.size() - offset)
                    throw std::invalid_argument("incomplete Mini resident tap workspace");
                taps = taps.subspan(offset, length);
            }
        }
        auto& runtime = append_runtime(backend_);
        session_->append(runtime, chunk, workspace_.convolution_checkpoint, workspace_.kv_checkpoint, [&] {
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) prepare();
            const auto work = [&] {
                // A captured chunk with a device position binds the whole tap plane.
                bool positioned = false;
                if constexpr (requires { runtime.capture_position(); }) positioned = runtime.capture_position() != nullptr;
                else if constexpr (requires { runtime.capture_descriptor(); })
                    positioned = runtime.capture_descriptor() != nullptr;
                ChunkForward<false> forward(*this, chunk, image_elements, positioned ? plane : taps);
                forward.run(embeddings, output, visit_first_, visit_last_);
            };
            if constexpr (std::is_same_v<Submit, std::nullptr_t>) work();
            else submit(work);
            if constexpr (!std::is_same_v<Finalize, std::nullptr_t>) finalize(chunk, MiniConstRows(output));
        }, [&] {
            if constexpr (!std::is_same_v<Validate, std::nullptr_t>) validate();
        }, after_submit, stage);
    }

    // Packed independent lanes reuse the exact same model stage walk and
    // row-wise projections. Only the stateful operator bindings split by lane.
    template <bool IndependentHead = false, class Start, class Finalize, class Validate, class Submit = std::nullptr_t>
    void append_batch(std::span<const MiniResidentAppendGroup> groups, unsigned rows,
                      MiniConstRows embeddings, MiniMutableRows output, Start start,
                      Finalize finalize, Validate validate, Submit submit = nullptr) {
        const auto activation_elements = mini_resident_activation_elements(rows);
        const auto image_elements = activation_elements / kMiniResidentImages;
        if (embeddings.size() != image_elements || output.size() != image_elements ||
            workspace_.activations.size() < activation_elements)
            throw std::invalid_argument("incomplete Mini resident batch workspace or output");
        unsigned remaining = rows;
        for (const auto& group : groups) {
            if (group.chunk.rows > remaining) throw std::invalid_argument("invalid Mini batch rows");
            remaining -= group.chunk.rows;
        }
        if (remaining) throw std::invalid_argument("incomplete Mini batch rows");
        [[maybe_unused]] bool head_due = false;
        MiniResidentSessionState::append_batch(groups, [&] {
            if constexpr (IndependentHead) {
                if (std::exchange(head_due, false)) {
                    append_runtime(backend_).finish_after([&] { finalize(MiniConstRows(output)); });
                    return;
                }
            }
            append_runtime(backend_).finish();
        }, [&] {
            const auto work = [&] { run_batch(groups, rows, embeddings, output, start); };
            if constexpr (std::is_same_v<Submit, std::nullptr_t>) work();
            else submit(work);
            if constexpr (IndependentHead) head_due = true;
            else finalize(MiniConstRows(output));
        }, validate);
    }

    // The device work of one packed multi-lane forward, without the session transaction (the caller owns
    // it). With the backend in cohort lane mode (a width-class program capture), `groups` may repeat lane
    // 0 as padding: lane-stateful stages then read every lane from the device step block, not from groups.
    template <class Start>
    void run_batch(std::span<const MiniResidentAppendGroup> groups, unsigned rows, MiniConstRows embeddings,
                   MiniMutableRows output, Start start) {
        const auto activation_elements = mini_resident_activation_elements(rows);
        const auto image_elements = activation_elements / kMiniResidentImages;
        if (groups.empty() || embeddings.size() != image_elements || output.size() != image_elements ||
            workspace_.activations.size() < activation_elements)
            throw std::invalid_argument("incomplete Mini resident batch workspace or output");
        start();
        ChunkForward<true> forward(*this, {0U, rows}, image_elements, {}, groups);
        forward.run(embeddings, output);
    }

private:
    [[nodiscard]] static auto& append_runtime(Backend& backend) {
        if constexpr (requires { backend.programs(); }) return backend.programs();
        else return backend;
    }

    template <bool Batched>
    class ChunkForward {
    public:
        ChunkForward(MiniResidentForward& owner, MiniResidentChunk chunk, std::size_t elements,
                     std::span<std::uint16_t> taps, std::span<const MiniResidentAppendGroup> groups = {})
            : backend_(owner.backend_), session_(owner.session_), chunk_(chunk), taps_(taps), groups_(groups),
              workspace_(owner.workspace_) {
            if constexpr (Batched) visit_groups_.reserve(groups.size());
            auto arena = owner.workspace_.activations;
            const auto take = [&] {
                const auto image = arena.first(elements);
                arena = arena.subspan(elements);
                return image;
            };
            hidden_ = take();
            entry_hidden_ = take();
            for (auto& block : block_storage_) block = take();
            for (auto& message : message_bank_) message = take();
            for (auto& read : readout_) read = take();
            for (auto& input : attention_input_) input = take();
            operator_output_ = take();
            residual_ = take();
            pool_images_[0] = hidden_;
            pool_images_[1] = entry_hidden_;
            for (std::size_t b = 0; b < block_storage_.size(); ++b) pool_images_[2U + b] = block_storage_[b];
        }

        // Visits [first, last) (default: the whole walk). first > 0: the seam images of mini_seam_layout(first) are
        // already in the arena (the pair seam loads them there); last < visits: the walk stops with its transient
        // rows in the arena for the seam and no head rows are produced.
        void run(MiniConstRows embeddings, MiniMutableRows output, unsigned first = 0U,
                 unsigned last = kLogicalVisits) {
            struct ClearPagedAttention {
                Backend& backend;
                ~ClearPagedAttention() {
                    if constexpr (requires { backend.clear_paged_attention(); }) backend.clear_paged_attention();
                }
            } clear_paged_attention{backend_};
            if constexpr (Batched) {
                if constexpr (requires { backend_.prepare_paged_attention(groups_); })
                    backend_.prepare_paged_attention(groups_);
            } else if constexpr (requires { backend_.prepare_paged_attention(*session_, chunk_); }) {
                backend_.prepare_paged_attention(*session_, chunk_);
            }
            // Copy fold (core/residual_image_pool.hpp): whole walks only; a pipeline seam keeps the fixed arena layout of
            // mini_seam_layout.
            fold_ = core::copy_fold_enabled() && first == 0U && last == kLogicalVisits;
            if (fold_) {
                block_images_.fill(Pool::none);
                hidden_image_ = pool_.hold(0U);
            }
            family(serve::StepFamily::other);
            if (first == 0U) {
                backend_.copy(embeddings, hidden_);
            } else {
                const auto seam = mini_seam_layout(first);
                block_count_ = seam.block_count;
                entry_blocks_ = seam.entry_blocks;
                for (unsigned b = 0; b < block_count_; ++b) blocks_[b] = block_storage_[b];
            }
            MiniLayers::run(*this, first, last);
            if (last != kLogicalVisits) return;
            family(serve::StepFamily::head);  // final read, norm and the caller's LM head up to the next stamp
            bool output_ready = false;
            if constexpr (requires { backend_.try_output_read_norm(blocks(), hidden_, readout_[0], output); })
                output_ready = backend_.try_output_read_norm(blocks(), hidden_, readout_[0], output);
            if (!output_ready) {
                residual_read(hidden_, "attn_res.output_query", 1);
                backend_.norm(MiniConstRows(readout_[0]), "norm.weight", output);
            }
            capture_draft_tap(kLogicalVisits, output);
            capture_calibration(MiniCalibrationInput::head, 0U, MiniConstRows(output));
        }

        void save_core_entry() {
            entry_blocks_ = block_count_;
            if (fold_) {
                // The loop entry visit starts a residual block (static_assert below): hidden is only read until its
                // block hand-over, so the entry pins the hidden image instead of copying it.
                entry_image_ = pool_.hold(hidden_image_);
                entry_hidden_ = pool_images_[entry_image_];
                return;
            }
            backend_.copy(MiniConstRows(hidden_), entry_hidden_);
        }

        void capture_previous_pass(unsigned) {
            if (block_count_ != entry_blocks_ + 2U) throw std::logic_error("incomplete Mini previous-pass bank");
            // The incoming layer-12 residual is the newest committed block of
            // this pass. The layer-6 boundary is the shared prelude input.
            backend_.capture_message_bank(std::array<MiniConstRows, 2>{blocks_[block_count_ - 1U], hidden_}, message_bank_);
        }

        void restore_core_entry() {
            if (fold_) {
                for (unsigned b = entry_blocks_; b < block_count_; ++b)
                    pool_.release(std::exchange(block_images_[b], Pool::none));
                pool_.release(hidden_image_);
                hidden_image_ = pool_.hold(entry_image_);
                hidden_ = pool_images_[hidden_image_];
                block_count_ = entry_blocks_;
                return;
            }
            backend_.copy(MiniConstRows(entry_hidden_), hidden_);
            // Those prefix block images were never overwritten by the pass.
            block_count_ = entry_blocks_;
        }

        // Binding of the shared step-budget clock (STRIX_SERVE_STEP_BUDGET; a null load when off).
        void stage(serve::StepStage at) {
            if constexpr (requires { backend_.stream(); }) {
                serve::step_stage(at, backend_.stream());
                using F = serve::StepFamily;
                const F family = at == serve::StepStage::controller ? F::controller
                               : at == serve::StepStage::attention ? F::attn_prologue
                               : at == serve::StepStage::convolution ? F::conv_residual
                               : at == serve::StepStage::moe ? F::moe_route : F::other;
                serve::step_family(family, backend_.stream());
            }
        }
        // Binding of the family timer (STRIX_STEP_FAMILY_TIMER; a static load when off).
        void family(serve::StepFamily at) {
            if constexpr (requires { backend_.stream(); }) serve::step_family(at, backend_.stream());
        }

        void run_layer(LayerVisit visit) {
            stage(serve::StepStage::controller);
            capture_draft_tap(visit.logical_layer, hidden_);
            const auto physical = visit.physical_layer;
            const bool full = is_full_attention(physical);
            const std::array<MiniConstRows, 2> bank{message_bank_[0], message_bank_[1]};
            const auto previous = visit.pass == 0U ? std::span<const MiniConstRows>{} : std::span<const MiniConstRows>(bank);
            if constexpr (Batched) {
                visit_groups_.clear();
                for (const auto& group : groups_) {
                    auto state = group.state->visit(visit);
                    unsigned row = 0U;
                    if constexpr (requires { backend_.bind_paged_attention(visit, *group.state, 0U, state.kv); })
                        row = backend_.bind_paged_attention(visit, *group.state, visit_groups_.size(), state.kv);
                    visit_groups_.push_back({group.chunk, state, nullptr, row, group.prompt_window});
                }
            } else {
                visit_state_ = session_->visit(visit);
                if constexpr (requires { backend_.bind_paged_attention(visit, *session_, 0U, visit_state_.kv); })
                    backend_.bind_paged_attention(visit, *session_, 0U, visit_state_.kv);
            }

            const bool separate = full || visit.pass != 0U;
            bool input_ready = false;
            if (physical != 0U) {
                const auto site = "attn_res.attn_queries." + std::to_string(physical - 1U);
                const auto queries = full ? 3U : 1U;
                input_ready = try_layer_read_norm(hidden_, site, queries, visit, MessagePath::query);
                if (!input_ready) residual_read(hidden_, site, queries);
            }
            if (!input_ready && full && visit.pass == 0U) {
                // The three pass-0 norms of a full-attention visit as one launch where the backend admits it.
                const MiniConstRows q_raw = physical == 0U ? hidden_ : readout_[0];
                const std::array<MiniConstRows, 3> raw{q_raw, readout_[1], readout_[2]};
                const std::array<MiniMutableRows, 3> normalized{attention_input_[0], attention_input_[1],
                                                                attention_input_[2]};
                if constexpr (requires { backend_.try_layer_input_set(visit, raw, normalized); })
                    input_ready = backend_.try_layer_input_set(visit, raw, normalized);
            }
            if (!input_ready) {
                family(serve::StepFamily::dense_proj);
                const MiniConstRows q_raw = physical == 0U ? hidden_ : readout_[0];
                // The q / k / v controllers are independent: the backend may launch them as one controller site.
                constexpr bool site_batch = requires { backend_.begin_controller_batch(); };
                if constexpr (site_batch) if (separate) backend_.begin_controller_batch();
                backend_.layer_input(visit, MessagePath::query, q_raw, previous, attention_input_[0]);
                if (separate) {
                    backend_.layer_input(visit, MessagePath::key, full ? readout_[1] : q_raw, previous,
                                         attention_input_[1]);
                    backend_.layer_input(visit, MessagePath::value, full ? readout_[2] : q_raw, previous,
                                         attention_input_[2]);
                }
                if constexpr (site_batch) if (separate) backend_.end_controller_batch();
            }
            const MiniConstRows query = attention_input_[0], key = attention_input_[separate ? 1U : 0U],
                                value = attention_input_[separate ? 2U : 0U];
            if (separate) {
                capture_calibration(MiniCalibrationInput::query, physical, query);
                capture_calibration(MiniCalibrationInput::key, physical, key);
                capture_calibration(MiniCalibrationInput::value, physical, value);
            } else {
                capture_calibration(MiniCalibrationInput::query, physical, query, true);
            }
            stage(serve::StepStage::attention);
            const bool block_start = starts_residual_block(visit);
            // One decode row with no convolution tape: the backend may run the output projection, its round, the
            // attention post convolution and the residual add as one launch (attention_tail, the mirror of moe_tail).
            bool tailed = false, attended = false, mlp_read = false, mlp_normed = false;
            const auto mlp_site = "attn_res.mlp_queries." + std::to_string(physical);
            if constexpr (!Batched && requires { backend_.attention_tail_enabled(); }) {
                const auto path = static_cast<unsigned>(MiniConvolutionStream::attention);
                if (chunk_.rows == 1U && visit_state_.tape[path].empty() && backend_.attention_tail_enabled()) {
                    // An add visit may also run the MoE-site readout below in the tail launch (readout.done).
                    // On a pass-0 site the epilogue may also store the MoE input norm (readout.normed).
                    typename std::remove_cvref_t<decltype(backend_)>::TailReadout readout{
                        blocks(), mlp_site, readout_[0], attention_input_[0]};
                    tailed = backend_.attention_tail(visit, chunk_, query, key, value, visit_state_, operator_output_,
                                                     visit_state_.history[path], residual_,
                                                     block_start ? MiniConstRows{} : MiniConstRows(hidden_),
                                                     block_start ? nullptr : &readout);
                    mlp_read = readout.done;
                    mlp_normed = readout.normed;
                    attended = true;
                }
            }
            if (!attended) {
                if constexpr (Batched) backend_.attention_batch(visit, visit_groups_, query, key, value, operator_output_);
                else backend_.attention(visit, chunk_, query, key, value, visit_state_, operator_output_);
            }
            stage(serve::StepStage::convolution);
            if (block_start) {
                if (!tailed) convolve(visit, MiniConvolutionStream::attention, operator_output_, residual_);
                if (fold_) {
                    // Block hand-over: the committed block is the hidden image itself (read-only from here); hidden
                    // continues in a free arena image, first written by this visit's MoE sum.
                    pool_.release(std::exchange(block_images_[block_count_], hidden_image_));
                    blocks_[block_count_++] = hidden_;
                    hidden_image_ = pool_.acquire();
                    hidden_ = pool_images_[hidden_image_];
                } else {
                    const auto block = block_storage_[block_count_];
                    backend_.copy(MiniConstRows(hidden_), block);
                    blocks_[block_count_++] = block;
                }
            } else if (!tailed) {
                convolve_add(visit, MiniConvolutionStream::attention, operator_output_, residual_, hidden_,
                             residual_, true, false);
            }

            stage(serve::StepStage::controller);
            // Attention has retired its reads before these scratch images are reused.
            // mlp_normed: attention_input_[0] already holds the layer-input norm of the readout (the transition's bits).
            if (mlp_read && !mlp_normed) {
                backend_.layer_input(visit, MessagePath::moe, MiniConstRows(readout_[0]), previous, attention_input_[0]);
            } else if (!mlp_read && !try_layer_read_norm(residual_, mlp_site, 1U, visit, MessagePath::moe)) {
                residual_read(residual_, mlp_site, 1U);
                family(serve::StepFamily::dense_proj);
                backend_.layer_input(visit, MessagePath::moe, MiniConstRows(readout_[0]), previous, attention_input_[0]);
            }
            stage(serve::StepStage::moe);
            if constexpr (!Batched && requires { backend_.moe_tail_enabled(); }) {
                const auto path = static_cast<unsigned>(MiniConvolutionStream::moe);
                if (chunk_.rows == 1U && visit_state_.tape[path].empty() && backend_.moe_tail_enabled()) {
                    backend_.moe_tail(visit, MiniConstRows(attention_input_[0]), operator_output_,
                                      visit_state_.history[path], MiniConstRows(residual_), readout_[0], hidden_);
                    return;
                }
            }
            backend_.moe(visit, MiniConstRows(attention_input_[0]), operator_output_);
            stage(serve::StepStage::convolution);
            convolve_add(visit, MiniConvolutionStream::moe, operator_output_, readout_[0], residual_, hidden_,
                         false, true);
        }

    private:
        // Calibration statistics (backend set_calibration_moments): eager single-sequence chunks only. `shared`: the
        // query rows also feed the key and value projections (one input image), added to all three inputs.
        void capture_calibration(MiniCalibrationInput input, unsigned physical, MiniConstRows rows, bool shared = false) {
            if constexpr (!Batched && requires { backend_.calibration_moments(); }) {
                auto* moments = backend_.calibration_moments();
                if (!moments) return;
                std::array<weight::calib::InputMoments*, 3> targets{
                    &mini_calibration_input(*moments, input, physical), nullptr, nullptr};
                std::size_t count = 1U;
                if (shared) {
                    targets[1] = &mini_calibration_input(*moments, MiniCalibrationInput::key, physical);
                    targets[2] = &mini_calibration_input(*moments, MiniCalibrationInput::value, physical);
                    count = 3U;
                }
                backend_.capture_calibration(rows.data(), chunk_.rows, std::span(targets).first(count));
            } else {
                (void)input, (void)physical, (void)rows, (void)shared;
            }
        }

        void capture_draft_tap(unsigned visit, MiniConstRows source) {
            const auto tap = MiniDSparkTapPlan::index(visit);
            if (tap == MiniDSparkTapPlan::count) return;
            if constexpr (Batched) {
                const auto resolve = [&](const MiniResidentSessionState* state) {
                    return workspace_.resolve_taps(workspace_.tap_owner, state);
                };
                if constexpr (requires { backend_.store_group_draft_tap(source, 0U, groups_, resolve); }) {
                    if (workspace_.resolve_taps)
                        backend_.store_group_draft_tap(source, tap * kHiddenWidth, groups_, resolve);
                }
            } else if constexpr (requires { backend_.store_draft_tap(source, taps_); }) {
                if (taps_.empty()) return;
                const auto output = taps_.subspan(tap * kHiddenWidth);
                if constexpr (requires { backend_.store_draft_tap(source, output, workspace_.bounded_taps); }) {
                    if (workspace_.bounded_taps && append_runtime(backend_).capture_position() == nullptr)
                        source = source.first(std::min(source.size(), taps_.size() / MiniDSparkTapPlan::width * kHiddenWidth));
                    backend_.store_draft_tap(source, output, workspace_.bounded_taps);
                } else {
                    backend_.store_draft_tap(source, output);
                }
            }
        }

        auto blocks() const { return std::span<const MiniConstRows>(blocks_).first(block_count_); }

        void residual_read(MiniConstRows current, std::string_view name, unsigned queries) {
            backend_.residual_read(blocks(), current, name, std::span(readout_).first(queries));
        }

        bool try_layer_read_norm(MiniConstRows current, std::string_view site, unsigned queries,
                                 LayerVisit visit, MessagePath path) {
            if constexpr (requires {
                backend_.try_layer_read_norm(blocks(), current, site, std::span(readout_), std::span(attention_input_),
                                             visit, path);
            }) {
                return backend_.try_layer_read_norm(blocks(), current, site, std::span(readout_).first(queries),
                                                    std::span(attention_input_).first(queries), visit, path);
            }
            return false;
        }

        void convolve(LayerVisit visit, MiniConvolutionStream stream, MiniConstRows input,
                      MiniMutableRows output) {
            const auto path = static_cast<unsigned>(stream);
            if constexpr (Batched) {
                // Cohort lane mode: one launch over every lane, histories (and the tapes of staged windows of a mixed
                // step) resolved on the device.
                if constexpr (requires { backend_.convolve_lanes(visit, stream, input, visit_groups_, output); }) {
                    if (append_runtime(backend_).cohort_lanes_active()) {
                        backend_.convolve_lanes(visit, stream, input, visit_groups_, output);
                        return;
                    }
                }
                std::size_t base = 0;
                for (const auto& group : visit_groups_) {
                    const auto elements = std::size_t{group.chunk.rows} * kHiddenWidth;
                    record_tape(input.subspan(base, elements), group.state.tape[path]);
                    backend_.convolve(visit, stream, input.subspan(base, elements), group.state.history[path],
                                      output.subspan(base, elements));
                    base += elements;
                }
            } else {
                // A taped (staged verify) chunk keeps every input row of the stream for its partial commit: one copy
                // per stream (the input is const, so recording before the convolution is the same bytes).
                record_tape(input, visit_state_.tape[path]);
                backend_.convolve(visit, stream, input, visit_state_.history[path], output);
            }
        }

        void convolve_add(LayerVisit visit, MiniConvolutionStream stream, MiniConstRows input,
                          MiniMutableRows convolution, MiniConstRows residual, MiniMutableRows sum,
                          bool convolution_first, bool round_sum) {
            const auto try_fused = [&] {
                if constexpr (Batched && requires {
                    backend_.try_convolve_add_lanes(visit, stream, input, visit_groups_, convolution, residual, sum,
                                                    convolution_first, round_sum);
                }) {
                    return backend_.try_convolve_add_lanes(visit, stream, input, visit_groups_, convolution, residual,
                                                            sum, convolution_first, round_sum);
                }
                if constexpr (!Batched && requires {
                    backend_.try_convolve_add(visit, stream, input, visit_state_.history[0], convolution, residual, sum,
                                              convolution_first, round_sum);
                }) {
                    const auto path = static_cast<unsigned>(stream);
                    return visit_state_.tape[path].empty() &&
                           backend_.try_convolve_add(visit, stream, input, visit_state_.history[path], convolution,
                                                     residual, sum, convolution_first, round_sum);
                }
                return false;
            };
            exec::hip_decode::submit_convolve_add(try_fused, [&] { convolve(visit, stream, input, convolution); }, [&] {
                if (convolution_first) backend_.add(MiniConstRows(convolution), residual, sum, round_sum);
                else backend_.add(residual, MiniConstRows(convolution), sum, round_sum);
            });
        }

        // Convolution tape of a staged append (bound only for verify windows): row r of the stream input goes to
        // tape[r * width, (r + 1) * width). A partial commit then rebuilds the history from these copies.
        void record_tape(MiniConstRows input, MiniMutableRows tape) {
            if (tape.empty()) return;
            if (tape.size() != input.size())
                throw std::invalid_argument("Inkling 2 Mini: convolution tape does not cover the staged rows");
            if constexpr (requires { backend_.copy(input, tape); }) {
                backend_.copy(input, tape);
            } else {
                throw std::logic_error("Inkling 2 Mini: this backend cannot record a convolution tape");
            }
        }

        Backend& backend_;
        MiniResidentSessionState* session_;
        MiniResidentChunk chunk_;
        std::span<std::uint16_t> taps_;
        std::span<const MiniResidentAppendGroup> groups_;
        const MiniResidentForwardWorkspace& workspace_;
        std::vector<MiniResidentAttentionGroup> visit_groups_;
        MiniResidentVisitState visit_state_;
        MiniMutableRows hidden_, entry_hidden_, operator_output_, residual_;
        std::array<MiniMutableRows, kPhysicalLayers / kResidualBlockLayers> block_storage_;
        std::array<MiniMutableRows, 2> message_bank_;
        std::array<MiniMutableRows, 3> readout_, attention_input_;
        std::array<MiniConstRows, kPhysicalLayers / kResidualBlockLayers> blocks_{};
        unsigned block_count_ = 0;
        unsigned entry_blocks_ = 0;
        // Copy fold state: hidden, entry and the block images as indices of the arena images they reference.
        static constexpr std::size_t kFoldImages = 2U + kPhysicalLayers / kResidualBlockLayers;
        using Pool = core::ResidualImagePool<kFoldImages>;
        static_assert(kCoreFirst % kResidualBlockLayers == 0U, "copy fold: the loop entry must start a residual block");
        std::array<MiniMutableRows, kFoldImages> pool_images_{};
        Pool pool_{};
        std::array<unsigned, kPhysicalLayers / kResidualBlockLayers> block_images_{};
        unsigned hidden_image_ = Pool::none, entry_image_ = Pool::none;
        bool fold_ = false;
    };

    Backend& backend_;
    MiniResidentSessionState* session_ = nullptr;
    MiniResidentForwardWorkspace workspace_;
    unsigned visit_first_ = 0U, visit_last_ = kLogicalVisits;

public:
    // Contiguous appends run visits [first, last) only (a pair prefill stage on a visit cut; packed batches stay whole).
    void set_visits(unsigned first, unsigned last) {
        if (first >= last || last > kLogicalVisits) throw std::invalid_argument("invalid Mini visit range");
        visit_first_ = first;
        visit_last_ = last;
    }
};

}  // namespace strix::inkling2
