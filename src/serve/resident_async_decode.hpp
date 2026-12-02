#pragma once

#include "core/pointwise.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/serve/device_decode_mailbox.hpp"
#include "strix/session/step_replay.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {

// Keep the new routes opt-in until their native identity gate. The original
// linear single-pass path still follows the scheduler's default.
[[nodiscard]] inline bool extended_decode_advance_enabled() {
    static const bool enabled = env_flag_default_off("STRIX_SERVE_DECODE_ADVANCE");
    return enabled;
}

// The source is from the current target's picks. An invalid pick will
// fail current-round validation; use a valid embedding address meanwhile.
template <class Picks>
struct AdvanceDecodeRows {
    Picks picks;
    exec::StepBlock* block;
    exec::CohortTableRow* table;
    session::StepDescriptor* step;
    unsigned vocabulary;
    unsigned active_rows = 1U;

    __device__ void operator()(std::size_t row) const {
        const bool padding = row >= active_rows;
        // The table pads with token 0. Step blocks repeat the first token.
        const auto token = padding && table ? 0U : picks(padding ? 0U : static_cast<unsigned>(row));
        const auto safe = token < vocabulary ? token : 0U;
        if (table) {
            table[row].token = safe;
            ++table[row].position;
        } else if (block) {
            block->row[row].token = safe;
            ++block->row[row].position;
        } else {
            step->token = safe;
            ++step->position;
        }
    }
};

template <class Picks>
struct AdvanceSavedDecodeRows {
    Picks picks;
    exec::StepBlock* block;
    exec::StepBlock* saved;
    unsigned vocabulary;
    unsigned active_rows;

    __device__ void operator()(std::size_t row) const {
        // Each pass owns its input, but their cached graphs share one block.
        AdvanceDecodeRows<Picks>{picks, saved, nullptr, nullptr, vocabulary, active_rows}(row);
        if (row == 0U) block->h = saved->h;
        block->row[row] = saved->row[row];
    }
};

// Borrowed from the existing width program on the serial compute owner.
struct CohortDecodeReplay {
    exec::StepBlock* block = nullptr;
    exec::CohortTableRow* table = nullptr;
    void* graph = nullptr;
    void (*launch)(void*, device::native::Stream, unsigned) = nullptr;

    template <class Graphs>
    void bind(Graphs& graphs) {
        if constexpr (std::is_same_v<typename Graphs::DeviceRow, exec::StepBlock>) block = graphs.block();
        else table = graphs.block();
        graph = &graphs;
        launch = [](void* owner, device::native::Stream stream, unsigned rows) {
            static_cast<Graphs*>(owner)->replay_device_descriptor(stream, rows);
        };
    }
};

template <class Picks>
struct SnapshotDecodePicks {
    Picks picks;
    std::uint32_t* destination;

    __device__ void operator()(std::size_t row) const {
        destination[row] = picks(static_cast<unsigned>(row));
    }
};

class ResidentAsyncDecode {
public:
    struct Row {
        unsigned slot;
        unsigned position;
        std::span<float> history;
    };

    using Stream = device::native::Stream;

    [[nodiscard]] bool reserve(std::span<const Row> rows, std::size_t status_capacity, unsigned passes = 1U) {
        if (disabled_) return false;
        if (pending_) throw std::logic_error("decode advance still owns a forward");
        if (passes == 0U || status_capacity > (std::numeric_limits<std::size_t>::max() - rows.size()) / passes)
            return false;
        std::size_t elements = 0U;
        for (const auto& row : rows) {
            if (row.history.size() > std::numeric_limits<std::size_t>::max() - elements)
                return false;
            elements += row.history.size();
        }
        try {
            if (elements != 0U && (!history_ || history_->span().size() < elements))
                history_ = std::make_unique<device::native::Buffer<float>>(elements);
            const auto words = rows.size() + status_capacity * passes;
            if (words > reply_capacity_) {
                auto first = std::make_unique<DeviceDecodeMailbox>(words);
                auto next = std::make_unique<DeviceDecodeMailbox>(words);
                first_ = std::move(first);
                next_ = std::move(next);
                reply_capacity_ = words;
            }
            rows_.assign(rows.begin(), rows.end());
            anchors_.resize(rows.size());
            if (passes > 1U && (!packed_ || packed_->span().size() < words))
                packed_ = std::make_unique<device::native::Buffer<unsigned>>(words);
            pass_replies_.assign(passes > 1U ? passes : 0U, {});
            recorded_passes_ = recorded_rows_ = 0U;
        } catch (const std::exception&) {
            disabled_ = true;
            return false;
        }
        return true;
    }

    struct PackedPicks {
        const unsigned* data;
        __device__ unsigned operator()(unsigned row) const { return data[row]; }
    };

    [[nodiscard]] PackedPicks pass_picks(unsigned first) const { return {packed_->data() + first}; }

    // The following pass may overwrite greedy replies and model flags. Save
    // each live slice on the producer before reusing those buffers.
    template <class Picks>
    void record_pass(Stream stream, unsigned pass, unsigned first, unsigned rows, Picks picks,
                     std::span<const unsigned> status, const unsigned* auxiliary) {
        auto& reply = pass_replies_.at(pass);
        const auto offset = pass == 0U ? rows_.size() : pass_replies_[pass - 1U].end();
        const PassReply shape{offset, status.size(), auxiliary != nullptr};
        auto packed = packed_->span();
        if (pass != recorded_passes_ || first != recorded_rows_ || rows == 0U ||
            rows > rows_.size() - first || shape.end() > packed.size() || (reply.offset != 0U && reply != shape))
            throw std::logic_error("invalid split decode reply slice");
        reply = shape;
        snapshot(stream, packed.subspan(first, rows), picks, packed.data() + offset, status, auxiliary);
        ++recorded_passes_;
        recorded_rows_ += rows;
    }

    template <class Picks, class Prepare, class Validate>
    void read_current(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                      Prepare&& prepare, Validate&& validate) {
        try {
            queue(*first_, stream, picks, status, auxiliary);
            prepare();
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    template <class Picks, class Submit, class Validate>
    void submit(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                Submit&& submit_next, Validate&& validate) {
        try {
            queue(*first_, stream, picks, status, auxiliary);
            transfer_history(stream, false);
            pending_ = true;
            submit_next();
            queue(*next_, stream, picks, status, auxiliary);
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    // The incoming step was already submitted in the previous round.
    // Reuse its now-idle mailbox for one new successor before receiving it.
    template <class Picks, class Submit, class Validate>
    void advance(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                 Submit&& submit_next, Validate&& validate) {
        if (!pending_) throw std::logic_error("decode advance has no input forward");
        std::swap(first_, next_);
        try {
            transfer_history(stream, false);
            for (auto& row : rows_) ++row.position;
            submit_next();
            queue(*next_, stream, picks, status, auxiliary);
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    [[nodiscard]] bool pending() const noexcept { return pending_; }

    [[nodiscard]] std::span<const unsigned> current_tokens() const noexcept { return anchors_; }

    [[nodiscard]] bool matches(std::span<const unsigned> slots, std::span<const unsigned> ids) const {
        return pending_ && slots.size() == rows_.size() && std::ranges::equal(anchors_, ids) &&
            std::ranges::equal(rows_, slots, {}, &Row::slot);
    }

    [[nodiscard]] std::span<const Row> rows() const noexcept { return rows_; }

    template <class Validate>
    void receive(std::span<unsigned> output, Validate&& validate) {
        if (!pending_ || output.size() != rows_.size())
            throw std::logic_error("invalid advanced decode reply");
        const auto reply = next_->receive();
        validate_reply(reply, status_words_, auxiliary_, validate);
        std::ranges::copy(reply.first(rows_.size()), output.begin());
        pending_ = false;
    }

    void discard(Stream stream) {
        if (first_) first_->discard();
        if (next_) next_->discard();
        if (!pending_) return;
        pending_ = false;
        // The tentative row did not replace any committed KV row. Restore
        // histories; the slot can reuse the reserved pages at its old frontier.
        transfer_history(stream, true);
        device::native::synchronize(stream);
    }

private:
    struct PassReply {
        std::size_t offset = 0U, status = 0U;
        bool auxiliary = false;
        [[nodiscard]] std::size_t end() const { return offset + status + auxiliary; }
        bool operator==(const PassReply&) const = default;
    };

    template <class Validate>
    void validate_reply(std::span<const unsigned> reply, std::size_t status_words, bool auxiliary, Validate& validate) {
        if (pass_replies_.empty()) {
            validate(reply.subspan(rows_.size(), status_words), auxiliary ? reply.back() : 0U);
            return;
        }
        for (const auto& pass : pass_replies_)
            validate(reply.subspan(pass.offset, pass.status), pass.auxiliary ? reply[pass.end() - 1U] : 0U);
    }

    template <class Validate>
    void read_first(std::size_t status_words, bool auxiliary, Validate&& validate) {
        const auto reply = first_->receive();
        validate_reply(reply, status_words, auxiliary, validate);
        std::ranges::copy(reply.first(rows_.size()), anchors_.begin());
    }

    template <class Picks>
    void queue(DeviceDecodeMailbox& mailbox, Stream stream, Picks picks,
               std::span<const unsigned> status, const unsigned* auxiliary) {
        if (!pass_replies_.empty()) {
            if (recorded_passes_ != pass_replies_.size() || recorded_rows_ != rows_.size())
                throw std::logic_error("incomplete split decode reply");
            mailbox.submit(stream, pass_replies_.back().end(), [&](auto destination) {
                device::native::copy(destination.data(), packed_->data(), destination.size_bytes(),
                                     device::native::device_to_device, stream);
            });
            recorded_passes_ = recorded_rows_ = 0U;
            return;
        }
        status_words_ = status.size();
        auxiliary_ = auxiliary != nullptr;
        mailbox.submit(stream, rows_.size() + status_words_ + auxiliary_, [&](auto destination) {
            snapshot(stream, destination.first(rows_.size()), picks, destination.data() + rows_.size(), status, auxiliary);
        });
    }

    template <class Picks>
    static void snapshot(Stream stream, std::span<unsigned> tokens, Picks picks, unsigned* flags,
                         std::span<const unsigned> status, const unsigned* auxiliary) {
        device::native::check(core::pointwise::elements(tokens.size(),
            SnapshotDecodePicks<Picks>{picks, tokens.data()}, stream), "snapshot decode picks");
        if (!status.empty())
            device::native::copy(flags, status.data(), status.size_bytes(), device::native::device_to_device, stream);
        if (auxiliary)
            device::native::copy(flags + status.size(), auxiliary, sizeof(unsigned), device::native::device_to_device, stream);
    }

    void transfer_history(Stream stream, bool restore) {
        std::size_t offset = 0U;
        for (const auto& row : rows_) {
            if (row.history.empty()) continue;
            auto* saved = history_->data() + offset;
            auto* live = row.history.data();
            device::native::copy(restore ? live : saved, restore ? saved : live,
                                 row.history.size_bytes(), device::native::device_to_device, stream);
            offset += row.history.size();
        }
    }

    std::unique_ptr<DeviceDecodeMailbox> first_, next_;
    std::unique_ptr<device::native::Buffer<float>> history_;
    std::unique_ptr<device::native::Buffer<unsigned>> packed_;
    std::vector<Row> rows_;
    std::vector<unsigned> anchors_;
    std::vector<PassReply> pass_replies_;
    std::size_t reply_capacity_ = 0U;
    std::size_t status_words_ = 0U;
    unsigned recorded_passes_ = 0U, recorded_rows_ = 0U;
    bool auxiliary_ = false;
    bool pending_ = false;
    bool disabled_ = false;
};

}  // namespace strix::serve
