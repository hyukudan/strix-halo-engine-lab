#pragma once

#include "core/pointwise.hpp"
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

    [[nodiscard]] bool reserve(std::span<const Row> rows, std::size_t status_capacity) {
        if (disabled_) return false;
        if (pending_) throw std::logic_error("decode advance still owns a forward");
        std::size_t elements = 0U;
        for (const auto& row : rows) {
            if (row.history.size() > std::numeric_limits<std::size_t>::max() - elements)
                return false;
            elements += row.history.size();
        }
        try {
            if (elements != 0U && (!history_ || history_->span().size() < elements))
                history_ = std::make_unique<device::native::Buffer<float>>(elements);
            const auto words = rows.size() + status_capacity;
            if (words > reply_capacity_) {
                auto first = std::make_unique<DeviceDecodeMailbox>(words);
                auto next = std::make_unique<DeviceDecodeMailbox>(words);
                first_ = std::move(first);
                next_ = std::move(next);
                reply_capacity_ = words;
            }
            rows_.assign(rows.begin(), rows.end());
            anchors_.resize(rows.size());
        } catch (const std::exception&) {
            disabled_ = true;
            return false;
        }
        return true;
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
        validate(reply.subspan(rows_.size(), status_words_), auxiliary_ ? reply.back() : 0U);
        std::ranges::copy(reply.first(rows_.size()), output.begin());
        pending_ = false;
    }

    void discard(Stream stream) {
        if (first_) first_->discard();
        if (next_) next_->discard();
        if (!pending_) return;
        pending_ = false;
        // The tentative row did not replace any committed KV row. Restore
        // only the histories, which stateful operators update in place.
        transfer_history(stream, true);
        device::native::synchronize(stream);
    }

private:
    template <class Validate>
    void read_first(std::size_t status_words, bool auxiliary, Validate&& validate) {
        const auto reply = first_->receive();
        validate(reply.subspan(rows_.size(), status_words), auxiliary ? reply.back() : 0U);
        std::ranges::copy(reply.first(rows_.size()), anchors_.begin());
    }

    template <class Picks>
    void queue(DeviceDecodeMailbox& mailbox, Stream stream, Picks picks,
               std::span<const unsigned> status, const unsigned* auxiliary) {
        status_words_ = status.size();
        auxiliary_ = auxiliary != nullptr;
        mailbox.submit(stream, rows_.size() + status_words_ + auxiliary_, [&](auto destination) {
            device::native::check(core::pointwise::elements(rows_.size(),
                SnapshotDecodePicks<Picks>{picks, destination.data()}, stream), "snapshot decode picks");
            device::native::copy(destination.data() + rows_.size(), status.data(), status.size_bytes(),
                                 device::native::device_to_device, stream);
            if (auxiliary)
                device::native::copy(destination.data() + rows_.size() + status_words_, auxiliary, sizeof(unsigned),
                                     device::native::device_to_device, stream);
        });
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
    std::vector<Row> rows_;
    std::vector<unsigned> anchors_;
    std::size_t reply_capacity_ = 0U;
    std::size_t status_words_ = 0U;
    bool auxiliary_ = false;
    bool pending_ = false;
    bool disabled_ = false;
};

}  // namespace strix::serve
