#pragma once

#include "strix/exec/cohort_limits.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::exec {

// Single owner per rank. Replay admissions in leader order. Exchange each returned
// digest on the control channel, then agree before issuing work or publishing KV.
// On peer loss or execution error abort both ranks and discard provisional state.
class DistributedCohortScheduler {
public:
    using Word = std::uint64_t;
    enum class Collective : unsigned { tp_reduce, ep_dispatch, ep_combine };
    enum class Finish : unsigned { keep, eos, disconnect };
    struct Slot {
        Word id{}, prompt{}, position{}; // committed prefix; position < prompt means prefill
        bool operator==(const Slot&) const = default;
    };
    struct Window {
        Word id{};
        unsigned rows{}; // tentative rows from position, never straddle the prompt boundary
        Word input_digest{};
    };
    struct Decision {
        Word id{};
        unsigned accepted{}; // retain this prefix, roll back the remaining rows
        Finish finish{};
        Word token_digest{};
    };
    struct Ticket {
        Word round{};
        std::size_t ordinal{};
        Collective op{};
        bool operator==(const Ticket&) const = default;
    };

    // A live rank owns its cursor and operation storage together.
    DistributedCohortScheduler(const DistributedCohortScheduler&) = delete;
    DistributedCohortScheduler& operator=(const DistributedCohortScheduler&) = delete;

    explicit DistributedCohortScheduler(unsigned capacity) : capacity_(capacity) {
        if (!capacity || capacity > slots_.size() || (capacity & (capacity - 1U)))
            throw std::invalid_argument("unsupported cohort capacity");
    }

    [[nodiscard]] std::span<const Slot> slots() const & noexcept {
        return {slots_.data(), count_};
    }
    [[nodiscard]] bool aborted() const noexcept { return phase_ == Phase::aborted; }
    void abort() noexcept { phase_ = Phase::aborted; }

    void admit(Word id, Word prompt) {
        require(Phase::idle);
        if (count_ == capacity_) throw std::length_error("cohort full");
        for (const auto& slot : slots())
            if (slot.id == id) throw std::invalid_argument("duplicate request");
        slots_[count_++] = {id, prompt, 0};
    }

    // One window per packed lane. Zero rows park a lane or allow a control-only
    // disconnect round. The executable stage declaration supplies operation order.
    [[nodiscard]] Word begin(std::span<const Window> windows, std::span<const Collective> ops) {
        require(Phase::idle);
        if (!count_ || windows.size() != count_ || round_ == (std::numeric_limits<Word>::max)())
            throw std::invalid_argument("invalid cohort round");
        Word hash = mix(history_, round_);
        hash = mix(mix(hash, capacity_), count_);
        unsigned total = 0;
        for (std::size_t i = 0; i < count_; ++i) {
            const auto& s = slots_[i];
            const auto& w = windows[i];
            if (w.id != s.id || w.rows > kCohortTableMaxRows - total ||
                w.rows > (std::numeric_limits<Word>::max)() - s.position ||
                (s.position < s.prompt && w.rows > s.prompt - s.position))
                throw std::invalid_argument("invalid cohort window");
            total += w.rows;
            windows_[i] = w;
            hash = mix(mix(mix(hash, s.id), s.prompt), s.position);
            hash = mix(mix(hash, w.rows), w.input_digest);
        }
        if ((total == 0) != ops.empty()) throw std::invalid_argument("missing or idle collectives");
        hash = mix(hash, ops.size());
        for (auto op : ops) {
            if (op > Collective::ep_combine) throw std::invalid_argument("unknown collective");
            hash = mix(hash, static_cast<unsigned>(op));
        }
        ops_.assign(ops.begin(), ops.end());
        cursor_ = 0;
        phase_ = Phase::plan;
        return digest_ = hash;
    }

    // Drain in order on both ranks, including ranks with no local expert hits.
    [[nodiscard]] std::optional<Ticket> next() {
        require(Phase::running);
        if (cursor_ == ops_.size()) return std::nullopt;
        const auto index = cursor_++;
        return Ticket{round_, index, ops_[index]};
    }

    [[nodiscard]] Word propose(std::span<const Decision> decisions) {
        require(Phase::running);
        if (cursor_ != ops_.size() || decisions.size() != count_)
            throw std::logic_error("incomplete cohort round");
        Word hash = mix(digest_, 1);
        pending_count_ = 0;
        for (std::size_t i = 0; i < count_; ++i) {
            auto slot = slots_[i];
            const auto& d = decisions[i];
            if (d.id != slot.id || d.accepted > windows_[i].rows || d.finish > Finish::disconnect ||
                (d.finish == Finish::disconnect && d.accepted != 0) ||
                (d.finish == Finish::eos && (!d.accepted || slot.position < slot.prompt)))
                throw std::invalid_argument("invalid cohort decision");
            hash = mix(mix(hash, d.id), d.accepted);
            hash = mix(mix(hash, static_cast<unsigned>(d.finish)), d.token_digest);
            slot.position += d.accepted;
            if (d.finish == Finish::keep) pending_[pending_count_++] = slot;
        }
        phase_ = Phase::commit;
        return digest_ = hash;
    }

    [[nodiscard]] bool agree(Word peer_digest) {
        if (phase_ != Phase::plan && phase_ != Phase::commit)
            throw std::logic_error("no pending cohort agreement");
        if (peer_digest != digest_) {
            abort();
            return false;
        }
        if (phase_ == Phase::plan) {
            phase_ = Phase::running;
        } else {
            slots_ = pending_;
            count_ = pending_count_;
            history_ = digest_;
            ++round_;
            phase_ = Phase::idle;
        }
        return true;
    }

private:
    enum class Phase { idle, plan, running, commit, aborted };
    void require(Phase expected) const {
        if (phase_ != expected) throw std::logic_error("invalid cohort phase");
    }
    // Fixed-width logical fields only. Unsigned wrap is intentional.
    static constexpr Word mix(Word h, Word field) noexcept {
        for (unsigned shift = 0; shift < 64; shift += 8)
            h = (h ^ ((field >> shift) & 255U)) * 1099511628211ULL;
        return h;
    }

    Phase phase_ = Phase::idle;
    unsigned capacity_;
    std::size_t count_{}, pending_count_{}, cursor_{};
    Word round_{}, history_ = 14695981039346656037ULL, digest_{};
    std::array<Slot, 32> slots_{}, pending_{};
    std::array<Window, 32> windows_{};
    std::vector<Collective> ops_;
};

} // namespace strix::exec
