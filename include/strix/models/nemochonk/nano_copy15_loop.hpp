#pragma once

#include "strix/models/nemochonk/nano_uncoupled_copy_bind.hpp"

namespace strix::nemochonk {

// One instance per sequence. Match length is the code-copy signal. A miss
// always gets one neural candidate, independent of the preceding copy burst.
class NanoCopy15Loop {
public:
    explicit NanoCopy15Loop(std::span<const std::uint32_t> committed)
        : copy_({nano_copy_config.min_match, nano_copy_config.max_len, nano_copy_config.capacity, 3}) {
        copy_.append(committed);
    }

    // Control tokens delimit independent literal source blocks.
    template<class Tokenizer>
    NanoCopy15Loop(std::span<const std::uint32_t> committed, const Tokenizer& tokenizer)
        : NanoCopy15Loop(committed) {
        views_.emplace();
        while (!committed.empty()) {
            const auto end = std::find_if(committed.begin(), committed.end(),
                [&](auto id) { return tokenizer.is_special(id); });
            const auto block = committed.first(static_cast<std::size_t>(end - committed.begin()));
            if (!block.empty()) {
                std::string decoded;
                bool decoded_ok = true;
                try { decoded = tokenizer.decode(block); } catch (...) { decoded_ok = false; }
                views_->add_block(block, decoded_ok ? std::string_view(decoded) : std::string_view{},
                    [&](std::string_view text) -> std::vector<std::uint32_t> {
                        try { return tokenizer.encode(text); } catch (...) { return {}; }
                    }, lookup::CopyViews::Input::literal);
            }
            if (end == committed.end()) break;
            committed = committed.subspan(block.size() + 1);
        }
    }

    [[nodiscard]] const lookup::Index& history() const noexcept { return copy_.history(); }

    // A fused device draft+verify miss commits through append instead.
    void append(std::span<const std::uint32_t> consumed) { copy_.append(consumed); }

    template<class Verify, class Restore, class Miss>
    [[nodiscard]] NanoCopyRound try_copy(
        std::uint32_t pending, std::uint32_t& pos, std::uint32_t context_end,
        std::uint32_t remaining, std::span<const std::uint32_t> stops,
        Verify&& verify, Restore&& restore, Miss&& miss) {
        return nano_uncoupled_copy_round(copy_, pending, pos, context_end, remaining, stops, verify, restore, miss,
                                         views_ ? &*views_ : nullptr);
    }

    // pending was already emitted. Emit history()[old_pos + 1, pos) then
    // result.pending if present. draft_one(pending) returns one candidate.
    // Verify, restore and device-error recovery follow nano_uncoupled_copy_round.
    template<class Verify, class Restore, class DraftOne>
    [[nodiscard]] NanoCopyRound round(
        std::uint32_t pending, std::uint32_t& pos, std::uint32_t context_end,
        std::uint32_t remaining, std::span<const std::uint32_t> stops,
        Verify&& verify, Restore&& restore, DraftOne&& draft_one) {
        NanoCopyRound neural;
        auto miss = [&](std::uint32_t room) {
            std::array<std::uint32_t, 2> input{pending}, target{};
            const auto k = room ? 1U : 0U;
            if (k) input[1] = draft_one(pending);
            const auto rows = std::span<const std::uint32_t>(input).first(k + 1);
            verify(rows, std::uint64_t{k}, std::span(target).first(rows.size()));
            const auto accepted = spec::greedy_accepted_prefix(rows.subspan(1), target);
            if (accepted < k) restore(accepted);
            copy_.append(rows.first(accepted + 1));
            pos += accepted + 1;
            neural.proposed = k;
            neural.accepted = accepted;
            neural.skip_drafter = !k;
            if (accepted < remaining &&
                std::find(stops.begin(), stops.end(), input[accepted]) == stops.end())
                neural.pending = target[accepted];
        };
        const auto result = try_copy(
            pending, pos, context_end, remaining, stops, verify, restore, miss);
        return result.skip_drafter ? result : neural;
    }

private:
    lookup::UncoupledCopy copy_;
    std::optional<lookup::CopyViews> views_;
};

} // namespace strix::nemochonk
