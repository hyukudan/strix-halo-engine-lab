#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::session {

using ReferenceRows = std::vector<std::vector<float>>;
using ReferenceBoundaryObserver = std::function<void(unsigned layer, const ReferenceRows&)>;

template<class Result>
using ReferenceLayerObserver = std::function<void(std::size_t position, unsigned layer, const Result&)>;

// Layer-major host reference. The binding supplies embeddings, one layer row and the final head.
// Diagnostic prefill owns fresh history per layer. Append keeps one history per layer across calls.
template<class History, class Result, unsigned Layers>
class ReferenceSequence {
public:
    ReferenceSequence(std::size_t row_width, std::uint32_t vocab, std::size_t context,
                      std::size_t max_rows)
        : row_width_(row_width), vocab_(vocab), context_(context), max_rows_(max_rows) {
        history_.fill(History(max_rows));
    }

    template<class Embed>
    [[nodiscard]] ReferenceRows embed_rows(std::span<const std::uint32_t> tokens, const Embed& embed) const {
        if (tokens.empty() || tokens.size() > context_)
            throw std::invalid_argument("invalid reference prefill token count");
        ReferenceRows rows;
        rows.reserve(tokens.size());
        for (const auto token : tokens) rows.push_back(embed(token));
        return rows;
    }

    template<class Run>
    [[nodiscard]] ReferenceRows prefill(ReferenceRows rows, unsigned first_layer, unsigned end_layer,
                                        const ReferenceBoundaryObserver& boundary,
                                        const ReferenceLayerObserver<Result>& observe, const Run& run) const {
        if (first_layer > end_layer || end_layer > Layers || rows.empty() || rows.size() > context_ ||
            std::ranges::any_of(rows, [&](const auto& row) { return row.size() != row_width_; }))
            throw std::invalid_argument("invalid reference prefill boundary");
        if (boundary) boundary(first_layer, rows);
        for (auto layer = first_layer; layer < end_layer; ++layer) {
            History history(rows.size());
            run_layer(rows, layer, history, 0, observe, true, run);
            if (boundary) boundary(layer + 1, rows);
        }
        return rows;
    }

    template<class Embed, class Run, class Head>
    [[nodiscard]] std::vector<float> append(std::span<const std::uint32_t> tokens,
                                             const ReferenceLayerObserver<Result>& observe,
                                             const Embed& embed, const Run& run, const Head& head) {
        if (failed_) throw std::logic_error("discard the sequence after a failed forward");
        if (tokens.empty() || tokens.size() > max_rows_ - position_)
            throw std::invalid_argument("invalid token count for the reference sequence");
        if (std::ranges::any_of(tokens, [&](auto id) { return id >= vocab_; }))
            throw std::out_of_range("token outside reference vocabulary");
        try {
            auto rows = embed_rows(tokens, embed);
            const bool prefill_rows = position_ == 0 || tokens.size() > 1;
            for (unsigned layer = 0; layer < Layers; ++layer)
                run_layer(rows, layer, history_[layer], position_, observe, prefill_rows, run);
            auto logits = head(rows.back());
            position_ += tokens.size();
            return logits;
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

private:
    template<class Run>
    static void run_layer(ReferenceRows& rows, unsigned layer, History& history, std::size_t position,
                          const ReferenceLayerObserver<Result>& observe, bool prefill_rows, const Run& run) {
        for (std::size_t row = 0; row < rows.size(); ++row) {
            auto result = run(layer, rows[row], history, prefill_rows);
            if (observe) observe(position + row, layer, result);
            rows[row] = std::move(result.streams);
        }
    }

    std::array<History, Layers> history_;
    std::size_t row_width_;
    std::uint32_t vocab_;
    std::size_t context_;
    std::size_t max_rows_;
    std::size_t position_ = 0;
    bool failed_ = false;
};

} // namespace strix::session
