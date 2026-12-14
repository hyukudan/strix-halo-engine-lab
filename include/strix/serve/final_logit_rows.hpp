#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// A prompt pass returns one local vocabulary slice per member. A decode
// pass leaves rows resident in packed slot order, possibly several per
// member. Resolve the same physical row for sampling and full-row reads.
// Only the forward knows how to gather peer slices on its current stream.
template<class Forward>
class FinalLogitRows {
public:
    FinalLogitRows(Forward& forward, std::uint32_t width, std::uint32_t slots)
        : forward_(forward), width_(width) {
        if (!width || !slots) throw std::invalid_argument("final logits: missing vocabulary or slots");
        first_.reserve(slots);
        prompts_.reserve(slots);
    }

    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

    [[nodiscard]] std::span<std::vector<float>> prompts(std::size_t members) {
        if (!members) throw std::invalid_argument("final logits: empty prompt group");
        first_.clear();
        rows_ = 0;
        prompts_.resize(members);
        for (auto& scores : prompts_) scores.clear();
        return prompts_;
    }
    [[nodiscard]] std::vector<float>& prompt() { return prompts(1U).front(); }

    template<class Row>
    void step(std::span<const Row> rows) {
        prompts_.clear();
        first_.clear();
        rows_ = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i)
            if (i == 0U || rows[i - 1U].slot != rows[i].slot)
                first_.push_back(static_cast<std::uint32_t>(i));
    }

    // A resumed prompt may end inside the short decode step that aligns it.
    void select_last_prompt_row() {
        if (first_.size() != 1U) throw std::logic_error("final logits: expected one continuation segment");
        first_.front() = static_cast<std::uint32_t>(rows_ - 1U);
    }

    void read(std::uint32_t member, std::span<float> out) {
        require_width(out.size());
        if (prompts_.empty()) read_window(first_.at(member), out);
        else forward_.read_target_logits(0U, prompt_slice(member), out);
    }

    void read_window(std::uint32_t row, std::span<float> out) {
        require_width(out.size());
        if (row >= rows_) throw std::out_of_range("final logits: row outside the current pass");
        forward_.read_target_logits(row, {}, out);
    }

    // The current pass left decode rows resident (a step), not prompt slices.
    [[nodiscard]] bool resident() const noexcept { return prompts_.empty(); }
    // The row of the current step that sample(member) and read(member) resolve.
    [[nodiscard]] std::uint32_t row(std::uint32_t member) const {
        if (!prompts_.empty()) throw std::logic_error("final logits: the current pass holds prompt slices");
        return first_.at(member);
    }

    template<class Sampler>
    std::uint32_t sample(std::uint32_t member, std::uint64_t position, Sampler* sampler) {
        if (prompts_.empty()) return forward_.sample_decode_token(first_.at(member), position, sampler);
        return forward_.sample_prefill_token(prompt_slice(member), position, sampler);
    }

private:
    void require_width(std::size_t n) const {
        if (n != width_) throw std::invalid_argument("final logits: vocabulary width mismatch");
    }
    [[nodiscard]] std::span<const float> prompt_slice(std::uint32_t member) const {
        const auto& scores = prompts_.at(member);
        require_width(scores.size());
        return scores;
    }

    Forward& forward_;
    std::uint32_t width_;
    std::size_t rows_ = 0;
    std::vector<std::uint32_t> first_;
    std::vector<std::vector<float>> prompts_;
};

}  // namespace strix::serve
