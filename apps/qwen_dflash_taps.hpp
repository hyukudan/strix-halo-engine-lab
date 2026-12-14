#pragma once
// Which target rows of a Qwen request reach the block drafter's tap plane (--dflash, qwen_dflash_binding.hpp): the
// serial step that carries each tap row and, for the rows a known-row owner computes (a verify window, a tiled prompt
// block), which of them a draft can ever read. No device call lives here: a row is handed to the caller's store,
// which copies it into the plane. Host only, so the selection has a host regression test.
//
// Model-specific content: the two serial steps (the expanded-hidden write of mlp_inject; the hidden write of the next
// layer's attn_hyper_mix for the block-input row).
#include "strix/execution_runtime.hpp"
#include "strix/spec/dflash/post_mix_steps.hpp"
#include "strix/spec/target_tap.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::qwen_dflash {

// The serial step that carries a tap row, by the drafter's tap point: the MLP injection of a tapped layer (its one
// write is the layer's post-mix residual [streams][hidden]), or for block_input the attention input mix of the layer
// after a tapped one (its first write is that layer's collapsed block input [hidden]).
class TapSite {
public:
    // tapped(layer): the drafter reads a tap of the target layer.
    TapSite(spec::TargetTapPoint point, std::function<bool(std::uint32_t)> tapped, std::uint64_t hidden,
            std::uint64_t streams)
        : point_(point), tapped_(std::move(tapped)), block_input_(point == spec::TargetTapPoint::block_input),
          row_elements_(block_input_ ? hidden : hidden * streams) {
        if (!tapped_ || row_elements_ == 0U) throw std::invalid_argument("--dflash: the tap site has no row");
    }

    // The capture layer whose tap row this step writes (nullopt: the step carries no tap).
    template <class Layer>
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(SerialOp op, const Layer& layer) const {
        if (!layer) return std::nullopt;
        const auto at = static_cast<std::uint32_t>(*layer);
        if (!block_input_) return op == SerialOp::mlp_inject && tapped_(at) ? std::optional(at) : std::nullopt;
        return op == SerialOp::attn_hyper_mix && at != 0U && tapped_(at - 1U) ? std::optional(at - 1U) : std::nullopt;
    }
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(const ExecutionDispatchContext& c) const {
        return capture_layer(c.op, c.layer);
    }
    // The step's writes have the tapped form: one row, the tap row first.
    [[nodiscard]] bool writes_tap_row(const ExecutionDispatchContext& c) const {
        const auto buffer = block_input_ ? ExecutionBufferClass::hidden : ExecutionBufferClass::expanded_hidden;
        return c.logical_rows == 1U && c.writes.size() == (block_input_ ? 2U : 1U) &&
               c.writes.front().buffer.buffer_class == buffer;
    }
    // Bytes per element of the resolved tap row (0: neither BF16 nor FP32 rows of this width).
    [[nodiscard]] unsigned element_bytes(std::uint64_t row_bytes) const noexcept {
        const auto element = row_bytes / row_elements_;
        return row_bytes % row_elements_ == 0U && (element == 2U || element == 4U) ? static_cast<unsigned>(element) : 0U;
    }
    [[nodiscard]] const char* name() const noexcept { return spec::target_tap_point_name(point_); }
    [[nodiscard]] bool block_input() const noexcept { return block_input_; }

    // The steps of a serial plan (a range of steps with .op and .layer) that carry a tap row, ascending.
    template <class Steps>
    [[nodiscard]] std::vector<std::size_t> steps(const Steps& all) const {
        std::vector<std::size_t> out;
        std::size_t index = 0U;
        for (const auto& step : all) {
            if (capture_layer(step.op, step.layer)) out.push_back(index);
            ++index;
        }
        return out;
    }

private:
    spec::TargetTapPoint point_;
    std::function<bool(std::uint32_t)> tapped_;
    bool block_input_;
    std::uint64_t row_elements_;
};

// Keep only the mapping from model steps to shared tap points here.
template <class Store>
using RowTaps = spec::dflash::PostMixStepTaps<TapSite, ExecutionDispatchContext, Store>;

}  // namespace strix::qwen_dflash
