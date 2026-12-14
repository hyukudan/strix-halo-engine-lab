#pragma once

#include "strix/exec/draft_graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <functional>
#include <stdexcept>

namespace strix::spec {

// Both replicas own the same taps and run the same block. The selector sees the complete
// support, including tie IDs, before it applies predecessor-dependent scores.
struct DraftSlice {
    unsigned first, count;
};
[[nodiscard]] constexpr DraftSlice draft_slice(unsigned size, unsigned rank) {
    if (size < 2U || rank > 1U) throw std::invalid_argument("invalid parallel draft partition");
    const auto middle = size / 2U;
    return rank ? DraftSlice{middle, size - middle} : DraftSlice{0U, middle};
}

// A resident image holds both halves at their final offsets. A raw word
// carries one FP32 intermediate or two already rounded BF16 outputs.
struct DraftPlane {
    void* output;
    unsigned half_words;

    template<class T> static DraftPlane split(T* data, unsigned elements) {
        static_assert(sizeof(T) == 2U || sizeof(T) == 4U);
        constexpr unsigned per_pair = 8U / sizeof(T);
        if (!data || !elements || elements % per_pair || reinterpret_cast<std::uintptr_t>(data) % 4U)
            throw std::invalid_argument("invalid parallel draft plane");
        return {data, elements / per_pair};
    }
};

// Column splits leave each dot product intact. The gate and up columns
// stay on the same rank until the rounded activation product is ready.
// The next projection then sees the original full input on both ranks.
enum class DraftTrunk : unsigned { replicated, ffn, all };
struct DraftColumns {
    float* output;  // [rows, local] on entry, [rows, 2 * local] on return
    unsigned local;
};
struct DraftTrunkShape {
    DraftTrunk mode = DraftTrunk::replicated;
    unsigned rows = 0, layers = 0, hidden = 0, intermediate = 0, query = 0, kv = 0;

    [[nodiscard]] std::size_t messages() const {
        if (mode == DraftTrunk::replicated) return 0U;
        return std::size_t{layers} * (mode == DraftTrunk::all ? 4U : 2U);
    }
    [[nodiscard]] std::size_t storage() const {
        if (mode == DraftTrunk::replicated) return 0U;
        const auto valid = [](unsigned n) { return n && n % 4U == 0U; };
        if (!rows || !layers || !valid(hidden) || !valid(intermediate) ||
            (mode == DraftTrunk::all && (!valid(query) || !valid(kv))))
            throw std::invalid_argument("invalid block drafter column geometry");
        auto width = std::size_t{std::max(hidden, intermediate)};
        if (mode == DraftTrunk::all) width = std::max(width, std::size_t{query} + 2U * std::size_t{kv});
        if (width > UINT32_MAX / rows) throw std::overflow_error("block drafter column capacity");
        return width * rows;  // half the columns, two bytes per value
    }
};

struct DraftCandidates {
    const float* hidden;
    unsigned width, rows, support, vocabulary;
    // Local IDs in a contiguous vocabulary slice use its first token as
    // the offset. An indexed shortlist already returns global IDs.
    unsigned offset;
    float* values;
    std::uint32_t* ids;
    unsigned* failure;
    void* stream;
};

class ParallelDrafter {
public:
    using Work = std::function<void(const exec::DraftGraphInput*)>;
    virtual ~ParallelDrafter() = default;
    [[nodiscard]] virtual unsigned rank() const noexcept = 0;
    [[nodiscard]] virtual bool graphs() const noexcept = 0;
    [[nodiscard]] virtual DraftTrunk trunk() const noexcept = 0;
    virtual void prepare(const DraftTrunkShape& shape) = 0;
    virtual void gather(unsigned rows, std::span<const DraftColumns> columns) = 0;
    // The block's ordinary reply retires the staged input before the next
    // submission. The merge itself never transfers a token through the host.
    virtual void run(const exec::DraftGraphShape& shape, bool shortlist, bool fused_tail,
                     const exec::DraftGraphInput& input, const Work& work) = 0;
    virtual void merge(const DraftCandidates& rows) = 0;
};

}  // namespace strix::spec
