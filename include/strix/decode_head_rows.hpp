#pragma once
// Head rows: H independent GEMVs of one weight layout run as ONE launch (backend-neutral plan, host + device).
//
//   y[h * head_outputs + o] = W[h * head_outputs + o] . x[h * input_stride + 0 .. width)
//
// W is one matrix of heads * head_outputs rows (the per-head matrices stored back to back, e.g. the MLA K_b / V_b
// absorb tensors); output `out` reads the input row of its head. A kernel that works on groups of `outs` consecutive
// outputs may use one input row per group only when no group straddles two heads (head_rows_refusal checks it), so
// every output keeps the products and the reduction tree of the same kernel launched per head.
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HEAD_ROWS_HD __host__ __device__
#else
#define STRIX_HEAD_ROWS_HD
#endif

namespace strix::decode {

// The stock Q8 projections (flat or per head) share the same 1..8-row sites.
// Tile only the projection, so the caller keeps one packed pass, its output row
// order and its commit boundary. A one-row tail uses the scalar site.
inline constexpr unsigned kQ8WindowRows = 8U;

// A direct Q8 pair bypasses the copy-aware dispatcher, even when *all*
// members have the same replacement format. Check whole source addresses
// before applying any output-row offsets. Any replacement forces fallback.
template <class Sources>
[[nodiscard]] bool original_q8_only(const Sources& q6, const Sources& iu4,
                                    std::initializer_list<const void*> sources) {
    for (const void* source : sources)
        if (!source || q6.contains(source) || iu4.contains(source)) return false;
    return sources.size() != 0U;
}

template <class Run>
constexpr void for_q8_windows(std::uint32_t rows, const float* x, std::size_t x_row,
                              float* y, std::size_t y_row, Run&& run) {
    std::uint32_t first = 0;
    const auto window = [&]<unsigned R>() {
        run.template operator()<R>(x + first * x_row, y + first * y_row);
    };
    while (rows - first >= kQ8WindowRows) {
        window.template operator()<kQ8WindowRows>();
        first += kQ8WindowRows;
    }
    switch (rows - first) {
    case 1U: window.template operator()<1U>(); break;
    case 2U: window.template operator()<2U>(); break;
    case 3U: window.template operator()<3U>(); break;
    case 4U: window.template operator()<4U>(); break;
    case 5U: window.template operator()<5U>(); break;
    case 6U: window.template operator()<6U>(); break;
    case 7U: window.template operator()<7U>(); break;
    }
}

struct HeadRows {
    std::uint32_t heads = 0, head_outputs = 0;
    std::uint32_t input_stride = 0;  // elements between the input rows of two heads
};

// Element offset of the input row read by output `out`.
STRIX_HEAD_ROWS_HD constexpr std::uint64_t head_input_offset(std::uint32_t out, std::uint32_t head_outputs,
                                                             std::uint32_t input_stride) {
    return static_cast<std::uint64_t>(out / head_outputs) * input_stride;
}

// nullptr when a kernel with `outs` outputs per group and rows of `width` elements admits the plan.
constexpr const char* head_rows_refusal(const HeadRows& h, std::uint32_t width, unsigned outs) {
    if (h.heads == 0U || h.head_outputs == 0U || width == 0U || outs == 0U) return "head rows: empty geometry";
    if (h.head_outputs % outs != 0U) return "head rows: a group of outputs would straddle two heads";
    if (h.heads > 1U && h.input_stride < width) return "head rows: input rows of two heads overlap";
    if (static_cast<std::uint64_t>(h.heads) * h.head_outputs > 0xffffffffULL) return "head rows: too many outputs";
    return nullptr;
}

}  // namespace strix::decode
