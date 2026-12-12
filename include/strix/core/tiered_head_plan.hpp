#pragma once

// An optional proposal plane of the shared screened head. Only native logits
// reach a consumer, including on an inconclusive or invalid screen.
#include "strix/head_argmax.hpp"
#include "strix/token_sampling.hpp"
#include "strix/weight/decoder_format.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace strix::core::tiered_head {

using Format = weight::DecoderFormat;
inline constexpr std::string_view identity = "tiered-h32-3g32-1g256-a8@1";
inline constexpr unsigned group = 32, cold_group = 256, max_width = 16384;
inline constexpr unsigned max_lanes = 16, max_shortlist = 256;

// A native head is defined by its reduction order as well as by its storage.
// No activation rounding or logit processing is implicit in these orders.
enum class Order : std::uint8_t { dense16, dense8, dense8_fma, q8_block, q8_prefetch8 };
struct Shape {
    unsigned rows, width;
    Format format;
    std::size_t row_bytes;        // native byte pitch, including any padding
    Order order = Order::dense16;
    float softcap = 0.0F;         // 0 = raw FP32, otherwise softcap(bf16(y))
};

struct Options {
    bool enabled = false;
    unsigned hot = 16384;         // prefix when no explicit frequency order is supplied
    unsigned shortlist = 128;
};

[[nodiscard]] Options resolve();
[[nodiscard]] std::size_t native_bytes(Format format, unsigned width) noexcept;
[[nodiscard]] bool supported(Shape shape) noexcept;
void fwht32(std::span<float, group> block) noexcept;  // unnormalized, H H = 32 I

// Four consecutive H32 masks form a 128-bit vector. Adjacent packed rows
// occupy adjacent vectors. Scales are BF16, transposed separately, no padding.
struct Layout {
    unsigned rows, width, hot, shortlist;
    [[nodiscard]] constexpr unsigned groups() const { return width / group; }
    [[nodiscard]] constexpr unsigned quads() const { return (groups() + 3U) / 4U; }
    [[nodiscard]] constexpr unsigned cold_scales() const { return (width + cold_group - 1U) / cold_group; }
    [[nodiscard]] constexpr std::size_t words() const {
        return std::size_t{quads()} * 4U * (rows + 2ULL * hot);
    }
    [[nodiscard]] constexpr std::size_t scales() const {
        return std::size_t{groups()} * hot + std::size_t{cold_scales()} * (rows - hot);
    }
};

struct Radius {
    float weight, activation;  // multiply by ||x|| and ||Hx - a|| / sqrt(32), respectively
};

struct Plane {
    Layout layout{};
    std::vector<std::uint32_t> masks;
    std::vector<std::uint16_t> scales;
    std::vector<Radius> radii;
    std::vector<std::uint32_t> ids;  // packed -> token, empty for an identity map
    [[nodiscard]] bool usable() const noexcept { return !radii.empty(); }
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] unsigned token(unsigned row) const noexcept { return ids.empty() ? row : ids[row]; }
    [[nodiscard]] int code(unsigned row, unsigned k) const noexcept;
    [[nodiscard]] float scale(unsigned row, unsigned g) const noexcept;
};

enum class Reason : std::uint32_t {
    certified, disabled, weight_guard, activation_guard, overlap, sampling_tail, transform_guard
};
struct Receipt {
    head_argmax::Pick pick{};     // value and original id of the first finite maximum
    Reason reason = Reason::disabled;
    unsigned refined = 0;         // proposed rows recomputed before the decision
    unsigned count = 0;           // native logits supplied, rows for a full replay
    float omitted_upper = head_argmax::kMissingScore;
    [[nodiscard]] bool certified() const noexcept { return reason == Reason::certified; }
};
struct Stats {
    std::uint64_t certified = 0, fallback = 0, bypass = 0, refined = 0, native_rows = 0;
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    void record(const Receipt& r) noexcept {
        if (r.reason == Reason::certified) ++certified;
        else if (r.reason == Reason::disabled) ++bypass;
        else ++fallback;
        refined += r.refined;
        native_rows += r.refined + (r.reason == Reason::certified ? 0U : r.count);
    }
};

// Keep this immutable native image alive for all uses of the plan. A bad
// shape, storage extent or token permutation is an error. An unsafe weight
// leaves an empty plane so the reference still evaluates the full native head.
struct Plan {
    Shape shape{};
    std::span<const std::uint8_t> native;
    Plane plane;
    Reason bypass = Reason::disabled;
};
[[nodiscard]] Plan pack(Shape shape, std::span<const std::uint8_t> weights, Options options,
                        std::span<const std::uint32_t> hot_ids = {}, unsigned threads = 1);

// temperature == 0 asks for the first max(top_k, 1) native logits. Otherwise
// retain the complete support required by the shared sampler before top-p.
struct Filter {
    unsigned top_k;
    float temperature;
    double cutoff;
};
[[nodiscard]] Filter filter(const TokenSamplingPolicy& policy);
struct Result {
    Receipt receipt;
    TokenSamplingPolicy policy;
    std::vector<std::uint32_t> ids;  // original token ids, also for the full path
    std::vector<float> logits;       // descending (value, -id) for a raw top-k request
    [[nodiscard]] TokenDistribution distribution() const;
};

struct Estimate { float score, upper; };
struct Trace {
    std::vector<Estimate> estimates;  // in token order
    std::vector<std::uint32_t> shortlist;
};
[[nodiscard]] float native_logit(const Plan& plan, unsigned token, std::span<const float> x);
[[nodiscard]] Result evaluate(const Plan& plan, std::span<const float> x,
                              const TokenSamplingPolicy& policy = {}, Trace* trace = nullptr);
[[nodiscard]] std::vector<Result> evaluate_rows(const Plan& plan, std::span<const float> x, unsigned lanes,
                                               unsigned stride, const TokenSamplingPolicy& policy = {},
                                               Stats* stats = nullptr);

}  // namespace strix::core::tiered_head
