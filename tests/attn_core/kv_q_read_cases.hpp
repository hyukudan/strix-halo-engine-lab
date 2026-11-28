#pragma once

#include "strix/lowprec/kv_q.hpp"
#include "strix/lowprec/resolver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace kv_q_cases {
namespace lp = strix::lowprec;
namespace sf = strix::weight::scalar_float;
constexpr unsigned q_rows = 17, logical_rows = 19, physical_rows = 23, q_heads = 2, k_width = 67, v_width = 19;

template <class Runtime, class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) : ptr_(Runtime::template allocate<T>(count)) {}
    ~Buffer() { Runtime::free(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return ptr_; }
    T& operator[](std::size_t i) const { return ptr_[i]; }
private:
    T* ptr_;
};

template <class Runtime>
struct Image {
    const unsigned width, bits, code_stride, groups, scale_stride;
    Buffer<Runtime, std::uint8_t> codes, fp4_scales;
    Buffer<Runtime, float> float_scales, outer;
    std::vector<float> decoded;

    Image(lp::Operand operand, unsigned dim, unsigned seed)
        : width(dim), bits(lp::format_info(operand.format).bits_per_value),
          code_stride((dim * bits + 7U) / 8U + 3U),
          groups(operand.scales.granularity == lp::ScaleGranularity::group ? (dim + 15U) / 16U : 1U),
          scale_stride(groups + 1U), codes(physical_rows * code_stride), fp4_scales(physical_rows * scale_stride),
          float_scales(physical_rows * scale_stride), outer(1U), decoded(physical_rows * dim) {
        outer[0] = 0.25F;
        std::fill_n(codes.get(), physical_rows * code_stride, std::uint8_t{0xFF});
        for (unsigned row = 0; row < physical_rows; ++row) {
            for (unsigned group = 0; group < groups; ++group) {
                const auto i = row * scale_stride + group;
                const int shift = static_cast<int>((row + group + seed) % 3U);
                float_scales[i] = std::ldexp(0.25F, -shift);
                fp4_scales[i] = static_cast<std::uint8_t>(0x38U + 8U * static_cast<unsigned>(shift));
            }
            for (unsigned d = 0; d < width; ++d) {
                const int x = static_cast<int>((row * 11U + d * 7U + seed) % 9U) - 4;
                const unsigned group = groups == 1U ? 0U : d / 16U;
                const unsigned scale_idx = row * scale_stride + group;
                unsigned code = 0;
                float value = 0.0F;
                switch (operand.format) {
                    case lp::Format::int8:
                    case lp::Format::int4:
                        code = static_cast<unsigned>(x) & (bits == 4U ? 15U : 255U);
                        value = static_cast<float>(x) * float_scales[scale_idx];
                        break;
                    case lp::Format::fp8_e4m3:
                        code = sf::e4m3_encode(static_cast<float>(x));
                        value = static_cast<float>(x) * float_scales[scale_idx];
                        break;
                    case lp::Format::nvfp4:
                        code = sf::e2m1_encode(static_cast<float>(x));
                        value = sf::e2m1(static_cast<std::uint8_t>(code)) * sf::e4m3(fp4_scales[scale_idx]) * outer[0];
                        break;
                    default:
                        value = static_cast<float>(x) * float_scales[scale_idx];
                        code = sf::bf16_encode(value);
                }
                decoded[row * width + d] = value;
                auto* dst = codes.get() + row * code_stride;
                if (bits == 4U) {
                    const unsigned shift = (d & 1U) * 4U;
                    dst[d / 2U] = static_cast<std::uint8_t>((dst[d / 2U] & ~(15U << shift)) | (code << shift));
                } else {
                    const unsigned idx = bits / 8U * d;
                    dst[idx] = static_cast<std::uint8_t>(code);
                    if (bits == 16U) dst[idx + 1U] = static_cast<std::uint8_t>(code >> 8U);
                }
            }
        }
    }

    [[nodiscard]] lp::OperandView view(lp::Format format) const {
        lp::OperandView view{};
        view.data = codes.get();
        view.row_stride_bytes = code_stride;
        if (format == lp::Format::nvfp4) {
            view.scales = fp4_scales.get();
            view.scale_row_stride_bytes = scale_stride;
            view.outer_scales = outer.get();
        } else if (format != lp::Format::bf16) {
            view.scales = float_scales.get();
            view.scale_row_stride_bytes = scale_stride * sizeof(float);
        }
        return view;
    }
};

inline bool compare(float got, float expected, float tolerance, unsigned head, unsigned row, unsigned column) {
    if (std::isfinite(got) && std::abs(got - expected) <= tolerance) return true;
    std::fprintf(stderr, "head %u row %u column %u: expected %g, got %g (tolerance %g)\n",
                 head, row, column, static_cast<double>(expected), static_cast<double>(got), static_cast<double>(tolerance));
    return false;
}

template <class Runtime>
bool exercise(lp::Operand operand, lp::MatrixClass matrix, bool native) {
    constexpr unsigned q_stride = k_width + 5U, out_stride = v_width + 4U;
    constexpr std::uint64_t query_position = 10U, kv_position = 7U, window = 8U;
    constexpr float score_scale = 0.125F;
    constexpr float poison = -1234.0F;
    Buffer<Runtime, float> q(q_heads * q_rows * q_stride), out(q_heads * q_rows * out_stride);
    Buffer<Runtime, std::uint32_t> map(logical_rows), limits(q_rows);
    Image<Runtime> k(operand, k_width, 0U), v(operand, v_width, 1U);
    for (unsigned key = 0; key < logical_rows; ++key) map[key] = physical_rows - key - 1U;
    map[5] = physical_rows; // Unadmitted physical slot must never be loaded.
    for (unsigned r = 0; r < q_rows; ++r) limits[r] = r < 2U ? r : logical_rows - r % 3U;
    std::fill_n(q.get(), q_heads * q_rows * q_stride, 0.0F);
    for (unsigned h = 0; h < q_heads; ++h) {
        for (unsigned r = 0; r < q_rows; ++r) {
            auto* query = q.get() + (h * q_rows + r) * q_stride;
            query[(r + h) % 16U] = 1.0F;
            query[32U + r % 16U] = -1.0F;
            query[66U] = h == 0U ? -1.0F : 1.0F;
        }
    }

    lp::KvQReadArgs args{};
    args.q.data = q.get();
    args.q.row_stride_bytes = q_stride * sizeof(float);
    args.q.plane_stride_bytes = q_rows * args.q.row_stride_bytes;
    args.k = k.view(operand.format);
    args.v = v.view(operand.format);
    args.output = {out.get(), out_stride * sizeof(float), q_rows * out_stride * sizeof(float)};
    args.query_rows = q_rows;
    args.kv_rows = logical_rows;
    args.query_heads = q_heads;
    args.kv_heads = 1;
    args.head_dim = k_width;
    args.value_dim = v_width;
    args.query_position = query_position;
    args.kv_position = kv_position;
    args.window = window;
    args.softmax_scale = score_scale;

    const bool integer = operand.format == lp::Format::int8 || operand.format == lp::Format::int4;
    const lp::KvQReadContract contract{lp::Operand{lp::Format::fp32}, operand, operand,
                                      integer ? lp::Accumulate::i32_then_fp32 : lp::Accumulate::fp32,
                                      lp::Rounding::nearest_even_saturate};
    const lp::Candidate<lp::KvQReadContract> candidate{contract, "kv-q-fixture", matrix, lp::Tier::fast,
                                                       true, true, false, 0U, "kv-q-fixture-fallback", false};
    args.selection = {map.get(), physical_rows, limits.get()};
    const auto validation = [&](bool quantized) {
        for (unsigned h = 0; h < q_heads; ++h) {
            for (unsigned r = 0; r < q_rows; ++r) {
                const auto* qr = q.get() + (h * q_rows + r) * q_stride;
                const auto* got = out.get() + (h * q_rows + r) * out_stride;
                double scores[logical_rows]{};
                double sum = 0.0;
                unsigned count = 0;
                for (unsigned key = 0; key < limits[r]; ++key) {
                    const auto p = map[key];
                    if (p >= physical_rows || kv_position + key > query_position + r ||
                        query_position + r - (kv_position + key) >= window) continue;
                    double dot = 0.0;
                    for (unsigned d = 0; d < k_width; ++d) dot += double{qr[d]} * k.decoded[p * k_width + d];
                    scores[key] = std::exp(dot * score_scale);
                    sum += scores[key];
                    ++count;
                }
                for (unsigned d = 0; d < v_width; ++d) {
                    double numerator = 0.0;
                    float largest = 0.0F;
                    for (unsigned key = 0; key < logical_rows; ++key) {
                        if (scores[key] == 0.0) continue;
                        const float val = v.decoded[map[key] * v_width + d];
                        numerator += scores[key] * val;
                        largest = std::max(largest, std::abs(val));
                    }
                    const float expected = sum == 0.0 ? 0.0F : static_cast<float>(numerator / sum);
                    const float error = !quantized ? 0.006F :
                        operand.format == lp::Format::nvfp4 ? 0.23F :
                        operand.format == lp::Format::int4 ? 0.14F :
                        operand.format == lp::Format::fp8_e4m3 ? 0.07F : 0.012F;
                    const float tolerance = count <= 1U ? 0.00001F : error * largest + 0.00001F;
                    if (!compare(got[d], expected, tolerance, h, r, d)) return false;
                }
                for (unsigned d = v_width; d < out_stride; ++d)
                    if (!compare(got[d], poison, 0.0F, h, r, d)) return false;
            }
        }
        return true;
    };

    std::fill_n(out.get(), q_heads * q_rows * out_stride, poison);
    Runtime::enqueue(args, {candidate, lp::Body::dequant_bf16});
    Runtime::synchronize();
    if (!validation(false)) return false;
    if (native) {
        std::fill_n(out.get(), q_heads * q_rows * out_stride, poison);
        Runtime::enqueue(args, {candidate, lp::Body::native});
        Runtime::synchronize();
        if (!validation(true)) return false;
    }

    // Empty admitted storage reads no planes and clears only live output elements.
    args.kv_rows = 0U;
    args.selection = {};
    args.k = {};
    args.v = {};
    std::fill_n(out.get(), q_heads * q_rows * out_stride, poison);
    Runtime::enqueue(args, {candidate, lp::Body::dequant_bf16});
    Runtime::synchronize();
    for (unsigned r = 0; r < q_heads * q_rows; ++r)
        for (unsigned d = 0; d < out_stride; ++d)
            if (!compare(out[r * out_stride + d], d < v_width ? 0.0F : poison, 0.0F, r / q_rows, r % q_rows, d))
                return false;
    return true;
}

} // namespace kv_q_cases
