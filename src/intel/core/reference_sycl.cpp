#include "reference.hpp"

#include <stdexcept>
#include <string>

#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
#include "reference_submission.hpp"
#include "strix/core/chunked_dot.hpp"

#if defined(STRIX_HAVE_SYCL_MATRIX)
#include "xmx_sycl.hpp"
#include <algorithm>
#include <vector>
#endif

#include <limits>
#include <map>
#include <optional>
#include <utility>
#endif

namespace strix::intel {
namespace {
#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
using Operation = detail::ReferenceTransfers::Operation;

class Reference final : public core::DenseReference, public core::RoutedReference {
public:
    Reference(LinearPolicy policy, ReferenceOptions options) : policy_(policy), transfers_(std::move(options)) {}
    void gather(core::Q8Rows matrix, std::uint32_t row, std::span<float> output) override {
        if (row >= matrix.rows || output.size() != matrix.width)
            throw std::invalid_argument("invalid Intel embedding row");
        Operation op(transfers_, &ReferenceStats::gather);
        const auto* source = weights(op, matrix, row);
        auto* destination = op.output(output);
        op.execute(sycl::range<1>(output.size()), [=](sycl::id<1> item) {
            const auto i = static_cast<std::uint32_t>(item[0]);
            const auto* block = source + (i / 32U) * std::size_t(34);
            destination[i] = dense::q8_value(block, i % 32U, dense::q8_scale(block));
        });
    }

    void linear(core::Q8Rows matrix, std::span<const float> input, std::span<float> output) override {
        if (!matrix.width || !matrix.rows || input.empty() || input.size() % matrix.width ||
            output.size() % matrix.rows || output.size() / matrix.rows != input.size() / matrix.width)
            throw std::invalid_argument("invalid Intel dense linear extents");
        Operation op(transfers_, &ReferenceStats::q8_linear);
        const auto* coefficients = weights(op, matrix);
        const auto width = matrix.width;
        const auto pitch = matrix.row_bytes;
        scalar_linear(op, matrix.rows, width, input, output, [=](std::size_t row, const float* x) {
            return dense::q8_row_dot<false>(
                coefficients + row * pitch, width, [=](std::uint32_t block, std::uint32_t lane) {
                    return x[block * 32U + lane];
                });
        });
    }

    void linear(core::F32Rows matrix, std::span<const float> input, std::span<float> output) override {
        const auto batch = linear_batch(matrix, input.size(), output.size());
        const auto plan = plan_linear(Status::ok, transfers_.caps(), policy_, batch, matrix.rows, matrix.width);
#if defined(STRIX_HAVE_SYCL_MATRIX)
        if (plan.path == LinearPath::xmx && linear_xmx(plan, matrix, input, output)) return;
#else
        (void)plan;
#endif
        Operation op(transfers_, &ReferenceStats::f32_linear);
        const auto* w = op.input(matrix.values, matrix.role == core::F32Rows::Role::selected_expert
            ? Operation::Input::selected_expert : Operation::Input::coefficients);
        const auto width = matrix.width;
        scalar_linear(op, matrix.rows, width, input, output, [=](std::size_t row, const float* x) {
            const auto* wr = w + row * width;
            return core::chunked_dot_of([=](std::size_t i) { return wr[i]; },
                                        [=](std::size_t i) { return x[i]; }, width);
        });
    }

    void route(const moe::RoutePolicy& policy, std::span<const float> scores, std::span<const float> bias,
               std::span<std::uint32_t> ids, std::span<float> selected_weights) override {
        moe::validate_route_row(policy, scores.size(), bias.size(), ids.size(), selected_weights.size());
        scores = scores.first(policy.experts);
        bias = bias.first(policy.selection_bias ? policy.experts : 0U);
        ids = ids.first(policy.top_k);
        selected_weights = selected_weights.first(policy.top_k);
        Operation op(transfers_, &ReferenceStats::route);
        const auto* s = op.input(scores);
        const auto* b = op.input(bias);
        auto* i = op.output(ids);
        auto* w = op.output(selected_weights);
        auto* taken = op.scratch<std::uint8_t>(policy.experts);
        op.execute(sycl::range<1>(1), [=](sycl::id<1>) {
            moe::route_select_row(policy, s, b, i, w, taken);
        });
    }

    void rms_norm(std::span<const float> input, std::span<const float> scale, std::span<float> output,
                  std::uint32_t width, float epsilon) override {
        if (!width || input.empty() || input.size() % width || output.size() != input.size() ||
            (!scale.empty() && scale.size() != width) || !(epsilon > 0.0F))
            throw std::invalid_argument("invalid Intel RMSNorm extents");
        Operation op(transfers_, &ReferenceStats::rms_norm);
        const auto* x = op.input(input);
        const auto* w = op.input(scale);
        auto* y = op.output(output);
        op.execute(sycl::range<1>(input.size() / width), [=](sycl::id<1> item) {
            const auto base = item[0] * width;
            float sum = 0.0F;
            for (std::uint32_t i = 0; i < width; ++i) sum += x[base + i] * x[base + i];
            const float mean = sum / static_cast<float>(width) + epsilon;
            const float inv = sycl::isfinite(mean) ? 1.0F / sycl::sqrt(mean) : std::numeric_limits<float>::quiet_NaN();
            for (std::uint32_t i = 0; i < width; ++i) y[base + i] = (x[base + i] * inv) * (w ? w[i] : 1.0F);
        });
    }

    void rope(std::span<float> heads, std::span<const float> interleaved, std::uint32_t width) override {
        if (!width || width % 2U || heads.empty() || heads.size() % width ||
            interleaved.size() % 2U || interleaved.size() > width)
            throw std::invalid_argument("invalid Intel RoPE extents");
        if (interleaved.empty()) return;
        Operation op(transfers_, &ReferenceStats::rope);
        auto* x = op.inout(heads);
        const auto* angles = op.input(interleaved);
        op.execute(sycl::range<2>(heads.size() / width, interleaved.size() / 2U), [=](sycl::id<2> item) {
            const auto i = item[1];
            auto* head = x + item[0] * width;
            const float a = head[i], b = head[i + width / 2U];
            const float cs = angles[2U * i], sn = angles[2U * i + 1U];
            head[i] = a * cs - b * sn;
            head[i + width / 2U] = b * cs + a * sn;
        });
    }

    void attention(const core::DenseAttentionRow& row, std::span<float> output) override {
        const auto count = attention_score_elements(row, output.size());
        Operation op(transfers_, &ReferenceStats::attention);
        const auto width = row.width;
        const auto width_kv = std::size_t(row.kv_heads) * width;
        const auto group_size = row.heads / row.kv_heads;
        const auto positions = row.positions;
        const auto* q = op.input(row.query);
        const auto* k = op.input(row.keys);
        const auto* v = op.input(row.values);
        auto* s = op.scratch<float>(count);
        auto* y = op.output(output);
        op.execute(sycl::range<2>(row.heads, positions), [=](sycl::id<2> item) {
            const auto head = item[0], position = item[1];
            const auto* query = q + head * width;
            const auto* key = k + position * width_kv + (head / group_size) * width;
            float score = 0.0F;
            for (std::uint32_t i = 0; i < width; ++i) score += query[i] * key[i];
            s[head * positions + position] = score;
        }, sycl::range<1>(row.heads), [=](sycl::id<1> item) {
            const auto head = item[0];
            auto* scores_row = s + head * positions;
            float maximum = scores_row[0];
            for (std::size_t p = 0; p < positions; ++p)
                maximum = scores_row[p] > maximum ? scores_row[p] : maximum;
            float total = 0.0F;
            for (std::size_t p = 0; p < positions; ++p) {
                const float delta = scores_row[p] - maximum;
                scores_row[p] = sycl::isfinite(delta) ? sycl::exp(delta) : std::numeric_limits<float>::quiet_NaN();
                total += scores_row[p];
            }
            const auto group = head / group_size;
            for (std::uint32_t i = 0; i < width; ++i) {
                float sum = 0.0F;
                for (std::size_t p = 0; p < positions; ++p)
                    sum += scores_row[p] * v[p * width_kv + group * width + i];
                y[head * width + i] = sum / total;
            }
        });
    }

private:
    template<class Dot>
    void scalar_linear(Operation& op, std::size_t rows, std::size_t width, std::span<const float> input,
                       std::span<float> output, Dot dot) {
        const auto* x = op.input(input);
        auto* y = op.output(output);
        op.execute(sycl::range<2>(input.size() / width, rows), [=](sycl::id<2> item) {
            y[item[0] * rows + item[1]] = dot(item[1], x + item[0] * width);
        });
    }

#if defined(STRIX_HAVE_SYCL_MATRIX)
    bool linear_xmx(const LinearPlan& plan, core::F32Rows matrix,
                    std::span<const float> input, std::span<float> output) {
        using namespace arch::xe2;
        const auto in_range = [](float v) { return v >= -65504.0F && v <= 65504.0F; };
        if (!std::all_of(input.begin(), input.end(), in_range) ||
            !std::all_of(matrix.values.begin(), matrix.values.end(), in_range)) return false;
        std::vector<sycl::half> a(plan.padded_batch * matrix.width, sycl::half(0.0F));
        for (std::size_t i = 0; i < input.size(); ++i) a[i] = static_cast<sycl::half>(input[i]);
        std::vector<sycl::half> b(matrix.values.size());
        for (std::size_t n = 0; n < matrix.rows; ++n)
            for (std::size_t k = 0; k < matrix.width; ++k)
                b[packed_b_offset(k, n, matrix.rows)] = static_cast<sycl::half>(matrix.values[n * matrix.width + k]);
        Operation op(transfers_, &ReferenceStats::f32_linear);
        const auto* x = op.input(std::span<const sycl::half>(a));
        const auto* w = op.input(std::span<const sycl::half>(b));
        auto* y = op.output(output, plan.padded_batch * matrix.rows);
        op.execute(sycl::nd_range<2>({plan.padded_batch / kMatM, matrix.rows / kMatN * kSubgroup}, {1, kSubgroup}),
                   detail::XmxLinear{x, w, y, matrix.rows, matrix.width});
        return true;
    }
#endif

    struct Image {
        std::uint32_t rows, width;
        session::Buffer buffer;
    };
    const std::uint8_t* weights(Operation& op, core::Q8Rows matrix, std::optional<std::uint32_t> row = {}) {
        const auto bytes = q8_weight_grid_bytes(matrix);
        const auto offset = row ? static_cast<std::size_t>(*row) * matrix.row_bytes : 0;
        auto found = weights_.find(matrix.data);
        if (found == weights_.end() || !found->second.buffer) {
            if (row && transfers_.stage_gather(bytes, matrix.width * sizeof(float))) {
                const std::span<const std::uint8_t> packed(matrix.data + offset, matrix.row_bytes);
                return op.input(packed, Operation::Input::packed_row);
            }
            found = weights_.insert_or_assign(matrix.data, Image{matrix.rows, matrix.width, {}}).first;
        }
        auto& image = found->second;
        if (image.rows != matrix.rows || image.width != matrix.width)
            throw std::invalid_argument("inconsistent Intel matrix shape");
        return op.image(image.buffer, matrix.data, bytes) + offset;
    }
    LinearPolicy policy_;
    detail::ReferenceTransfers transfers_; // released after all device allocations
    std::map<const std::uint8_t*, Image> weights_;
};
#endif
} // namespace

std::unique_ptr<core::DenseReference> open_reference(ReferenceOptions options) {
#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
    return std::make_unique<Reference>(LinearPolicy::reference, std::move(options));
#else
    (void)options;
    throw std::runtime_error(std::string(reference_refusal(Status::not_built, {})));
#endif
}

std::unique_ptr<core::RoutedReference> open_routed_reference(LinearPolicy policy, ReferenceOptions options) {
#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
    return std::make_unique<Reference>(policy, std::move(options));
#else
    (void)options;
    (void)policy;
    throw std::runtime_error(std::string(reference_refusal(Status::not_built, {})));
#endif
}

} // namespace strix::intel
