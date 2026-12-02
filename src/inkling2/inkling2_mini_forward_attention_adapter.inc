namespace detail {

#if defined(__HIPCC__)
using MiniNativeGqaBackend = MiniPreparedHipBackend;
#else
using MiniNativeGqaBackend = MiniPreparedCudaBackend;
#endif

// Base is the native preparation backend; on CUDA one-row decode with a rows
// profile it is the projection batch (BF16 groups deferred to the first round).
template <class Base = MiniNativeGqaBackend>
struct MiniResidentGqaBackend : Base {
    using Status = typename Base::Status;
    using Base::success;
    using Base::invalid;
    std::uint64_t* null_applications{};
    core::LowBitArithmetic lowbit_arithmetic = kMiniLowBitArithmetic;
    MiniIntegerDenseBinding integer_dense{};
    const MiniTargetTensorWeights::Layer* tensor_layer{};
    tensor_projection::Workspace* tensor_workspace{};
#if defined(__HIPCC__)
    core::Sp4SplitKWorkspace sp4_split_k{};
    bool sp4_batched{};
#endif

    Status linear(const float* input, unsigned width, unsigned rows,
                  std::span<const MiniAttentionLinear> views) const {
        if (!integer_dense) return Base::linear(input, width, rows, views);
        return mini_integer::project_rows(integer_dense.route, integer_dense.scratch, input, width, rows, views,
            this->stream,
            [&](const auto& projection, unsigned columns) -> const mini_integer::Image* {
                if (const auto* image = integer_dense.find(projection, columns)) return &image->image;
                return nullptr;
            },
            [&](std::span<const MiniAttentionLinear> group) { return Base::linear(input, width, rows, group); },
            [&](float* output, std::size_t count) { return Base::round(output, count); });
    }

    Status linear(const float* input, unsigned width, unsigned rows,
                  std::span<const core::ResidentRowProjection> views) const {
        if (tensor_layer)
            return tensor_projection::dispatch<MiniProjectionWeights::role_count>(input, width, rows, views,
                [layer = tensor_layer](const weight::ResidentMatrixView& matrix) {
                    return MiniTargetTensorWeights::find(*layer, matrix);
                }, *tensor_workspace, this->stream,
                [this, input, width, rows](std::span<const MiniAttentionLinear> group) {
                    return Base::linear(input, width, rows, group);
                });
        return core::dispatch_resident_rows<MiniProjectionWeights::role_count>(input, width, rows, views, success, invalid,
            [&](std::span<const MiniAttentionLinear> group) {
                return Base::linear(input, width, rows, group);
            },
            [&](std::span<const core::ResidentRowProjection> group) {
                return core::enqueue_resident_q8_projections<MiniProjectionWeights::role_count>(
                    input, width, rows, group, this->stream
#if !defined(__HIPCC__)
                    , this->big_context
#endif
                    , lowbit_arithmetic
#if defined(__HIPCC__)
                    , this->dense_rows(rows).preserves_decode_rows(rows), sp4_split_k, sp4_batched
#endif
                );
            },
            [&](std::span<const MiniAttentionLinear> group) {
                return Base::linear_admitted(input, width, rows, group);
            },
            [&](std::span<const core::ResidentRowProjection> group) {
                return core::resident_q8_projections_admitted<MiniProjectionWeights::role_count>(
                    input, width, rows, group, lowbit_arithmetic
#if defined(__HIPCC__)
                    , sp4_split_k, sp4_batched
#endif
                );
            }
#if defined(__HIPCC__)
            , /*group_sp4=*/true
#endif
        );
    }

#if defined(__HIPCC__)
    std::optional<Status> try_grouped_linear(
        unsigned width, std::span<const core::InputRowProjection<MiniAttentionLinear>> members) const {
        if (integer_dense || tensor_layer) return std::nullopt;
        return Base::try_grouped_linear(width, members);
    }

    auto output_image_plan(unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views,
                           const float* input, const float* logits) const
        requires requires(const Base& base) { base.output_image_plan(width, rows, views, input, logits); } {
        return Base::output_image_plan(width, rows, (integer_dense || tensor_layer) ? std::span<const MiniAttentionLinear>{} : views,
                                       input, logits);
    }

    std::optional<Status> try_grouped_linear(
        unsigned width, std::span<const core::InputRowProjection<core::ResidentRowProjection>> members) const {
        if (integer_dense || tensor_layer || !Base::grouped_linear_enabled()) return std::nullopt;
        std::array<core::InputRowProjection<MiniAttentionLinear>, core::dense_linear::kWideTightGroupMax> bf16{};
        if (members.size() > bf16.size()) return std::nullopt;
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto& [input, projection] = members[i];
            const auto* weights = std::get_if<const std::uint16_t*>(&projection.weights);
            if (!weights) return std::nullopt;
            bf16[i] = {input, {*weights, projection.outputs, projection.output}};
        }
        return Base::try_grouped_linear(width, std::span(bf16).first(members.size()));
    }

#endif

    // The grouped glue computes the logits in the forward order only: the null-order count keeps the separate stages.
    bool decode_glue_admitted() const requires requires(const Base& base) { base.decode_glue_admitted(); } {
        return !null_applications && !integer_dense && !tensor_layer && Base::decode_glue_admitted();
    }

    Status relative_logits(const float* input, const std::uint16_t* weights, float* output, unsigned rows,
                           unsigned* failure) const {
        if (!null_applications) return Base::relative_logits(input, weights, output, rows, failure);
        const auto status = Base::template relative_logits<true>(input, weights, output, rows, failure);
        if (status == success) *null_applications += rows;
        return status;
    }
};

}  // namespace detail
