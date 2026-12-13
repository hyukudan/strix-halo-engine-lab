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
    dist::lockstep::Bf16Columns* columns{};
    bool split_kv{};
#endif

    Status linear(const float* input, unsigned width, unsigned rows,
                  std::span<const MiniAttentionLinear> views) const {
        if (!integer_dense) return Base::linear(input, width, rows, views);
        return mini_integer::project_rows(integer_dense.route, integer_dense.scratch, input, width, rows, views,
            this->stream,
            [&](const auto& projection, unsigned inputs) -> const mini_integer::Image* {
                if (const auto* image = integer_dense.find(projection, inputs)) return &image->image;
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
                return core::enqueue_resident_q8_weight_projections<MiniProjectionWeights::role_count>(
                    input, width, rows, group, this->stream
#if !defined(__HIPCC__)
                    , this->big_context
#endif
                    , lowbit_arithmetic
#if defined(__HIPCC__)
                    , this->dense_rows(rows).preserves_decode_rows(rows), sp4_split_k
#endif
                );
            },
            [&](std::span<const MiniAttentionLinear> group) {
                return Base::linear_admitted(input, width, rows, group);
            },
            [&](std::span<const core::ResidentRowProjection> group) {
                return core::resident_q8_weight_projections_admitted<MiniProjectionWeights::role_count>(
                    input, width, rows, group, lowbit_arithmetic
#if defined(__HIPCC__)
                    , sp4_split_k
#endif
                );
            }
#if defined(__HIPCC__)
            , /*group_sp4=*/true
#endif
        );
    }

#if !defined(__HIPCC__)
    std::optional<Status> try_wide_grouped_linear(unsigned width, unsigned rows,
        std::span<const tensor_projection::Image::InputProjection> members, unsigned projected) const {
        if (rows <= lowprec::kTensorW6SmallRows) return std::nullopt;
        if (!tensor_layer || !tensor_workspace || integer_dense) {
            tensor_projection::trace_wide_projection(rows, "no-tensor-image");
            return std::nullopt;
        }
        std::array<const tensor_projection::Image*, lowprec::kTensorAttentionGroupMax> images{};
        if (projected > images.size() || projected > members.size()) return std::nullopt;
        for (std::size_t i = 0U; i < projected; ++i)
            if (const auto* matrix = std::get_if<weight::ResidentMatrixView>(&members[i].projection.weights))
                images[i] = MiniTargetTensorWeights::find(*tensor_layer, *matrix);
        return tensor_projection::Image::project_attention_bands(width, rows, std::span(images).first(projected),
            members, *tensor_workspace, this->stream);
    }
#endif

#if defined(__HIPCC__)
    // The output stage's store tail on a resident SP4 output projection (enqueue_prepared_gqa_output_tail): the one
    // launch core::try_enqueue_resident_sp4_row_tail makes for the list linear() would launch, with the bits of
    // linear() + round() + the tail's launches. BF16 views keep the base's tight-rows tail.
    using Base::linear_tail;
    using Base::linear_tail_admits;
    bool linear_tail_admits(const float* input, unsigned width, unsigned rows,
                            std::span<const core::ResidentRowProjection> views) const {
        return core::sp4_row_tail_enabled() && !integer_dense && !tensor_layer && rows == 1U && views.size() == 1U &&
               core::resident_sp4_row_tail_admits(input, width, views.front(), lowbit_arithmetic, sp4_split_k);
    }
    template <class Tail>
    Status linear_tail(const float* input, unsigned width, unsigned rows,
                       std::span<const core::ResidentRowProjection> views, const Tail& tail) const {
        if (!linear_tail_admits(input, width, rows, views)) return invalid;
        const auto launched = core::try_enqueue_resident_sp4_row_tail(input, width, views.front(), tail, this->stream,
                                                                      lowbit_arithmetic, sp4_split_k);
        return launched ? *launched : invalid;
    }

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
        if (auto status = try_member_input_sp4(width, members)) return status;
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

    // One-row call (prepared_gqa grouped path). The SP4 members of different inputs (the query, key and value rows of
    // a full-attention layer) share one small-M launch with the bits of their per-input launches; every other member
    // then goes through linear() per input, in member order, as the per-input path does.
    std::optional<Status> try_member_input_sp4(
        unsigned width, std::span<const core::InputRowProjection<core::ResidentRowProjection>> members) const {
        constexpr auto capacity = MiniProjectionWeights::role_count;
        std::array<core::InputRowProjection<core::ResidentRowProjection>, capacity> sp4{};
        std::size_t count = 0;
        bool distinct = false;
        if (members.size() > capacity) return std::nullopt;
        for (const auto& member : members)
            if (core::is_resident_sp4(member.projection)) {
                distinct = distinct || (count != 0U && member.input != sp4[0].input);
                sp4[count++] = member;
            }
        // The split-K plan depends on the launch's panel count, so a grouped plan would change the one-row bits
        // against the per-input batched and verifier passes: the opt-in split keeps the per-input launches.
        if (count < 2U || !distinct || sp4_split_k.compute_units != 0U) return std::nullopt;
        // Whole-list contract before any launch, as the per-input path checked each input's list: no output aliases
        // any member's input, another output or any weights; and the SP4 members are admitted on every input.
        std::array<core::ResidentRowProjection, capacity> all{};
        for (std::size_t i = 0; i < members.size(); ++i) all[i] = members[i].projection;
        std::array<core::ResidentRowProjection, capacity> sp4_list{};
        for (std::size_t i = 0; i < count; ++i) sp4_list[i] = sp4[i].projection;
        for (const auto& member : members)
            if (!core::resident_list_ranges_disjoint(member.input, width, 1U, std::span(all).first(members.size())) ||
                !core::resident_q8_weight_projections_admitted<capacity>(member.input, width, 1U,
                    std::span<const core::ResidentRowProjection>(sp4_list).first(count), lowbit_arithmetic, sp4_split_k))
                return std::nullopt;
        if (const auto status = core::enqueue_resident_sp4_member_inputs<capacity>(
                width, 1U, std::span(sp4).first(count), this->stream, lowbit_arithmetic, sp4_split_k);
            status != success) return status;
        std::array<core::ResidentRowProjection, capacity> rest{};
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto input = members[i].input;
            const auto other = [&](std::size_t j) {
                return members[j].input == input && !core::is_resident_sp4(members[j].projection);
            };
            bool seen = !other(i);
            for (std::size_t j = 0; j < i && !seen; ++j) seen = other(j);
            if (seen) continue;
            std::size_t n = 0;
            for (std::size_t j = i; j < members.size(); ++j)
                if (other(j)) rest[n++] = members[j].projection;
            if (const auto status = linear(input, width, 1U, std::span<const core::ResidentRowProjection>(rest).first(n));
                status != success) return status;
        }
        return success;
    }

#endif

    // The grouped glue computes the logits in the forward order only: the null-order count keeps the separate stages.
    // Tensor-format (W6) projections write the same FP32 query / raw K / raw V rows as the BF16 linears, so they keep it.
    bool decode_glue_admitted() const requires requires(const Base& base) { base.decode_glue_admitted(); } {
        return !null_applications && !integer_dense && Base::decode_glue_admitted();
    }

    std::optional<Status> try_prologue(const attn_core::PreparedGqaGlueArgs& glue, unsigned rows,
        std::span<const attn_core::PreparedGqaGroup> windows, const attn_core::PreparedGqaStepLanes* lanes,
        attn_core::PreparedKvWrite* write) const
        requires requires(const Base& base, const attn_core::PreparedGqaGlueArgs& g,
                          std::span<const attn_core::PreparedGqaGroup> w, const attn_core::PreparedGqaStepLanes* l,
                          attn_core::PreparedKvWrite* k) { base.try_prologue(g, 1U, w, l, k); } {
        if (null_applications) return std::nullopt;
        return Base::try_prologue(glue, rows, windows, lanes, write);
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
