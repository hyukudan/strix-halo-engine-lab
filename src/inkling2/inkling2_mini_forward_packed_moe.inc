#if defined(__HIPCC__)
#define STRIX_INK_PACKED_MOE(name) name
#else
#define STRIX_INK_PACKED_MOE(name) MiniForwardBackend::name
#endif

    template <class Tail>
    void STRIX_INK_PACKED_MOE(enqueue_packed_decode)(unsigned layer, unsigned rows, MiniConstRows input,
#if defined(__HIPCC__)
                               MiniMutableRows logits,
#else
                               MiniConstRows logits,
#endif
                               MiniConstRows bias, MiniMutableRows output, MiniMoeResidentRouteBuffers route,
                               std::span<const MiniMoeExpert> matrices, unsigned* failure,
#if defined(__HIPCC__)
                               std::span<const std::uint16_t> router,
#endif
                               moe_core::RoutePrune prune,
                               unsigned* packed_ids, float* packed_weights, const Tail& tail,
                               const moe_core::microscaled_r1::GroupedDecodeWorkspace& scratch) {
#if defined(__HIPCC__)
        using Traits = moe::RouteWaveTraits<true, true>;
        // The per-visit failure word was cleared with the chunk flags.
        const auto fused = moe_core::try_enqueue_bf16_route_topk<MiniRoutePolicy, detail::MiniMoeMath, Traits>(
            rows, kHiddenWidth, input.data(), router.data(), logits.data(), bias.data(), route.ids.data(),
            route.weights.data(), failure, stream_);
        if (fused) {
            check(*fused);
        } else {
            const std::array projection{Projection{router.data(), kExperts, logits.data()}};
            dense(input.data(), kHiddenWidth, rows, projection);
            check(moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, Traits>(
                logits.data(), bias.data(), route.ids.data(), route.weights.data(), failure, rows, stream_));
        }
        moe_core::route_tap(layer, rows, kExpertsPerToken, kExperts, route.ids.data(),
                            route.weights.data(), stream_, gate_route_tap_);
#else
        check(moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, moe::RouteWaveTraits<true>>(
            logits.data(), bias.data(), route.ids.data(), route.weights.data(), failure, rows, stream_));
        cuda::core::route_tap(layer, rows, kExpertsPerToken, kExperts, route.ids.data(),
                              route.weights.data(), stream_, gate_route_tap_);
#endif
        // Capture/replay the original top-k first. The same cap then runs for replayed and free routes.
        if (prune.active()) {
            check(moe_core::enqueue_route_prune_cap(route.ids.data(), route.weights.data(), failure, rows,
                                                    kExpertsPerToken, kMiniRoutePruneKeep, prune,
                                                    packed_ids, packed_weights, stream_));
            enqueue_packed_experts<kMiniRoutePruneKeep>(layer, rows, input, output, packed_ids, packed_weights,
                                                       matrices, failure, tail, scratch);
        } else {
            enqueue_packed_experts<kExpertsPerToken>(layer, rows, input, output, route.ids.data(), route.weights.data(),
                                                    matrices, failure, tail, scratch);
        }
    }

    template <unsigned TopK, class Tail>
    void STRIX_INK_PACKED_MOE(enqueue_packed_experts)(unsigned layer, unsigned rows, MiniConstRows input, MiniMutableRows output,
                                const unsigned* ids, const float* route_weights, std::span<const MiniMoeExpert> matrices,
                                unsigned* failure, [[maybe_unused]] const Tail& tail,
                                const moe_core::microscaled_r1::GroupedDecodeWorkspace& scratch) {
        namespace decode = moe_core::microscaled_r1;
        using weight::microscaled::MatrixFormat;
        const auto format = weights_.expert_format(layer, expert_route_.alternate(integer_kind_));
        const auto launch = [&]<class Fn>(const Fn& run) {
#if defined(__HIPCC__)
            if (format == MatrixFormat::sp3) return run.template operator()<MatrixFormat::sp3>();
            if (format == MatrixFormat::affine4) return run.template operator()<MatrixFormat::affine4>();
#endif
            if (format == MatrixFormat::nvfp4) return run.template operator()<MatrixFormat::nvfp4>();
            return run.template operator()<MatrixFormat::mxfp8>();
        };
        // The verify window's expert union (STRIX_MOE_R1_VERIFY_UNION, default off) reads the effective route.
        const decode::Args batch{
            matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
            output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
        };
#if defined(__HIPCC__)
        if constexpr (Tail::enabled) {
            // One routed row: gate-up + the down-combine with the tail (moe_tail()).
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            if (rows != 1U || !decode::admits_tail(args, tail, 1U, TopK))
                throw std::invalid_argument("Inkling 2 Mini: MoE tail not admitted");
            check(launch([&]<MatrixFormat F>() { return decode::launch_tail<F, TopK>(args, tail, stream_); }));
            return;
        }
#endif
        if (verify_union_chunk_ && (format == MatrixFormat::nvfp4 || format == MatrixFormat::mxfp8) &&
            !moe_verify_union_.span().empty() &&
            moe_bf16_.span().size() >= std::size_t{rows} * TopK * kExpertWidth) {
            if (format == MatrixFormat::nvfp4)
                check(decode::launch_verify_union<MatrixFormat::nvfp4, TopK>(
                    batch, stream_, rows, moe_verify_union_.data()));
            else
                check(decode::launch_verify_union<MatrixFormat::mxfp8, TopK>(
                    batch, stream_, rows, moe_verify_union_.data()));
            return;
        }
        if (chunk_kind_ != MiniAppendKind::prefill) {
            if (const auto status = moe_core::grouped_decode::try_launch<kExperts, TopK>(
                    format, rows, batch, scratch, stream_, integer_kind_ == MiniAppendKind::verify)) {
                check(*status);
                return;
            }
        }
#if defined(__HIPCC__)
        // HIP: one microscaled_r1 rows launch serves the routed rows (row r's bits are those of a one-row launch,
        // ink_hip_dec); the route status words stay one per row, contiguous from failure.
        if (!cohort_rows_ && rows > 1U && rows <= decode::kMaxRows &&
            moe_bf16_.span().size() >= std::size_t{rows} * TopK * kExpertWidth) {
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch<F, TopK>(args, stream_, rows); }));
            return;
        }
#endif
        // Packed cohort rows (the HIP served route lever; every packed CUDA decoder, mini_packed_cohort_rows):
        // launch_rows limits each group to the activation scratch and the shared row policy. Each row keeps its one-row bits
        // (HIP and CUDA rows fixtures, mini_moe_device_fixture run_r1_rows; CUDA served lanes: cohort-lanes fixture).
        const auto scratch_rows = static_cast<unsigned>(
            std::min<std::size_t>(moe_bf16_.span().size() / (std::size_t{TopK} * kExpertWidth),
                                  decode::kWideLaunchRows));
        if ((cohort_rows_ || (route_.attention_rows == 1U && rows > decode::kMaxRows)) &&
            rows > 1U && scratch_rows != 0U) {
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch_rows<F, TopK>(args, stream_, rows, scratch_rows); }));
            return;
        }
        // One route status per token remains live until finish(). Expert scratch
        // is reused in stream order after each decode form has consumed it.
        for (unsigned row = 0; row < rows; ++row) {
            const auto route_offset = std::size_t{row} * TopK;
            const auto hidden_offset = std::size_t{row} * kHiddenWidth;
            const decode::Args args{
                matrices.data(), ids + route_offset, route_weights + route_offset,
                failure + row, input.data() + hidden_offset, moe_bf16_.data(), output.data() + hidden_offset,
                kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch<F, TopK>(args, stream_); }));
        }
    }

#undef STRIX_INK_PACKED_MOE
