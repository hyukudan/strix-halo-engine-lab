{
        if (cold_load_) cold_load_(visit.physical_layer);
        namespace route = moe_core::device_grouped;
        const auto rows = rows_of(input);
        const auto count = route::tile_bound(rows, kExpertsPerToken, kExperts, Moe::rows_per_tile);
        const auto assignments = std::size_t{max_rows_} * kExpertsPerToken;
        auto bits = route_data_.span();
        const auto take = [&](std::size_t size) {
            const auto ptr = bits.data();
            bits = bits.subspan(size);
            return ptr;
        };
        auto* ids = take(assignments);
        auto* status = take(max_rows_);
        const auto csr_storage = bits;
        route::CsrTables csr{
            take(kExperts + 1U), take(kExperts), take(tiles_), take(tiles_ + 1U),
            take(assignments), take(assignments),
        };
        const auto packed_route_scratch = csr_storage.first(csr_storage.size() - bits.size());
        auto* combine = take(assignments);
        auto* tile_count = take(1U);
        const auto layer = visit.physical_layer;
#if defined(__HIPCC__)
        constexpr bool block_scaled_decode = false;
#else
        using A = moe_core::grouped_w4a4::Activations;
        const auto decode_operands = chunk_kind_ != MiniAppendKind::prefill && moe_decode_image_
            ? moe_decode_operands_[layer] : A::bf16;
        const bool block_scaled_decode = decode_operands != A::bf16;
#endif
        auto values = route_floats_.span();
        auto logits = values.first(std::size_t{rows} * kExperts);
        auto route_weights = values.subspan(std::size_t{max_rows_} * kExperts, assignments);
        route::Output planned{
            values.last(assignments).data(), combine, descriptors_.data(), descriptors_.data() + tiles_,
            tile_count, flags_.data() + kLogicalVisits + visit.logical_layer * route_flag_rows_, block_scaled_decode ? tiles_ : count,
        };
        const auto router = weights_.bf16(mini_layer_parameter(layer, "mlp.gate.weight"));
        const auto bias = weights_.f32(mini_layer_parameter(layer, "mlp.gate.bias"));
#if !defined(__HIPCC__)
        check(serve::enqueue_resident_cuda_router(dense_policy_, chunk_kind_,
            {router.data(), cuda_core::WeightFormat::bf16, kExperts, kHiddenWidth},
            rows, input, logits, stream_, enqueue_mini_cuda_router_logits));
#endif
#if defined(__HIPCC__)
        const bool iu4 = chunk_iu4_ && iu4_images_[layer].gate_up.codes != nullptr;
        MiniMoeWorkspace workspace{moe_bf16_.span(), moe_fp32_.span(), moe_activation_.span(),
                                         iu4 ? moe_nvfp4_->span() : std::span<std::uint8_t>{},
                                         moe_nan_seen_ ? moe_nan_seen_->data() : nullptr};
#else
        const auto prefill = chunk_w4a4_ ? moe_w4a4_class(layer) : A::bf16;
        const auto activations = block_scaled_decode ? decode_operands
            : prefill == A::mxfp8 && rows <= 1U ? A::bf16 : prefill;
        auto* const image = block_scaled_decode ? moe_decode_image_.get() : moe_nvfp4_.get();
        MiniMoeWorkspace workspace{moe_bf16_.span(), moe_fp32_.span(), {},
                                         activations != A::bf16 ? image->span() : std::span<std::uint8_t>{}};
#endif
        const MiniMoeResidentRouteBuffers buffers{{ids, assignments}, {status, max_rows_},
                                                  route_scratch_.span(), route_weights};
        const bool alternate = expert_route_.alternate(integer_kind_);
        const auto format = weights_.expert_format(layer, alternate);
        const auto image_layer = layer + (alternate ? kPhysicalLayers : 0U);
        const auto matrices = matrices_.span().subspan(std::size_t{image_layer} * kExperts, kExperts);
        const bool register_decode = wide_grouped_decode_.register_wmma && chunk_kind_ != MiniAppendKind::prefill &&
                                     wide_grouped_decode_.admits(rows, format);
        const bool grouped_decode = block_scaled_decode || register_decode ||
            (!wide_grouped_decode_.register_wmma && integer_kind_ == MiniAppendKind::decode &&
             wide_grouped_decode_.admits(rows, format));
#if !defined(__HIPCC__)
        if (!block_scaled_decode && chunk_kind_ != MiniAppendKind::prefill)
            mini_grouped::trace_incumbent_decode(layer, rows, route_.packed_moe && !grouped_decode);
#endif
        std::optional<mini_grouped::ExpertCalibration> calibration;
        if (expert_calibration_ && calibration_window_ &&
            mini_expert_format(layer) == weight::microscaled::MatrixFormat::mxfp8) {
            if (route_.packed_moe && !grouped_decode)
                throw std::invalid_argument("Inkling expert calibration requires grouped rows");
            calibration.emplace(*calibration_, *calibration_window_,
                                "model.llm.layers." + std::to_string(layer) + ".mlp.experts.");
            workspace.calibration = &*calibration;
        }
        if (route_.packed_moe && !grouped_decode) {
            const auto prune = mini_route_prune_for_visit(route_prune_, chunk_kind_, visit.logical_layer);
            enqueue_packed_decode(layer, rows, input, logits, bias, output, buffers, matrices, planned.failure,
#if defined(__HIPCC__)
                                  router,
#endif
                                  prune, planned.combine_rows, planned.assignment_weights, tail,
                                  {moe_bf16_.span().size(), packed_route_scratch, moe_fp32_.span()});
            return;
        }
        if constexpr (Tail::enabled) throw std::logic_error("Inkling 2 Mini: MoE tail without the packed route");
#if defined(__HIPCC__)
        const std::array projection{Projection{router.data(), kExperts, logits.data()}};
        dense(input.data(), kHiddenWidth, rows, projection);
        using Schedule = moe_core::grouped_microscaled::Schedule;
        const auto schedule = register_decode ? Schedule::register_decode : Schedule::automatic;
        if (weights_.sp3_experts())
            check(enqueue_mini_hip_resident_moe_for<MiniMoeSp3Config>(layer, rows, input, logits, bias, output, buffers,
                                                                      matrices, csr, planned, workspace, stream_,
                                                                      gate_route_tap_));
        else if (format == weight::microscaled::MatrixFormat::affine4)
            check(enqueue_mini_hip_resident_moe_for<MiniMoeAffine4Config>(layer, rows, input, logits, bias, output,
                                                                        buffers, matrices, csr, planned, workspace,
                                                                        stream_, gate_route_tap_));
        else if (weights_.narrow_experts(alternate))
            check(enqueue_mini_hip_resident_moe_for<MiniMoeNarrowConfig>(layer, rows, input, logits, bias, output, buffers,
                                                                         matrices, csr, planned, workspace, stream_,
                                                                         gate_route_tap_, {},
                                                                         integer_moe<MiniMoeNarrowConfig>(layer),
                                                                         schedule));
        else
            check(enqueue_mini_hip_resident_moe(layer, rows, input, logits, bias, output, buffers,
                                                matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                iu4 ? moe_core::grouped_iu4a4::Selection{&iu4_images_[layer]}
                                                    : moe_core::grouped_iu4a4::Selection{}, integer_moe<MiniMoeConfig>(layer),
                                                schedule));
#else
        if (weights_.narrow_experts())
            check(enqueue_mini_cuda_resident_moe_decoded<MiniMoeNarrowConfig>(
                moe_decode_, layer, rows, input, logits, bias, output, buffers, matrices, csr, planned, workspace, stream_,
                gate_route_tap_, activations, moe_schedule_, false, integer_moe<MiniMoeNarrowConfig>(layer),
                block_scaled_decode));
        else
            check(enqueue_mini_cuda_resident_moe_decoded(moe_decode_, layer, rows, input, logits, bias, output, buffers,
                                                         matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                         activations, moe_schedule_,
                                                         chunk_w4a4_, integer_moe<MiniMoeConfig>(layer),
                                                         block_scaled_decode));
#endif
    }
