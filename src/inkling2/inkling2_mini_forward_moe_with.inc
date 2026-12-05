{
        if (cold_load_) cold_load_(visit.physical_layer);
        namespace route = moe_core::device_grouped;
        const auto rows = rows_of(input);
        // Descriptors launched for this chunk: the 64-row plan bound where STRIX_MOE_CUDA_PLAN_TILE cuts it (CUDA only).
        const auto count = kBackendHip ? route::tile_bound(rows, kExpertsPerToken, kExperts, Moe::rows_per_tile)
                                       : moe_core::grouped_plan_tile::chunk_capacity(moe_core::grouped_plan_tile::process_mode(),
                                             rows, kExpertsPerToken, kExperts, Moe::rows_per_tile);
        const auto assignments = std::size_t{max_rows_} * kExpertsPerToken;
        auto bits = route_data_->span();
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
            values.last(assignments).data(), combine, descriptors_->data(), descriptors_->data() + tiles_,
            tile_count, flags_.data() + kLogicalVisits + visit.logical_layer * route_flag_rows_, block_scaled_decode ? tiles_ : count,
            route::prefill_publication(chunk_kind_ == MiniAppendKind::prefill),
        };
        const auto router = weights_.bf16(mini_layer_parameter(layer, "mlp.gate.weight"));
        const auto bias = weights_.f32(mini_layer_parameter(layer, "mlp.gate.bias"));
#if !defined(__HIPCC__)
        check(serve::enqueue_resident_cuda_router(dense_policy_, chunk_kind_,
            {router.data(), cuda_core::WeightFormat::bf16, kExperts, kHiddenWidth},
            rows, input, logits, stream_, enqueue_mini_cuda_router_logits, core::Bf16Operand::bf16_exact));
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
        if (block_scaled_decode) workspace.small_m = small_m_workspace();
#endif
        const MiniMoeResidentRouteBuffers buffers{{ids, assignments}, {status, max_rows_},
                                                  route_scratch_.span(), route_weights};
        const bool alternate = expert_route_.alternate(integer_kind_);
        const auto format = weights_.expert_format(layer, alternate);
        const auto image_layer = layer + (alternate ? kPhysicalLayers : 0U);
        const auto matrices = matrices_.span().subspan(std::size_t{image_layer} * kExperts, kExperts);
        const bool decode = integer_kind_ == MiniAppendKind::decode;
        const bool prefill_phase = chunk_kind_ == MiniAppendKind::prefill;
        const bool incumbent_grouped = block_scaled_decode ||
            wide_grouped_decode_.admits_target(rows, format, decode, prefill_phase);
#if defined(__HIPCC__)
        if (sparse_pretile_) workspace.sparse_pretile = sparse_pretile_->view(image_layer);
        const auto program = mini_grouped::bind_pretile_program<MiniMoeConfig>(
            moe_core::grouped_microscaled::hip_target_schedule(incumbent_grouped, wide_grouped_decode_.register_wmma),
            rows, format, workspace, wide_grouped_decode_, prefill_phase,
            iu4 || (wide_grouped_decode_.hip_fp16 && route_prune_) || (integer_ && integer_->moe_active(integer_kind_)));
        const auto schedule = program.schedule;
        const bool grouped_decode = incumbent_grouped || program.fp16();
        workspace.arithmetic = program.arithmetic;
        wide_grouped_width_receipt_.observe(wide_grouped_decode_, rows, decode, prefill_phase,
                                            route_.packed_moe, grouped_decode, program.fp16());
#else
        const bool grouped_decode = incumbent_grouped;
        if (!block_scaled_decode && !prefill_phase)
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
            const auto packed = [&](const auto& packed_tail) {
                enqueue_packed_decode(layer, rows, input, logits, bias, output, buffers, matrices, planned.failure,
#if defined(__HIPCC__)
                                      router,
#endif
                                      prune, planned.combine_rows, planned.assignment_weights, packed_tail,
                                      {moe_bf16_.span().size(), packed_route_scratch, moe_fp32_.span()});
            };
#if defined(__HIPCC__)
            // The R1 tail only on the route moe_tail_enabled admitted it for; else the caller's nodes run.
            if constexpr (Tail::enabled) {
                if (!packed_moe_tail()) {
                    packed(moe_core::r1_tail::NoTail{});
                    return;
                }
                if (moe_tail_done_) *moe_tail_done_ = true;
            }
#endif
            packed(tail);
            return;
        }
#if defined(__HIPCC__)
        if constexpr (std::is_same_v<Tail, moe_core::grouped_microscaled::DownTail>) {
            workspace.down_tail = &tail;
            workspace.down_tail_done = moe_tail_done_;
        } else if constexpr (Tail::enabled) {
            throw std::logic_error("Inkling 2 Mini: MoE tail without the packed route");
        }
#else
        if constexpr (Tail::enabled) throw std::logic_error("Inkling 2 Mini: MoE tail without the packed route");
#endif
#if defined(__HIPCC__)
        if (moe_core::grouped_microscaled::pretile_descriptor_rows(schedule) != 0U)
            planned.tile_capacity = tiles_;
        const MiniGroupedRoute grouped_route{schedule, rows, input.data(), router.data(), logits.data(), bias.data(),
                                             buffers.ids.data(), buffers.weights.data(), buffers.status.data(),
                                             planned.failure, dense_policy_.hip_fused_router(),
                                             route_ksplit_ ? moe_core::RouteProjection::cta_per_expert
                                                 : moe_core::RouteProjection::wave_per_expert};
        // Deferred: the resident route hook launches it (with the sparse plan as its epilogue when admitted).
        const bool defer_route = MiniGroupedRoute::enabled() && !gate_route_tap_ && !weights_.sp3_experts() &&
            format != weight::microscaled::MatrixFormat::affine4 && grouped_route.admits();
        const auto fused_route = defer_route ? std::optional<hipError_t>{hipSuccess}
                                             : grouped_route.enqueue(stream_);
        if (fused_route) {
            check(*fused_route);
        } else {
            const std::array projection{Projection{router.data(), kExperts, logits.data()}};
            dense(input.data(), kHiddenWidth, rows, projection);
        }
        if (grouped_decode && register_scales_) workspace.register_scales = register_scales_->view(image_layer);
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
                                                                         schedule, fused_route.has_value(),
                                                                         defer_route ? &grouped_route : nullptr));
        else
            check(enqueue_mini_hip_resident_moe(layer, rows, input, logits, bias, output, buffers,
                                                matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                iu4 ? moe_core::grouped_iu4a4::Selection{&iu4_images_[layer]}
                                                    : moe_core::grouped_iu4a4::Selection{}, integer_moe<MiniMoeConfig>(layer),
                                                schedule, fused_route.has_value(),
                                                defer_route ? &grouped_route : nullptr));
#else
        // BF16 tile panel (STRIX_CUDA_MOE_BF16_PANEL=1, default off; moe_core grouped_dispatch bf16_panel_descriptor_rows):
        // FAST decode / verify chunks on BF16 operands re-cut the plan by the mean rows per expert; same bits. The re-cut
        // needs the whole descriptor reservation (as the block-scaled and HIP pretile cuts take it).
        const bool bf16_panel = !block_scaled_decode && chunk_kind_ != MiniAppendKind::prefill &&
            dense_policy_.arithmetic.cuda_fast() && moe_core::grouped_dispatch::bf16_panel_requested();
        if (bf16_panel) planned.tile_capacity = tiles_;
        if (weights_.narrow_experts())
            check(enqueue_mini_cuda_resident_moe_decoded<MiniMoeNarrowConfig>(
                moe_decode_, layer, rows, input, logits, bias, output, buffers, matrices, csr, planned, workspace, stream_,
                gate_route_tap_, activations, moe_schedule_, false, integer_moe<MiniMoeNarrowConfig>(layer),
                block_scaled_decode, narrow_decode_expert_tiles_, bf16_panel));
        else
            check(enqueue_mini_cuda_resident_moe_decoded(moe_decode_, layer, rows, input, logits, bias, output, buffers,
                                                         matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                         activations, moe_schedule_,
                                                         chunk_w4a4_ && !dense_policy_.arithmetic.cuda_fast(),
                                                         integer_moe<MiniMoeConfig>(layer),
                                                         block_scaled_decode, narrow_decode_expert_tiles_, bf16_panel));
#endif
    }
