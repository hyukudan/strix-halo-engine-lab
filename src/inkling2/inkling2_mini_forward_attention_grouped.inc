{
        const auto rows = rows_of(query);
        if (single && single->chunk.rows != rows)
            throw std::invalid_argument("Inkling 2 Mini: incompatible attention chunk");
        if (key.size() != query.size() ||
            value.size() != query.size() || output.size() != query.size())
            throw std::invalid_argument("Inkling 2 Mini: incompatible attention rows");
        auto arena = attention_.span();
        const auto take = [&](unsigned width) {
            const auto elems = std::size_t{max_rows_} * width;
            auto* ptr = arena.data();
            arena = arena.subspan(elems);
            return ptr;
        };
        const MiniProjectionInputs inputs{query.data(), key.data(), value.data()};
        const MiniProjectionWorkspace work{
            take(kKvWidth), take(kKvWidth), take(kKvHeads * kConvTaps), take(kKvHeads * kConvTaps),
            take(kQueryHeads * kRelativeWidth),
            single ? single->state.history[0].data() : nullptr,
            single ? single->state.history[1].data() : nullptr,
            single ? tape_rows(single->state.tape[0]) : nullptr,
            single ? tape_rows(single->state.tape[1]) : nullptr,
        };
        const MiniPreparedAttention prep{
            take(kQueryWidth), take(kKvWidth), take(kKvWidth), take(kQueryHeads * kRelativeExtent),
            take(kQueryHeads), take(kQueryWidth),
        };
        auto* attended = take(kQueryWidth);
        auto* gated = take(kQueryWidth);
#if defined(__HIPCC__)
        // The prefill projections' BF16 operand image: rows x the widest projection input (u16). A moments capture runs
        // without it: the fused output gate (attn_core::PreparedGqaGateImage) stores the gated rows only as that image,
        // and the output-input moments read the FP32 gated rows (the routed entry without an image: same bits).
        auto* const operand_rows = reinterpret_cast<std::uint16_t*>(take(kQueryWidth / 2U));
        const std::span<std::uint16_t> operand_image =
            calibration_ != nullptr ? std::span<std::uint16_t>{}
                                    : std::span<std::uint16_t>(operand_rows, std::size_t{max_rows_} * kQueryWidth);
#endif
        const auto* lag = mini_convolution_layer(lag_weights_.data(), visit);
        auto* failure = flags_.data() + visit.logical_layer;
        [[maybe_unused]] const auto* step = programs_.capture_descriptor();  // HIP split workspaces
        // The one-row step's position, or a captured verify window's first row (its clips take + row).
        const auto* device_position = programs_.capture_position();
        const std::span<const MiniResidentAttentionGroup> visits =
            single ? std::span<const MiniResidentAttentionGroup>(single, 1U) : groups;
        const auto integer_dense = integer_ ? integer_->dense(integer_kind_, visit.physical_layer) : MiniIntegerDenseBinding{};
        const auto* tensor_layer = tensor_weights_ ? &tensor_weights_->layers[visit.physical_layer] : nullptr;
        auto* tensor_workspace = tensor_weights_ ? tensor_weights_->workspace.get() : nullptr;
        auto kv_write = attn_core::bind_prepared_kv_write(visits.front().state.kv, chunk_kind_,
            rows, visits.front().chunk.first_position, failure, !single || single->kv_pages ||
                programs_.active_cohort_lanes() || programs_.active_window_lanes());
        const auto image_of = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            return attn_core::PreparedGqaAttentionRows{
                prep.query + base * kQueryWidth, prep.key + base * kKvWidth, prep.value + base * kKvWidth,
                prep.relative_logits + base * kQueryHeads * kRelativeExtent, prep.sinks + base * kQueryHeads,
                attended + base * kQueryWidth, group.chunk.first_position, group.chunk.rows,
            };
        };
        const auto bind_paged_lanes = [&](std::span<const MiniResidentAttentionGroup> lanes, bool eager = true) {
            return programs_.paged_attention().lanes_for(lanes, paged_attention_group_, lanes.front().paged_first_row,
                rows, route_.attention_rows == 1U, eager, [](const auto& group) { return group.state.kv.pages; });
        };
#if defined(__HIPCC__)
        const auto cache_of = [&](const MiniResidentAttentionGroup& group) {
            const auto& kv = group.state.kv;
            return MiniHipAttentionCache{kv.keys, kv.values, zero_padding_.data(), kv.slots, kv.wrapped};
        };
        const auto key_splits = [&](const auto& window) {
            return attn_core::dense::small_row_key_splits(
                window.first_position, window.count, mini_prepared_gqa_window(visit));
        };
        const auto workspace = [&](unsigned splits) {
            return splits > 1U || step ? attention_partials_.span() : std::span<float>{};
        };
        namespace dense = attn_core::dense;
        const auto attention_wmma = hip_attention_wmma_.for_decode(chunk_kind_ != MiniAppendKind::prefill);
        const auto& front_kv = visits.front().state.kv;
        const bool cohort_capture = programs_.cohort_capturing();
        const bool paged_bf16 = front_kv.pages && front_kv.form == kv::Form::bf16;
        const auto* indirect = programs_.active_window_lanes() ? programs_.active_window_lanes() :
            (programs_.active_cohort_lanes() && (cohort_capture || paged_bf16) ? &*programs_.active_cohort_lanes() : nullptr);
        const auto host_attention_positions = [&] {
            return !step && !device_position && !programs_.active_window_lanes() && !cohort_capture;
        };
        const auto share_kv = [&](const MiniResidentAttentionGroup& group) {
            return share_decode_kv_ && host_attention_positions() && route_.attention_rows == 1U &&
                   group.chunk.rows > 1U && group.chunk.rows <= dense::kMaxCohortDecodeRows;
        };
        // Admit every lane before any preparation writes.
        const auto admit = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto attention = image_of(group, base);
            if (group.state.kv.pages) {
                const bool replay = indirect || (step && device_position);
                if ((!replay && !host_attention_positions()) || !valid_mini_hip_attention_rows(visit, attention))
                    check(hipErrorInvalidValue);
                return;
            }
            if (group.kv_pages) {
                const auto& kv = group.state.kv;
                const auto window = mini_prepared_gqa_window(visit);
                if (!host_attention_positions() || route_.attention_rows != 1U ||
                    !valid_mini_hip_attention_rows(visit, attention) || attention.count == 0U ||
                    attention.count > dense::kMaxCohortDecodeRows ||
                    kv.wrapped || !dense::valid_prepared_bf16_pages({kv.keys, kv.values, *group.kv_pages},
                        attn_core::mask::window_lo(attention.first_position, window),
                        attention.first_position + attention.count, kKvHeads, kHeadWidth))
                    check(hipErrorInvalidValue);
            }
            const auto splits = key_splits(attention);
            if (!can_enqueue_mini_hip_attention(visit, attention, cache_of(group), failure,
                                                workspace(splits).size(), splits))
                check(hipErrorInvalidValue);
        };
        const auto sp4_split_k = integer_kind_ != MiniAppendKind::prefill
            ? core::Sp4SplitKWorkspace{weights_.sp4_split_k_units(), sp4_split_k_partials_.span()}
            : core::Sp4SplitKWorkspace{};
        const detail::MiniResidentGqaBackend<detail::MiniPreparedHipA4w4<detail::MiniPreparedHipImageBackend>> adapter{
            {{{{stream_}, prepared_round_fold_,
                dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_), dense_policy_,
                programs_.packs_resident_verify_dense()},
                operand_image},
                 chunk_a4w4_ ? &a4w4_ : nullptr},
            gate_order_null_ ? &null_applications_ : nullptr, lowbit_arithmetic_, integer_dense,
            tensor_layer, tensor_workspace, sp4_split_k,
            compact_weight_format() == serve::ResidentCompactWeights::sp4_dense};
        const auto prepare_with = [&](const auto& body) { return body(adapter); };
        auto* operand_failure = failure;
        const auto launch_group = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto cache = cache_of(group);
            if (group.kv_pages)
                return dense::append_prepared_bf16_cohort<detail::MiniHipAttentionPolicy, true, true>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image_of(group, base), cache,
                    failure, stream_, attention_partials_.span(), {cache.keys, cache.values, *group.kv_pages}, attention_wmma);
            if (!group.state.kv.pages && share_kv(group))
                return dense::append_prepared_bf16_cohort<detail::MiniHipAttentionPolicy, true>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image_of(group, base), cache,
                    failure, stream_, attention_partials_.span(), {}, attention_wmma);
            const auto launch = [&](const auto& window) {
                const auto window_splits = key_splits(window);
                if (group.state.kv.pages)
                    return enqueue_mini_hip_paged_attention(visit, window, cache, group.state.kv,
                        failure, stream_, workspace(window_splits), window_splits, device_position, kv_write.written, attention_wmma);
                return enqueue_mini_hip_attention<true>(visit, window, cache, failure, stream_,
                    workspace(window_splits), window_splits, device_position, kv_write.written, attention_wmma);
            };
            // A window changes the key tile limits and, on HIP, the Split-K
            // partition. Use each query's decode geometry in verification.
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Keep the decode attention geometry for every query in a mixed
        // window. The shared lane launcher validates the ring for each slot.
        const bool decode_lanes = !single && !step && std::ranges::all_of(groups, [](const auto& group) {
            return group.chunk.rows == 1U && !group.kv_pages && !group.state.kv.pages;
        });
        const bool verify_lanes = !step && route_.attention_rows == 1U &&
            rows > 1U && (rows <= attn_core::dense::kMaxPreparedBf16Lanes || (wide_served_rows_ && !single)) &&
            (!single || verify_lanes_) &&
            std::ranges::none_of(visits, [&](const auto& group) { return group.kv_pages || group.state.kv.pages || share_kv(group); });
        const auto launch_lanes = [&] {
            lanes_.clear();
            for (const auto& group : visits) {
                const auto& kv = group.state.kv;
                for (unsigned row = 0; row < group.chunk.rows; ++row)
                    lanes_.push_back({kv.keys, kv.values, group.chunk.first_position + row,
                                      kv.slots, kv.wrapped ? 1U : 0U});
            }
            auto image = image_of(visits.front(), 0U);
            image.count = rows;
            return attn_core::dense::append_prepared_bf16_lanes<detail::MiniHipAttentionPolicy>(
                kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image, lanes_, zero_padding_.data(),
                failure, stream_, attention_partials_.span(), attention_wmma);
        };
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            const auto paged = bind_paged_lanes(lanes, !indirect);
            if (indirect && !paged.device.lanes) {
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                if (kv.pages) {
                    const unsigned window = mini_prepared_gqa_window(visit);
                    unsigned eager_splits = 0U;
                    if (host_attention_positions()) {
                        for (const auto& group : lanes) {
                            const auto last = group.chunk.first_position + group.chunk.rows - 1U;
                            eager_splits = std::max(eager_splits, dense::lane_key_splits(last, window));
                        }
                    }
                    check(dense::append_prepared_paged_step_lanes<detail::MiniHipAttentionPolicy>(
                        kKvHeads, window, kRelativeExtent, packed,
                        dense::PreparedPagedStepLanes{indirect->lanes, indirect->plane(kResidentLaneKeys, kv.pages.blocks),
                            kv.pages, kv.slots, kv.wrapped},
                        kv.form, zero_padding_.data(), failure, stream_, attention_partials_.span(), eager_splits, attention_wmma));
                    return;
                }
                check(attn_core::dense::append_prepared_bf16_step_lanes<detail::MiniHipAttentionPolicy>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, packed,
                    {indirect->lanes, indirect->plane(kResidentLaneKeys, kv.keys), indirect->plane(kResidentLaneValues, kv.values),
                     kv.slots, kv.wrapped}, zero_padding_.data(), failure, stream_, attention_partials_.span(), 0U, attention_wmma));
                return;
            }
            if (!paged.host.empty()) {
                auto image = image_of(lanes.front(), 0U);
                image.count = rows;
                check(enqueue_mini_hip_paged_lanes(visit, image, cache_of(lanes.front()), paged.host,
                    lanes.front().state.kv.form, failure, stream_, attention_partials_.span(), paged.device, attention_wmma));
                return;
            }
            if (decode_lanes || verify_lanes) {
                check(launch_lanes());
                return;
            }
            std::size_t base = 0;
            for (const auto& group : lanes) {
                check(launch_group(group, base));
                base += group.chunk.rows;
            }
        };
#else
        const auto admit = [](const MiniResidentAttentionGroup& group, std::size_t) {
            if (group.kv_pages) throw std::invalid_argument("Inkling 2 Mini: use the CUDA paged attention program");
        };
        // Producer-backed operands: the attention inputs are rmsnorm_bf16 rows and the output projection reads the
        // BF16 gated product, so the linears declare bf16_exact (one plane, same bits) where the staged attention
        // weights are certified (finite, ranges kept finite); otherwise they keep FP32 operands (three planes).
        auto native = attention_operand_backend();
        std::optional<detail::MiniE4m3Prefill> fp8_plan;
        if (prompt_fp8_chunk()) {
            if (integer_dense)
                throw std::invalid_argument("Inkling 2 Mini: the prompt FP8 and integer dense projection measurements are exclusive");
            fp8_plan.emplace(detail::MiniE4m3Prefill{
                attn_core::kPromptFp8Qualification,
                std::span(prompt_fp8_->bindings[visit.physical_layer]).first(
                    prompt_fp8_attention_ ? attn_core::kPromptFp8AttentionRoles.size() : attn_core::kPromptFp8Roles.size()),
                prompt_fp8_->activation, 2U, max_rows_, prompt_fp8_->max_width});
            native.e4m3 = &*fp8_plan;
        }
        const detail::MiniResidentGqaBackend<> adapter{native, gate_order_null_ ? &null_applications_ : nullptr,
                                                       kMiniLowBitArithmetic, integer_dense, tensor_layer, tensor_workspace};
        // One-row decode over native BF16 weights with a rows profile issues the
        // projection groups as one grouped rows call before preparation consumes the images.
        // Resident Q8_0 weights use the plain adapter.
        const auto prepare_with = [&](const auto& body) {
            if (rows_profile_ && rows == 1U && !lowbit_chunk() && !integer_dense && !tensor_layer) {
                const detail::MiniResidentGqaBackend<detail::MiniPreparedCudaProjectionBatch> batch{
                    {native, rows, *rows_profile_,
                     rows_split_scratch_ ? rows_split_scratch_->span() : std::span<float>{}}, adapter.null_applications};
                return body(batch);
            }
            return body(adapter);
        };
        unsigned* operand_failure = nullptr;  // CUDA validates with the append.
        const ResidentCohortLanes* cohort = programs_.active_cohort_lanes() ? &*programs_.active_cohort_lanes() : nullptr;
        if (cohort && device_position) throw std::logic_error("Inkling 2 Mini: lane mode inside a one-row step capture");
        const auto launch_group = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto launch = [&](const auto& window) {
                return enqueue_mini_cuda_attention(visit, window, group.state.kv, stream_,
                                                   cuda_core::FlashPipe::pad2, failure, device_position, kv_write.written);
            };
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Several one-row windows at host positions (cohort decode): every lane's window goes into one
        // lane-batched append with exactly the arguments of its own launch above (same bits per row,
        // independent of the other lanes). Multi-row windows and device-position steps keep the
        // per-window launch.
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            const auto* replay = programs_.active_window_lanes() ? programs_.active_window_lanes() : cohort;
            if (replay) {
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                if (kv.pages) {
                    const attn::PagedStepLanes page_lanes{replay->lanes, replay->plane(kResidentLaneKeys, kv.pages.blocks),
                        kv.pages, 0U, rows};
                    check(enqueue_mini_cuda_paged_step_lanes(visit, packed, kv, page_lanes, stream_, failure));
                    return;
                }
                const cuda_core::PreparedBf16StepLanes step_lanes{replay->lanes, replay->plane(kResidentLaneKeys, kv.keys),
                    replay->plane(kResidentLaneValues, kv.values), kv.slots, kv.wrapped ? 1U : 0U,
                    step_attention_split_.launch()};
                check(enqueue_mini_cuda_attention_step_lanes(visit, packed, step_lanes, stream_, failure));
                return;
            }
            if (const auto paged = bind_paged_lanes(lanes); !paged.host.empty()) {
                auto image = image_of(lanes.front(), 0U);
                image.count = rows;
                check(enqueue_mini_cuda_paged_lanes(visit, image, lanes.front().state.kv, paged.host,
                                                   stream_, failure, paged.device, packed_paged_attention_.partials()));
                return;
            }
            if (lanes.front().state.kv.pages || lanes.front().state.kv.form != kv::Form::bf16 || lanes.front().state.kv.host_keys) {
                std::size_t base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
                return;
            }
            lane_scratch_.clear();
            bool one_row = device_position == nullptr;
            std::size_t base = 0;
            for (const auto& group : lanes) {
                check(attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                    image_of(group, base), route_.attention_rows, adapter.success, [&](const auto& window) {
                        one_row = one_row && window.count == 1U;
                        const auto& kv = group.state.kv;
                        lane_scratch_.push_back({kv.keys, kv.values, window.first_position, kv.slots,
                                                 kv.wrapped ? 1U : 0U});
                        return adapter.success;
                    }));
                base += group.chunk.rows;
            }
            if (!one_row || lane_scratch_.size() < 2U) {
                base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
                return;
            }
            auto packed = image_of(lanes.front(), 0U);
            packed.count = static_cast<unsigned>(base);
            check(enqueue_mini_cuda_attention_lanes(visit, packed, lane_scratch_, stream_, failure));
        };
#endif
        prep_groups_.clear();
        if (!single) {
            for (const auto& group : groups)
                prep_groups_.push_back({group.chunk.first_position, group.chunk.rows,
                                        group.state.history[0].data(), group.state.history[1].data(),
                                        tape_rows(group.state.tape[0]), tape_rows(group.state.tape[1])});
        }
#if defined(__HIPCC__)
        const auto* cohort = programs_.active_cohort_lanes() ? &*programs_.active_cohort_lanes() : nullptr;
#endif
        std::optional<attn_core::PreparedGqaStepLanes> prep_step;
        if (cohort) {
            const auto& front = visits.front().state;
            prep_step = attn_core::PreparedGqaStepLanes{cohort->lanes,
                cohort->plane(kResidentLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::key)].data()),
                cohort->plane(kResidentLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::value)].data()),
                cohort->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::key)),
                cohort->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::value))};
        }
        const attn_core::PreparedGqaStepLanes* prep_lanes = prep_step ? &*prep_step : nullptr;
        const auto enqueue = [&](const auto& weights) {
            {
                std::size_t base = 0;
                for (const auto& group : visits) {
                    admit(group, base);
                    base += group.chunk.rows;
                }
            }
            const auto prepare = [&](const auto& backend) {
                return attn_core::enqueue_prepared_gqa<MiniPreparedGqaShape>(
                    backend, is_full_attention(visit.physical_layer), single ? single->chunk.first_position : 0U,
                    rows, inputs, weights, work, prep, operand_failure, device_position, prep_groups_, prep_lanes,
                    &kv_write);
            };
#if defined(__HIPCC__)
            // Both solo and grouped prefill can skip the relative-bias image.
            // Admit every sequence before dropping the image producer.
            const auto* bias_weights =
                attn_core::detail::bf16_projection(weights.projection(MiniAttentionProjection::relative_bias));
            // The single route keeps paged BF16 KV (the flash reads the pages); the grouped batch needs linear KV.
            const auto can_project = [&](const auto& group) {
                return group.state.kv.form == kv::Form::bf16 && route_.attention_rows >= group.chunk.rows &&
                    mini_hip_bias_in_attention(group.chunk.rows, key_splits(image_of(group, 0U)), device_position,
                                               work.relative_features, bias_weights);
            };
            const bool projected_group = !single && packed_prompt_projections_ && host_attention_positions() &&
                                         std::ranges::all_of(groups, [&](const auto& group) {
                                             return !group.kv_pages && !group.state.kv.pages && can_project(group);
                                         });
            if (!adapter.null_applications && ((single && can_project(*single)) || projected_group)) {
                const detail::MiniResidentGqaBackend<detail::MiniPreparedHipA4w4<detail::MiniPreparedHipImageProjectedBackend>>
                    projected{{{{{{stream_}, prepared_round_fold_}, operand_image}}, chunk_a4w4_ ? &a4w4_ : nullptr}, nullptr,
                              lowbit_arithmetic_, integer_dense, tensor_layer, tensor_workspace, sp4_split_k,
                              adapter.sp4_batched};
                check(prepare(projected));
                if (single) {
                    check(enqueue_mini_hip_attention_projected<true>(visit, image_of(*single, 0U), cache_of(*single),
                        work.relative_features, bias_weights, failure, stream_, single->state.kv.pages));
                } else {
                    std::array<dense::PreparedBf16PrefillGroup, dense::kMaxPreparedBf16Lanes> batch;
                    std::size_t base = 0U, count = 0U;
                    const auto launch = [&] {
                        check(dense::append_prepared_bf16_projected_groups<detail::MiniHipAttentionProjectedPolicy, true>(
                            kKvHeads, mini_prepared_gqa_window(visit), std::span(batch).first(count), failure, stream_));
                        count = 0U;
                    };
                    for (const auto& group : groups) {
                        const auto* features = work.relative_features + base * kQueryHeads * kRelativeWidth;
                        batch[count++] = {image_of(group, base), cache_of(group),
                            {features, bias_weights, kQueryHeads, kRelativeExtent}};
                        base += group.chunk.rows;
                        if (count == batch.size()) launch();
                    }
                    if (count != 0U) launch();
                }
            } else
#else
            // A single multi-row prompt chunk in one window projects the relative bias inside the CUDA flash (lever
            // inkling2-mini-attn-projected-bias@1, off by default until its identity receipt): the prepare stage skips
            // the image and its producer, the flash computes the same logits and raises the same flag
            // (cuda_core::PreparedBf16Projection). The null-order count needs the image producer and lane mode
            // resolves positions on the device, so both keep the image route. The whole projected append is prepared
            // ONCE, BEFORE the image producer is dropped (prepare_mini_cuda_attention_projected): a declined value
            // (e.g. the dynamic shared memory of the 1024-column projection above the device opt-in) keeps the image
            // route, any other status is a real error, and the admitted value is the one submitted after the
            // preparation of q / k / v, with no second admission.
            const auto* bias_weights =
                attn_core::detail::bf16_projection(weights.projection(MiniAttentionProjection::relative_bias));
            bool projected_route = attention_projected_bias_ && single && !single->state.kv.pages && !cohort && !adapter.null_applications &&
                                   route_.attention_rows >= rows &&
                                   mini_cuda_bias_in_attention(rows, device_position, work.relative_features, bias_weights);
            if (projected_route) {
                auto ran = MiniCudaAttentionRoute::image;
                check(dispatch_mini_cuda_attention(
                    visit, image_of(*single, 0U), single->state.kv, work.relative_features, bias_weights, failure, stream_,
                    [&] {
                        const detail::MiniResidentGqaBackend<detail::MiniPreparedCudaProjectedBackend> projected{
                            {native}, nullptr, kMiniLowBitArithmetic, integer_dense, tensor_layer, tensor_workspace};
                        return prepare(projected);
                    },
                    [&] {
                        check(prepare_with(prepare));
                        launch_visits(visits);
                        return cudaSuccess;
                    },
                    ran));
                if (ran == MiniCudaAttentionRoute::projected) ++projected_dispatches_;
            } else
#endif
            {
                check(prepare_with(prepare));
                launch_visits(visits);
            }
            if (single) {
                // A taped (staged verify) chunk keeps its raw K/V rows, the inputs of the two KV convolutions
                // (verify rows lever: the shared session tape is bound only then).
                const auto kv_rows = std::size_t{rows} * kKvWidth;
                if (const auto key_tape = single->state.tape[0]; !key_tape.empty())
                    copy(std::span<const float>(work.raw_keys, kv_rows), key_tape);
                if (const auto value_tape = single->state.tape[1]; !value_tape.empty())
                    copy(std::span<const float>(work.raw_values, kv_rows), value_tape);
#if defined(__HIPCC__)
                // The history stores the BF16-rounded K/V inputs. Without the round fold the stage rounds raw_keys /
                // raw_values in place before the convolution (the tape copied rounded rows); with the fold the
                // convolution rounds its inputs on the fly and the raw rows stay FP32, so the tape takes the same
                // round here and a partial commit restores the history the replayed rows would leave.
                if (prepared_round_fold_) {
                    for (const auto tape : {single->state.tape[0], single->state.tape[1]})
                        if (!tape.empty()) check(adapter.round(tape.data(), kv_rows));
                }
#endif
            }
#if defined(__HIPCC__)
            // attention_tail(): the output stage, its round, the post convolution and the residual add as one launch
            // where enqueue_prepared_gqa_output_tail admits the call; otherwise the incumbent stage below.
            std::optional<hipError_t> tailed;
            if (attention_tail_ && single && rows == 1U && !tensor_layer)
                tailed = attn_core::enqueue_prepared_gqa_output_tail<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                    gated, output.data(), weights.output_row_bytes, *attention_tail_);
            if (tailed) {
                check(*tailed);
                attention_tail_ran_ = true;
            } else
#endif
            check(attn_core::enqueue_prepared_gqa_output<MiniPreparedGqaShape>(
                adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                gated, output.data(), weights.output_row_bytes));
            if (auto* moments = calibration_moments(); moments && single) {
                weight::calib::InputMoments* const target =
                    &mini_calibration_input(*moments, MiniCalibrationInput::output, visit.physical_layer);
                capture_calibration(gated, rows, std::span(&target, 1U));
            }
        };
        if (tensor_layer) {
            enqueue(tensor_weights_->attention(weights_, visit, lag));
        } else if (weights_.compact() && lowbit_chunk() && !integer_dense) {
            auto weights = weights_.compact_attention(visit.physical_layer);
            weights.key_convolution = lag;
            weights.value_convolution = lag + kKvWidth * kConvTaps;
            enqueue(weights);
        } else {
            enqueue(mini_device_projection_weights(weights_, visit, lag));
        }
    }
