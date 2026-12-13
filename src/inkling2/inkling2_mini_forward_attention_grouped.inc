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
        auto* failure = active_flags().data() + visit.logical_layer;
        [[maybe_unused]] const auto* step = programs_.capture_descriptor();  // HIP split workspaces
        // The one-row step's position, or a captured verify window's first row (its clips take + row).
        const auto* device_position = programs_.capture_position();
        const std::span<const MiniResidentAttentionGroup> visits =
            single ? std::span<const MiniResidentAttentionGroup>(single, 1U) : groups;
        const auto integer_dense = integer_ ? integer_->dense(integer_kind_, visit.physical_layer) : MiniIntegerDenseBinding{};
        const auto* tensor_layer = attention_weights_.use_tensor() ? &tensor_weights_->layers[visit.physical_layer] : nullptr;
        auto* tensor_workspace = tensor_layer ? &tensor_weights_->workspaces->attention : nullptr;
#if defined(__HIPCC__)
        constexpr bool row_split = false;
#else
        const bool row_split = step_attention_split_.row_split() && chunk_kind_ != MiniAppendKind::prefill;
#endif
        auto kv_write = attn_core::bind_prepared_kv_write(visits.front().state.kv, kHeadWidth, chunk_kind_,
            rows, visits.front().chunk.first_position, failure, row_split || !single || single->kv_pages ||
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
        const ResidentCohortLanes* window_prologue = nullptr;
#if defined(__HIPCC__)
        const unsigned fixed_chunk = attn_core::dense::fixed_identity_chunk_keys();
        const auto cache_of = [&](const MiniResidentAttentionGroup& group) {
            const auto& kv = group.state.kv;
            return MiniHipAttentionCache{kv.keys, kv.values, zero_padding_.data(), kv.slots, kv.wrapped};
        };
        // Fixed identity (attention-partition-fixed/v2): prompt rows keep one pass; generated rows ask for >= 2 splits,
        // which binds them to the lane kernels with their own-row partition (try_launch_prepared_fixed_rows).
        const auto key_splits = [&](const auto& window) {
            if (fixed_chunk != 0U && chunk_kind_ == MiniAppendKind::prefill) return 1U;
            const auto splits = attn_core::dense::small_row_key_splits(
                window.first_position, window.count, mini_prepared_gqa_window(visit), fixed_chunk);
            return fixed_chunk != 0U && window.count <= attn_core::dense::kKeySplitMaxRows && splits < 2U ? 2U : splits;
        };
        const auto workspace = [&](unsigned splits) {
            return splits > 1U || step ? attention_partials_.span() : std::span<float>{};
        };
        namespace dense = attn_core::dense;
        const auto* cohort = programs_.active_cohort_lanes() ? &*programs_.active_cohort_lanes() : nullptr;
        // The replayed-window K/V append (attn_core::PreparedGqaWindowAppend) has no HIP lane-store backend:
        // window_prologue stays nullptr here.
        // Fixed identity: generated rows take one kernel form at every width (packed decode flash, own-row partition):
        // no packed WMMA decode (its crossover and panels follow the neighbouring rows). The shared-KV and paged cohort
        // launchers run that same packed kernel, so they stay bound while packed decode is on (the default).
        const bool fixed_packed = fixed_chunk == 0U || dense::packed_hip_decode_attention_enabled();
        // One live request per visit group: the sequence-route split planner binds only for a single request.
        // Prompt chunks: the planner's sequence route admits at most kKeySplitMaxRows (16) rows, the same bound below
        // which a chunk takes the decode policy (mini_hip_prefill_rows); a prompt chunk of 1..16 rows of one request
        // (a remainder) therefore takes the fill in FAST, longer chunks keep the prefill policy and never see it.
        // Under the TURBO prefill route every prompt row takes that route instead (turbo_prompt below). A change of
        // kKeySplitMaxRows moves both bounds together.
        const auto attention_wmma = (fixed_chunk != 0U
            ? decltype(hip_attention_wmma_.for_decode(false, false)){}
            : hip_attention_wmma_.for_decode(chunk_kind_ != MiniAppendKind::prefill, cohort && cohort->independent_queries))
            .for_step(static_cast<unsigned>(visits.size()));
        const auto& front_kv = visits.front().state.kv;
        const bool cohort_capture = programs_.cohort_capturing();
        const bool paged_bf16 = front_kv.pages && front_kv.form == kv::Form::bf16;
        const auto* indirect = programs_.active_window_lanes() ? programs_.active_window_lanes() :
            (cohort_capture || paged_bf16 ? cohort : nullptr);
        const auto host_attention_positions = [&] {
            return !step && !device_position && !programs_.active_window_lanes() && !cohort_capture;
        };
        const auto share_kv = [&](const MiniResidentAttentionGroup& group) {
            return share_decode_kv_ && fixed_packed && host_attention_positions() && route_.attention_rows == 1U &&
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
                if (!fixed_packed || !host_attention_positions() || route_.attention_rows != 1U ||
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
        auto* columns = chunk_kind_ == serve::ResidentAppendKind::prefill ? nullptr : attention_columns_;
        if (columns && (integer_dense || tensor_layer || chunk_a4w4_ || gate_order_null_))
            throw std::invalid_argument("attention columns require native BF16");
        const detail::MiniResidentGqaBackend<detail::MiniPreparedHipA4w4<detail::MiniPreparedHipImageBackend>> adapter{
            {{{{stream_}, prepared_round_fold_,
                controller_rows().packed_decode,
                dense_policy_.for_dense_pass(chunk_kind_ == serve::ResidentAppendKind::verify),
                programs_.packs_resident_verify_dense()},
                operand_image},
                 chunk_a4w4_ ? &a4w4_ : nullptr},
            gate_order_null_ ? &null_applications_ : nullptr, lowbit_arithmetic_, integer_dense,
            tensor_layer, tensor_workspace, sp4_split_k, columns, split_kv_};
        const auto prepare_with = [&](const auto& body) { return body(adapter); };
        dense::PreparedHeadRange groups_to_read{};
        if (columns && columns->policy.heads) {
            const auto part = dist::lockstep::split_heads(kKvHeads, columns->rank());
            groups_to_read = {part.first, part.count};
        }
        auto* operand_failure = failure;
        // The one-row step's epilogue (STRIX_HIP_STEP_EPILOGUE, default on): the output gate as the attention output
        // store's epilogue and the split merge inside the flash (no gate and no combine launch); the output stage then
        // skips its gate launch (pregated). Same bits as the separate launches.
        std::optional<attn_core::dense::PreparedBf16StepEpilogue> step_epilogue;
        if (step_epilogue_switch_ && single && rows == 1U && device_position && !tensor_layer)
            step_epilogue = attn_core::dense::PreparedBf16StepEpilogue{prep.gate_logits, gated,
                                                                       step_merge_tickets_.data()};
        // The one-row glue as the attention step's prologue (STRIX_HIP_STEP_PROLOGUE=1, default off, with the epilogue):
        // the preparation defers the grouped glue launch (attn_core::PreparedGqaGlueDeferral); the step clips into
        // step_query_ / step_relative_ (the raw projections stay) and owns the K/V chain and store. Same bits.
        attn_core::PreparedGqaGlueDeferral glue_deferral{step_query_.data(), step_relative_.data()};
        bool glue_consumed = false;
        if (step_epilogue) step_epilogue->groups = groups_to_read;
        if (step_epilogue && !groups_to_read.count && step_prologue_switch_ && !single->kv_pages && !single->state.kv.pages &&
            !adapter.null_applications)
            kv_write.glue_deferral = &glue_deferral;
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
            // Prompt rows take the TURBO prefill route (when bound) at every window height, generated rows never.
            const auto turbo_rows = chunk_kind_ == MiniAppendKind::prefill ? detail::MiniTurboPrefillRows::prompt
                                                                         : detail::MiniTurboPrefillRows::generated;
            const auto launch = [&](const auto& window) {
                const auto window_splits = key_splits(window);
                if (group.state.kv.pages)
                    return enqueue_mini_hip_paged_attention(visit, window, cache, group.state.kv,
                        failure, stream_, workspace(window_splits), window_splits, device_position, kv_write.written,
                        attention_wmma, turbo_rows);
                auto* const epilogue = step_epilogue && window.count == 1U ? &*step_epilogue : nullptr;
                auto attention_rows = window;
                if (epilogue && glue_deferral.deferred && !glue_consumed) {
                    attention_rows.queries = glue_deferral.glue.query_out;
                    epilogue->glue = &glue_deferral.glue;
                    epilogue->glue_wide = glue_deferral.glue.relative_image &&
                                          attn_core::prepared_gqa_glue_wide<MiniPreparedGqaShape>(glue_deferral.glue);
                    glue_consumed = true;
                }
                return enqueue_mini_hip_attention<true>(visit, attention_rows, cache, failure, stream_,
                    workspace(window_splits), window_splits, device_position, kv_write.written, attention_wmma,
                    turbo_rows, epilogue);
            };
            // A window changes the key tile limits and, on HIP, the Split-K
            // partition. Use each query's decode geometry in verification.
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Keep the decode attention geometry for every query in a mixed
        // window. The shared lane launcher validates the ring for each slot.
        // Prompt rows under the TURBO prefill route take it per group at every height (launch_group), never a lanes
        // kernel: the lanes forms follow the pass composition, which the scheduler picks.
        const bool turbo_prompt = chunk_kind_ == MiniAppendKind::prefill && attn_core::turbo_prefill::enabled();
        const bool decode_lanes = !single && !step && !turbo_prompt && std::ranges::all_of(groups, [](const auto& group) {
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
        // Prologue lane append (STRIX_SERVE_PREPARED_GQA_HIP_LANE_APPEND): a captured cohort over contiguous BF16
        // caches runs its attention as step lanes on the cohort's own lane view, the view the prologue reads; the
        // cohort owns one slot per request, and the binder admits the ring. Every other route keeps its own store.
        const bool lane_append = cohort && indirect == cohort && !front_kv.pages &&
            attn_core::prepared_gqa_prologue_enabled() && attn_core::prepared_gqa_hip_lane_append_enabled() &&
            std::ranges::none_of(visits, [](const auto& group) { return group.kv_pages || group.state.kv.pages; });
        if (lane_append)
            kv_write.prologue_lanes = attn_core::bind_prepared_gqa_hip_cache_lanes(front_kv, *cohort, rows,
                mini_prepared_gqa_window(visit), failure, true);
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            const auto per_group = [&] {
                std::size_t base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
            };
            if (turbo_prompt && !step && !device_position) {
                per_group();
                return;
            }
            const auto paged = bind_paged_lanes(lanes, !indirect);
            // Single write: only the contiguous step-lane branch below consumes the prologue's published store.
            const bool stored = kv_write.prologue_lanes.slots != 0U && kv_write.written;
            if (stored && (!indirect || paged.device.lanes || lanes.front().state.kv.pages))
                throw std::logic_error("Inkling 2 Mini: the prologue lane append left the step-lane route");
            if (indirect && !paged.device.lanes) {
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                if (kv.pages) {
                    if (attn::kv_grouped_rows::is_contiguous_ring(kv.pages, kv.keys))
                        throw std::invalid_argument("Inkling 2 Mini: the E4M3 visit ring is one-lane only "
                                                    "(STRIX_HIP_DECODE_FP8_RING=0 for lane replay)");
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
                     kv.slots, kv.wrapped}, zero_padding_.data(), failure, stream_, attention_partials_.span(), 0U, attention_wmma,
                    stored, groups_to_read));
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
            per_group();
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
            // Site qkv_join of the visit cut: a decode window issues its groups the same way (rows 2..8).
            // A low-precision prompt plan on the linears (native.e4m3) is another projection family: no join.
            if (rows_profile_ && (rows == 1U || (qkv_join_site_enabled(rows) && native.e4m3 == nullptr)) &&
                !lowbit_chunk() && !integer_dense && !tensor_layer) {
                // Sites norm_join / read_norm_join: the held producer of this window's input rows joins the
                // batch's one launch, or runs on its own first (join_input.separate) where the form is declined.
                detail::MiniJoinInput join_input{};
                const bool held = bind_join_input(join_input, rows);
                const detail::MiniResidentGqaBackend<detail::MiniPreparedCudaProjectionBatch> batch{
                    // No K-split scratch: Bf16RowsSplit and the split_k fixture serve force_multirow only.
                    {native, rows, *rows_profile_, std::span<float>{}, held ? &join_input : nullptr},
                    adapter.null_applications};
                const auto status = body(batch);
                if (join_input.joined) joined_layer_inputs();
                else flush_layer_inputs();  // a body that never reached finish_projections
                return status;
            }
            flush_layer_inputs();
            return body(adapter);
        };
        unsigned* operand_failure = nullptr;  // CUDA validates with the append.
        auto* attended_bf16 = reinterpret_cast<std::uint16_t*>(attended);
        bool direct_bf16 = false;
        bool gate_fused = false;  // the attention producer stored the gated rows (STRIX_CUDA_ATTN_FUSED_GATE)
        const auto paged_split = step_attention_split_.paged_launch(row_split);
        const ResidentCohortLanes* cohort = programs_.active_cohort_lanes() ? &*programs_.active_cohort_lanes() : nullptr;
        if (cohort && device_position) throw std::logic_error("Inkling 2 Mini: lane mode inside a one-row step capture");
        const auto cache_for_prologue = [&](const MiniResidentAttentionGroup& group) {
            const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
            return attn_core::bind_prepared_gqa_cache(group.state.kv, group.chunk.rows,
                group.chunk.first_position, window, failure, device_position != nullptr);
        };
        if (single) kv_write.prologue_cache = cache_for_prologue(*single);
        const auto* replay = programs_.active_window_lanes() ? programs_.active_window_lanes() : cohort;
        // A replayed verify window may run the prologue in lane mode over its window lanes and store its K/V there
        // (opt-in, attn_core::PreparedGqaWindowAppend): the same producer and planes as the cohort below.
        if (replay && replay == cohort) {
            const auto& kv = visits.front().state.kv;
            kv_write.prologue_lanes = attn_core::bind_prepared_gqa_cache_lanes(kv, *replay, failure);
        } else if (replay) {
            kv_write.prologue_cache = {};
            attn_core::PreparedGqaWindowAppendFacts facts{};
            facts.lever = attn_core::prepared_gqa_prologue_lever(attn_core::PreparedGqaPrologueLever::window_append);
            facts.prologue = attn_core::prepared_gqa_prologue_enabled();
            facts.window_replay = true;
            facts.cohort_replay = false;
            facts.multiple_rows = rows > 1U;
#if !defined(__HIPCC__)
            facts.lane_store_backend = true;
#endif
            attn_core::PreparedGqaCacheLanes lanes{};
            // A one-row window may take the one-row projection batch backend, which has no lane mode: keep it out.
            if (facts.lever && facts.prologue && facts.lane_store_backend && facts.multiple_rows) {
                lanes = attn_core::bind_prepared_gqa_cache_lanes(visits.front().state.kv, *replay, failure);
                facts.cache_lanes_bound = lanes.slots != 0U;
                facts.taped = std::ranges::any_of(visits, [](const auto& group) {
                    return !group.state.tape[0].empty() || !group.state.tape[1].empty();
                });
                facts.tape_planes_bound =
                    replay->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::key)).state !=
                        state::kNoLanePlane &&
                    replay->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::value)).state !=
                        state::kNoLanePlane;
            }
            const auto append = attn_core::prepared_gqa_window_append(facts);
            if (append == attn_core::PreparedGqaWindowAppend::prologue) {
                kv_write.prologue_lanes = lanes;
                window_prologue = replay;
            } else {
                attn_core::report_prepared_gqa_window_append_decline(append);
            }
        }
        const auto launch_group = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto launch = [&](const auto& window) {
                const auto* position = programs_.prefill_capture_position(window.first_position - group.chunk.first_position);
                return enqueue_mini_cuda_attention(visit, window, group.state.kv, stream_,
                                                   cuda_core::FlashPipe::pad2, failure, position ? position : device_position,
                                                   kv_write.written, paged_split);
            };
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Several one-row windows at host positions (cohort decode): every lane's window goes into one
        // lane-batched append with exactly the arguments of its own launch above (same bits per row,
        // independent of the other lanes). Multi-row windows and device-position steps keep the
        // per-window launch.
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            if (replay) {
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                if (kv.pages) {
                    const attn::PagedStepLanes page_lanes{replay->lanes, replay->plane(kResidentLaneKeys, kv.pages.blocks),
                        kv.pages, 0U, rows};
                    check(enqueue_mini_cuda_paged_step_lanes(visit, packed, kv, page_lanes, stream_, failure, paged_split, kv_write.written));
                    return;
                }
                const cuda_core::PreparedBf16StepLanes step_lanes{replay->lanes, replay->plane(kResidentLaneKeys, kv.keys),
                    replay->plane(kResidentLaneValues, kv.values), kv.slots, kv.wrapped ? 1U : 0U,
                    step_attention_split_.launch()};
                auto planning = step_attention_split_.planning(
                    replay->attention_requests, replay->attention_full_window, attended_bf16, row_split);
                // STRIX_CUDA_ATTN_FUSED_GATE (default 0): the split merge (planned or row split) also stores the output gate, element
                // for element the separate gate kernel (EXACT); the output stage then skips that launch.
                static const bool fused_gate = strix::envcfg::flag("STRIX_CUDA_ATTN_FUSED_GATE", false);
                if (fused_gate) {
                    planning.gate_logits = prep.gate_logits;
                    planning.gated_output = gated;
                }
                check(enqueue_mini_cuda_attention_step_lanes(
                    visit, packed, step_lanes, stream_, failure, cuda_decode_lanes_, planning, &direct_bf16, kv_write.written,
                    fused_gate ? &gate_fused : nullptr));
                if (fused_gate) {
                    // Once for the first step and once more for the first fused step, so a first unsplit step is not
                    // read as a no-op.
                    static bool reported = false, reported_fused = false;
                    if (!reported || (gate_fused && !reported_fused)) {
                        reported = true;
                        reported_fused = reported_fused || gate_fused;
                        std::fprintf(stderr, "inkling2 attention output gate: STRIX_CUDA_ATTN_FUSED_GATE=1 fused=%d (%s merge)\n",
                                     gate_fused ? 1 : 0, row_split ? "row-split" : "planned split");
                    }
                }
                return;
            }
            if (const auto paged = bind_paged_lanes(lanes); !paged.host.empty()) {
                auto image = image_of(lanes.front(), 0U);
                image.count = rows;
                check(enqueue_mini_cuda_paged_lanes(visit, image, lanes.front().state.kv, paged.host,
                                                   stream_, failure, paged.device, packed_paged_attention_.partials(),
                                                   paged_split, kv_write.written));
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
                    image_of(group, base), row_split ? 1U : route_.attention_rows, adapter.success, [&](const auto& window) {
                        one_row = one_row && window.count == 1U;
                        const auto& kv = group.state.kv;
                        lane_scratch_.push_back({kv.keys, kv.values, window.first_position, kv.slots,
                                                 kv.wrapped ? 1U : 0U});
                        return adapter.success;
                    }));
                base += group.chunk.rows;
            }
            if (!row_split && (!one_row || lane_scratch_.size() < 2U)) {
                base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
                return;
            }
            auto packed = image_of(lanes.front(), 0U);
            packed.count = static_cast<unsigned>(base);
            check(enqueue_mini_cuda_attention_lanes(
                visit, packed, lane_scratch_, stream_, failure, cuda_decode_lanes_, step_attention_split_.multiprocessors(),
                row_split ? cuda_core::PreparedBf16EagerRowSplit{step_attention_split_.launch().workspace, device_position}
                          : cuda_core::PreparedBf16EagerRowSplit{}, kv_write.written));
        };
#endif
        prep_groups_.clear();
        if (!single) {
            for (const auto& group : groups)
                prep_groups_.push_back({group.chunk.first_position, group.chunk.rows,
                                        group.state.history[0].data(), group.state.history[1].data(),
                                        tape_rows(group.state.tape[0]), tape_rows(group.state.tape[1])
#if !defined(__HIPCC__)
                                        , replay ? attn_core::PreparedGqaCache{} : cache_for_prologue(group)
#endif
                                        });
        }
        std::optional<attn_core::PreparedGqaStepLanes> prep_step;
        if (const auto* lanes = cohort ? cohort : window_prologue) {
            const auto& front = visits.front().state;
            prep_step = attn_core::PreparedGqaStepLanes{lanes->lanes,
                lanes->plane(kResidentLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::key)].data()),
                lanes->plane(kResidentLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::value)].data()),
                lanes->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::key)),
                lanes->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::value))};
        }
        const attn_core::PreparedGqaStepLanes* prep_lanes = prep_step ? &*prep_step : nullptr;
        // Lane mode reads every row's position from the lanes; the window's device position stays with its attention.
        const auto* prep_position = window_prologue ? nullptr : device_position;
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
                    rows, inputs, weights, work, prep, operand_failure, prep_position, prep_groups_, prep_lanes,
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
                    projected{{{{{{stream_}, prepared_round_fold_, false, dense_policy_}, operand_image}},
                                chunk_a4w4_ ? &a4w4_ : nullptr}, nullptr,
                              lowbit_arithmetic_, integer_dense, tensor_layer, tensor_workspace, sp4_split_k, columns, split_kv_};
                kv_write.prologue_lanes = {};  // the projected flash stores its own rows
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
            bool projected_route = !row_split && attention_projected_bias_ && single && !single->state.kv.pages && !cohort && !window_prologue && !adapter.null_applications &&
                                   route_.attention_rows >= rows &&
                                   mini_cuda_bias_in_attention(rows, device_position, work.relative_features, bias_weights);
            if (projected_route) {
                flush_layer_inputs();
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
                        serve::step_family(serve::StepFamily::attn_core, stream_);
                        launch_visits(visits);
                        return cudaSuccess;
                    },
                    ran, &kv_write.written));
                if (ran == MiniCudaAttentionRoute::projected) ++projected_dispatches_;
            } else
#endif
            {
                check(prepare_with(prepare));
                serve::step_family(serve::StepFamily::attn_core, stream_);
                launch_visits(visits);
#if defined(__HIPCC__)
                // A deferred glue must have gone to the step launch (or its routes ran it first).
                if (glue_deferral.deferred && !glue_consumed) check(hipErrorInvalidValue);
#endif
            }
            serve::step_family(serve::StepFamily::attn_out, stream_);
            if (single && !kv_write.prologue_prepared) {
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
            // With a readout request admitted, the same launch also runs the next residual readout (ReadoutTail).
            const bool pregated = step_epilogue && step_epilogue->gated_written;
            if (attention_readout_tail_ && single && rows == 1U && !tensor_layer)
                tailed = attn_core::enqueue_prepared_gqa_output_tail<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                    gated, output.data(), weights.output_row_bytes, *attention_readout_tail_, pregated);
            else if (attention_tail_ && single && rows == 1U && !tensor_layer)
                tailed = attn_core::enqueue_prepared_gqa_output_tail<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                    gated, output.data(), weights.output_row_bytes, *attention_tail_, pregated);
            if (tailed) {
                check(*tailed);
                attention_tail_ran_ = true;
            } else
#else
            // attention_window_tail(): gate, projection, round, tape store, post convolution, history commit and
            // residual add as one launch where the stage would run gate + BF16 MMA3 rows + round on these operands
            // (the attended rows or their BF16 image, a contiguous BF16 output matrix, no integer / tensor / null-order
            // route).
            bool tailed = false;
            if (window_tail_ && !gate_fused && single && !integer_dense && !tensor_layer && !adapter.null_applications &&
                native.arithmetic == cuda_core::DenseArith::mma3 && weights.output_row_bytes == 0U) {
                const auto* matrix =
                    attn_core::detail::bf16_projection(weights.projection(MiniAttentionProjection::output));
                const std::array wo{MiniAttentionLinear{matrix, kHiddenWidth, output.data()}};
                const cuda_core::Bf16GatedTailRows site{
                    matrix, kQueryWidth, kHiddenWidth, rows, direct_bf16 ? nullptr : attended, prep.gate_logits,
                    output.data(), attn_core::prepared_gqa_post_convolution_plan<MiniPreparedGqaShape>(),
                    window_tail_->taps, window_tail_->history, window_tail_->tape, window_tail_->output,
                    window_tail_->residual, true, false, attn_core::kPreparedGqaPostConvolutionRound,
                    direct_bf16 ? attended_bf16 : nullptr};
                // The separate projection reads the gated rows through the 16-byte MMA3 rows entry: the same admission.
                if (matrix && reinterpret_cast<std::uintptr_t>(gated) % 16U == 0U && gated != output.data() &&
                    cuda_core::detail::valid_bf16_dense_row_group({gated, kQueryWidth, wo}, rows, false) &&
                    cuda_core::detail::bf16_mma3_tile(kQueryWidth, kHiddenWidth) &&
                    cuda_core::bf16_gated_tail_rows_admits(site)) {
                    // Persistent visit: the MoE-site readout + norm as the launch's second phase, where chosen.
                    bool persistent = false;
                    if (auto* read = window_tail_->readout;
                        read && visit.pass == 0U && exec::visit_cut::persistent_chosen(exec::visit_cut::persistent())) {
                        cuda_core::Bf16TailReadNorm phase{};
                        const std::array raw{read->output}, normalized{read->normalized};
                        const std::array<const std::uint16_t*, 1> gains{weights_.bf16(mini_layer_parameter(
                            visit.physical_layer, mini_input_norm_suffix(visit, MessagePath::moe))).data()};
                        phase.barrier = visit_barrier_.data();
                        // The binding of try_layer_read_norm on the rows the tail stores.
                        if (core::residual_mix::bind_residual_read_norm(
                                phase.transition, read->blocks, MiniConstRows(window_tail_->output, output.size()),
                                weights_.f32(read->site), std::span<const MiniMutableRows>(raw),
                                std::span<const MiniMutableRows>(normalized),
                                std::span<const std::uint16_t* const>(gains), kHiddenWidth, 1e-6F,
                                kMiniCudaRmsEpsilon, std::min(rows, core::residual_mix::kTransitionMaxRows)) &&
                            cuda_core::bf16_tail_read_norm_admits(site, phase)) {
                            if (visit_barrier_stale_) {
                                mini_gpu::clear(visit_barrier_.data(), visit_barrier_.span().size_bytes(), stream_);
                                visit_barrier_stale_ = false;
                            }
                            const auto status =
                                cuda_core::dense_bf16_mma3_rows_gated_tail_read_norm(site, phase, stream_);
                            if (status != cudaErrorNotSupported) {
                                check(status);
                                read->done = persistent = true;
                            }
                        }
                    }
                    if (!persistent) check(cuda_core::dense_bf16_mma3_rows_gated_tail(site, stream_));
                    window_tail_->ran = tailed = true;
                }
            }
            if (tailed) {
            } else if (gate_fused) {
                check(attn_core::enqueue_prepared_gqa_output_gated<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), gated, output.data(),
                    weights.output_row_bytes));
            } else if (direct_bf16) {
                check(attn_core::enqueue_prepared_gqa_output<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), attended_bf16, prep.gate_logits,
                    gated, output.data(), weights.output_row_bytes));
            } else
#endif
            check(attn_core::enqueue_prepared_gqa_output<MiniPreparedGqaShape>(
                adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                gated, output.data(), weights.output_row_bytes
#if defined(__HIPCC__)
                , pregated
#endif
                ));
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
