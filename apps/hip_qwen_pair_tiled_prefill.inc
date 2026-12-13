        // The tiled pair prefill of the serial pair HTTP executors (hip_qwen_resident_run.inc and
        // hip_qwen_disaggregate_run.inc): one source for both. The including block defines `initial_session`.
        // It resets this rank's request state, plans the cursor's tiled frames and runs them: with the pair pipe over
        // `pair_wire` (this rank owns its stage of the whole-layer cut) or on the whole model when `pair_wire` is null.
        // It returns the frames it ran and, when this rank ran the model's last layer over the whole prompt, the
        // terminal logits. Serial rows after the frames belong to the caller.
        struct QwenPairTiledPrefill {
            strix::pair::PrefillFramePlan frames;
            std::optional<std::vector<float>> logits;
        };
        const auto qwen_pair_tiled_prefill = [&](std::span<const std::uint32_t> prompt, unsigned pair_rank,
                                                 std::uint32_t pair_cut, strix::qwen_pp::PairTransport* pair_wire) {
            namespace tpp = strix::qwen_pp;
            const auto pair_geometry_of_model = tpp::PairGeometry::of(model.hidden_layers, model.hidden_size, model.hc_count);
            strix::hip_check(hipSetDevice(original_work_device->device_index()), "pair prefill request device");
            strix::initialize_hip_fresh_runtime_memory(memory.scratch(), memory.state());
            session = initial_session;
            known_prefix_memory->reset_cancelled_prefill();
            for (auto& arena : known_tail_memories) arena->reset_cancelled_prefill();
            strix::KnownPromptChunkRequest request;
            request.prompt_tokens = prompt;
            request.vocab_size = model.vocab_size;
            request.context_capacity = options.context_tokens;
            request.logical_rows = known_prefill_plan->logical_rows;
            request.output_policy = options.known_prefix_output_policy;
            request.tiled_prefill = request.schedule_extensions = true;
            request.schedule_defer = false;
            request.ladder_tail_rows = options.known_prefix_ladder_tail_rows;
            request.prompt_packet = strix::prompt_packet_admitted(strix::decode_cli::numerical_profile_pair(options).fast_components);
            // The cursor handles the existing tiled schedule. It stops at its first serial row, where the caller's
            // one-row path takes over.
            struct TiledOnly final : strix::SerialGreedyStepBackend {
                std::vector<float> execute(std::uint32_t, std::uint64_t) override {
                    throw std::logic_error("pair prefill crossed the tiled frontier");
                }
            } tiled_only;
            strix::KnownPromptChunkCursor cursor(request, *known_prefix_backend, tiled_only);
            for (auto& tail : known_tail_backends) cursor.set_tail_backend(*tail);
            QwenPairTiledPrefill out;
            auto& frames = out.frames;
            for (const auto& unit : cursor.cold_plan()) {
                if (unit.owner_rows == 1U) break;
                frames.append(unit.begin, unit.end, unit.owner_rows, unit.merged);
            }
            if (options.qwen_pair_native_tail) {
                const auto prefix = strix::pair::native_prefill_prefix(prompt.size(), request.logical_rows);
                if (prefix != 0U) {
                    if (frames.rows != prefix)
                        throw std::invalid_argument("pair prefill: solo cursor has a tiled remainder");
                    frames.check_fixed_tiles(prefix, request.logical_rows);
                }
            }
            if (pair_wire) {
                auto& tiled_wire = *pair_wire;
                const strix::pair::StageCut stage_cut(pair_cut);
                // Both ranks take the agreed transfer mode and routed-piece CRC (never one rank's switches alone); this
                // pipe keeps its seam CRC, so the agreed elision is not used here.
                (void)tiled_wire.agree_link();
                tiled_wire.agree_prefill(pair_rank, pair_geometry_of_model, stage_cut, frames, prompt, mapped.file_sha256(),
                    session.state_layout_identity, known_prefill_plan->prefill_execution_identity,
                    known_prefill_plan->prefill_kernel_plan_identity);
                if (frames.units) {
                    tpp::Pipe pipe(pair_rank, frames.units, [&](auto bytes) { tiled_wire.send(bytes); },
                        [&](auto bytes) { tiled_wire.receive(bytes); }, [&] { tiled_wire.abort("pair prefill stopped"); }, stage_cut,
                        [&] {
                            auto staging = tpp::make_hip_pipe_staging(
                                static_cast<std::size_t>(request.logical_rows) * pair_geometry_of_model.seam.row_bytes());
                            tiled_wire.bind_staging(*staging);
                            return staging;
                        }, [](auto bytes) { return strix::dist::crc32c(bytes); },
                        [&](bool sending, auto& staging, std::size_t offset, std::size_t bytes) {
                            return tiled_wire.piece(sending, staging, offset, bytes);
                        }, nullptr, pair_geometry_of_model);
                    struct ClearPipe {
                        ~ClearPipe() { strix::qwen_pp::pipe_context = {}; strix::qwen_pp::pipe_step = {}; }
                    } clear_pipe;
                    tpp::pipe_context = {&pipe, pair_rank, 0U, known_prefill_plan->prefill_execution_identity ^ frames.identity, pair_cut};
                    tpp::pipe_step = {true, pair_rank, 2U, 0U, pair_rank == 0 ? tpp::LayerRange{0U, pair_cut, true} :
                                                                                tpp::LayerRange{pair_cut, pair_geometry_of_model.layers, true}};
                    for (std::uint64_t i = 0; i < frames.units; ++i) {
                        tpp::pipe_step.chunk = i;
                        if (!cursor.advance()) throw std::runtime_error("pair prefill ended before the planned frame");
                        const auto& unit = cursor.last_unit();
                        frames.check_frame(i, unit.end - unit.begin);
                        if (pair_rank == 1) pipe.release(i);
                        ++tpp::pipe_context.sequence;
                    }
                    pipe.finish(frames.units);
                    tiled_wire.finish();
                }
            } else {
                for (std::uint64_t i = 0; i < frames.units; ++i) {
                    if (!cursor.advance()) throw std::runtime_error("pair prefill ended before the planned frame");
                    const auto& unit = cursor.last_unit();
                    frames.check_frame(i, unit.end - unit.begin);
                }
            }
            if (frames.units && (!pair_wire || pair_rank == 1U) && frames.rows == prompt.size()) {
                const auto frontier = cursor.frontier();
                if (!frontier.valid || frontier.logits.size() != model.vocab_size)
                    throw std::runtime_error("pair prefill has no terminal logits");
                out.logits.emplace(frontier.logits.begin(), frontier.logits.end());
            }
            return out;
        };
