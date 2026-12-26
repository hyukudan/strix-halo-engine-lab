// Explicit, fresh eager CLI session. Only rank zero executes the transformer.
        namespace coop = strix::dist::coop;
        namespace dims = strix::model_data::qwen4_35b_a3b::dims;
        constexpr auto width = static_cast<unsigned>(dims::hidden);
        constexpr auto vocab = static_cast<unsigned>(dims::vocab);
        constexpr std::size_t stride = width / 32U * 34U;
        if (model.hidden_size != width || model.vocab_size != vocab || model.hidden_layers != dims::layers ||
            !options.prefetch_q8_lm_head || !options.wave8_q8_lm_head || !output_dispatcher ||
            catalog_config.activation != strix::HipActivationStorage::bf16 || lm_io.reads.size() != 1U ||
            graph || integer_bundle || dflash_binding || dflash_speculation)
            throw std::invalid_argument("cooperative Qwen4 needs the eager BF16 / wave8 Q8_0 target head");
        if (options.tokens.size() > options.context_tokens ||
            options.generate_tokens - 1U > options.context_tokens - options.tokens.size())
            throw std::invalid_argument("cooperative generation exceeds context");
        const auto tensor = std::find_if(manifest.tensors.begin(), manifest.tensors.end(),
            [](const auto& t) { return t.role == strix::TensorRole::output_head; });
        if (tensor == manifest.tensors.end() || tensor->ggml_type != 8U || tensor->dimensions.size() < 2 ||
            tensor->dimensions[0] != width || tensor->dimensions[1] != vocab)
            throw std::invalid_argument("cooperative Qwen4 requires native Q8_0 head rows");
        // Trunk conversions are independent. Check the effective head for registered copies below.
        const auto* binding = strix::find_runtime_tensor_binding(model_residency.binding(),
            static_cast<std::uint32_t>(tensor - manifest.tensors.begin()));
        if (!binding || !binding->address || !strix::runtime_tensor_gpu_visible(binding->storage) ||
            binding->bytes < stride * vocab ||
            !strix::plain_q8_head_rows(reinterpret_cast<const void*>(binding->address), width, vocab))
            throw std::invalid_argument("cooperative Qwen4 requires resident unmodified head weights");
        const auto* weights = reinterpret_cast<const std::byte*>(binding->address);
        const auto hidden_row = strix::resolve_execution_buffer(compiled.execution_identity, compiled.arena,
            memory.scratch(), lm_io.reads.front());
        if (!hidden_row.address || hidden_row.bytes < width * sizeof(std::uint16_t))
            throw std::logic_error("cooperative Qwen4 hidden row shape");
        const unsigned rank = *coop_rank;
        strix::dist::OpenedTransport opened;
        if (rank < 2U) {
            const auto& topo = strix::device::process_topology(static_cast<int>(rank), coop_transport);
            opened = coop::open_cooperative_channel(&topo, rank, std::string(coop_transport));
        }
        auto& link = opened.host;
        strix::dist::PairAbortOnUnwind abort_coop(link.get(), rank);
        if (link) {
            strix::pair::PairHello hello;
            hello.protocol = 0x51434831U;
            hello.rank = rank;
            hello.executable_sha256 = strix::pair::executable_identity().bytes;
            if (bound) strix::pair::set_gpu_arch(hello, bound->visible.arch);
            hello.model_sha256 = mapped.file_sha256().bytes;
            hello.profile = compiled.kernel_plan_identity;
            hello.route = compiled.execution_identity;
            hello.context = options.context_tokens;
            hello.max_rows = 1U;
            hello.contract = {width, vocab, stride, options.generate_tokens, generation_eos};
            (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { link->exchange(out, in); });
        }
        coop::HipHead split(opened, rank == 1U ? 1U : 0U, vocab, 1U, width * sizeof(std::uint16_t), {},
            [weights](coop::Slice slice, const void* input, unsigned rows, strix::ExecutionBufferAddress work, void* stream) {
                strix::launch_hip_q8_head_rows_greedy_slice(static_cast<const std::uint16_t*>(input), weights,
                    width, vocab, slice.first, slice.count, rows, work, stream);
            });
        const auto queue = deferred_moe ? deferred_moe->scope().stream : hipStreamLegacy;
        if (rank == 1U) {
            split.serve(queue);
            return 0;
        }
        // The normal dispatcher checks that the omitted head is terminal and state-free.
        strix::GenerationOutputDispatcher::StateOnlyScope state_only(*output_dispatcher);
        for (const auto token : options.tokens) execute_native_token(token);
        std::vector<std::uint32_t> ids;
        std::size_t paired_steps = 0;
        const auto started = std::chrono::steady_clock::now();
        for (std::uint64_t step = 0; step < options.generate_tokens; ++step) {
            if (step) execute_native_token(ids.back());
            std::array<coop::Candidate, 1> pick{};
            const auto route = split.select(reinterpret_cast<const void*>(hidden_row.address), queue, pick,
                                            link ? coop::Peer::idle : coop::Peer::absent);
            if (route == coop::Route::split) ++paired_steps;
            ids.push_back(pick.front().id);
            if (ids.back() == generation_eos) break;
        }
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        split.stop();
        std::cout << "{\"route\":\"qwen4-coop-head-v1\",\"split_rows\":" << paired_steps
                  << ",\"local_rows\":" << ids.size() - paired_steps << ",\"seconds_from_first_head\":" << seconds
                  << ",\"ids\":[";
        for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
        std::cout << "]}\n";
        return 0;
