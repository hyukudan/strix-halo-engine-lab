// The native graph and verify owners provide stable queues. Only the
// checkpoint roles, admitted shapes and Q8_0 projector are family bindings.
const auto lockstep_head_bank = [&]() {
    namespace dims = strix::model_data::qwen4_35b_a3b::dims;
    constexpr auto width = static_cast<unsigned>(dims::hidden);
    constexpr auto vocab = static_cast<unsigned>(dims::vocab);
    if (model.hidden_size != width || model.vocab_size != vocab || model.hidden_layers != dims::layers ||
        catalog_config.activation != strix::HipActivationStorage::bf16 || compiled.io.steps.back().reads.size() != 1U ||
        options.tokens.size() > options.context_tokens ||
        options.generate_tokens - 1U > options.context_tokens - options.tokens.size())
        throw std::invalid_argument("lockstep requires the admitted Qwen4 BF16 target and a bounded request");
    if (options.mtp.enabled && (!options.mtp.window_prefix ||
        options.tokens.size() + options.generate_tokens - 2U + options.mtp.window_rows > options.context_tokens))
        throw std::invalid_argument("the final lockstep verify window must fit in the target context");
    if (lockstep.columns) {
        // Whole QSA heads with their KV group and whole GDN key heads with
        // the value bands that read them: every head keeps its native dots.
        const strix::dist::lockstep::HeadTpGeometry heads{static_cast<unsigned>(model.attention_heads),
            static_cast<unsigned>(model.kv_heads), static_cast<unsigned>(model.gdn_key_heads),
            static_cast<unsigned>(model.gdn_value_heads)};
        (void)strix::dist::lockstep::plan_head_tp(heads, *lockstep.rank);
        if (!strix::dist::lockstep::head_tp_all_visible(options.tokens.size(), options.generate_tokens,
                options.mtp.window_rows, model.indexer_budget))
            throw std::invalid_argument("split indexed attention requires the full request inside the all-visible budget");
    }
    const auto tensor = std::find_if(manifest.tensors.begin(), manifest.tensors.end(),
        [](const auto& t) { return t.role == strix::TensorRole::output_head; });
    if (tensor == manifest.tensors.end() || tensor->ggml_type != 8U || tensor->dimensions.size() != 2U ||
        tensor->dimensions[0] != width || tensor->dimensions[1] != vocab)
        throw std::invalid_argument("lockstep requires the native Q8_0 head");
    const auto* bank = strix::find_runtime_tensor_binding(model_residency.binding(),
        static_cast<std::uint32_t>(tensor - manifest.tensors.begin()));
    if (!bank || !bank->address || !strix::runtime_tensor_gpu_visible(bank->storage) ||
        bank->bytes < std::size_t{width} / 32U * 34U * vocab ||
        !strix::plain_q8_head_rows(reinterpret_cast<const void*>(bank->address), width, vocab))
        throw std::invalid_argument("lockstep requires resident unmodified head weights");
    return reinterpret_cast<const void*>(bank->address);
};
if (lockstep.logit_witness) {
    namespace dims = strix::model_data::qwen4_35b_a3b::dims;
    constexpr auto width = static_cast<unsigned>(dims::hidden);
    constexpr auto vocab = static_cast<unsigned>(dims::vocab);
    const auto capacity = options.tokens.size() + std::size_t{options.generate_tokens} *
        (options.mtp.enabled ? strix::dist::coop::max_rows : 1U);
    logit_witness = std::make_unique<strix::dist::lockstep::LogitWitness>(
        width, vocab, capacity, options.mtp.enabled,
        [bank = lockstep_head_bank(), split = lockstep.paired()](const std::uint16_t* hidden, float* logits,
                                                               hipStream_t stream) {
            const unsigned cut = split ? strix::dist::lockstep::head_slice(vocab, 0U).count : vocab;
            strix::launch_hip_q8_head_rows(hidden, bank, width, cut, logits, stream);
            if (split) {
                const auto* rest = static_cast<const std::byte*>(bank) + std::size_t{cut} * (width / 32U) * 34U;
                strix::launch_hip_q8_head_rows(hidden, rest, width, vocab - cut, logits + cut, stream);
            }
        });
}
const auto open_lockstep = [&](hipStream_t queue) {
    namespace ls = strix::dist::lockstep;
    namespace dims = strix::model_data::qwen4_35b_a3b::dims;
    constexpr auto width = static_cast<unsigned>(dims::hidden);
    constexpr auto vocab = static_cast<unsigned>(dims::vocab);
    const auto* bank = lockstep_head_bank();
    const auto rank = *lockstep.rank;
    const auto& topo = strix::device::process_topology(static_cast<int>(rank), lockstep.transport);
    auto opened = strix::dist::coop::open_cooperative_channel(&topo, rank, lockstep.transport, false, true);
    std::cerr << opened.receipt << '\n';
    strix::pair::PairHello hello;
    hello.protocol = 0x514c5332U;
    hello.executable_sha256 = strix::pair::executable_identity().bytes;
    if (bound) strix::pair::set_gpu_arch(hello, bound->visible.arch);
    hello.model_sha256 = mapped.file_sha256().bytes;
    hello.profile = decode_plan.kernel_plan_identity;
    hello.route = decode_plan.execution_identity;
    hello.context = options.context_tokens;
    const auto prompt = std::as_bytes(std::span(options.tokens));
    const auto prompt_hash = strix::sha256_bytes(prompt);
    hello.contract = {width, vocab, model.hidden_layers, options.generate_tokens, generation_eos,
        options.mtp.candidate_depth, options.mtp.window_rows, options.mtp.policy_identity, lockstep.repeats,
        options.tokens.size()};
    const bool block = strix::qwen_dflash::arm(options) == strix::qwen_dflash::Arm::speculation;
    constexpr unsigned max_rows = strix::dist::coop::max_rows;
    const ls::TargetGeometry geometry{width, static_cast<unsigned>(model.num_experts_per_token),
        static_cast<unsigned>(model.num_experts), max_rows, vocab, lockstep.wire,
        lockstep.columns ? max_rows * 4ULL * width * sizeof(float) : 0U, lockstep.output_sum, lockstep.output_columns};
    auto session_pair = std::make_unique<ls::TargetSession>(std::move(opened), lockstep, hello, geometry, queue,
        [weights = bank](strix::dist::coop::Slice slice, const void* input,
            unsigned rows, strix::ExecutionBufferAddress work, hipStream_t stream) {
            strix::launch_hip_q8_head_rows_greedy_slice(static_cast<const std::uint16_t*>(input), weights,
                width, vocab, slice.first, slice.count, rows, work, stream);
        }, block);
    session_pair->agree(std::as_bytes(std::span(prompt_hash.bytes)), "prompt");
    const auto* sched = strix::qpf2k::raw("STRIX_QPF2K_SCHED");
    const auto plan = strix::decode_cli::lockstep_schedule(options, compiled.execution_identity,
        strix::prefill_identity_hash(effective.prefill_option_mask, options.resolved_qsa_prefill_budget.value_or(0U),
            strix::qsa_union_cap_active()),
        strix::qpf2k::effective_sched(sched ? std::strtoul(sched, nullptr, 0) : 0UL, strix::qpf2k::cli_sched_defers(false)));
    const auto plan_hash = strix::sha256_bytes(std::as_bytes(std::span(plan)));
    session_pair->agree(std::as_bytes(std::span(plan_hash.bytes)), "prompt plan or MTP verify-window schedule");
    if (options.mtp.enabled) {
        const auto sidecar = strix::sha256_file_content(options.mtp.sidecar, strix::FileHashPolicy::cached);
        session_pair->agree(std::as_bytes(std::span(sidecar.bytes)), "proposal checkpoint");
    }
    if (block) {
        const auto bundle = strix::pack_content_identity(options.dflash_directory);
        session_pair->agree(std::as_bytes(std::span(bundle.bytes)), "block drafter checkpoint");
    }
    return session_pair;
};
