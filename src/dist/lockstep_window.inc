// Included in the native window owner. Only a closed all-head verify window
// may borrow this schedule. Every lease has its own tap destinations. Keep
// advancing host inputs outside the immutable regions of the program.
std::unique_ptr<void, HipHostFree> pair_inputs;
std::unique_ptr<void, HipFree> pair_storage;
std::unique_ptr<void, HipFree> pair_grid;
const dist::lockstep::WindowInputs* pair_device = nullptr;
dist::lockstep::Execution* pair_execution = nullptr;
std::function<bool(std::size_t)> pair_host_tap;

bool pair_frontier(std::size_t i) const {
    const auto& step = serial.execution.steps[i];
    if (step.op == SerialOp::token_embedding || step.op == SerialOp::position_prepare ||
        (step.op == SerialOp::ple && window.mode[i] == KnownWindowStepMode::ple_rows) ||
        (step.op == SerialOp::indexed_attention && pair_execution->columns))
        return false;
    return step.op == SerialOp::ple || step.op == SerialOp::indexed_attention ||
        has_state(step.reads_state, PersistentState::position_history) ||
        window.row_plan.front().bindings.bindings[i].host_or_runtime_step ||
        (window_observer && !pair_host_tap);
}

void run_pair_regions(KnownWindowRun& run, const PreparedCapture& observed, HipMtpTargetWindowCapture& capture) {
    auto& binding = *pair_execution;
    if (!greedy_replies || !window.lm_head_rows_steps || !window.routed_expert_union_steps ||
        !(moe_exact_window_rows_profile(routed_config) || moe_a8_envelope_prefill_profile(routed_config)) ||
        binding.stream != scope.stream)
        throw std::invalid_argument("split verification needs native expert unions and greedy rows on one stream");
    dist::lockstep::ExecutionScope bound(binding);
    if (binding.replay && shared_detach_enabled()) (void)detach_state();  // outside capture
    for (std::size_t i = 0; i < run.steps();) {
        if (!binding.replay || pair_frontier(i)) {
            run.launch_step(i++);
            continue;
        }
        const auto first = i;
        unsigned messages = 0;
        while (i < run.steps() && !pair_frontier(i)) {
            const auto op = serial.execution.steps[i].op;
            if (op == SerialOp::moe_experts) messages += binding.routed_messages();
            else if (op == SerialOp::gated_delta_net || op == SerialOp::indexed_attention)
                messages += binding.attention_messages();
            else messages += op == SerialOp::lm_head;
            ++i;
        }
        const auto launch = [&] {
            for (auto j = first; j < i; ++j) {
                // In a promoted shared/routed/combine triple the shared step
                // has its own output. Borrow its disjoint detached workspace
                // and issue those same kernels after the routed scatter.
                const auto& steps = serial.execution.steps;
                if (shared_detach_enabled() && j + 2U < i && detachable_shared(j) &&
                    window.mode[j] == KnownWindowStepMode::shared_rows &&
                    window.mode[j + 1U] == KnownWindowStepMode::routed_expert_union &&
                    steps[j + 2U].op == SerialOp::moe_combine && steps[j].layer &&
                    steps[j].layer == steps[j + 1U].layer && steps[j].layer == steps[j + 2U].layer &&
                    capture.tap_step() != j && (!window_observer || (pair_host_tap && !pair_host_tap(j)))) {
                    run.record_external_step(j);
                    const auto views = run.step_rows(j);
                    auto& d = *shared_detach;
                    binding.during_routed = [&, views] {
                        shared_expert_known_window_rows_launch_detached(views, shared_for(views), scope.stream,
                            reinterpret_cast<std::uintptr_t>(d.workspace), d.workspace_bytes);
                    };
                    try {
                        run.launch_step(++j);
                        if (binding.during_routed) throw std::logic_error("unconsumed shared expert");
                    } catch (...) {
                        binding.during_routed = {};
                        throw;
                    }
                } else run.launch_step(j);
            }
        };
        if (!messages) {
            launch();
            continue;
        }
        bool recorded = false;
        // The binding outlives the captures. First use of a new window owner
        // or lease (including a recycled address) receives a fresh program id.
        auto& key = observed.programs[{first, active_rows}];
        if (!key) {
            static std::atomic<std::uint64_t> next{1U};
            key = next.fetch_add(1U, std::memory_order_relaxed);
            if (!key) throw std::overflow_error("lockstep program id exhausted");
        }
        binding.replay(key, window.logical_rows, messages, [&] {
            const dist::lockstep::WindowRecording recording(binding.stream, static_cast<unsigned*>(pair_grid.get()));
            const spec::WindowTap taps(&pair_device->position,
                static_cast<dist::lockstep::WindowInputs*>(pair_inputs.get())->position, false);
            launch();
            recorded = true;
        });
        if (!recorded) {
            const spec::WindowTap taps(&pair_device->position,
                static_cast<dist::lockstep::WindowInputs*>(pair_inputs.get())->position, true);
            for (auto j = first; j < i; ++j) {
                // The position launcher writes the host history word only.
                // All recorded device readers consume WindowInputs instead.
                if (serial.execution.steps[j].op == SerialOp::position_prepare) run.launch_step(j);
                else run.record_replayed_step(j);
                if (window_observer && pair_host_tap && pair_host_tap(j)) {
                    const auto views = run.step_rows(j);
                    window_observer(j, [&](std::uint32_t r) {
                        if (r >= views.size()) throw std::logic_error("invalid replay tap row");
                        return views[r];
                    });
                }
            }
            if (capture.tap_step() >= first && capture.tap_step() < i) capture.mark_graph_rows(true);
        }
    }
}
