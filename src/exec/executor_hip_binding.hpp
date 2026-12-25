#pragma once
// Host-testable HIP program executor core: validation, graph binding/caching/invalidation,
// hipGraph capture/rebind/replay/eager-fallback state machine, multi-ticket staging slots,
// UMA direct-descriptor fast path, and STRIX_HIP_PROGRAM_GRAPH rollback switch.
// No HIP SDK headers here; executor_hip.hip supplies the thin HIP runtime Ops adapter.
#include "executor_hip.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::exec::hip_detail {

inline constexpr std::size_t max_tickets = 8;
inline constexpr auto max_rows = session::step_replay_max_rows;

enum class GraphAction : std::uint8_t { eager, capture, rebind, replay };

struct Staging {
    session::StepReplayBlock input;
    PrefillChunkDesc prefill_chunk;
    HipStepOut output[max_rows];
};

template <class Args>
[[nodiscard]] inline Args read_args(const Program& program, const BoundLaunch& launch) noexcept {
    Args args{};
    std::memcpy(&args, program.args.data() + launch.args_offset, sizeof(args));
    return args;
}

[[nodiscard]] inline HipNodeKind node_kind(const HipProgramBinding& binding, std::size_t index) noexcept {
    return binding.nodes.empty() ? HipNodeKind::kernel : binding.nodes[index].kind;
}

[[nodiscard]] inline bool program_capturable(const Program& program) noexcept {
    if (!program.capturable || program.key.tap) return false;
    return std::all_of(program.launches.begin(), program.launches.end(),
                       [](const BoundLaunch& launch) noexcept { return launch.capturable; });
}

[[nodiscard]] inline bool hip_graph_replay_env_enabled() {
    return envcfg::flag("STRIX_HIP_PROGRAM_GRAPH", true, EnvFlagMatch::exact);
}

inline void validate_program_launches(const Program& program, const HipProgramBinding& binding) {
    if (program.launches.empty() || (!binding.nodes.empty() && binding.nodes.size() != program.launches.size()))
        throw std::invalid_argument("invalid HIP node count");
    if (binding.readback != CudaReadback::executor) throw std::invalid_argument("HIP executor reads back itself");
    for (std::size_t i = 0; i < program.launches.size(); ++i) {
        const auto& launch = program.launches[i];
        if (launch.args_offset > program.args.size() || launch.args_bytes > program.args.size() - launch.args_offset)
            throw std::invalid_argument("invalid HIP program launch binding");
        switch (node_kind(binding, i)) {
        case HipNodeKind::kernel:
            if (!launch.fn) throw std::invalid_argument("missing HIP kernel thunk: " + launch.identity);
            break;
        case HipNodeKind::memset: {
            if (launch.fn || launch.args_bytes != sizeof(HipMemsetArgs)) throw std::invalid_argument("invalid HIP memset");
            const auto args = read_args<HipMemsetArgs>(program, launch);
            if (!args.destination || args.bytes == 0) throw std::invalid_argument("invalid HIP memset range");
            break;
        }
        case HipNodeKind::copy_d2d: {
            if (launch.fn || launch.args_bytes != sizeof(HipCopyArgs)) throw std::invalid_argument("invalid HIP copy");
            const auto args = read_args<HipCopyArgs>(program, launch);
            if (!args.destination || !args.source || args.bytes == 0) throw std::invalid_argument("invalid HIP copy range");
            break;
        }
        case HipNodeKind::copy_d2h_pinned:
            throw std::invalid_argument("HIP executor reads back itself: no D2H nodes");
        }
    }
}

inline void validate_program(const Program& program, const HipProgramBinding& binding) {
    if (program.launches.empty() || (!binding.nodes.empty() && binding.nodes.size() != program.launches.size()))
        throw std::invalid_argument("invalid HIP node count");
    if (binding.readback != CudaReadback::executor) throw std::invalid_argument("HIP executor reads back itself");
    if (program.key.rows == 0 || program.key.rows > max_rows || program.descriptor.rows != program.key.rows)
        throw std::invalid_argument("invalid HIP step dimensions");
    validate_program_launches(program, binding);
}

// Validate non-graph tall prefill chunk admission against explicit capacity limits.
// Leaves the <= 32 decode/verify StepReplayBlock path unchanged.
inline void validate_prefill_chunk_program(const Program& program, const PrefillChunkDesc& chunk,
                                           const HipProgramBinding& binding = {},
                                           const PrefillChunkLimits& limits = {}) {
    if (program.key.phase != Phase::prefill)
        throw std::invalid_argument("HIP prefill chunk submission requires a prefill program");
    if (program.key.rows == 0U || program.descriptor.rows != program.key.rows)
        throw std::invalid_argument("invalid HIP prefill program dimensions");
    validate_prefill_chunk(chunk, limits);
    if (program.key.rows > limits.max_rows)
        throw std::invalid_argument("HIP prefill program width exceeds chunk capacity");
    if (chunk.rows > program.key.rows)
        throw std::invalid_argument("HIP prefill chunk rows exceed program width");
    validate_program_launches(program, binding);
}

inline void count_binding_kinds(const Program& program, const HipProgramBinding& binding,
                                std::size_t& kernels, std::size_t& copies, std::size_t& memsets) noexcept {
    kernels = 0;
    copies = 0;
    memsets = 0;
    for (std::size_t i = 0; i < program.launches.size(); ++i) {
        switch (node_kind(binding, i)) {
        case HipNodeKind::kernel: ++kernels; break;
        case HipNodeKind::copy_d2d: ++copies; break;
        case HipNodeKind::memset: ++memsets; break;
        case HipNodeKind::copy_d2h_pinned: break;
        }
    }
}

inline void fill_step_block(session::StepReplayBlock& block, const Program& program, const HipStepIn& input) {
    if (program.key.rows == 0U || program.key.rows > max_rows || input.rows.size() > max_rows ||
        input.rows.size() > program.key.rows) {
        throw std::invalid_argument("invalid HIP step row count");
    }
    block = {};
    block.header.rows = program.key.rows;
    block.header.step = input.step;
    block.header.sampling_policy = input.sampling_policy;
    for (std::size_t i = 0; i < input.rows.size(); ++i) {
        block.rows[i] = input.rows[i];
        if (input.rows[i].flags & session::step_replay_valid) block.header.valid_mask |= std::uint32_t{1} << i;
    }
}

// Tracks the captured executable state for one ProgramKey. Mirrors cuda_detail::GraphBinding
// so stable layout invalidations reuse the executable without recapturing and moved-address
// invalidations attempt in-place graph update (rebind) before full re-instantiation.
class HipGraphBinding {
public:
    [[nodiscard]] GraphAction select(const Program& program, std::uint64_t epoch,
                                     const HipProgramBinding& binding) const {
        if (!program_capturable(program)) return GraphAction::eager;
        if (!source_ || program.key != key_) return GraphAction::capture;
        if (matches(program, epoch, binding)) return ready_ ? GraphAction::replay : GraphAction::eager;
        if (binding != binding_ || !same_plan(program, epoch)) return GraphAction::capture;
        if (ready_) return program.args == args_ ? GraphAction::replay : GraphAction::rebind;
        return epoch != epoch_ || program.args != args_ ? GraphAction::capture : GraphAction::eager;
    }

    void remember(const Program& program, std::uint64_t epoch, bool ready, const HipProgramBinding& binding) {
        if (!matches(program, epoch, binding)) {
            auto args = program.args;
            auto launches = program.launches;
            auto snapshot = binding;
            args_ = std::move(args);
            launches_ = std::move(launches);
            binding_ = std::move(snapshot);
        }
        source_ = &program;
        key_ = program.key;
        identity_ = program.identity;
        epoch_ = epoch;
        ready_ = ready;
    }

    [[nodiscard]] bool matches(const Program& program, std::uint64_t epoch,
                               const HipProgramBinding& binding) const noexcept {
        return &program == source_ && program.identity == identity_ && epoch == epoch_ && binding == binding_;
    }

private:
    [[nodiscard]] bool same_plan(const Program& program, std::uint64_t epoch) const {
        if ((program.identity != identity_ && epoch == epoch_) || program.launches.size() != launches_.size())
            return false;
        for (std::size_t i = 0; i < launches_.size(); ++i) {
            const BoundLaunch& a = launches_[i];
            const BoundLaunch& b = program.launches[i];
            if (a.kernel != b.kernel || a.fn != b.fn || a.entry != b.entry || a.identity != b.identity ||
                a.chain_identity != b.chain_identity || a.after != b.after || a.stream != b.stream ||
                a.grid.blocks != b.grid.blocks || a.grid.threads != b.grid.threads ||
                a.grid.shared_bytes != b.grid.shared_bytes || a.args_offset != b.args_offset ||
                a.args_bytes != b.args_bytes || a.capturable != b.capturable)
                return false;
        }
        return true;
    }

    const Program* source_ = nullptr;
    ProgramKey key_{};
    std::uint64_t identity_ = 0;
    std::uint64_t epoch_ = 0;
    bool ready_ = false;
    std::vector<std::byte> args_;
    std::vector<BoundLaunch> launches_;
    HipProgramBinding binding_;
};

// Runtime-agnostic orchestration core for HipExecutor.
// `Ops` provides thin device/runtime primitives (either real HIP calls or a host mock).
template <class Ops>
class HipExecutorCore {
public:
    using GraphExec = typename Ops::GraphExec;
    using Event = typename Ops::Event;

    struct Slot {
        Staging* staging = nullptr;
        Event done{};
        std::uint64_t serial = 0;
        std::uint32_t rows = 0;
    };

    struct Cached {
        HipGraphBinding binding;
        GraphExec exec{};
        HipGraphStats stats;
    };

    explicit HipExecutorCore(Ops& ops, bool enable_replay)
        : ops_(ops), replay_(enable_replay && hip_graph_replay_env_enabled()) {
        std::size_t allocated = 0;
        try {
            for (; allocated < slots_.size(); ++allocated) ops_.allocate_slot(slots_[allocated]);
        } catch (...) {
            for (std::size_t j = 0; j <= allocated && j < slots_.size(); ++j) ops_.destroy_slot(slots_[j]);
            throw;
        }
    }

    ~HipExecutorCore() {
        ops_.sync_streams();
        for (auto& [key, cached] : graphs_) ops_.destroy_graph(cached.exec);
        for (auto& slot : slots_) ops_.destroy_slot(slot);
    }

    HipExecutorCore(const HipExecutorCore&) = delete;
    HipExecutorCore& operator=(const HipExecutorCore&) = delete;

    HipTicket submit(const Program& program, const HipStepIn& input, const HipProgramBinding& binding) {
        if (serial_ == std::numeric_limits<std::uint64_t>::max())
            throw std::runtime_error("HIP ticket serial exhausted");
        auto& slot = acquire();
        auto& block = slot.staging->input;

        fill_step_block(block, program, input);
        Cached* cached = graph_for(program, binding);

        const std::uint32_t rows = program.key.rows;
        try {
            if (in_flight_ == 0U && ops_.uma_direct_descriptor() != nullptr) {
                *ops_.uma_direct_descriptor() = block;
                ++uma_direct_uploads_;
            } else {
                ops_.copy_h2d(ops_.descriptor(), &block, sizeof(block));
            }

            if (cached != nullptr) {
                ops_.launch_graph(cached->exec);
                ++cached->stats.replays;
            } else {
                for (std::size_t i = 0; i < program.launches.size(); ++i) {
                    ops_.launch_bound(program, i, node_kind(binding, i));
                }
                ops_.check_launch_errors();
                ++graphs_[program.key].stats.eager_fallbacks;
            }

            ops_.copy_d2h(slot.staging->output, ops_.output(), sizeof(HipStepOut) * rows);
            ops_.record_event(slot.done);
        } catch (...) {
            failed_ = true;
            throw;
        }
        slot.rows = rows;
        slot.serial = ++serial_;
        ++in_flight_;
        return {slot.serial};
    }

    // Non-graph eager admission for contiguous prefill chunks (including tall > 32 rows).
    // Uploads PrefillChunkDesc (never the 32-row StepReplayBlock) and reads back one
    // summary/last-row HipStepOut pick.
    HipTicket submit_prefill_chunk(const Program& program, const PrefillChunkDesc& chunk,
                                   const HipProgramBinding& binding = {},
                                   const PrefillChunkLimits& limits = {}) {
        if (serial_ == std::numeric_limits<std::uint64_t>::max())
            throw std::runtime_error("HIP ticket serial exhausted");
        validate_prefill_chunk_program(program, chunk, binding, limits);
        auto& slot = acquire();
        slot.staging->prefill_chunk = chunk;
        try {
            if constexpr (requires(Ops& o) { o.prefill_chunk_descriptor(); }) {
                if constexpr (requires(Ops& o) { o.uma_direct_prefill_chunk(); }) {
                    if (in_flight_ == 0U && ops_.uma_direct_prefill_chunk() != nullptr) {
                        *ops_.uma_direct_prefill_chunk() = chunk;
                        ++uma_direct_uploads_;
                    } else if (ops_.prefill_chunk_descriptor() != nullptr) {
                        ops_.copy_h2d(ops_.prefill_chunk_descriptor(), &slot.staging->prefill_chunk,
                                      sizeof(PrefillChunkDesc));
                    }
                } else if (ops_.prefill_chunk_descriptor() != nullptr) {
                    ops_.copy_h2d(ops_.prefill_chunk_descriptor(), &slot.staging->prefill_chunk,
                                  sizeof(PrefillChunkDesc));
                }
            }
            for (std::size_t i = 0; i < program.launches.size(); ++i) {
                ops_.launch_bound(program, i, node_kind(binding, i));
            }
            ops_.check_launch_errors();
            ++graphs_[program.key].stats.eager_fallbacks;
            ops_.copy_d2h(slot.staging->output, ops_.output(), sizeof(HipStepOut));
            ops_.record_event(slot.done);
        } catch (...) {
            failed_ = true;
            throw;
        }
        slot.rows = 1U;
        slot.serial = ++serial_;
        ++in_flight_;
        return {slot.serial};
    }

    [[nodiscard]] bool poll(HipTicket ticket, std::span<HipStepOut> out) {
        auto& slot = lookup(ticket, out.size());
        bool ready = false;
        try {
            ops_.query_event(slot.done, ready);
        } catch (...) {
            failed_ = true;
            throw;
        }
        if (!ready) return false;
        retire(slot, out);
        return true;
    }

    void wait(HipTicket ticket, std::span<HipStepOut> out) {
        auto& slot = lookup(ticket, out.size());
        try {
            ops_.wait_event(slot.done);
        } catch (...) {
            failed_ = true;
            throw;
        }
        retire(slot, out);
    }

    void invalidate(std::uint64_t layout_epoch) noexcept { epoch_ = layout_epoch; }

    [[nodiscard]] HipGraphStats graph_stats(const ProgramKey& key) const noexcept {
        const auto it = graphs_.find(key);
        return it == graphs_.end() ? HipGraphStats{} : it->second.stats;
    }

    [[nodiscard]] bool graph_replay_enabled() const noexcept { return replay_; }
    [[nodiscard]] std::size_t in_flight_tickets() const noexcept { return in_flight_; }
    [[nodiscard]] std::uint64_t uma_direct_uploads() const noexcept { return uma_direct_uploads_; }

private:
    Cached* graph_for(const Program& program, const HipProgramBinding& binding) {
        if (!replay_ || !program_capturable(program)) {
            validate_program(program, binding);
            return nullptr;
        }
        auto& cached = graphs_[program.key];
        const auto action = cached.binding.select(program, epoch_, binding);
        const bool same_binding = cached.binding.matches(program, epoch_, binding);
        if (!same_binding) validate_program(program, binding);
        if (action == GraphAction::eager) return nullptr;
        if (action == GraphAction::replay) {
            if (!same_binding) cached.binding.remember(program, epoch_, true, binding);
            return &cached;
        }

        const bool rebind = action == GraphAction::rebind;
        cached.binding.remember(program, epoch_, false, binding);
        if (in_flight_ > 0U && cached.exec != GraphExec{}) ops_.sync_streams();
        if (!rebind) ops_.destroy_graph(cached.exec);
        ++cached.stats.captures;

        const bool installed = ops_.capture_and_install(program, binding, rebind, cached.exec, cached.stats);
        if (!installed) {
            ops_.destroy_graph(cached.exec);
            cached.stats.nodes = 0;
            cached.stats.kernels = 0;
            cached.stats.copies = 0;
            cached.stats.memsets = 0;
            return nullptr;
        }
        cached.binding.remember(program, epoch_, true, binding);
        return &cached;
    }

    Slot& acquire() {
        if (failed_) throw std::runtime_error("HIP executor has an unresolved submission error");
        const auto it = std::find_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.serial == 0U; });
        if (it == slots_.end()) throw std::runtime_error("no HIP ticket available");
        return *it;
    }

    Slot& lookup(HipTicket ticket, std::size_t out_rows) {
        const auto it = std::find_if(slots_.begin(), slots_.end(), [&](const Slot& s) {
            return ticket.serial != 0U && s.serial == ticket.serial;
        });
        if (it == slots_.end()) throw std::invalid_argument("unknown HIP ticket");
        if (out_rows != it->rows) throw std::invalid_argument("HIP ticket result span must hold the program rows");
        return *it;
    }

    void retire(Slot& slot, std::span<HipStepOut> out) noexcept {
        std::copy_n(slot.staging->output, slot.rows, out.begin());
        slot.serial = 0U;
        slot.rows = 0U;
        if (in_flight_ > 0U) --in_flight_;
    }

    Ops& ops_;
    bool replay_ = true;
    bool failed_ = false;
    std::uint64_t epoch_ = 0;
    std::uint64_t serial_ = 0;
    std::size_t in_flight_ = 0;
    std::uint64_t uma_direct_uploads_ = 0;
    std::array<Slot, max_tickets> slots_{};
    std::map<ProgramKey, Cached> graphs_;
};

} // namespace strix::exec::hip_detail
