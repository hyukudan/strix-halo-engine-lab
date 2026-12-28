#include "strix/serve/cluster_handoff.hpp"

#include "strix/pair/control_channel.hpp"
#include "strix/serve/deployment.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {
namespace {

using Owner = ClusterOwnership;

bool running(Owner state) { return state == Owner::joint || state == Owner::local; }

constexpr std::uint16_t kSwitchFlagLaneVector = 1U;

// Native order, like the replicated cohort channel. Every byte initialized.
struct SwitchFrame {
    std::uint32_t magic = 0x53574831U, version = 2;
    std::uint64_t round = 0, ack_round = 0, generation = 0, epoch = 0;
    std::uint32_t rank = 0, phase = 0;
    Owner target = Owner::joint;
    std::uint8_t ready = 0, whole_components = 0;
    std::uint16_t flags = 0;
    std::uint64_t request = 0, frontier = 0, execution = 0, layout = 0, state = 0, continuation = 0;
    std::uint32_t lanes = 0, deadline_ms = 0;

    ClusterCheckpoint checkpoint() const { return {request, frontier, execution, layout, state, continuation, lanes}; }
};
static_assert(sizeof(SwitchFrame) == 112);
using Wire = pair::ControlFrame<sizeof(SwitchFrame)>;

// Fixed-size per-lane checkpoint wire record exchanged in phase 0 when
// kSwitchFlagLaneVector is set on both ranks. Every byte is initialized.
struct LaneCheckpointWire {
    std::uint64_t request = 0;
    std::uint64_t frontier = 0;
    std::uint64_t execution = 0;
    std::uint64_t layout = 0;
    std::uint64_t state = 0;
    std::uint64_t continuation = 0;
    std::uint32_t lanes = 0;
    std::uint32_t lane = 0;

    static LaneCheckpointWire from(const ClusterCheckpoint& cp) noexcept {
        return {cp.request, cp.frontier, cp.execution, cp.layout, cp.state, cp.continuation, cp.lanes, cp.lane};
    }
    ClusterCheckpoint to_checkpoint() const noexcept {
        return {request, frontier, execution, layout, state, continuation, lanes, lane};
    }
};
static_assert(sizeof(LaneCheckpointWire) == 56);
static_assert(std::is_trivially_copyable_v<LaneCheckpointWire>);

std::uint64_t mix_u64(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h ? h : 1U;
}

ClusterCheckpoint summarize_lane_checkpoints(std::span<const ClusterCheckpoint> cps,
                                             const ClusterReplicaPlan& plan) noexcept {
    std::uint64_t req = 0xcbf29ce484222325ULL;
    std::uint64_t frontier = 0xcbf29ce484222325ULL;
    std::uint64_t state = 0xcbf29ce484222325ULL;
    std::uint64_t cont = 0xcbf29ce484222325ULL;
    for (const auto& cp : cps) {
        const std::uint64_t tag = (std::uint64_t{cp.lane} << 32U) | cp.lanes;
        req = mix_u64(mix_u64(req, tag), cp.request);
        frontier = mix_u64(mix_u64(frontier, tag), cp.frontier);
        state = mix_u64(mix_u64(state, tag), cp.state);
        cont = mix_u64(mix_u64(cont, tag), cp.continuation);
    }
    return {req, frontier, plan.execution, plan.layout, state, cont, static_cast<std::uint32_t>(cps.size()), 0U};
}

} // namespace

// Serialize acquisition with join votes. Teardown can run under queue locks
// on a different thread, so release must not take the owner's mailbox.
struct ClusterLocalLease {
    std::shared_ptr<ClusterHandoff> owner;
    std::shared_ptr<void> reservation;
    Owner target = Owner::local;

    static bool valid(const void* guard, std::uint64_t epoch) noexcept {
        const auto& lease = *static_cast<const ClusterLocalLease*>(guard);
        return lease.owner->valid(lease.target, epoch);
    }

    bool acquire(const std::shared_ptr<ClusterHandoff>& handoff, std::chrono::milliseconds timeout) {
        std::unique_lock lock(handoff->mailbox_);
        if (!handoff->done_.wait_for(lock, timeout, [&] {
                return !handoff->joining_ || !running(handoff->ownership());
            }) || !running(handoff->ownership())) return false;
        ++handoff->local_leases_;
        owner = handoff;
        return true;
    }

    ~ClusterLocalLease() {
        if (!owner) return;
        reservation.reset(); // release physical capacity before admitting a join
        if (target == Owner::local) --owner->local_leases_;
    }
};

bool cluster_rejoin_worthwhile(const ClusterPolicy& p, const ClusterRejoin& q) {
    if (!p.memory_fit_single_node || !q.peer_idle || !q.dwell_elapsed || !(q.restore_ms >= 0)) return false;
    double local_ms = 0.0;
    if (q.member_mask != 0 && !p.curve.worker_local_ms.empty()) {
        for (std::size_t r = 0; r < p.curve.worker_local_ms.size() && r < kMaxClusterWorkers; ++r) {
            if (!((q.member_mask >> r) & 1U)) continue;
            const auto& wc = p.curve.worker_local_ms[r];
            if (!wc.empty() && wc.front() > 0.0 && (local_ms <= 0.0 || wc.front() < local_ms))
                local_ms = wc.front();
        }
    }
    if (!(local_ms > 0.0) && !p.curve.local_ms.empty()) local_ms = p.curve.local_ms.front();

    double joint_ms = 0.0;
    bool matched_clique = false;
    if (q.member_mask != 0 && !p.curve.tp_cliques.empty()) {
        for (const auto& clique : p.curve.tp_cliques) {
            if (clique.member_mask != q.member_mask) continue;
            matched_clique = true;
            if (!clique.step_ms.empty()) joint_ms = clique.step_ms.front();
            break;
        }
    }
    if (!matched_clique && !p.curve.lockstep_ms.empty()) joint_ms = p.curve.lockstep_ms.front();

    if (!(local_ms > 0.0) || !(joint_ms > 0.0)) return false;
    const double gap = local_ms - joint_ms * (1 + p.min_gain);
    return gap * static_cast<double>(q.remaining) > (q.restore_ms + p.pair_setup_ms) * (1 + p.min_gain);
}

ClusterHandoff::ClusterHandoff(std::uint32_t rank, std::uint64_t generation, ClusterReplicaPlan plan,
                               dist::Transport& link, ClusterHandoffHooks hooks)
    : control_(rank), generation_(generation), plan_(plan), link_(link), hooks_(std::move(hooks)) {
    if (!plan_.complete() || !link.supports_peer_abort() || link.control_timeout().count() < 3)
        throw std::invalid_argument("cluster handoff: whole weights, KV, recurrent state and timed control required");
    if (rank > 1 || !generation || (!hooks_.quiesce && !hooks_.quiesce_lanes) || !hooks_.stage ||
        !hooks_.publish || !hooks_.abort)
        throw std::invalid_argument("cluster handoff: need two valid participants and complete ownership hooks");
}

void ClusterHandoff::set_owner_wake(std::function<void()> wake) {
    const std::lock_guard lock(mailbox_);
    if (rank() != 0 || !wake || wake_owner_)
        throw std::invalid_argument("cluster handoff: invalid or duplicate leader wake");
    wake_owner_ = std::move(wake);
}

bool ClusterHandoff::request(Owner target, std::chrono::milliseconds timeout) {
    if (rank() != 0 || !running(target)) return false;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock lock(mailbox_);
    std::shared_ptr<RequestState> state;
    bool notify_owner = false;
    for (;;) {
        if (!running(ownership())) return false;
        if (active_request_ && !active_request_->done) {
            if (active_request_->target == target) {
                state = active_request_;
                const bool revived = state->waiters == 0;
                ++state->waiters;
                pending_.store(true);
                notify_owner = revived;
                break;
            }
            // Serialize conflicting target requests until the in-flight generation
            // completes so a partially applied ownership transition is never raced.
            const auto blocking = active_request_;
            const auto blocking_gen = blocking->generation;
            if (!done_.wait_until(lock, deadline, [&] {
                    return blocking->done || !active_request_ ||
                           active_request_->generation != blocking_gen || !running(ownership());
                })) {
                return false;
            }
            continue;
        }
        if (target == ownership()) return true;
        auto next = std::make_shared<RequestState>();
        next->generation = ++request_generation_;
        next->target = target;
        next->waiters = 1;
        state = next;
        active_request_ = std::move(next);
        pending_.store(true);
        notify_owner = true;
        break;
    }
    const auto my_gen = state->generation;
    auto detach_waiter = [&]() noexcept {
        if (state->waiters > 0) --state->waiters;
        if (active_request_ && active_request_->generation == my_gen && !state->done && state->waiters == 0) {
            pending_.store(false);
            if (!applying_) {
                state->done = true;
                active_request_.reset();
                done_.notify_all();
            }
        }
    };
    if (notify_owner && wake_owner_) {
        const auto wake = wake_owner_;
        lock.unlock();
        try {
            wake();
        } catch (...) {
            lock.lock();
            detach_waiter();
            throw;
        }
        lock.lock();
    }
    const bool completed = done_.wait_until(lock, deadline, [&] {
        return state->done || !running(ownership());
    });
    if (!completed || !state->done) {
        detach_waiter();
        return false;
    }
    if (state->waiters > 0) --state->waiters;
    return state->accepted && ownership() == target;
}

bool ClusterHandoff::wait_for(Owner target, std::chrono::milliseconds timeout) {
    std::unique_lock lock(mailbox_);
    return running(target) && done_.wait_for(lock, timeout, [&] { return ownership() == target || !running(ownership()); })
        && ownership() == target;
}

void ClusterHandoff::close() noexcept {
    const std::lock_guard lock(mailbox_);
    if (running(ownership())) ownership_ = Owner::closed;
    if (active_request_) {
        active_request_->accepted = false;
        active_request_->done = true;
        if (!applying_) active_request_.reset();
    }
    pending_.store(false);
    done_.notify_all();
}

void ClusterHandoff::fail() noexcept {
    {
        const std::lock_guard lock(mailbox_);
        if (ownership_.exchange(Owner::failed) == Owner::failed) return;
        if (active_request_) {
            active_request_->accepted = false;
            active_request_->done = true;
            if (!applying_) active_request_.reset();
        }
        pending_.store(false);
        done_.notify_all();
    }
    try { hooks_.abort(); } catch (...) {} // preserve the initiating fault
}

void ClusterHandoff::service(const std::function<bool(Owner)>& apply) {
    std::unique_lock lock(mailbox_);
    if (!active_request_ || active_request_->done || !pending() || applying_) return;
    const auto state = active_request_;
    const auto target = state->target;
    if (!running(ownership())) {
        state->accepted = false;
        state->done = true;
        active_request_.reset();
        pending_.store(false);
        done_.notify_all();
        return;
    }
    if (target == ownership()) {
        state->accepted = true;
        state->done = true;
        active_request_.reset();
        pending_.store(false);
        done_.notify_all();
        return;
    }
    applying_ = true;
    lock.unlock();
    auto finish = [&](bool ok, bool retry) {
        lock.lock();
        applying_ = false;
        const bool current = active_request_ && active_request_->generation == state->generation;
        const bool keep_retrying = current && !ok && retry && !state->done && state->waiters > 0 &&
                                   target == Owner::local && ownership() == Owner::joint;
        if (keep_retrying) {
            pending_.store(true);
            done_.notify_all();
            return;
        }
        if (!state->done) {
            state->accepted = ok;
            state->done = true;
        }
        if (current) {
            active_request_.reset();
            pending_.store(false);
        }
        done_.notify_all();
    };
    try {
        finish(apply(target), true);
    } catch (...) {
        finish(false, false);
        throw;
    }
}

Json ClusterHandoff::status() const {
    const std::lock_guard lock(mailbox_);
    const auto current = ownership();
    return Json::Object{{"ownership", current == Owner::joint ? "joint" : current == Owner::local ? "local" :
                                      current == Owner::closed ? "closed" : "failed"},
        {"epoch", epoch_.load()}, {"splits", splits_.load()}, {"joins", joins_.load()}, {"declined", declined_.load()},
        {"control_tx_bytes", control_tx_bytes_.load()}, {"state_tx_bytes", 0}};
}

bool ClusterHandoff::transition(Owner target, const Exchange& exchange, std::optional<std::uint32_t> live) {
    if (!running(ownership())) throw pair::ProtocolError("cluster handoff: binding stopped");
    return pair::ControlChannel::with_failure_notice([&] {
        if (!running(target) || target == ownership())
            throw pair::ProtocolError("cluster handoff: illegal transition");
        bool available = true;
        if (target == Owner::joint) {
            const std::lock_guard lock(mailbox_);
            joining_ = true;
            available = local_leases_.load() == 0;
        }
        // A queue reservation can exist before a lane is visible to the
        // backend. Decline without inspecting state owned by a local job.
        std::vector<ClusterCheckpoint> lane_checkpoints;
        bool use_lane_vector = false;
        bool local_ready = false;
        ClusterCheckpoint frame_cp{};
        if (available) {
            if (hooks_.quiesce_lanes) {
                const auto snapshot = hooks_.quiesce_lanes(target);
                if (snapshot) {
                    if (snapshot->empty()) {
                        frame_cp = ClusterCheckpoint{0U, 0U, plan_.execution, plan_.layout, 0U, 0U, 0U, 0U};
                        local_ready = live ? (*live == 0U) : (rank() == 1U);
                    } else if (snapshot->size() == 1U && snapshot->front().lanes == 0U) {
                        const auto& idle = snapshot->front();
                        if (idle.execution != plan_.execution || idle.layout != plan_.layout)
                            throw pair::ProtocolError("cluster handoff: checkpoint outside admitted plan");
                        if (idle.complete() && (live ? (*live == 0U) : (rank() == 1U))) {
                            frame_cp = idle;
                            local_ready = true;
                        }
                    } else {
                        if (snapshot->size() > kMaxClusterHandoffLanes)
                            throw pair::ProtocolError("cluster handoff: checkpoint vector exceeds lane limit");
                        bool all_complete = true;
                        for (const auto& cp : *snapshot) {
                            if (cp.execution != plan_.execution || cp.layout != plan_.layout)
                                throw pair::ProtocolError("cluster handoff: checkpoint outside admitted plan");
                            if (cp.lanes != 1U)
                                throw pair::ProtocolError("cluster handoff: per-lane checkpoint must describe one lane");
                            if (!cp.complete()) all_complete = false;
                        }
                        const auto count = static_cast<std::uint32_t>(snapshot->size());
                        if (all_complete && (live ? (*live == count) : (rank() == 1U))) {
                            local_ready = true;
                            if (count == 1U && snapshot->front().lane == 0U) {
                                frame_cp = snapshot->front();
                            } else {
                                use_lane_vector = true;
                                lane_checkpoints = *snapshot;
                                frame_cp = summarize_lane_checkpoints(lane_checkpoints, plan_);
                            }
                        }
                    }
                }
            } else {
                const auto snapshot = hooks_.quiesce(target);
                if (snapshot && (snapshot->execution != plan_.execution || snapshot->layout != plan_.layout))
                    throw pair::ProtocolError("cluster handoff: checkpoint outside admitted plan");
                if (snapshot && snapshot->complete() && (live ? *live == snapshot->lanes : rank() == 1U)) {
                    local_ready = true;
                    if (snapshot->lanes == 1U && snapshot->lane != 0U) {
                        use_lane_vector = true;
                        lane_checkpoints.push_back(*snapshot);
                        frame_cp = summarize_lane_checkpoints(lane_checkpoints, plan_);
                    } else {
                        frame_cp = *snapshot;
                    }
                }
            }
        }
        SwitchFrame frame;
        frame.generation = generation_;
        frame.whole_components = static_cast<std::uint8_t>((plan_.whole_weights ? 1 : 0) |
            (plan_.whole_kv ? 2 : 0) | (plan_.whole_recurrent ? 4 : 0));
        frame.deadline_ms = static_cast<std::uint32_t>(std::min<std::int64_t>(link_.control_timeout().count(), UINT32_MAX));
        frame.epoch = epoch_.load() + 1U;
        frame.target = target;
        if (local_ready) {
            frame.ready = 1;
            frame.flags = use_lane_vector ? kSwitchFlagLaneVector : 0U;
            frame.request = frame_cp.request;
            frame.frontier = frame_cp.frontier;
            frame.execution = frame_cp.execution;
            frame.layout = frame_cp.layout;
            frame.state = frame_cp.state;
            frame.continuation = frame_cp.continuation;
            frame.lanes = frame_cp.lanes;
        }
        const auto vote = [&](std::uint32_t phase) {
            frame.phase = phase;
            pair::ControlChannel::stamp(frame, control_.header());
            const auto sent = Wire::encode<sizeof(SwitchFrame)>(frame);
            const auto peer = Wire::decode<SwitchFrame>(Wire::exchange(sent, exchange));
            ++exchanges_;
            control_tx_bytes_ += sizeof(SwitchFrame);
            bool agree = false;
            pair::ControlChannel::accept(control_, pair::ControlChannel::header(peer), [&] {
                pair::check_control_magic(frame.magic, peer.magic);
                pair::check_control_version(frame.version, peer.version);
                if (peer.generation != generation_ || peer.epoch != frame.epoch || peer.phase != phase ||
                    peer.target != target || peer.ready > 1 || (peer.flags & ~kSwitchFlagLaneVector) != 0U ||
                    peer.deadline_ms < 3 || peer.whole_components != frame.whole_components)
                    throw pair::ProtocolError("cluster handoff: crossed proposal or stale incarnation");
                const bool peer_lane_vec = (peer.flags & kSwitchFlagLaneVector) != 0U;
                if (peer_lane_vec && (!peer.ready || peer.lanes == 0U || peer.lanes > kMaxClusterHandoffLanes))
                    throw pair::ProtocolError("cluster handoff: invalid multi-lane checkpoint header");
                if (!peer_lane_vec && peer.lanes > 1U)
                    throw pair::ProtocolError("cluster handoff: multi-lane count without lane vector flag");
                if (phase == 0) frame.deadline_ms = std::min(peer.deadline_ms, frame.deadline_ms);
                else if (frame.deadline_ms != peer.deadline_ms)
                    throw pair::ProtocolError("cluster handoff: inconsistent control deadline");
                const bool local_lane_vec = (frame.flags & kSwitchFlagLaneVector) != 0U;
                if (phase == 0 && frame.ready && peer.ready && local_lane_vec && peer_lane_vec &&
                    frame.lanes == peer.lanes) {
                    const std::size_t count = lane_checkpoints.size();
                    const std::size_t wire_bytes = count * sizeof(LaneCheckpointWire);
                    std::vector<std::byte> out_buf(wire_bytes), in_buf(wire_bytes);
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto wire = LaneCheckpointWire::from(lane_checkpoints[i]);
                        std::memcpy(out_buf.data() + i * sizeof(LaneCheckpointWire), &wire,
                                    sizeof(LaneCheckpointWire));
                    }
                    exchange(out_buf, in_buf);
                    control_tx_bytes_ += wire_bytes;
                    std::vector<ClusterCheckpoint> peer_lanes;
                    peer_lanes.reserve(count);
                    for (std::size_t i = 0; i < count; ++i) {
                        LaneCheckpointWire wire{};
                        std::memcpy(&wire, in_buf.data() + i * sizeof(LaneCheckpointWire),
                                    sizeof(LaneCheckpointWire));
                        const auto cp = wire.to_checkpoint();
                        if (cp.execution != plan_.execution || cp.layout != plan_.layout ||
                            cp.lanes != 1U || !cp.complete())
                            throw pair::ProtocolError("cluster handoff: invalid per-lane checkpoint from peer");
                        peer_lanes.push_back(cp);
                    }
                    if (summarize_lane_checkpoints(peer_lanes, plan_) != peer.checkpoint())
                        throw pair::ProtocolError("cluster handoff: per-lane checkpoint vector disagrees with frame summary");
                    agree = (peer.flags == frame.flags) && (peer.checkpoint() == frame.checkpoint()) &&
                            (peer_lanes == lane_checkpoints);
                } else {
                    agree = frame.ready && peer.ready && peer.flags == frame.flags &&
                            peer.checkpoint() == frame.checkpoint();
                }
                // A stale local shadow is normal. Already-joint ranks disagreeing
                // about their committed continuation must never keep decoding.
                if (!agree && ((phase && (frame.ready || peer.ready)) ||
                    (frame.ready && peer.ready && target == Owner::local)))
                    throw pair::ProtocolError("cluster handoff: inconsistent checkpoint or acknowledgement");
            });
            return agree;
        };
        const auto ready = vote(0);
        frame.ready = ready ? 1U : 0U;
        if (!ready) {
            frame.flags = 0U;
            frame.request = frame.frontier = frame.execution = frame.layout = frame.state = frame.continuation = 0U;
            frame.lanes = 0U;
        }
        if (ready) hooks_.stage(target, frame.epoch);
        // Confirm a decline as well. A corrupted one-sided vote must not
        // return one peer to the step loop while its mate awaits the ACK.
        const std::lock_guard lock(mailbox_);
        if (!running(ownership())) throw pair::ProtocolError("cluster handoff: stopped before final vote");
        if (!vote(1)) {
            joining_ = false;
            ++declined_;
            done_.notify_all();
            return false;
        }
        heartbeat_ms_ = frame.deadline_ms / 3;
        commit(target, frame.epoch);
        return true;
    }, [&](const char*) { fail(); });
}

void ClusterHandoff::commit(Owner target, std::uint64_t epoch) noexcept {
    epoch_ = epoch;
    if (target == Owner::local) ++splits_;
    else ++joins_;
    ownership_ = target;
    joining_ = false;
    hooks_.publish(hooks_.context, target, epoch);
    done_.notify_all();
}

void bind_cluster_admission(DeploymentCallbacks& deployment, ClusterWorker worker,
                            std::shared_ptr<ClusterHandoff> handoff, ClusterAdmission admission) {
    if (!handoff || handoff->rank() != worker.rank || !deployment.execution_identity || deployment.cluster ||
        !worker.can_split || admission.peer_instance.empty() ||
        !admission.reserve || admission.timeout.count() <= 0 || (worker.rank && !admission.request_split))
        throw std::invalid_argument("adaptive cluster: incomplete or conflicting ownership binding");
    validate_cluster_worker(worker);
    ClusterBinding binding;
    binding.worker = std::move(worker);
    binding.status = [handoff] { return handoff->status(); };
    binding.acquire = [handoff, admission = std::move(admission)](
            bool joint, std::string_view peer, const HttpRequest& request) -> ClusterLease {
        if (peer != admission.peer_instance || !running(handoff->ownership()) || (joint && handoff->rank()))
            return {};
        const auto target = joint ? Owner::joint : Owner::local;
        auto lease = std::make_shared<ClusterLocalLease>();
        lease->target = target;
        if (joint) lease->owner = handoff;
        else if (!lease->acquire(handoff, admission.timeout)) return {};
        auto guard = admission.reserve(target, request);
        if (!guard) return {};
        if (handoff->rank() == 0) {
            if (!handoff->request(target, admission.timeout)) return {};
        } else if (handoff->ownership() != Owner::local) {
            if (!admission.request_split(admission.timeout) || !handoff->wait_for(Owner::local, admission.timeout))
                return {};
        }
        const auto epoch = handoff->epoch();
        if (!handoff->valid(target, epoch)) return {};
        lease->reservation = std::move(guard);
        return {std::move(lease), epoch, ClusterLocalLease::valid};
    };
    deployment.cluster = std::move(binding);
}

} // namespace strix::serve
