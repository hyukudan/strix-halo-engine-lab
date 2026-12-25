#include "strix/serve/cluster_handoff.hpp"

#include "strix/pair/control_channel.hpp"
#include "strix/serve/deployment.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace strix::serve {
namespace {

using Owner = ClusterOwnership;

bool running(Owner state) { return state == Owner::joint || state == Owner::local; }

// Native order, like the replicated cohort channel. Every byte initialized.
struct SwitchFrame {
    std::uint32_t magic = 0x53574831U, version = 2;
    std::uint64_t round = 0, ack_round = 0, generation = 0, epoch = 0;
    std::uint32_t rank = 0, phase = 0;
    Owner target = Owner::joint;
    std::uint8_t ready = 0, whole_components = 0;
    std::uint16_t reserved = 0;
    std::uint64_t request = 0, frontier = 0, execution = 0, layout = 0, state = 0, continuation = 0;
    std::uint32_t lanes = 0, deadline_ms = 0;

    ClusterCheckpoint checkpoint() const { return {request, frontier, execution, layout, state, continuation, lanes}; }
};
static_assert(sizeof(SwitchFrame) == 112);
using Wire = pair::ControlFrame<sizeof(SwitchFrame)>;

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
    if (rank > 1 || !generation || !hooks_.quiesce || !hooks_.stage || !hooks_.publish || !hooks_.abort)
        throw std::invalid_argument("cluster handoff: need two valid participants and complete ownership hooks");
}

void ClusterHandoff::set_owner_wake(std::function<void()> wake) {
    if (rank() != 0 || !wake || wake_owner_)
        throw std::invalid_argument("cluster handoff: invalid or duplicate leader wake");
    wake_owner_ = std::move(wake);
}

bool ClusterHandoff::request(Owner target, std::chrono::milliseconds timeout) {
    if (rank() != 0 || !running(target)) return false;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock admission(admission_, deadline);
    if (!admission.owns_lock()) return false;
    std::unique_lock lock(mailbox_);
    if (!running(ownership())) return false;
    if (target == ownership()) return true;
    target_ = target;
    accepted_ = false;
    expired_ = false;
    pending_ = true;
    try {
        if (wake_owner_) wake_owner_();
    } catch (...) {
        pending_ = false;
        throw;
    }
    if (!done_.wait_until(lock, deadline, [&] { return !pending(); })) {
        expired_ = true;
        if (!applying_) {
            pending_ = false;
            return false;
        }
        done_.wait(lock, [&] { return !pending(); });
    }
    return accepted_ && ownership() == target;
}

bool ClusterHandoff::wait_for(Owner target, std::chrono::milliseconds timeout) {
    std::unique_lock lock(mailbox_);
    return running(target) && done_.wait_for(lock, timeout, [&] { return ownership() == target || !running(ownership()); })
        && ownership() == target;
}

void ClusterHandoff::close() noexcept {
    const std::lock_guard lock(mailbox_);
    if (running(ownership())) ownership_ = Owner::closed;
    pending_ = false;
    done_.notify_all();
}

void ClusterHandoff::fail() noexcept {
    {
        const std::lock_guard lock(mailbox_);
        if (ownership_.exchange(Owner::failed) == Owner::failed) return;
        pending_ = false;
        done_.notify_all();
    }
    try { hooks_.abort(); } catch (...) {} // preserve the initiating fault
}

void ClusterHandoff::service(const std::function<bool(Owner)>& apply) {
    std::unique_lock lock(mailbox_);
    if (!pending() || applying_) return;
    applying_ = true;
    const auto target = target_;
    lock.unlock();
    auto finish = [&](bool ok, bool retry) {
        lock.lock();
        accepted_ = ok;
        applying_ = false;
        pending_ = !ok && retry && !expired_ && target == Owner::local && ownership() == Owner::joint;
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
        {"control_tx_bytes", exchanges_.load() * sizeof(SwitchFrame)}, {"state_tx_bytes", 0}};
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
        const auto snapshot = available ? hooks_.quiesce(target) : std::nullopt;
        SwitchFrame frame;
        frame.generation = generation_;
        frame.whole_components = static_cast<std::uint8_t>((plan_.whole_weights ? 1 : 0) |
            (plan_.whole_kv ? 2 : 0) | (plan_.whole_recurrent ? 4 : 0));
        frame.deadline_ms = static_cast<std::uint32_t>(std::min<std::int64_t>(link_.control_timeout().count(), UINT32_MAX));
        frame.epoch = epoch_.load() + 1U;
        frame.target = target;
        if (snapshot && (snapshot->execution != plan_.execution || snapshot->layout != plan_.layout))
            throw pair::ProtocolError("cluster handoff: checkpoint outside admitted plan");
        if (snapshot && snapshot->complete() && (live ? *live == snapshot->lanes : rank() == 1)) {
            frame.ready = 1;
            frame.request = snapshot->request;
            frame.frontier = snapshot->frontier;
            frame.execution = snapshot->execution;
            frame.layout = snapshot->layout;
            frame.state = snapshot->state;
            frame.continuation = snapshot->continuation;
            frame.lanes = snapshot->lanes;
        }
        const auto vote = [&](std::uint32_t phase) {
            frame.phase = phase;
            pair::ControlChannel::stamp(frame, control_.header());
            const auto sent = Wire::encode<sizeof(SwitchFrame)>(frame);
            const auto peer = Wire::decode<SwitchFrame>(Wire::exchange(sent, exchange));
            ++exchanges_;
            bool agree = false;
            pair::ControlChannel::accept(control_, pair::ControlChannel::header(peer), [&] {
                pair::check_control_magic(frame.magic, peer.magic);
                pair::check_control_version(frame.version, peer.version);
                if (peer.generation != generation_ || peer.epoch != frame.epoch || peer.phase != phase ||
                    peer.target != target || peer.ready > 1 || peer.reserved || peer.deadline_ms < 3 ||
                    peer.whole_components != frame.whole_components)
                    throw pair::ProtocolError("cluster handoff: crossed proposal or stale incarnation");
                if (phase == 0) frame.deadline_ms = std::min(peer.deadline_ms, frame.deadline_ms);
                else if (frame.deadline_ms != peer.deadline_ms)
                    throw pair::ProtocolError("cluster handoff: inconsistent control deadline");
                agree = frame.ready && peer.ready && peer.checkpoint() == frame.checkpoint();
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
