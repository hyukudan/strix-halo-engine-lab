#include "strix/serve/prefill_decode_handoff.hpp"

#include "strix/fnv.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace strix::serve {
namespace {

namespace pd = pair::prefill_decode;
namespace state = pair::state;

thread_local std::uint32_t g_local_slots_held = 0;

std::vector<std::uint64_t> resolve_windows(const PrefillDecodeHandoffJob& job) {
    if (!job.windows.empty()) return job.windows;
    if (job.prompt_tokens.empty())
        throw std::invalid_argument("prefill/decode handoff: prompt_tokens and windows cannot both be empty");
    return {static_cast<std::uint64_t>(job.prompt_tokens.size())};
}

state::ImportBinding resolve_binding(const PrefillDecodeContract& contract,
                                     const PrefillDecodeHandoffJob& job) {
    if (job.binding_override && *job.binding_override != state::ImportBinding{}) {
        return *job.binding_override;
    }
    return make_prefill_decode_binding(contract, job.prompt_tokens, job.lookahead_rows);
}

pd::Plan build_plan(const PrefillDecodeContract& contract,
                    std::span<const std::uint64_t> windows) {
    return pd::Plan(contract.family, windows, contract.append_only,
                    contract.continuation_bytes, contract.frame_bytes, contract.order);
}

pd::Compatibility check_explicit_identity_side(const state::Family& fam, std::string_view side) {
    for (std::size_t i = 0; i < fam.pieces.size(); ++i) {
        const auto& p = fam.pieces[i];
        const auto prefix = [&] {
            std::string s = "prefill/decode: " + std::string(side) + " piece[" + std::to_string(i) + "]";
            if (!p.name.empty()) s += " (" + std::string(p.name) + ")";
            return s;
        };
        if (p.dtype == state::Dtype::unspecified)
            return {false, prefix() + " requires explicit dtype (got unspecified)"};
        if (p.layout == state::Layout::unspecified)
            return {false, prefix() + " requires explicit layout (got unspecified)"};
        if (p.numeric_identity == 0U)
            return {false, prefix() + " requires explicit nonzero numeric_identity"};
    }
    return {true, {}};
}

// Lease wrapper held by strix::pair::prefill_decode::receive() between reserve() and publish().
// Ensures that on retry, cancel, or any pre-publish fault, in-flight dedup state is cleared and the
// underlying private landing slot is returned to worker D immediately.
struct ActiveLandingLease {
    PrefillDecodeDedupLedger* ledger = nullptr;
    std::uint64_t request_id = 0;
    bool is_duplicate_discard = false;
    bool published = false;
    std::shared_ptr<PrefillDecodeLandingSlot> slot{};

    ~ActiveLandingLease() noexcept {
        slot.reset();
        if (ledger && !is_duplicate_discard && !published) {
            ledger->abort_inflight(request_id);
        }
    }
};

} // namespace

std::uint32_t local_slots_held_on_thread() noexcept {
    return g_local_slots_held;
}

LocalSlotGuard::LocalSlotGuard() noexcept : active_(true) {
    ++g_local_slots_held;
}

LocalSlotGuard::~LocalSlotGuard() noexcept {
    if (active_ && g_local_slots_held > 0U) --g_local_slots_held;
}

LocalSlotGuard::LocalSlotGuard(LocalSlotGuard&& other) noexcept : active_(other.active_) {
    other.active_ = false;
}

LocalSlotGuard& LocalSlotGuard::operator=(LocalSlotGuard&& other) noexcept {
    if (this != &other) {
        if (active_ && g_local_slots_held > 0U) --g_local_slots_held;
        active_ = other.active_;
        other.active_ = false;
    }
    return *this;
}

pd::Compatibility check_handoff_compatibility(const PrefillDecodeContract& producer,
                                              const PrefillDecodeContract& decoder) {
    if (producer.order != decoder.order) {
        return {false, "prefill/decode: frame order mismatch"};
    }
    if (producer.continuation_bytes == 0U || producer.continuation_bytes != decoder.continuation_bytes) {
        return {false, "prefill/decode: continuation_bytes mismatch (producer=" +
                           std::to_string(producer.continuation_bytes) + ", decoder=" +
                           std::to_string(decoder.continuation_bytes) + ")"};
    }
    if (producer.frame_bytes == 0U || producer.frame_bytes != decoder.frame_bytes) {
        return {false, "prefill/decode: frame_bytes mismatch (producer=" +
                           std::to_string(producer.frame_bytes) + ", decoder=" +
                           std::to_string(decoder.frame_bytes) + ")"};
    }
    if (producer.continuation_bytes > producer.frame_bytes) {
        return {false, "prefill/decode: continuation_bytes exceeds frame_bytes"};
    }
    if (producer.append_only != decoder.append_only) {
        return {false, "prefill/decode: append_only piece schedule mismatch"};
    }
    if (producer.family.name != decoder.family.name || producer.family.rows_of != decoder.family.rows_of) {
        return {false, "prefill/decode: family name or rows_of mismatch"};
    }
    if (auto fam = pd::check_family_compatibility(producer.family, decoder.family); !fam) {
        return fam;
    }
    for (std::size_t i = 0; i < producer.family.pieces.size(); ++i) {
        const auto& s = producer.family.pieces[i];
        const auto& r = decoder.family.pieces[i];
        if (s.name != r.name || s.kind != r.kind || s.owner != r.owner || s.extent != r.extent ||
            s.layers != r.layers || s.layer0 != r.layer0 || s.layer_stride != r.layer_stride ||
            s.row_div != r.row_div || s.rows_less != r.rows_less) {
            return {false, "prefill/decode: piece[" + std::to_string(i) + "] geometry or label mismatch"};
        }
    }
    if (producer.require_explicit_wire_identity || decoder.require_explicit_wire_identity) {
        if (auto p_id = check_explicit_identity_side(producer.family, "producer"); !p_id) return p_id;
        if (auto d_id = check_explicit_identity_side(decoder.family, "decoder"); !d_id) return d_id;
    }
    if (producer.execution_identity != decoder.execution_identity) {
        return {false, "prefill/decode: execution_identity mismatch (producer=" +
                           producer.execution_identity + ", decoder=" + decoder.execution_identity + ")"};
    }
    return {true, {}};
}

state::ImportBinding make_prefill_decode_binding(const PrefillDecodeContract& contract,
                                                 std::span<const std::uint32_t> prompt_tokens,
                                                 std::uint64_t lookahead_rows) {
    // Four domain-separated FNV-1a lanes forming a 32-byte non-zero binding digest.
    std::array<std::uint64_t, 4> lanes{
        host_fnv::offset64 ^ 0x504448414E443030ULL,
        host_fnv::offset64 ^ 0x504448414E443031ULL,
        host_fnv::offset64 ^ 0x504448414E443032ULL,
        host_fnv::offset64 ^ 0x504448414E443033ULL,
    };
    const auto mix_word = [&](std::uint64_t v) {
        lanes[0] = host_fnv::word(lanes[0], v);
        lanes[1] = host_fnv::word(lanes[1], v ^ 0x9E3779B97F4A7C15ULL);
        lanes[2] = host_fnv::word(lanes[2], (v << 13U) | (v >> 51U));
        lanes[3] = host_fnv::word(lanes[3], v ^ 0xBF58476D1CE4E5B9ULL);
    };
    const auto mix_str = [&](std::string_view sv) {
        lanes[0] = host_fnv::field(lanes[0], sv);
        lanes[1] = host_fnv::field(lanes[1], sv);
        mix_word(sv.size());
    };

    mix_str(contract.family.name);
    mix_str(contract.family.rows_of);
    mix_str(contract.execution_identity);
    mix_word(contract.family.world);
    mix_word(contract.continuation_bytes);
    mix_word(contract.frame_bytes);
    mix_word(static_cast<std::uint64_t>(contract.order));
    mix_word(contract.append_only.size());
    for (const auto idx : contract.append_only) mix_word(idx);

    mix_word(contract.family.pieces.size());
    for (const auto& p : contract.family.pieces) {
        mix_str(p.name);
        mix_word(p.kind);
        mix_word(static_cast<std::uint64_t>(p.owner));
        mix_word(static_cast<std::uint64_t>(p.extent));
        mix_word(p.bytes);
        mix_word(p.layers);
        mix_word(p.layer0);
        mix_word(p.layer_stride);
        mix_word(p.row_div);
        mix_word(p.rows_less);
        mix_word(static_cast<std::uint64_t>(p.dtype));
        mix_word(static_cast<std::uint64_t>(p.layout));
        mix_word(p.numeric_identity);
    }

    mix_word(lookahead_rows);
    mix_word(prompt_tokens.size());
    for (const auto tok : prompt_tokens) mix_word(tok);

    state::ImportBinding out{};
    std::memcpy(out.data(), lanes.data(), out.size());
    if (out == state::ImportBinding{}) out[0] = 1U;
    return out;
}

PrefillDecodeDedupLedger::PrefillDecodeDedupLedger(std::size_t max_committed)
    : max_committed_(max_committed > 0U ? max_committed : 1U) {}

DedupLookup PrefillDecodeDedupLedger::lookup(std::uint64_t request_id,
                                             const state::ImportBinding& binding) const {
    const std::lock_guard lock(mutex_);
    if (const auto it = committed_.find(request_id); it != committed_.end()) {
        if (it->second.binding != binding) return {DedupState::binding_conflict, std::nullopt};
        return {DedupState::committed, it->second};
    }
    if (const auto it = in_flight_.find(request_id); it != in_flight_.end()) {
        if (it->second != binding) return {DedupState::binding_conflict, std::nullopt};
        return {DedupState::in_flight, std::nullopt};
    }
    return {DedupState::unknown, std::nullopt};
}

DedupLookup PrefillDecodeDedupLedger::try_begin_inflight(std::uint64_t request_id,
                                                         const state::ImportBinding& binding) {
    const std::lock_guard lock(mutex_);
    if (const auto it = committed_.find(request_id); it != committed_.end()) {
        if (it->second.binding != binding) return {DedupState::binding_conflict, std::nullopt};
        return {DedupState::committed, it->second};
    }
    if (const auto it = in_flight_.find(request_id); it != in_flight_.end()) {
        if (it->second != binding) return {DedupState::binding_conflict, std::nullopt};
        return {DedupState::in_flight, std::nullopt};
    }
    in_flight_.emplace(request_id, binding);
    return {DedupState::unknown, std::nullopt};
}

PrefillDecodeDedupLedger::CommitResult PrefillDecodeDedupLedger::commit(
    std::uint64_t request_id,
    const state::ImportBinding& binding,
    std::uint64_t committed_slot_id) {
    const std::lock_guard lock(mutex_);
    if (const auto it = committed_.find(request_id); it != committed_.end()) {
        if (it->second.binding != binding)
            throw std::runtime_error("prefill/decode: duplicate Request::id with conflicting ImportBinding");
        in_flight_.erase(request_id);
        return {false, it->second};
    }
    in_flight_.erase(request_id);
    while (committed_.size() >= max_committed_ && !committed_order_.empty()) {
        const auto oldest = committed_order_.front();
        committed_order_.pop_front();
        committed_.erase(oldest);
    }
    const CommittedRecord rec{request_id, binding, committed_slot_id, ++next_sequence_};
    committed_.emplace(request_id, rec);
    committed_order_.push_back(request_id);
    return {true, rec};
}

void PrefillDecodeDedupLedger::abort_inflight(std::uint64_t request_id) noexcept {
    const std::lock_guard lock(mutex_);
    in_flight_.erase(request_id);
}

std::size_t PrefillDecodeDedupLedger::committed_count() const noexcept {
    const std::lock_guard lock(mutex_);
    return committed_.size();
}

std::size_t PrefillDecodeDedupLedger::inflight_count() const noexcept {
    const std::lock_guard lock(mutex_);
    return in_flight_.size();
}

std::string_view handoff_status_name(HandoffStatus status) noexcept {
    switch (status) {
    case HandoffStatus::committed: return "committed";
    case HandoffStatus::deduplicated: return "deduplicated";
    case HandoffStatus::retry_fallback_local: return "retry_fallback_local";
    case HandoffStatus::incompatible: return "incompatible";
    case HandoffStatus::ack_uncertain: return "ack_uncertain";
    case HandoffStatus::cancelled: return "cancelled";
    case HandoffStatus::local_slot_held: return "local_slot_held";
    case HandoffStatus::binding_conflict: return "binding_conflict";
    case HandoffStatus::in_flight_duplicate: return "in_flight_duplicate";
    case HandoffStatus::failed: return "failed";
    }
    return "unknown";
}

Json PrefillDecodeHandoffStats::json() const {
    return Json::Object{
        {"attempted", attempted.load(std::memory_order_relaxed)},
        {"committed", committed.load(std::memory_order_relaxed)},
        {"deduplicated", deduplicated.load(std::memory_order_relaxed)},
        {"retry_fallback_local", retry_fallback_local.load(std::memory_order_relaxed)},
        {"incompatible_rejected", incompatible_rejected.load(std::memory_order_relaxed)},
        {"ack_uncertain", ack_uncertain.load(std::memory_order_relaxed)},
        {"cancelled", cancelled.load(std::memory_order_relaxed)},
        {"deadlock_guard_refused", deadlock_guard_refused.load(std::memory_order_relaxed)},
        {"binding_conflicts", binding_conflicts.load(std::memory_order_relaxed)},
        {"failed", failed.load(std::memory_order_relaxed)},
        {"frames_transferred", frames_transferred.load(std::memory_order_relaxed)},
        {"bytes_transferred", bytes_transferred.load(std::memory_order_relaxed)},
    };
}

PrefillDecodeReceiver::PrefillDecodeReceiver(PrefillDecodeDecoderBackend& backend,
                                             std::size_t dedup_capacity)
    : backend_(backend), ledger_(dedup_capacity) {}

DedupLookup PrefillDecodeReceiver::lookup_committed(std::uint64_t request_id,
                                                    const state::ImportBinding& binding) const {
    return ledger_.lookup(request_id, binding);
}

HandoffOutcome PrefillDecodeReceiver::receive(dist::Transport& link,
                                              const PrefillDecodeHandoffJob& job,
                                              const PrefillDecodeContract* expected_producer,
                                              pd::Control control,
                                              pair::Pipe::Checksum checksum) {
    HandoffOutcome outcome;
    outcome.request_id = job.request_id;
    stats_.attempted.fetch_add(1U, std::memory_order_relaxed);

    const auto& my_contract = backend_.contract();
    if (expected_producer) {
        if (const auto compat = check_handoff_compatibility(*expected_producer, my_contract); !compat) {
            stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::incompatible;
            outcome.error = compat.reason;
            return outcome;
        }
    } else if (my_contract.require_explicit_wire_identity) {
        if (const auto id_ok = check_explicit_identity_side(my_contract.family, "decoder"); !id_ok) {
            stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::incompatible;
            outcome.error = id_ok.reason;
            return outcome;
        }
    }

    if (job.request_id == 0U) {
        stats_.failed.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::failed;
        outcome.error = "prefill/decode: Request::id must be nonzero";
        return outcome;
    }

    pd::Progress local_progress;
    pd::Progress* progress = control.progress ? control.progress : &local_progress;
    control.progress = progress;

    std::weak_ptr<ActiveLandingLease> active_lease;
    bool duplicate_committed = false;
    bool inflight_dup = false;
    bool binding_conflict = false;
    std::uint64_t published_slot_id = 0;

    try {
        const auto windows = resolve_windows(job);
        const auto binding = resolve_binding(my_contract, job);
        const auto plan = build_plan(my_contract, windows);
        pd::Request req{job.request_id, binding, job.lookahead_rows};
        const auto reserve = [&](std::uint64_t total_rows) -> std::shared_ptr<void> {
            const auto claim = ledger_.try_begin_inflight(req.id, req.binding);
            if (claim.state == DedupState::binding_conflict) {
                binding_conflict = true;
                throw std::runtime_error("prefill/decode: Request::id conflict (different ImportBinding)");
            }
            if (claim.state == DedupState::in_flight) {
                inflight_dup = true;
                return {};
            }
            if (claim.state == DedupState::committed && claim.record) {
                // Defense-in-depth wire-level deduplication: consume duplicate stream into a
                // zero-capacity discard lease without reserving a real slot or double-committing.
                auto lease = std::make_shared<ActiveLandingLease>();
                lease->ledger = &ledger_;
                lease->request_id = req.id;
                lease->is_duplicate_discard = true;
                published_slot_id = claim.record->committed_slot_id;
                duplicate_committed = true;
                active_lease = lease;
                return lease;
            }
            // Non-blocking try-reserve BEFORE producer starts prefill (deadlock rule).
            auto slot = backend_.try_reserve_landing(req.id, total_rows);
            if (!slot) {
                ledger_.abort_inflight(req.id);
                return {};
            }
            auto lease = std::make_shared<ActiveLandingLease>();
            lease->ledger = &ledger_;
            lease->request_id = req.id;
            lease->slot = std::move(slot);
            active_lease = lease;
            return lease;
        };

        const auto restore = [&](const pd::Range& range, std::span<const std::byte> data) {
            auto lease = active_lease.lock();
            if (!lease || lease->is_duplicate_discard) return;
            lease->slot->restore(range, data);
        };

        const auto publish = [&](std::span<const std::byte> continuation, std::shared_ptr<void> raw_lease) {
            auto lease = std::static_pointer_cast<ActiveLandingLease>(std::move(raw_lease));
            if (!lease) throw std::runtime_error("prefill/decode: missing landing lease at publish");
            if (lease->is_duplicate_discard) {
                const auto check = ledger_.lookup(req.id, req.binding);
                if (check.state == DedupState::binding_conflict) {
                    binding_conflict = true;
                    throw std::runtime_error("prefill/decode: Request::id conflict at publish");
                }
                if (check.state == DedupState::committed && check.record) {
                    published_slot_id = check.record->committed_slot_id;
                }
                duplicate_committed = true;
                lease->published = true;
                return;
            }
            // Final atomic dedup guard before calling backend publish_landing().
            const auto existing = ledger_.lookup(req.id, req.binding);
            if (existing.state == DedupState::binding_conflict) {
                binding_conflict = true;
                throw std::runtime_error("prefill/decode: Request::id conflict at publish");
            }
            if (existing.state == DedupState::committed && existing.record) {
                published_slot_id = existing.record->committed_slot_id;
                duplicate_committed = true;
                lease->published = true;
                return;
            }
            const auto slot_id = backend_.publish_landing(
                req.id, req.binding, std::move(lease->slot), continuation);
            const auto committed = ledger_.commit(req.id, req.binding, slot_id);
            published_slot_id = committed.record.committed_slot_id;
            duplicate_committed = !committed.freshly_committed;
            lease->published = true;
        };

        const auto result = pd::receive(link, plan, req, restore, publish,
                                        std::move(checksum), reserve, control);
        outcome.frames = progress->frames.load(std::memory_order_relaxed);
        outcome.bytes = progress->bytes.load(std::memory_order_relaxed);
        outcome.ack_uncertain = progress->ack_uncertain.load(std::memory_order_acquire);
        stats_.frames_transferred.fetch_add(outcome.frames, std::memory_order_relaxed);
        stats_.bytes_transferred.fetch_add(outcome.bytes, std::memory_order_relaxed);

        if (result == pd::TransferResult::committed) {
            outcome.committed_slot_id = published_slot_id;
            outcome.deduplicated = duplicate_committed;
            if (outcome.ack_uncertain) stats_.ack_uncertain.fetch_add(1U, std::memory_order_relaxed);
            if (duplicate_committed) {
                outcome.status = HandoffStatus::deduplicated;
                stats_.deduplicated.fetch_add(1U, std::memory_order_relaxed);
            } else {
                outcome.status = HandoffStatus::committed;
                stats_.committed.fetch_add(1U, std::memory_order_relaxed);
            }
        } else if (result == pd::TransferResult::retry) {
            if (inflight_dup) {
                outcome.status = HandoffStatus::in_flight_duplicate;
            } else {
                outcome.status = HandoffStatus::retry_fallback_local;
                stats_.retry_fallback_local.fetch_add(1U, std::memory_order_relaxed);
            }
        } else {
            outcome.status = HandoffStatus::cancelled;
            stats_.cancelled.fetch_add(1U, std::memory_order_relaxed);
        }
    } catch (const std::exception& e) {
        outcome.frames = progress->frames.load(std::memory_order_relaxed);
        outcome.bytes = progress->bytes.load(std::memory_order_relaxed);
        outcome.error = e.what();
        if (binding_conflict) {
            outcome.status = HandoffStatus::binding_conflict;
            stats_.binding_conflicts.fetch_add(1U, std::memory_order_relaxed);
        } else {
            outcome.status = HandoffStatus::failed;
            stats_.failed.fetch_add(1U, std::memory_order_relaxed);
        }
    }
    return outcome;
}

PrefillDecodeSender::PrefillDecodeSender(PrefillDecodeProducerBackend& backend)
    : backend_(backend) {}

HandoffOutcome PrefillDecodeSender::send(dist::Transport& link,
                                         const PrefillDecodeHandoffJob& job,
                                         const PrefillDecodeContract* expected_decoder,
                                         pd::Control control,
                                         pair::Pipe::Checksum checksum) {
    HandoffOutcome outcome;
    outcome.request_id = job.request_id;
    stats_.attempted.fetch_add(1U, std::memory_order_relaxed);

    // Mandatory deadlock rule: NEVER block on a remote landing slot while holding a local slot.
    if (local_slots_held_on_thread() > 0U) {
        stats_.deadlock_guard_refused.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::local_slot_held;
        outcome.error = "prefill/decode: deadlock guard refused remote handoff while holding a local slot";
        return outcome;
    }

    const auto& my_contract = backend_.contract();
    if (expected_decoder) {
        if (const auto compat = check_handoff_compatibility(my_contract, *expected_decoder); !compat) {
            stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::incompatible;
            outcome.error = compat.reason;
            return outcome;
        }
    } else if (my_contract.require_explicit_wire_identity) {
        if (const auto id_ok = check_explicit_identity_side(my_contract.family, "producer"); !id_ok) {
            stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::incompatible;
            outcome.error = id_ok.reason;
            return outcome;
        }
    }

    if (job.request_id == 0U) {
        stats_.failed.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::failed;
        outcome.error = "prefill/decode: Request::id must be nonzero";
        return outcome;
    }

    pd::Progress local_progress;
    pd::Progress* progress = control.progress ? control.progress : &local_progress;
    control.progress = progress;

    std::unique_ptr<PrefillDecodeProducerSession> session;
    try {
        const auto windows = resolve_windows(job);
        const auto binding = resolve_binding(my_contract, job);
        const auto plan = build_plan(my_contract, windows);
        pd::Request req{job.request_id, binding, job.lookahead_rows};

        const auto ensure_session = [&]() -> PrefillDecodeProducerSession& {
            if (!session) session = backend_.begin_prefill(req.id, job.prompt_tokens);
            if (!session) throw std::runtime_error("prefill/decode: producer failed to start prefill session");
            return *session;
        };
        // Layer-granular 2-arg advance(frontier, end_layer): streams each layer as it completes (Order::layers).
        const auto advance_layers = [&](std::uint64_t frontier, std::uint64_t end_layer) {
            ensure_session().advance_layers(frontier, end_layer);
        };
        const auto save_range = [&](const pd::Range& range, std::span<std::byte> dest) {
            ensure_session().save(range, dest);
        };
        const auto write_continuation = [&](std::span<std::byte> dest) {
            ensure_session().write_continuation(dest);
        };

        const auto result = pd::send(link, plan, req, advance_layers, save_range,
                                     write_continuation, std::move(checksum), control);
        outcome.windows = progress->windows.load(std::memory_order_relaxed);
        outcome.frames = progress->frames.load(std::memory_order_relaxed);
        outcome.bytes = progress->bytes.load(std::memory_order_relaxed);
        stats_.frames_transferred.fetch_add(outcome.frames, std::memory_order_relaxed);
        stats_.bytes_transferred.fetch_add(outcome.bytes, std::memory_order_relaxed);

        if (result == pd::TransferResult::committed) {
            outcome.status = HandoffStatus::committed;
            stats_.committed.fetch_add(1U, std::memory_order_relaxed);
        } else if (result == pd::TransferResult::retry) {
            outcome.status = HandoffStatus::retry_fallback_local;
            stats_.retry_fallback_local.fetch_add(1U, std::memory_order_relaxed);
        } else {
            outcome.status = HandoffStatus::cancelled;
            stats_.cancelled.fetch_add(1U, std::memory_order_relaxed);
        }
    } catch (const std::exception& e) {
        outcome.windows = progress->windows.load(std::memory_order_relaxed);
        outcome.frames = progress->frames.load(std::memory_order_relaxed);
        outcome.bytes = progress->bytes.load(std::memory_order_relaxed);
        outcome.ack_uncertain = progress->ack_uncertain.load(std::memory_order_acquire);
        outcome.error = e.what();
        if (outcome.ack_uncertain) {
            outcome.status = HandoffStatus::ack_uncertain;
            stats_.ack_uncertain.fetch_add(1U, std::memory_order_relaxed);
        } else {
            outcome.status = HandoffStatus::failed;
            stats_.failed.fetch_add(1U, std::memory_order_relaxed);
        }
    }
    return outcome;
}

PrefillDecodeCoordinator::PrefillDecodeCoordinator(PrefillDecodeSender& sender,
                                                   PrefillDecodeContract decoder_contract,
                                                   TryAcquireTransportFn try_acquire_transport,
                                                   DedupQueryFn dedup_query,
                                                   LocalFallbackFn local_fallback,
                                                   Options options)
    : sender_(sender),
      decoder_contract_(std::move(decoder_contract)),
      try_acquire_transport_(std::move(try_acquire_transport)),
      dedup_query_(std::move(dedup_query)),
      local_fallback_(std::move(local_fallback)),
      options_(options) {}

HandoffOutcome PrefillDecodeCoordinator::dispatch(const PrefillDecodeHandoffJob& job,
                                                  pd::Control control,
                                                  pair::Pipe::Checksum checksum) {
    HandoffOutcome outcome;
    outcome.request_id = job.request_id;
    stats_.attempted.fetch_add(1U, std::memory_order_relaxed);

    // 1. Mandatory deadlock rule: never initiate remote reservation while holding a local slot.
    if (local_slots_held_on_thread() > 0U) {
        stats_.deadlock_guard_refused.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::local_slot_held;
        outcome.error = "prefill/decode: deadlock guard refused remote dispatch while holding a local slot";
        return outcome;
    }

    // 2. Fail-closed wire contract compatibility check before touching slots or links.
    if (const auto compat = check_handoff_compatibility(sender_.contract(), decoder_contract_); !compat) {
        stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::incompatible;
        outcome.error = compat.reason;
        return outcome;
    }

    if (job.request_id == 0U) {
        stats_.failed.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::failed;
        outcome.error = "prefill/decode: Request::id must be nonzero";
        return outcome;
    }

    const auto binding = resolve_binding(sender_.contract(), job);

    // 3. Fast-path Request::id deduplication before retrying or starting prefill.
    if (dedup_query_) {
        const auto existing = dedup_query_(job.request_id, binding);
        if (existing.state == DedupState::committed && existing.record) {
            stats_.deduplicated.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::deduplicated;
            outcome.deduplicated = true;
            outcome.committed_slot_id = existing.record->committed_slot_id;
            return outcome;
        }
        if (existing.state == DedupState::binding_conflict) {
            stats_.binding_conflicts.fetch_add(1U, std::memory_order_relaxed);
            outcome.status = HandoffStatus::binding_conflict;
            outcome.error = "prefill/decode: Request::id already committed with a different ImportBinding";
            return outcome;
        }
        if (existing.state == DedupState::in_flight) {
            outcome.status = HandoffStatus::in_flight_duplicate;
            outcome.error = "prefill/decode: Request::id is already in flight on decoder";
            return outcome;
        }
    }

    const auto run_local_fallback = [&]() {
        stats_.retry_fallback_local.fetch_add(1U, std::memory_order_relaxed);
        outcome.status = HandoffStatus::retry_fallback_local;
        if (local_fallback_) {
            outcome.committed_slot_id = local_fallback_(job);
            outcome.fell_back_local = true;
        }
        return outcome;
    };

    // 4. Non-blocking remote transport/channel acquire (busy peer -> immediate local fallback).
    TransportLease lease;
    if (try_acquire_transport_) lease = try_acquire_transport_(job);
    if (!lease) {
        return run_local_fallback();
    }

    // 5. Execute pre-prefill landing vote + Order::layers streaming handoff.
    outcome = sender_.send(*lease.transport, job, &decoder_contract_, std::move(control), std::move(checksum));
    // Release remote transport lease before any local fallback runs.
    lease = {};

    stats_.frames_transferred.fetch_add(outcome.frames, std::memory_order_relaxed);
    stats_.bytes_transferred.fetch_add(outcome.bytes, std::memory_order_relaxed);

    if (outcome.status == HandoffStatus::retry_fallback_local) {
        return run_local_fallback();
    }

    if (outcome.status == HandoffStatus::ack_uncertain) {
        stats_.ack_uncertain.fetch_add(1U, std::memory_order_relaxed);
        // Never blindly fall back to local prefill on uncertain ACK (would double-execute!).
        if (options_.auto_reconcile_uncertain_ack && dedup_query_) {
            const auto reconciled = dedup_query_(job.request_id, binding);
            if (reconciled.state == DedupState::committed && reconciled.record) {
                stats_.deduplicated.fetch_add(1U, std::memory_order_relaxed);
                outcome.status = HandoffStatus::deduplicated;
                outcome.deduplicated = true;
                outcome.committed_slot_id = reconciled.record->committed_slot_id;
                outcome.error.clear();
            }
        }
        return outcome;
    }

    if (outcome.status == HandoffStatus::committed) {
        stats_.committed.fetch_add(1U, std::memory_order_relaxed);
        if (outcome.committed_slot_id == 0U && dedup_query_) {
            const auto rec = dedup_query_(job.request_id, binding);
            if (rec.state == DedupState::committed && rec.record) {
                outcome.committed_slot_id = rec.record->committed_slot_id;
            }
        }
    } else if (outcome.status == HandoffStatus::deduplicated) {
        stats_.deduplicated.fetch_add(1U, std::memory_order_relaxed);
    } else if (outcome.status == HandoffStatus::cancelled) {
        stats_.cancelled.fetch_add(1U, std::memory_order_relaxed);
    } else if (outcome.status == HandoffStatus::incompatible) {
        stats_.incompatible_rejected.fetch_add(1U, std::memory_order_relaxed);
    } else {
        stats_.failed.fetch_add(1U, std::memory_order_relaxed);
    }
    return outcome;
}

} // namespace strix::serve
