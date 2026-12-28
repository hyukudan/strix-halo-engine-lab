#pragma once
#include "minimax/serve/minimax_device_draft.hpp"
// Native command execution only. Scheduling and publication belong to Lead's shared runtime.
#include "minimax/serve/minimax_lead.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/minimax/engine.hpp"
#include "minimax/dspark/hip_minimax_dspark.hpp"
#include "minimax/session/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/slot_windows.hpp"
#include <algorithm>
#include <cstdlib>
#include <optional>
#include "strix/levers.hpp"
namespace strix::minimax::serve::native {
namespace mm = strix::minimax::engine;
namespace sv = strix::serve;
namespace ms = strix::minimax::serve;
namespace ds = strix::minimax::dspark;
// One validating reader for every numeric switch of the serve path.
inline double env_num(const char* name, double def) { return strix::env_number<double>(name, def); }
using ms::lead::Drafts;
void exchange_tokens(mm::Engine&, std::vector<std::uint32_t>&, std::size_t, bool);
struct Runner {
    void send_prompt(std::vector<std::uint32_t>& prompt) { exchange_tokens(eng, prompt, prompt.size(), true); }
    static void synchronize() { ds::DeviceDrafter::device_synchronize(); }
    mm::Engine& eng;
    strix::dist::Communicator& comm;
    void quiesce() { comm.release_transport(nullptr); }
    ds::DeviceDrafter* dd = nullptr;  // DSpark drafter (both ranks), nullptr = none
    bool grouped_draft = true;
    // The drafter's Markov chain form (STRIX_MM_MARKOV, agreed by both ranks at startup): cand.markov set = the
    // candidate chain, one payload exchange per drafted block; nullptr = the full chain. Drafts only.
    std::unique_ptr<ds::CandMarkov> cand_markov;
    ms::CandChain cand;

    bool prefix_reuse = false;
    bool conversation = false;  // both ranks voted: resident prefills may restart mid-chunk at a reply-end frontier
    // Validation counters only; the sole token/LCP/eviction index is PrefixCache.
    struct ResidentFrontier { std::uint64_t rows = 0, generation = 0, total = 0; };
    std::vector<ResidentFrontier> resident_frontiers;
    std::uint64_t restored_contexts = 0;  // slots whose DSpark ring was imported for a restored prefix
    struct PrefillDraftBoundary {
        std::uint64_t rows = 0;
        std::optional<ds::ContextSnapshot> snapshot;
    };
    std::vector<PrefillDraftBoundary> prefill_draft_boundaries;
    void invalidate_residents() noexcept {
        for (auto& f : resident_frontiers) f.rows = 0;
        restored_contexts = 0;
        for (auto& b : prefill_draft_boundaries) b = {};
    }
    ds::ContextSnapshot export_draft_context(std::uint32_t slot, std::uint64_t target_rows = 0) {
        if (dd == nullptr) throw std::logic_error("MiniMax export_draft_context: no DSpark drafter");
        if (target_rows > 0U && slot < prefill_draft_boundaries.size() &&
            prefill_draft_boundaries[slot].snapshot &&
            prefill_draft_boundaries[slot].rows >= target_rows) {
            if (auto trimmed = ds::trim_context_snapshot(*prefill_draft_boundaries[slot].snapshot, target_rows))
                return std::move(*trimmed);
        }
        dd->flush(slot, nullptr);
        return dd->export_context(slot);
    }
    void import_draft_context(std::uint32_t slot, const ds::ContextSnapshot& snapshot, std::uint64_t frontier) {
        if (dd == nullptr) throw std::logic_error("MiniMax import_draft_context: no DSpark drafter");
        if (slot >= eng.slots()) throw std::out_of_range("MiniMax import_draft_context: invalid slot");
        dd->import_context(slot, snapshot, frontier);
        restored_contexts |= (std::uint64_t{1} << slot);
        if (prefill_draft_boundaries.size() < eng.slots()) prefill_draft_boundaries.resize(eng.slots());
        prefill_draft_boundaries[slot] = {frontier, snapshot};
    }
    // Rows installed into a slot from a captured state (the shared KV home): a resident frontier the slot's next prefill
    // may restart at, as if its last prefill had written them (callers restore reuse-aligned prefixes only).
    void install_resident(std::uint32_t slot, std::uint64_t rows) {
        if (!prefix_reuse) throw std::runtime_error("MiniMax resident vote OFF");
        if (resident_frontiers.empty()) resident_frontiers.resize(eng.slots());
        auto& f = resident_frontiers.at(slot);
        f.rows = rows; f.total = rows;
    }
    std::uint64_t local_id = 0, control_round = 0;
    std::uint32_t last_next = 0;
    std::uint64_t contexts = 0;
    std::size_t sampling_vocab = 0;
    void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const sv::PairSamplingRow> choices = {},
                        std::span<std::uint32_t> out = {});
    void sample_cohort_outputs(std::size_t rows, const sv::SamplingRowMask& mask,
                               std::span<const sv::PairSamplingRow> choices, std::span<std::uint32_t> out);
    // STRIX_MM_SERVE_DSPARK_STAGE=0 (or STRIX_MM_BASELINE=1 when unset) appends every cycle's rows at once (previous form).
    const bool stage = ::strix::levers::raw("STRIX_MM_SERVE_DSPARK_STAGE") != nullptr ? env_num("STRIX_MM_SERVE_DSPARK_STAGE", 1) != 0
                                                                     : env_num("STRIX_MM_BASELINE", 0) != 1;
    // Typed operator/library activation only; ordinary service construction is OFF.
    std::shared_ptr<ms::paired::Endpoint> state_endpoint;
    std::shared_ptr<ms::paired::Owner> state_owner;
    void state(ms::SessionPlan& p) {
        invalidate_residents();
        if (!state_owner) throw strix::session::UnsupportedOperation("MiniMax paired state OFF");
        if (p.kind == ms::SessionPlan::Kind::capture) p.state=state_owner->capture(p.frontier);
        else {
            const auto checkpoint=state_owner->restore(p.frontier.handle,p.rank,p.state.at(p.rank));
            p.frontier.progress=checkpoint.first;p.frontier.progress_limit=checkpoint.second;
            if(state_endpoint->identity().schema==2){const auto& f=state_endpoint->frontier(p.frontier.handle);
                p.frontier.retained=f.retained;p.frontier.finish=f.finish;}
        }
    }
    bool input_supported(ms::paired::InputProfile profile) const {
        return state_endpoint && (eng.rank()!=0 || state_owner) && !dd && !contexts &&
               !eng.prefill_open() && state_endpoint->input_supported(profile);
    }
    ms::paired::Identity input_identity() const {
        if(!input_supported(ms::paired::InputProfile::plain_greedy_r1))
            throw strix::session::UnsupportedOperation("MiniMax native input identity OFF");
        return state_endpoint->identity();
    }
    // Optional operator witness wraps real writes/readback only. Never installed
    // by service startup and never changes arithmetic or selection.
    std::function<void(std::span<const mm::Row>,std::span<const std::uint32_t>)> input_witness;
    std::vector<std::uint32_t> input(std::span<const mm::Row> rows,
                                    std::span<const strix::session::KvHandle> handles,bool follower=false) {
        invalidate_residents();
        if(!input_supported(ms::paired::InputProfile::plain_greedy_r1))
            throw strix::session::UnsupportedOperation("MiniMax native input OFF/profile");
        std::vector<std::uint32_t> next;
        const auto ok=state_endpoint->input(rows,handles,[&] {
            auto result = eng.step(rows);
            if(input_witness)input_witness(rows,result);
            return result;
        },next);
        if(!ok && !follower)throw std::runtime_error("MiniMax paired input failed; full rollback required");
        return next;
    }
    void input_control(const Control& c) {
        std::array<strix::session::KvHandle,8> handles{};
        for(std::size_t i=0;i<c.rows;++i)handles[i]={c.row[i].slot,c.dpos[i],c.parent_task_id};
        (void)input(std::span(c.row,c.rows),std::span(handles.data(),c.rows),true);
    }
    void retire_contexts(std::uint64_t mask) {
        contexts &= ~mask;
        restored_contexts &= ~mask;
        for (std::uint32_t s = 0; s < eng.slots(); ++s) {
            if ((mask >> s) & 1U) {
                if (dd != nullptr) dd->drop_staged(s);
                if (s < prefill_draft_boundaries.size()) prefill_draft_boundaries[s] = {};
            }
        }
    }
    void prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> prompt, bool context,
                       std::uint64_t id, std::uint64_t parent = 0, std::uint64_t generation = 0, std::uint64_t resident = 0) {
        const bool has_restored_draft = ((restored_contexts >> slot) & 1U) != 0U;
        restored_contexts &= ~(std::uint64_t{1} << slot);
        if (prefix_reuse) {
            if (resident_frontiers.empty()) resident_frontiers.resize(eng.slots());
            auto& f = resident_frontiers.at(slot);
            if (resident && ((dd && context && !has_restored_draft) || parent || state_endpoint || !generation || generation <= f.generation ||
                resident > f.rows || (!conversation && resident % eng.prefill_reuse_rows())))
                throw std::runtime_error("MiniMax stale/unqualified resident frontier");
            f.rows = resident; f.generation = generation; f.total = resident + prompt.size();
        } else if (resident) throw std::runtime_error("MiniMax resident vote OFF");
        if (state_endpoint) {
            if (dd || context || parent || eng.prefill_open())
                throw strix::session::UnsupportedOperation("MiniMax state plain quiescent profile required");
            state_endpoint->begin(slot,generation,prompt);
        }
        contexts = (contexts & ~(std::uint64_t{1} << slot)) | (context ? std::uint64_t{1} << slot : 0U);
        if (dd != nullptr) dd->drop_staged(slot);  // a new sequence: the previous one's staged rows are never read
        if (prefill_draft_boundaries.size() < eng.slots()) prefill_draft_boundaries.resize(eng.slots());
        const std::uint64_t reuse_rows = prefix_reuse ? eng.prefill_reuse_rows() : 0U;
        const std::uint64_t total_prefill = resident + prompt.size();
        const std::uint64_t aligned_rows = reuse_rows ? (total_prefill - total_prefill % reuse_rows) : 0U;
        if (dd != nullptr && context && has_restored_draft && aligned_rows > 0U && resident == aligned_rows) {
            if (prefill_draft_boundaries[slot].rows != aligned_rows || !prefill_draft_boundaries[slot].snapshot) {
                dd->flush(slot, nullptr);
                if (auto trimmed = ds::trim_context_snapshot(dd->export_context(slot), aligned_rows))
                    prefill_draft_boundaries[slot] = {aligned_rows, std::move(*trimmed)};
                else
                    prefill_draft_boundaries[slot] = {};
            }
        } else {
            prefill_draft_boundaries[slot] = {};
        }
        mm::Engine::PrefillTapSink sink;
        if (dd != nullptr && context) {
            sink = [this, aligned_rows](const float* taps, std::size_t n, std::uint32_t s, std::uint64_t pos0) {
                if (((contexts >> s) & 1U) == 0U) return;
                const auto stash_boundary = [&]() {
                    if (s >= prefill_draft_boundaries.size()) return;
                    dd->flush(s, nullptr);
                    if (auto trimmed = ds::trim_context_snapshot(dd->export_context(s), aligned_rows))
                        prefill_draft_boundaries[s] = {aligned_rows, std::move(*trimmed)};
                };
                if (aligned_rows > 0U && pos0 < aligned_rows && pos0 + n >= aligned_rows) {
                    const auto before = static_cast<std::size_t>(aligned_rows - pos0);
                    dd->append(s, taps, before, pos0, nullptr);
                    stash_boundary();
                    if (before < n)
                        dd->append(s, taps + before * ds::tap_width, n - before, aligned_rows, nullptr);
                    return;
                }
                if (aligned_rows > 0U && pos0 == aligned_rows && s < prefill_draft_boundaries.size() &&
                    !prefill_draft_boundaries[s].snapshot) {
                    stash_boundary();
                }
                dd->append(s, taps, n, pos0, nullptr);
            };
        }
        if (id == 0) throw std::runtime_error("prefill begin: missing task ID");
        eng.prefill_begin_task(id, parent, generation, slot, prompt, resident, std::move(sink));
    }
    // Whole prompts of several slots in grouped units (Engine::prefill_slots): cold prompts (pos0 0), no drafter
    // context, no paired state endpoint; each member's slot bookkeeping is that of prefill_begin + a completed
    // prefill_unit (generation0 + i: the member's task generation). Returns each member's greedy first id.
    std::vector<std::uint32_t> prefill_slots(std::span<const mm::Engine::PrefillMember> members, std::uint64_t generation0) try {
        if (state_endpoint) throw strix::session::UnsupportedOperation("MiniMax state: one prompt per prefill");
        if (prefix_reuse && resident_frontiers.empty()) resident_frontiers.resize(eng.slots());
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto& m = members[i];
            if (m.pos0 != 0) throw std::runtime_error("MiniMax grouped prefill: a member restarts a resident prefix");
            if (prefix_reuse) {
                auto& f = resident_frontiers.at(m.slot);
                f.rows = 0; f.generation = generation0 + i; f.total = m.tokens.size();
            }
            contexts &= ~(std::uint64_t{1} << m.slot);
            if (dd != nullptr) dd->drop_staged(m.slot);  // a new sequence: the previous one's staged rows are never read
            if (m.slot < prefill_draft_boundaries.size()) prefill_draft_boundaries[m.slot] = {};
        }
        auto next = eng.prefill_slots(members);
        if (prefix_reuse)
            for (const auto& m : members) {
                auto& f = resident_frontiers.at(m.slot);
                f.rows = conversation ? f.total : f.total - f.total % eng.prefill_reuse_rows();
            }
        last_next = next.back();
        return next;
    } catch (...) { invalidate_residents(); throw; }
    void prefill_check(std::uint64_t id, std::uint32_t next) const {
        const auto p = eng.prefill_progress();
        const auto result = eng.prefill_result();
        if (p.open || p.id != id || result.id != id || result.next != next || last_next != next) {
            eng.abort("control channel: completion mismatch");
            throw std::runtime_error("control channel: completion identity / token mismatch");
        }
    }
    void require_active(std::uint64_t id, unsigned bank) const {
        if (!eng.prefill_active() || eng.prefill_progress().id != id || eng.prefill_progress().bank != bank)
            throw std::runtime_error("control channel: wrong active task");
    }
    bool prefill_unit(unsigned layers, std::uint32_t* next) try {
        const auto slot = eng.prefill_progress().slot;
        const bool done = eng.prefill_resume(ms::resume_layers(layers), &last_next);
        if (done && prefix_reuse) {
            auto& f = resident_frontiers.at(slot);
            f.rows = conversation ? f.total : f.total - f.total % eng.prefill_reuse_rows();
        }
        if (done && next) *next = last_next;
        if (done && state_endpoint) state_endpoint->selected(eng.prefill_progress().slot,last_next);
        return done;
    } catch (...) { invalidate_residents(); throw; }
    void prefill_cancel(std::uint64_t id) {
        if (id == 0) throw std::runtime_error("prefill cancel: missing task ID");
        std::optional<std::uint32_t> cancelled_slot;
        if (eng.prefill_active() && eng.prefill_progress().id == id)
            cancelled_slot = eng.prefill_progress().slot;
        else if (eng.prefill_progress(true).open && eng.prefill_progress(true).id == id)
            cancelled_slot = eng.prefill_progress(true).slot;
        eng.prefill_cancel(id);
        if (cancelled_slot && *cancelled_slot < prefill_draft_boundaries.size())
            prefill_draft_boundaries[*cancelled_slot] = {};
    }
    void cancel_all() {
        if (eng.prefill_active()) prefill_cancel(eng.prefill_progress().id);
        if (eng.prefill_progress(true).open) prefill_cancel(eng.prefill_progress(true).id);
    }
    // DSpark block + Markov chain (one 8-byte candidate exchange per step) + per-row confidence.
    Drafts draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos) {
        if (slot >= eng.slots() || ((contexts >> slot) & 1U) == 0) throw std::runtime_error("draft: retired drafter context");
        Drafts out;
        const bool with_conf = ms::dspark_confidence_enabled();
        out.tokens = ms::draft_block(eng, *dd, slot, anchor, pos, ds::block, true, &cand,
                                     with_conf ? &out.confidence : nullptr);
        out.has_confidence = with_conf;
        return out;
    }
    void draft_owned_slots(std::span<const strix::spec::pair_round::SlotDraft> lanes,
                           std::span<std::array<std::uint32_t, ds::block>> results) {
        if (dd == nullptr) throw std::logic_error("slot draft needs DSpark");
        for (const auto& lane : lanes)
            if (lane.slot >= eng.slots() || ((contexts >> lane.slot) & 1U) == 0)
                throw std::runtime_error("slot draft: retired drafter context");
        // Each owner has only a vocabulary shard. The target verifies these proposals just like paired-head drafts.
        strix::spec::pair_round::draft_from_slot_owners<ds::block>(eng.rank(), lanes, results,
            [&](const auto& lane) { return ms::draft_block(eng, *dd, lane.slot, lane.anchor, lane.position, ds::block, false); },
            [&](auto local, auto peer) { eng.exchange_bytes(local.data(), peer.data(), local.size()); });
    }
    void draft_batch(std::span<const sv::CohortProposal> lanes,
                     std::span<std::array<std::uint32_t, ds::block>> results,
                     std::span<std::vector<double>> probabilities = {}) {
        if (!dd) throw std::logic_error("packed slot draft needs DSpark");
        const bool with_conf = !probabilities.empty() && ms::dspark_confidence_enabled();
        for (const auto& lane : lanes) {
            if (lane.lane >= eng.slots() || lane.lane >= results.size() || ((contexts >> lane.lane) & 1U) == 0 ||
                lane.room == 0U || lane.room > ds::block ||
                (!probabilities.empty() && lane.lane >= probabilities.size()))
                throw std::invalid_argument("packed slot draft: invalid lane, depth or retired context");
            if (!probabilities.empty()) probabilities[lane.lane].clear();
        }
        constexpr auto kBatch = ds::DeviceDrafter::kBatchBlocks;
        for (std::size_t first = 0; first < lanes.size(); first += kBatch) {
            const auto part = lanes.subspan(first, std::min(kBatch, lanes.size() - first));
            namespace pair = strix::spec::pair_round;
            std::array<ds::DeviceDrafter::BlockInput, kBatch> block{};
            std::array<pair::SlotDraft, kBatch> chain{};
            for (std::size_t i = 0; i < part.size(); ++i) {
                const auto& lane = part[i];
                block[i] = {lane.lane, eng.embed_row(lane.pending), lane.position};
                chain[i] = {lane.lane, lane.pending, lane.position, lane.room};
            }
            const auto record_confidence = [&](std::size_t block_idx, const pair::SlotDraft& item) {
                if (!with_conf) return;
                const auto prev = ms::block_confidence_prev(
                    item.anchor, std::span<const std::uint32_t>(results[item.slot].data(), item.room));
                const auto scores = dd->confidence_host(prev, nullptr, block_idx);
                auto& dst = probabilities[item.slot];
                dst.resize(item.room);
                for (std::uint32_t r = 0; r < item.room; ++r) dst[r] = static_cast<double>(scores[r]);
            };
            dd->forward_blocks(std::span(block).first(part.size()), eng.embed_row(ds::noise_token), nullptr);
            const auto [base, width] = eng.vocab_range();
            if (grouped_draft) {
                eng.head_logits_blocks(dd->y(), part.size() * ds::block, ds::block, dd->packed_logits());
            } else {
                for (std::size_t i = 0; i < part.size(); ++i) {
                    const float* logits = eng.head_logits(dd->y() + i * ds::block * ds::hidden, ds::block);
                    dd->save_block_logits(i, logits, width, nullptr);
                }
            }
            static_assert(sizeof(ds::Candidate) == 2U * sizeof(std::uint32_t));
            // Candidate chain: each lane's block in one payload exchange, lanes in slot order on both ranks. A
            // nonfinite base logit in either half is seen by both ranks at the same lane: both stop there and run the
            // packed full chain over the whole part (it rewrites every lane's drafts), as before.
            if (cand.markov != nullptr) {
                bool done = true;
                std::uint64_t hash = ms::kChainHashSeed;
                for (std::size_t i = 0; i < part.size() && done; ++i) {
                    std::array<std::uint32_t, ds::block> drafted{};
                    done = ms::cand_block(eng, cand, dd->block_logits_row(i, 0U, width), chain[i].anchor, drafted);
                    if (!done) break;
                    hash = ms::chain_hash(hash, drafted);
                    std::copy_n(drafted.begin(), chain[i].room, results[chain[i].slot].begin());
                }
                if (done) {
                    ms::check_chains(eng, cand, hash);
                    for (std::size_t i = 0; i < part.size(); ++i) record_confidence(i, chain[i]);
                    ++packed_draft_passes;
                    packed_draft_lanes += part.size();
                    packed_draft_max = std::max(packed_draft_max, part.size());
                    continue;
                }
            }
            pair::draft_packed_chain<ds::block, kBatch, ds::Candidate>(std::span(chain).first(part.size()), results,
                [&](std::uint32_t depth, std::span<const std::size_t> active,
                    std::span<const std::uint32_t> prev, std::span<ds::Candidate> out) {
                    if (grouped_draft) {
                        std::uint32_t mask = 0U;
                        for (const auto i : active) mask |= 1U << i;
                        dd->apply_packed_transition_bias(depth, mask, prev, out, base, base + width, nullptr);
                        ++packed_pick_fences;
                    } else {
                        for (const auto i : active)
                            out[i] = dd->apply_transition_bias_host(prev[i], dd->block_logits_row(i, depth, width),
                                                                    base, base + width, nullptr);
                        packed_pick_fences += active.size();
                    }
                },
                [&](auto local, auto peer) {
                    eng.exchange_bytes(local.data(), peer.data(), local.size());
                    ++packed_depth_exchanges;
                },
                [](auto local, auto peer) { return ds::combine(local, peer).id; });
            for (std::size_t i = 0; i < part.size(); ++i) record_confidence(i, chain[i]);
            ++packed_draft_passes;
            packed_draft_lanes += part.size();
            packed_draft_max = std::max(packed_draft_max, part.size());
        }
        packed_round_max = std::max(packed_round_max, lanes.size());
    }
    void report_packed_drafts() const {
        std::printf("rank %u: MiniMax packed-dspark passes=%llu lanes=%llu max-blocks=%zu max-round-lanes=%zu "
                    "grouped=%u pick-fences=%llu depth-exchanges=%llu\n",
                    eng.rank(), static_cast<unsigned long long>(packed_draft_passes),
                    static_cast<unsigned long long>(packed_draft_lanes), packed_draft_max, packed_round_max,
                    grouped_draft ? 1U : 0U, static_cast<unsigned long long>(packed_pick_fences),
                    static_cast<unsigned long long>(packed_depth_exchanges));
        const auto markov_stats = cand.markov != nullptr ? cand.markov->stats() : ds::CandMarkov::Stats{};
        std::printf("rank %u: MiniMax dspark markov %s blocks=%llu fallbacks=%llu checks=%llu gate=%s host-waits=%llu "
                    "refused=%llu\n", eng.rank(),
                    cand.markov != nullptr ? "cand" : "full", static_cast<unsigned long long>(cand.blocks),
                    static_cast<unsigned long long>(cand.fallbacks), static_cast<unsigned long long>(cand.checks),
                    cand.markov != nullptr && cand.markov->device_gate() ? "device" : "host",
                    static_cast<unsigned long long>(markov_stats.waits), static_cast<unsigned long long>(markov_stats.refused));
        if (dd != nullptr)
            std::printf("rank %u: MiniMax dspark tp2 %s exchanges=%llu\n", eng.rank(),
                        strix::spec::dspark::output_split::name(dd->split()),
                        static_cast<unsigned long long>(dd->split_exchanges()));
    }
    std::uint64_t packed_draft_passes = 0, packed_draft_lanes = 0;
    std::uint64_t packed_pick_fences = 0, packed_depth_exchanges = 0;
    std::size_t packed_draft_max = 0, packed_round_max = 0;
    // Scored passes call this before the next forward can overwrite last_taps().
    bool commit_taps(std::span<const mm::Row> rows, std::uint64_t append,
                     std::span<const strix::session::SlotRows> lanes, std::span<const std::uint32_t> keep) {
        if (!dd || (append & ~contexts)) throw std::logic_error("sampled step: retired drafter context");
        bool published = false;
        sv::for_each_kept_slot("minimax sampled step", lanes, keep,
            [&](std::uint32_t slot, std::size_t offset, std::uint32_t n) {
                if ((append >> slot) & 1U) {
                    ms::append_draft_taps(*dd, rows[offset], eng.last_taps() + offset * ds::taps * 6144, n, stage);
                    published = true;
                }
            });
        return published;
    }

    // One step; then each slot of `append` gets its committed rows appended (its anchor + the drafts the target accepted:
    // the window's contiguous tap rows, before the next call overwrites them). The rows are staged and appended in one
    // batch by the slot's next block pass or after 32 rows (measurement: with the gate mostly shut every 1-row append
    // cost ~3 ms per cycle; batching changes only the drafter context's bits, the emitted tokens are target-greedy).
    std::vector<std::uint32_t> step(std::span<const mm::Row> rows, std::uint64_t append) {
        if (state_endpoint) {
            if (dd || append || eng.prefill_open())
                throw strix::session::UnsupportedOperation("MiniMax state plain quiescent rows required");
            state_endpoint->reserve_step(rows);
        }
        if ((append & ~contexts) != 0) throw std::runtime_error("step: retired drafter context");
        auto g = eng.step(rows);
        if (conversation && prefix_reuse && !resident_frontiers.empty())
            for (const auto& row : rows)  // upper bound of the rows decode wrote; the lead's store holds the exact frontier
                if (row.slot < resident_frontiers.size() && resident_frontiers[row.slot].rows)
                    resident_frontiers[row.slot].rows = std::max<std::uint64_t>(resident_frontiers[row.slot].rows, row.pos + 1);
        if (dd != nullptr && append != 0) {
            const float* taps = eng.last_taps();
            for (std::size_t i0 = 0; i0 < rows.size();) {
                std::size_t i1 = i0 + 1;
                while (i1 < rows.size() && rows[i1].slot == rows[i0].slot) ++i1;
                if ((append >> rows[i0].slot) & 1U) {
                    const auto keep = ms::kept_rows(rows.subspan(i0, i1 - i0), std::span(g).subspan(i0, i1 - i0));
                    ms::append_draft_taps(*dd, rows[i0], taps + i0 * ds::taps * 6144, keep, stage);
                }
                i0 = i1;
            }
        }
        if (state_endpoint) state_endpoint->stepped(rows,g);
        return g;
    }
};

void follow(mm::Engine&, Runner&, strix::minimax::session::Runtime*);
int resume_check(mm::Engine&, Runner&, const std::string&, unsigned, const std::string&, unsigned);
// Both-rank explicit operator probe. Call instead of starting Lead/HTTP/named
// activity. Identity must be made from the existing compatibility() helper's
// loaded assets/executable/effective-profile record; never from a model label.
int paired_state_probe(mm::Engine&, Runner&, const mm::Options&, const std::string& executable, std::uint64_t budget,
                       std::span<const std::uint32_t> prompt, std::string_view ticket = "state");
} // namespace strix::minimax::serve::native
