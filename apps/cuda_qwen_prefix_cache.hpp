#pragma once

#include "strix/cuda/qwen_prefix_identity.hpp"
#include "strix/serve/engine.hpp"
#include "strix/cuda/qwen_options.hpp"
#include "strix/cuda/qwen_prefix_store.hpp"
#include "strix/cuda/qwen_prefix_pool.hpp"
#include "strix/cuda/vram_guard.hpp"
#include "strix/serve/conversation_snapshot_cache.hpp"
#include "strix/serve/prefix_mark_options.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>

namespace strix::cuda::qwen_prefix {

struct Settings {
    bool enabled = true;
    std::uint32_t block = 256;
    std::uint64_t stride = 16384;
    // Root mark: also checkpoint at the last block boundary inside the request's system + tools prefix
    // (GenerationJob::stable_prefix), so other conversations with that prefix resume there.
    // Opt-in via STRIX_CUDA_QWEN_CACHE_ROOT=1 (or --prefix-cache-root on); default off until measured.
    bool root = default_root_enabled();
    std::optional<std::uint64_t> max_intermediate = {};
    std::uint64_t host_bytes = default_host_budget(), vram_bytes = 0;
    // Reply end (--reply-cache): when a reply finishes, keep the whole lane (rows [0, prompt + reply - 1) + fixed state)
    // in the shared serve::ConversationSnapshotCache, keyed by prompt + reply. A follow-up turn that repeats the reply
    // verbatim resumes there instead of prefilling the reply again. Its EXACT identity (decoded rows == prefilled rows)
    // is the qwen_reply_end_e2e device fixture; it stays off until that fixture passes on the bound device.
    bool reply = false;
    std::uint64_t reply_bytes = 2ULL << 30;
};

inline serve::KeepIdentity reply_identity(const ModelContentIdentity& identity, bool mtp) noexcept {
    serve::KeepIdentity out;
    std::memcpy(&out.model, identity.bytes.data(), sizeof(out.model));
    out.variant = mtp ? 1 : 0;
    return out;
}

class Cache {
    struct Usage { std::atomic<std::uint64_t> vram{0}; };
    Settings settings_;
    bool mtp_;
    std::uint64_t target_;
    std::shared_ptr<Usage> usage_ = std::make_shared<Usage>();
    std::shared_ptr<SlabPool> host_pool_;
    ModelContentIdentity identity_;
    std::unique_ptr<PrefixStateCache> store_;
    std::atomic<std::uint64_t> restore_failures_{0};
    std::atomic<double> capture_ms_{0}, capture_alloc_ms_{0}, capture_copy_ms_{0};
    // Reply end: shared keep policy + payloads; one pinned staging buffer for the device copies.
    mutable std::mutex reply_mutex_;
    std::unique_ptr<serve::ConversationSnapshotCache> reply_;
    serve::KeepIdentity reply_id_;
    std::uint64_t reply_next_ = 0;
    std::shared_ptr<std::byte> staging_;
    std::uint64_t staging_bytes_ = 0;
    double reply_capture_ms_ = 0, reply_restore_ms_ = 0;
    std::uint64_t reply_skipped_ = 0;

    std::byte* staging(std::uint64_t bytes) {
        if (bytes <= staging_bytes_) return staging_.get();
        staging_.reset();
        staging_bytes_ = 0;
        void* ptr = nullptr;
        if (cudaMallocHost(&ptr, bytes) != cudaSuccess) { (void)cudaGetLastError(); throw PrefixCacheAllocationFailure(); }
        staging_ = std::shared_ptr<std::byte>(static_cast<std::byte*>(ptr), [](std::byte* p) { cudaFreeHost(p); });
        staging_bytes_ = bytes;
        return staging_.get();
    }

    std::uint64_t restore_reply(qwen_prefill::Prefill& engine, qwen_prefill::SessionId session,
                                std::span<const std::uint32_t> prompt, double& ms) {
        if (!reply_) return 0;
        std::lock_guard lock(reply_mutex_);
        const auto* entry = reply_->lookup(reply_id_, prompt);
        if (!entry) return 0;
        const auto id = entry->id;
        const auto frontier = entry->frontier;
        const auto* state = reply_->state(id);
        if (!state || frontier >= prompt.size() || frontier > engine.capacity(session)) return 0;
        if (!reply_->acquire(id)) return 0;
        try {
            const auto rows = frontier * engine.row_bytes();
            if (state->size() != rows + engine.fixed_bytes()) throw std::runtime_error("reply state size mismatch");
            const auto begin = std::chrono::steady_clock::now();
            auto* stage = staging(state->size());
            std::memcpy(stage, state->data(), state->size());
            engine.import_state(session, frontier, {{0, frontier, stage}}, stage + rows);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            reply_restore_ms_ += ms;
            reply_->touch(id);
            reply_->release(id);
            return frontier;
        } catch (const std::exception& ex) {
            reply_->release(id);
            ++restore_failures_;
            std::cerr << "qwen reply restore skipped: " << ex.what() << std::endl;
            return 0;
        }
    }

public:
    struct Plan {
        std::vector<std::uint64_t> stops, selected;
        bool bounded = false;
        std::uint64_t root = 0, ephemeral = 0, end = 0;

        bool publishes(std::uint64_t p) const {
            return std::binary_search(selected.begin(), selected.end(), p);
        }
        bool intermediate(std::uint64_t p) const { return bounded && p != root && p != ephemeral && p != end; }
    };

    Cache(const qwen_prefill::Config& config, const Settings& settings)
        : settings_(settings), mtp_(!config.mtp_sidecar_gguf.empty()), target_(qwen_options::numerical_identity(config).hash) {
        if (settings_.enabled) {
            qwen_route::require_composition(qwen_route::environment(config.moe_route_bf16).enabled,
                qwen_route::Composition::prefix_cache);
            identity_ = identity_key(identity_fields(config, settings_.block));
            PrefixStateCachePolicy policy;
            policy.host_byte_budget = settings_.host_bytes + settings_.vram_bytes;
            policy.retention = PrefixCacheRetention::lru;
            const auto row_slot_bytes = settings_.block * (12ULL + (mtp_ ? 1ULL : 0ULL)) * (2048 + 256);
            host_pool_ = std::make_shared<SlabPool>(settings_.host_bytes, row_slot_bytes,
                [](std::uint64_t bytes) -> PrefixCacheBuffer {
                    void* ptr = nullptr;
                    if (cudaMallocHost(&ptr, bytes) != cudaSuccess) {
                        (void)cudaGetLastError();
                        throw PrefixCacheAllocationFailure();
                    }
                    return {std::shared_ptr<std::byte>(static_cast<std::byte*>(ptr), [](std::byte* p) { cudaFreeHost(p); }), bytes};
                });
            store_ = std::make_unique<PrefixStateCache>(policy, [usage = usage_, pool = host_pool_, settings](std::uint64_t bytes) -> PrefixCacheBuffer {
                void* ptr = nullptr;
                const bool device = bytes <= settings.vram_bytes - usage->vram.load();
                if (!device) return pool->allocate(bytes);
                strix::cuda::require_vram(bytes, "prefix cache");
                const auto rc = cudaMalloc(&ptr, bytes);
                if (rc != cudaSuccess) { (void)cudaGetLastError(); throw PrefixCacheAllocationFailure(); }
                usage->vram.fetch_add(bytes);
                return {std::shared_ptr<std::byte>(static_cast<std::byte*>(ptr), [usage, bytes](std::byte* p) {
                    cudaFree(p);
                    usage->vram.fetch_sub(bytes);
                }), bytes};
            });
            if (settings_.reply) {
                reply_ = std::make_unique<serve::ConversationSnapshotCache>(settings_.reply_bytes);
                reply_id_ = reply_identity(identity_, mtp_);
            }
        }
        std::cerr << "strix-cuda-qwen-serve: prefix cache " << (settings_.enabled ? "on" : "off")
                  << ", host " << settings_.host_bytes / 1048576 << " MiB, VRAM " << settings_.vram_bytes / 1048576
                  << " MiB, block " << settings_.block << ", stride " << settings_.stride
                  << ", intermediate limit " << (settings_.max_intermediate ? std::to_string(*settings_.max_intermediate) : "grid")
                  << ", root " << (settings_.root ? "on" : "off") << ", reply " << (reply_ ? "on" : "off")
                  << " (" << settings_.reply_bytes / 1048576 << " MiB)" << std::endl;
    }

    bool enabled() const { return bool(store_); }

    Plan plan(const serve::GenerationJob& job, std::uint64_t restored) const {
        Plan p;
        if (!enabled()) return p;
        const auto n = job.prompt.size();
        const auto root = settings_.root ? job.stable_prefix : 0U;
        const auto ephemeral = settings_.root ? job.ephemeral_prefix : 0U;
        p.stops = capture_points(n, settings_.block, restored, settings_.stride, root, {}, {}, 0U, true, ephemeral);
        // The full grid still ends prefill chunks; publication preserves the
        // chunk schedule and the family's numerical identity.
        if (settings_.max_intermediate) {
            p.bounded = true;
            p.root = session::root_mark(root, n, settings_.block, 2);
            p.ephemeral = session::root_mark(ephemeral, n, settings_.block, 2);
            if (!p.stops.empty()) p.end = p.stops.back();
            p.selected = capture_points(n, settings_.block, restored, settings_.stride, root,
                                         settings_.max_intermediate, job.message_starts,
                                         *settings_.max_intermediate ? serve::prefix_replay_tail() : 0U, mtp_,
                                         ephemeral);
        } else p.selected = p.stops;
        return p;
    }

    std::uint64_t restore(qwen_prefill::Prefill& engine, qwen_prefill::SessionId session,
                          const std::vector<std::uint32_t>& prompt, double& ms) {
        ms = 0;
        if (!store_ || prompt.size() < 2) return 0;
        if (const auto kept = restore_reply(engine, session, prompt, ms)) return kept;
        if (prompt.size() - 1 <= settings_.block) return 0;
        try {
            const auto cp = store_->find_longest(identity_, prompt, settings_.block, lookup_limit(prompt.size()), true, {},
                [&](const PrefixCacheCheckpoint& candidate) { return boundary_matches(candidate, prompt, mtp_); });
            if (!cp) return 0;
            std::vector<qwen_prefill::RowSegment> segments;
            for (const auto& seg : cp->segments)
                segments.push_back({seg->block_index * seg->block_rows, seg->block_rows, seg->payload.data.get()});
            const auto begin = std::chrono::steady_clock::now();
            engine.import_state(session, cp->position, segments, cp->fixed.data.get(), target_);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            return cp->position;
        } catch (const std::exception& ex) {
            ++restore_failures_;
            std::cerr << "qwen prefix restore skipped: " << ex.what() << std::endl;
            return 0;
        }
    }

    double capture(qwen_prefill::Prefill& engine, qwen_prefill::SessionId session,
                  const std::vector<std::uint32_t>& prompt, std::uint64_t position, bool intermediate) noexcept {
        if (!store_) return 0;
        CaptureTiming timing;
        try {
            qwen_prefix::capture(*store_, identity_, prompt, settings_.block, position, mtp_, engine.row_bytes(), engine.fixed_bytes(),
                [&](const std::vector<qwen_prefill::RowSegment>& segments, void* fixed) {
                    engine.export_segments(session, segments, fixed);
                }, &timing, intermediate);
        } catch (const std::exception& ex) {
            store_->record_capture_failure();
            std::cerr << "qwen prefix capture skipped: " << ex.what() << std::endl;
        } catch (...) {
            store_->record_capture_failure();
            std::cerr << "qwen prefix capture skipped: unknown failure" << std::endl;
        }
        capture_ms_.fetch_add(timing.ms);
        capture_alloc_ms_.fetch_add(timing.alloc_ms);
        capture_copy_ms_.fetch_add(timing.copy_ms);
        return timing.ms;
    }

    // Whole-lane state at the end of a finished reply (prompt + emitted). Returns the copy time in ms (0: not kept:
    // off, the session length is not prompt + emitted - 1, or the payload does not fit the budget).
    double capture_reply(qwen_prefill::Prefill& engine, qwen_prefill::SessionId session,
                         std::span<const std::uint32_t> prompt, std::span<const std::uint32_t> emitted) noexcept {
        if (!reply_) return 0;
        std::lock_guard lock(reply_mutex_);
        const auto begin = std::chrono::steady_clock::now();
        try {
            const auto frontier = reply_frontier(prompt.size(), emitted.size(), engine.length(session));
            if (!frontier) { ++reply_skipped_; return 0; }
            const auto rows = frontier * engine.row_bytes();
            const auto bytes = rows + engine.fixed_bytes();
            serve::KeepCandidate c;
            c.id = ++reply_next_;
            c.identity = reply_id_;
            c.kind = serve::KeepKind::reply_end;
            c.ids.reserve(prompt.size() + emitted.size());
            c.ids.insert(c.ids.end(), prompt.begin(), prompt.end());
            c.ids.insert(c.ids.end(), emitted.begin(), emitted.end());  // key: the frontier rows + the pending token
            c.frontier = frontier;
            if (!reply_->make_room(bytes, c.identity, c.ids)) { reply_->note_refused(); return 0; }
            auto* stage = staging(bytes);
            engine.export_segments(session, {{0, frontier, stage}}, stage + rows);
            std::vector<std::uint8_t> state(bytes);
            std::memcpy(state.data(), stage, bytes);
            if (!reply_->prepare(std::move(c), std::move(state))) return 0;
            std::vector<std::uint64_t> victims;
            if (!reply_->victims(victims)) { reply_->commit(false); return 0; }
            for (const auto id : victims) reply_->erase(id, serve::KeepEvict::replaced);
            reply_->commit(reply_->pending_fits());
        } catch (const std::exception& ex) {
            reply_->commit(false);
            ++reply_skipped_;
            std::cerr << "qwen reply capture skipped: " << ex.what() << std::endl;
            return 0;
        } catch (...) {
            reply_->commit(false);
            ++reply_skipped_;
            return 0;
        }
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        reply_capture_ms_ += ms;
        return ms;
    }

    std::string stats_json() const {
        const auto s = store_ ? store_->stats() : PrefixStateCacheStats{};
        const auto host = host_pool_ ? host_pool_->usage() : SlabPool::Usage{};
        std::ostringstream out;
        out << "{\"enabled\":" << (enabled() ? "true" : "false") << ",\"lookups\":" << s.lookups
            << ",\"hits\":" << s.host_hits << ",\"hit_tokens\":" << s.hit_tokens << ",\"captures\":" << s.inserted
            << ",\"bytes\":" << s.host_bytes << ",\"evictions\":" << s.evicted << ",\"budget_skips\":" << s.budget_skips
            << ",\"capture_failures\":" << s.capture_failures << ",\"restore_failures\":" << restore_failures_.load()
            << ",\"capture_ms\":" << capture_ms_.load() << ",\"capture_alloc_ms\":" << capture_alloc_ms_.load()
            << ",\"capture_copy_ms\":" << capture_copy_ms_.load()
            << ",\"host_bytes\":" << host.live << ",\"host_reserved_bytes\":" << host.reserved
            << ",\"vram_bytes\":" << usage_->vram.load();
        {
            std::lock_guard lock(reply_mutex_);
            const auto r = reply_ ? reply_->stats() : serve::KeepStats{};
            out << ",\"reply\":{\"enabled\":" << (reply_ ? "true" : "false") << ",\"hits\":" << r.hits
                << ",\"misses\":" << r.misses << ",\"stores\":" << r.stores << ",\"refused\":" << r.refused
                << ",\"skipped\":" << reply_skipped_ << ",\"evictions\":" << r.evictions
                << ",\"hit_tokens\":" << r.hit_tokens[static_cast<int>(serve::KeepKind::reply_end)]
                << ",\"bytes\":" << r.bytes << ",\"entries\":" << r.entries << ",\"budget\":" << r.budget
                << ",\"capture_ms\":" << reply_capture_ms_ << ",\"restore_ms\":" << reply_restore_ms_ << '}';
        }
        out << '}';
        return out.str();
    }
};

}  // namespace strix::cuda::qwen_prefix
