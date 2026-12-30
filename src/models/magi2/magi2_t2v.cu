#include "strix/models/magi2/magi2_t2v.hpp"
#include "strix/models/magi2/magi2_dit_ops.cuh"
#include "strix/models/magi2/magi2_expert_cache.hpp"
#include "strix/models/magi2/magi2_turbovaed.cuh"
#include "strix/models/magi2/magi2_video_writer.hpp"
#include "strix/cuda/core/staged_upload.hpp"
#include "strix/cuda/core/bank_read.hpp"
#include "strix/exec/static_bank.hpp"
#include "strix/env_flags.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <random>
#include <unordered_map>
#include <utility>

namespace strix::magi2::t2v {
namespace {
using namespace dit_ops;
using namespace cuda_block;
using core::checked;
using File = cuda::core::PositionedFile;
using Ring = cuda::core::PinnedUploadRing;
using Tensor = safetensors::TensorView;

// Use the upload stream for compute too. Stream-ordered frees keep borrowed
// roles live until their last consumer, including on exceptional exits.
struct Pool {
    cudaStream_t s;
    std::vector<void *> allocations;
    explicit Pool(cudaStream_t stream) : s(stream) {}
    Pool(const Pool &) = delete;
    ~Pool() {
        for (auto p : allocations)
            cudaFreeAsync(p, s);
    }
    template <class T = float> T *alloc(size_t n) {
        allocations.push_back(nullptr);
        checked(cudaMallocAsync(&allocations.back(), n * sizeof(T), s));
        return static_cast<T *>(allocations.back());
    }
};

struct Runner final : DeviceState::Binding {
    const Job &job;
    const safetensors::Checkpoint &cp;
    const SweepScheduler &sweep;
    sequence::Builder seq;
    std::map<fs::path, File> files;
    Ring ring;
    cudaStream_t s;
    Pool mem;
    size_t n;
    unsigned *mods, *ids, *cursor, *offset, *order;
    float *angles, *normed, *branch, *split_rows, *merged, *probs, *head_input, *head_output, *shared_result;
    Mix *mixes;
    core::Scratch scratch;
    unsigned char *slots = nullptr;
    float2 *head_scales_dev;
    std::vector<bool> head_scales_uploaded;
    DeviceState state;
    using Cache = exec::StaticBank;
    using Clock = std::chrono::steady_clock;
    static constexpr Bytes heads = moe_layers * router_heads, bytes = experts_per_head * slot_bytes;
    static constexpr Bytes gib = 1ULL << 30;
    static constexpr Bytes fixed_cache_cap = 12 * gib;
    static constexpr std::size_t upload_ring_slots = 8U;
    static constexpr std::size_t upload_ring_slot_bytes = std::size_t{16} << 20U; // 128 MiB total pinned ring
    static constexpr std::size_t kPrefetchSlots = 4U;
    struct Release {
        void operator()(unsigned char *p) const {
            ::operator delete(p, std::align_val_t{File::kAlign});
        }
    };
    using Buffer = std::unique_ptr<unsigned char, Release>;
    struct PinnedRelease {
        void operator()(unsigned char *p) const noexcept {
            if (p) (void)cudaFreeHost(p);
        }
    };
    using PinnedBuffer = std::unique_ptr<unsigned char, PinnedRelease>;
    struct SlotRun {
        std::size_t start = 0;
        std::size_t count = 0;
    };
    struct PrefetchSlot {
        Buffer fallback_buf;
        PinnedBuffer pinned_buf;
        unsigned char *ptr = nullptr;
        bool pinned = false;
        cudaEvent_t upload_done = nullptr;
        bool upload_in_flight = false;
        std::optional<Bytes> index;
        std::vector<SlotRun> runs;
        std::vector<std::uint64_t> miss_ids;
        std::vector<unsigned> vram_misses;
        std::vector<std::int32_t> vram_slot_map;
        std::vector<std::future<void>> futures;
        bool empty_sparse = false;

        PrefetchSlot() = default;
        PrefetchSlot(const PrefetchSlot &) = delete;
        PrefetchSlot &operator=(const PrefetchSlot &) = delete;
        PrefetchSlot(PrefetchSlot &&o) noexcept
            : fallback_buf(std::move(o.fallback_buf)), pinned_buf(std::move(o.pinned_buf)),
              ptr(std::exchange(o.ptr, nullptr)), pinned(std::exchange(o.pinned, false)),
              upload_done(std::exchange(o.upload_done, nullptr)),
              upload_in_flight(std::exchange(o.upload_in_flight, false)),
              index(std::exchange(o.index, std::nullopt)), runs(std::move(o.runs)),
              miss_ids(std::move(o.miss_ids)), vram_misses(std::move(o.vram_misses)),
              vram_slot_map(std::move(o.vram_slot_map)),
              futures(std::move(o.futures)), empty_sparse(std::exchange(o.empty_sparse, false)) {}
        PrefetchSlot &operator=(PrefetchSlot &&) = delete;

        ~PrefetchSlot() {
            // Drain all read futures first before buffers/files unwind (zero UAF).
            drain_reads_noexcept();
            if (upload_done != nullptr) {
                if (upload_in_flight) {
                    (void)cudaEventSynchronize(upload_done);
                    upload_in_flight = false;
                }
                (void)cudaEventDestroy(upload_done);
                upload_done = nullptr;
            }
        }

        void drain_reads_noexcept() noexcept {
            for (auto &f : futures) {
                if (f.valid()) {
                    try {
                        f.wait();
                    } catch (...) {
                    }
                }
            }
            futures.clear();
            index.reset();
            runs.clear();
            miss_ids.clear();
            vram_misses.clear();
            vram_slot_map.clear();
            empty_sparse = false;
        }
    };
    struct RangeKey {
        const File *file;
        std::uint64_t offset;
        std::uint64_t size;
        bool operator==(const RangeKey &) const = default;
    };
    struct RangeKeyHash {
        std::size_t operator()(const RangeKey &k) const noexcept {
            std::size_t h = std::hash<const void *>{}(k.file);
            h ^= std::hash<std::uint64_t>{}(k.offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<std::uint64_t>{}(k.size) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    static constexpr std::size_t sparse_fallback_threshold = 192;
    static constexpr std::size_t expert_bitset_words = (experts_per_head + 63U) / 64U;
    using HeadBitset = std::array<std::uint64_t, expert_bitset_words>;
    Cache cache{heads, bytes, 0, 0};
    std::vector<unsigned char *> device;
    std::vector<Buffer> host;
    File pack;
    Clock::time_point start;
    unsigned step = 0;
    Bytes hits[3]{};
    // Per-step split timing and exact I/O telemetry.
    double ssd_wait_ms = 0.0, gpu_wait_ms = 0.0, exp_cache_copy_ms = 0.0;
    Bytes expert_bytes_read = 0, fixed_bytes_read = 0;
    Bytes sparse_heads = 0, disk_heads_routed = 0, disk_experts_active = 0;
    // Cross-step disk expert overlap telemetry (for P1-3 per-expert tiering decision).
    std::vector<HeadBitset> prev_disk_experts;
    std::vector<HeadBitset> curr_disk_experts;
    std::vector<HeadBitset> seen_disk_experts;
    Bytes disk_experts_overlap = 0, unique_disk_experts_total = 0;
    // Bounded host RAM cache for dense/fixed tensors and tiny secondary scales.
    Bytes fixed_budget = 0, fixed_used = 0;
    std::unordered_map<RangeKey, Buffer, RangeKeyHash> fixed_cache;
    std::unordered_map<RangeKey, float, RangeKeyHash> scalar_cache;
    std::unordered_map<Bytes, std::array<float2, experts_per_head>> head_scale_cache;
    // Sparse routed-only expert fetch state (default ON for Tier::disk banks; opt-out via STRIX_MAGI2_SPARSE_IO=0).
    bool sparse_io = true;
    // Per-expert hot cache for Tier::disk heads (default ON when sparse_io; opt out via STRIX_MAGI2_EXPERT_CACHE=0).
    bool expert_cache_enabled = false;
    ExpertCacheIndex expert_cache_index;
    Buffer expert_cache_slab;
    // Per-expert VRAM pool (default ON when sparse_io; opt out via STRIX_MAGI2_VRAM_EXPERT_CACHE=0).
    bool vram_expert_cache_enabled = false;
    ExpertCacheIndex vram_cache_index;
    unsigned char *vram_pool = nullptr;
    std::size_t vram_scratch_base = 0;
    std::int32_t *head_slot_maps_dev = nullptr;
    std::vector<std::array<std::int32_t, experts_per_head>> head_slot_maps_host;
    std::optional<Bytes> active_layer;
    std::vector<unsigned> host_ids;
    std::array<std::vector<unsigned>, router_heads> layer_active;
    // Separate future holder for step-0 Tier::host fills (they write into their own host[i] buffer).
    std::optional<Bytes> host_pending_index;
    std::vector<std::future<void>> host_pending;
    // Destroy prefetch_slots before files, pack, and ring (reverse member order).
    std::vector<PrefetchSlot> prefetch_slots;

    static std::vector<SlotRun> coalesce_runs(const std::vector<unsigned> &active) {
        std::vector<SlotRun> runs;
        for (unsigned id : active) {
            if (!runs.empty() && runs.back().start + runs.back().count == id) {
                ++runs.back().count;
            } else {
                runs.push_back({id, 1});
            }
        }
        return runs;
    }

    static std::vector<std::future<void>> read_sparse_bank(std::vector<cuda::core::BankPlane> planes,
                                                           unsigned char *dst, std::size_t stride,
                                                           const std::vector<SlotRun> &runs,
                                                           std::size_t workers) {
        std::vector<std::future<void>> tasks;
        if (!workers || !stride || planes.empty() || runs.empty())
            throw std::invalid_argument("invalid sparse bank read");
        for (auto p : planes)
            if (!p.file || !p.bytes || p.bytes > stride || p.destination > stride - p.bytes)
                throw std::invalid_argument("invalid bank plane");
        const auto chunk = (std::max)(std::size_t{1}, (8U << 20) / stride);
        std::vector<SlotRun> items;
        for (auto run : runs) {
            for (std::size_t off = 0; off < run.count; off += chunk) {
                items.push_back({run.start + off, (std::min)(chunk, run.count - off)});
            }
        }
        workers = (std::min)(workers, items.size());
        for (std::size_t w = 0; w < workers; ++w) {
            tasks.emplace_back(std::async(std::launch::async, [=] {
                constexpr auto alignment = std::align_val_t{File::kAlign};
                const auto capacity = chunk * stride + 2 * File::kAlign;
                Buffer scratch(static_cast<unsigned char *>(::operator new(capacity, alignment)));
                for (std::size_t idx = w; idx < items.size(); idx += workers) {
                    const auto item = items[idx];
                    for (auto p : planes) {
                        auto out = dst + item.start * stride + p.destination;
                        auto offset = p.offset + item.start * p.bytes;
                        if (p.bytes == stride && !(reinterpret_cast<std::uintptr_t>(out) % File::kAlign) &&
                            !(offset % File::kAlign)) {
                            p.file->read_exact(offset, item.count * stride, out);
                        } else {
                            p.file->read_exact(offset, item.count * p.bytes, scratch.get(), capacity);
                            for (std::size_t k = 0; k < item.count; ++k)
                                std::memcpy(out + k * stride, scratch.get() + k * p.bytes, p.bytes);
                        }
                    }
                }
            }));
        }
        return tasks;
    }

    unsigned char *expert_slab_ptr(std::uint32_t slot) const noexcept {
        return expert_cache_slab.get() + static_cast<std::size_t>(slot) * slot_bytes;
    }

    unsigned char *vram_slot_ptr(std::size_t phys) const noexcept {
        return vram_pool + static_cast<Bytes>(phys) * slot_bytes;
    }

    std::uint32_t cache_step() const noexcept { return step + 1U; }

    unsigned char *host_buffer(Bytes i) {
        auto &buf = host.at(i - cache.device_count);
        if (!buf) buf.reset(static_cast<unsigned char *>(::operator new(bytes, std::align_val_t{File::kAlign})));
        return buf.get();
    }

    void wait_slot_upload_timed(PrefetchSlot &slot) {
        if (slot.upload_in_flight && slot.upload_done != nullptr) {
            auto t0 = Clock::now();
            checked(cudaEventSynchronize(slot.upload_done));
            gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            slot.upload_in_flight = false;
        }
    }

    void wait_slot_reads(PrefetchSlot &slot) {
        if (slot.futures.empty()) return;
        auto t0 = Clock::now();
        std::exception_ptr first_error;
        for (auto &read : slot.futures) {
            if (!read.valid()) continue;
            try {
                read.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        slot.futures.clear();
        if (first_error) std::rethrow_exception(first_error);
    }

    void wait_host_prefetch() {
        if (host_pending.empty()) {
            host_pending_index.reset();
            return;
        }
        auto t0 = Clock::now();
        std::exception_ptr first_error;
        for (auto &read : host_pending) {
            if (!read.valid()) continue;
            try {
                read.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        host_pending.clear();
        host_pending_index.reset();
        if (first_error) std::rethrow_exception(first_error);
    }

    PrefetchSlot *find_slot(Bytes index) {
        for (auto &slot : prefetch_slots) {
            if (slot.index && *slot.index == index) return &slot;
        }
        return nullptr;
    }

    PrefetchSlot *try_acquire_free_slot() {
        // Non-blocking: return a slot only if it has no pending read and no in-flight H2D upload.
        for (auto &slot : prefetch_slots) {
            if (slot.index.has_value()) continue;
            if (!slot.upload_in_flight) return &slot;
            if (slot.upload_done != nullptr) {
                const cudaError_t q = cudaEventQuery(slot.upload_done);
                if (q == cudaSuccess) {
                    slot.upload_in_flight = false;
                    return &slot;
                }
                if (q != cudaErrorNotReady) checked(q);
            }
        }
        return nullptr;
    }

    PrefetchSlot *acquire_free_slot_blocking() {
        if (PrefetchSlot *slot = try_acquire_free_slot()) return slot;
        // Demand path only: wait for the first unassigned slot whose previous H2D upload is still in flight.
        for (auto &slot : prefetch_slots) {
            if (!slot.index.has_value()) {
                wait_slot_upload_timed(slot);
                return &slot;
            }
        }
        return nullptr;
    }

    bool has_unassigned_slot() const noexcept {
        for (const auto &slot : prefetch_slots) {
            if (!slot.index.has_value()) return true;
        }
        return false;
    }

    std::size_t free_slot_count() {
        // Only count slots that are immediately usable without stalling on an in-flight upload.
        std::size_t n_free = 0;
        for (auto &slot : prefetch_slots) {
            if (slot.index.has_value()) continue;
            if (slot.upload_in_flight && slot.upload_done != nullptr) {
                const cudaError_t q = cudaEventQuery(slot.upload_done);
                if (q == cudaSuccess) {
                    slot.upload_in_flight = false;
                } else if (q == cudaErrorNotReady) {
                    continue;
                } else {
                    checked(q);
                }
            }
            ++n_free;
        }
        return n_free;
    }

    void upload_from_host_timed(void *dst, const void *src, std::size_t sz) {
        auto t0 = Clock::now();
        ring.upload_from_host(dst, src, sz);
        gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void drain_timed() {
        auto t0 = Clock::now();
        ring.drain();
        gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void upload_tensor(const Tensor &t, void *dst) {
        File &f = file(t);
        RangeKey key{&f, t.offset, t.size};
        if (auto it = fixed_cache.find(key); it != fixed_cache.end()) {
            upload_from_host_timed(dst, it->second.get(), t.size);
            return;
        }
        const std::size_t padded = static_cast<std::size_t>(t.size + 2 * File::kAlign);
        if (fixed_used + padded <= fixed_budget) {
            Buffer buf;
            try {
                buf.reset(static_cast<unsigned char *>(::operator new(padded, std::align_val_t{File::kAlign})));
            } catch (const std::bad_alloc &) {
                buf.reset();
            }
            if (buf) {
                auto t0 = Clock::now();
                f.read_exact(t.offset, t.size, buf.get(), padded);
                ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                fixed_bytes_read += t.size;
                auto *ptr = buf.get();
                fixed_used += padded;
                fixed_cache.emplace(key, std::move(buf));
                upload_from_host_timed(dst, ptr, t.size);
                return;
            }
        }
        const Ring::FileRange range{&f, t.offset, dst, static_cast<std::size_t>(t.size)};
        auto t0 = Clock::now();
        ring.upload_file_ranges(std::span<const Ring::FileRange>(&range, 1),
                                job.io_threads > 0 ? static_cast<unsigned>(job.io_threads) : 0U);
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        fixed_bytes_read += t.size;
    }

    float read_scalar(const Tensor &t) {
        File &f = file(t);
        RangeKey key{&f, t.offset, sizeof(float)};
        if (auto it = scalar_cache.find(key); it != scalar_cache.end()) return it->second;
        alignas(File::kAlign) unsigned char buf[File::kAlign * 2U]{};
        float val = 0.f;
        auto t0 = Clock::now();
        f.read_exact(t.offset, sizeof(val), buf, sizeof(buf));
        std::memcpy(&val, buf, sizeof(val));
        ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        fixed_bytes_read += sizeof(val);
        scalar_cache.emplace(key, val);
        return val;
    }

    std::vector<cuda::core::BankPlane> bank_planes(Bytes l, Bytes h) {
        auto key = sweep.cold(l)[h * experts_per_head];
        std::vector<cuda::core::BankPlane> planes;
        if (pack.is_open()) {
            planes.push_back({&pack, key * slot_bytes, slot_bytes, 0});
        } else {
            auto p = prefix(l + dit::first_moe) + "mlp.moe_mlp.";
            auto &gate = cp.projections.at(p + "W_gate_up.weight");
            auto &down = cp.projections.at(p + "W_down.weight");
            const Tensor *t[] = {&gate.codes, &gate.scales, &down.codes, &down.scales};
            for (size_t j = 0; j < 4; ++j)
                planes.push_back({&file(*t[j]), t[j]->offset + key % experts_per_layer * span_bytes[j],
                                  span_bytes[j], slot_offsets[j]});
        }
        return planes;
    }

    void prefetch(Bytes i, bool allow_wait = false) {
        if (i >= heads || cache.source(i, step != 0) != Cache::Tier::disk) return;
        const auto l = i / router_heads, h = i % router_heads;
        if (cache.tier(i) == Cache::Tier::host) {
            if (host_pending_index) return;
            auto planes = bank_planes(l, h);
            host_pending = cuda::core::read_bank(std::move(planes), host_buffer(i), slot_bytes,
                                                 experts_per_head, job.io_threads);
            host_pending_index = i;
            expert_bytes_read += bytes;
            return;
        }
        // Both Tier::disk and step-0 Tier::device use prefetch_slots (never host_buffer).
        // Sparse reads apply ONLY to uncached Tier::disk banks (never half-fill VRAM/RAM banks).
        const bool want_sparse = sparse_io && cache.tier(i) == Cache::Tier::disk;
        if (want_sparse && active_layer != l) return;
        if (find_slot(i)) return;
        PrefetchSlot *slot = allow_wait ? acquire_free_slot_blocking() : try_acquire_free_slot();
        if (!slot) return;
        auto planes = bank_planes(l, h);
        slot->runs.clear();
        slot->miss_ids.clear();
        slot->vram_misses.clear();
        slot->vram_slot_map.clear();
        slot->empty_sparse = false;
        if (want_sparse) {
            const auto &active = layer_active[h];
            if (vram_expert_cache_enabled) {
                slot->vram_slot_map.resize(experts_per_head);
                for (std::size_t e = 0; e < experts_per_head; ++e) {
                    slot->vram_slot_map[e] = static_cast<std::int32_t>(vram_scratch_base + e);
                }
                if (active.empty()) {
                    slot->empty_sparse = true;
                    slot->index = i;
                    return;
                }
                const std::uint32_t cstep = cache_step();
                std::vector<std::pair<unsigned, std::uint32_t>> hit_copies;
                slot->vram_misses.reserve(active.size());
                slot->miss_ids.reserve(active.size());
                if (expert_cache_enabled) hit_copies.reserve(active.size());
                for (unsigned e : active) {
                    const std::uint32_t vram_slot =
                        vram_cache_index.lookup_hit(static_cast<std::uint32_t>(i), e, cstep);
                    if (vram_slot != ExpertCacheIndex::kInvalid) {
                        slot->vram_slot_map[e] = static_cast<std::int32_t>(vram_slot);
                        continue;
                    }
                    slot->vram_misses.push_back(e);
                    if (expert_cache_enabled) {
                        const std::uint32_t cached =
                            expert_cache_index.lookup_hit(static_cast<std::uint32_t>(i), e, cstep);
                        if (cached != ExpertCacheIndex::kInvalid) {
                            hit_copies.emplace_back(e, cached);
                        } else {
                            slot->miss_ids.push_back(e);
                        }
                    } else {
                        slot->miss_ids.push_back(e);
                    }
                }
                // Launch NVMe miss reads first so RAM hit memcpy overlaps with SSD I/O.
                if (!slot->miss_ids.empty()) {
                    slot->futures = cuda::core::read_sparse_bank_planes(
                        std::move(planes), slot->miss_ids, slot->ptr, slot_bytes, experts_per_head,
                        job.io_threads);
                    expert_bytes_read += static_cast<Bytes>(slot->miss_ids.size()) * slot_bytes;
                    ++sparse_heads;
                }
                if (!hit_copies.empty()) {
                    const auto t0 = Clock::now();
                    for (const auto [e, cached] : hit_copies) {
                        std::memcpy(slot->ptr + static_cast<std::size_t>(e) * slot_bytes,
                                    expert_slab_ptr(cached), slot_bytes);
                    }
                    exp_cache_copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                }
                slot->index = i;
                return;
            }
            if (!active.empty() && expert_cache_enabled) {
                const std::uint32_t cstep = cache_step();
                std::vector<std::pair<unsigned, std::uint32_t>> hit_copies;
                hit_copies.reserve(active.size());
                slot->miss_ids.reserve(active.size());
                for (unsigned e : active) {
                    const std::uint32_t cached =
                        expert_cache_index.lookup_hit(static_cast<std::uint32_t>(i), e, cstep);
                    if (cached != ExpertCacheIndex::kInvalid) {
                        hit_copies.emplace_back(e, cached);
                    } else {
                        slot->miss_ids.push_back(e);
                    }
                }
                slot->runs = coalesce_runs(active);
                // Launch NVMe miss reads first so hit memcpy overlaps with SSD I/O
                // (miss_ids and hit_copies are strictly disjoint expert slots).
                if (!slot->miss_ids.empty()) {
                    slot->futures = cuda::core::read_sparse_bank_planes(
                        std::move(planes), slot->miss_ids, slot->ptr, slot_bytes, experts_per_head,
                        job.io_threads);
                    expert_bytes_read += static_cast<Bytes>(slot->miss_ids.size()) * slot_bytes;
                    ++sparse_heads;
                }
                if (!hit_copies.empty()) {
                    const auto t0 = Clock::now();
                    for (const auto [e, cached] : hit_copies) {
                        std::memcpy(slot->ptr + static_cast<std::size_t>(e) * slot_bytes,
                                    expert_slab_ptr(cached), slot_bytes);
                    }
                    exp_cache_copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                }
                slot->index = i;
                return;
            }
            if (!active.empty() && active.size() < sparse_fallback_threshold) {
                slot->runs = coalesce_runs(active);
                slot->futures = read_sparse_bank(std::move(planes), slot->ptr, slot_bytes, slot->runs,
                                                 job.io_threads);
                slot->index = i;
                expert_bytes_read += static_cast<Bytes>(active.size()) * slot_bytes;
                ++sparse_heads;
                return;
            }
            if (active.empty()) {
                // No active experts in range (e.g. invalid route to be flagged by bucket<>): skip disk I/O.
                slot->empty_sparse = true;
                slot->index = i;
                return;
            }
        }
        slot->futures = cuda::core::read_bank(std::move(planes), slot->ptr, slot_bytes, experts_per_head,
                                              job.io_threads);
        slot->index = i;
        expert_bytes_read += bytes;
    }

    void queue_layer_prefetch(Bytes layer, Bytes start_h) {
        for (Bytes h = start_h; h < router_heads; ++h) {
            const Bytes idx = layer * router_heads + h;
            if (cache.source(idx, step != 0) != Cache::Tier::disk) continue;
            if (cache.tier(idx) != Cache::Tier::host) {
                if (free_slot_count() == 0) break;
                if (find_slot(idx)) continue;
                prefetch(idx, false);
            } else if (!host_pending_index && step == 0) {
                prefetch(idx, false);
            }
        }
    }

    void queue_ahead_from(Bytes start_idx) {
        for (Bytes idx = start_idx; idx < heads; ++idx) {
            if (cache.source(idx, step != 0) != Cache::Tier::disk) continue;
            if (cache.tier(idx) != Cache::Tier::host) {
                if (free_slot_count() == 0) break;
                if (find_slot(idx)) continue;
                prefetch(idx, false);
            } else if (!host_pending_index && step == 0) {
                prefetch(idx, false);
            }
        }
    }

    Runner(const Job &j, const safetensors::Checkpoint &checkpoint, const SweepScheduler &plan)
        : job(j), cp(checkpoint), sweep(plan), seq(j.sequence()),
          ring(upload_ring_slots, upload_ring_slot_bytes), s(ring.stream()), mem(s), n(seq.size()),
          mods(mem.alloc<unsigned>(n)), ids(mem.alloc<unsigned>(128 * n)), cursor(mem.alloc<unsigned>(256)),
          offset(mem.alloc<unsigned>(257)), order(mem.alloc<unsigned>(8 * n)), angles(mem.alloc(n * dim)),
          normed(mem.alloc(n * width)), branch(mem.alloc(n * width)), split_rows(mem.alloc(n * 8192)),
          merged(mem.alloc(n * 8192)), probs(mem.alloc(n * 128)), head_input(mem.alloc(n * 512)),
          head_output(mem.alloc(n * 512)), shared_result(mem.alloc(n * width)), mixes(mem.alloc<Mix>(n)),
          scratch{8 * n, mem.alloc(n * 8 * 4096), mem.alloc(n * 8 * 2048), mem.alloc(n * 8 * 512)},
          head_scales_dev(mem.alloc<float2>(heads * experts_per_head)),
          head_scales_uploaded(heads, false),
          state{mem.alloc(n * wide), n * wide, mem.alloc<unsigned>(1), *this} {
        std::vector<unsigned> m(n);
        std::vector<float> r(n * dim);
        for (size_t t = 0; t < n; ++t) {
            auto row = seq.row(t);
            m[t] = unsigned(row.modality);
            auto a = rope(row);
            std::copy(a.begin(), a.end(), r.data() + t * dim);
        }
        ring.upload_from_host(mods, m.data(), n * sizeof(unsigned));
        ring.upload_from_host(angles, r.data(), r.size() * sizeof(float));
        ring.drain();
        // This binding consumes complete, naturally ordered heads.
        if (!sweep.pinned().empty()) throw std::invalid_argument("expected complete MAGI-2 sweep");
        size_t available, total;
        checked(cudaMemGetInfo(&available, &total));
        // Leave space for transient projections and sequence-dependent work.
        const Bytes reserve = 2 * gib + n * wide * sizeof(float) * 4;
        const Bytes budget = available > reserve ? available - reserve : 0;
        const Bytes avail_ram = exec::free_physical_bytes();
        const Bytes ram_budget = j.cache_ram_gib < 0 ? avail_ram / 2 : j.cache_ram_gib * gib;
        sparse_io = envcfg::flag("STRIX_MAGI2_SPARSE_IO", true);
        const bool expert_cache_requested = envcfg::flag("STRIX_MAGI2_EXPERT_CACHE", true);
        expert_cache_enabled = sparse_io && expert_cache_requested;
        if (expert_cache_requested && !sparse_io) {
            std::fprintf(stderr, "magi2: STRIX_MAGI2_EXPERT_CACHE=1 ignored because STRIX_MAGI2_SPARSE_IO=0\n");
        }
        const bool vram_expert_cache_requested = envcfg::flag("STRIX_MAGI2_VRAM_EXPERT_CACHE", true);
        vram_expert_cache_enabled = sparse_io && vram_expert_cache_requested;
        if (vram_expert_cache_requested && !sparse_io) {
            std::fprintf(stderr,
                         "magi2: STRIX_MAGI2_VRAM_EXPERT_CACHE=1 ignored because STRIX_MAGI2_SPARSE_IO=0\n");
        }
        // Dense/fixed weights (~11 GB) are read on every step; reserve their RAM budget first
        // (capped so smaller budgets still leave room for MoE banks) before sizing host MoE banks.
        const Bytes vram_budget = j.cache_vram_gib < 0 ? budget : j.cache_vram_gib * gib;
        const Bytes fixed_reserve = ram_budget > 0 ? (std::min)(fixed_cache_cap, ram_budget / 2) : 0;
        const Bytes moe_ram_budget = ram_budget - fixed_reserve;
        if (vram_expert_cache_enabled) {
            const Bytes max_total_exp_slots = heads * experts_per_head;
            const Bytes raw_vram_slots = vram_budget / slot_bytes;
            const Bytes cache_slots_avail =
                raw_vram_slots > experts_per_head ? (raw_vram_slots - experts_per_head) : 0;
            const std::size_t target_vram_slots =
                static_cast<std::size_t>((std::min)(cache_slots_avail, max_total_exp_slots));
            const char *vram_fallback = nullptr;
            if (target_vram_slots == 0U) {
                vram_fallback = "no room for cache slots beyond the 256 scratch slots";
            } else {
                const std::size_t total_pool_slots = target_vram_slots + static_cast<std::size_t>(experts_per_head);
                void *raw_pool = nullptr;
                const cudaError_t alloc_err =
                    cudaMallocAsync(&raw_pool, static_cast<Bytes>(total_pool_slots) * slot_bytes, s);
                if (alloc_err != cudaSuccess) {
                    (void)cudaGetLastError();
                    vram_fallback = "cudaMallocAsync failed for VRAM expert pool";
                } else {
                    mem.allocations.push_back(raw_pool);
                    vram_pool = static_cast<unsigned char *>(raw_pool);
                    vram_scratch_base = target_vram_slots;
                    vram_cache_index.reset(target_vram_slots);
                    head_slot_maps_dev = mem.alloc<std::int32_t>(heads * experts_per_head);
                    head_slot_maps_host.assign(heads, {});
                }
            }
            if (vram_fallback != nullptr) {
                vram_expert_cache_enabled = false;
                std::fprintf(stderr,
                             "magi2: STRIX_MAGI2_VRAM_EXPERT_CACHE=1 fell back to whole-bank VRAM (%s)\n",
                             vram_fallback);
            }
        }
        if (!vram_expert_cache_enabled) {
            slots = mem.alloc<unsigned char>(256 * slot_bytes);
            cache = Cache(heads, bytes, vram_budget, expert_cache_enabled ? 0 : moe_ram_budget);
            for (size_t i = 0; i < cache.device_count; ++i)
                device.push_back(mem.alloc<unsigned char>(bytes));
        } else {
            // All heads go through the unified per-expert VRAM+RAM+SSD path.
            cache = Cache(heads, bytes, 0, expert_cache_enabled ? 0 : moe_ram_budget);
        }
        host.resize(cache.host_count);
        Bytes planned_host = Bytes(cache.host_count) * bytes;
        fixed_budget = expert_cache_enabled
                           ? fixed_reserve
                           : (ram_budget > planned_host ? (ram_budget - planned_host) : 0);
        // Allocate up to kPrefetchSlots pinned bank staging buffers when RAM allows; fall back to 1 pageable.
        const Bytes reserved_ram = planned_host + fixed_budget;
        const Bytes free_after_budgets = avail_ram > reserved_ram ? (avail_ram - reserved_ram) : 0;
        std::size_t target_slots = 0U;
        if (free_after_budgets > bytes * (kPrefetchSlots + 2)) {
            target_slots = kPrefetchSlots;
        } else if (free_after_budgets > bytes * 4) {
            target_slots = 2U;
        } else if (free_after_budgets > bytes) {
            target_slots = 1U;
        }
        std::size_t pinned_count = 0;
        if (target_slots > 0U) {
            prefetch_slots.reserve(target_slots);
            for (std::size_t k = 0; k < target_slots; ++k) {
                void *raw = nullptr;
                const cudaError_t alloc_err = cudaHostAlloc(&raw, bytes, cudaHostAllocDefault);
                if (alloc_err != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                if ((reinterpret_cast<std::uintptr_t>(raw) % File::kAlign) != 0U) {
                    (void)cudaFreeHost(raw);
                    break;
                }
                PrefetchSlot slot;
                slot.pinned_buf.reset(static_cast<unsigned char *>(raw));
                slot.ptr = slot.pinned_buf.get();
                slot.pinned = true;
                const cudaError_t ev_err = cudaEventCreateWithFlags(&slot.upload_done, cudaEventDisableTiming);
                if (ev_err != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                prefetch_slots.push_back(std::move(slot));
                ++pinned_count;
            }
        }
        if (prefetch_slots.empty()) {
            PrefetchSlot slot;
            slot.fallback_buf.reset(
                static_cast<unsigned char *>(::operator new(bytes, std::align_val_t{File::kAlign})));
            slot.ptr = slot.fallback_buf.get();
            prefetch_slots.push_back(std::move(slot));
        }
        if (expert_cache_enabled) {
            const Bytes disk_heads = heads > cache.device_count ? (heads - cache.device_count) : 0;
            const Bytes max_exp_slots = disk_heads * experts_per_head;
            const Bytes prefetch_bytes = Bytes(prefetch_slots.size()) * bytes;
            const Bytes expert_cache_budget =
                moe_ram_budget > prefetch_bytes ? (moe_ram_budget - prefetch_bytes) : 0;
            const Bytes raw_exp_slots = expert_cache_budget / slot_bytes;
            const std::size_t target_exp_slots =
                static_cast<std::size_t>((std::min)(raw_exp_slots, max_exp_slots));
            const char *fallback_reason = nullptr;
            if (disk_heads == 0) {
                fallback_reason = "no disk heads to cache";
            } else if (target_exp_slots == 0U) {
                fallback_reason = "remaining RAM budget after fixed_budget and prefetch_slots is 0 slots";
            } else if (target_exp_slots > (std::numeric_limits<std::size_t>::max)() / slot_bytes) {
                fallback_reason = "expert cache size overflow";
            } else {
                try {
                    expert_cache_slab.reset(static_cast<unsigned char *>(
                        ::operator new(target_exp_slots * slot_bytes, std::align_val_t{File::kAlign})));
                    expert_cache_index.reset(target_exp_slots);
                } catch (const std::bad_alloc &) {
                    expert_cache_slab.reset();
                    expert_cache_index.reset(0);
                    fallback_reason = "host slab allocation failed (std::bad_alloc)";
                }
            }
            if (fallback_reason != nullptr) {
                expert_cache_enabled = false;
                cache = Cache(heads, bytes, vram_expert_cache_enabled ? 0 : vram_budget, moe_ram_budget);
                host.resize(cache.host_count);
                planned_host = Bytes(cache.host_count) * bytes;
                fixed_budget = ram_budget > planned_host ? (ram_budget - planned_host) : 0;
                std::fprintf(stderr,
                             "magi2: STRIX_MAGI2_EXPERT_CACHE=1 fell back to whole-bank cache (%s)\n",
                             fallback_reason);
            }
        }
        prev_disk_experts.assign(heads, HeadBitset{});
        curr_disk_experts.assign(heads, HeadBitset{});
        seen_disk_experts.assign(heads, HeadBitset{});
        if (!j.rank_pack_dir.empty()) pack.open(j.rank_pack_dir / "experts.bin", j.io_unbuffered);
        if (j.stats) {
            std::fprintf(stderr,
                         "expert banks VRAM=%zu RAM=%zu bytes/bank=%zu threads=%d direct_requested=%d "
                         "sparse_io=%d prefetch_slots=%zu prefetch_pinned=%zu fixed_cache_budget_mib=%llu",
                         device.size(), host.size(), size_t(bytes), j.io_threads, int(j.io_unbuffered),
                         int(sparse_io), prefetch_slots.size(), pinned_count,
                         static_cast<unsigned long long>(fixed_budget >> 20));
            if (expert_cache_enabled) {
                const Bytes exp_mib = (Bytes(expert_cache_index.capacity()) * slot_bytes) >> 20;
                std::fprintf(stderr, " expert_cache=1 expert_cache_slots=%zu expert_cache_mib=%llu",
                             expert_cache_index.capacity(), static_cast<unsigned long long>(exp_mib));
            }
            if (vram_expert_cache_enabled) {
                const Bytes vram_exp_mib = (Bytes(vram_cache_index.capacity()) * slot_bytes) >> 20;
                std::fprintf(stderr, " vram_expert_cache=1 vram_exp_slots=%zu vram_exp_mib=%llu",
                             vram_cache_index.capacity(), static_cast<unsigned long long>(vram_exp_mib));
            }
            std::fputc('\n', stderr);
        }
    }
    cudaStream_t stream() const { return s; }
    File &file(const Tensor &t) {
        auto &f = files[t.file];
        if (!f.is_open()) f.open(t.file, job.io_unbuffered);
        return f;
    }
    float *fp(Pool &pool, const std::string &key) {
        auto &t = cp.tensors.at(key);
        auto dst = pool.alloc(t.size / 4);
        upload_tensor(t, dst);
        return dst;
    }
    std::array<size_t, 4> boundaries() const {
        return {0, seq.video_rows(), seq.video_rows() + seq.audio_len(), n};
    }
    DeviceState embed(const dit::Evaluation &e) {
        for (const auto &slot : prefetch_slots) {
            if (slot.index.has_value())
                throw std::logic_error("magi2: stale prefetch slot at step start");
        }
        if (host_pending_index.has_value())
            throw std::logic_error("magi2: stale host prefetch at step start");
        start = Clock::now();
        std::fill_n(hits, 3, 0);
        ssd_wait_ms = 0.0;
        gpu_wait_ms = 0.0;
        exp_cache_copy_ms = 0.0;
        expert_bytes_read = 0;
        fixed_bytes_read = 0;
        sparse_heads = 0;
        disk_heads_routed = 0;
        disk_experts_active = 0;
        disk_experts_overlap = 0;
        for (auto &row : curr_disk_experts) row.fill(0ULL);
        if (expert_cache_enabled) expert_cache_index.reset_step_stats();
        if (vram_expert_cache_enabled) vram_cache_index.reset_step_stats();
        active_layer.reset();
        if (!sparse_io) {
            queue_ahead_from(0);
        } else {
            prefetch(0, false);
        }
        Pool tmp(s);
        auto ends = boundaries();
        std::vector<float> video(e.video.size());
        for (size_t t = 0; t < ends[1]; ++t)
            for (size_t c = 0; c < 48; ++c)
                video[t * 48 + c] = e.video[c * ends[1] + t];
        std::span<const float> inputs[] = {video, e.audio, job.text};
        const char *names[] = {"video", "audio", "text"};
        for (size_t m = 0; m < 3; ++m) {
            auto key = std::string("pre_adapter.") + names[m] + "_embedder.";
            auto rows = ends[m + 1] - ends[m], k = inputs[m].size() / rows;
            auto x = tmp.alloc(inputs[m].size());
            upload_from_host_timed(x, inputs[m].data(), inputs[m].size_bytes());
            auto w = fp(tmp, key + "weight"), bias = fp(tmp, key + "bias");
            auto dst = state.hidden + ends[m] * wide;
            auto features = sequence::sinusoidal(m == 0 ? e.video_t.front() : m == 1 ? e.audio_t : 0.f);
            // 64-channel time prefix uses every fourth frequency of the 256-wide basis.
            float time[64];
            for (size_t i = 0; i < 64; ++i)
                time[i] = features[i * 4];
            auto times = tmp.alloc(64);
            upload_from_host_timed(times, time, sizeof(time));
            Device{state, s}.apply(rows * wide, [=] __device__(size_t i) {
                size_t j = i % wide;
                dst[i] = bf(j < 64 ? times[j] : dot(x + i / wide * k, w + j * k, k) + bias[j]);
            });
        }
        return state;
    }
    dit::Latents denoise_device(const dit::Evaluation &e, DeviceState &d) {
        Pool tmp(s);
        auto out = tmp.alloc(n * 64);
        Device{d, s}.final_projection({mods, nullptr, fp(tmp, "post_adapter.final_linear_video.weight"),
                                       fp(tmp, "post_adapter.final_linear_audio.weight"), out},
                                      tmp.alloc(n * wide));
        std::vector<float> host((seq.video_rows() + seq.audio_len()) * 64);
        checked(cudaMemcpyAsync(host.data(), out, host.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        drain_timed();
        ++step;
        if (job.stats) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const double compute_ms = (std::max)(0.0, ms - ssd_wait_ms - gpu_wait_ms - exp_cache_copy_ms);
            const auto total_read = expert_bytes_read + fixed_bytes_read;
            const double wait_gbps = ssd_wait_ms > 0.0 ? double(total_read) / (ssd_wait_ms * 1e6) : 0.0;
            const double eff_gbps = ms > 0.0 ? double(total_read) / (ms * 1e6) : 0.0;
            const double active_avg =
                disk_heads_routed ? double(disk_experts_active) / double(disk_heads_routed) : 0.0;
            char overlap_buf[32];
            if (step >= 2 && disk_experts_active > 0) {
                std::snprintf(overlap_buf, sizeof(overlap_buf), "%.2f%%",
                              100.0 * double(disk_experts_overlap) / double(disk_experts_active));
            } else {
                std::snprintf(overlap_buf, sizeof(overlap_buf), "n/a");
            }
            std::fprintf(stderr,
                         "step=%u experts VRAM=%.2f%% RAM=%.2f%% SSD=%.2f%% "
                         "expert_read=%llu fixed_read=%llu "
                         "sparse_heads=%llu disk_heads=%llu active_avg=%.1f "
                         "overlap_pct=%s unique_disk_experts=%llu "
                         "ssd_wait_ms=%.2f gpu_wait_ms=%.2f compute_ms=%.2f "
                         "wait_GB/s=%.3f effective_GB/s=%.3f ms=%.2f",
                         step, 100.0 * hits[0] / heads, 100.0 * hits[1] / heads, 100.0 * hits[2] / heads,
                         static_cast<unsigned long long>(expert_bytes_read),
                         static_cast<unsigned long long>(fixed_bytes_read),
                         static_cast<unsigned long long>(sparse_heads),
                         static_cast<unsigned long long>(disk_heads_routed), active_avg, overlap_buf,
                         static_cast<unsigned long long>(unique_disk_experts_total), ssd_wait_ms,
                         gpu_wait_ms, compute_ms, wait_gbps, eff_gbps, ms);
            if (vram_expert_cache_enabled) {
                const auto &vs = vram_cache_index.step_stats();
                const std::uint64_t total_vram_lookups = vs.hits + vs.misses;
                const double vram_hit_pct =
                    total_vram_lookups > 0 ? 100.0 * double(vs.hits) / double(total_vram_lookups) : 0.0;
                std::fprintf(stderr,
                             " vram_exp_hits=%llu vram_exp_misses=%llu vram_exp_hit_pct=%.2f%% "
                             "vram_exp_evictions=%llu vram_exp_bypasses=%llu",
                             static_cast<unsigned long long>(vs.hits),
                             static_cast<unsigned long long>(vs.misses), vram_hit_pct,
                             static_cast<unsigned long long>(vs.evictions),
                             static_cast<unsigned long long>(vs.bypasses));
            }
            if (expert_cache_enabled) {
                const auto &es = expert_cache_index.step_stats();
                const std::uint64_t total_lookups = es.hits + es.misses;
                const double hit_pct =
                    total_lookups > 0 ? 100.0 * double(es.hits) / double(total_lookups) : 0.0;
                std::fprintf(stderr,
                             " exp_cache_hits=%llu exp_cache_misses=%llu exp_cache_hit_pct=%.2f%% "
                             "exp_cache_evictions=%llu exp_cache_bypasses=%llu exp_cache_slots=%zu "
                             "exp_cache_copy_ms=%.2f",
                             static_cast<unsigned long long>(es.hits),
                             static_cast<unsigned long long>(es.misses), hit_pct,
                             static_cast<unsigned long long>(es.evictions),
                             static_cast<unsigned long long>(es.bypasses),
                             expert_cache_index.capacity(), exp_cache_copy_ms);
            }
            std::fputc('\n', stderr);
        }
        prev_disk_experts.swap(curr_disk_experts);
        dit::Latents v;
        v.video.resize(e.video.size());
        for (size_t t = 0; t < seq.video_rows(); ++t)
            for (size_t c = 0; c < 48; ++c)
                v.video[c * seq.video_rows() + t] = host[t * 64 + c];
        v.audio.assign(host.data() + seq.video_rows() * 64, host.data() + host.size());
        return v;
    }

    template <int K>
    void linear(const std::string &key, unsigned out, bool multimodal, const float *x, float *y) {
        Pool tmp(s);
        auto &v = cp.projections.at(key + ".weight");
        auto codes = tmp.alloc<unsigned char>(v.codes.size),
             scales8 = tmp.alloc<unsigned char>(v.scales.size);
        float scale = read_scalar(v.secondary);
        upload_tensor(v.codes, codes);
        upload_tensor(v.scales, scales8);
        auto ends = boundaries();
        for (size_t m = 0; m < (multimodal ? 3u : 1u); ++m) {
            size_t start = ends[m], rows = multimodal ? ends[m + 1] - start : n;
            size_t base = m * out * K;
            core::dense<K>({codes + base / 2, scales8 + base / 16, scale}, unsigned(rows), out, x + start * K,
                           y + start * out, s);
        }
        Device{state, s}.apply(n * out, [=] __device__(size_t i) { y[i] = bf(y[i]); });
    }
    template <int H> void mlp(const std::string &key, bool multi, float *y) {
        Pool tmp(s);
        auto pair = tmp.alloc(n * 2 * H), act = tmp.alloc(n * H);
        linear<6144>(key + "gate_up_proj", 2 * H, multi, normed, pair);
        Device{state, s}.apply(n * H, [=] __device__(size_t i) {
            size_t j = i + i / H * H;
            act[i] = bf(Activation::apply(pair[j], pair[j + H]));
        });
        linear<H>(key + "down_proj", 6144, multi, act, y);
    }

    void enqueue(Bytes b, dit::Op op, DeviceState &d, cudaStream_t stream_arg) override {
        using enum dit::Op;
        Device dev{d, stream_arg};
        Pool tmp(s);
        auto p = prefix(b);
        bool multi = dense_layer(b);
        auto bank = [&](std::string key) {
            return Bank{fp(tmp, p + key + ".weight"), multi ? mods : nullptr};
        };
        switch (op) {
        case mhc_attn_pre:
        case mhc_mlp_pre: {
            std::string h = op == mhc_attn_pre ? "mhc_attn." : "mhc_mlp.";
            dev.pre(bank(h + "proj"), fp(tmp, p + h + "bias"), tmp.alloc(n * wide), tmp.alloc(n * 24), mixes,
                    branch);
            break;
        }
        case mhc_attn_post:
        case mhc_mlp_post:
            dev.post(mixes, branch);
            break;
        case attention_norm:
            dev.norm({bank("attention.pre_norm"), branch, normed, width});
            break;
        case mlp_norm:
            dev.norm({{fp(tmp, p + "mlp.pre_norm.weight"), mods}, branch, normed, width});
            break;
        case attention: {
            auto qkv = tmp.alloc(n * packed), gate = tmp.alloc(n * queries), context = tmp.alloc(n * q_width);
            linear<6144>(p + "attention.linear_qkv", packed, multi, normed, qkv);
            dev.project({bank("attention.linear_g"), normed, gate, width, queries, false});
            dev.apply(n * (queries + groups),
                      Rotate{qkv, bank("attention.q_norm"), bank("attention.k_norm"), angles});
            dev.apply(n * queries * 4, Attend{qkv, fp(tmp, p + "attention.sinks"), gate, context, n});
            linear<8192>(p + "attention.linear_proj", width, multi, context, branch);
            break;
        }
        case dense:
            mlp<16384>(p + "mlp.", true, branch);
            break;
        case split:
            linear<6144>(p + "mlp.split_linear", 8192, false, normed, split_rows);
            break;
        case router: {
            dev.router(split_rows, fp(tmp, p + "mlp.moe_mlp.router.weight"),
                       fp(tmp, p + "mlp.moe_mlp.router.expert_bias"), ids, probs);
            if (sparse_io) {
                const Bytes l = b - dit::first_moe;
                bool has_disk_head = false;
                for (Bytes h = 0; h < router_heads; ++h) {
                    if (cache.tier(l * router_heads + h) == Cache::Tier::disk) {
                        has_disk_head = true;
                        break;
                    }
                }
                if (has_disk_head) {
                    const std::size_t total_ids = router_heads * n * 8;
                    if (host_ids.size() < total_ids) host_ids.resize(total_ids);
                    checked(cudaMemcpyAsync(host_ids.data(), ids, total_ids * sizeof(unsigned),
                                            cudaMemcpyDeviceToHost, s));
                    drain_timed();
                    for (Bytes h = 0; h < router_heads; ++h) {
                        auto &active = layer_active[h];
                        active.clear();
                        const unsigned *row = host_ids.data() + h * n * 8;
                        bool seen[experts_per_head]{};
                        for (std::size_t k = 0; k < n * 8; ++k) {
                            unsigned e = row[k];
                            if (e < experts_per_head && !seen[e]) {
                                seen[e] = true;
                                active.push_back(e);
                            }
                        }
                        std::sort(active.begin(), active.end());
                    }
                    active_layer = l;
                    queue_layer_prefetch(l, 0);
                }
            }
            break;
        }
        case merge:
            collect(router_heads - 1);
            linear<8192>(p + "mlp.merge_linear", width, false, merged, branch);
            break;
        case shared:
            mlp<2048>(p + "mlp.shared_", false, shared_result);
            break;
        case modality: {
            auto y = tmp.alloc(n * width), r = branch, a = shared_result;
            mlp<2048>(p + "mlp.modality_", true, y);
            dev.apply(n * width, [=] __device__(size_t i) { r[i] = bf(r[i] + bf(a[i] + y[i])); });
            break;
        }
        case routed:
            throw std::logic_error("routed work requires bind_head");
        }
    }

    void collect(Bytes h) {
        auto src = head_output, dst = merged;
        Device{state, s}.apply(
            n * 512, [=] __device__(size_t i) { dst[(i / 512 * 16 + h) * 512 + i % 512] = bf(src[i]); });
    }
    Head bind_head(Bytes b, Bytes h, DeviceState &, cudaStream_t) override {
        if (h)
            collect(h - 1);
        auto src = split_rows, dst = head_input;
        Device{state, s}.apply(
            n * 512, [=] __device__(size_t i) { dst[i] = src[(i / 512 * 16 + h) * 512 + i % 512]; });
        const Bytes layer = b - dit::first_moe;
        const Bytes index = layer * router_heads + h;
        const auto source = cache.source(index, step != 0);
        ++hits[static_cast<unsigned>(source)];
        unsigned char *bank =
            vram_expert_cache_enabled
                ? vram_slot_ptr(vram_scratch_base)
                : (cache.tier(index) == Cache::Tier::device ? device.at(index) : slots);
        std::int32_t *slot_map_dev_ptr = nullptr;
        if (sparse_io && cache.tier(index) == Cache::Tier::disk && active_layer == layer) {
            ++disk_heads_routed;
            disk_experts_active += static_cast<Bytes>(layer_active[h].size());
            auto &curr_bits = curr_disk_experts[index];
            const auto &prev_bits = prev_disk_experts[index];
            auto &seen_bits = seen_disk_experts[index];
            for (unsigned e : layer_active[h]) {
                const std::size_t word = e >> 6U;
                const std::uint64_t mask = std::uint64_t{1} << (e & 63U);
                if (!(curr_bits[word] & mask)) {
                    curr_bits[word] |= mask;
                    if (step != 0 && (prev_bits[word] & mask)) ++disk_experts_overlap;
                    if (!(seen_bits[word] & mask)) {
                        seen_bits[word] |= mask;
                        ++unique_disk_experts_total;
                    }
                }
            }
        }
        if (source == Cache::Tier::disk) {
            if (cache.tier(index) != Cache::Tier::host) {
                PrefetchSlot *ps = find_slot(index);
                if (!ps) {
                    if (!has_unassigned_slot() && !prefetch_slots.empty()) {
                        // Unexpected out-of-order request: finish and release the first occupied slot.
                        auto &victim = prefetch_slots.front();
                        wait_slot_reads(victim);
                        victim.index.reset();
                        victim.runs.clear();
                        victim.miss_ids.clear();
                        victim.vram_misses.clear();
                        victim.vram_slot_map.clear();
                        victim.empty_sparse = false;
                    }
                    prefetch(index, true);
                    ps = find_slot(index);
                    if (!ps)
                        throw std::runtime_error("magi2: prefetch did not prepare requested expert bank");
                }
                wait_slot_reads(*ps);
                if (vram_expert_cache_enabled) {
                    if (ps->vram_slot_map.size() != experts_per_head) {
                        throw std::logic_error("magi2: missing vram_slot_map for mapped expert head");
                    }
                    const std::uint32_t cstep = cache_step();
                    auto &host_map = head_slot_maps_host[index];
                    std::copy(ps->vram_slot_map.begin(), ps->vram_slot_map.end(), host_map.begin());
                    bool submitted = false;
                    try {
                        for (unsigned e : ps->vram_misses) {
                            const std::uint32_t dst_slot = vram_cache_index.acquire_for_insert(
                                static_cast<std::uint32_t>(index), e, cstep);
                            const std::size_t phys =
                                dst_slot != ExpertCacheIndex::kInvalid
                                    ? static_cast<std::size_t>(dst_slot)
                                    : (vram_scratch_base + static_cast<std::size_t>(e));
                            host_map[e] = static_cast<std::int32_t>(phys);
                            if (ps->pinned) {
                                checked(cudaMemcpyAsync(vram_slot_ptr(phys),
                                                        ps->ptr + static_cast<Bytes>(e) * slot_bytes,
                                                        slot_bytes, cudaMemcpyHostToDevice, s));
                                submitted = true;
                            } else {
                                upload_from_host_timed(vram_slot_ptr(phys),
                                                       ps->ptr + static_cast<Bytes>(e) * slot_bytes,
                                                       slot_bytes);
                            }
                        }
                        if (submitted) {
                            checked(cudaEventRecord(ps->upload_done, s));
                            ps->upload_in_flight = true;
                        }
                    } catch (...) {
                        if (submitted) (void)cudaStreamSynchronize(s);
                        vram_cache_index.reset(vram_cache_index.capacity());
                        throw;
                    }
                    // Populate RAM expert cache after launching async H2D DMA (overlaps with PCIe).
                    if (expert_cache_enabled && !ps->miss_ids.empty()) {
                        const auto t0 = Clock::now();
                        for (std::uint64_t e : ps->miss_ids) {
                            // Exclusive RAM tier: skip experts that were just admitted into vram_pool.
                            if (host_map[e] < static_cast<std::int32_t>(vram_scratch_base)) continue;
                            const std::uint32_t dst_slot = expert_cache_index.acquire_for_insert(
                                static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(e), cstep);
                            if (dst_slot != ExpertCacheIndex::kInvalid) {
                                std::memcpy(expert_slab_ptr(dst_slot),
                                            ps->ptr + static_cast<std::size_t>(e) * slot_bytes, slot_bytes);
                            }
                        }
                        exp_cache_copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    }
                    slot_map_dev_ptr = head_slot_maps_dev + index * experts_per_head;
                    checked(cudaMemcpyAsync(slot_map_dev_ptr, host_map.data(),
                                            experts_per_head * sizeof(std::int32_t),
                                            cudaMemcpyHostToDevice, s));
                    ps->index.reset();
                    ps->runs.clear();
                    ps->miss_ids.clear();
                    ps->vram_misses.clear();
                    ps->vram_slot_map.clear();
                    ps->empty_sparse = false;
                } else {
                    if (ps->pinned) {
                        bool submitted = false;
                        try {
                            if (!ps->runs.empty()) {
                                for (auto run : ps->runs) {
                                    checked(cudaMemcpyAsync(bank + run.start * slot_bytes,
                                                            ps->ptr + run.start * slot_bytes,
                                                            run.count * slot_bytes, cudaMemcpyHostToDevice, s));
                                    submitted = true;
                                }
                            } else if (!ps->empty_sparse) {
                                checked(cudaMemcpyAsync(bank, ps->ptr, bytes, cudaMemcpyHostToDevice, s));
                                submitted = true;
                            }
                            if (submitted) {
                                checked(cudaEventRecord(ps->upload_done, s));
                                ps->upload_in_flight = true;
                            }
                        } catch (...) {
                            if (submitted) (void)cudaStreamSynchronize(s);
                            throw;
                        }
                    } else {
                        if (!ps->runs.empty()) {
                            for (auto run : ps->runs) {
                                upload_from_host_timed(bank + run.start * slot_bytes,
                                                       ps->ptr + run.start * slot_bytes,
                                                       run.count * slot_bytes);
                            }
                        } else if (!ps->empty_sparse) {
                            upload_from_host_timed(bank, ps->ptr, bytes);
                        }
                    }
                    // Populate the expert cache slab after launching async H2D upload so CPU
                    // memcpy overlaps with PCIe DMA (both only read ps->ptr, which stays live
                    // until ps->upload_done completes).
                    if (expert_cache_enabled && !ps->miss_ids.empty()) {
                        const auto t0 = Clock::now();
                        const std::uint32_t cstep = cache_step();
                        for (std::uint64_t e : ps->miss_ids) {
                            const std::uint32_t dst_slot = expert_cache_index.acquire_for_insert(
                                static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(e), cstep);
                            if (dst_slot != ExpertCacheIndex::kInvalid) {
                                std::memcpy(expert_slab_ptr(dst_slot),
                                            ps->ptr + static_cast<std::size_t>(e) * slot_bytes, slot_bytes);
                            }
                        }
                        exp_cache_copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    }
                    ps->index.reset();
                    ps->runs.clear();
                    ps->miss_ids.clear();
                    ps->vram_misses.clear();
                    ps->vram_slot_map.clear();
                    ps->empty_sparse = false;
                }
            } else {
                if (host_pending_index != index) {
                    wait_host_prefetch();
                    prefetch(index, true);
                }
                wait_host_prefetch();
                upload_from_host_timed(bank, host_buffer(index), bytes);
            }
        } else if (source != Cache::Tier::device) {
            upload_from_host_timed(bank, host_buffer(index), bytes);
        }
        float2 *head_scale_ptr = head_scales_dev + index * experts_per_head;
        if (!head_scales_uploaded[index]) {
            auto scale_it = head_scale_cache.find(index);
            if (scale_it == head_scale_cache.end()) {
                auto p = prefix(b) + "mlp.moe_mlp.";
                auto &gate = cp.projections.at(p + "W_gate_up.weight");
                auto &down = cp.projections.at(p + "W_down.weight");
                alignas(File::kAlign) unsigned char gbuf[File::kAlign * 2U]{};
                alignas(File::kAlign) unsigned char vbuf[File::kAlign * 2U]{};
                float g[256], v[256];
                auto t0 = Clock::now();
                file(gate.secondary).read_exact(gate.secondary.offset + h * sizeof(g), sizeof(g), gbuf, sizeof(gbuf));
                file(down.secondary).read_exact(down.secondary.offset + h * sizeof(v), sizeof(v), vbuf, sizeof(vbuf));
                std::memcpy(g, gbuf, sizeof(g));
                std::memcpy(v, vbuf, sizeof(v));
                ssd_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                fixed_bytes_read += sizeof(g) + sizeof(v);
                std::array<float2, experts_per_head> pairs{};
                for (int i = 0; i < 256; ++i) pairs[i] = make_float2(g[i], v[i]);
                scale_it = head_scale_cache.emplace(index, pairs).first;
            }
            checked(cudaMemcpyAsync(head_scale_ptr, scale_it->second.data(),
                                    experts_per_head * sizeof(float2), cudaMemcpyHostToDevice, s));
            head_scales_uploaded[index] = true;
        }
        if (sparse_io) {
            if (active_layer == layer) queue_layer_prefetch(layer, h + 1);
        } else {
            queue_ahead_from(index + 1);
        }
        return {{slot_map_dev_ptr ? vram_pool : bank, head_scale_ptr, slot_map_dev_ptr},
                {unsigned(n), 8, 256, ids + h * n * 8, probs + h * n * 8, cursor, offset, order},
                scratch,
                head_input,
                head_output};
    }
};
} // namespace

void generate(const Job &j, const safetensors::Checkpoint &cp, const SweepScheduler &sweep) {
    checked(cudaSetDevice(j.device));
    core::admit_bf16();
    auto seq = j.sequence();
    std::vector<turbo_detail::B> z(seq.video_rows() * 48);
    {
        Runner runner(j, cp, sweep);
        std::mt19937 rng(0);
        std::normal_distribution<float> gaussian;
        std::vector<float> video(z.size()), audio(seq.audio_len() * 64);
        for (auto &x : video)
            x = gaussian(rng);
        for (auto &x : audio)
            x = gaussian(rng);
        auto latents = dit::denoise(seq.input(video, audio), runner, j.config);
        std::transform(latents.video.begin(), latents.video.end(), z.begin(), turbo_detail::float_to_bf16);
    }
    TurboVAEDCuda decoder(j.vae);
    auto write = [&](VideoWriter writer) {
        decoder.decode(z, int(seq.frames()), int(seq.height()), int(seq.width()), std::ref(writer));
        writer.finish();
    };
    auto ext = j.out.extension();
    if (ext == ".mp4") {
#ifdef __linux__
        write(VideoWriter(j.width, j.height, j.ffmpeg, fs::absolute(j.out), 25));
#else
        throw std::invalid_argument("MP4 requires Linux");
#endif
    } else if (ext == ".rgb" || ext == ".raw") {
        std::ofstream out(j.out, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        write(VideoWriter(j.width, j.height, out));
        out.close();
    } else
        write(VideoWriter(j.width, j.height, j.out));
}
} // namespace strix::magi2::t2v
