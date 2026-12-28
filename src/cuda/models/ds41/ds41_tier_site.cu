#include "strix/exec/prefill_lookahead_policy.hpp"
#include "strix/ds41_landing.hpp"
#include "strix/ds41_moe.hpp"
#include "../../core/shadow_probe.cuh"
#include "strix/tier/runtime_tier_plan.hpp"
#include "../../core/gather_indices.cuh"
#include "strix/cuda/ds41_tier_site.hpp"
#include "strix/tier/route_heat.cuh"
#include "strix/cuda/ds41_prefill.hpp"

#include "strix/cuda/ds41_hot_residency.hpp"
#include "strix/cuda/ds41_moe_v2.hpp"
#include "strix/cuda/ds41_parts_host.hpp"
#include "strix/ds41_rtx_schedule.hpp"
#include "strix/cuda/core/l2_policy.hpp"
#include "strix/cuda/core/rot_lut_routed.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include <iostream>

#include "tierstream/ts.h"
#include "strix/tier/deferred_admit.hpp"
#if __has_include(<tierstream/dg_matrix.h>)
#include "../../core/early_gate_up.hpp"
#include "strix/tier/early_row.hpp"
#endif
#include "strix/cuda/core/subset_streamer.hpp"
#include "strix/cuda/moe_mxfp4.hpp"
#include "strix/serve/json.hpp"
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
#include "../../core/moe_resident_first.cuh"
#include "../../core/marginal_miss.cuh"
#endif

#include "strix/bp_codec.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <future>
#include <atomic>
#include <deque>
#include <random>
#include <thread>
#include <type_traits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "strix_stream/ss_test.h"  // the pressure phases' knob (opened with dg_test_hooks only for them)

namespace strix::ds41::cuda {
using ::strix::exec::prompt_probe_rows;

namespace {
struct ShadowScore {
    __device__ float operator()(float z) const { return router_score(z); }
};


// All acquisitions write directly into their owner, even during construction.
template<class T, auto Release>
struct Handle {
    T value = nullptr;
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset() noexcept {
        if (value) (void)Release(value);
        value = nullptr;
    }
    operator T() const noexcept { return value; }
};

#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
struct ReadySlot {
    ss_dg_device_view view;
    std::uint32_t layer;
    __device__ std::int32_t operator()(std::uint32_t id) const {
        return ss_dg_slot_if_ready(&view, layer, static_cast<std::int32_t>(id));
    }
};
#endif

struct HeldSlot {
    ss_dg_device_view view;
    unsigned layer;
    __device__ int operator()(unsigned id) const { return ts_dg_slot(&view, layer, static_cast<int>(id)); }
};

constexpr std::uint32_t kMaxPred = 256;  // rows * predict (matches SS_DG_MAX_IDS = 256)

void ts_check(ss_status s, const char* what) {
    if (s != TS_OK) throw std::runtime_error(std::string("ds41 tier site: ") + what + ": " + ts_last_error());
}

// desc-v1 of the routed experts of layers [0, layers): one moe layer per decoder layer, parts gate / up / down at
// their GGUF tensors or rot-lut slot offsets. Interleaved source strides are independent of dense arena strides.
std::string descriptor(const GgufExpertReader* r, const MoeShape& s, const std::string& model, std::uint32_t layers,
                       const std::vector<std::array<std::uint64_t, 3>>& custom_offsets, const std::vector<std::array<std::uint64_t, 3>>& strides, const weight::Source* verify) {
    const std::uint64_t bytes[3] = {s.gate_expert_bytes(), s.gate_expert_bytes(), s.down_expert_bytes()};
    const char* names[3] = {"gate", "up", "down"};
    const char* gu_fmt = s.gate_up_bits() == 325U ? "x-rot-lut325"
                       : s.gate_up_bits() == 275U ? "x-rot-lut275"
                       : s.gate_up_bits() == 225U ? "x-rot-lut225" : "IQ2_XXS";
    const char* dn_fmt = s.down_bits() == 325U ? "x-rot-lut325"
                       : s.down_bits() == 275U ? "x-rot-lut275"
                       : s.down_bits() == 225U ? "x-rot-lut225" : "Q2_K";
    const char* formats[3] = {gu_fmt, gu_fmt, dn_fmt};
    const bool use_custom = !custom_offsets.empty();
    if (use_custom && custom_offsets.size() < layers)
        throw std::invalid_argument("ds41 tier site: rot_lut_layer_offsets has fewer entries than layers");
    if (!strides.empty() && strides.size() != layers) throw std::invalid_argument("invalid source strides");
    const auto stride = [&](unsigned l, int p) { return strides.empty() ? bytes[p] : strides[l][static_cast<unsigned>(p)]; };
    const auto offset_of = [&](std::uint32_t l, int p) -> std::uint64_t {
        return use_custom ? custom_offsets[l][static_cast<std::size_t>(p)] : r->tensor_offset(l, p);
    };
    std::ostringstream j;
    j << R"({"schema":"tierstream/desc-v1","engine":"strix-ds41-replica","unit_align":256,"sources":[{"path":)"
      << serve::Json(model).dump() << R"(,"align":4096}],"layers":[)";
    std::vector<std::uint8_t> unit;
    if (verify) unit.resize(static_cast<std::size_t>(bytes[0] + bytes[1] + bytes[2]));
    for (std::uint32_t l = 0; l < layers; ++l) {
        if (!use_custom && !r->has_layer(l))
            throw std::runtime_error("ds41 tier site: the model has no routed experts at layer " + std::to_string(l));
        j << (l ? "," : "") << R"({"index":)" << l << R"(,"kind":"moe","n_units":)" << s.experts << R"(,"top_k":)" << s.top_k << R"(,"parts":[)";
        for (int p = 0; p < 3; ++p)
            j << (p ? "," : "") << R"({"name":")" << names[p] << R"(","format":")" << formats[p] << R"(","offset":)" << offset_of(l, p) << R"(,"stride":)"
              << stride(l, p) << R"(,"bytes":)" << bytes[p] << "}";
        j << "]";
        if (verify) {
            // Tierstream checks XXH64 over the concatenated part payloads, excluding padding.
            j << R"(,"hash":[)";
            for (std::uint32_t e = 0; e < s.experts; ++e) {
                std::size_t at = 0;
                for (int p = 0; p < 3; ++p) {
                    const auto offset = offset_of(l, p) + e * stride(l, p);
                    auto dst = std::as_writable_bytes(std::span(unit)).subspan(at, static_cast<std::size_t>(bytes[p]));
                    if (auto status = verify->read({offset, bytes[p]}, dst); !status) throw std::runtime_error(status.detail);
                    at += dst.size();
                }
                j << (e ? "," : "") << '"' << std::hex << std::setw(16) << std::setfill('0')
                  << bp_codec::xxh64(unit.data(), unit.size()) << std::dec << '"';
            }
            j << "]";
        }
        j << "}";
    }
    j << "]}";
    return j.str();
}

}  // namespace

struct TierSite::Impl {
    std::vector<std::unique_ptr<TierSite>> groups;
    std::vector<std::pair<unsigned, unsigned>> location;
    // A previous prompt window supplies physical candidates only. The actual
    // router union is always admitted independently, including on a cold miss.
    struct PromptLayer {
        Impl* next = nullptr;
        unsigned index = 0;
        // Separate adjacent windows. A collision loses a prediction, never
        // substitutes the previous tile's expert union for a different one.
        struct Window {
            unsigned position = 0, rows = 0;
            std::vector<std::int32_t> demand;
        } windows[2];

        Window& window(unsigned position, unsigned rows) {
            return windows[(position / rows) % 2];
        }
    };
    std::vector<PromptLayer> prompt_layers;
    std::uint64_t span_lookups = 0;
    std::uint64_t prompt_prefetches = 0, prompt_prefetch_declines = 0;
    DeviceBuffer<unsigned long long> heat;
    DeviceBuffer<unsigned> physical, exported;
    DeviceBuffer<int> logical_slots;
    DeviceBuffer<float> native_act;
    DeviceBuffer<std::uint8_t> native_fp8;
    std::unique_ptr<::strix::cuda::core::SubsetStreamer> subsets;
    std::vector<::strix::moe::SubsetSource> sources_by_layer;
    std::deque<Handle<unsigned char*, cudaFreeHost>> pinned_layers;
    std::vector<const unsigned char*> pinned_table;
    std::vector<const unsigned char*> pinned_dev_table;
    std::uint64_t pinned_bytes = 0;
    std::vector<TierLayer> subset_layers;
    Handle<unsigned*, cudaFreeHost> subset_routes;
    Handle<int*, cudaFreeHost> subset_slots;
    std::vector<int> subset_host_slots;
    DeviceBuffer<const std::uint8_t*> subset_decode_ptrs;
    DeviceBuffer<const std::uint8_t*> subset_vram_ptrs;
    std::vector<std::uint8_t> subset_layer_has_disk;
    std::vector<std::uint8_t> subset_layer_has_non_vram;
    Handle<::strix::cuda::core::SubsetRouteMailbox*, cudaFreeHost> subset_mailboxes;
    ::strix::cuda::core::SubsetRouteMailbox* subset_mailboxes_dev = nullptr;
    std::vector<std::uint32_t> subset_layer_seq;
    bool subset_can_map_host = false;
    bool subset_zero_sync = false;

    void refresh_subset_tables() {
        if (!subsets) return;
        const std::size_t total = std::size_t{L} * s.experts;
        subset_host_slots.resize(total);
        std::uint32_t aborted = 0;
        STRIX_CUDA_CHECK(cudaMemcpy(&aborted, v.abort, sizeof(aborted), cudaMemcpyDeviceToHost));
        if (aborted) throw std::runtime_error("invalid native subset union");
        STRIX_CUDA_CHECK(cudaMemcpy(subset_host_slots.data(), v.slot_of, total * sizeof(int), cudaMemcpyDeviceToHost));
        const auto* arena = static_cast<const std::uint8_t*>(v.parts[0].base);
        std::vector<const std::uint8_t*> dec_ptrs(total, nullptr);
        std::vector<const std::uint8_t*> vram_ptrs(total, nullptr);
        subset_layer_has_disk.assign(L, 0U);
        subset_layer_has_non_vram.assign(L, 0U);
        for (unsigned l = 0; l < L; ++l) {
            for (unsigned e = 0; e < s.experts; ++e) {
                const std::size_t idx = std::size_t{l} * s.experts + e;
                const int slot = subset_host_slots[idx];
                if (slot >= 0) {
                    if (unsigned(slot) >= v.slots || unsigned(slot) == v.guard_slot)
                        throw std::runtime_error("invalid native subset slot");
                    const auto* ptr = arena + std::size_t{static_cast<unsigned>(slot)} * s.expert_bytes();
                    dec_ptrs[idx] = ptr;
                    vram_ptrs[idx] = ptr;
                } else {
                    subset_layer_has_non_vram[l] = 1U;
                    if (subset_can_map_host && idx < pinned_dev_table.size() && pinned_dev_table[idx] != nullptr) {
                        dec_ptrs[idx] = pinned_dev_table[idx];
                    } else {
                        subset_layer_has_disk[l] = 1U;
                    }
                }
            }
        }
        subset_decode_ptrs.resize(total);
        subset_vram_ptrs.resize(total);
        subset_decode_ptrs.upload(dec_ptrs.data(), dec_ptrs.size());
        subset_vram_ptrs.upload(vram_ptrs.data(), vram_ptrs.size());
    }

    // Outside a DG transaction the slot table is stationary. Keep the union
    // and its original contribution indices intact for both stages and combine.
    void native_subsets(unsigned layer, ::strix::cuda::core::Mxfp4Routes view, cudaStream_t stream,
                        const std::function<void(cudaStream_t)>& shared, cudaEvent_t shared_join) {
        if (subset_zero_sync && subset_mailboxes_dev) {
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            STRIX_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
            const bool capturing = capture_status != cudaStreamCaptureStatusNone;
            const bool use_mapped_pinned = in_token || capturing || view.groups <= 32U;
            const auto* gpu_ptrs = (use_mapped_pinned ? subset_decode_ptrs.get() : subset_vram_ptrs.get()) +
                                   std::size_t{layer} * s.experts;
            const auto* vram_ptrs = subset_vram_ptrs.get() + std::size_t{layer} * s.experts;
            const bool has_io = use_mapped_pinned ? (subset_layer_has_disk[layer] != 0U)
                                                  : (subset_layer_has_non_vram[layer] != 0U);
            if (capturing && has_io)
                throw std::logic_error("ds41 native_subsets graph capture requires all layer experts in VRAM or mapped pinned RAM");

            if (!has_io) {
                // Zero-sync, CUDA-Graph-capturable GPU-resolved path: every expert
                // in this layer lives in VRAM or mapped pinned DDR5.
                if (shared && !shared_join) shared(stream);
                STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_subset_publish(
                    view, gpu_ptrs, vram_ptrs, v.abort, s.experts, 1U, subset_mailboxes_dev + layer, stream));
                STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_ptrs(
                    view, gpu_ptrs, s.experts, v.abort, stream, o.native_mxfp4_fast));
                return;
            }

            // Hybrid 3-tier / large-prompt path: zero blocking cudaEventSynchronize.
            // Publish only disk-miss metadata to mapped host mailbox, launch shared +
            // all GPU-accessible hits immediately on `stream`, and poll mailbox
            // asynchronously with a bounded deadline so NVMe I/O overlaps GPU work.
            auto& box = subset_mailboxes.value[layer];
            std::uint32_t seq = ++subset_layer_seq[layer];
            if (seq == 0U) {
                seq = subset_layer_seq[layer] = 1U;
                std::atomic_ref<std::uint32_t>(box.seq).store(0U, std::memory_order_release);
            }
            STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_subset_publish(
                view, gpu_ptrs, vram_ptrs, v.abort, s.experts, seq, subset_mailboxes_dev + layer, stream));
            STRIX_CUDA_CHECK(cudaEventRecord(ev_fork[layer], stream));
            if (shared && !shared_join) shared(stream);
            STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_ptrs(
                view, gpu_ptrs, s.experts, v.abort, stream, o.native_mxfp4_fast));
            // Kick WDDM command buffer submission without blocking.
            const cudaError_t kick = cudaEventQuery(ev_fork[layer]);
            if (kick != cudaSuccess && kick != cudaErrorNotReady) STRIX_CUDA_CHECK(kick);

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            unsigned spins = 0;
            for (;;) {
                if (std::atomic_ref<std::uint32_t>(box.seq).load(std::memory_order_acquire) == seq) break;
                if ((++spins & 0x3FFU) == 0U) {
                    const cudaError_t q = cudaEventQuery(ev_fork[layer]);
                    if (q != cudaSuccess && q != cudaErrorNotReady) STRIX_CUDA_CHECK(q);
                    if (std::chrono::steady_clock::now() >= deadline)
                        throw std::runtime_error("ds41 native_subsets mailbox timeout");
                    std::this_thread::yield();
                }
            }
            if (box.error & 1U) throw std::runtime_error("invalid native subset union");
            if (box.error & 2U) throw std::runtime_error("invalid native subset id");
            if (in_token) {
                subset_layers[layer].ids = box.count;
                subset_layers[layer].misses = box.vram_misses;
                last.lookups += box.count;
                last.misses += box.vram_misses;
                last.miss_layers += (box.vram_misses != 0U);
            }
            if (box.io_misses != 0U) {
                std::vector<unsigned> misses(box.io_miss_groups, box.io_miss_groups + box.io_misses);
                const auto launch = [&](unsigned group, const unsigned char* base, bool gate) {
                    view.first = group;
                    view.arena = base;
                    STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_stage(view, stream, o.native_mxfp4_fast, gate));
                };
                auto* pinned = pinned_table.data() + std::size_t{layer} * s.experts;
                subsets->run(sources_by_layer.at(layer), box.ids, misses, pinned, stream, launch, [] {});
            }
            return;
        }
        auto* ids = subset_routes.value;
        auto* slots = subset_slots.value;
        auto& count = ids[s.experts];
        auto& aborted = ids[s.experts+1];
        const auto fetch = [&](void* dst, const void* src, size_t n) {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream));
        };
        fetch(ids, view.experts, view.groups*sizeof(unsigned));
        fetch(&count, view.counts, sizeof(count));
        fetch(slots, v.slot_of+unit_base[layer], s.experts*sizeof(int));
        fetch(&aborted, v.abort, sizeof(aborted));
        STRIX_CUDA_CHECK(cudaEventRecord(ev_fork[layer], stream));
        if (shared && !shared_join) shared(stream);
        // Wait only for route metadata. Shared compute can overlap I/O.
        STRIX_CUDA_CHECK(cudaEventSynchronize(ev_fork[layer]));
        if (aborted || !count || count > view.groups) throw std::runtime_error("invalid native subset union");
        std::vector<unsigned> misses, hits;
        for (unsigned j = 0; j < count; ++j) {
            if (ids[j] >= s.experts) throw std::runtime_error("invalid native subset id");
            const int slot = slots[ids[j]];
            if (slot < 0) misses.push_back(j);
            else if (unsigned(slot) >= v.slots || unsigned(slot) == v.guard_slot)
                throw std::runtime_error("invalid native subset slot");
            else hits.push_back(j);
        }
        const auto* arena = view.arena;
        const auto launch = [&](unsigned group, const unsigned char* base, bool gate) {
            view.first = group;
            view.arena = base;
            STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_stage(view, stream, o.native_mxfp4_fast, gate));
        };
        auto* pinned = pinned_table.data() + layer*s.experts;
        if (in_token) {
            subset_layers[layer].ids = count;
            subset_layers[layer].misses = static_cast<unsigned>(misses.size());
            last.lookups += count;
            last.misses += static_cast<unsigned>(misses.size());
            last.miss_layers += !misses.empty();
        }
        subsets->run(sources_by_layer.at(layer), ids, misses, pinned, stream, launch, [&] {
            for (unsigned j : hits) {
                const auto* base = arena + size_t(slots[ids[j]])*s.expert_bytes();
                launch(j, base, true);
                launch(j, base, false);
            }
        });
    }
    TierSiteOptions o;
    using Pairs = ::strix::cuda::core::RoutedPairs<DeviceBuffer>;
    std::unique_ptr<Pairs> pairs;
    bool external = false;  // RoutedStorage::external: every site goes to o.external_site
    [[nodiscard]] bool resident() const noexcept { return pairs != nullptr || external; }
    std::string identity;
    MoeShape s;
    std::uint32_t L = 0, K = 0, predict = 0, residents = 0;
    Handle<ss_desc*, ts_desc_free> desc;
    Handle<ss_plan*, ts_plan_free> plan;
#if __has_include(<tierstream/dg_matrix.h>)
    using Early = tier::EarlyGateUpDispatcher<tier::CudaEarlySlot>;
    std::unique_ptr<Early> early; // destroyed after c
#endif
    Handle<ss_ctx*, ts_close> c;
    ::strix::tier::Protection protection;
    void protect_fixed() {
        for (unsigned l = 0; l < protection.rows.size(); ++l)
            if (!protection.rows[l].empty())
                ts_check(protection.apply(ts_dg_keep, c.value, int(l), nullptr, 0), "keep fixed experts");
    }
    cudaStream_t step = nullptr;  // borrowed until end or abort
    bool fenced = false;
    ss_dg_device_view v{};
    std::vector<std::uint32_t> unit_base;  // host copy of the view's unit_base
    // the predictor runs on a forked branch of the step (captured with it)
    Stream side;
    DeviceBuffer<std::int32_t> frozen;
    using Event = Handle<cudaEvent_t, cudaEventDestroy>;
    std::deque<Event> ev_fork, ev_join;
    Handle<unsigned*, cudaFreeHost> prompt_bits;
    Event prompt_done;
    int pending_layer = -1;
    std::vector<std::int32_t> pending_hot;

    using Ids = std::vector<std::int32_t>;
    std::vector<Ids> protected_ids;
    ::strix::tier::PromptFeedback feedback;
    std::future<ss_status> lookahead;
    Ids predicted;
    unsigned ring_width = 0, previous_prompt_misses = 0;
#ifdef STRIX_TS_PROMPT_LANDINGS
    static constexpr unsigned probe_depth = 2;
#else
    static constexpr unsigned probe_depth = 1;
#endif
    DeviceBuffer<unsigned> probe_ids;
    DeviceBuffer<float> probe_scores, probe_weights;
    Handle<unsigned*, cudaFreeHost> prompt_routes;

    void join_lookahead() {
        if (!lookahead.valid()) return;
        const auto status = lookahead.get();
        if (status == TS_E_CAPACITY) {
            predicted.clear();
            ++prompt_prefetch_declines;
        } else {
            ts_check(status, "native lookahead");
            ++prompt_prefetches;
        }
    }

    // Borrow the billed spares between tokens. Protect the decode MRU set
    // across *every* layer, including the layer whose hold is replaced.
    void start_ring() {
        protected_ids.assign(L, {});
        std::vector<ts_dg_unit> units(o.slots);
        unsigned total = 0;
        ts_check(ts_dg_residency(c, units.data(), o.slots, &total), "span residency");
        for (unsigned i = 0; i < std::min(total, residents); ++i)
            protected_ids.at(units[i].gated).push_back(units[i].unit);
        ring_width = std::min(s.experts, o.spare_slots / 4U);
        ts_check(ts_dg_set_budgets(c, 0, o.prefetch_per_layer, o.prefetch_per_token), "borrow prompt slots");
        for (unsigned l = 0; l < L; ++l) {
            const auto& ids = protected_ids[l];
            ts_check(protection.apply(ts_dg_keep, c.value, int(l), ids.data(), int(ids.size())), "protect decode slots");
        }
    }

    void release_warm() {
        join_lookahead();
        if (!protected_ids.empty()) {
            for (unsigned l = 0; l < L; ++l)
                ts_check(protection.apply(ts_dg_keep, c.value, int(l), nullptr, 0), "release decode slots");
            ts_check(ts_dg_set_budgets(c, o.spare_target, o.prefetch_per_layer, o.prefetch_per_token), "restore decode slots");
            protected_ids.clear();
            predicted.clear();
        }
    }

    // One outstanding hold per arena. The next demand fence normally covers
    // this event too. Other consumers must drain it before mutating the cache.
    void release_prompt(bool ordered = false) {
        join_lookahead();
        if (pending_layer < 0) return;
        if (!ordered) STRIX_CUDA_CHECK(cudaEventSynchronize(prompt_done));
        if (s.is_rot_lut()) ::strix::cuda::core::l2::finish_phase();
        ts_check(protection.apply(ts_dg_keep, c.value, pending_layer, pending_hot.empty() ? nullptr : pending_hot.data(),
                            static_cast<int>(pending_hot.size())), "release routed prompt");
        pending_hot.clear();
        pending_layer = -1;
    }
    void native_prompt(unsigned layer, unsigned rows, const unsigned* routes, ::strix::cuda::core::Mxfp4Routes view,
                       cudaStream_t stream, bool probe, const std::function<void(cudaStream_t)>& shared_expert,
                       cudaEvent_t shared_join) {
        const int g = static_cast<int>(layer);
        if (pending_layer >= 0) STRIX_CUDA_CHECK(cudaStreamWaitEvent(stream, prompt_done, 0));
        const bool span = prompt_routes.value != nullptr;
        // A completely protected layer needs neither a host union nor a
        // new hold. Extend the previous consumer event through this layer
        // so the next cache mutation also waits for this snapshot.
        const bool compact = span && rows > ::strix::cuda::core::mxfp4_act_rows(rows, true);
        if (!compact && span && layer && pending_layer >= 0 && !protected_ids.empty() &&
            protected_ids[layer].size() == s.experts) {
            join_lookahead();
            if (shared_expert && !shared_join) shared_expert(stream);
            STRIX_CUDA_CHECK(cudaMemcpyAsync(logical_slots.get(), v.slot_of + unit_base[layer],
                s.experts * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            view.slot_of = logical_slots.get();
            STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4(view, stream, o.native_mxfp4_fast));
            STRIX_CUDA_CHECK(cudaEventRecord(prompt_done, stream));
            return;
        }
        const auto count = std::size_t{rows} * K;
        auto* ids = prompt_bits.value;
        if (span) {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(prompt_routes.value, routes, count * sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
        } else {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(ids, view.experts, view.groups * sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
            STRIX_CUDA_CHECK(cudaMemcpyAsync(ids + s.experts, view.counts, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
        }
        // The host needs the actual routes for sparse demand and ranking.
        // Fence the copy only, leaving shared compute in flight.
        STRIX_CUDA_CHECK(cudaEventRecord(ev_fork[layer], stream));
        if (shared_expert && !shared_join) shared_expert(stream);
        join_lookahead();
        STRIX_CUDA_CHECK(cudaEventSynchronize(ev_fork[layer]));
        release_prompt(true);

        Ids base, next, demand, hot;
        std::vector<unsigned> misses;
        unsigned width = std::min({40U, residents / 2, s.experts});
        if (span) {
            if (!layer) release_warm();
            if (protected_ids.empty()) start_ring();
            width = ring_width;
            base = protected_ids[layer];
            base.insert(base.end(), predicted.begin(), predicted.end());
            predicted.clear();
            using Plan = ::strix::exec::LayerSpanPrefill;
            // A native layer is one positive-stride descriptor part.
            std::vector<Plan::Location> disk(s.experts);
            for (unsigned e = 0; e < s.experts; ++e) disk[e].offset = e;
            for (auto e : base) disk.at(e).resident = true;
            const std::span<const unsigned> matrix(prompt_routes.value, count);
#ifdef STRIX_TS_PROMPT_LANDINGS
            // No speculative VRAM holds. Two groups can be live during upload,
            // leaving two widths for hot replacements until active victims retire.
            constexpr bool final_span = false;
#else
            constexpr bool final_span = true;
#endif
            auto job = ::strix::exec::SpanJob::make(o.layer_span, layer, s.experts, K, matrix, final_span, {}, disk);
            const double now_ns = feedback.timing() ? std::chrono::duration<double, std::nano>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
            feedback.step(layer, matrix, double(job.plan.reads.size()) * double(s.expert_bytes()), now_ns);
#ifdef STRIX_TS_PROMPT_LANDINGS
            if (o.layer_span.warm_per_layer) {
                const auto tail = matrix.last(std::min<std::size_t>(rows, 2048U) * K);
                job.hot = ::strix::exec::HotPromoter::rank(layer, tail, K, s.experts, {}, 0, 0, s.experts);
            }
#endif
            hot = job.prompt_keep(feedback, layer, L, protected_ids[layer], width, !final_span);
            // DG protects every decode resident in transient mode. Holding newly
            // ranked experts across layers would eventually pin the entire ring.
            if (transient_prefill) hot = protected_ids[layer];
            demand.assign(job.active.begin(), job.active.end());
            // Release a cold tail slot only for a specific hot promotion.
            std::erase_if(base, [&](int e) {
                return !std::binary_search(job.active.begin(), job.active.end(), unsigned(e)) &&
                       std::find(hot.begin(), hot.end(), e) == hot.end();
            });
#ifdef STRIX_TS_PROMPT_LANDINGS
            unsigned second_budget = 0;
            double read_ns = 0;
#endif
            if (rows >= prompt_probe_rows && layer + 1 < L) {
                const auto sample = probe ? std::span<const unsigned>(prompt_routes.value + count, prompt_probe_rows * K) : matrix;
                const auto& warm = protected_ids[layer+1];
                for (auto e : Plan::predictions(sample, s.experts, s.experts)) {
                    if (std::find(warm.begin(), warm.end(), int(e)) == warm.end()) next.push_back(int(e));
#ifndef STRIX_TS_PROMPT_LANDINGS
                    if (next.size() == width) break;
#endif
                }
#ifdef STRIX_TS_PROMPT_LANDINGS
                // Landings are host-only. Bound the ranked prefix before sorting
                // for disk locality, leaving headroom for current routed reads.
                const auto capacity = o.disk_prefetch ? o.disk_landings : 0U;
                const auto current = std::min(capacity / 2U, static_cast<unsigned>(job.plan.reads.size()));
                const ::strix::exec::PrefillLookahead policy{capacity, layer ? previous_prompt_misses : 0U};
                const auto budget = policy.budget(capacity, current);
#ifdef SS_DG_DISK_TIER
                if (feedback.timing() && budget) {
                    ss_dg_stats stats{};
                    if (ts_stats_dg(c, &stats) == TS_OK && stats.disk_reads)
                        read_ns = double(stats.disk_read_ns) / double(stats.disk_reads);
                }
#endif
                feedback.land(next, sample, K, read_ns, current, 1);
                if (next.size() > budget) next.resize(budget);
                second_budget = ::strix::exec::available_prefetch(budget, static_cast<unsigned>(next.size()), 32U);
                previous_prompt_misses = current;
#else
                std::sort(next.begin(), next.end());
#endif
            }
            // Keep the original residents and any speculative hits until
            // their final group. Only the misses require placement.
            misses = job.plan.reads;
#ifdef STRIX_TS_PROMPT_LANDINGS
            // Submit both probes before the first group upload. Leave current
            // demand on the striped staging queue so it cannot starve hints.
            if (!next.empty()) {
                ts_check(ts_dg_prefetch_landings(c, g+1, next.data(), int(next.size())), "prompt landings");
                ++prompt_prefetches;
            }
            if (probe && second_budget && layer + 2 < L) {
                const std::span<const unsigned> sample(prompt_routes.value + count + prompt_probe_rows * K, prompt_probe_rows * K);
                const auto ids2 = Plan::predictions(sample, s.experts, second_budget);
                Ids ahead(ids2.begin(), ids2.end());
                feedback.land(ahead, sample, K, read_ns, previous_prompt_misses + unsigned(next.size()), 2);
                if (!ahead.empty()) {
                    ts_check(ts_dg_prefetch_landings(c, g+2, ahead.data(), int(ahead.size())), "second prompt lookahead");
                    ++prompt_prefetches;
                }
            }
#endif
        } else {
            const unsigned n = ids[s.experts];
            if (!n || n > view.groups || *std::max_element(ids, ids+n) >= s.experts)
                throw std::invalid_argument("invalid MXFP4 prompt union");
            demand.assign(ids, ids+n);
        }
        const unsigned n = static_cast<unsigned>(demand.size());
        if (!width || !n) throw std::runtime_error("invalid MXFP4 prompt group");
        span_lookups += n;
        // The spare budget limits new placements. All resident demand is
        // protected already. A short union that fits needs only one slot
        // snapshot, consumer launch and completion fence for this layer.
        if (o.packed_decode && span && rows <= 32U && misses.size() <= width) width = n;
        try {
            view.slot_of = logical_slots.get();
            view.packed_x = native_fp8.get();
            view.input_rows = rows;
            view.entries = rows * K;
            using Subset = ::strix::cuda::core::Mxfp4Subset;
            if (span && o.native_mxfp4_fast && rows <= 32 && n <= Subset::capacity &&
                !(s.hidden%256) && !(s.inter%256)) {
                // The scan and SpanJob both enumerate the union in expert order.
                // Keep activation and output addresses in original route order.
                Subset batch{};
                static_cast<::strix::cuda::core::Mxfp4Routes&>(batch) = view;
                batch.groups = 0;
                Ids requests;
                for (unsigned i = 0; i < n; ++i) {
                    const auto e = demand[i];
                    if (std::binary_search(misses.begin(), misses.end(), unsigned(e))) requests.push_back(e);
                    else batch.index[batch.groups++] = static_cast<unsigned char>(i);
                }
                STRIX_CUDA_CHECK(::strix::cuda::core::pack_mxfp4_decode_input(view, stream));
                batch.decode_input_ready = true;
                bool issued = false;
                const auto submit = [&] {
                    // Protect the snapshot only. The previous hold stays live
                    // through make_resident, and consumers use the frozen table.
                    ::strix::cuda::core::snapshot_subset<<<1,64,0,stream>>>(
                        HeldSlot{v, layer}, batch, logical_slots.get());
                    STRIX_CUDA_CHECK(cudaGetLastError());
                    STRIX_CUDA_CHECK(cudaEventRecord(ev_fork[layer], stream));
                    STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_subset(batch, stream));
                    STRIX_CUDA_CHECK(cudaEventRecord(prompt_done, stream));
                    issued = true;
                    batch.groups = 0;
                };
                if (batch.groups) submit();
                Ids retained = base;
                // Submit a mixed demand batch. TierStream launches file reads
                // asynchronously and sends pinned copies before draining them.
                for (unsigned first = 0; first < requests.size(); first += width) {
                    const unsigned size = std::min(width, unsigned(requests.size())-first);
                    const auto* load = requests.data()+first;
                    Ids group = retained;
                    for (unsigned j = 0; j < size; ++j) {
                        const auto e = load[j];
                        group.push_back(e);
                        if (std::find(hot.begin(), hot.end(), e) != hot.end()) retained.push_back(e);
                        batch.index[batch.groups++] = static_cast<unsigned char>(
                            std::lower_bound(demand.begin(), demand.end(), e)-demand.begin());
                    }
                    if (issued) STRIX_CUDA_CHECK(cudaEventSynchronize(ev_fork[layer]));
                    ts_check(protection.apply(ts_dg_make_resident, c.value, g, load, int(size)), "wide upload");
                    if (issued) STRIX_CUDA_CHECK(cudaEventSynchronize(prompt_done));
                    ts_check(protection.apply(ts_dg_keep, c.value, g, group.data(), int(group.size())), "wide hold");
                    submit();
                }
                pending_hot = std::move(hot);
                pending_layer = g;
                return;
            }
            // routes_scan emits experts in increasing ID order. Count the
            // already copied routes without another device-to-host fence.
            std::vector<unsigned> counts;
            if (compact) {
                counts.resize(s.experts);
                for (std::size_t i = 0; i < count; ++i) ++counts.at(prompt_routes.value[i]);
                view.act_capacity = unsigned(native_act.size() / s.inter);
            }
            Ids retained = base;
            for (unsigned first = 0; first < n;) {
                // A protected hit needs a slot snapshot but no spare. Keep
                // route order and charge the upload bank only for new slots.
                const unsigned size = span ? ::strix::exec::native_prompt_width(
                    std::span<const std::int32_t>(demand).subspan(first), width, [&](std::int32_t e) {
                        return !std::binary_search(misses.begin(), misses.end(), unsigned(e));
                    }) : std::min(width, n - first);
                const unsigned end = first + size;
                Ids group = retained, load;
                for (unsigned i = first; i < end; ++i) {
                    const auto e = demand[i];
                    if (!span || std::binary_search(misses.begin(), misses.end(), unsigned(e))) {
                        group.push_back(e);
                        load.push_back(e);
                    }
                    if (std::find(hot.begin(), hot.end(), e) != hot.end() &&
                        std::find(retained.begin(), retained.end(), e) == retained.end()) retained.push_back(e);
                }
                // The old hold protects the previous group while its
                // consumer runs. It can retire after the new upload.
                if (first) STRIX_CUDA_CHECK(cudaEventSynchronize(ev_fork[layer]));
                if (!load.empty())
                    ts_check(protection.apply(ts_dg_make_resident, c.value, g, load.data(), int(load.size())), "hold MXFP4 group");
                if (span) ts_check(protection.apply(ts_dg_keep, c.value, g, group.data(), int(group.size())), "protect prompt group");
                // The next snapshot follows the old consumer on this stream.
                // Its ev_fork fence precedes the next host cache mutation.
                view.first = first;
                view.groups = end-first;
                ::strix::cuda::core::snapshot_slots<<<1,64,0,stream>>>(
                    HeldSlot{v, layer}, view.experts+first, logical_slots.get(), view.groups);
                STRIX_CUDA_CHECK(cudaGetLastError());
                STRIX_CUDA_CHECK(cudaEventRecord(ev_fork[layer], stream));
                if (compact) {
                    unsigned limit = view.entry_end;
                    for (unsigned i = first; i < end; ++i) limit += counts[demand[i]];
                    while (view.entry_end < limit) {
                        view.entry_begin = view.entry_end;
                        view.entry_end = std::min(limit, view.entry_begin + view.act_capacity);
                        STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4(view, stream, o.native_mxfp4_fast));
                    }
                } else {
                    STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4(view, stream, o.native_mxfp4_fast));
                }
                STRIX_CUDA_CHECK(cudaEventRecord(prompt_done, stream));
                first = end;
            }
            pending_hot = std::move(hot);
            pending_layer = g;
#ifndef STRIX_TS_PROMPT_LANDINGS
            if (!next.empty()) {
                // ABI without landing submission. Serialize cache mutations
                // on the snapshot event, never on the MoE completion event.
                int device;
                STRIX_CUDA_CHECK(cudaGetDevice(&device));
                predicted = next;
                const auto& warm = protected_ids[layer+1];
                next.insert(next.end(), warm.begin(), warm.end());
                lookahead = std::async(std::launch::async, [this, device, g, next = std::move(next)] {
                    STRIX_CUDA_CHECK(cudaSetDevice(device));
                    STRIX_CUDA_CHECK(cudaEventSynchronize(ev_fork[g]));
                    return protection.apply(ts_dg_make_resident, c.value, g+1, next.data(), int(next.size()));
                });
            }
#endif
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            (void)protection.apply(ts_dg_keep, c.value, g, nullptr, 0);
            throw;
        }
    }

    DeviceBuffer<std::uint32_t> d_pred;
    using Hint = ::strix::cuda::core::RouteMailbox<kMaxPred>;
    Handle<Hint*, cudaFreeHost> hints;
    Hint* device_hints = nullptr;
    using Shadow = ::strix::spec::MarginalMissCutter::Shadow;
    Handle<Shadow*, cudaFreeHost> shadow;
    Shadow* device_shadow = nullptr;
    ::strix::tier::DeferredAdmitTracker deferred_admit{::strix::tier::spec_deferred_admit_enabled()};
    Handle<std::uint32_t*, cudaFreeHost> deferred_ids;
    std::uint32_t spec_pass_rows = 0;
    std::uint32_t active_spec_rows = 0;
    std::uint64_t deferred_before = 0;
    std::vector<ss_dg_unit> deferred_payload;
    unsigned next_hint = 2;
    std::uint64_t hint_ids = 0;
    DeviceBuffer<float> d_scores, d_pred_w;
    DeviceBuffer<std::uint8_t> rot_lut_ws_buf;  // allocated only when s.is_rot_lut(); stable across CUDA Graph replays
    RotLutWorkspace rot_lut_ws;
    std::vector<ss_dg_unit> seed;  // the seed keys as (gated, unit), read by ts_open
    ss_dg_stats before{};
    bool prompt_stats_pending = false;
    TierTokenStats last{};
    bool in_token = false;
    bool winpf = false;
    bool transient_prefill = false;
    bool three_tier = false, inclusive = false;  // the file tier / the inclusive share are on

    Impl(const MoeShape& shape, const TierSiteOptions& options) : o(options), s(shape), L(o.layers), K(shape.top_k) {}
    Impl(const GgufExpertReader* reader, const MoeShape& shape, const TierSiteOptions& opt, const ts_desc* native = nullptr)
        : o(opt), s(shape), L(opt.layers), K(shape.top_k ? shape.top_k : 6) {
        s.top_k = K;
        s.format = native ? RoutedFormat::native_mxfp4 : o.routed_format;
        if (o.ooo_subset && !native) throw std::invalid_argument("subset dispatch requires native experts");
        if (native) {
            if (o.routed_storage != TierSiteOptions::RoutedStorage::tiered || !o.physical_ids.empty() ||
                s.hidden != 5120 || s.inter != 2304 || s.experts < K || s.experts > 1024 || K != 6 || s.limit != 10 ||
                o.max_rows > 32 || o.prompt_rows > kMaxNativeSpanRows || ts_desc_n_layers(native) != int(L))
                throw std::invalid_argument("native MXFP4 shape or layer mismatch");
            identity = o.native_mxfp4_fast ? "cuda-ds41-mxfp4-e8m0-fp8-v1" : "cuda-ds41-mxfp4-e8m0-v1";
            if (o.native_mxfp4_fast) {
                int device = 0;
                cudaDeviceProp props{};
                STRIX_CUDA_CHECK(cudaGetDevice(&device));
                STRIX_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
                if (props.major != 12 || props.minor != 0)
                    throw std::invalid_argument("MXFP4 FP8 candidate requires sm_120a");
            }
            const auto act_rows = ::strix::cuda::core::mxfp4_act_rows(o.prompt_rows,
                o.layer_span.dense_coverage > 0 && o.spare_slots >= 4);
            native_act.resize(std::size_t{std::max(o.max_rows, act_rows)} * K * s.inter);
            if (o.native_mxfp4_fast)
                native_fp8.resize(::strix::cuda::core::mxfp4_prompt_bytes(
                    std::max(o.max_rows, o.prompt_rows), s.hidden,
                    std::size_t{std::max(o.max_rows, act_rows)} * K, s.inter));
            if (o.prompt_rows) {
                logical_slots.resize(s.experts);
                if (o.layer_span.dense_coverage > 0 && o.spare_slots >= 4) {
                    STRIX_CUDA_CHECK(cudaMallocHost(&prompt_routes.value, (std::size_t{o.prompt_rows} + probe_depth * prompt_probe_rows) * K * sizeof(unsigned)));
                    if (o.policy)
                        feedback.configure(*o.policy, L, s.experts, std::min(s.experts, o.spare_slots / 4U));
                    probe_ids.resize(prompt_probe_rows * K);
                    probe_weights.resize(prompt_probe_rows * K);
                    probe_scores.resize(prompt_probe_rows * s.experts);
                }
                STRIX_CUDA_CHECK(cudaMallocHost(&prompt_bits.value, (s.experts + 1U) * sizeof(unsigned)));
                STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&prompt_done.value, cudaEventDisableTiming));
            }
        } else if (s.format == RoutedFormat::native_mxfp4) {
            throw std::invalid_argument("native MXFP4 requires a descriptor");
        }
        if (o.routed_storage == TierSiteOptions::RoutedStorage::external) {
            if (!o.external_site) throw std::invalid_argument("ds41 tier site: external storage needs an external site");
            external = true;
            identity = o.external_identity;
            residents = L * s.experts;
            return;
        }
        if (o.routed_storage == TierSiteOptions::RoutedStorage::resident_pairs) {
            if (s.is_rot_lut()) throw std::invalid_argument("ds41 tier site: resident pairs take the pack, not a routed rot-lut format");
            if (!o.routed_overlay || !o.routed_overlay->on()) throw std::invalid_argument("routed pack admission failed");
            const auto& overlay = *o.routed_overlay;
            const auto layout = hybrid_rot_lut::plan_routed(overlay.sites(), L, s.experts, s.hidden, s.inter);
            pairs = std::make_unique<Pairs>(overlay, layout, L, s.hidden, s.inter, s.experts, K, o.max_rows, o.device_bytes, o.stream_selected);
            identity = (o.stream_selected ? "ds41-cuda-staged-pair-a8g64-v1:" : "ds41-cuda-routed-pair-a8g64-v1:") + overlay.content_hex();
            residents = o.stream_selected ? 0U : L * s.experts;
            return;
        }
        if (!native && !reader && o.rot_lut_layer_offsets.empty()) throw std::invalid_argument("tiered storage requires a GGUF expert reader");
        if (!o.physical_ids.empty()) {
            if (o.physical_ids.size() != std::size_t{L} * s.experts || o.hits_first)
                throw std::invalid_argument("invalid pack permutation or early routes");
            physical.resize(o.physical_ids.size());
            STRIX_CUDA_CHECK(cudaMemcpy(physical.get(), o.physical_ids.data(), physical.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
            const unsigned words = s.experts / 32 + 1;
            exported.resize(std::max(o.max_rows * K, words));
            if (o.prompt_rows) {
                STRIX_CUDA_CHECK(cudaMallocHost(&prompt_bits.value, words * sizeof(unsigned)));
                STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&prompt_done.value, cudaEventDisableTiming));
            }
            logical_slots.resize(s.experts);
        }
        if (s.is_rot_lut()) {
            const std::size_t ws_bytes = rot_lut_workspace_bytes(std::max(o.max_rows, o.prompt_rows), s);
            if (!ws_bytes) throw std::invalid_argument("ds41 tier site: unsupported rot-lut shape");
            rot_lut_ws_buf.resize(ws_bytes);
            rot_lut_ws = rot_lut_workspace_views(rot_lut_ws_buf.get(), std::max(o.max_rows, o.prompt_rows), s);
        }
        if (o.max_rows == 0 || o.max_rows > SS_DG_MAX_IDS / K || o.max_predict > kMaxPred / o.max_rows) throw std::invalid_argument("ds41 tier site: rows / top_k / predict");
        const std::uint32_t E = s.experts;
        if (o.hits_first) {
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
            if (o.max_rows * K > 256) throw std::invalid_argument("hits-first supports at most 256 routed ids");
            frozen.resize(E);
#else
            throw std::invalid_argument("hits-first requires tierstream ss_dg_slot_if_ready");
#endif
        }
        const std::uint64_t keys = std::uint64_t{L} * E;
        const std::uint32_t D = o.spare_slots;  // global, as the engine cache (dg_spare_slots)
        if (o.slots <= D || o.slots - D > keys || o.spare_target > D) throw std::invalid_argument("ds41 tier site: slots / spare target");
        residents = o.slots - D;
        // the library places the residents by this priority (then the plan's residents, then key order), and it is the
        // initial recency order, as the engine cache's seed (the plan's tiers below only give the counts)
        for (const std::uint32_t k : o.seed)
            if (k < keys) seed.push_back(ss_dg_unit{static_cast<std::int32_t>(k / E), static_cast<std::int32_t>(k % E)});

        ss_file_identity expected{};
        int sources = 0;
        bool has_secondary = false;
        if (native) {
            Handle<char*, ts_free> json;
            std::size_t length = 0;
            ts_check(ts_desc_to_json(native, &json.value, &length), "native descriptor");
            const auto root = ::strix::serve::parse_json_unique({json.value, length});
            const auto field = [](const ::strix::serve::Json& obj, const char* name) -> const ::strix::serve::Json& {
                const auto* value = obj.find(name);
                if (!value) throw std::invalid_argument(std::string("native descriptor missing ") + name);
                return *value;
            };
            const auto& layers = field(root, "layers").as_array();
            const auto& native_sources = field(root, "sources").as_array();
            sources = static_cast<int>(native_sources.size());
            for (const auto& file : native_sources) {
                if (o.weight_read.has_secondary_utf8(field(file, "path").as_string())) {
                    has_secondary = true;
                    break;
                }
            }
            if (!sources && !o.weight_read.weight_dirs.empty()) has_secondary = true;
            if (o.ooo_subset) {
                if (o.verify_hash) throw std::invalid_argument("subset reads require whole-unit hash verification off");
                const std::uint64_t codes = s.hidden*s.inter/2, scales = codes/16;
                using Spans = std::vector<::strix::moe::SubsetSpan>;
                subsets = std::make_unique<::strix::cuda::core::SubsetStreamer>(
                    Spans{{0,codes},{2*codes,codes},{3*codes,scales},{3*codes+2*scales,scales}},
                    Spans{{codes,codes},{3*codes+scales,scales}});
            }
            for (unsigned l = 0; l < L; ++l) {
                const auto& layer = layers.at(l);
                const auto& parts = field(layer, "parts").as_array();
                if (parts.size() != 1 || field(parts[0], "format").as_string() != "x-ds41-mxfp4-e8m0" ||
                    field(layer, "top_k").as_int() != K || ts_desc_layer_units(native, int(l)) != int(E) ||
                    ts_desc_unit_bytes(native, int(l)) != s.expert_bytes())
                    throw std::invalid_argument("invalid native MXFP4 layer " + std::to_string(l));
                if (subsets) {
                    const auto& part = parts.front();
                    const auto& file = field(root, "sources").as_array().at(field(part,"source").as_int());
                    sources_by_layer.push_back(::strix::moe::SubsetSource::open(field(file,"path").as_string().c_str(),
                        field(part,"offset").as_int(), field(part,"stride").as_int(), s.expert_bytes(), E,
                        o.weight_read.weight_dirs.c_str(), o.weight_read.drive_readers));
                }
            }
        } else {
            if (!o.source) {
                if (auto status = weight::open_source(o.model, o.source); !status) throw std::runtime_error(status.detail);
            }
            const auto key = weight::source_file_key(*o.source);
            if (!key || !o.source->size()) throw std::runtime_error("tierstream needs a nonempty primary file");
            expected = {key->device, key->file, o.source->size()};
            const std::string json = descriptor(reader, s, o.model, L, o.rot_lut_layer_offsets, o.source_strides, o.verify_hash ? o.source.get() : nullptr);
            ts_check(ts_desc_from_json(json.data(), json.size(), &desc.value), "descriptor");
            has_secondary = o.weight_read.has_secondary(o.model);
        }
        const ts_desc* layout = native ? native : desc.value;
        // tiers (counts per layer): the first slots - spares distinct keys of the seed resident (then key order)
        std::vector<std::uint8_t> tiers(static_cast<std::size_t>(keys), static_cast<std::uint8_t>(TS_TIER_PINNED));
        std::uint32_t placed = 0;
        for (const std::uint32_t k : o.seed) {
            if (placed == residents) break;
            if (k < keys && tiers[k] != TS_TIER_RESIDENT) {
                tiers[k] = static_cast<std::uint8_t>(TS_TIER_RESIDENT);
                ++placed;
            }
        }
        for (std::uint64_t k = 0; k < keys && placed < residents; ++k)
            if (tiers[static_cast<std::size_t>(k)] != TS_TIER_RESIDENT) {
                tiers[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(TS_TIER_RESIDENT);
                ++placed;
            }
        // three-tier: the next pinned_units keys by the same priority stay pinned, every other non-resident key is
        // file-tier (rtx::tier_plan sized the counts); pinned_units >= the non-resident keys = the two-tier tiers
        three_tier = std::uint64_t{o.pinned_units} < keys - residents;
        if (three_tier) {
            transient_prefill = envcfg::choice("DG_PREFILL_TRANSIENT", {"1", "true", "on"}, -1) >= 0;
#ifndef SS_DG_DISK_TIER
            throw std::runtime_error("ds41 tier site: the file tier needs a tierstream with SS_DG_DISK_TIER");
#endif
            std::vector<std::uint8_t> pin(static_cast<std::size_t>(keys), 0);
            std::uint32_t pinned = 0;
            for (const std::uint32_t k : o.seed)
                if (pinned < o.pinned_units && k < keys && tiers[k] != TS_TIER_RESIDENT && !pin[k]) {
                    pin[k] = 1;
                    ++pinned;
                }
            for (std::uint64_t k = 0; k < keys && pinned < o.pinned_units; ++k)
                if (tiers[static_cast<std::size_t>(k)] != TS_TIER_RESIDENT && !pin[static_cast<std::size_t>(k)]) {
                    pin[static_cast<std::size_t>(k)] = 1;
                    ++pinned;
                }
            for (std::uint64_t k = 0; k < keys; ++k)
                if (tiers[static_cast<std::size_t>(k)] != TS_TIER_RESIDENT && !pin[static_cast<std::size_t>(k)])
                    tiers[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(TS_TIER_DISK);
        }
        if (subsets) {
            // DG has no host-block borrow API. Transfer ownership of the
            // planned pinned keys to immutable per-layer slabs. Never pay
            // for a second pinned copy or move live weights under a reader.
            int dev = 0;
            cudaDeviceProp props{};
            STRIX_CUDA_CHECK(cudaGetDevice(&dev));
            STRIX_CUDA_CHECK(cudaGetDeviceProperties(&props, dev));
            subset_can_map_host = props.canMapHostMemory != 0;
            subset_zero_sync = ::strix::envcfg::strict_flag("STRIX_CUDA_DS41_SUBSET_ZERO_SYNC", true);
            STRIX_CUDA_CHECK(cudaMallocHost(&subset_routes.value, (E+2)*sizeof(unsigned)));
            STRIX_CUDA_CHECK(cudaMallocHost(&subset_slots.value, E*sizeof(int)));
            subset_layers.resize(L);
            pinned_table.resize(tiers.size(), nullptr);
            pinned_dev_table.resize(tiers.size(), nullptr);
            pinned_layers.resize(L);
            if (subset_can_map_host && subset_zero_sync) {
                STRIX_CUDA_CHECK(cudaHostAlloc(
                    &subset_mailboxes.value,
                    std::size_t{L} * sizeof(::strix::cuda::core::SubsetRouteMailbox),
                    cudaHostAllocMapped));
                std::memset(subset_mailboxes.value, 0,
                            std::size_t{L} * sizeof(::strix::cuda::core::SubsetRouteMailbox));
                STRIX_CUDA_CHECK(cudaHostGetDevicePointer(&subset_mailboxes_dev, subset_mailboxes.value, 0));
                subset_layer_seq.assign(L, 0U);
            }
            const auto bytes = s.expert_bytes();
            for (unsigned l = 0; l < L; ++l) {
                auto first = tiers.begin() + l*E;
                const auto n = std::count(first, first+E, TS_TIER_PINNED);
                if (!n) continue;
                pinned_bytes += n*bytes;
                if (pinned_bytes + 2*bytes > o.host_bytes) throw std::runtime_error("subset pinned budget");
                STRIX_CUDA_CHECK(cudaHostAlloc(
                    &pinned_layers[l].value, n*bytes,
                    subset_can_map_host ? cudaHostAllocMapped : cudaHostAllocDefault));
                unsigned char* dev_base = nullptr;
                if (subset_can_map_host)
                    STRIX_CUDA_CHECK(cudaHostGetDevicePointer(&dev_base, pinned_layers[l].value, 0));
                auto* dst = pinned_layers[l].value;
                auto* dev_dst = dev_base;
                const auto& src = sources_by_layer[l];
                for (unsigned e = 0; e < E; ++e) {
                    if (first[e] != TS_TIER_PINNED) continue;
                    std::uint64_t got = 0;
                    ts_check(ts_mfile_pread(src.file.get(), dst, bytes, src.offset + e*src.stride, &got), "pin subset");
                    if (got != bytes) throw std::runtime_error("short pinned expert");
                    pinned_table[l*E+e] = dst;
                    if (dev_dst) {
                        pinned_dev_table[l*E+e] = dev_dst;
                        dev_dst += bytes;
                    }
                    dst += bytes;
                    first[e] = TS_TIER_DISK;
                }
            }
        }
        inclusive = o.inclusive_units != 0;
#ifndef SS_DG_DISK_TIER
        if (inclusive) throw std::runtime_error("ds41 tier site: the inclusive share needs a tierstream with SS_DG_DISK_TIER");
#endif
        ss_budget b;
        ts_budget_defaults(&b);
        b.device_bytes = o.device_bytes;
        b.host_pinned_bytes = o.host_bytes;
        if (subsets) {
            const auto staging = 2*s.expert_bytes();
            if (o.host_bytes <= pinned_bytes+staging || o.device_bytes <= staging)
                throw std::runtime_error("subset staging budget");
            b.host_pinned_bytes -= pinned_bytes+staging;
            // Device staging is already charged to the replica site reserve.
        }
        b.margin_gib = 0;  // the caller's budgets are already net of its margins
        b.margin_fraction = 0;
        b.tier_mode = TS_TIER_MODE_EXCLUSIVE;
        b.dynamic_slots_per_layer = 2;  // the plan's billing only: dg_spare_slots sets the arena's D
        b.ring_slots = static_cast<std::uint32_t>(TierSite::bank_slots(o.max_rows, K));
        b.host_spare_units = o.host_spares;  // (+ the inclusive share: the replica adds it)
        ts_check(ts_plan_from_tiers(layout, &b, tiers.data(), tiers.size(), &plan.value), "plan");
        ss_options so;
        ts_options_defaults(&so);
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
        if (has_secondary) {
            so.weight_dirs = o.weight_read.weight_dirs.c_str();
            so.drive_readers = o.weight_read.drive_readers;
            so.weight_verify = o.weight_read.weight_verify == "always" ? SS_MFILE_VERIFY_ALWAYS : SS_MFILE_VERIFY_CACHED;
        }
#else
        if (has_secondary)
            throw std::invalid_argument("--weight-dirs secondary directories require a tierstream build with SS_MFILE");
#endif
        so.backend = SS_BACKEND_CUDA;
#if defined(SS_DG_SET_POLICY) && defined(SS_DG_AUTO_EVICT)
        so.policy = SS_POLICY_SCORED_AUTO;  // provision public score tables once; requests reset / select the policy
#elif defined(SS_DG_SET_POLICY) && defined(SS_DG_SCORED)
        so.policy = SS_POLICY_SCORED;
#endif
        so.forward_mode = TS_FORWARD_DEVICE_GATED;
        so.pin_planned = 0;
        if (native) so.direct_io = 1;
        else {
            so.source_identity_n = 1;
            so.source_identities = &expected;
        }
        so.verify_hash = o.verify_hash ? 1 : 0;
        // One context covers prompt holds and subsequent gated decode. Allow
        // cold disk fills and first replay to drain, keeping the service and
        // device on the same finite deadline. Wide prompts can touch all experts.
        if (three_tier && native)
            so.dg_wait_timeout_ms = std::max(so.dg_wait_timeout_ms, o.prompt_rows > 1 ? 120000U : 30000U);
        so.dg_max_ids = o.max_rows * K;
        so.dg_prefetch_per_layer = o.prefetch_per_layer;
        so.dg_prefetch_per_token = o.prefetch_per_token;
        so.dg_diag = o.diag ? 1U : 0U;
        so.dg_test_hooks = o.test_hooks ? 1U : 0U;
        so.dg_spare_target = o.spare_target;
        so.dg_spare_slots = D;
        so.dg_flush_ready = o.flush_ready ? 1U : 0U;
        if (!o.seed_heat.empty()) {
            if (o.seed_heat.size() != std::size_t{L} * s.experts) throw std::invalid_argument("seed heat geometry");
            heat = DeviceBuffer<unsigned long long>(o.seed_heat.size());
            STRIX_CUDA_CHECK(cudaMemcpy(heat.get(), o.seed_heat.data(), o.seed_heat.size() * sizeof(*heat.get()), cudaMemcpyHostToDevice));
        }
        so.dg_seed = seed.empty() ? nullptr : seed.data();
        so.dg_seed_n = static_cast<std::uint32_t>(seed.size());
        so.dg_prior = o.prior.empty() ? nullptr : o.prior.data();  // read during ts_open only
        so.dg_prior_len = o.prior.size();
        so.dg_wb_defer = o.wb_defer ? 1U : 0U;
        so.dg_wb_stream = o.wb_stream ? 1U : 0U;  // explicit both ways: an older tierstream's default was 0
        if (o.policy) {
            strix::tier::apply(*o.policy, so);
            if (!three_tier && !subsets) {
#ifdef SS_DG_DISK_QUEUE
                so.dg_disk_queue = 0;
#endif
#ifdef SS_DG_BANK_KEEP
                so.dg_bank_keep = 0;
#endif
            }
        }
#ifdef SS_DG_DISK_TIER
        if (three_tier || subsets) {
            so.dg_disk_tier = 1U;
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
            if (o.marginal_shadow) {
                STRIX_CUDA_CHECK(cudaHostAlloc(&shadow.value, sizeof(Shadow), cudaHostAllocMapped));
                *shadow.value = {};
                STRIX_CUDA_CHECK(cudaHostGetDevicePointer(&device_shadow, shadow.value, 0));
            }
#endif
            // File speculation is host-only. A serial reader or zero landing
            // budget falls back to demand reads, never speculative arena slots.
#ifdef SS_DG_LANDING
            so.dg_landing_blocks = !subsets && o.disk_prefetch ? o.disk_landings : 0U;
            if (so.dg_landing_blocks) {
                const unsigned default_ttl = o.policy ? o.policy->landing_ttl : 4U;
                so.dg_landing_ttl = ::strix::envcfg::number<unsigned>("STRIX_DS41_LANDING_TTL", default_ttl);
                so.dg_landing_max_queued = ::strix::ds41::landing_readers(
                    ::strix::ds41::read_location_count(o.weight_read.weight_dirs));
            }
            so.dg_disk_prefetch = so.dg_landing_blocks ? 1U : 0U;
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
            // Grouped/permuted sites only expose a logical L+1 router.
            if (so.dg_landing_blocks && native && !physical.size() && L > 2) {
                STRIX_CUDA_CHECK(cudaHostAlloc(&hints.value, L * sizeof(Hint), cudaHostAllocMapped));
                STRIX_CUDA_CHECK(cudaHostGetDevicePointer(&device_hints, hints.value, 0));
            }
#endif
#endif
            so.dg_disk_staging = subsets ? 1U : o.disk_staging;
#if defined(SS_DG_DISK_QUEUE_ADAPT) && defined(SS_DG_DISK_QUEUE_AUTO)
            if (o.disk_queue_adapt && o.disk_queue != kDiskQueueAuto)
                throw std::invalid_argument("adaptive FILE depth requires --disk-queue auto");
            so.dg_disk_queue_adapt = o.disk_queue_adapt;
#else
            if (o.disk_queue_adapt) throw std::invalid_argument("tierstream lacks adaptive FILE depth");
#endif
#ifdef SS_DG_BANK_KEEP
#ifndef SS_DG_BANK_KEEP_MID
            if (o.bank_keep > 1) throw std::invalid_argument("tierstream lacks midpoint bank retention");
#endif
            so.dg_bank_keep = o.bank_keep;
#else
            if (o.bank_keep) throw std::invalid_argument("tierstream lacks bank retention");
#endif
#ifdef SS_DG_CLEAN_EVICT
#ifdef SS_DG_FILE_BACKED_EVICT
            // Mode 2 retains the source even with zero inclusive blocks.
            // Mode 1 keeps clean eviction while releasing promoted homes.
            so.dg_clean_evict = native && three_tier && o.clean_evict && inclusive && !subsets
                ? SS_DG_FILE_BACKED_EVICT : unsigned(o.clean_evict);
#else
            so.dg_clean_evict = o.clean_evict;
#endif
#else
            if (o.clean_evict) throw std::invalid_argument("tierstream lacks clean eviction");
#endif
#ifdef SS_DG_PF_REVERT
            so.dg_pf_revert_unused = o.revert_unused;
#else
            if (o.revert_unused) throw std::invalid_argument("tierstream lacks unused prefetch reversion");
#endif
#ifdef SS_DG_DISK_QUEUE
#ifdef SS_DG_DISK_QUEUE_AUTO
            so.dg_disk_queue = o.disk_queue == kDiskQueueAuto ? SS_DG_DISK_QUEUE_AUTO : o.disk_queue;
#else
            so.dg_disk_queue = o.disk_queue == kDiskQueueAuto ? 4U : o.disk_queue;
#endif
#endif
        }
        so.dg_inclusive_blocks = subsets ? 0U : o.inclusive_units;
#endif
        if (o.ce_pacing) {
            const auto p = rtx::ce_pacing(static_cast<std::uint32_t>(s.gate_expert_bytes()),
                                          static_cast<std::uint32_t>(s.down_expert_bytes()),
                                          native != nullptr);
            so.dg_wb_layer_bytes = p.layer_bytes;
            so.dg_wb_max_outstanding = p.outstanding_threshold;
        }
        so.budget = o.ledger;
        if (!native) (void)weight::source_mtime_ns(*o.source);
        if (o.fixed.size() > o.slots - o.spare_slots) throw std::invalid_argument("too many fixed experts");
        protection.assign(o.fixed, E);
        ts_check(ts_open(layout, &b, plan, &so, &c.value), "open");
        protect_fixed();
        for (int i = 0; i < sources; ++i)
            if (ts_source_direct(c, i) != 1) throw std::runtime_error("native shard requires direct I/O: " + std::to_string(i));
        if (!native) (void)weight::source_mtime_ns(*o.source);
        ts_check(ts_dg_get_device_view(c, &v), "device view");
#ifdef SS_DG_SHADOW_PIPELINE
        if (o.shadow_lookahead && (!v.file_misses || !v.tier_of || !v.unit_base))
            throw std::runtime_error("Shadow requires TierStream file-tier counters");
#else
        if (o.shadow_lookahead) throw std::runtime_error("Shadow requires SS_DG_SHADOW_PIPELINE");
#endif
        if (v.struct_size < sizeof(ss_dg_device_view) || !v.absent_err) throw std::runtime_error("ds41 tier site: the library's view has no absent_err (needs rev 3.4)");
        // the routed GEMVs derive the slot stride from the shape: the library's arena must match it exactly
        const std::uint64_t want[3] = {native ? s.expert_bytes() : s.gate_expert_bytes(), s.gate_expert_bytes(), s.down_expert_bytes()};
        if (v.protocol != SS_DG_PROTOCOL || v.n_parts != (native ? 1U : 3U) || v.n_gated != L) throw std::runtime_error("ds41 tier site: unexpected device view");
        for (int p = 0; p < (native ? 1 : 3); ++p)
            if (v.parts[p].stride != want[p] || v.parts[p].bytes != want[p]) throw std::runtime_error("ds41 tier site: part " + std::to_string(p) + " stride != the engine's part bytes");
        for (std::uint32_t l = 0; l < L; ++l)
            if (ts_dg_gated_index(c, static_cast<int>(l)) != static_cast<int>(l)) throw std::runtime_error("ds41 tier site: layer " + std::to_string(l) + " is not gated in order");
        if (!subsets && o.max_rows > 1U && deferred_admit.enabled()) {
            STRIX_CUDA_CHECK(cudaMallocHost(&deferred_ids.value,
                                            std::size_t{L} * o.max_rows * K * sizeof(std::uint32_t)));
        }
#if __has_include(<tierstream/dg_matrix.h>)
        if (so.dg_landing_blocks && !s.is_rot_lut() && !o.native_mxfp4_fast && !o.hits_first &&
            !physical.size() && !subsets) {
            const auto code = uint64_t(s.hidden)*s.inter/2;
            const auto bytes = want[0];
            const tier::MatrixLayout layout = native
                ? tier::MatrixLayout{0, code, 2*code, code, code, code, code/16}
                : tier::MatrixLayout{0, bytes, bytes, bytes, 2*bytes, want[2]};
            if (layout.total() == s.expert_bytes())
                early = Early::open(c.value, layout, K, 256 + sizeof(float)*s.inter);
        }
#endif
        unit_base.resize(L + 1U);
        STRIX_CUDA_CHECK(cudaMemcpy(unit_base.data(), v.unit_base, (L + 1U) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        for (std::uint32_t l = 0; l <= L; ++l)
            if (unit_base[l] != l * E) throw std::runtime_error("ds41 tier site: unit_base");
        if (subsets) refresh_subset_tables();

        ev_fork.resize(L);
        ev_join.resize(L);
        for (std::uint32_t l = 0; l < L; ++l) {
            STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork[l].value, cudaEventDisableTiming));
            STRIX_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join[l].value, cudaEventDisableTiming));
        }
        d_pred.resize(std::size_t{L} * kMaxPred);
        d_pred.zero();
        d_scores.resize(std::size_t{o.max_rows} * s.experts);
        d_pred_w.resize(kMaxPred);
        ts_check(ts_stats_dg(c, &before), "stats");
    }
    void abort() noexcept {
        if (resident() || subsets) { if (in_token) (void)cudaStreamSynchronize(step); in_token = false; return; }
        if (!c.value) return;
        // The close path publishes host_abort, joins readers and drains DMA.
        // It must see a device completion stamp to reclaim the arena. Fence
        // partial submissions too, without calling host end on missing exports.
        if (in_token && !fenced) {
            (void)cudaStreamSynchronize(side.get());
            (void)ts_dg_enqueue_end(c, step);
        }
        c.reset();
        (void)cudaDeviceSynchronize();
        in_token = false;
    }
    ~Impl() {
        if (lookahead.valid()) lookahead.wait();
        if (pending_layer >= 0) (void)cudaEventSynchronize(prompt_done);
        if (in_token) abort();
    }
};

TierSite::TierSite(const ts_desc* desc, const MoeShape& shape, const TierSiteOptions& options)
    : impl_(std::make_unique<Impl>(nullptr, shape, options, desc)) {}
TierSite::TierSite(const GgufExpertReader& reader, const TierSiteOptions& options) : impl_(std::make_unique<Impl>(&reader, reader.shape(), options)) {}
TierSite::TierSite(const MoeShape& shape, const TierSiteOptions& options) : impl_(std::make_unique<Impl>(nullptr, shape, options)) {}

TierSite::~TierSite() = default;

TierPackPlan::TierPackPlan(const weight::hybrid_rot_lut::Overlay& overlay, MoeShape shape, unsigned layers) {
    const auto layout = hybrid_rot_lut::plan_routed(overlay.sites(), layers, shape.experts, shape.hidden, shape.inter);
    if (!layers || layout.replaced != layers || !layout.declines.empty() ||
        overlay.routed_bound() != std::size_t{layers} * shape.experts * 3)
        throw std::invalid_argument("tiered pack requires complete routed banks");
    for (unsigned l = 0; l < layers; ++l) {
        const auto w = layout.layer_widths(l);
        if (w.gate_up == 275 && w.down == 325) shape.format = RoutedFormat::rot_lut275_325;
        else if (w.uniform() && w.down == 325) shape.format = RoutedFormat::rot_lut325;
        else if (w.uniform() && w.down == 275) shape.format = RoutedFormat::rot_lut275;
        else throw std::invalid_argument("unsupported tiered pack widths");
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& g) { return g.format == shape.format; });
        if (it == groups.end()) {
            groups.push_back({shape.format, shape.expert_bytes(), {}});
            bank_bytes += shape.expert_bytes();
            it = groups.end() - 1;
        }
        it->layers.push_back(l);
        mean_bytes += shape.expert_bytes();
    }
    mean_bytes = (mean_bytes + layers - 1) / layers;
}

TierSite::TierSite(const MoeShape& shape, const TierSiteOptions& opt, const TierPackPlan& plan)
    : impl_(std::make_unique<Impl>(shape, opt)) {
    auto& m = *impl_;
    if (!opt.routed_overlay || !opt.routed_overlay->on() || plan.groups.empty() || opt.slots <= opt.spare_slots)
        throw std::invalid_argument("invalid tiered pack or slot budget");
    ::strix::cuda::core::l2::reserve_persisting_l2();
    const auto& overlay = *opt.routed_overlay;
    const auto& pack = overlay.admitted_pack();
    const unsigned E = shape.experts;
    const auto layout = hybrid_rot_lut::plan_routed(overlay.sites(), m.L, E, shape.hidden, shape.inter);
    m.identity = "ds41-cuda-tiered-pair-a8g64-v1:" + overlay.content_hex();
    m.location.resize(m.L, {UINT32_MAX, 0U});
    unsigned start = 0;
    for (const auto& group : plan.groups) {
        auto child = opt;
        child.layers = static_cast<unsigned>(group.layers.size());
        child.routed_format = group.format;
        child.model = overlay.request().pack;
        child.source = pack.source();
        child.seed.clear();
        child.seed_heat.clear(); // grouped packs have no flat residency export
        child.fixed.clear();
        child.rot_lut_layer_offsets.clear();
        child.source_strides.clear();
        const auto share = [&](unsigned n) {
            const auto part = [&](unsigned l) { return static_cast<unsigned>(std::uint64_t{n} * l / m.L); };
            return part(start + child.layers) - part(start);
        };
        child.spare_slots = share(opt.spare_slots);
        child.spare_target = std::min(child.spare_slots, share(opt.spare_target));
        child.slots = share(opt.slots - opt.spare_slots) + child.spare_slots;
        child.host_spares = share(opt.host_spares);
        child.inclusive_units = share(opt.inclusive_units);
        if (opt.pinned_units != UINT32_MAX) child.pinned_units = share(opt.pinned_units);
        child.physical_ids.resize(std::size_t{child.layers} * E);
        auto local = shape;
        local.format = group.format;
        for (unsigned i = 0; i < child.layers; ++i) {
            const unsigned l = group.layers[i];
            m.location.at(l) = {static_cast<unsigned>(m.groups.size()), i};
            auto& base = child.rot_lut_layer_offsets.emplace_back();
            auto& stride = child.source_strides.emplace_back();
            // The file may interleave w1,w2,w3 and sort names lexicographically.
            // Every part must use the same physical permutation and an affine stride.
            for (unsigned p = 0; p < 3; ++p) {
                std::vector<std::pair<std::uint64_t, unsigned>> offsets;
                for (unsigned e = 0; e < E; ++e) {
                    const auto* entry = pack.entry(layout.layers.at(l).at(e * 3 + p)->tensor);
                    if (!entry || entry->bytes != (p == 2 ? local.down_expert_bytes() : local.gate_expert_bytes()))
                        throw std::invalid_argument("invalid pack matrix extent");
                    offsets.emplace_back(entry->offset, e);
                }
                std::sort(offsets.begin(), offsets.end());
                base[p] = offsets.front().first;
                stride[p] = E > 1 ? offsets[1].first - base[p] : group.unit_bytes;
                for (unsigned j = 0; j < E; ++j) {
                    auto& id = child.physical_ids[i * E + offsets[j].second];
                    if (offsets[j].first != base[p] + j * stride[p] || (p && id != j))
                        throw std::invalid_argument("non-affine expert layout in routed pack");
                    id = j;
                }
            }
        }
        for (auto key : opt.fixed) {
            const auto [g, i] = m.location.at(key / E);
            if (g == m.groups.size())
                child.fixed.push_back(i * E + child.physical_ids[i * E + key % E]);
        }
        for (auto key : opt.seed) {
            if (key >= m.L * E) continue;
            const auto [g, i] = m.location[key / E];
            if (g == m.groups.size())
                child.seed.push_back(i * E + child.physical_ids[i * E + key % E]);
        }
        start += child.layers;
        m.groups.push_back(std::make_unique<TierSite>(local, child));
        m.residents += m.groups.back()->device_experts();
    }
    if (opt.prompt_rows > 256 && envcfg::flag("STRIX_CUDA_ROTLUT_PREFETCH", true, EnvFlagMatch::exact)) {
        for (auto& site : m.groups) site->impl_->prompt_layers.resize(site->impl_->L);
        for (unsigned l = 1; l < m.L; ++l) {
            const auto [a, i] = m.location[l - 1];
            const auto [b, j] = m.location[l];
            auto& prev = m.groups.at(a)->impl_->prompt_layers.at(i);
            prev.next = m.groups.at(b)->impl_.get();
            prev.index = j;
        }
    }
}

std::span<float> TierSite::prompt_stream() {
    auto& m = *impl_;
    // Protocol 1 retires both demand banks at end_token. Between tokens
    // make_resident can only write the persistent slots, never these banks.
    // The guard follows both banks and must remain untouched.
    const auto& part = m.v.parts[0];
    const auto banks = bank_slots(m.o.max_rows, m.K) - 1U;
    if (m.in_token || !m.native_act.size() || m.v.protocol != 1 || m.v.n_parts != 1 ||
        m.v.guard_slot != m.o.slots + banks || m.v.slots != m.v.guard_slot + 1U ||
        part.stride != m.s.expert_bytes())
        throw std::logic_error("native prompt requires idle contiguous demand banks");
    auto* base = static_cast<std::uint8_t*>(part.base) + m.o.slots * part.stride;
    return {reinterpret_cast<float*>(base), banks * part.stride / sizeof(float)};
}

void TierSite::enqueue(std::uint32_t l, std::uint32_t rows, std::span<std::uint8_t> workspace, const A8Rows& x, const std::uint32_t* ids, const float* weights, float* shared, float* raw, float* y,
                       const std::function<void(cudaStream_t)>& shared_expert,
                       const std::function<void(std::uint32_t, std::uint32_t, float*, std::uint32_t*, float*, cudaStream_t)>& route_other, cudaStream_t st,
                       cudaEvent_t shared_join, const float* hc_residual, const float* hc_mixes, float* hc_out, float* hc_pre_carry,
                       const float* x_f32, bool prompt, std::uint32_t prompt_position,
                       ::strix::tier::ShadowInputs shadow) {
    auto& m = *impl_;
    if (m.external) {  // the caller's resident bank: the whole site (routes, experts, shared expert, combine) is its own
        if (rows == 0 || rows > std::max(m.o.max_rows, m.o.prompt_rows) || l >= m.L) throw std::invalid_argument("ds41 tier site: rows / layer");
        CudaMoeSite site;
        site.prompt_position = prompt_position;
        site.layer = l;
        site.rows = rows;
        site.stream = st;
        site.x = x;
        site.ids = ids;
        site.weights = weights;
        site.shared = shared;
        site.workspace = workspace;
        site.raw = raw;
        site.y = y;
        site.shared_expert = shared_expert;
        site.shared_join = shared_join;
        site.hc_residual = hc_residual;
        site.hc_mixes = hc_mixes;
        site.hc_out = hc_out;
        site.hc_pre_carry = hc_pre_carry;
        site.x_f32 = x_f32;
        site.route_other = route_other;
        m.o.external_site(site);
        return;
    }
    const auto capacity = prompt ? m.o.prompt_rows : m.o.max_rows;
    if (prompt && (m.in_token || capacity > (m.native_act.size() ? kMaxNativeSpanRows : kMaxTierPromptRows) || (m.groups.empty() && !m.physical.size() && !m.native_act.size())))
        throw std::invalid_argument("invalid tiered pack prompt");
    if (rows == 0 || rows > capacity || l >= m.L) throw std::invalid_argument("ds41 tier site: rows / layer");
    if (!m.groups.empty()) {
        const auto [group, index] = m.location[l];
        // A prediction belongs to the next model layer only if it is also
        // the next local layer of this service. Translate its ids on the fork.
        std::remove_cvref_t<decltype(route_other)> next;
        if (route_other && l + 1U < m.L && m.location[l + 1U].first == group) {
            next = [&](unsigned, unsigned k, float* scores, unsigned* pred, float* w, cudaStream_t side) {
                route_other(l + 1U, k, scores, pred, w, side);
                const auto* map = m.groups[group]->impl_->physical.get() + (index + 1U) * m.s.experts;
                ::strix::cuda::core::gather_indices<<<1, 64, 0, side>>>(map, pred, pred, rows * k, m.s.experts);
                STRIX_CUDA_CHECK(cudaGetLastError());
            };
        }
        m.groups[group]->enqueue(index, rows, workspace, x, ids, weights, shared, raw, y, shared_expert, next, st,
                                 shared_join, hc_residual, hc_mixes, hc_out, hc_pre_carry, x_f32, prompt, prompt_position);
        return;
    }
    const auto& s = m.s;
    auto scratch_shape = s;
    // The pair workspace is separately owned by the site.
    if (m.physical.size()) scratch_shape.format = RoutedFormat::gguf_iq2_q2k;
    if (workspace.size() < moe_layer_workspace_bytes(capacity, scratch_shape)) throw std::invalid_argument("tier site MoE scratch");
    const MoeLayerScratch scratch = moe_layer_workspace_views(workspace.data(), capacity, scratch_shape);
    if (prompt) m.prompt_stats_pending = true;
    bool probe_join = false;
    bool fork = !m.subsets && !prompt && !m.pairs && m.predict && l + 1U < m.L && route_other;
    const auto native_view = [&] {
        const auto& r = scratch.routes;
        return ::strix::cuda::core::Mxfp4Routes{static_cast<const std::uint8_t*>(m.v.parts[0].base),
            r.experts, r.begins, r.rows, r.slots, r.counts, x_f32, m.native_act.get(), raw,
            s.hidden, s.inter, std::min(rows*m.K, s.experts), s.limit};
    };
    if (m.subsets || (prompt && m.native_act.size())) {
        enqueue_moe_routes({ids, rows, m.K, s.experts, m.o.split, 0, 0, 0, scratch.routes_scratch, scratch.routes}, st);
        if (m.subsets) m.native_subsets(l, native_view(), st, shared_expert, shared_join);
        else {
            const bool probe = m.o.prompt_probe && m.prompt_routes.value && rows >= prompt_probe_rows && l+1 < m.L && route_other;
            if (probe) {
                // Order probe copies on the route stream and reuse the GPU scratch.
                // native_prompt fences them together with the actual route matrix.
                for (unsigned d = 1; d <= Impl::probe_depth && l + d < m.L; ++d) {
                    route_other(l+d, m.K, m.probe_scores.get(), m.probe_ids.get(), m.probe_weights.get(), st);
                    auto* dst = m.prompt_routes.value + (std::size_t{rows} + (d-1) * prompt_probe_rows) * m.K;
                    STRIX_CUDA_CHECK(cudaMemcpyAsync(dst, m.probe_ids.get(), prompt_probe_rows * m.K * sizeof(unsigned),
                                                     cudaMemcpyDeviceToHost, st));
                }
            }
            m.native_prompt(l, rows, ids, native_view(), st, probe, shared_expert, shared_join);
        }
    } else if (m.pairs) {
        if (shared_expert && !shared_join) shared_expert(st);
        MoeRoutesView routes;
        routes.ids = ids;
        routes.rows = rows;
        routes.top_k = m.K;
        routes.experts = s.experts;
        routes.split = m.o.split;
        routes.out = scratch.routes;
        enqueue_moe_routes(routes, st);
        m.pairs->enqueue(l, x_f32, rows, ids, raw, s.limit, st);
    } else {
        const int g = static_cast<int>(l);
        // TierStream publishes this count as n_pred_promised before the export flag.
        // The side producer and main export must capture the same count.
        const bool filter = m.device_hints && rows > 1;
        const auto* file_misses = ::strix::tier::ShadowProbePolicy::counters(m.v);
        const bool probe = fork && file_misses && m.o.disk_prefetch && m.o.hits_first && shadow.ring &&
                           shadow.hidden >= 512 && shadow.capacity >= 128 && shadow.experts >= m.predict &&
                           (shadow.hidden + shadow.experts) <= 8192 && (shared_join || shared_expert);
        if (m.o.shadow_lookahead && !probe) fork = false;
        const int n_pred = fork ? static_cast<int>(rows * m.predict) : 0;
        if (fork && !probe) {  // layer l+1's router on this layer's input, in parallel with the export / shared expert / routed experts
            std::uint32_t* pred = m.d_pred.get() + std::size_t{l + 1U} * kMaxPred;
            STRIX_CUDA_CHECK(cudaEventRecord(m.ev_fork[l], st));
            STRIX_CUDA_CHECK(cudaStreamWaitEvent(m.side.get(), m.ev_fork[l], 0));
            route_other(l + 1U, m.predict, m.d_scores.get(), pred, m.d_pred_w.get(), m.side.get());
            const auto filter_votes = [&](unsigned width) {
                if (!filter) return;
                ::strix::cuda::core::filter_route_votes<<<1, kMaxPred, 0, m.side.get()>>>(pred, rows * width, width);
                STRIX_CUDA_CHECK(cudaGetLastError());
            };
            filter_votes(m.predict);
            ts_check(ts_dg_enqueue_predict(m.c, g, reinterpret_cast<const std::int32_t*>(pred), n_pred, m.side.get()), "enqueue predict");
            if (m.device_hints && l + 2U < m.L) {
                // Reuse side scratch only after the promised L+1 export.
                // Bound speculative file traffic to the strongest two
                // predictions per row before voting.
                const unsigned width = std::min(2U, m.predict);
                route_other(l + 2U, width, m.d_scores.get(), pred, m.d_pred_w.get(), m.side.get());
                filter_votes(width);
                ::strix::cuda::core::publish_routes<<<1, kMaxPred, 0, m.side.get()>>>(
                    m.device_hints + l + 2U, pred, rows * width);
                STRIX_CUDA_CHECK(cudaGetLastError());
            }
            STRIX_CUDA_CHECK(cudaEventRecord(m.ev_join[l], m.side.get()));
        }
        const unsigned* permutation = m.physical.size() ? m.physical.get() + l * s.experts : nullptr;
        if (!prompt && permutation) {
            ::strix::cuda::core::gather_indices<<<1, 64, 0, st>>>(permutation, ids, m.exported.get(), rows * m.K, s.experts);
            STRIX_CUDA_CHECK(cudaGetLastError());
        }
        // Outside a token the demand ring's 64-ID ceiling does not apply.
        // Hold the physical union once. Route and combine still use logical IDs.
        struct PromptHold {
            Impl& site;
            cudaStream_t stream;
            int layer = -1;
            ~PromptHold() {
                if (layer >= 0) {
                    (void)cudaStreamSynchronize(stream);
                    (void)site.protection.apply(ts_dg_keep, site.c.value, layer, nullptr, 0);
                }
            }
        } hold{m, st};
#if __has_include(<tierstream/dg_matrix.h>)
        tier::EarlyRow<tier::CudaEarlySlot> early;
        if (m.early && !prompt && !permutation && rows == 1) {
            const auto native = native_view();
            early.begin(*m.early, g, st, ids, m.K, [native, s, x](auto& slot) {
                unsigned* one = slot.single_route();
                const auto* base = static_cast<const uint8_t*>(slot.weights);
                if (native.act) {
                    auto v = native;
                    v.arena = base;
                    v.act = reinterpret_cast<float*>(slot.payload());
                    v.experts = v.begins = v.rows = v.slots = one;
                    v.counts = one + 1;
                    v.groups = 1;
                    STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_stage(v, slot.stream, false, true));
                } else {
                    RoutedGateUpView v{};
                    v.shape = s;
                    v.weights.gate = base;
                    v.weights.up = base + s.gate_expert_bytes();
                    v.routes = {one, one, one, one, nullptr, nullptr, one + 1};
                    v.max_union = v.max_rows = 1;
                    v.x = x;
                    v.act = {reinterpret_cast<int8_t*>(slot.payload()),
                             reinterpret_cast<float*>(slot.payload() + s.inter),
                             reinterpret_cast<int32_t*>(slot.payload() + s.inter + s.inter/8), 1, s.inter, s.inter};
                    enqueue_routed_gate_up(v, slot.stream);
                }
            });
        }
#endif
        auto* history = prompt && rows > 256 && !m.prompt_layers.empty() ? &m.prompt_layers[l] : nullptr;
        if (prompt) {
            if (m.pending_layer >= 0) STRIX_CUDA_CHECK(cudaStreamWaitEvent(st, m.prompt_done, 0));
            ::strix::cuda::core::gather_index_set<<<1, 256, 0, st>>>(permutation, ids, m.exported.get(),
                                                                    rows * m.K, s.experts);
            STRIX_CUDA_CHECK(cudaGetLastError());
            STRIX_CUDA_CHECK(cudaMemcpyAsync(m.prompt_bits.value, m.exported.get(), (s.experts / 32 + 1) * sizeof(unsigned),
                                             cudaMemcpyDeviceToHost, st));
            STRIX_CUDA_CHECK(cudaEventRecord(m.ev_fork[l], st));
            // Neither producer reads slots. Queue both before the CPU needs
            // the actual union for TierStream's host-only admission API.
            if (shared_expert && !shared_join) shared_expert(st);
            enqueue_rot_lut_stage_input(s, x_f32, rows, m.rot_lut_ws, st);
            STRIX_CUDA_CHECK(cudaEventSynchronize(m.ev_fork[l]));
            m.release_prompt(true);
            const auto present = [&](unsigned id) { return m.prompt_bits.value[id / 32] & (1U << (id % 32)); };
            if (present(s.experts)) throw std::invalid_argument("invalid prompt expert");
            std::vector<std::int32_t> demand;
            demand.reserve(s.experts);
            for (unsigned id = 0; id < s.experts; ++id)
                if (present(id)) demand.push_back(static_cast<std::int32_t>(id));
            ts_check(m.protection.apply(ts_dg_make_resident, m.c.value, g, demand.data(), static_cast<int>(demand.size())), "hold routed prompt");
            hold.layer = g;
            if (history) history->window(prompt_position, rows) = {prompt_position, rows, std::move(demand)};
        } else {
            if (m.heat.get()) {
                ::strix::tier::record_heat<<<(rows * m.K + 127) / 128, 128, 0, st>>>(
                    permutation ? m.exported.get() : ids, rows * m.K, s.experts, m.heat.get() + l * s.experts);
                STRIX_CUDA_CHECK(cudaGetLastError());
            }
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
            if (m.device_shadow && rows > 0U && rows <= ::strix::spec::MarginalMissCutter::max_rows) {
                ::strix::cuda::core::marginal_miss_shadow<<<1, 32, 0, st>>>(
                    permutation ? m.exported.get() : ids, rows, m.K, s.experts, ReadySlot{m.v, l}, m.device_shadow);
                STRIX_CUDA_CHECK(cudaGetLastError());
            }
#endif
            ts_check(ts_dg_enqueue_export(m.c, g, reinterpret_cast<const std::int32_t*>(permutation ? m.exported.get() : ids),
                                          static_cast<int>(rows * m.K), n_pred, st), "enqueue export");
            if (m.deferred_ids.value && rows > 1U) {
                const std::uint32_t rec_rows = std::min(rows, m.o.max_rows);
                STRIX_CUDA_CHECK(cudaMemcpyAsync(
                    m.deferred_ids.value + std::size_t{l} * m.o.max_rows * m.K,
                    permutation ? m.exported.get() : ids,
                    std::size_t{rec_rows} * m.K * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToHost, st));
            }
        }
        // the shared expert (its own scratch) runs while the service reacts to a miss (or on the engine's side branch)
        if (!prompt && shared_expert && !shared_join) shared_expert(st);
        auto decode = native_view();
        if (!prompt && m.native_fp8.size()) {
            decode.packed_x = m.native_fp8.get();
            decode.input_rows = rows;
            decode.entries = rows * m.K;
            STRIX_CUDA_CHECK(::strix::cuda::core::pack_mxfp4_decode_input(decode, st));
            decode.decode_input_ready = true;
        }
        ExpertWeights w;
        w.gate = static_cast<const std::uint8_t*>(m.v.parts[0].base);
        if (!m.native_act.size()) {
            w.up = static_cast<const std::uint8_t*>(m.v.parts[1].base);
            w.down = static_cast<const std::uint8_t*>(m.v.parts[2].base);
        }
        ResidentRoutesView rv;
        rv.ids = ids;
        rv.slot_of = m.v.slot_of + m.unit_base[l];
        rv.rows = rows;
        rv.top_k = m.K;
        rv.experts = s.experts;
        rv.split = m.o.split;
        rv.out = scratch.routes;
        rv.abort = m.v.abort;
        rv.guard_slot = static_cast<std::int32_t>(m.v.guard_slot);
        rv.absent_err = m.v.absent_err;
        const std::uint32_t max_union = std::min(rows * m.K, s.experts);
        if (!prompt && s.is_rot_lut()) enqueue_rot_lut_stage_input(s, x_f32, rows, m.rot_lut_ws, st);
        RoutedGateUpView gu;
        gu.shape = s;
        gu.weights = w;
        gu.routes = scratch.routes;
        gu.max_union = max_union;
        gu.max_rows = rows;
        gu.x = x;
        gu.act = scratch.act;
        // v1b gate/up from 2 rows (at 1 row v1 is 2 us faster on the PRO), v3 down always; same bits
        const bool v1b3 = !s.is_rot_lut() && m.o.moe_v1b3 && routed_v3_supported(s, rows);
        RoutedDownView d;
        d.shape = s;
        d.weights = w;
        d.routes = scratch.routes;
        d.max_union = max_union;
        d.max_rows = rows;
        d.act = scratch.act;
        d.raw = raw;
        // Both passes address act and raw by original contribution slot. Only
        // the compact route arrays are reused after down has consumed them.
        const auto routed = [&](cudaStream_t stream) {
            if (m.native_act.size()) {
                STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4(decode, stream, m.o.native_mxfp4_fast));
                return;
            }
            if (s.is_rot_lut()) {
                const auto l2_keep = ::strix::cuda::core::l2::ScopedWindow::persisting(
                    stream, m.rot_lut_ws_buf.get(), m.rot_lut_ws_buf.size());
                enqueue_rot_lut_range(s, w, m.v.slots, scratch.routes, max_union, rows, m.rot_lut_ws, raw, stream, prompt && rows > 256U);
                return;
            }
            if (v1b3) enqueue_routed_gate_up_v1b(gu, stream);
            else enqueue_routed_gate_up(gu, stream);
            if (v1b3) enqueue_routed_down_v3(d, stream);
            else enqueue_routed_down(d, stream);
        };
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
        if (m.o.hits_first) {
            ::strix::cuda::core::enqueue_resident_first(rv, ReadySlot{m.v, l}, m.frozen.get(), st,
                routed, [](cudaError_t status) { STRIX_CUDA_CHECK(status); });
        }
#endif
        if (probe) {
            probe_join = true;
            shadow.frozen = m.frozen.get();
            shadow.ids = ids;
            shadow.weights = weights;
            shadow.raw = raw;
            shadow.top_k = m.K;
            // Gate only after export and resident work. Join before combine,
            // which can overwrite the residual in place.
            auto* pred = m.d_pred.get() + std::size_t{l + 1U} * kMaxPred;
            STRIX_CUDA_CHECK(cudaEventRecord(m.ev_fork[l], st));
            STRIX_CUDA_CHECK(cudaStreamWaitEvent(m.side.get(), m.ev_fork[l], 0));
            if (shared_join) STRIX_CUDA_CHECK(cudaStreamWaitEvent(m.side.get(), shared_join, 0));
            const std::uint8_t* tiers = nullptr;
#ifdef SS_DG_SHADOW_PIPELINE
            if (m.o.shadow_lookahead) tiers = m.v.tier_of;
#endif
            ::strix::cuda::core::shadow_probe<<<rows, 256, (shadow.hidden + shadow.experts) * sizeof(float), m.side.get()>>>(
                shadow, file_misses + g, m.predict, pred, ShadowScore{}, tiers, m.v.unit_base + g + 1);
            STRIX_CUDA_CHECK(cudaGetLastError());
            ts_check(ts_dg_enqueue_predict(m.c, g, reinterpret_cast<const std::int32_t*>(pred), n_pred, m.side.get()),
                     "enqueue shadow prediction");
            STRIX_CUDA_CHECK(cudaEventRecord(m.ev_join[l], m.side.get()));
        }
        if (!prompt) ts_check(ts_dg_enqueue_wait(m.c, g, st), "enqueue wait");
        if (permutation) {
            ::strix::cuda::core::gather_indices<<<1, 256, 0, st>>>(rv.slot_of, permutation, m.logical_slots.get(), s.experts, s.experts);
            STRIX_CUDA_CHECK(cudaGetLastError());
            rv.slot_of = m.logical_slots.get();
        }
        // All remaining ids must now be present. Preserve the guard slot and
        // absent_err protocol and the full row order, including early results.
#ifdef STRIX_HAVE_TIERSTREAM_SLOT_READY
        if (m.o.hits_first) {
            const ::strix::cuda::core::RemainingRoutes<ResidentRoutesView> remaining{rv, m.frozen.get()};
            STRIX_CUDA_CHECK(::strix::cuda::core::launch_resident_routes(remaining, false, st));
        } else
#endif
        {
            enqueue_resident_routes(rv, st);
        }
        auto* next = history ? history->next : nullptr;
        // L+1 has not seen this window yet. Predict from its preceding full window.
        const auto* prediction = next && prompt_position >= rows
            ? &next->prompt_layers[history->index].window(prompt_position - rows, rows) : nullptr;
        if (!prediction || prediction->position != prompt_position - rows || prediction->rows != rows) next = nullptr;
        // Freeze the logical slot map before TierStream may republish any
        // non-held entries in this arena. The walks only use the snapshot.
        // A whole-layer hold protects every entry against republication.
        const bool wait_snapshot = next == &m && history->window(prompt_position, rows).demand.size() != s.experts;
        if (wait_snapshot) STRIX_CUDA_CHECK(cudaEventRecord(m.ev_join[l], st));
#if __has_include(<tierstream/dg_matrix.h>)
        const bool projected = early.project(gu.routes.counts, gu.routes.slots,
            [&](unsigned j, unsigned output, auto* slot) {
                if (m.native_act.size()) {
                    auto v = decode;
                    v.first = j;
                    v.groups = 1;
                    if (!slot) {
                        STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4(v, st, false));
                        return;
                    }
                    STRIX_CUDA_CHECK(cudaMemcpyAsync(v.act + size_t(output)*s.inter, slot->payload(),
                                                     s.inter*sizeof(float), cudaMemcpyDeviceToDevice, st));
                    // Resolve the physical arena slot on device via v.experts[j] without draining `st`.
                    STRIX_CUDA_CHECK(::strix::cuda::core::enqueue_mxfp4_stage(v, st, false, false, false));
                } else if (slot) {
                    early.publish_a8(*slot, output, s.inter, gu.act.codes, gu.act.deltas, gu.act.sums);
                } else {
                    auto v = gu;
                    v.max_union = 1;
                    v.routes.experts += j;
                    v.routes.begins += j;
                    enqueue_routed_gate_up(v, st);
                }
            });
        if (projected) {
            if (!m.native_act.size()) enqueue_routed_down(d, st);
        } else
#endif
        routed(st);
        if (next) {
            if (wait_snapshot) STRIX_CUDA_CHECK(cudaEventSynchronize(m.ev_join[l]));
            // make_resident drains only the cache transfer streams. L stays
            // held on the compute stream while L+1 uses other budgeted slots.
            // Release the speculative keep immediately: residency survives it.
            const int layer = static_cast<int>(history->index);
            const auto& ids_next = prediction->demand;
            if (next != &m) next->release_prompt();
            const auto status = next->protection.apply(ts_dg_make_resident, next->c.value, layer, ids_next.data(), static_cast<int>(ids_next.size()));
            if (status == TS_OK) {
                ts_check(next->protection.apply(ts_dg_keep, next->c.value, layer, nullptr, 0), "release prompt lookahead");
                ++m.prompt_prefetches;
            } else if (status == TS_E_CAPACITY) {
                ++m.prompt_prefetch_declines;
            } else ts_check(status, "prefetch routed prompt");
        }
        if (prompt) {
            STRIX_CUDA_CHECK(cudaEventRecord(m.prompt_done, st));
            m.pending_layer = g;
            hold.layer = -1;
        }
    }
    MoeCombineView c;
    c.raw = raw;
    c.shared = shared;
    c.weights = weights;
    c.order = scratch.routes.order;
    c.low_counts = scratch.routes.low_counts;
    c.rows = rows;
    c.top_k = m.K;
    c.hidden = s.hidden;
    c.out = y;
    c.hc_residual = hc_residual;
    c.hc_mixes = hc_mixes;
    c.hc_out = hc_out;
    c.hc_pre_carry = hc_pre_carry;
    if (probe_join) STRIX_CUDA_CHECK(cudaStreamWaitEvent(st, m.ev_join[l], 0));
    if (shared_join) STRIX_CUDA_CHECK(cudaStreamWaitEvent(st, shared_join, 0));  // the shared expert's side branch
    enqueue_moe_combine(c, st);
    if (fork && !probe_join) STRIX_CUDA_CHECK(cudaStreamWaitEvent(st, m.ev_join[l], 0));
}

std::string TierSite::routed_identity() const { return impl_->identity; }

void TierSite::set_predict(std::uint32_t k) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_predict(k);
        return;
    }
    if (impl_->resident() || impl_->subsets) return;
    if (impl_->o.max_rows * k > kMaxPred || k > impl_->o.max_predict) throw std::invalid_argument("ds41 tier site: predict");
    impl_->predict = k;
}

void TierSite::set_winpf(const TierWinpf& w) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_winpf(w);
        return;
    }
    if (impl_->resident() || impl_->subsets) return;
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: set_winpf inside a token");
    ss_dg_winpf_params p;
    ts_dg_winpf_defaults(&p);
    p.enable = w.enable ? 1U : 0U;
    p.top_k = m.K;  // an export holds rows x top_k ids, the prediction rows x predict (row-major)
    p.l1_min_votes = static_cast<float>(w.l1_min_votes);
    p.l1_cap = w.l1_cap;
    p.l1_pmin = w.l1_pmin;
    p.prior_layers = w.prior_layers;
    p.prior_cap = w.prior_cap;
    p.prior_pmin = w.prior_pmin;
    p.revert_unused = w.revert_unused ? 1U : 0U;
    ts_check(ts_dg_winpf_set(m.c, &p), "winpf");
    m.winpf = w.enable;
}

void TierSite::hint_window(const std::uint32_t* tokens, std::uint32_t rows) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->hint_window(tokens, rows);
        return;
    }
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: hint_window inside a token");
    if (!m.winpf || rows == 0) return;
    std::int32_t sym[SS_DG_MAX_IDS];
    rows = std::min<std::uint32_t>(rows, SS_DG_MAX_IDS);
    for (std::uint32_t r = 0; r < rows; ++r) sym[r] = static_cast<std::int32_t>(tokens[r]);
    ts_check(ts_dg_window_hint(m.c, sym, nullptr, rows), "window hint");
}

bool TierSite::winpf() const noexcept { return impl_->groups.empty() ? impl_->winpf : impl_->groups.front()->winpf(); }

void TierSite::set_pressure(std::uint32_t free_per_token, std::uint32_t evict_recent) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_pressure(free_per_token, evict_recent);
        return;
    }
    if (impl_->resident()) return;
    ts_check(ss_test_dg_pressure(impl_->c, free_per_token, evict_recent), "pressure");
}

void TierSite::set_budgets(std::uint32_t spare_target, std::uint32_t prefetch_per_layer, std::uint32_t prefetch_per_token) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_budgets(std::min(spare_target, group->impl_->o.spare_slots), prefetch_per_layer, prefetch_per_token);
        return;
    }
    if (impl_->resident()) return;
    impl_->release_prompt();
    if (!impl_->protected_ids.empty()) impl_->release_warm();
    impl_->o.spare_target = spare_target;
    impl_->o.prefetch_per_layer = prefetch_per_layer;
    impl_->o.prefetch_per_token = prefetch_per_token;
    ts_check(ts_dg_set_budgets(impl_->c, spare_target, prefetch_per_layer, prefetch_per_token), "budgets");
}

::strix::spec::MarginalMissCutter::Shadow* TierSite::marginal_shadow() noexcept {
    return impl_->shadow.value;
}

void TierSite::set_spec_pass(std::uint32_t spec_rows) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_spec_pass(spec_rows);
        return;
    }
    auto& m = *impl_;
    if (!m.deferred_admit.enabled()) return;
    m.spec_pass_rows = spec_rows > 1U ? std::min(spec_rows, m.o.max_rows) : 0U;
}

void TierSite::commit_spec_pass(std::uint32_t accepted_rows, const std::uint8_t* accepted_mask) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->commit_spec_pass(accepted_rows, accepted_mask);
        return;
    }
    auto& m = *impl_;
    if (!m.deferred_admit.active() || !m.deferred_ids.value || m.resident() || m.subsets) return;
    const std::uint32_t pass_rows = m.active_spec_rows;
    m.active_spec_rows = 0U;
    bool had_misses = true;
    if constexpr (requires(ts_ctx* ctx, ts_dg_admit_stats* out) { ts_dg_get_admit_stats(ctx, out); }) {
        ts_dg_admit_stats after{};
        if (ts_dg_get_admit_stats(m.c, &after) == TS_OK && after.deferred == m.deferred_before)
            had_misses = false;
    }
    if (!had_misses) {
        m.deferred_admit.discard(m.c.value);
        return;
    }
    m.deferred_payload.clear();
    const std::uint32_t limit = accepted_mask ? pass_rows : std::min(accepted_rows, pass_rows);
    for (std::uint32_t l = 0; l < m.L; ++l) {
        const std::uint32_t* layer_ids = m.deferred_ids.value + std::size_t{l} * m.o.max_rows * m.K;
        const std::size_t layer_start = m.deferred_payload.size();
        for (std::uint32_t r = 0; r < limit; ++r) {
            if (accepted_mask && !accepted_mask[r]) continue;
            const std::uint32_t* row_ids = layer_ids + std::size_t{r} * m.K;
            for (std::uint32_t k = 0; k < m.K; ++k) {
                const std::uint32_t u = row_ids[k];
                if (u < m.s.experts)
                    m.deferred_payload.push_back(ss_dg_unit{static_cast<std::int32_t>(l), static_cast<std::int32_t>(u)});
            }
        }
        auto begin_it = m.deferred_payload.begin() + static_cast<std::ptrdiff_t>(layer_start);
        std::sort(begin_it, m.deferred_payload.end(), [](const ss_dg_unit& a, const ss_dg_unit& b) {
            return a.unit < b.unit;
        });
        m.deferred_payload.erase(
            std::unique(begin_it, m.deferred_payload.end(), [](const ss_dg_unit& a, const ss_dg_unit& b) {
                return a.unit == b.unit;
            }),
            m.deferred_payload.end());
    }
    if constexpr (requires(ts_ctx* ctx, const ts_dg_unit* u, unsigned n) { ts_dg_commit_admit(ctx, u, n); }) {
        const auto rc = ts_dg_commit_admit(m.c.value,
                                           m.deferred_payload.empty() ? nullptr : m.deferred_payload.data(),
                                           static_cast<unsigned>(m.deferred_payload.size()));
        m.deferred_admit.finish_pass();
        if (rc == SS_E_CAPACITY) {
            std::cerr << "[ds41 tier site] commit deferred admit skipped (capacity): " << ts_last_error() << "\n";
            return;
        }
        ts_check(rc, "commit deferred admit");
        return;
    }
    m.deferred_admit.finish_pass();
}

void TierSite::begin_token(cudaStream_t stream) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->begin_token(stream);
        return;
    }
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: token already open");
    if (!m.resident() && (!m.c.value || !stream)) throw std::logic_error("ds41 tier site: invalid stream or aborted context");
    m.release_prompt();
    m.release_warm();
    if (m.prompt_stats_pending && !m.resident()) {
#ifdef SS_DG_SHADOW_PIPELINE
        // The prompt hints have expired. In-token pruning belongs to the service.
        if (m.o.shadow_lookahead && m.predict)
            for (unsigned g = 0; g < m.L; ++g)
                ts_check(ts_dg_prune_landings(m.c, g, nullptr, 0), "retire prompt landings");
#endif
        ts_check(ts_stats_dg(m.c, &m.before), "post-prompt stats");
        m.prompt_stats_pending = false;
    }
    if (m.device_shadow) *m.shadow.value = Impl::Shadow{m.shadow.value->prices};
    if (m.device_hints) {
        m.next_hint = 2;
        for (unsigned g = 2; g < m.L; ++g) m.hints.value[g].count = 0;
    }
    if (m.subsets) {
        m.last = {};
        m.subset_layers.assign(m.L, {});
        if (m.subset_zero_sync && m.subset_mailboxes.value) {
            for (unsigned l = 0; l < m.L; ++l) {
                if (!m.subset_layer_has_disk[l]) {
                    auto& box = m.subset_mailboxes.value[l];
                    box.seq = 0U;
                    box.error = 0U;
                    box.count = 0U;
                    box.vram_misses = 0U;
                }
            }
        }
    }
    if (!m.resident() && !m.subsets) {
        if (m.deferred_ids.value) {
            if (m.deferred_admit.active()) m.deferred_admit.discard(m.c.value);
            m.active_spec_rows = 0U;
            const std::uint32_t pass_rows = m.spec_pass_rows;
            m.spec_pass_rows = 0U;
            if (m.deferred_admit.begin_pass(m.c.value, pass_rows)) {
                m.active_spec_rows = pass_rows;
                m.deferred_before = 0U;
                if constexpr (requires(ts_ctx* ctx, ts_dg_admit_stats* out) { ts_dg_get_admit_stats(ctx, out); }) {
                    ts_dg_admit_stats st{};
                    if (ts_dg_get_admit_stats(m.c, &st) == TS_OK) m.deferred_before = st.deferred;
                }
            }
        }
        ts_check(ts_begin(m.c, nullptr, 0), "begin");
    }
    m.in_token = true;
    m.step = stream;
    m.fenced = false;
    if (!m.resident() && !m.subsets) ts_check(ts_dg_enqueue_begin(m.c, stream), "enqueue begin");
}

void TierSite::poll_landings() {
#ifdef STRIX_HAVE_TIERSTREAM_LANDING_HINT
    auto& m = *impl_;
    if (!m.device_hints || !m.in_token || !m.predict) return;
    // The side stream publishes in order, including on graph replay.
    while (m.next_hint < m.L) {
        auto& hint = m.hints.value[m.next_hint];
        const auto n = std::atomic_ref<unsigned>(hint.count).load(std::memory_order_acquire);
        if (!n) break;
        unsigned unique = 0;
        for (unsigned i = 0; i < n; ++i) {
            const unsigned id = hint.ids[i];
            if (id < m.s.experts && std::find(hint.ids, hint.ids + unique, id) == hint.ids + unique)
                hint.ids[unique++] = id;
        }
        if (unique) ts_check(ts_dg_landing_hint(m.c, m.next_hint, hint.ids, unique), "rolling landing");
        m.hint_ids += unique;
        ++m.next_hint;
    }
#endif
}

void TierSite::finish_segments(cudaStream_t stream) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->finish_segments(stream);
        return;
    }
    auto& m = *impl_;
    if (!m.in_token || m.fenced || m.step != stream) throw std::logic_error("ds41 tier site: invalid token fence");
    if (!m.resident() && !m.subsets) ts_check(ts_dg_enqueue_end(m.c, stream), "enqueue end");
    m.fenced = true;
}

void TierSite::abort_token() noexcept {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->abort_token();
        return;
    } impl_->abort(); }

void TierSite::end_token(std::uint32_t rows) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->end_token(rows);
        return;
    }
    auto& m = *impl_;
    if (!m.in_token || !m.fenced) throw std::logic_error("ds41 tier site: incomplete token");
    if (m.resident() || m.subsets) {
        if (m.subsets && m.subset_zero_sync && m.subset_mailboxes.value) {
            for (unsigned l = 0; l < m.L; ++l) {
                if (m.subset_layer_has_disk[l]) continue;
                auto& box = m.subset_mailboxes.value[l];
                if (std::atomic_ref<std::uint32_t>(box.seq).load(std::memory_order_acquire) == 0U) continue;
                if (box.error & 1U) { m.in_token = false; throw std::runtime_error("invalid native subset union"); }
                if (box.error & 2U) { m.in_token = false; throw std::runtime_error("invalid native subset id"); }
                m.subset_layers[l].ids = box.count;
                m.subset_layers[l].misses = box.vram_misses;
                m.last.lookups += box.count;
                m.last.misses += box.vram_misses;
                m.last.miss_layers += (box.vram_misses != 0U);
            }
        }
        if (!m.subsets) m.last.lookups = m.L * rows * m.K;
        m.in_token = false;
        return;
    }
#ifdef SS_DG_AUTO_EVICT
    ts_check(ts_dg_end_rows(m.c, rows), "token not accepted");
#else
    (void)rows;
    ts_check(ts_end(m.c), "token not accepted");
#endif
    if (m.s.format != RoutedFormat::native_mxfp4) (void)weight::source_mtime_ns(*m.o.source);
    m.in_token = false;
}

std::vector<TierLayer> TierSite::collect() {
    auto& m = *impl_;
    if (!m.groups.empty()) {
        std::vector<TierLayer> result(m.o.diag ? m.L : 0U);
        m.last = {};
        for (unsigned g = 0; g < m.groups.size(); ++g) {
            const auto layers = m.groups[g]->collect();
            for (unsigned l = 0; l < result.size(); ++l)
                if (m.location[l].first == g) result[l] = layers.at(m.location[l].second);
            const auto& t = m.groups[g]->stats();
            m.last.lookups += t.lookups;
            m.last.misses += t.misses;
            m.last.miss_layers += t.miss_layers;
            m.last.covered += t.covered;
            m.last.fetched += t.fetched;
            m.last.prefetched += t.prefetched;
            m.last.resurrected += t.resurrected;
            m.last.ring += t.ring;
            m.last.stalled += t.stalled;
            m.last.collected_mid += t.collected_mid;
            m.last.predicted += t.predicted;
            m.last.predicted_true += t.predicted_true;
            m.last.evicted += t.evicted;
            m.last.writebacks_done += t.writebacks_done;
            m.last.free_slots += t.free_slots;
            m.last.prior_issued += t.prior_issued;
            m.last.prior_used += t.prior_used;
            m.last.prior_late += t.prior_late;
            m.last.prior_reverted += t.prior_reverted;
            m.last.l1_issued += t.l1_issued;
            m.last.l1_used += t.l1_used;
            m.last.l1_late += t.l1_late;
            m.last.l1_reverted += t.l1_reverted;
            m.last.l1_priced_out += t.l1_priced_out;
            m.last.l1_skipped_ahead += t.l1_skipped_ahead;
            m.last.prior_budget_stops += t.prior_budget_stops;
            m.last.wb_completed_bytes += t.wb_completed_bytes;
            m.last.wb_cancelled_bytes += t.wb_cancelled_bytes;
            m.last.wb_boundary_flushed_bytes += t.wb_boundary_flushed_bytes;
            m.last.wb_outstanding_start_bytes += t.wb_outstanding_start_bytes;
            m.last.wb_outstanding_bytes += t.wb_outstanding_bytes;
            m.last.wb_forced_wait_ns += t.wb_forced_wait_ns;
            m.last.wb_deferred += t.wb_deferred;
            m.last.wb_cancelled += t.wb_cancelled;
            m.last.wb_forced += t.wb_forced;
            m.last.wb_boundary_flushed += t.wb_boundary_flushed;
            m.last.device_timeouts += t.device_timeouts;
            m.last.boundary_sync_us += t.boundary_sync_us;
            m.last.boundary_select_us += t.boundary_select_us;
            m.last.boundary_upload_us += t.boundary_upload_us;
            m.last.boundary_issue_us += t.boundary_issue_us;
            m.last.wb_issued_bytes += t.wb_issued_bytes;
            m.last.disk_reads += t.disk_reads;
            m.last.disk_read_bytes += t.disk_read_bytes;
            m.last.disk_wait_ns += t.disk_wait_ns;
            m.last.landing_promoted += t.landing_promoted;
            m.last.landing_wait_ns += t.landing_wait_ns;
            m.last.disk_stage_waits += t.disk_stage_waits;
            m.last.disk_drops += t.disk_drops;
            m.last.disk_carried += t.disk_carried;
        }
        return result;
    }
    if (m.in_token) throw std::logic_error("ds41 tier site: collect inside a token");
    if (m.subsets) return m.subset_layers;
    if (m.resident()) {
        std::vector<TierLayer> layers(m.L);
        for (auto& layer : layers) layer.ids = m.last.lookups / m.L;
        return layers;
    }
    ss_dg_stats now{};
    ts_check(ts_stats_dg(m.c, &now), "stats");
    const auto d = [](std::uint64_t a, std::uint64_t b) { return static_cast<std::uint32_t>(a - b); };
    TierTokenStats t;
    t.lookups = d(now.lookups, m.before.lookups);
    t.misses = d(now.misses, m.before.misses);
    t.covered = d(now.covered, m.before.covered);
    t.fetched = d(now.fetched, m.before.fetched);
    t.prefetched = d(now.prefetched, m.before.prefetched);
    t.resurrected = d(now.resurrected, m.before.resurrected);
    t.ring = d(now.bank_serves, m.before.bank_serves);
    t.stalled = d(now.stalled, m.before.stalled);
    t.collected_mid = d(now.collected_mid, m.before.collected_mid);
    t.evicted = d(now.evicted, m.before.evicted);
    t.writebacks_done = d(now.writebacks_done, m.before.writebacks_done);
    t.free_slots = static_cast<std::uint32_t>(now.free_slots);
    t.miss_layers = d(now.miss_layers, m.before.miss_layers);
    t.predicted = d(now.predicted, m.before.predicted);
    t.predicted_true = d(now.predicted_true, m.before.predicted_true);
    t.prior_issued = d(now.prior_issued, m.before.prior_issued);
    t.prior_used = d(now.prior_used, m.before.prior_used);
    t.prior_late = d(now.prior_late, m.before.prior_late);
    t.prior_reverted = d(now.prior_reverted, m.before.prior_reverted);
    t.l1_issued = d(now.l1_issued, m.before.l1_issued);
    t.l1_used = d(now.l1_used, m.before.l1_used);
    t.l1_late = d(now.l1_late, m.before.l1_late);
    t.l1_reverted = d(now.l1_reverted, m.before.l1_reverted);
    t.l1_priced_out = d(now.l1_priced_out, m.before.l1_priced_out);
    t.l1_skipped_ahead = d(now.l1_skipped_ahead, m.before.l1_skipped_ahead);
    t.prior_budget_stops = d(now.prior_budget_stops, m.before.prior_budget_stops);
    t.wb_issued_bytes = now.wb_issued_bytes - m.before.wb_issued_bytes;
    t.wb_outstanding_start_bytes = m.before.wb_outstanding_bytes;
    t.wb_outstanding_bytes = now.wb_outstanding_bytes;
    t.wb_completed_bytes = now.wb_completed_bytes - m.before.wb_completed_bytes;
    t.wb_cancelled_bytes = now.wb_cancelled_bytes - m.before.wb_cancelled_bytes;
    t.wb_boundary_flushed_bytes = now.wb_boundary_flushed_bytes - m.before.wb_boundary_flushed_bytes;
    t.wb_forced_wait_ns = now.wb_forced_wait_ns - m.before.wb_forced_wait_ns;
    t.wb_deferred = now.wb_deferred - m.before.wb_deferred;
    t.wb_cancelled = now.wb_cancelled - m.before.wb_cancelled;
    t.wb_forced = now.wb_forced - m.before.wb_forced;
    t.wb_boundary_flushed = now.wb_boundary_flushed - m.before.wb_boundary_flushed;
    t.device_timeouts = now.device_timeouts - m.before.device_timeouts;
#ifdef SS_DG_DISK_TIER
    t.disk_reads = now.disk_reads - m.before.disk_reads;
    t.disk_read_bytes = now.disk_read_bytes - m.before.disk_read_bytes;
    t.disk_stage_waits = now.disk_stage_waits - m.before.disk_stage_waits;
    t.disk_drops = now.disk_drops - m.before.disk_drops;
#endif
#ifdef SS_DG_DISK_QUEUE
    t.disk_wait_ns = now.disk_wait_ns - m.before.disk_wait_ns;
#endif
#ifdef SS_DG_LANDING
    t.landing_promoted = now.landing_promoted - m.before.landing_promoted;
    t.landing_wait_ns = now.landing_wait_ns - m.before.landing_wait_ns;
#endif
#ifdef SS_DG_DISK_RECEIPTS
    t.disk_carried = now.disk_carried - m.before.disk_carried;
#endif
    if (now.device_timeouts != m.before.device_timeouts) throw std::runtime_error("ds41 tier site: device wait timeout (token not accepted)");
    m.before = now;
    if (!m.o.diag) {
        m.last = t;
        return {};
    }
    ss_dg_boundary_timeline bt{};
    ts_check(ts_dg_boundary_timeline_sized(m.c, &bt, sizeof bt), "boundary timeline");
    t.boundary_sync_us = bt.sync_us;
    t.boundary_select_us = bt.select_us;
    t.boundary_upload_us = bt.upload_us;
    t.boundary_issue_us = bt.issue_us;
    std::vector<TierLayer> layers(m.L);
    for (std::uint32_t l = 0; l < m.L; ++l) {
        ss_dg_layer_timeline tl{};
        ts_check(ts_dg_timeline_sized(m.c, static_cast<int>(l), &tl, sizeof tl), "timeline");
        auto& o = layers[l];
        o.ids = tl.ids;
        o.misses = tl.misses;
        o.covered = tl.covered;
        o.fetched = tl.fetched;
        o.prefetched = tl.prefetched;
        o.seen_us = tl.seen_us;
        o.serve_us = tl.serve_us;
        o.demand_us = tl.demand_us;
        o.pred_wait_us = tl.pred_wait_us;
        o.prefetch_us = tl.prefetch_us;
        o.predicted_true = tl.predicted_true;
        o.dma_ms = tl.dma_ms;
        o.covered_waits = tl.covered_waits;
        o.gpu_demand_wait_us = tl.gpu_wait_us;
        o.export_to_ready_us = tl.gpu_export_ready_us;
        o.dma_first_ms = tl.dma_first_ms;
        o.wb_left_ms = tl.wb_left_ms;
    }
    m.last = t;
    return layers;
}

const TierTokenStats& TierSite::stats() const noexcept { return impl_->last; }

bool TierSite::can_disk_tier() noexcept {
#ifdef SS_DG_DISK_TIER
    return true;
#else
    return false;
#endif
}

TierSite::SpanStats TierSite::span_stats() const {
    SpanStats result;
    result.lookups = impl_->span_lookups;
#ifdef SS_DG_MKRES_STATS
    if (impl_->c.value && !impl_->resident()) {
        ss_dg_stats s{};
        ts_check(ts_stats_dg(impl_->c, &s), "native union counters");
        result.file_bytes = s.mkres_file_bytes;
        result.upload_bytes = s.mkres_h2d_bytes;
        result.read_ns = s.mkres_read_ns;
        result.resident_ns = s.resident_ns;
    }
#endif
    return result;
}

std::string TierSite::tier3_json() const {
    const auto& m = *impl_;
    if (!m.groups.empty()) {
        std::string out = "\"arenas\":[";
        for (const auto& group : m.groups) {
            if (out.back() != '[') out += ",";
            out += "{" + group->tier3_json() + "}";
        }
        return out + "]";
    }
    if (!m.three_tier && !m.inclusive) return {};
#ifdef SS_DG_DISK_TIER
    ss_dg_stats s{};
    ts_check(ts_stats_dg(m.c, &s), "stats");
    std::ostringstream j;
    j << "\"file_tier\":" << (m.three_tier ? "true" : "false") << ",\"disk_reads\":" << s.disk_reads << ",\"disk_read_bytes\":" << s.disk_read_bytes
      << ",\"disk_read_ms\":" << static_cast<double>(s.disk_read_ns) / 1e6 << ",\"disk_stage_waits\":" << s.disk_stage_waits
      << ",\"disk_drops\":" << s.disk_drops << ",\"disk_discards\":" << s.disk_discards << ",\"inclusive_kept\":" << s.inclusive_kept
      << ",\"inclusive_drops\":" << s.inclusive_drops << ",\"disk_units\":" << s.disk_units << ",\"backed_units\":" << s.backed_units
      << ",\"lookups\":" << s.lookups << ",\"tokens\":" << s.tokens << ",\"misses\":" << s.misses << ",\"wb_issued_bytes\":" << s.wb_issued_bytes;
#ifdef SS_DG_LANDING
    j << ",\"landing_issued\":" << s.landing_issued << ",\"landing_promoted\":" << s.landing_promoted
      << ",\"landing_late\":" << s.landing_late << ",\"landing_dropped_full\":" << s.landing_dropped_full;
#endif
    if (m.transient_prefill) j << ",\"prefill_transient\":true";
    if (m.device_hints) j << ",\"landing_l2_ids_submitted\":" << m.hint_ids;
    if (!m.prompt_layers.empty() || m.native_act.size())
        j << ",\"prompt_prefetches\":" << m.prompt_prefetches
          << ",\"prompt_prefetch_declines\":" << m.prompt_prefetch_declines;
    j << ",\"bank_keep\":" << (m.three_tier ? m.o.bank_keep : 0U);
#ifdef SS_DG_MKRES_STATS
    // Held prompt copies are excluded from the token's disk and miss counters.
    if (m.o.prompt_rows)
        j << ",\"mkres_file_bytes\":" << s.mkres_file_bytes << ",\"mkres_h2d_bytes\":" << s.mkres_h2d_bytes
          << ",\"mkres_wb_bytes\":" << s.mkres_wb_bytes << ",\"mkres_read_ns\":" << s.mkres_read_ns
          << ",\"resident_ns\":" << s.resident_ns;
#endif
#ifdef SS_DG_DISK_QUEUE_ADAPT
    j << ",\"disk_depth_adapt\":" << s.disk_depth_adapt << ",\"disk_depth_active\":" << s.disk_depth_active
      << ",\"disk_depth_changes\":" << s.disk_depth_changes;
#endif
#ifdef SS_DG_BANK_KEEP
    j << ",\"bank_kept\":" << s.bank_kept;
#endif
#ifdef SS_DG_CLEAN_EVICT
    j << ",\"clean_drops\":" << s.clean_drops;
#endif
#ifdef SS_DG_PF_REVERT
    j << ",\"pf_reverted\":" << s.pf_reverted;
#endif
    return j.str();
#else
    return {};
#endif
}

std::vector<std::uint64_t> TierSite::residency_heat() const {
    std::vector<std::uint64_t> result(impl_->heat.size());
    if (!result.empty())
        STRIX_CUDA_CHECK(cudaMemcpy(result.data(), impl_->heat.get(), result.size() * sizeof(result[0]), cudaMemcpyDeviceToHost));
    return result;
}

std::vector<std::uint32_t> TierSite::residency(bool for_seed) const {
    (void)for_seed;
    std::vector<std::uint32_t> out;
    if (impl_->resident() || !impl_->groups.empty()) return out;
#ifdef SS_DG_RESIDENCY
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: residency inside a token");
    std::uint32_t total = 0;
#ifdef SS_DG_SEED_ORDER
    const auto query = for_seed ? ss_dg_seed_order : ss_dg_residency;
#else
    const auto query = ss_dg_residency;
#endif
    ts_check(query(m.c, nullptr, 0, &total), "residency");
    std::vector<ss_dg_unit> u(total);
    ts_check(query(m.c, u.data(), total, &total), "residency");
    if (m.unit_base.size() < 2U) throw std::runtime_error("ds41 tier site: no unit base");
    const std::uint32_t E = m.unit_base[1] - m.unit_base[0];
    for (std::uint32_t i = 0; i < total && i < u.size(); ++i) out.push_back(static_cast<std::uint32_t>(u[i].gated) * E + static_cast<std::uint32_t>(u[i].unit));
#endif
    return out;
}

void TierSite::with_prompt_experts(const std::function<void(const std::vector<ExpertWeights>&)>& consume) {
    if (impl_->resident() || !impl_->groups.empty() || impl_->native_act.size()) throw std::logic_error("no GGUF arena");
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("prompt sweep inside a token");
    m.release_prompt();
    const auto E = m.s.experts;
    std::vector<ExpertWeights> weights(std::size_t{m.L} * E);
#if defined(SS_DG_RESIDENCY) && defined(SS_DG_MAKE_RESIDENT)
    // Only Device keys appear in residency() (most recent first). Never request a promotion.
    // The engine is single-owner between token boundaries. No eviction, export or prediction here.
    // Note (C02): ExpertSweep consumes ExpertWeights::host_{gate,up,down} via direct H2D when populated,
    // bypassing file reads; tierstream's current C ABI (SS_ABI_VERSION 1) does not yet expose a
    // pinned host-block borrow API, so non-VRAM keys keep null host_* pointers and fall back to the reader.
    std::vector<std::vector<std::int32_t>> ids(m.L);
    for (auto k : residency()) ids.at(k / E).push_back(static_cast<std::int32_t>(k % E));
    std::vector<int> held;
    held.reserve(m.L);
    try {
        bool capacity_reached = false;
        for (std::uint32_t l = 0; l < m.L && !capacity_reached; ++l) {
            if (ids[l].empty()) continue;
            const auto g = static_cast<int>(l);
            auto status = m.protection.apply(ts_dg_make_resident, m.c.value, g, ids[l].data(), static_cast<int>(ids[l].size()));
            if (status == TS_E_CAPACITY) {
                // Hold the largest prefix (most-recent-first) that fits within the remaining spare-target cap
                // instead of dropping the entire layer's VRAM hits.
                std::size_t lo = 0, hi = ids[l].size();
                bool g_held = false;
                while (lo + 1U < hi) {
                    const std::size_t mid = lo + (hi - lo) / 2U;
                    const auto s = m.protection.apply(ts_dg_make_resident, m.c.value, g, ids[l].data(), static_cast<int>(mid));
                    if (s == TS_OK) {
                        lo = mid;
                        if (!g_held) {
                            held.push_back(g);
                            g_held = true;
                        }
                    } else if (s == TS_E_CAPACITY) {
                        hi = mid;
                    } else {
                        ts_check(s, "hold prompt hits");
                    }
                }
                ids[l].resize(lo);
                capacity_reached = true;
                continue;
            }
            ts_check(status, "hold prompt hits");
            held.push_back(g);
        }
        // Under the holds these entries are immutable. Refuse an aborted or absent
        // view before issuing any D2D read, even when the prompt uses only a subset.
        std::uint32_t aborted = 0;
        std::vector<std::int32_t> slots(weights.size());
        STRIX_CUDA_CHECK(cudaMemcpy(&aborted, m.v.abort, sizeof(aborted), cudaMemcpyDeviceToHost));
        STRIX_CUDA_CHECK(cudaMemcpy(slots.data(), m.v.slot_of, slots.size() * sizeof(slots[0]), cudaMemcpyDeviceToHost));
        if (aborted) throw std::runtime_error("aborted prompt expert view");
        for (const int g : held) {
            const auto l = static_cast<std::uint32_t>(g);
            for (const auto id : ids[l]) {
                const auto k = l * E + static_cast<std::uint32_t>(id);
                const auto slot = static_cast<std::uint32_t>(slots[k]);
                if (slot >= m.v.slots || slot == m.v.guard_slot) throw std::runtime_error("missing held prompt expert");
                const auto part = [&](int i) {
                    const auto& p = m.v.parts[i];
                    return static_cast<const std::uint8_t*>(p.base) + slot * p.stride;
                };
                weights[k] = {part(0), part(1), part(2)};
            }
        }
        consume(weights);
    } catch (...) {
        (void)cudaDeviceSynchronize();  // exceptional drain before releasing borrowed addresses
        for (int g : held) (void)m.protection.apply(ts_dg_keep, m.c.value, g, nullptr, 0);
        throw;
    }
    for (int g : held) ts_check(m.protection.apply(ts_dg_keep, m.c.value, g, nullptr, 0), "release prompt hits");
#else
    consume(weights);
#endif
}

void TierSite::with_prompt_layer_experts(const std::function<void(const PromptLayerAcquire&)>& consume) {
    auto& m = *impl_;
    if (m.resident() || !m.groups.empty() || m.native_act.size()) throw std::logic_error("no GGUF arena");
    if (m.in_token) throw std::logic_error("prompt sweep inside a token");
    m.release_prompt();
#if defined(SS_DG_RESIDENCY) && defined(SS_DG_MAKE_RESIDENT)
    const auto E = m.s.experts;
    // Pinned host staging for per-layer slot_of (E * 4 B = 1.5 KiB) and abort flag (4 B), avoiding pageable sync copies.
    struct PinnedSlots {
        std::int32_t* slots = nullptr;
        std::uint32_t* abort_flag = nullptr;
        explicit PinnedSlots(std::size_t n) {
            STRIX_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&slots), n * sizeof(std::int32_t), cudaHostAllocDefault));
            STRIX_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&abort_flag), sizeof(std::uint32_t), cudaHostAllocDefault));
        }
        ~PinnedSlots() {
            if (slots) (void)cudaFreeHost(slots);
            if (abort_flag) (void)cudaFreeHost(abort_flag);
        }
        PinnedSlots(const PinnedSlots&) = delete;
        PinnedSlots& operator=(const PinnedSlots&) = delete;
    } pinned(E);

    int held_layer = -1;
    cudaStream_t last_stream = nullptr;
    std::vector<std::int32_t> req;
    req.reserve(E);
    std::vector<std::uint8_t> in_vram(E);

    const PromptLayerAcquire acquire = [&](std::uint32_t layer, std::span<const std::uint32_t> unique_ids,
                                           std::span<ExpertWeights> out_resident, cudaStream_t stream) {
        if (layer >= m.L || out_resident.size() != E) throw std::invalid_argument("ds41 tier site: invalid prompt layer");
        last_stream = stream;
        // ExpertSweep just synchronized on this layer's routed event on `stream`, so the previous held layer's MoE
        // kernels on `stream` have already completed — release it now with zero extra device synchronization.
        if (held_layer >= 0) {
            ts_check(m.protection.apply(ts_dg_keep, m.c.value, held_layer, nullptr, 0), "release prompt layer");
            held_layer = -1;
        }
        if (unique_ids.empty()) return;
        req.clear();
        for (const auto id : unique_ids) req.push_back(static_cast<std::int32_t>(id));
        const int g = static_cast<int>(layer);
        // Per-layer ts_dg_make_resident promotes TS_TIER_PINNED experts directly from DDR5 RAM via DMA (zero NVMe
        // re-reads) and keeps at most one layer (<= 384 experts) held at a time, eliminating 40-layer TS_E_CAPACITY.
        auto status = m.protection.apply(ts_dg_make_resident, m.c.value, g, req.data(), static_cast<int>(req.size()));
        if (status == TS_E_CAPACITY) {
            // Tiny arena fallback: prioritize currently VRAM-resident experts of this layer, then binary-search max prefix.
            std::fill(in_vram.begin(), in_vram.end(), std::uint8_t{0});
            for (const auto k : residency())
                if (k / E == layer) in_vram[k % E] = 1U;
            std::stable_partition(req.begin(), req.end(), [&](std::int32_t id) { return in_vram[static_cast<std::size_t>(id)] != 0U; });
            std::size_t lo = 0, hi = req.size();
            while (lo + 1U < hi) {
                const std::size_t mid = lo + (hi - lo) / 2U;
                const auto s = m.protection.apply(ts_dg_make_resident, m.c.value, g, req.data(), static_cast<int>(mid));
                if (s == TS_OK) {
                    lo = mid;
                    held_layer = g;
                } else if (s == TS_E_CAPACITY) {
                    hi = mid;
                } else {
                    ts_check(s, "hold prompt layer");
                }
            }
            if (lo == 0U && !req.empty()) {
                const auto s = m.protection.apply(ts_dg_make_resident, m.c.value, g, req.data(), 1);
                if (s == TS_OK) {
                    lo = 1U;
                    held_layer = g;
                } else if (s != TS_E_CAPACITY) {
                    ts_check(s, "hold prompt layer");
                }
            }
            req.resize(lo);
        } else {
            ts_check(status, "hold prompt layer");
            held_layer = g;
        }
        if (req.empty()) return;
        STRIX_CUDA_CHECK(cudaMemcpyAsync(pinned.abort_flag, m.v.abort, sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream));
        STRIX_CUDA_CHECK(cudaMemcpyAsync(pinned.slots, m.v.slot_of + m.unit_base[layer],
                                         std::size_t{E} * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
        STRIX_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (*pinned.abort_flag) throw std::runtime_error("aborted prompt expert view");
        const auto part = [&](std::uint32_t slot, int i) {
            const auto& p = m.v.parts[i];
            return static_cast<const std::uint8_t*>(p.base) + std::size_t{slot} * p.stride;
        };
        for (const auto id : req) {
            const auto slot = static_cast<std::uint32_t>(pinned.slots[id]);
            if (slot >= m.v.slots || slot == m.v.guard_slot) throw std::runtime_error("missing held prompt expert");
            out_resident[static_cast<std::size_t>(id)] = {part(slot, 0), part(slot, 1), part(slot, 2)};
        }
    };

    try {
        consume(acquire);
    } catch (...) {
        (void)cudaDeviceSynchronize();
        if (held_layer >= 0) (void)m.protection.apply(ts_dg_keep, m.c.value, held_layer, nullptr, 0);
        throw;
    }
    if (held_layer >= 0) {
        if (last_stream) STRIX_CUDA_CHECK(cudaStreamSynchronize(last_stream));
        else STRIX_CUDA_CHECK(cudaDeviceSynchronize());
        ts_check(m.protection.apply(ts_dg_keep, m.c.value, held_layer, nullptr, 0), "release prompt layer");
    }
#else
    const PromptLayerAcquire empty_acquire = [](std::uint32_t, std::span<const std::uint32_t>,
                                                std::span<ExpertWeights>, cudaStream_t) {};
    consume(empty_acquire);
#endif
}

bool TierSite::can_set_sched() noexcept {
#ifdef SS_DG_SET_SCHED
    return true;
#else
    return false;
#endif
}

bool TierSite::can_set_policy() noexcept {
#ifdef SS_DG_SET_POLICY
    return true;
#else
    return false;
#endif
}

bool TierSite::can_auto_evict() noexcept {
#if defined(SS_DG_AUTO_EVICT) && defined(SS_DG_SET_POLICY)
    return true;
#else
    return false;
#endif
}

void TierSite::set_policy(std::uint32_t policy) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_policy(policy);
        return;
    }
    if (impl_->resident()) return;
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: set_policy inside a token");
    m.deferred_admit.disable(m.c.value);
#ifdef SS_DG_SET_POLICY
    if (policy == 2 && !can_auto_evict())
        throw std::runtime_error("--evict auto: this tierstream has no ts_dg_end_rows; rebuild against a supporting library");
    ts_check(ts_dg_set_policy(m.c, static_cast<ss_policy>(policy)), "set_policy");
#else
    if (policy) throw std::runtime_error("--evict scored: this tierstream has no ts_dg_set_policy; rebuild against a supporting library");
#endif
}

void TierSite::set_sched(bool wb_defer, bool flush_ready) {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->set_sched(wb_defer, flush_ready);
        return;
    }
    if (impl_->resident()) return;
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: set_sched inside a token");
#ifdef SS_DG_SET_SCHED
    ts_check(ts_dg_set_sched(m.c, wb_defer ? 1U : 0U, flush_ready ? 1U : 0U), "set_sched");
#else
    if (wb_defer != m.o.wb_defer || flush_ready != m.o.flush_ready) throw std::runtime_error("ds41 tier site: this tierstream has no ts_dg_set_sched");
#endif
}

bool TierSite::can_reset_cache() noexcept {
#ifdef SS_DG_RESET_OPEN
    return true;
#else
    return false;
#endif
}

void TierSite::reset_cache() {
    if (!impl_->groups.empty()) {
        for (auto& group : impl_->groups) group->reset_cache();
        return;
    }
    if (impl_->resident()) return;
    auto& m = *impl_;
    if (m.in_token) throw std::logic_error("ds41 tier site: reset_cache inside a token");
    m.release_prompt();
    m.release_warm();
    m.deferred_admit.disable(m.c.value);
#ifdef SS_DG_RESET_OPEN
    ts_check(ts_dg_reset_open(m.c), "reset_open");
    m.protect_fixed();
    if (m.subsets) m.refresh_subset_tables();
    ts_check(ts_stats_dg(m.c, &m.before), "stats");  // the per-token deltas start from the rebased counters
    m.last = TierTokenStats{};
#else
    throw std::runtime_error("ds41 tier site: this tierstream has no ts_dg_reset_open");
#endif
}

std::uint32_t TierSite::verify(std::uint32_t count, std::uint64_t seed) {
    if (impl_->resident() || !impl_->groups.empty() || impl_->native_act.size()) throw std::logic_error("no GGUF arena");
    auto& m = *impl_;
    m.release_prompt();
    std::mt19937_64 rng(seed);
    std::uint32_t bad = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const int layer = static_cast<int>(rng() % m.L), unit = static_cast<int>(rng() % m.s.experts);
        const ss_status st = ts_check_unit(m.c, layer, unit);
        if (st == SS_E_HASH) ++bad;
        else ts_check(st, "check unit");
    }
    return bad;
}

std::uint32_t TierSite::device_experts() const noexcept { return impl_->residents; }

std::uint64_t TierSite::predictor_bytes() const noexcept {
    if (!impl_->groups.empty()) {
        std::uint64_t total = 0;
        for (const auto& group : impl_->groups) total += group->predictor_bytes();
        return total;
    }
    const auto& m = *impl_;
    return (m.subsets ? 2*m.s.expert_bytes() : 0) + m.native_fp8.size() + (m.probe_scores.size() + m.probe_weights.size()) * sizeof(float) + m.probe_ids.size() * sizeof(unsigned) +
           m.native_act.size() * sizeof(float) + m.rot_lut_ws_buf.size() + (m.physical.size() + m.exported.size() + m.logical_slots.size() + m.d_pred.size()) * sizeof(std::uint32_t) + (m.d_scores.size() + m.d_pred_w.size()) * sizeof(float);
}
std::uint64_t TierSite::device_bytes() const noexcept {
    if (!impl_->groups.empty()) {
        std::uint64_t total = 0;
        for (const auto& group : impl_->groups) total += group->device_bytes();
        return total;
    }
    if (impl_->external) return impl_->o.external_bytes;
    return impl_->pairs ? impl_->pairs->bytes() : std::uint64_t{impl_->v.slots} * impl_->s.expert_bytes();
}

std::uint64_t TierSite::host_bytes() const noexcept {
    if (!impl_->groups.empty()) {
        std::uint64_t total = 0;
        for (const auto& group : impl_->groups) total += group->host_bytes();
        return total;
    }
    return impl_->before.blocks * impl_->s.expert_bytes() +
           (impl_->prompt_routes.value ? (std::size_t{impl_->o.prompt_rows} + Impl::probe_depth * prompt_probe_rows) * impl_->K * sizeof(unsigned) : 0U) +
           impl_->pinned_bytes + (impl_->subsets ? 2*impl_->s.expert_bytes() + (2*impl_->s.experts+2)*sizeof(unsigned) : 0) +
           (impl_->prompt_bits.value ? (impl_->s.experts / (impl_->native_act.size() ? 1 : 32) + 1) * sizeof(unsigned) : 0U);
}

}  // namespace strix::ds41::cuda
