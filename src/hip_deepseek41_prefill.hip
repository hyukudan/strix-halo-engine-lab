#include "strix/ds41_exact_flags.hpp"
#include "strix/profile/decline.hpp"
#include <cassert>
#include <numeric>
#include <iostream>
#include "strix/ds41_dense_geometry.hpp"
#include "strix/pinned_host.hpp"
#include "strix/file_snapshot.hpp"
#include "strix/hip_check.hpp"
#include "strix/ds41_prefill_budget.hpp"
#include "strix/ds41_prefill_tuning.hpp"
#include "strix/ds41_flash_runs.hpp"
#include "strix/ds41_index_segments.hpp"
#include "strix/ds41_kv16_mirror.hpp"
#include "strix/hip_ds41_dense_fp16.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/deepseek41_prefill_target.hpp"
#include "strix/hip_ds41_routed_rot_lut.hpp"
#include "strix/ds41_k2_slim.hpp"
#include "strix/hip_ds41_k2_experts.hpp"
#include "deepseek41/serve/ds41_strix.hpp"
#include "deepseek41/window_drain.hpp"
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "device/hip_cost_identity.hpp"
#include "strix/ds41_prefill_precision.hpp"

#include "strix/deepseek41_attention_host.hpp"
#include "strix/deepseek41_plan.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "xport/ahead_plan.hpp"
#include "xport/bf16_exchange_hip.hpp"
#include "xport/ds41_adapter.hpp"
#include "xport/exchange_join_hip.hpp"
#include "hip_deepseek41_prefill_xport.hpp"
#include "strix/deepseek41_prefill_lease.hpp"
#include "strix/profile/decline.hpp"
#include "core/hip_range_weight_loader.hpp"
#include "core/tp_join_sum.hpp"
#include "core/mxfp8_quant_hip.hpp"
#include "core/hip_host_ready.hpp"
#include "core/layer_read_ahead.hpp"
#include "core/hip_prompt_projection.hpp"
#include "core/null_ulp.hpp"
#include <charconv>
#include <optional>
#include "strix/ds41_engram.hpp"
#include "strix/ds41_engram_overlap.hpp"
#include "strix/session/embed_splice_device.hpp"
#include "strix/ds41_expert_tp.hpp"
#include "strix/hip_ds41_expert_tp.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/ds41_prefill.hpp"
#include "strix/ds41_trellis.hpp"
#include "strix/ds41_dense_plan.hpp"
#include "strix/ds41_weight_overlay.hpp"
#include "strix/hip_ds41_attention.hpp"
#include "strix/hip_ds41_formats.hpp"
#include "strix/ds41_fast_profile.hpp"
#include "strix/ds41_w4a4_cache.hpp"
#include "strix/exec/arena.hpp"
#include "strix/ds41_packed.hpp"
#include "strix/hip_ds41_layer.hpp"
#include "strix/hip_ds41_prefill.hpp"
#include "strix/hip_ds41_rn_table.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "moe_core/hip_held_routes.hpp"
#include "moe_core/routed_iu4a4.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/lowprec/a4_policy.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/moe/expert_gemm_override.hpp"

#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/lever_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <exception>
#include <sstream>
#include <string>
#include <condition_variable>
#include <future>
#include <mutex>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <system_error>
#include <initializer_list>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strix::deepseek41 {

static_assert(kPromptTileRows == core::prompt_projection::kMinRows, "the whole-prompt pin uses the tile's own rows");
namespace {

void check(hipError_t e, const char* what) {
    ::strix::hip_check_prefixed("deepseek41 prefill: ", e, what);
}

std::uint64_t fnv_bytes(const void* data, std::size_t n, std::uint64_t h = 14695981039346656037ULL) {
    const auto* b = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename T>
struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    bool owned = true;  // false: memory of another object (PrefillOptions::shared_weights), never freed here
    Dev() = default;
    // 256 bytes of slack past the end: the prefill split kernels' weight tiles read whole 4-group chunks, up to 252 bytes
    // past a row's last group (never decoded); on the last row of the last expert that is past the tensor.
    explicit Dev(std::size_t count) : n(count) {
        check(hipMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(count, 1) * sizeof(T) + 256U), "hipMalloc");
    }
    static Dev borrow(const void* data, std::size_t count) {
        Dev d;
        d.p = static_cast<T*>(const_cast<void*>(data));
        d.n = count;
        d.owned = false;
        return d;
    }
    ~Dev() {
        if (p != nullptr && owned) (void)hipFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(std::exchange(o.p, nullptr)), n(o.n), owned(o.owned) {}
    Dev& operator=(Dev&& o) noexcept {
        std::swap(p, o.p);
        std::swap(n, o.n);
        std::swap(owned, o.owned);
        return *this;
    }
    void zero(hipStream_t s) { check(hipMemsetAsync(p, 0, std::max<std::size_t>(n, 1) * sizeof(T), s), "memset"); }
    template <typename C>
    void upload(const C& host, hipStream_t s, std::size_t at = 0) {
        check(hipMemcpyAsync(p + at, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, s), "upload");
    }
};

template <typename T>
std::vector<T> download(const T* p, std::size_t n, hipStream_t s) {
    std::vector<T> out(n);
    check(hipMemcpyAsync(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost, s), "download");
    check(hipStreamSynchronize(s), "download");
    return out;
}

// Diagnostics (PrefillOptions::null_ulp_layer / trace): the shared one-ulp null (core/null_ulp.hpp) on every stream value,
// and an order-independent 64-bit hash per stream row.
__global__ void row_hash_kernel(const float* s, std::size_t row, std::uint64_t* out) {
    __shared__ std::uint64_t red[256];
    const float* r = s + blockIdx.x * row;
    std::uint64_t h = 0;
    for (std::size_t i = threadIdx.x; i < row; i += 256) {
        std::uint64_t x = (std::uint64_t{static_cast<std::uint32_t>(__float_as_int(r[i]))} | (std::uint64_t{i} << 32)) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h += x ^ (x >> 31);
    }
    red[threadIdx.x] = h;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (threadIdx.x < d) red[threadIdx.x] += red[threadIdx.x + d];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}

class Mapped {
public:
    explicit Mapped(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("deepseek41 prefill: cannot open " + path.string());
        strix::LoaderCapture::record(path, fd_);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("deepseek41 prefill: cannot stat the model");
        size_ = static_cast<std::uint64_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("deepseek41 prefill: mmap failed");
        base_ = static_cast<const std::uint8_t*>(p);
    }
    ~Mapped() {
        if (base_ != nullptr) ::munmap(const_cast<std::uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    [[nodiscard]] const std::uint8_t* at(std::uint64_t offset) const { return base_ + offset; }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

private:
    int fd_ = -1;
    std::uint64_t size_ = 0;
    const std::uint8_t* base_ = nullptr;
};

// Byte ranges of the model file into device memory through the shared weight-load queue (core/weight_load_queue.hpp):
// O_DIRECT reads on bounded workers, per-ticket pinned staging retired by upload events, an own non-blocking copy
// stream. load() only queues; ready() is the one wait, at the end of the load or before the first consumer.
struct DirectLoader : strix::core::HipRangeWeightLoader {
    explicit DirectLoader(const std::filesystem::path& path) : HipRangeWeightLoader(path.string()) {
        strix::LoaderCapture::record(path, fd());
    }
};

std::uint64_t row_bytes(ds41::WeightFormat f, std::uint32_t width) {
    return std::uint64_t{width} / ds41::block_elements(f) * ds41::block_bytes(f);
}
const char* expert_kind_tensor(const std::string& kind) {
    return kind == "gate" ? "ffn_gate_exps.weight" : kind == "up" ? "ffn_up_exps.weight" : "ffn_down_exps.weight";
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// A failed optional hipMalloc can leave a last-error value on the calling
// thread. Consume only that OOM here, before the next kernel launch check.
void clear_allocation_error() {
    const auto status = hipGetLastError();
    if (status != hipErrorOutOfMemory) check(status, "optional allocation");
}

// Layer-local views of the serial DS41 plan. Residuals, positions, cache
// entries, index results, routes and x/y survive one or more boundaries and
// stay outside. Compact row-split execution uses the shared arena planner.
struct LayerTemps {
    Dev<std::uint8_t> arena;
    Dev<float> qr, kv, ckv, cscore, iq, iw, peer_kv, peer_ckv, peer_cscore;
    Dev<std::int8_t> qcodes;
    Dev<float> qdeltas;
    Dev<std::int32_t> qsums;
    Dev<float> q, o, o_low, y_own, y_other;
    Dev<std::int8_t> ocodes, olcodes;
    Dev<float> odeltas, oldeltas;
    Dev<std::int32_t> osums, olsums;
    Dev<std::uint8_t> erows;
    Dev<float> emb, ekv, sh_gate, sh_up;
    Dev<std::uint16_t> engram_tile;
    Dev<std::uint32_t> pack_send, pack_recv;
    Dev<std::int8_t> sh_codes;
    Dev<float> sh_deltas;
    Dev<std::int32_t> sh_sums;
    Dev<float> scores, shared, half_own, half_other, half_recv, external_raw;
    std::uint64_t raw_growth = 0;

    ::strix::exec::ArenaPlan allocate_layer_temps(const ::strix::deepseek41::TargetModel& target,
                                                 const ::strix::deepseek41::PrefillOptions& opts,
                                                 ds41::w4a4_cache::RowStorage storage, unsigned banks, bool compact, std::size_t raw_elements = 0,
                                                 bool plan_only = false, std::uint8_t* scratch = nullptr) {
        namespace attn = ds41::attn;
        const auto& c = target.config;
        const std::size_t R = storage.exchange, C = opts.chunk_rows, H = c.hidden_size, I = c.moe_intermediate_size;
        const std::size_t QA = c.q_lora_rank, QH = std::size_t{c.num_attention_heads} * c.head_dim;
        const std::size_t OL = std::size_t{c.o_groups} * c.o_lora_rank, cols = target.engram.rows_per_token();

        // Number phases in reverse to place the largest simultaneous outputs
        // first. Lifetimes include both endpoints. Keep Dev's tail per view.
        enum Phase : unsigned { sum, ffn, attention, engram };
        std::vector<::strix::exec::BufferLifetime> views;
        std::vector<std::function<void(std::uint8_t*)>> bind;
        const auto temp = [&]<class U>(Dev<U>& view, std::size_t n, Phase first, Phase last) {
            if (!compact) {
                view = Dev<U>(n);
                return;
            }
            views.push_back({static_cast<unsigned>(bind.size()), first, last, std::max<std::size_t>(n, 1U) * sizeof(U) + 256U});
            bind.emplace_back([&view, n](std::uint8_t* p) { view = Dev<U>::borrow(p, n); });
        };

        // Host Engram read-ahead uses separate pinned storage. The device
        // copies, lookup and projection all precede attention on the main stream.
        // Register a distinct lifetime. An arbitrary q offset may overlap live emb or ekv.
        if (!opts.shared_engram_f8.empty())
            temp(engram_tile, H * (c.hc_mult + 1U) / 4U * cols * 256U, engram, engram);
        temp(erows, C * cols * 264U, engram, engram);
        temp(emb, C * cols * 256U, engram, engram);
        temp(ekv, C * H * (c.hc_mult + 1U), engram, engram);
        // Include all early q_b banks, peer exchange and attention lanes.
        // Each joins the main stream before the router starts.
        temp(qr, R * QA, attention, attention);
        temp(qcodes, R * QA, attention, attention);
        temp(qdeltas, R * QA / 32U, attention, attention);
        temp(qsums, R * QA / 32U, attention, attention);
        temp(kv, R * attn::kHeadDim, attention, attention);
        temp(ckv, R * attn::kHeadDim, attention, attention);
        temp(cscore, R * attn::kHeadDim, attention, attention);
        temp(iq, R * attn::kIdxHeads * attn::kIdxDim, attention, attention);
        temp(iw, R * attn::kIdxHeads, attention, attention);
        temp(q, banks * C * QH, attention, attention);
        temp(o, C * QH, attention, attention);
        temp(ocodes, C * QH, attention, attention);
        temp(odeltas, C * QH / 32U, attention, attention);
        temp(osums, C * QH / 32U, attention, attention);
        temp(o_low, C * OL, attention, attention);
        temp(olcodes, C * OL, attention, attention);
        temp(oldeltas, C * OL / 32U, attention, attention);
        temp(olsums, C * OL / 32U, attention, attention);
        // Joint split passes may run the shared expert after writing half_own.
        const Phase shared_first = opts.world == 2U && opts.row_split && opts.hybrid_banks ? sum : ffn;
        if (compact) {
            const auto elements = std::size_t{ds41::dense_geometry::kPolicy.shared_fast_rows} * I;
            temp(sh_gate, elements, shared_first, ffn);
            temp(sh_up, elements, shared_first, ffn);
        }
        temp(scores, R * c.n_routed_experts, ffn, ffn);
        temp(sh_codes, R * I, shared_first, ffn);
        temp(sh_deltas, R * I / 32U, shared_first, ffn);
        temp(sh_sums, R * I / 32U, shared_first, ffn);
        temp(shared, R * H, sum, ffn);
        if (opts.world == 2U) {
            // Staged input can overlap the shared expert on the compute stream.
            // Unpack precedes every peer read. The sum (including fused
            // hc_post) reads all terms before the next layer starts.
            temp(half_own, storage.local * H, sum, sum);
            temp(half_other, storage.local * H, sum, sum);
            if (opts.row_split) {
                temp(half_recv, storage.local * H, sum, sum);
                temp(peer_kv, R * attn::kHeadDim, attention, attention);
                temp(peer_ckv, R * attn::kHeadDim, attention, attention);
                temp(peer_cscore, R * attn::kHeadDim, attention, attention);
                const auto words = std::max<std::size_t>(3U * attn::kHeadDim, H / 4U + H / 32U + 2U * c.num_experts_per_tok);
                temp(pack_send, R * words, ffn, attention);
                temp(pack_recv, R * words, ffn, attention);
            }
            // Below the split threshold TP uses only half of q and o, one bank.
            // Keep the full views for split runs and use their tails for TP.
            if (opts.tp_attention && (!opts.row_split || QH / 2U < H)) {
                temp(y_own, C * H, attention, attention);
                temp(y_other, C * H, attention, attention);
            }
        }
        const auto bind_tp = [&] {
            if (opts.world == 2U && opts.tp_attention && opts.row_split && QH / 2U >= H) {
                y_own = Dev<float>::borrow(q.p + C * (QH / 2U), C * H);
                y_other = Dev<float>::borrow(o.p + C * (QH / 2U), C * H);
            }
        };
        if (!compact) { bind_tp(); return {}; }
        auto plan = ::strix::exec::Arena::plan(views);
        if (raw_elements) {
            // The input unpack joins before the first half pass. Slots live through
            // the combine alongside shared and all three half outputs.
            temp(external_raw, raw_elements, sum, sum);
            auto wide = ::strix::exec::Arena::plan(views);
            raw_growth = wide.total_bytes > plan.total_bytes ? wide.total_bytes - plan.total_bytes : 0U;
            plan = std::move(wide);
        }
        if (plan_only) return plan;
        arena = scratch ? Dev<std::uint8_t>::borrow(scratch, plan.total_bytes) : Dev<std::uint8_t>(plan.total_bytes);
        for (const auto& a : plan.allocations) bind[a.lifetime.id](arena.p + a.offset);
        bind_tp();
        return plan;
    }
};

// Gate/up are one transaction. A failure leaves the existing pair intact.
void reserve_shared_fast(Dev<float>& gate, Dev<float>& up, std::size_t elements, auto before_buffer) {
    if (gate.n >= elements && up.n >= elements) return;
    before_buffer(2U);
    Dev<float> new_gate(elements);
    before_buffer(1U);
    Dev<float> new_up(elements);
    gate = std::move(new_gate);
    up = std::move(new_up);
}

#include "hip_deepseek41_prefill_w4a4.inc"

// Prefill routes of a dense site resident on the device (the shared expert: one expert, slot = row).
struct DeviceSiteRoutes {
    Dev<std::uint32_t> begins, entry_rows, entry_slots, batch_expert, batch_begin, batch_count, batch_total;
    ds41::PrefillExpertAssignmentsView view{};
    DeviceSiteRoutes(const ds41::PrefillExpertAssignments& r, hipStream_t s)
        : begins(r.begins.size()), entry_rows(r.entry_rows.size()), entry_slots(r.entry_slots.size()), batch_expert(r.batch_expert.size()),
          batch_begin(r.batch_begin.size()), batch_count(r.batch_count.size()), batch_total(1) {
        begins.upload(r.begins, s);
        entry_rows.upload(r.entry_rows, s);
        entry_slots.upload(r.entry_slots, s);
        batch_expert.upload(r.batch_expert, s);
        batch_begin.upload(r.batch_begin, s);
        batch_count.upload(r.batch_count, s);
        batch_total.upload(std::vector<std::uint32_t>{static_cast<std::uint32_t>(r.batch_expert.size())}, s);
        view.begins = begins.p; view.entry_rows = entry_rows.p; view.entry_slots = entry_slots.p; view.batch_expert = batch_expert.p;
        view.batch_begin = batch_begin.p; view.batch_count = batch_count.p; view.batch_total = batch_total.p;
        view.max_batches = static_cast<std::uint32_t>(r.batch_expert.size());
        view.batch_rows = r.batch_rows;
        check(hipStreamSynchronize(s), "site routes");
    }
};

// FNV of the live window of a ring (slot = position % capacity): positions max(0, T - window) .. T - 1 in order. The
// slots of older positions are never read again (a decode step or verify window reads at most window - 1 rows back),
// and a prefill on the exact cone does not write them.
std::uint64_t ring_window_hash(const std::uint8_t* ring, std::uint32_t positions) {
    namespace attn = ds41::attn;
    std::uint64_t h = 14695981039346656037ULL;
    const std::uint32_t first = positions > attn::kWindow ? positions - attn::kWindow : 0U;
    for (std::uint32_t p = first; p < positions; ++p) {
        const std::uint8_t* e = ring + std::size_t{p % AttentionHost::ring_capacity} * attn::kWindowEntryBytes;
        for (std::uint32_t i = 0; i < attn::kWindowEntryBytes; ++i) h = (h ^ e[i]) * 1099511628211ULL;
    }
    return h;
}

// Row-split exchanges with several per-row fields in one message: field k of row r (words[k] 32-bit words, rows
// consecutive in its buffer) at word off_k = words[0] + ... + words[k - 1] of packed row r (stride words).
struct PackFields {
    const std::uint32_t* src[4] = {};
    std::uint32_t* dst[4] = {};
    std::uint32_t words[4] = {};
    std::uint32_t count = 0, stride = 0;
};
__global__ void pack_rows_kernel(PackFields f, std::uint32_t* __restrict__ packed) {
    const std::size_t r = blockIdx.x;
    std::uint32_t off = 0;
    for (std::uint32_t k = 0; k < f.count; ++k) {
        for (std::uint32_t i = threadIdx.x; i < f.words[k]; i += blockDim.x) packed[r * f.stride + off + i] = f.src[k][r * f.words[k] + i];
        off += f.words[k];
    }
}
__global__ void unpack_rows_kernel(PackFields f, const std::uint32_t* __restrict__ packed) {
    const std::size_t r = blockIdx.x;
    std::uint32_t off = 0;
    for (std::uint32_t k = 0; k < f.count; ++k) {
        for (std::uint32_t i = threadIdx.x; i < f.words[k]; i += blockDim.x) f.dst[k][r * f.words[k] + i] = packed[r * f.stride + off + i];
        off += f.words[k];
    }
}

// The live window of the prefill ring (capacity src_capacity) into a layer's decode ring (capacity dst_capacity):
// one block per position first .. first + count - 1, the 528-byte entry as 132 words.
__global__ void ring_copy_kernel(const std::uint32_t* __restrict__ src, std::uint32_t src_capacity, std::uint32_t* __restrict__ dst,
                                 std::uint32_t dst_capacity, std::uint32_t first) {
    constexpr unsigned words = ds41::attn::kWindowEntryBytes / 4U;
    const std::uint32_t p = first + blockIdx.x;
    if (threadIdx.x < words)
        dst[std::size_t{p % dst_capacity} * words + threadIdx.x] = src[std::size_t{p % src_capacity} * words + threadIdx.x];
}

// STRIX_DS41_PREFILL_FINAL_KV (P17.5): the final attention entries of rows into (Pack) or out of a packed message:
// ring entries (528 B, slot position % capacity) of ring_rows rows at ring_pos, then compressed entries (KV 288 B +
// index key 68 B, slot position / ratio) of comp_rows entries; entry j is completed by the row at comp_pos[ratio * j
// + ratio - 1] (ratio 2: windows start at even positions, so a rank's rows from a window start pair up in order).
struct FinalEntries {
    std::uint32_t* ring = nullptr;
    std::uint32_t capacity = 0;
    std::uint32_t* kv_cache = nullptr;
    std::uint32_t* idx_cache = nullptr;
    std::uint32_t ratio = 1;
    const std::uint64_t* ring_pos = nullptr;
    std::uint32_t ring_rows = 0;
    const std::uint64_t* comp_pos = nullptr;
    std::uint32_t comp_rows = 0;
    std::uint32_t* packed = nullptr;
};
constexpr std::uint32_t final_ring_words = ds41::attn::kWindowEntryBytes / 4U, final_kv_words = 288U / 4U, final_idx_words = 68U / 4U;
template <bool Pack>
__global__ void final_entries_kernel(FinalEntries f) {
    const std::uint32_t b = blockIdx.x;
    if (b < f.ring_rows) {
        std::uint32_t* e = f.ring + std::size_t{f.ring_pos[b] % f.capacity} * final_ring_words;
        std::uint32_t* q = f.packed + std::size_t{b} * final_ring_words;
        for (std::uint32_t i = threadIdx.x; i < final_ring_words; i += blockDim.x) {
            if constexpr (Pack) q[i] = e[i];
            else e[i] = q[i];
        }
        return;
    }
    const std::uint32_t j = b - f.ring_rows;
    const std::uint64_t slot = f.comp_pos[std::size_t{f.ratio} * j + f.ratio - 1U] / f.ratio;
    std::uint32_t* kv = f.kv_cache + slot * final_kv_words;
    std::uint32_t* ix = f.idx_cache + slot * final_idx_words;
    std::uint32_t* q = f.packed + std::size_t{f.ring_rows} * final_ring_words + std::size_t{j} * (final_kv_words + final_idx_words);
    for (std::uint32_t i = threadIdx.x; i < final_kv_words + final_idx_words; i += blockDim.x) {
        std::uint32_t* e = i < final_kv_words ? kv + i : ix + (i - final_kv_words);
        if constexpr (Pack) q[i] = *e;
        else *e = q[i];
    }
}
// STRIX_DS41_PREFILL_O_A8_FUSED (read per call; default on, =0 off): the attention combine writes o's A8 operands
// (exact attention and ds41-attn-bf16flash-v1 layers)
bool prefill_o_a8_fused() {
    return strix::ds41::prefill_o_a8_fused_default();
}
// STRIX_DS41_PREFILL_O_LOW_A8_FUSED (read per call; default on, =0 off): o_a's dense calls write o_low's A8 operands for
// o_b (quantize_a8's bits) when their form owns whole 32-output groups; else the separate quantize_a8 as before
// STRIX_DS41_PREFILL_O_B_ONE (read per call; default on, =0 off): o_b's two K-halves (h0, then + h1) in one dense call
// (k_parts 2: one launch, h0 kept in registers), the bits of the two calls
bool prefill_o_b_one() {
    const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_O_B_ONE");
    return !(v && v[0] == '0');
}
// Experimental FP16 reduction order is limited to opt-in gfx1151 prefill.
bool k2_prefill_wmma() {
    if (!envcfg::flag("STRIX_DS41_K2_PREFILL_WMMA", false, EnvFlagMatch::exact)) return false;
    const auto& startup = pair_defaults::profile_resolution();
    if (startup.profile != strix::profile::Name::fast && !startup.is_turbo()) return false;
    int device = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
    const std::string_view arch(prop.gcnArchName);
    return arch.substr(0, arch.find(':')) == "gfx1151";
}
std::uint32_t k2_prefill_wanted() {
    return envcfg::number<std::uint32_t>("STRIX_DS41_K2_PREFILL_ROWS", k2_prefill_wmma() ? 2048U : 512U, 64U, 2048U);
}
std::uint32_t k2_prefill_rows(const PrefillOptions& o) {
    return std::min({k2_prefill_wanted(), o.moe_chunk_rows, o.max_rows ? o.max_rows : o.max_positions});
}

// Routed-MoE and window schedule (bitwise; read per call, defaults from the shared resolver deepseek41_pair_defaults):
// STRIX_DS41_PREFILL_MOE_PASS_WINDOW (default 1; 0 off): one MoE window per pass (ds41::moe_window_rows) up to
// STRIX_DS41_PREFILL_MOE_WINDOW_CAP rows (default 16384; =8192 the previous cap), instead of moe_chunk_rows windows (rows
// are independent in the MoE: the same bits; fewer expert reads per pass above 4,096 rows).
// STRIX_DS41_PREFILL_JOINT_LAYER (default 1; 0 off): the joint expert pass when the LAYER's rows are at most
// STRIX_DS41_PREFILL_JOINT_LAYER_ROWS (default 1024; ds41::moe_joint_layer), besides the prompt rule T <= joint_max_rows.
std::uint32_t split_threshold(const PrefillOptions& options) {
    if (const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_SPLIT_MIN_ROWS"); v != nullptr && *v != 0)
        return static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    return options.split_min_rows;
}

ds41::w4a4_cache::RowStorage prefill_row_storage(const PrefillOptions& o, std::size_t total, std::uint32_t split_min) {
    namespace gemm = ::strix::moe_core::expert_gemm;
    const bool split = o.world == 2U && o.row_split;
    // The constructor checks this mask against every borrowed bank before allocation.
    const bool external = o.first_layer < o.layers && o.layers <= o.hybrid_layers.size() &&
        std::all_of(o.hybrid_layers.begin() + o.first_layer, o.hybrid_layers.begin() + o.layers, [](bool on) { return on; });
    // A group fits one chunk (q/o) and each rank fits storage.local (including
    // window restarts). Member KV, candidate slots and draft seeds are separate.
    // Only full external coverage avoids the native MoE fallback for groups.
    const bool compact = split && (external ||
        (!o.group_members && !o.expert_tp && gemm::override_from_env() == gemm::Override::w4a4));
    return ds41::w4a4_cache::row_storage(total, o.window_rows, split_min, split, compact);
}

bool prefill_moe_pass_window() { return strix::envcfg::flag("STRIX_DS41_PREFILL_MOE_PASS_WINDOW", true, strix::EnvFlagMatch::exact); }
// ds41-attn-bf16flash-v1 layers: q_b writes q's BF16 image after RoPE (query_op of the shared flash core; same bits,
// half the q bytes). Default on (bitwise); STRIX_DS41_FAST_ATTN_Q16=0 keeps the FP32 q and the flash prologue.
bool prefill_flash_q16() {
    static const bool on = strix::envcfg::flag("STRIX_DS41_FAST_ATTN_Q16", true, strix::EnvFlagMatch::exact);
    return on;
}
// STRIX_MOE_EXPERT_GEMM=w4a4: the fewest total prompt rows of a layer (the run's row plan, the same on both ranks) at which
// that layer takes W4A4 (default 8192; 0: every layer with rows). Below it the layer keeps the A8 route and makes no step
// table and no encode: an encode of the held bank costs the same at any row count, the GEMM saving grows with the rows.
std::uint32_t w4a4_min_rows() { return strix::envcfg::number<std::uint32_t>("STRIX_DS41_W4A4_MIN_ROWS", 8192U, 0U, 1048576U); }
// STRIX_MOE_EXPERT_GEMM=w4a4: how many of a run's W4A4 layers (the first ones) keep their codes resident between prompts
// (w4a4::Routed, one buffer of the layer scratch's size each; bitwise: the same encoder writes them once and later
// prompts skip that encode). Default `auto` (unset or empty): every W4A4 layer. 0: every layer encodes into the one
// scratch, each prompt (the earlier route, same bits). N: at most N layers. Either way only as many as fit the free
// memory (device, clamped to the host MemAvailable) after the step tables, the scratch, the widest MoE window and a
// reserve (Impl::w4a4_cache_fit), so the cache never narrows a window; an admission short of memory frees the buffers
// before it would decline W4A4 (check_w4a4). Two ranks take the smaller count of the pair. Read only while W4A4 is
// active. kW4a4CacheAuto: `auto`.
inline constexpr std::uint32_t kW4a4CacheAuto = 0xFFFFFFFFU;
std::uint32_t w4a4_cache_layers() {
    const char* raw = strix::envcfg::text("STRIX_DS41_W4A4_CACHE_LAYERS");
    if (raw == nullptr || raw[0] == '\0' || std::string_view(raw) == "auto") return kW4a4CacheAuto;
    return strix::envcfg::number<std::uint32_t>("STRIX_DS41_W4A4_CACHE_LAYERS", 0U, 0U, 64U);
}
// STRIX_MOE_EXPERT_GEMM=w4a4: build the step tables of the W4A4 layers at load (default on; =0: each layer's first W4A4
// pass searches its table, the earlier route). Bitwise either way (Impl::prebuild_w4a4_steps). Read once, at load.
bool w4a4_steps_at_load() { return strix::envcfg::flag("STRIX_DS41_W4A4_STEPS_AT_LOAD", true, strix::EnvFlagMatch::exact); }
std::uint32_t prefill_moe_window_cap() { return strix::envcfg::number<std::uint32_t>("STRIX_DS41_PREFILL_MOE_WINDOW_CAP", 16384U, 1U, 65536U); }
bool prefill_joint_layer() { return strix::envcfg::flag("STRIX_DS41_PREFILL_JOINT_LAYER", true, strix::EnvFlagMatch::exact); }
std::uint32_t prefill_joint_layer_rows() { return strix::envcfg::number<std::uint32_t>("STRIX_DS41_PREFILL_JOINT_LAYER_ROWS", 1024U, 0U, 65536U); }
// Bounded replay policy ds41-decoder-replay-bounded-v1 (STRIX_DS41_DECODER_REPLAY = R rows, a multiple of 128; 0/unset off; set by the
// governed profile table): every decoder layer runs only its last R rows, window keys floored at the cut
// (ds41::plan_bounded_replay). STRIX_DS41_DECODER_REPLAY_ORACLE=1 (measurement only): the exact cone's rows with the same
// key floors, whose last-row logits and state equal the bounded run's bit for bit only without row-set dependent FAST
// levers. At R = 512, the FAST set with per-view Engram FP16 selection can change the final eight head rows.
// The bounded run therefore keeps every decoder row from the cut.
std::uint32_t prefill_decoder_replay_rows() { return strix::envcfg::number<std::uint32_t>("STRIX_DS41_DECODER_REPLAY", 0U, 0U, 65536U); }
bool prefill_decoder_replay_oracle() { return strix::envcfg::flag("STRIX_DS41_DECODER_REPLAY_ORACLE", false, strix::EnvFlagMatch::exact); }
// STRIX_DS41_PREFILL_KV16_REUSE (read per call; default on, =0 off): a sequence's BF16 mirror of the compressed KV
// entries is converted once per (KV source layer, entries) and reused by the layers that read that source, instead of
// once per reading layer (strix/ds41_kv16_mirror.hpp; launches only, the same mirror bytes)
bool prefill_kv16_reuse() { return strix::envcfg::flag("STRIX_DS41_PREFILL_KV16_REUSE", true, strix::EnvFlagMatch::exact); }
// STRIX_DS41_PREFILL_INDEX_SEGMENTS (read per call; default off, =1 on): the indexer of a chunk's windows in segment
// launches of up to four windows (strix/ds41_index_segments.hpp). The same index lists; the launches of a chunk overlap
// differently, so it stays opt-in until a device comparison.
bool prefill_index_segments() { return strix::envcfg::flag("STRIX_DS41_PREFILL_INDEX_SEGMENTS", false, strix::EnvFlagMatch::exact); }
bool prefill_o_low_a8_fused() {
    const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_O_LOW_A8_FUSED");
    return !(v && v[0] == '0');
}
// STRIX_DS41_PREFILL_HC_FUSE (read per call; default on, =0 off): the attention's hc expansion also computes the ffn
// site's mixes (one enqueue_hc_site, no re-read of the stream), and each site's collapse is read by its RMSNorm (no x
// round trip), and the ffn site reads the MoE canonical rank sum's three terms in place (no stored y); same kernels'
// arithmetic, same bits
bool prefill_hc_fuse() {
    const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_HC_FUSE");
    return !(v && v[0] == '0');
}
// STRIX_DS41_PREFILL_HC_COLLAPSE (read per call; default on with HC_FUSE, =0 off): that fused expansion also writes the
// next site's collapsed rows (the collapse uses the expansion's own pre), so the site's RMSNorm reads x instead of the
// 4-copy stream; same bits
bool prefill_hc_collapse() {
    return strix::ds41::prefill_hc_collapse_default();
}
// STRIX_DS41_PREFILL_FINAL_KV=all (default since P17.5: 8K prefill +1.8 %, bitwise) | none | <comma-separated layers>
bool prefill_final_kv(std::uint32_t layer) {
    static strix::lever_cache<std::vector<bool>> on_cache{[] {
        constexpr const char* key = "STRIX_DS41_PREFILL_FINAL_KV";
        return strix::ds41::exact_layer_switch(key, ::strix::envcfg::lookup_unrecorded(key));
    }};
    const std::vector<bool> on = on_cache.get();
    return layer < on.size() && on[layer];
}

}  // namespace

// run_group's plan of the pass (read by run_from through Impl::grp; nullptr = one sequence, the solo run): the members'
// concatenated rows (no padding rows: every member starts a new attention window, so a window never spans two members),
// the position of every concatenated row, and the route class forced on the pass (see DevicePrefill::route_class)
struct PrefillGroupPlan {
    std::vector<std::uint32_t> seg_row0, seg_rows;  // per member: its first concatenated row, its rows
    std::vector<std::uint64_t> pos;                 // per concatenated row: its position (its row in its member)
    bool split = false, joint = false;              // the members' class: row-split attention, joint MoE pass
    // [layer][site] of this rank: the members' common dense route (strix/ds41_dense_plan.hpp; none: no member runs it).
    // A site runs with it, never re-selected from the summed rows: dense_exact pins the exact kernels (the FAST form's
    // 128-row threshold would otherwise take summed short members), dense_fast leaves the selector (every member is at
    // or above the threshold, so is the sum), batch_exact keeps the batch kernel (q_b / o_a under dense_min_rows).
    // prompt_tile hands the explicit prompt tile its weight (every member has the tile's rows, so has the sum); any
    // other route withholds it, so summed members below the tile keep their solo route.
    std::vector<prefill_plan::DenseRoute> dense;
};

struct DevicePrefill::Impl : LayerTemps {
    PrefillOptions options;
    ds41::hip_routed_rot_lut::State routed_rot_lut;
    ds41::k2::Experts k2;  // the batch forward's trellis routed bank (STRIX_DS41_K2_EXPERTS)
    bool external_moe_only = false;
    std::size_t slot_offset = 0U;
    TargetModel model;
    Plan plan;
    std::unique_ptr<Mapped> file;
    std::map<std::string, const ManifestTensor*> tensors;
    std::map<std::string, Dev<std::uint8_t>> weights;
    std::shared_ptr<ds41::EngramRowReader> engram_reader;
    std::shared_ptr<ds41::LazyEngramRowReader> engram_reader_lazy;
    ds41::EngramRowReader* ensure_engram_reader() {
        if (!engram_reader && engram_reader_lazy) engram_reader = engram_reader_lazy->get();
        return engram_reader.get();
    }
    // the routed-expert MoE of every layer (one scratch; STRIX_DS41_PREFILL_MOE_PERSIST=0: one object per layer)
    bool moe_window_auto = false;
    std::unique_ptr<ds41::PrefillMoe> moe;
    std::unique_ptr<w4a4::Routed> w4a4_routed;  // STRIX_MOE_EXPERT_GEMM=w4a4 (FAST MoE): steps of the layers, scratch, plan
    // Two ranks: a D1 vote admitted W4A4 on both ranks (the switch, read once per process, the row threshold and the memory
    // of both; allocated after the vote, released when a vote declines). Until then a two-rank run declines it, so the
    // ranks never mix W4A4 and A8 halves.
    std::uint64_t w4a4_pair_mask = 0;
    std::uint32_t w4a4_pair_min_rows = 0;  // the voted STRIX_DS41_W4A4_MIN_ROWS of the pair
    std::uint64_t w4a4_pair_down = 0;      // the voted layers whose down stays A8 (":down" fallbacks, route kRouteGateUp)
    bool moe_persist = true;
    void* moe_tail = nullptr;
    std::uint64_t moe_tail_bytes = 0;
    // resumable runs (PrefillTask): the task whose run is in progress (its worker thread runs run_from and stops at the
    // unit boundaries), and a sequence left invalid by a cancelled task (extend refused until the next run)
    PrefillTask::State* task = nullptr;
    bool broken = false, cancel_broken = false;
    Dev<unsigned> half_wire_invalid;
    // STRIX_DS41_PREFILL_LEASE: who progresses the pair transport during a run, and the Channel kept between runs
    // (STRIX_DS41_PREFILL_LEASE_PERSIST; strix/deepseek41_prefill_lease.hpp)
    prefill_lease::Ledger<prefill_xport::Exchange> lease;
    // row_split all-gathers on the communication stream, overlapped with independent work (default;
    // STRIX_DS41_PREFILL_ASYNC_GATHER=0: synchronous exchanges on the main stream)
    bool async_gather = true;
    // row_split: per-row fields of one all-gather packed into one message (STRIX_DS41_PREFILL_PACK=0: one exchange per field)
    bool pack = true;
    // row_split: the peer rows' MoE half sums are written straight into the communicator's pinned send buffer and the
    // peer's are read straight from its receive buffer (no device<->host copy, which long MoE kernels on the main
    // stream would hold back until the own-row pass ends); one message per layer, sent while the own rows run.
    // Same kernels, same sum order: bitwise identical. Default on; STRIX_DS41_PREFILL_STAGED_HALF=0: the copy path.
    bool staged_half = false;
    // row_split with staged_half: the MoE input all-gather the same way (packed into the pinned send buffer right after
    // the router, crossing while the shared expert runs). Default on; STRIX_DS41_PREFILL_STAGED_GATHER=0: the copy path.
    bool staged_gather = false;
    // row_split, final entries: the first chunk's q_b runs before the host waits for the peer's entries (it reads only
    // this rank's rows), so the wait no longer leaves the GPU idle. Same kernel, same inputs: bitwise identical. Only
    // when the next unit boundary does not park (m.q is shared). Default on; STRIX_DS41_PREFILL_EARLY_QB=0: after.
    bool early_q_b = true;
    static constexpr std::uint32_t max_q_banks = 64U;
    std::uint32_t early_q_b_chunks = 1U, q_banks = 1U;
    bool staged_gather_allowed = true;  // not STRIX_DS41_PREFILL_STAGED_GATHER=0 (staged_gather also needs staged_half)
    PrefillOptions requested;           // the options the object was constructed with: the base apply_levers resolves from
    // sites run on the dense WMMA kernel instead of the batch kernel (STRIX_DS41_PREFILL_DENSE_SITES, comma list of
    // q_a, kv, q_b, o_a; default q_a,kv, faster on the dense kernel at 512 and 2048 rows; "none" = all on the batch
    // kernel; o_a: one dense call per o-group): both give the decode's bits
    bool dense_q_a = true, dense_kv = true, dense_q_b = false, dense_o_a = false;
    // STRIX_DS41_TRELLIS_PREFILL=1 (strix/ds41_prefill_trellis.hpp; default off, draft): the batch forward's trellis
    // sites bound in place of the Q8_0 tensors it never loaded (nullptr: the Q8_0 routes as before). Every call is
    // staged through this stream's workspace (enqueue_trellis_linear_staged: one library plan per site and row count).
    [[nodiscard]] const ds41::TrellisSite* trellis_site(const std::string& name) const {
        return options.trellis != nullptr ? options.trellis->site(name) : nullptr;
    }
    [[nodiscard]] const ds41::PrefillTrellisLayer* trellis_layer(std::uint32_t layer) const {
        return options.trellis != nullptr ? options.trellis->layer(layer) : nullptr;
    }
    Dev<float> tr_gate, tr_up, tr_act;  // trellis shared expert: kTrellisSharedRows rows of gate / up / activation (F32)
    static constexpr std::uint32_t kTrellisSharedRows = 256;
    // the prefill stream's workspace on the batch forward's trellis context, given back before the stream is destroyed
    struct TrellisLease {
        ds41::TrellisContext* context = nullptr;
        hipStream_t stream = nullptr;
        void release() noexcept {
            if (context != nullptr) context->release(stream);
            context = nullptr;
        }
        TrellisLease() = default;
        TrellisLease(const TrellisLease&) = delete;
        TrellisLease& operator=(const TrellisLease&) = delete;
        ~TrellisLease() { release(); }
    } trellis_lease;
    // set_dense_select: the selector forced on (auto form on every exact dense call, q_b / o_a dense; default on,
    // STRIX_DS41_DENSE_SELECT=0 off); env_* = loaded
    bool dense_select = false, env_dense_q_b = false, env_dense_o_a = false;
    // q_b / o_a take the dense kernel only from this many rows per call (STRIX_DS41_PREFILL_DENSE_MIN_ROWS, default 256:
    // the selector's per-site forms start there; smaller chunks, cone tails and extends stay on the batch kernel)
    std::uint32_t dense_min_rows = ds41::dense_geometry::kPolicy.dense_min_rows;
#ifdef STRIX_HAS_DS41_PREFILL_FP16_LT
    ds41::DenseFp16Cache dense_fp16;
#endif
    // projection bit (PrefillOptions::fp16_projections) of a layer's call of `rows` rows on the FP16 backend
    // policy ds41-decoder-replay-bounded-v1 pins the decoder layers (>= this) to the exact dense form, so a projection's
    // form never depends on the bound's row count: bounded run == full run with the window keys floored, bit for bit
    // (the FP16 form picks its form and hipBLASLt solution by rows). ~0: no pin (every other run).
    std::uint32_t exact_dense_from = 0xFFFFFFFFU;
    bool dense_exact = false;  // the op being enqueued is in a pinned layer (dense(): no FAST dense form)
    bool fp16_at(std::uint32_t bit, std::uint32_t layer, std::uint32_t rows) const {
        // FP16 output form: calls under 128 rows stay exact (hipBLASLt loses there: 64 x 8192 x 5120 0.46-0.51 vs 0.40 ms)
        return options.fp16_dense && (options.fp16_projections & bit) != 0U && layer >= options.approx_layer_first &&
               layer < options.approx_layer_end && layer < exact_dense_from &&
               rows >= std::max(options.fp16_min_rows, options.fp16_fast ? 128U : 0U);
    }
    // FP16 output form: the norms' FP16 activations (x for q_a / kv, qr for q_b), sized as x / qr on first use
    Dev<std::uint16_t> x16, qr16;
    bool fast_at(std::uint32_t bits, std::uint32_t layer) const {
        return options.fp16_dense && options.fp16_fast && (options.fp16_projections & bits) != 0U && layer >= options.approx_layer_first &&
               layer < options.approx_layer_end && layer < exact_dense_from;
    }
    bool fast_used = false;
    void fast(const ds41::Q8A8DensePrefillView* views, unsigned count, std::uint32_t rows, const std::uint16_t* a16, std::uint32_t a16_stride,
              const float* input_x, void* st, unsigned groups = 1) {
        (void)views, (void)count, (void)rows, (void)a16, (void)a16_stride, (void)input_x, (void)st, (void)groups;
#ifdef STRIX_HAS_DS41_PREFILL_FP16_LT
        dense_fp16.enqueue_fast(views, count, rows, a16, a16_stride, input_x, st, groups, options.fp16_wsplit);
        fast_used = true;
#else
        throw std::runtime_error("FP16 dense prefill requires the hipBLASLt backend");
#endif
    }
    bool bf16_at(std::uint32_t layer) const {
        return options.bf16_attention && layer >= options.approx_layer_first && layer < options.approx_layer_end;
    }
    bool fast_attn_at(std::uint32_t layer) const {
        return options.fast_attention && layer >= options.approx_layer_first && layer < options.approx_layer_end;
    }
    // prompt_weight: the Q8 FP16 prompt projection's tensor of a q_a / kv / q_b view, only where prompt_q8_at admits the
    // layer (else null: the view keeps its dense route)
    bool prompt_q8_at(std::uint32_t layer) const { return prompt_q8_f16_at(options, layer, exact_dense_from); }
    // the solo sequence's whole-prompt pin put the tile on every q_a / kv / q_b call of this layer (whatever its rows)
    bool prompt_tile_pinned(std::uint32_t layer) const {
        return prompt_seq.pin() == prefill_plan::PromptRoutePin::tile && prompt_q8_at(layer);
    }
    // true: the view's output A8 (a8_codes) was written. prompt_weight non-null: the call's route is the prompt tile,
    // pinned by the whole prompt (solo) or by every member's (group), so the tile takes it whatever its rows (min_rows 1;
    // each row is its own chain over K, so a short call's rows carry the bits the same rows have in a long one).
    bool dense(const ds41::Q8A8DensePrefillView& v, const float* input_x, void* st, bool fp16,
               const ManifestTensor* prompt_weight = nullptr) {
        (void)input_x;
        if (options.prompt_q8_f16 && !options.fp16_dense && !dense_exact && prompt_weight != nullptr && prompt_weight->ggml_type == 8U &&
            !v.exact && v.row_width == 0U && v.k_offset == 0U && v.k_parts == 1U && !v.accumulate && v.a8_codes == nullptr &&
            core::prompt_projection::try_q8_f16(
                {v.weight, input_x, v.out, v.width, v.count, v.rows, v.x_stride, v.out_stride}, st, 1U))
            return false;
        if (fp16) {
#ifdef STRIX_HAS_DS41_PREFILL_FP16_LT
            dense_fp16.enqueue(v,input_x,st,options.fp16_keep_a8);
            return false;
#else
            throw std::runtime_error("FP16 dense prefill requires the hipBLASLt backend");
#endif
        } else if ((dense_select && v.tall == 0U) || dense_exact) {
            auto w = v;
            if (dense_select && w.tall == 0U) w.tall = 1U;  // auto
            w.exact = w.exact || dense_exact;
            return ds41::enqueue_q8_0_a8_dense_prefill(w,st);
        }
        return ds41::enqueue_q8_0_a8_dense_prefill(v,st);
    }

    // ---- the route plan of a fresh solo run (strix/ds41_dense_plan.hpp), shared by the group pass and the bounded replay ----
    // The selectors as run_from applies them on a fresh solo run of `rows` rows: q_a / kv take the dense entry when
    // dense_q_a / dense_kv (any rows), q_b / o_a from dense_min_rows rows (dense_q_b / dense_o_a), o_b always; inside it the
    // FAST form (options.fast_dense, installed by run_from's execution precision scope for solo and group dispatch)
    // from STRIX_DS41_FAST_DENSE_MIN_ROWS rows. fast_supported
    // stays true: q8a8::supported does not depend on rows, so where a member's route is dense_fast the group's selector over
    // the summed rows decides as the member's did; claiming support can only split a group, never pin a member away from its
    // solo form. The FP16 backend (fp16_dense) is not planned: a group pass declines it. The explicit prompt tile
    // (prompt_q8_f16) is planned on q_a / kv / q_b from the WHOLE prompt's pin (prompt_route_of(rows): `rows` is the fresh
    // run's whole prompt), ahead of the FAST form as dense() runs it: a pinned prompt takes it on every call, windows below
    // the tile rows (q_b's attention chunks, cone tails, q_b under dense_min_rows) included; an unpinned prompt never.
    // Its shape refusals (q_b's RoPE image on flash layers, which runs first; a weight that is not Q8_0) are not
    // planned: they refuse a group call as they refuse the solo call, so claiming the tile there can only split a group.
    prefill_plan::DensePlan dense_plan(std::uint32_t rows) const {
        const auto& c = model.config;
        const bool split = distributed() && options.row_split && rows >= split_min_rows;
        const bool tp = distributed() && options.tp_attention && !split;
        const std::uint32_t ranks = distributed() ? 2U : 1U, OL = c.o_groups * c.o_lora_rank;
        std::vector<prefill_plan::DenseRule> rules(std::size_t{ranks} * ds41::kDenseSites);
        for (std::uint32_t r = 0; r < ranks; ++r)
            for (std::uint32_t site = 0; site < ds41::kDenseSites; ++site) {
                auto& u = rules[std::size_t{r} * ds41::kDenseSites + site];
                u.fast = options.fast_dense;
                u.fast_min_rows = ds41::fast_profile::dense_min_rows();
                u.prompt = DevicePrefill::prompt_route_of(options, rows) != 0U &&
                           (site == ds41::kDenseQa || site == ds41::kDenseKv || site == ds41::kDenseQb);
                switch (site) {
                case ds41::kDenseQa: u.dense = dense_q_a, u.k = c.hidden_size; break;
                case ds41::kDenseKv: u.dense = dense_kv, u.k = c.hidden_size; break;
                case ds41::kDenseQb: u.dense = dense_q_b, u.dense_min_rows = dense_min_rows, u.k = c.q_lora_rank; break;
                case ds41::kDenseOa: u.dense = dense_o_a, u.dense_min_rows = dense_min_rows, u.k = c.num_attention_heads * c.head_dim / c.o_groups; break;
                default:  // o_b: h0 + h1 (TP: this rank's K-half, the halves summed by the exchange)
                    u.k = OL / 2U, u.k_offset = tp ? r * (OL / 2U) : 0U, u.k_parts = tp ? 1U : 2U;
                    break;
                }
            }
        std::vector<ds41::DenseConeRows> cone;
        if (options.cone && options.layers == c.num_hidden_layers) {  // run_from's cone of a fresh run (no snapshot points)
            ds41::SuffixReplayGeometry g;
            g.layers = c.num_hidden_layers;
            g.draft_rows = options.draft_rows;
            const std::uint32_t W = options.window_rows;
            cone.resize(options.layers);
            for (const auto& pl : ds41::plan_suffix_replay(g, 0U, rows).layers) {
                if (pl.layer >= options.layers) continue;
                cone[pl.layer] = {static_cast<std::uint32_t>(pl.kv_begin / W * W), static_cast<std::uint32_t>(pl.out_begin / W * W)};
            }
        }
        ds41::DenseRunGeometry g;
        g.rows = rows, g.window_rows = options.window_rows, g.chunk_rows = options.chunk_rows, g.world = ranks, g.split = split;
        g.layers = options.layers, g.cone = cone;
        return ds41::plan_dense(g, rules);
    }
    // route_class bits 8..15 per member rows 1..group_rows: the interned signature of dense_plan(rows); rebuilt when a
    // selector changes (set_precision_for_new_sequence, set_dense_select)
    std::vector<std::uint32_t> dense_class;
    void rebuild_dense_classes() {
        dense_class.assign(group.empty() ? 0U : std::size_t{options.group_rows} + 1U, DevicePrefill::kSoloRouteClass);
        prefill_plan::DenseClassTable table;
        for (std::uint32_t rows = 1; rows < dense_class.size(); ++rows) {
            if (options.chunk_rows != 0U && rows > options.chunk_rows) continue;  // no complete plan: solo only
            const auto id = table.intern(prefill_plan::signature(dense_plan(rows)));
            if (id < 256U) dense_class[rows] = id << 8;
        }
    }

    // row_split MoE: PrefillMoe::enqueue_half_joint (one route build and expert pass over the peer's and this rank's
    // rows; opt-in, STRIX_DS41_PREFILL_JOINT=1. Default: two passes, peer rows first; P11: joint -4 % at 2K, 0 at 16K)
    bool moe_joint = false, wide_joint = false;
    // stream_experts: the rank's slice (offset, bytes) of every layer's routed-expert tensors, two layer slots and the
    // thread filling the next one
    std::filesystem::path gguf;
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> expert_extent;
    struct ExpertSlot {
        std::map<std::string, Dev<std::uint8_t>> kinds;  // "gate" / "up" / "down"
        std::atomic<std::int32_t> layer{-1};  // written by the prefetch thread
    };
    ExpertSlot slots[2];
    std::thread prefetch;
    std::exception_ptr prefetch_error;
    double expert_read_seconds = 0.0, expert_wait_seconds = 0.0;
    hipStream_t stream = nullptr;
    double load_seconds = 0.0;
    std::uint32_t expert_first = 0, expert_end = 0;
    bool expert_tp = false;  // PrefillOptions::expert_tp: every expert's K-half parts (ds41-expert-tp2-i1152-v1)
    ds41::VocabSlice head_slice{};
    std::array<ds41::attn::LayerAttention, 40> roles{};
    std::uint32_t rows_done = 0;  // rows of the sequence so far (every run)
    std::uint32_t d1_piece_total = 0;  // nonzero only between consecutive voted pieces
    std::unique_ptr<ds41::EngramHasher> hasher;   // the sequence's Engram history (extend continues it)
    // Per-run setup kept across runs (same bits; STRIX_DS41_PREFILL_OVERLAP=0: the previous per-run form): the dense-site
    // routes by (rows, groups), the token ids on the device, a pinned buffer the Engram rows are read into (on a thread,
    // while the layers before the first Engram layer run; no stream synchronisation per Engram layer).
    bool overlap = true;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::unique_ptr<DeviceSiteRoutes>> route_cache;
    Dev<std::uint32_t> dtokens;
    std::uint8_t* engram_pinned = nullptr;
    std::size_t engram_pinned_bytes = 0;
    // Engram lookahead (set_engram_lookahead, STRIX_DS41_ENGRAM_LOOKAHEAD default on, =0 off): the next run's tokens,
    // and the thread that reads this rank's rows of them into the reader's payload cache after this run's own read.
    std::vector<std::uint32_t> engram_next;
    // decoder deferral (set_decoder_deferral): the next run's continuation rows (0: none), and whether the last run left
    // the decoder state for its continuation to complete (the state accessors refuse until then)
    std::uint32_t defer_next = 0;
    bool state_incomplete = false;
    std::vector<ds41::EngramRowRequest> engram_ahead_requests;
    std::vector<std::uint8_t> engram_ahead_out;
    std::thread engram_ahead;
    struct ProjectionCache {
        Dev<float> output, input;
        Dev<std::uint8_t> rows;
        Dev<std::uint16_t> tile;
        std::uint8_t* pinned = nullptr;
        std::atomic<bool> ready{false};
        ds41::EngramOverlap pending;
        ~ProjectionCache() { if (pinned) (void)strix::host_pin::release(pinned); }
    };
    std::unique_ptr<ProjectionCache> engram_projection;
    void join_engram_ahead() {
        if (engram_ahead.joinable()) engram_ahead.join();
    }
    // world 2 with row_split: runs of fewer rows than this take the tensor-parallel form instead (same bits)
    std::uint32_t split_min_rows = 0;
    // row_split MoE: runs of at most this many rows take the joint expert pass (one read of the expert half per layer
    // instead of two; same bits). 0: only STRIX_DS41_PREFILL_JOINT=1.
    std::uint32_t joint_max_rows = 0;

    // attention state per layer: ring, the KV sources' caches, the ratio-2 carry (ping-pong), the index sources'
    // selections for every row of the prompt
    struct LayerState {
        Dev<std::uint8_t> ring, kv_cache, idx_cache;
        Dev<float> carry[2];
        Dev<std::uint32_t> carry_valid[2];
        int carry_cur = 0;
        Dev<std::uint32_t> idx, idx_count;  // [rows][topk], [rows]
    };
    std::vector<LayerState> attn;
    // Candidate pool (ds41_prefill_budget.hpp CandidateTable): one slot per window THIS RANK computes in a run (its local
    // window number), each window_rows rows of candidate bits (one bit per block, strix/attn/candidate_bits.hpp)
    Dev<std::uint32_t> candidates;
    std::size_t cand_window_words = 0, cand_slots = 0;
    // The window ring of the layer being run, one slot per position (capacity max_positions + window_rows): every
    // window K/V of the layer is written before its attention windows, which then depend only on the layer's caches and
    // run on several lanes. Its live window goes to the layer's decode ring at the end.
    Dev<std::uint8_t> prefill_ring;
    // ds41-attn-bf16flash-v1: BF16 mirrors of the ring (per entry, as written) and of the layer's compressed cache
    Dev<std::uint16_t> ring16, kv16;
    ds41::Kv16Mirror kv16_held;  // what kv16 holds (never the per-layer ring16)
    // ds41-attn-bf16flash-v1: the flash calls' partials, chunk_rows x kHeads x (2 + kHeadDim) (one slot per row and head;
    // a call covers a run of a chunk's windows, ds41_flash_runs.hpp)
    Dev<float> flash_partial;
    Dev<std::uint64_t> restore_pos;  // absolute positions of an imported D1 window, rebuilt once per suffix
    bool flash_run = false;   // fresh prompt, or an admitted D1 suffix that also mirrors the restored history
    bool flash_attn_at(std::uint32_t layer) const {
        if (!flash_run || !options.fast_attention_flash || !fast_attn_at(layer)) return false;
        if (ring16.p == nullptr) throw std::logic_error("ds41-attn-bf16flash-v1: missing ring mirror");
        return true;
    }
    std::uint32_t prefill_capacity = 0;
    // the smallest non-zero compression ratio of the layers (0: none)
    std::uint32_t min_ratio() const {
        std::uint32_t ratio = 0;
        for (const auto& role : roles) if (role.ratio != 0U && (ratio == 0U || role.ratio < ratio)) ratio = role.ratio;
        return ratio;
    }
    // Only run_group requests member mirrors. Keep them for later passes.
    void prepare_flash_mirrors(unsigned members = 0) {
        const std::uint32_t ratio = min_ratio();
        const auto make = [&](std::uint32_t capacity, std::size_t compressed_rows, Dev<std::uint16_t>& ring16_out,
                              Dev<std::uint16_t>& kv16_out) {
            if (ring16_out.p != nullptr) return;
            const std::size_t rows = std::max(compressed_rows, std::size_t{capacity} - options.window_rows - ds41::attn::kWindow);
            Dev<std::uint16_t> ring(std::size_t{capacity} * ds41::attn::kHeadDim);
            Dev<std::uint16_t> compressed_mirror(ratio != 0U ? (rows / ratio + 1U) * ds41::attn::kHeadDim : 0U);
            ring.zero(stream);
            ring16_out = std::move(ring);
            kv16_out = std::move(compressed_mirror);
        };
        make(prefill_capacity, options.max_positions, ring16, kv16);
        for (unsigned i = 0; i < members; ++i) {
            auto& sq = group[i];
            make(sq.prefill_capacity, 0U, sq.ring16, sq.kv16);
        }
        // The flash runs join on the main stream before attention hc_post.
        // External and transient native routes leave the other residual idle here.
        const auto flash_partial_elems = std::size_t{options.chunk_rows} * ds41::attn::kHeads * (2U + ds41::attn::kHeadDim);
        bool borrow = external_moe_only;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        borrow |= options.native && options.native->prompt_experts();
#endif
        if (!flash_partial.p && (!borrow || flash_partial_elems > std::min(streams[0].n, streams[1].n)))
            flash_partial = Dev<float>(flash_partial_elems);
    }
    // Group pass (run_group; PrefillOptions::group_members > 0): one sequence state per member beside the full-size one
    // above (attn / prefill_ring / rows_done / local_rows_done / last_row_local are the solo sequence's), sized for
    // group_rows positions: the same per-layer state, the window ring by position slot, the rows of the member and the
    // ones this rank computed. Member i of the last run_group.
    struct SeqState {
        std::vector<LayerState> attn;
        Dev<std::uint8_t> prefill_ring;
        Dev<std::uint16_t> ring16, kv16;  // ds41-attn-bf16flash-v1: the member's BF16 mirrors (prepare_flash_mirrors)
        ds41::Kv16Mirror kv16_held;       // what kv16 holds
        std::uint32_t prefill_capacity = 0;
        std::uint32_t rows_done = 0, local_rows_done = 0;
        bool last_row_local = true;
        // draft seed of the member (draft_rows): the input streams of the last three layers, [seed_rows][hc][hidden] each
        Dev<float> seed[3];
        std::uint32_t seed_rows = 0, seed_first = 0;
    };
    std::vector<SeqState> group;
    std::uint32_t group_used = 0;               // members of the last run_group (0: none)
    bool solo_discarded = false;                // run_group dropped the single sequence: export_state() refuses until run / import
    const PrefillGroupPlan* grp = nullptr;      // set by run_group around its run_from
    // the explicit prompt tile's whole-prompt route pin of the solo sequence (strix/prefill_dense_plan.hpp): resolved by
    // run_from from the declared prompt (set_prompt_rows) or the fresh run's rows, kept by its continuations, restored
    // by import_state from AttentionState::prompt_route and recorded by export_state*
    prefill_plan::PromptRouteSequence prompt_seq;
    std::vector<PrefillResult> group_results;   // filled by the head of a group pass
    // group scratch: the members' last rows (head), their logits blocks, argmax candidates, seed rows of every member
    Dev<float> gh, gh_peer, gl_own, gl_other, gdeltas;
    Dev<std::int8_t> gcodes;
    Dev<std::int32_t> gsums;
    Dev<ds41::ArgmaxCandidate> gpartial, gcand_own, gcand_other, gcand0, gcand1, gbest;
    // Capture packed local rows here until the final layer, then reorder in place via idle q/o.
    Dev<float> group_seed[3];
    bool group_seed_borrowed = false;
    // Every row-count threshold of a fresh run that can change its bits (route_class): bit 0 the row-split attention
    // (world 2: rows >= split_min_rows), bit 1 the joint MoE pass (rows <= joint_max_rows or STRIX_DS41_PREFILL_JOINT=1),
    // bit 2 a call of at least dense_min_rows rows (the q_b / o_a dense kernels)
    // in-run snapshots (set_snapshot_points): the points of the next run, those of the last run and their rings
    // (point-major, one ring_capacity ring per layer)
    std::vector<std::uint32_t> snap_next, snap_points;
    bool capture_next = true;
    std::size_t captured_points = 0;
    std::vector<Dev<std::uint8_t>> snap_rings;
    // a stream and the scratch of one attention window per lane
    struct Lane {
        hipStream_t stream = nullptr;
        hipEvent_t done = nullptr;
        Dev<float> index_scores, attn_partial;
        Dev<std::uint32_t> attn_tickets;  // W x kAttnGroupCount, zero between calls (the last chunk block combines)
        Dev<std::uint32_t> select_keys;
        Dev<std::uint8_t> index_qprep;
    };
    std::vector<Lane> lanes;
    hipEvent_t chunk_ready = nullptr;
    hipEvent_t index_ready = nullptr;  // STRIX_DS41_PREFILL_INDEX_SEGMENTS: a chunk's index lists are written
    // world 2: the stream the MoE half sums are staged and received on, and the events ordering it with the main one
    hipStream_t comm_stream = nullptr;
    hipEvent_t half_ready[2] = {nullptr, nullptr}, half_received = nullptr;
    // row_split: producers of the gathered rows (K/V, MoE input) and their arrival, on the communication stream
    hipEvent_t gather_ready = nullptr, gathered = nullptr;
    Dev<std::uint64_t> pos64;
    Dev<::strix::attn::RopeFreqs32> frequencies;
    ds41::attn::RopeRows rope_window, rope_comp, rope_group;
    // The local view uses positions in rank order, including window restarts.
    Dev<std::uint64_t> lpos64;
    Dev<std::uint64_t> ppos64;  // row_split: the positions of the peer's local rows (STRIX_DS41_PREFILL_FINAL_KV)
    ds41::attn::RopeRows lrope_window, lrope_comp, lrope_group;
    // row_split: the peer's rows received (K/V for the ring and the compressor, MoE input), the peer's half sums of
    // this rank's rows, the last row's head input
    Dev<float> peer_xdeltas, peer_route_w, h_peer;
    Dev<std::int8_t> peer_xcodes;
    Dev<std::uint32_t> peer_ids;
    std::uint32_t local_rows_done = 0;
    bool last_row_local = true;
    // draft_rows: this rank's seed rows per captured layer (compact, local order), the peer's, and all in position order
    Dev<float> seed_local[3], seed_peer[3], seed[3];
    std::uint32_t seed_rows = 0, seed_first = 0;
    // row buffers (max_positions rows unless noted)
    Dev<float> streams[2];
    Dev<std::uint16_t> router_image;
    Dev<unsigned> router_flags, router_overflow, projection_flags;
    std::vector<ds41::RouterImage> router_layers;
    const ds41::fast_profile::DraftArms arms = ds41::fast_profile::draft_arms();
    std::size_t projection_rows{}, router_rows{}, router_stride{};

    bool prepare_draft_images() {
        try {
            // Publish only complete images. A declined vote can retry on a later request.
            Dev<unsigned> projection;
            if (arms.want_proj_wmma && !projection_flags.p) projection = Dev<unsigned>(projection_rows);
            if (arms.want_router_wmma && router_layers.empty()) {
                Dev<std::uint16_t> image(router_stride * options.layers);
                Dev<unsigned> overflow(options.layers), flags(router_rows);
                std::vector<ds41::RouterImage> views;
                views.reserve(options.layers);
                for (unsigned l = 0; l < options.layers; ++l)
                    views.push_back({image.p + l * router_stride, overflow.p + l});
                router_image = std::move(image);
                router_overflow = std::move(overflow);
                router_flags = std::move(flags);
                router_layers = std::move(views);
            }
            if (projection.p) projection_flags = std::move(projection);
            return true;
        } catch (const std::runtime_error&) {
            clear_allocation_error();
        } catch (const std::bad_alloc&) {
        }
        return false;
    }
    int cur = 0;
    bool identity_pre = true;
    Dev<ds41::HcMix> mix_attn, mix_ffn;
    Dev<float> mix_partial;
    Dev<std::uint32_t> hc_counters;  // enqueue_hc_site's counters, back at zero after every launch
    Dev<float> x, y, route_w;
    Dev<std::int8_t> xcodes;
    Dev<float> xdeltas;
    Dev<std::int32_t> xsums;
    Dev<std::uint32_t> ids;
    Dev<std::uint8_t> image_rows;
    // Embedding rows (set_embed_rows): the splice of the next run, the one of the run in progress, the device staging of
    // its rows (grown on demand, never beyond max_rows rows) and whether image_rows holds a flag of an earlier run.
    strix::session::EmbedSplice embed_next, embed_run;
    Dev<std::uint16_t> embed_stage;
    bool image_rows_set = false;
    const unsigned fast_shared_min_rows = ds41::fast_profile::dense_min_rows();
    // head (last row)
    Dev<float> h, logits, quality_h, quality_logits;
    Dev<std::uint64_t> trace_hash;
    Dev<std::int8_t> quality_codes;
    Dev<float> quality_deltas;
    Dev<std::int32_t> quality_sums;
    Dev<std::int8_t> hcodes;
    Dev<float> hdeltas;
    Dev<std::int32_t> hsums;
    Dev<ds41::ArgmaxCandidate> partial, cand0, cand1, best, cand_own, cand_other;

    // The per-object switches that change no allocation and no weight layout, resolved from the CURRENT environment and the
    // requested options: the constructor and DevicePrefill::apply_levers both call this (one resolver, one set of defaults).
    // Not here (they size buffers or select what is loaded; reload): EXPERT_TP, WINDOW, SLABS, OVERLAY, STAGED_HALF, MEM_GUARD.
    void resolve_levers(PrefillOptions& opts, const PrefillOptions& req) {
        DevicePrefill::resolve_option_levers(opts, req);  // the PrefillOptions part (header: shared with the serve)
        const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_MOE_PERSIST");
        moe_persist = !(v != nullptr && v[0] == '0');
        v = ::strix::levers::raw("STRIX_DS41_PREFILL_ASYNC_GATHER");
        async_gather = !(v != nullptr && v[0] == '0');
        v = ::strix::levers::raw("STRIX_DS41_PREFILL_PACK");
        pack = !(v != nullptr && v[0] == '0');
        v = ::strix::levers::raw("STRIX_DS41_PREFILL_JOINT");
        moe_joint = v != nullptr && v[0] == '1';
        v = ::strix::levers::raw("STRIX_DS41_PREFILL_OVERLAP");
        overlap = !(v != nullptr && v[0] == '0');
        split_min_rows = split_threshold(req);
        joint_max_rows = req.joint_max_rows;
        // Allow narrow joint layers on external banks without
        // overriding the D1 admission contract for ordinary MoE windows.
        wide_joint = (req.hybrid_banks || req.k2_experts) && req.joint_max_rows == PrefillOptions{}.joint_max_rows &&
                     !::strix::levers::raw("STRIX_DS41_PREFILL_JOINT") &&
                     !::strix::levers::raw("STRIX_DS41_PREFILL_JOINT_MAX_ROWS");
        if (v = ::strix::levers::raw("STRIX_DS41_PREFILL_JOINT_MAX_ROWS"); v != nullptr && *v != 0)
            joint_max_rows = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
        dense_q_a = true, dense_kv = true, dense_q_b = false, dense_o_a = false;  // the member defaults
        dense_min_rows = ds41::dense_geometry::kPolicy.dense_min_rows;
        if (v = ::strix::levers::raw("STRIX_DS41_PREFILL_DENSE_SITES"); v != nullptr) {
            const std::string list = std::string(",") + v + ",";
            dense_q_a = list.find(",q_a,") != std::string::npos;
            dense_kv = list.find(",kv,") != std::string::npos;
            dense_q_b = list.find(",q_b,") != std::string::npos;
            dense_o_a = list.find(",o_a,") != std::string::npos;
        }
        if (v = ::strix::levers::raw("STRIX_DS41_PREFILL_DENSE_MIN_ROWS"); v != nullptr && *v != 0) dense_min_rows = static_cast<std::uint32_t>(std::stoul(v));
        env_dense_q_b = dense_q_b;
        env_dense_o_a = dense_o_a;
        // the exact dense selector is the default (bitwise EQUAL, 2K -5.5 % / 8K -5.1 % TTFT);
        // STRIX_DS41_DENSE_SELECT=0 = the loaded configuration above (STRIX_DS41_DENSE_TALL / PREFILL_DENSE_SITES)
        dense_select = false;
        if (v = ::strix::levers::raw("STRIX_DS41_DENSE_SELECT"); !(v != nullptr && v[0] == '0' && v[1] == 0)) {
            dense_select = true;
            dense_q_b = true;
            dense_o_a = true;
        }
        // row_split exchanges only: STAGED_GATHER (also needs staged_half, which the constructor decides) and EARLY_QB
        v = ::strix::levers::raw("STRIX_DS41_PREFILL_STAGED_GATHER");
        staged_gather_allowed = !(v != nullptr && v[0] == '0');
        staged_gather = staged_half && staged_gather_allowed;
        early_q_b_chunks = 1U;
        if (opts.row_split) {
            v = ::strix::levers::raw("STRIX_DS41_PREFILL_EARLY_QB");
            if (v && *v) {
                const char* end = v + std::strlen(v);
                const auto parsed = std::from_chars(v, end, early_q_b_chunks);
                if (parsed.ec != std::errc{} || parsed.ptr != end || early_q_b_chunks > max_q_banks)
                    throw std::invalid_argument("STRIX_DS41_PREFILL_EARLY_QB must be between 0 and 64");
            }
        }
        early_q_b = early_q_b_chunks != 0U;
    }
    [[nodiscard]] bool distributed() const noexcept { return options.world == 2U; }
    // Total prompt rows of each layer for a fresh run of T rows as the run plans them (the cone's plan, rounded down to
    // the window; every row without the cone): the same numbers on both ranks. A run that also bounds its decoder replay
    // or defers its decoder runs fewer rows (never more, in-run snapshot points aside).
    [[nodiscard]] std::vector<std::uint32_t> planned_layer_rows(std::uint32_t T) const {
        const auto& c = model.config;
        std::vector<std::uint32_t> r(options.layers, T);
        if (options.cone && options.layers == c.num_hidden_layers) {
            ds41::SuffixReplayGeometry g;
            g.layers = c.num_hidden_layers;
            g.draft_rows = options.draft_rows;
            const std::uint32_t W = options.window_rows;
            for (const auto& pl : ds41::plan_suffix_replay(g, 0U, T).layers)
                if (pl.layer < options.layers) r[pl.layer] = T - static_cast<std::uint32_t>(pl.out_begin / W * W);
        }
        return r;
    }
    [[nodiscard]] unsigned w4a4_rank_rows(unsigned rows, unsigned rank) const {
        if (!distributed() || !options.row_split || rows < split_min_rows) return rows;
        const auto w = options.window_rows;
        const auto first = rows / (2U * w) * w + std::min(w, rows % (2U * w));
        return rank == 0U ? first : rows - first;
    }
    [[nodiscard]] std::size_t engram_requests(unsigned local_rows) const {
        const auto& e = model.engram;
        const auto active = std::count_if(e.layer_ids.begin(), e.layer_ids.end(), [&](auto l) { return l < options.layers; });
        return std::size_t{local_rows} * static_cast<std::size_t>(active) * e.rows_per_token();
    }
    // run_from builds the global hashes, local read requests and their row
    // payload after admission. The pinned payload survives across requests.
    [[nodiscard]] std::uint64_t pending_engram_bytes(unsigned rows) const {
        const auto& e = model.engram;
        const auto hash_count = (std::uint64_t{rows} + 1U) * e.layer_ids.size() * e.rows_per_token();
        const auto requests = engram_requests(w4a4_rank_rows(rows, options.rank));
        const auto payload = requests * ds41::engram_row_bytes;
        const auto held = overlap ? engram_pinned_bytes : 0U;  // released before a larger allocation
        using ds41::w4a4_cache::allocation_charge;
        return allocation_charge(hash_count * sizeof(std::uint64_t)) + allocation_charge(requests * sizeof(ds41::EngramRowRequest)) +
               allocation_charge(payload > held ? payload - held : 0U);
    }
    // Rank zero owns the first alternating attention window, hence the larger pass.
    [[nodiscard]] unsigned w4a4_capacity(unsigned rows) const {
        rows = w4a4_rank_rows(rows, 0U);
        const auto limit = 65535U / options.chunk_rows * options.chunk_rows;
        return std::min(limit, ds41::bounded_moe_window_rows(options.moe_chunk_rows, options.chunk_rows, rows,
            prefill_moe_window_cap(), prefill_moe_pass_window() && moe_window_auto, 0U));
    }
    // The MoE geometry and addresses are available before the vote. For streamed
    // experts these are the two fixed slot addresses. Only dispatch reads them.
    [[nodiscard]] ds41::PrefillMoeWeights moe_weights(unsigned layer) const {
        const auto& c = model.config;
        const auto weight = [&](const std::string& kind) -> const std::uint8_t* {
            if (options.stream_experts) return slots[layer % 2U].kinds.at(kind).p;
            return dev("blk." + std::to_string(layer) + "." + expert_kind_tensor(kind));
        };
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (options.native) return options.native->weights(layer, static_cast<float>(c.swiglu_limit));
#endif
        ds41::PrefillMoeWeights w;
        w.external_slots = routed_rot_lut.replaces(layer) || k2.replaces(layer);
        if (!w.external_slots) {
            w.gate = weight("gate");
            w.up = weight("up");
            w.down = weight("down");
        }
        w.hidden = c.hidden_size;
        w.inter = expert_tp ? ds41::expert_tp::half : c.moe_intermediate_size;
        w.down_width = expert_tp ? (ds41::expert_tp::half + 255U) / 256U * 256U : 0U;
        w.gate_row_bytes = row_bytes(ds41::WeightFormat::iq2_xxs, w.hidden);
        w.down_row_bytes = expert_tp ? ds41::expert_tp::down_row_bytes : row_bytes(ds41::WeightFormat::q2_k, w.inter);
        w.limit = static_cast<float>(c.swiglu_limit);
        return w;
    }
    [[nodiscard]] std::unique_ptr<ds41::PrefillMoe> make_moe_scratch(const ds41::PrefillMoeWeights& w, unsigned rows,
                                                                    std::uint64_t prefix = 0U) const {
        const auto& c = model.config;
        return std::make_unique<ds41::PrefillMoe>(w, c.num_experts_per_tok, c.n_routed_experts,
            expert_tp ? c.n_routed_experts : plan.expert_split, rows, expert_first, expert_end, prefix, external_moe_only, moe_tail, moe_tail_bytes);
    }
    [[nodiscard]] unsigned w4a4_inter() const noexcept { return expert_tp ? ds41::expert_tp::half : w4a4::kInter; }
    [[nodiscard]] unsigned w4a4_down_width() const noexcept {
        return expert_tp ? (ds41::expert_tp::half + 255U) / 256U * 256U : 0U;
    }
    [[nodiscard]] ds41::w4a4_cache::MoeStorage moe_storage() const {
        if (!moe || !moe_persist) return {};
        return {moe->chunk_rows(), moe->slot_workspace_bytes(), moe->has_joint()};
    }
    // keep_steps: a decline not caused by memory keeps the step tables (Routed::release).
    void release_w4a4(bool keep_steps = false) {
        if (!w4a4_routed) return;
        w4a4_routed->release(stream, keep_steps);
        if (moe && moe->slot_workspace_bytes() > ds41::prefill_moe_layout(moe->chunk_rows(), w4a4::kTopK,
                expert_end - expert_first, w4a4::kHidden, w4a4_inter(), 0U).o_raw)
            moe.reset();  // return an enlarged workspace too, after the stream wait
    }
    // A readable host snapshot and a positive integrated-device query are
    // both required to use the UMA floor. The two free readings are limits
    // on the same allocation, including after the peer vote.
    [[nodiscard]] static std::optional<ds41::w4a4_cache::Memory> w4a4_memory() {
        std::size_t free = 0, total = 0;
        int device = 0, integrated = 0;
        const auto query = [](auto status) {
            if (status == hipSuccess) return true;
            // Do not leak a failed query into the fallback's launch check, or
            // discard an unrelated error on the calling thread.
            if (const auto last = hipGetLastError(); last != status) check(last, "W4A4 memory query");
            return false;
        };
        if (!query(hipMemGetInfo(&free, &total)) || !query(hipGetDevice(&device))) return std::nullopt;
        const bool uma = query(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device)) && integrated != 0;
        return ds41::w4a4_cache::Memory{free, total, ::strix::host_memory::read_meminfo(), uma};
    }
    static constexpr auto kSharedElements = std::size_t{ds41::dense_geometry::kPolicy.shared_fast_rows} * w4a4::kInter;
    static constexpr auto kSharedCharge = ds41::w4a4_cache::allocation_charge(kSharedElements * sizeof(float) + 256U);
    [[nodiscard]] std::uint64_t pending_shared_bytes() const {
        if (sh_gate.n >= kSharedElements && sh_up.n >= kSharedElements) return 0U;
        return 2U * kSharedCharge;
    }
    [[nodiscard]] std::uint64_t pending_moe_bytes(unsigned rows) const {
        const unsigned inter = w4a4_inter();
        return moe_storage().pending(rows, w4a4::pass_bytes(rows, inter), expert_end - expert_first,
                                     w4a4::kTopK, w4a4::kHidden, inter, distributed() && options.row_split,
                                     w4a4_down_width());
    }
    [[nodiscard]] std::string check_w4a4(const std::vector<std::uint8_t>& mask, unsigned prompt_rows,
                                         ds41::w4a4_cache::Window& window, bool allow_trim = true) {
        namespace cache = ds41::w4a4_cache;
        const auto bits = cache::layer_bits(mask);
        if (!bits) return cache::kNoLayers;
        if (!w4a4_routed) w4a4_routed = std::make_unique<w4a4::Routed>(expert_first, expert_end, model.config.num_hidden_layers, w4a4_inter());
        w4a4_routed->select(bits, cache::down_a8_bits(mask), stream);
        const auto widest = w4a4_capacity(prompt_rows);
        const auto steps = w4a4_routed->steps();
        const auto staging = pending_engram_bytes(prompt_rows);
        const auto later = pending_shared_bytes() + staging;
        const auto fixed = w4a4_routed->missing_bytes() + later;
        const auto pending = [&](unsigned rows) { return pending_moe_bytes(rows); };
        std::optional<cache::Memory> mem;
        do {
            mem = w4a4_memory();
            if (!mem) return cache::kMemoryQuery;
            window = mem->above_floor() ? cache::plan_window(options.moe_chunk_rows, options.chunk_rows, widest,
                mem->available(), fixed, steps, pending) : cache::Window{};
            if (window.rows == widest && window.tables == steps.selected) break;
            // Do not trade a pass window or a step table for old codes.
        } while (w4a4_routed->evict_cache(stream) != 0U);
        // Try the complete image first, including after evicting optional
        // codes. Only a single split sequence can lend the inactive residual
        // to an expert stripe. The width is local, like the table layout.
        const auto spare = std::min(streams[0].n, streams[1].n) * sizeof(float);
        const auto stripe = distributed() && options.row_split && !options.group_members
            ? w4a4_routed->stripe_width(spare) : 0U;
        const auto tight = w4a4_routed->missing_bytes(stripe) + later;
        if (window.rows < std::min(options.moe_chunk_rows, widest) && mem->above_floor() && stripe && tight < fixed) {
            // Prefer a complete image across two buffers to re-encoding
            // every chunk. The smaller allocation covers only the tail.
            if (stripe < expert_end - expert_first) {
                const auto split = w4a4_routed->missing_bytes(stripe, true) + later;
                auto two = cache::plan_window(options.moe_chunk_rows, options.chunk_rows, widest,
                                               mem->available(), split, steps, pending);
                if (two.rows > window.rows) {
                    two.stripe = stripe;
                    two.keep_tail = true;
                    window = two;
                }
            }
            if (!window.rows) {
                window = cache::plan_window(options.moe_chunk_rows, options.chunk_rows, widest,
                                            mem->available(), tight, steps, pending);
                if (window.rows) window.stripe = stripe;
            }
        }
        const auto chunk = std::min(options.chunk_rows, widest);
        if (!window.rows && steps.held && mem->above_floor()) {
            // Optional codes are gone. Reclaim private steps for a larger
            // prompt before dropping the whole layout. Read both counters
            // again after each release. At most one trim, then a cold retry.
            const auto need = tight + pending(chunk);
            if (!allow_trim || need <= mem->available() || !w4a4_routed->trim_steps(need - mem->available(), stream))
                release_w4a4();
            return check_w4a4(mask, prompt_rows, window, false);
        }
        if (!window.rows && moe && moe_persist && !steps.held) {
            // A preceding A8 prompt may own an incompatible or oversized
            // arena. Release it only if a cold minimum could then fit.
            // Re-read both counters after the wait and free. This retry
            // cannot repeat because it enters with no MoE allocation.
            const auto held = moe->scratch_bytes() + (moe->has_joint()
                ? ds41::prefill_joint_layout(moe->chunk_rows(), w4a4::kTopK, w4a4::kHidden).bytes : 0U);
            const unsigned inter = w4a4_inter();
            const auto cold = cache::MoeStorage{}.pending(chunk, w4a4::pass_bytes(chunk, inter), expert_end - expert_first,
                w4a4::kTopK, w4a4::kHidden, inter, distributed() && options.row_split, w4a4_down_width());
            const auto need = mem->reserve() + tight + steps.cost(0U) + cold;
            const auto free = mem->host.ok ? std::min(mem->device_free, mem->host.available) : mem->device_free;
            if (need <= held || need - held <= free) {
                check(hipStreamSynchronize(stream), "W4A4 release previous MoE workspace");
                moe.reset();
                return check_w4a4(mask, prompt_rows, window);
            }
        }
        window.staging = staging;
        const auto minimum = pending(chunk) + (steps.held ? 0U : steps.cost(0U));
        std::fprintf(stderr, "ds41 w4a4 memory: device_free=%llu host_available=%llu reserve=%llu minimum_new=%llu full_image_min_new=%llu "
                             "host_staging=%llu eligible=%u tables=%u rows=%u stripe_experts=%u keep_tail=%u\n",
                     static_cast<unsigned long long>(mem->device_free),
                     static_cast<unsigned long long>(mem->host.ok ? mem->host.available : 0U),
                     static_cast<unsigned long long>(mem->reserve()), static_cast<unsigned long long>(minimum + tight),
                     static_cast<unsigned long long>(minimum + fixed),
                     static_cast<unsigned long long>(staging), steps.selected, window.tables, window.rows, window.stripe,
                     static_cast<unsigned>(window.keep_tail));
        if (window.rows == 0U) return cache::kShortMemory;
        return {};
    }
    [[nodiscard]] unsigned w4a4_cache_fit(const std::vector<std::uint8_t>& mask, ds41::w4a4_cache::Window window) const {
        if (window.stripe || window.tables != w4a4_routed->steps().selected) return 0U;
        return w4a4_routed->cache_fit(mask, w4a4_cache_layers(), window.cache_budget);
    }
    // Physical table residency is local. The pair agrees the arithmetic mask,
    // pass capacity and code count. Recheck after the exchange, then allocate
    // every large buffer before voting success, including the later A8 layers.
    [[nodiscard]] std::string allocate_w4a4(const std::vector<std::uint8_t>& mask, ds41::w4a4_cache::Window window,
                                             unsigned cache_layers) {
        const auto rows = window.rows;
        const auto fixed = w4a4_routed->missing_bytes(window.stripe, window.keep_tail) + window.new_steps;
        // Even unpublished temporaries are already in the free counters.
        // Test the remaining buffers at each allocation, including between
        // gate and up and between the slot arena and the packed joint input.
        const auto room = [&](std::uint64_t bytes) {
            const auto mem = w4a4_memory();
            return mem && mem->above_floor() && ds41::w4a4_cache::fits(bytes, window.staging, mem->available());
        };
        const auto pending = [&] { return pending_shared_bytes() + pending_moe_bytes(rows); };
        const auto fits = [&](std::uint64_t bytes) { return room(bytes + pending()); };
        const auto require_room = [&](std::uint64_t bytes, const char* reason) {
            if (!room(bytes) && !(w4a4_routed->evict_cache(stream) && room(bytes))) throw std::runtime_error(reason);
        };
        try {
            require_room(fixed + pending(), "memory changed before W4A4 allocation");
            w4a4_routed->allocate(window, fits);
            reserve_shared_fast(sh_gate, sh_up, kSharedElements, [&](unsigned remaining) {
                require_room(remaining * kSharedCharge + pending_moe_bytes(rows), "memory changed before shared projection");
            });
            if (moe_persist) {
                std::unique_ptr<ds41::PrefillMoe> next;
                const unsigned inter = w4a4_inter();
                if (!moe_storage().covers(rows, w4a4::pass_bytes(rows, inter))) {
                    if (moe) check(hipStreamSynchronize(stream), "w4a4 MoE workspace");
                    require_room(pending_moe_bytes(rows), "memory changed before MoE workspace");
                    next = make_moe_scratch(moe_weights(0U), rows, w4a4::pass_bytes(rows, inter));
                }
                auto& moe_arena = next ? *next : *moe;
                if (distributed() && options.row_split && !moe_arena.has_joint()) {
                    require_room(ds41::w4a4_cache::MoeStorage::joint_charge(moe_arena.chunk_rows(), w4a4::kTopK, w4a4::kHidden),
                                 "memory changed before MoE joint input");
                    moe_arena.reserve_joint();
                }
                if (next) moe = std::move(next);
            }
            w4a4_routed->place_cache(mask, cache_layers, stream, fits);
            require_room(pending(), "memory changed during W4A4 allocation");
        } catch (const std::runtime_error& e) {
            clear_allocation_error();
            return std::string("allocation failed: ") + e.what();
        }
        return {};
    }
    [[nodiscard]] std::string admit_w4a4(const std::vector<std::uint8_t>& mask, unsigned rows) {
        ds41::w4a4_cache::Window window;
        std::string why = check_w4a4(mask, rows, window);
        if (why.empty()) why = allocate_w4a4(mask, window, w4a4_cache_fit(mask, window));
        if (!why.empty()) release_w4a4(!ds41::w4a4_cache::memory_short(why));
        return why;
    }
    // STRIX_DS41_W4A4_STEPS_AT_LOAD (default on): at load, while W4A4 is this process's route (STRIX_MOE_EXPERT_GEMM=w4a4,
    // FAST MoE, resident experts), search the step tables of every layer a fresh prompt of up to max_positions rows can
    // run on W4A4 (load_mask: the policy, STRIX_DS41_W4A4_A8_LAYERS and STRIX_DS41_W4A4_MIN_ROWS against each layer's
    // widest planned rows) with the same kernel and inputs as a layer's first pass (Routed::prebuild): the same bytes, so
    // the first long prompt reports steps_ms=0. Admitted only when those tables, the codes scratch and the widest MoE window
    // of a max_positions prompt fit the free memory less the reserve together (check_w4a4), so the tables never take room a
    // later admission needs; else nothing is built here and the first W4A4 pass of each layer searches it, as before.
    // Streamed experts (no resident tensors at load) keep the first-pass search. Returns "" or why nothing was built.
    template <class Tensor>
    [[nodiscard]] std::string prebuild_w4a4_steps(const Tensor& tensor) {
        namespace cache = ds41::w4a4_cache;
        if (::strix::moe_core::expert_gemm::override_from_env() != ::strix::moe_core::expert_gemm::Override::w4a4) return "W4A4 not selected";
        if (!w4a4_steps_at_load()) return "STRIX_DS41_W4A4_STEPS_AT_LOAD=0";
        const bool i4 = options.fast_i4 > 0 || (options.fast_i4 < 0 && ds41::fast_profile::moe_i4_on());
        // two ranks: the D1 vote applies the FAST MoE class per request (decline_reason(true, ...)); world 1: the options
        const bool fast_moe = distributed() || options.fast_moe;
        if (const char* why = w4a4::decline_reason(fast_moe, !distributed() && i4, expert_tp)) return why[0] ? why : "W4A4 not selected";
        if (options.stream_experts) return "streamed experts (the first pass of each layer searches its table)";
        const auto a8 = w4a4::extra_a8();
        if (!a8) return w4a4::kBadA8;
        const auto& c = model.config;
        for (std::uint32_t l = 0; l < options.layers; ++l)
            if (const char* why = w4a4::layer_reason(l, static_cast<std::uint32_t>(c.num_experts_per_tok), static_cast<std::uint32_t>(c.n_routed_experts),
                                                     static_cast<std::uint32_t>(c.hidden_size), w4a4_inter());
                why != nullptr && why[0] != 0)
                return why;
        // The run's own mask rule (layer_mask) at the widest rows a fresh prompt gives each layer and the run's row
        // threshold: the decoder layers' cone stays below STRIX_DS41_W4A4_MIN_ROWS, so they hold no table.
        const auto widest = cache::widest_layer_rows(options.layers, options.max_positions, options.window_rows,
                                                     [this](std::uint32_t T) { return planned_layer_rows(T); });
        const auto mask = cache::load_mask(widest, w4a4_min_rows(), *a8);
        if (cache::layer_bits(mask) == 0U) return cache::kNoLayers;
        ds41::w4a4_cache::Window window;
        const std::string why = check_w4a4(mask, options.max_positions, window);
        // Every selected layer needs its private table in the full-image layout (no shared tail, no expert stripe).
        if (!why.empty() || window.rows != w4a4_capacity(options.max_positions) ||
            window.tables != w4a4_routed->steps().selected || window.stripe != 0U || window.keep_tail) {
            release_w4a4();
            return why.empty() ? "the step tables and the widest MoE window of a max_positions prompt do not fit together" : why;
        }
        // Recheck both counters before each table: the tables leave the window's scratch, MoE and staging room free.
        const auto later = w4a4_routed->missing_bytes() + pending_shared_bytes() + pending_moe_bytes(window.rows);
        const auto fits = [&](std::uint64_t bytes) {
            const auto mem = w4a4_memory();
            return mem && mem->above_floor() && cache::fits(bytes + later, window.staging, mem->available());
        };
        try {
            w4a4_routed->prebuild(mask, tensor, fits, stream);
        } catch (const std::runtime_error& e) {
            clear_allocation_error();
            release_w4a4();
            return std::string("allocation failed: ") + e.what();
        }
        return {};
    }
    std::unique_ptr<ds41::WeightOverlay> overlay;  // weights_overlay (Q8_0 form)
    [[nodiscard]] const std::uint8_t* dev(const std::string& name) const { return weights.at(name).p; }
    [[nodiscard]] const float* devf(const std::string& name) const { return reinterpret_cast<const float*>(weights.at(name).p); }
    [[nodiscard]] const std::uint16_t* devh(const std::string& name) const {
        return reinterpret_cast<const std::uint16_t*>(weights.at(name).p);
    }
};

namespace {

// Sizing, the memory guard and binding must all use the same interpretation
// of the batch forward's expert slices. Standalone prefill owns its layout.
bool skip_prefill_weight(const PrefillOptions& o, std::string_view name) {
    if (o.trellis != nullptr && o.trellis->replaced.contains(std::string(name))) return true;  // bound trellis site, no Q8_0 copy
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (o.native && name.ends_with("_exps.weight")) return true;
#endif
    if (o.k2_experts != nullptr && name.ends_with("_exps.weight")) return true;  // trellis routed bank, no GGUF bank
    return ds41::hybrid_rot_lut::skip_prefill_weight(o.hybrid_layers, o.hybrid_head != nullptr, name);
}

// A slim target's routed banks when the batch forward lends its K2 bank: the same pack (STRIX_DS41_K2_PACK) binds every
// layer (validate_prefill_target); else the rot-lut overlay and mask as before.
SlimRoutedBinder prefill_slim_binder(const PrefillOptions& o) {
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (o.native) return [id = o.native->identity()](const Config&) { return id; };
#endif
    return o.k2_experts != nullptr ? ds41::k2::slim_binder(ds41::k2::pack_from_env()) : SlimRoutedBinder{};
}

bool prefill_expert_tp(const PrefillOptions& options) {
    const auto* forced = options.world == 2U ? ::strix::levers::raw("STRIX_DS41_PREFILL_EXPERT_TP") : nullptr;
    return ds41::expert_tp::prefill_partition(options.expert_tp, forced ? forced : "", ds41::expert_tp::packed_from_env(),
                                               options.world, options.rank, options.shared_weights);
}

weight::ShardLayout prefill_layout(const PrefillOptions& options, std::string_view name, bool tp) {
    return ds41::expert_tp::shard_layout(name, options.world, options.rank, tp, false);
}

}  // namespace

DevicePrefill::DevicePrefill(const std::filesystem::path& gguf, const PrefillOptions& requested) : impl_(std::make_unique<Impl>()) {
    const auto t_load = std::chrono::steady_clock::now();
    auto& m = *impl_;
    PrefillOptions options = requested;
    if (options.layer_span.dense_coverage > 0 && (!options.layer_span.planner.unified ||
        !options.layer_span.planner.device.budget || options.layer_span.dense_coverage > 1 ||
        !options.layer_span.bank_width || options.layer_span.bank_width > 48 || options.layer_span.warm_per_layer > 24))
        throw std::invalid_argument("invalid native UMA span policy");
    if (options.layer_span.planner.device.budget) {
        const auto cap = options.max_rows ? options.max_rows : options.max_positions;
        if (options.world == 2 && options.communicator) {
            const auto& planner = options.layer_span.planner;
            const std::array<unsigned,3> mine{planner.local(cap),planner.tile,cap};
            std::array<unsigned,3> peer{};
            options.communicator->exchange_host(std::as_bytes(std::span(mine)),std::as_writable_bytes(std::span(peer)),
                dist::Tag{static_cast<unsigned>(dist::TagKind::control),0x53375350U,0U});
            if (mine[1]!=peer[1] || mine[2]!=peer[2])
                throw std::invalid_argument("incompatible EP span geometry");
            options.layer_span.peer_rows = peer[0];
        }
        options.max_rows = options.layer_span.capacity(cap, options.world);
        if (!options.max_rows) throw std::invalid_argument("no admissible HIP prefill span");
    }
    options.expert_tp = prefill_expert_tp(requested);
    // STRIX_DS41_PREFILL_WINDOW=W: rows per attention call and row-split unit (same bits for any W)
    if (const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_WINDOW"); v != nullptr && *v != 0)
        options.window_rows = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    // An explicit WINDOW takes precedence. Selection happens before any scratch allocation
    // or row-owner map is built, and stays fixed for this DevicePrefill's lifetime.
    const bool large_slabs = ds41::prefill_tuning::enabled("STRIX_DS41_PREFILL_SLABS");
    if (large_slabs && options.world == 2U && pair_defaults::whole_prompt_band(pair_defaults::profile_resolution()).max != 0U) {
        std::fprintf(stderr, "deepseek41 prefill: ignoring STRIX_DS41_PREFILL_SLABS because the D1 band requires window_rows=8\n");
    } else if (large_slabs && options.window_rows == PrefillOptions{}.window_rows &&
        (::strix::levers::raw("STRIX_DS41_PREFILL_WINDOW") == nullptr || !*::strix::levers::raw("STRIX_DS41_PREFILL_WINDOW"))) {
        const auto rows = options.max_rows != 0U ? options.max_rows : options.max_positions;
        options.window_rows = ds41::prefill_tuning::attention_rows(rows, options.chunk_rows, ds41::attn::kHeads,
                                                                 options.max_positions, options.attention_lanes);
    }
    m.requested = requested;
    m.resolve_levers(options, requested);  // the per-object switches (shared with apply_levers)
    m.moe_window_auto = options.moe_chunk_rows == 0U;
    if (m.moe_window_auto) options.moe_chunk_rows = 4096U;
    m.options = options;
    if (options.world != 1U && options.world != 2U) throw std::invalid_argument("deepseek41 prefill: world must be 1 or 2");
    if (options.world == 2U && (options.communicator == nullptr || options.rank > 1U))
        throw std::invalid_argument("deepseek41 prefill: world 2 needs a communicator and rank 0 or 1");
    if (options.window_rows == 0U || options.window_rows > (large_slabs ? ds41::attn::kMaxCallRows : ds41::attn::kLegacyMaxCallRows) || options.chunk_rows == 0U ||
        options.chunk_rows % options.window_rows != 0U)
        throw std::invalid_argument("deepseek41 prefill: window_rows 1..kMaxCallRows dividing chunk_rows");
    if (options.attention_lanes == 0U || options.attention_lanes > 16U) throw std::invalid_argument("deepseek41 prefill: attention_lanes 1..16");
    if (options.moe_chunk_rows == 0U || options.moe_chunk_rows % options.chunk_rows != 0U)
        throw std::invalid_argument("deepseek41 prefill: moe_chunk_rows a multiple of chunk_rows");
    if (options.first_layer >= options.layers)
        throw std::invalid_argument("deepseek41 prefill: first_layer must be < layers");
    m.model = validate_prefill_target(read_file(gguf), options.hybrid_layers, options.hybrid_overlay.get(), prefill_slim_binder(options));
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (options.native && ((options.world != 1 && options.world != 2) || options.stream_experts || options.expert_tp || options.k2_experts ||
        options.hybrid_banks || ::strix::moe_core::expert_gemm::override_from_env() == ::strix::moe_core::expert_gemm::Override::w4a4))
        throw std::invalid_argument("native b17 requires single-rank or EP2 A8 prefill without another expert owner");
    if (options.native && options.layer_span.dense_coverage > 0 && !options.layer_span.warm_manifest.empty())
        options.native->bind_warm(options.layer_span);
#endif
    const bool k2_wmma = options.k2_experts && k2_prefill_wmma();
    m.plan = build_decode_plan(m.model, options.first_layer, options.layers);
    if (options.hybrid_banks) {
        if (options.stream_experts || options.expert_tp != requested.expert_tp ||
            ::strix::moe_core::expert_gemm::override_from_env() == ::strix::moe_core::expert_gemm::Override::w4a4)
            throw std::invalid_argument("ds41 prefill: routed rot-lut requires the resident batch partition without W4A4");
        const unsigned capacity = options.max_rows ? options.max_rows : options.max_positions;
        m.routed_rot_lut = options.hybrid_banks->share_banks(std::min(capacity, options.moe_chunk_rows));
        m.external_moe_only = m.routed_rot_lut.covers_layers(options.first_layer, options.layers);
    }
    if (options.k2_experts) {
        const bool ep2 = options.world == 2U && options.k2_experts->shard() && !options.expert_tp;
        if ((options.world != 1U && !ep2) || (options.world == 1U && options.k2_experts->shard()) || options.stream_experts ||
            options.hybrid_banks ||
            ::strix::moe_core::expert_gemm::override_from_env() == ::strix::moe_core::expert_gemm::Override::w4a4)
            throw std::invalid_argument("ds41 prefill: the trellis routed bank (STRIX_DS41_K2_EXPERTS) is a one-node or expert-parallel "
                                        "(no expert TP) resident partition without stream_experts, rot-lut banks or W4A4");
        if (!options.k2_experts->covers_layers(options.first_layer, options.layers))
            throw std::invalid_argument("ds41 prefill: the trellis routed bank does not cover the prefill's layers");
        // All layers use external slots. Allocate the routed workspace after
        // the fixed buffers so the admission snapshot includes their cost.
        m.external_moe_only = true;
    }
    for (unsigned l = 0; l < options.layers; ++l)
        if ((l < options.hybrid_layers.size() && options.hybrid_layers[l]) != m.routed_rot_lut.replaces(l))
            throw std::invalid_argument("ds41 prefill: routed bank mask differs from the loaded partition");
    for (auto& step : m.plan.steps) {
        if (step.op == Op::routed_experts && step.layer >= 0) {
            const auto l = static_cast<unsigned>(step.layer);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            if (options.native) {
                step.identity = options.native->identity();
                continue;
            }
#endif
            if (m.routed_rot_lut.replaces(l))
                step.identity = std::string(ds41::hybrid_rot_lut::routed_identity(m.routed_rot_lut.layer_widths(l)));
            else if (options.k2_experts && options.k2_experts->replaces(l)) {
                step.identity = options.k2_experts->identity();
                if (k2_wmma) step.identity += ":k21-wmma-f16-v2";
            }
        }
    }
    m.file = std::make_unique<Mapped>(gguf);
    for (const auto& t : m.model.manifest.tensors) m.tensors.emplace(t.name, &t);
    {
        auto path = options.weights_overlay;
        if (const char* e = ::strix::levers::raw("STRIX_DS41_OVERLAY"); path.empty() && e != nullptr && *e != 0) path = e;
        if (!path.empty()) m.overlay = std::make_unique<ds41::WeightOverlay>(path, m.model.manifest);
    }
    check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking), "stream");
    if (options.trellis != nullptr && !options.trellis->replaced.empty()) {
        if (options.trellis->context == nullptr)
            throw std::invalid_argument("deepseek41 prefill: a trellis statement without its sites (host sizing only) cannot run");
        options.trellis->context->reserve(m.stream, 8U);  // every chunk has at most 8 rows
        m.trellis_lease.context = options.trellis->context;
        m.trellis_lease.stream = m.stream;
        std::fprintf(stderr, "deepseek41 prefill: trellis sites bound for %zu tensors (STRIX_DS41_TRELLIS_PREFILL, draft)\n",
                     options.trellis->replaced.size());
    }
    const auto& c = m.model.config;
    {
        const auto resident = plan::uniform_rank_range(c.n_routed_experts, options.world, options.rank);
        m.expert_first = resident.begin;
        m.expert_end = resident.end;
        m.head_slice = m.distributed() ? ds41::vocab_slice(c.vocab_size, 2U, options.rank) : ds41::VocabSlice{0U, c.vocab_size};
        if (options.expert_tp) {
            if (options.world != 2U || options.stream_experts || c.moe_intermediate_size != ds41::expert_tp::inter)
                throw std::invalid_argument("deepseek41 prefill: expert TP needs two ranks, resident experts and I = 2304");
            m.expert_tp = true;
            m.expert_first = 0;
            m.expert_end = c.n_routed_experts;
        }
    }
    std::set<std::string> names;
    for (const auto& s : m.plan.steps)
        for (const auto& w : s.weights)
            if (w.find("engram_embd") == std::string::npos && !skip_prefill_weight(options, w)) names.insert(w);
    m.gguf = gguf;
    // STRIX_DS41_PREFILL_MEM_GUARD_GIB=G (default off): before loading anything, the bytes this prefill would load (the
    // weights not found in shared_weights, the streamed-expert slots) must fit in MemAvailable minus G GiB, else throw
    // (a harness that failed to share the weights fails here instead of exhausting the node's memory).
    if (const char* g = ::strix::levers::raw("STRIX_DS41_PREFILL_MEM_GUARD_GIB"); g != nullptr && *g != 0) {
        std::uint64_t need = 0, shared = 0;
        for (const auto& n : names) {
            std::uint64_t bytes = m.tensors.at(n)->byte_size;
            const bool exps = n.ends_with("_exps.weight");
            if (exps && m.expert_tp)
                bytes = ds41::expert_tp::part_bytes(bytes, c.n_routed_experts, n.ends_with("ffn_down_exps.weight"), c.hidden_size);
            else if (exps) bytes = bytes / c.n_routed_experts * (m.expert_end - m.expert_first) * (options.stream_experts ? 2U : 1U);
            else if (n == "output.weight") bytes = bytes / c.vocab_size * m.head_slice.count;
            if (options.shared_router_bf16.contains(n) || options.shared_engram_f8.contains(n)) {
                shared += bytes;
                continue;
            }
            const auto it = options.shared_weights.find(n);
            if (!(options.stream_experts && exps) && it != options.shared_weights.end() &&
                it->second.borrow(bytes, prefill_layout(options, n, m.expert_tp))) shared += bytes;
            else need += bytes;
        }
        std::uint64_t avail_kb = 0;
        {
            std::FILE* f = std::fopen("/proc/meminfo", "r");
            char line[256];
            while (f != nullptr && std::fgets(line, sizeof(line), f) != nullptr)
                if (std::strncmp(line, "MemAvailable:", 13) == 0) avail_kb = std::strtoull(line + 13, nullptr, 10);
            if (f != nullptr) std::fclose(f);
        }
        const double gib = 1073741824.0, margin = std::strtod(g, nullptr);
        std::fprintf(stderr, "deepseek41 prefill memory guard: loads %.2f GiB (reads %.2f GiB in place), MemAvailable %.2f GiB, margin %.1f GiB\n",
                     static_cast<double>(need) / gib, static_cast<double>(shared) / gib, static_cast<double>(avail_kb) * 1024.0 / gib, margin);
        if (static_cast<double>(need) / gib + margin > static_cast<double>(avail_kb) * 1024.0 / gib)
            throw std::runtime_error("deepseek41 prefill: memory guard: the weights to load do not fit in MemAvailable minus the margin");
    }
    {
        DirectLoader loader(gguf);
        std::unique_ptr<DirectLoader> overlay_loader;
        if (m.overlay) overlay_loader = std::make_unique<DirectLoader>(m.overlay->path());
        const std::function<void()> loaded = [&] { loader.ready(); if (overlay_loader) overlay_loader->ready(); };
        const auto borrow = [&](const std::string& name, std::uint64_t bytes) -> const void* {
            const auto it = options.shared_weights.find(name);
            return it == options.shared_weights.end() ? nullptr
                : it->second.borrow(bytes, prefill_layout(options, name, m.expert_tp));
        };
        for (const auto& n : names) {
            const auto* t = m.tensors.at(n);
            const auto* over = m.overlay ? m.overlay->find(n) : nullptr;
            if (const auto it = options.shared_router_bf16.find(n); it != options.shared_router_bf16.end()) {
                if (!it->second || over || !n.ends_with("ffn_gate_inp.weight"))
                    throw std::invalid_argument("ds41 prefill: invalid borrowed BF16 router " + n);
                m.weights.emplace(n, Dev<std::uint8_t>::borrow(it->second, t->byte_size / 2U));
                continue;
            }
            if (const auto it = options.shared_engram_f8.find(n); it != options.shared_engram_f8.end()) {
                constexpr auto geometry = ds41::dense_geometry::kGeometry;
                static_assert(geometry.engram_rows % (4U * 256U) == 0U);
                if (!it->second || over || !n.ends_with("engram_kv.weight") ||
                    c.hidden_size * (c.hc_mult + 1U) != geometry.engram_rows ||
                    m.model.engram.rows_per_token() * 256U != geometry.engram_columns)
                    throw std::invalid_argument("ds41 prefill: invalid borrowed MXFP8 projection " + n);
                const auto bytes = geometry.engram_rows * ds41::f8_row_bytes(geometry.engram_columns);
                m.weights.emplace(n, Dev<std::uint8_t>::borrow(it->second, bytes));
                continue;
            }
            if (over != nullptr && options.stream_experts && n.ends_with("_exps.weight"))
                throw std::invalid_argument("deepseek41 prefill: streamed experts read the model file, not an overlay's experts");
            std::uint64_t offset = over != nullptr ? over->absolute_offset : t->absolute_offset, bytes = t->byte_size;
            if (m.expert_tp && n.ends_with("_exps.weight")) {  // this rank's K-half parts of every expert
                const bool down = n.ends_with("ffn_down_exps.weight");
                const std::uint64_t part = ds41::expert_tp::part_bytes(bytes, c.n_routed_experts, down, c.hidden_size);
                if (const auto* data = borrow(n, part)) {
                    m.weights.emplace(n, Dev<std::uint8_t>::borrow(data, part));
                    continue;
                }
                Dev<std::uint8_t> d(part);
                auto& from = over != nullptr ? *overlay_loader : loader;
                ds41::expert_tp::load_part([&from](std::uint64_t at, std::uint64_t count, std::uint8_t* dst) { from.load(at, count, dst); },
                                           offset, bytes, c.n_routed_experts, down, c.hidden_size, options.rank, d.p, m.stream, loaded);
                m.weights.emplace(n, std::move(d));
                continue;
            }
            if (n.ends_with("_exps.weight")) {
                const std::uint64_t per = bytes / c.n_routed_experts;
                offset += per * m.expert_first;
                bytes = per * (m.expert_end - m.expert_first);
                if (options.stream_experts) {
                    m.expert_extent.emplace(n, std::make_pair(offset, bytes));
                    const std::string kind = n.find("gate") != std::string::npos ? "gate" : n.find("up") != std::string::npos ? "up" : "down";
                    for (auto& slot : m.slots) {
                        auto& d = slot.kinds[kind];
                        if (d.n < bytes) d = Dev<std::uint8_t>(bytes);
                    }
                    continue;
                }
            } else if (n == "output.weight") {
                const std::uint64_t per = bytes / c.vocab_size;
                offset += per * m.head_slice.first;
                bytes = per * m.head_slice.count;
            }
            if (const auto* data = borrow(n, bytes)) {
                m.weights.emplace(n, Dev<std::uint8_t>::borrow(data, bytes));
                continue;
            }
            Dev<std::uint8_t> d(bytes);
            (over != nullptr ? *overlay_loader : loader).load(offset, bytes, d.p);
            m.weights.emplace(n, std::move(d));
        }
        loaded();  // end-of-load publication: the one wait for every tensor queued above
        const auto ls = loader.stats();
        std::fprintf(stderr, "deepseek41 prefill %s\n",
                     strix::core::weight_load_line(ls, loader.peak_pinned_bytes(), loader.options()).c_str());
    }
    if (const char* out = strix::envcfg::text("STRIX_LOAD_HASH_OUT")) {  // identity gate: one line per loaded tensor
        std::FILE* f = std::fopen(out, "w");
        if (f == nullptr) throw std::runtime_error("STRIX_LOAD_HASH_OUT: cannot write the hash file");
        for (const auto& [name, d] : m.weights)
            if (d.owned)
                std::fprintf(f, "%s %llu %016llx\n", name.c_str(), static_cast<unsigned long long>(d.n),
                             static_cast<unsigned long long>(strix::core::device_weight_hash64(d.p, d.n)));
        std::fclose(f);
    }
    {
        std::vector<ds41::EngramTable> tables;
        bool has_active_engram = false;
        for (const auto l : m.model.engram.layer_ids) {
            const auto* t = m.tensors.at("blk." + std::to_string(l) + ".engram_embd.weight");
            tables.push_back({t->absolute_offset, t->byte_size / 264U});
            if (l >= options.first_layer && l < options.layers) has_active_engram = true;
        }
        if (has_active_engram) {
            if (options.shared_engram_reader) {
                m.engram_reader = options.shared_engram_reader;
            } else if (options.shared_engram_reader_lazy) {
                m.engram_reader_lazy = options.shared_engram_reader_lazy;
            } else {
                // Defer EngramRowReader (and its dynamic free-RAM payload cache) until first run, after KV caches,
                // attention lanes, residual streams, group states, and K2 prefill workspaces are allocated.
                m.engram_reader_lazy = std::make_shared<ds41::LazyEngramRowReader>(
                    gguf, std::move(tables), 96U, options.engram_direct_io);
            }
        }
    }

    namespace attn = ds41::attn;
    // row buffers hold max_positions rows plus four windows (row_split pads an exchange to the larger rank's rows)
    const std::size_t W = options.window_rows, C = options.chunk_rows;
    const std::size_t P = options.max_positions + 4U * W;  // positions the caches hold
    if (options.max_rows > options.max_positions) throw std::invalid_argument("deepseek41 prefill: max_rows > max_positions");
    const std::size_t T = (options.max_rows != 0U ? options.max_rows : options.max_positions) + 4U * W;  // rows of one run
    // R bounds every local and padded peer access for single-sequence split
    // W4A4, even on a layer that uses the A8 fallback. Keep global bounds T, P.
    const auto storage = prefill_row_storage(options, T, m.split_min_rows);
    const auto R = storage.exchange;
    m.roles = attn::released_plan();
    std::uint32_t max_count = 1;
    ds41::prefill_budget::CacheOwners cache_owners{0U, 0U};  // of the layers built (the budget states the full plan's)
    for (std::uint32_t l = 0; l < options.layers; ++l) {
        const auto& r = m.roles[l];
        Impl::LayerState L;
        L.ring = Dev<std::uint8_t>(std::size_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes);
        if (r.owns_kv) {
            const std::size_t entries = ds41::prefill_budget::cache_entries(P, r.ratio);
            ++(r.ratio == 2U ? cache_owners.ratio2 : cache_owners.ratio1);
            max_count = std::max<std::uint32_t>(max_count, static_cast<std::uint32_t>(entries));
            L.kv_cache = Dev<std::uint8_t>(entries * attn::kKvEntryBytes);
            L.idx_cache = Dev<std::uint8_t>(entries * attn::kIdxEntryBytes);
            for (int k = 0; k < 2; ++k) {
                L.carry[k] = Dev<float>(2U * attn::kHeadDim);
                L.carry_valid[k] = Dev<std::uint32_t>(1);
            }
        }
        if (r.owns_index) {
            L.idx = Dev<std::uint32_t>(R * attn::kTopK);
            L.idx_count = Dev<std::uint32_t>(R);
        }
        m.attn.push_back(std::move(L));
    }
    {
        const bool row_split = options.world == 2U && options.row_split;  // prefill_row_storage's rule for local rows
        const std::size_t group_rows_cap = std::min<std::size_t>(options.chunk_rows, options.max_rows != 0U ? options.max_rows : options.max_positions);
        const auto table = ds41::prefill_budget::candidate_table(T, P, W, m.split_min_rows, row_split, group_rows_cap, options.group_members);
        m.cand_window_words = table.window_words;
        m.cand_slots = table.slots;
        m.candidates = Dev<std::uint32_t>(table.words());
        // the admission's context-scaled terms (serve sched's prefill_piece_bytes) are these allocations: the longest
        // index row of the layers built is the budget's, and a full plan has the budget's cache owners
        if (max_count != ds41::prefill_budget::max_count(P, cache_owners))
            throw std::logic_error("deepseek41 prefill: the index row length left the budget's statement");
        if (options.layers == m.roles.size() && !(cache_owners == ds41::prefill_budget::CacheOwners{}))
            throw std::logic_error("deepseek41 prefill: the plan's KV owners left the budget's statement");
    }
    // a run's rows plus the window before it (restored from the layer's ring by extend) never share a slot
    m.prefill_capacity = static_cast<std::uint32_t>(T + W + attn::kWindow);
    bool transient_native = false;
    bool defer_prompt_scratch = false;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    transient_native = options.native && options.native->prompt_experts();
    defer_prompt_scratch = options.native && options.native->can_borrow_prompt_bytes() && m.moe_persist && !m.external_moe_only;
#endif
    if (defer_prompt_scratch) {
        m.prefill_ring.n = std::size_t{m.prefill_capacity} * attn::kWindowEntryBytes;
    } else {
        m.prefill_ring = Dev<std::uint8_t>(std::size_t{m.prefill_capacity} * attn::kWindowEntryBytes);
        m.prefill_ring.zero(m.stream);
    }
    check(hipEventCreateWithFlags(&m.chunk_ready, hipEventDisableTiming), "event");
    check(hipEventCreateWithFlags(&m.index_ready, hipEventDisableTiming), "event");
    check(hipStreamCreateWithFlags(&m.comm_stream, hipStreamNonBlocking), "comm stream");
    for (auto& e : m.half_ready) check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "event");
    check(hipEventCreateWithFlags(&m.half_received, hipEventDisableTiming), "event");
    check(hipEventCreateWithFlags(&m.gather_ready, hipEventDisableTiming), "event");
    check(hipEventCreateWithFlags(&m.gathered, hipEventDisableTiming), "event");
    const bool flash_mirrors = m.options.fast_attention && m.options.fast_attention_flash;
    if (flash_mirrors && !transient_native && !defer_prompt_scratch) m.prepare_flash_mirrors();
    m.lanes.resize(options.attention_lanes);
    for (auto& ln : m.lanes) {
        check(hipStreamCreateWithFlags(&ln.stream, hipStreamNonBlocking), "lane stream");
        check(hipEventCreateWithFlags(&ln.done, hipEventDisableTiming), "lane event");
        ln.index_scores = Dev<float>(W * max_count);
        ln.select_keys = Dev<std::uint32_t>(W * max_count);
        ln.index_qprep = Dev<std::uint8_t>(W * attn::hip::kIdxPrepBytes);
        ln.attn_tickets = Dev<std::uint32_t>(std::size_t{W} * attn::hip::kAttnGroupCount);
        ln.attn_tickets.zero(m.stream);
        ln.attn_partial = Dev<float>(W * attn::kHeads * attn::kMaxChunks * (2U + attn::kHeadDim));
    }
    m.pos64 = Dev<std::uint64_t>(T);
    m.dtokens = Dev<std::uint32_t>(R);
    m.lpos64 = Dev<std::uint64_t>(R);
    m.ppos64 = Dev<std::uint64_t>(R);
    using Frequencies = ::strix::attn::RopeFreqs32;
    const std::array frequencies{Frequencies::make(attn::kWindowTheta),
                                 Frequencies::make(attn::kCompressedTheta, &attn::kCompressedYarn)};
    m.frequencies = Dev<Frequencies>(frequencies.size());
    m.frequencies.upload(frequencies, m.stream);
    const auto* compressed = m.frequencies.p + 1;
    m.rope_window = {m.pos64.p, m.frequencies.p};
    m.rope_comp = {m.pos64.p, compressed};
    m.rope_group = {m.pos64.p, compressed, true};
    m.lrope_window = {m.lpos64.p, m.frequencies.p};
    m.lrope_comp = {m.lpos64.p, compressed};
    m.lrope_group = {m.lpos64.p, compressed, true};
    m.hasher = std::make_unique<ds41::EngramHasher>(m.model.engram);
    const std::size_t H = c.hidden_size, hc = c.hc_mult, K = c.num_experts_per_tok;
    const std::size_t QH = std::size_t{c.num_attention_heads} * c.head_dim;
    // the residual streams hold local rows only (every access is by local row): with the row split one rank's windows of
    // a split run, or a whole run below split_min_rows (the half sums' bound below); otherwise every row
    const auto split_stream_rows = storage.split, stream_rows = storage.local;
    // Draft numerical arms, scoped to this prefill instance.
    m.projection_rows = T;
    m.router_rows = stream_rows;
    m.router_stride = std::size_t{H} * c.n_routed_experts;
    if (defer_prompt_scratch) {
        m.streams[0].n = stream_rows * hc * H;
        m.streams[1].n = stream_rows * hc * H;
        if (flash_mirrors) {
            const std::uint32_t ratio = m.min_ratio();
            const std::size_t rows = std::max(std::size_t{options.max_positions},
                                              std::size_t{m.prefill_capacity} - options.window_rows - attn::kWindow);
            m.ring16.n = std::size_t{m.prefill_capacity} * attn::kHeadDim;
            m.kv16.n = ratio != 0U ? (rows / ratio + 1U) * attn::kHeadDim : 0U;
            const auto flash_partial_elems = std::size_t{options.chunk_rows} * attn::kHeads * (2U + attn::kHeadDim);
            if (!m.flash_partial.p && (!transient_native || flash_partial_elems > std::min(m.streams[0].n, m.streams[1].n)))
                m.flash_partial = Dev<float>(flash_partial_elems);
        }
    } else {
        m.streams[0] = Dev<float>(stream_rows * hc * H);
        m.streams[1] = Dev<float>(stream_rows * hc * H);
        if (flash_mirrors && transient_native) m.prepare_flash_mirrors();
    }
    if (options.draft_rows != 0U) {
        if (options.layers < 4U) throw std::invalid_argument("deepseek41 prefill: draft_rows needs at least 4 layers");
        for (int j = 0; j < 3; ++j) {
            m.seed_local[j] = Dev<float>(std::size_t{options.draft_rows} * hc * H);
            m.seed_peer[j] = Dev<float>(std::size_t{options.draft_rows} * hc * H);
            m.seed[j] = Dev<float>(std::size_t{options.draft_rows} * hc * H);
        }
    }
    m.mix_attn = Dev<ds41::HcMix>(R);
    m.mix_ffn = Dev<ds41::HcMix>(R);
    m.mix_partial = Dev<float>(ds41::hc_mix_partial_floats(static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(H)));
    m.hc_counters = Dev<std::uint32_t>(ds41::hc_site_counter_count(static_cast<std::uint32_t>(R)));
    check(hipMemset(m.hc_counters.p, 0, m.hc_counters.n * 4U), "hc counters");
    m.x = Dev<float>(R * H);
    m.xcodes = Dev<std::int8_t>(R * H);
    m.xdeltas = Dev<float>(R * H / 32U);
    m.xsums = Dev<std::int32_t>(R * H / 32U);
    m.y = Dev<float>(R * H);
    m.route_w = Dev<float>(R * K);
    m.ids = Dev<std::uint32_t>(R * K);
    m.trace_hash = Dev<std::uint64_t>(R);
    m.image_rows = Dev<std::uint8_t>(R);
    m.image_rows.zero(m.stream);
    if (m.distributed() && options.row_split && m.staged_gather_allowed && m.early_q_b_chunks > 1U) {
        const auto rank_chunks = static_cast<std::uint32_t>((split_stream_rows + C - 1U) / C);
        const auto budget_mib = envcfg::number<std::uint32_t>("STRIX_DS41_PREFILL_EARLY_QB_MIB", 1024U, 0U, 65536U);
        m.q_banks = xport::ahead_banks(m.early_q_b_chunks, rank_chunks, C * QH * sizeof(float), std::size_t{budget_mib} << 20U);
        std::fprintf(stderr, "deepseek41 prefill q_b requested=%u banks=%u extra_bytes=%zu\n",
            m.early_q_b_chunks, m.q_banks, std::size_t{m.q_banks - 1U} * C * QH * sizeof(float));
    }
    const auto bank_rows = m.routed_rot_lut.capacity();
    if (m.external_moe_only && bank_rows)
        m.slot_offset = ds41::prefill_slot_offset(m.streams[0].n, R, bank_rows, c.num_experts_per_tok, c.hidden_size);
    const auto raw_elements = m.external_moe_only && !m.slot_offset ? bank_rows * K * H : 0U;
    // Native A8 has the same phase joins as the compact split path.
    // Keep full row extents, sharing only disjoint layer lifetimes.
    if (!defer_prompt_scratch)
        m.allocate_layer_temps(m.model, options, storage, m.q_banks, options.world == 1U || R < T || transient_native, raw_elements);
    if (bank_rows) {
        const auto raw_bytes = bank_rows * K * H * sizeof(float);
        const auto saved = (m.slot_offset || m.external_raw.p) && raw_bytes > m.raw_growth ? raw_bytes - m.raw_growth : 0U;
        std::fprintf(stderr, "ds41 rot-lut prefill: workspace rows=%u bytes=%llu moe chunk=%u auto=%u raw=%s "
                     "raw_saved_bytes=%llu arena_growth_bytes=%llu wide_joint=%u\n",
                     bank_rows, static_cast<unsigned long long>(m.routed_rot_lut.workspace_bytes()),
                     m.external_moe_only ? bank_rows : options.moe_chunk_rows, m.moe_window_auto ? 1U : 0U,
                     m.slot_offset ? "residual" : m.external_raw.p ? "arena" : "allocated",
                     static_cast<unsigned long long>(saved), static_cast<unsigned long long>(m.raw_growth),
                     m.wide_joint && m.external_moe_only && bank_rows != 0U ? 1U : 0U);
    }
    if (m.distributed()) {
        const auto split_rows = storage.split;
        if (options.row_split) {
            bool want = true;
            if (const char* v = ::strix::levers::raw("STRIX_DS41_PREFILL_STAGED_HALF"); v != nullptr && v[0] == '0') want = false;
            const std::size_t bytes = split_rows * (H + (options.k2_experts ? 2U * K : 0U)) * 4U;
            auto* comm = options.communicator;
            if (want && comm->send_staging(std::min(bytes, comm->max_bytes())) != nullptr) {
                const std::size_t before = comm->max_bytes();
                if (bytes > before) comm->resize_bytes(bytes, false);  // the staging buffers only (one message per layer)
                m.staged_half = comm->send_staging(bytes) != nullptr;
                if (!m.staged_half && bytes > before) comm->resize_bytes(before, false);
            }
            m.staged_gather = m.staged_half && m.staged_gather_allowed;  // (STAGED_GATHER, EARLY_QB: Impl::resolve_levers)
        }
        if (options.row_split) {
            m.peer_xcodes = Dev<std::int8_t>(R * H);
            m.peer_xdeltas = Dev<float>(R * H / 32U);
            m.peer_ids = Dev<std::uint32_t>(R * K);
            m.peer_route_w = Dev<float>(R * K);
            m.h_peer = Dev<float>(H);
        }
    }
    if(options.quality_head_rows>1) {
        if(options.row_split || options.cone || options.quality_head_rows>64)
            throw std::invalid_argument("quality head rows requires no row split, no cone, <=64 rows");
        auto nr=options.quality_head_rows;
        m.quality_h=Dev<float>(std::size_t(nr)*H);
        m.quality_logits=Dev<float>(std::size_t(nr)*c.vocab_size);
        m.quality_codes=Dev<std::int8_t>(std::size_t(nr)*H);
        m.quality_deltas=Dev<float>(std::size_t(nr)*H/32);
        m.quality_sums=Dev<std::int32_t>(std::size_t(nr)*H/32);
    }
#ifndef STRIX_HAS_DS41_PREFILL_FP16_LT
    if(options.fp16_dense)throw std::invalid_argument("FP16 prefill backend not built");
#endif
    m.h = Dev<float>(H);
    m.logits = Dev<float>(c.vocab_size);
    m.hcodes = Dev<std::int8_t>(H);
    m.hdeltas = Dev<float>(H / 32U);
    m.hsums = Dev<std::int32_t>(H / 32U);
    std::uint32_t partial_blocks = 0;
    for (std::uint32_t r = 0; r < 2U; ++r)
        partial_blocks = std::max(partial_blocks, ds41::argmax_partial_blocks(ds41::vocab_slice(c.vocab_size, 2U, r).count));
    m.partial = Dev<ds41::ArgmaxCandidate>(partial_blocks);
    m.cand0 = Dev<ds41::ArgmaxCandidate>(1);
    m.cand1 = Dev<ds41::ArgmaxCandidate>(1);
    m.best = Dev<ds41::ArgmaxCandidate>(1);
    m.cand_own = Dev<ds41::ArgmaxCandidate>(1);
    m.cand_other = Dev<ds41::ArgmaxCandidate>(1);
    if (options.group_members != 0U) {  // group pass: the members' states (group_rows positions each) and the head scratch
        if (options.group_rows == 0U || options.group_rows > options.max_positions)
            throw std::invalid_argument("deepseek41 prefill: group_rows outside 1..max_positions");
        const std::size_t Pg = options.group_rows, N = options.group_members;
        m.group.resize(N);
        for (auto& sq : m.group) {
            for (std::uint32_t l = 0; l < options.layers; ++l) {
                const auto& r = m.roles[l];
                Impl::LayerState L;
                L.ring = Dev<std::uint8_t>(std::size_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes);
                if (r.owns_kv) {
                    const std::size_t entries = Pg / r.ratio + 1U;
                    L.kv_cache = Dev<std::uint8_t>(entries * attn::kKvEntryBytes);
                    L.idx_cache = Dev<std::uint8_t>(entries * attn::kIdxEntryBytes);
                    for (int k = 0; k < 2; ++k) {
                        L.carry[k] = Dev<float>(2U * attn::kHeadDim);
                        L.carry_valid[k] = Dev<std::uint32_t>(1);
                    }
                }
                if (r.owns_index) {
                    L.idx = Dev<std::uint32_t>(Pg * attn::kTopK);
                    L.idx_count = Dev<std::uint32_t>(Pg);
                }
                sq.attn.push_back(std::move(L));
            }
            sq.prefill_capacity = static_cast<std::uint32_t>(Pg + W + attn::kWindow);
            sq.prefill_ring = Dev<std::uint8_t>(std::size_t{sq.prefill_capacity} * attn::kWindowEntryBytes);
            sq.prefill_ring.zero(m.stream);
        }
        const auto other_slice = ds41::vocab_slice(c.vocab_size, 2U, 1U - options.rank);
        m.gh = Dev<float>(N * H);
        m.gh_peer = Dev<float>(N * H);
        m.gcodes = Dev<std::int8_t>(N * H);
        m.gdeltas = Dev<float>(N * H / 32U);
        m.gsums = Dev<std::int32_t>(N * H / 32U);
        m.gl_own = Dev<float>(N * std::max<std::size_t>(m.head_slice.count, other_slice.count));
        m.gl_other = Dev<float>(N * std::max<std::size_t>(other_slice.count, 1U));
        m.gpartial = Dev<ds41::ArgmaxCandidate>(N * partial_blocks);
        m.gcand_own = Dev<ds41::ArgmaxCandidate>(N);
        m.gcand_other = Dev<ds41::ArgmaxCandidate>(N);
        m.gcand0 = Dev<ds41::ArgmaxCandidate>(N);
        m.gcand1 = Dev<ds41::ArgmaxCandidate>(N);
        m.gbest = Dev<ds41::ArgmaxCandidate>(N);
        if (options.draft_rows != 0U) {
            const auto member = std::min<std::size_t>(Pg, options.draft_rows) * hc * H;
            // Each exchange transfers max(own, peer) rows in both directions. Each side
            // fits one group chunk, even when every short first window belongs to rank 0.
            const auto packed = std::min(N * member, C * hc * H);
            if (packed > m.q.n || packed > m.o.n) throw std::logic_error("group seed exceeds attention workspace");
            for (unsigned j = 0; j < 3U; ++j) {
                m.group_seed[j] = Dev<float>(N * member);
                for (std::size_t sg = 0; sg < N; ++sg)
                    m.group[sg].seed[j] = Dev<float>::borrow(m.group_seed[j].p + sg * member, member);
            }
        }
        if (m.options.fast_attention && m.options.fast_attention_flash) {
            const auto ratio = m.min_ratio();
            std::size_t deferred = 0;
            for (const auto& sq : m.group) {
                const auto rows = sq.prefill_capacity - options.window_rows - attn::kWindow;
                deferred += (std::size_t{sq.prefill_capacity} + (ratio ? rows / ratio + 1U : 0U)) *
                            attn::kHeadDim * sizeof(std::uint16_t) + 512U;
            }
            std::fprintf(stderr, "ds41 flash: group_members=%zu deferred_bytes=%zu\n", m.group.size(), deferred);
        }
    }
    m.rebuild_dense_classes();
    check(hipStreamSynchronize(m.stream), "setup");
    if (options.k2_experts) {
        const auto wanted = k2_prefill_wanted();
        const auto rows = k2_prefill_rows(options);
        const auto mem = m.w4a4_memory();
        const auto pending = m.pending_shared_bytes();
        const auto room = mem ? mem->available() : 0U;
        const auto budget = room > pending ? room - pending : 0U;
        const auto slot_bytes = ds41::prefill_external_layout(1U, c.num_experts_per_tok, c.hidden_size).bytes;
        m.k2 = options.k2_experts->share_prefill(rows, budget, slot_bytes, k2_wmma);
        if (options.world == 2U) {
            // EP2: the pass width sets the MoE chunk (MC) and so the half-sum exchange sizes and tags; each rank admitted its
            // width from its own free memory, so both take the narrower one (a narrower width needs fewer bytes and fits).
            const std::array<std::uint32_t, 1> mine{m.k2.max_rows()};
            std::array<std::uint32_t, 1> peer{};
            options.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)),
                strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4B325057U, 0U});
            if (peer[0] < mine[0]) {
                m.k2.release();
                m.k2 = options.k2_experts->share_prefill(peer[0], budget, slot_bytes, k2_wmma);
                std::fprintf(stderr, "ds41 k2 prefill: EP2 pass width %u -> %u (the peer's admitted width)\n", mine[0], m.k2.max_rows());
            }
            // confirm on both ranks (a re-share could narrow again on an allocation failure): both throw, neither hangs
            const std::array<std::uint32_t, 1> held{m.k2.max_rows()};
            std::array<std::uint32_t, 1> peer_held{};
            options.communicator->exchange_host(std::as_bytes(std::span(held)), std::as_writable_bytes(std::span(peer_held)),
                strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4B325057U, 1U});
            if (held[0] != peer_held[0])
                throw std::runtime_error("ds41 k2 prefill: EP2 ranks could not agree on the routed pass width");
        }
        if (k2_wmma) std::fprintf(stderr, "ds41 k2 prefill: experimental k21-wmma-f16-v2 enabled\n");
        m.slot_offset = ds41::prefill_slot_offset(m.streams[0].n, options.row_split ? storage.local : R,
                                                  m.k2.max_rows(), c.num_experts_per_tok, c.hidden_size, options.row_split);
        // need: the requested width's workspace + raw slots; a width below the request means need > budget (budget = the
        // W4A4 memory's available bytes less shared weights still to load).
        const auto need = options.k2_experts->prefill_share_bytes(rows, slot_bytes, k2_wmma);
        std::fprintf(stderr, "ds41 k2 prefill: requested=%u rows=%u bytes=%llu need=%llu budget=%llu (room %llu - pending %llu) raw=%s%s\n",
                     wanted, m.k2.max_rows(), static_cast<unsigned long long>(m.k2.workspace_bytes()),
                     static_cast<unsigned long long>(need), static_cast<unsigned long long>(budget),
                     static_cast<unsigned long long>(room), static_cast<unsigned long long>(pending),
                     m.slot_offset ? "residual" : "allocated",
                     m.k2.max_rows() < rows ? " [narrowed: need > budget]" : rows < wanted ? " [capped by moe chunk / run rows]" : "");
    }
    if (!m.routed_rot_lut.active() && !m.k2.active()) {  // W4A4 step tables at load (STRIX_DS41_W4A4_STEPS_AT_LOAD): before the warm-up, whose rows never reach the threshold
        const std::string why = m.prebuild_w4a4_steps([&m](std::uint32_t layer, const char* kind) {
            return m.dev("blk." + std::to_string(layer) + "." + expert_kind_tensor(kind));
        });
        if (!why.empty() && ::strix::moe_core::expert_gemm::override_from_env() == ::strix::moe_core::expert_gemm::Override::w4a4)
            std::fprintf(stderr, "ds41 prefill: W4A4 step tables not built at load (%s); each layer's first W4A4 pass searches it\n", why.c_str());
    }
    if (options.warmup_rows != 0U) {  // one run of a dummy prompt (first launches, scratch first touch); the next run starts fresh
        const std::uint32_t n = std::min<std::uint32_t>(options.warmup_rows, options.max_rows != 0U ? options.max_rows : options.max_positions);
        std::vector<std::uint32_t> dummy(n);
        for (std::uint32_t i = 0; i < n; ++i) dummy[i] = 1000U + i;
        (void)run(dummy);
        m.rows_done = 0;
        m.local_rows_done = 0;
        m.last_row_local = true;
    }
    m.load_seconds = seconds_since(t_load);
}

DevicePrefill::~DevicePrefill() {
    if (impl_) impl_->trellis_lease.release();  // the trellis workspace of the stream, before the stream goes
    if (!impl_) return;
    if (impl_->prefetch.joinable()) impl_->prefetch.join();
    (void)impl_->lease.reset_if_idle();  // a resident Channel ends its progress before the streams go
    for (auto& ln : impl_->lanes) {
        if (ln.done != nullptr) (void)hipEventDestroy(ln.done);
        if (ln.stream != nullptr) (void)hipStreamDestroy(ln.stream);
    }
    if (impl_->chunk_ready != nullptr) (void)hipEventDestroy(impl_->chunk_ready);
    if (impl_->index_ready != nullptr) (void)hipEventDestroy(impl_->index_ready);
    for (auto& e : impl_->half_ready)
        if (e != nullptr) (void)hipEventDestroy(e);
    if (impl_->half_received != nullptr) (void)hipEventDestroy(impl_->half_received);
    if (impl_->gather_ready != nullptr) (void)hipEventDestroy(impl_->gather_ready);
    if (impl_->gathered != nullptr) (void)hipEventDestroy(impl_->gathered);
    if (impl_->comm_stream != nullptr) (void)hipStreamDestroy(impl_->comm_stream);
    if (impl_->stream != nullptr) (void)hipStreamDestroy(impl_->stream);
    impl_->join_engram_ahead();
    if (impl_->engram_pinned != nullptr) (void)strix::host_pin::release(impl_->engram_pinned);
}

std::uint64_t DevicePrefill::weight_bytes() const noexcept {
    std::uint64_t n = 0;
    for (const auto& [name, d] : impl_->weights) n += d.owned ? d.n : 0U;
    return n;
}
bool DevicePrefill::expert_tp() const noexcept { return impl_->expert_tp; }

std::uint64_t DevicePrefill::shared_weight_bytes() const noexcept {
    std::uint64_t n = 0;
    for (const auto& [name, d] : impl_->weights) n += d.owned ? 0U : d.n;
    return n;
}
double DevicePrefill::load_seconds() const noexcept { return impl_->load_seconds; }
std::uint64_t DevicePrefill::whole_prompt_row_savings(const PrefillOptions& o) {
    if (!o.window_rows || !o.max_rows) return 0U;
    const auto total = std::size_t{o.max_rows} + 4U * o.window_rows;
    return prefill_row_storage(o, total, split_threshold(o)).saved_bytes(total);
}
std::uint64_t DevicePrefill::owned_weight_bytes(const std::filesystem::path& gguf, const PrefillOptions& o,
                                                std::uint64_t* hybrid_scratch) {
    const bool tp = prefill_expert_tp(o);
    const auto model = validate_prefill_target(read_file(gguf), o.hybrid_layers, o.hybrid_overlay.get(), prefill_slim_binder(o));
    const auto plan = build_decode_plan(model, o.first_layer, o.layers);
    const auto& c = model.config;
    std::map<std::string, std::uint64_t> sizes;
    for (const auto& t : model.manifest.tensors) sizes.emplace(t.name, t.byte_size);
    std::set<std::string> names;
    for (const auto& st : plan.steps)
        for (const auto& w : st.weights)
            if (w.find("engram_embd") == std::string::npos && !skip_prefill_weight(o, w)) names.insert(w);
    const auto experts = tp ? c.n_routed_experts
        : strix::plan::uniform_rank_cut(c.n_routed_experts, std::max(1U, o.world));
    if (hybrid_scratch) {
        *hybrid_scratch = 0U;
        if (const auto* banks = o.hybrid_banks) {
            const unsigned base = o.moe_chunk_rows ? o.moe_chunk_rows : 4096U;
            const auto rows = hip_rot_lut325::prefill_window_rows(std::min(base, o.max_rows ? o.max_rows : o.max_positions));
            const auto slots = banks->covers_layers(o.first_layer, o.layers)
                ? ds41::prefill_external_layout(rows, c.num_experts_per_tok, c.hidden_size)
                : ds41::prefill_moe_layout(base, c.num_experts_per_tok, experts, c.hidden_size,
                    tp ? ds41::expert_tp::half : c.moe_intermediate_size,
                    tp ? (ds41::expert_tp::half + 255U) / 256U * 256U : 0U);
            const auto total = std::size_t{o.max_rows ? o.max_rows : o.max_positions} + 4U * o.window_rows;
            const auto storage = prefill_row_storage(o, total, split_threshold(o));
            const bool external = banks->covers_layers(o.first_layer, o.layers);
            const bool borrowed = external && ds41::prefill_slot_offset(storage.local * c.hc_mult * c.hidden_size,
                storage.exchange, rows, c.num_experts_per_tok, c.hidden_size);
            *hybrid_scratch = banks->prompt_workspace_bytes(rows) + (borrowed ? slots.o_raw : slots.bytes);
            if (external && !borrowed && storage.exchange < total) {
                // One q bank is the minimum attention storage available for reuse.
                LayerTemps temps;
                temps.allocate_layer_temps(model, o, storage, 1U, true,
                    std::size_t{rows} * c.num_experts_per_tok * c.hidden_size, true);
                *hybrid_scratch = banks->prompt_workspace_bytes(rows) + slots.o_raw + temps.raw_growth;
            }
            if (o.world == 2U && o.row_split && external)
                *hybrid_scratch += ds41::prefill_joint_layout(rows, c.num_experts_per_tok, c.hidden_size).bytes;
        }
    }
    const auto head = o.world == 2U ? ds41::vocab_slice(c.vocab_size, 2U, o.rank).count : c.vocab_size;
    std::uint64_t need = 0;
    for (const auto& n : names) {  // the constructor's rules: the expert range (or TP part), the vocabulary slice, shared tensors
        std::uint64_t bytes = sizes.at(n);
        const bool exps = n.ends_with("_exps.weight");
        if (exps && tp) bytes = ds41::expert_tp::part_bytes(bytes, c.n_routed_experts, n.ends_with("ffn_down_exps.weight"), c.hidden_size);
        else if (exps) bytes = bytes / c.n_routed_experts * experts * (o.stream_experts ? 2U : 1U);
        else if (n == "output.weight") bytes = bytes / c.vocab_size * head;
        if (o.shared_router_bf16.contains(n) || o.shared_engram_f8.contains(n)) continue;
        const auto it = o.shared_weights.find(n);
        if (o.stream_experts && exps) need += bytes;
        else if (it == o.shared_weights.end() || !it->second.matches(bytes, prefill_layout(o, n, tp))) need += bytes;
    }
    // The K2 trellis bank's prefill share (workspace + raw slots at the requested width), taken after construction from
    // the memory left: reserved here so a wide prefill piece cannot leave it to fall back to 64 rows per pass.
    if (o.k2_experts != nullptr && o.k2_experts->active())
        need += o.k2_experts->prefill_share_bytes(k2_prefill_rows(o),
                                                  ds41::prefill_external_layout(1U, c.num_experts_per_tok, c.hidden_size).bytes,
                                                  k2_prefill_wmma());
    return need;
}
std::string DevicePrefill::overlay_description() const { return impl_->overlay ? impl_->overlay->describe() : std::string{}; }
std::filesystem::path DevicePrefill::overlay_path() const { return impl_->overlay ? impl_->overlay->path() : std::filesystem::path{}; }

DevicePrefill::DraftSeed DevicePrefill::draft_seed() const noexcept {
    const auto& m = *impl_;
    if (m.state_incomplete) return DraftSeed{};  // a deferred run leaves no seed
    return DraftSeed{{m.seed[0].p, m.seed[1].p, m.seed[2].p}, m.seed_rows, m.seed_first, m.model.config.hc_mult * m.model.config.hidden_size};
}

// ---- PrefillTask: run_from on a worker thread that stops at the unit boundaries ----
namespace {
struct TaskCancelled {};
}  // namespace

struct PrefillTask::State {
    DevicePrefill* owner = nullptr;
    DevicePrefill::Impl* m = nullptr;
    std::vector<std::uint32_t> tokens;
    std::uint32_t start = 0;
    PrefillTaskOptions opt;
    int device = 0;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::uint32_t granted = 0;  // units the worker may still end before it parks
    bool parked = true, finished = false, cancel_req = false, cancelled = false;
    std::exception_ptr error;
    PrefillResult result;
    std::uint32_t units = 0;  // units ended
    // the unit in progress: its layer and kind, its index within the layer
    std::int32_t layer = -1;
    const char* kind = "setup";
    std::uint32_t in_layer = 0;
    std::uint32_t ordinal = 0;  // units of the same kind before it in its layer
    std::map<std::pair<std::int32_t, std::string>, std::uint32_t> kind_count;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> events;  // per unit: start, end (unit_timing)
    std::uint32_t timed = 0;                                // units whose device time is read
    std::vector<PrefillUnitTiming> timings;
    std::vector<std::pair<std::int32_t, std::uint32_t>> where;  // per ended unit: (layer, index within the layer)
    std::map<std::pair<std::int32_t, std::uint32_t>, double> by_place;
    std::vector<double> walls;

    hipEvent_t new_event() {
        hipEvent_t e = nullptr;
        check(hipEventCreate(&e), "task event");
        return e;
    }
    void unit_started() {
        if (!opt.unit_timing) return;
        events.emplace_back(new_event(), nullptr);
        check(hipEventRecord(events.back().first, m->stream), "unit start");
    }
    void unit_ended() {
        timings.push_back({units, layer, kind, 0.0});
        where.emplace_back(layer, in_layer);
        if (opt.unit_timing) {
            events.back().second = new_event();
            check(hipEventRecord(events.back().second, m->stream), "unit end");
        }
        ++units;
    }
    // every stream of the prefill idle (the units' work complete); then the device times of the ended units
    void drain() {
        check(hipStreamSynchronize(m->stream), "task drain");
        if (m->comm_stream != nullptr) check(hipStreamSynchronize(m->comm_stream), "task drain");
        for (auto& ln : m->lanes) check(hipStreamSynchronize(ln.stream), "task drain");
        for (; opt.unit_timing && timed < units; ++timed) {
            float ms = 0.0F;
            check(hipEventElapsedTime(&ms, events[timed].first, events[timed].second), "unit time");
            timings[timed].device_ms = ms;
            by_place[where[timed]] = ms;
        }
    }
    // The worker, inside a unit: do the next `boundaries` boundaries at `level` all pass without parking (no other
    // work on the communicator in between)? Both ranks hold the same grant at the same unit (the scheduler's budget).
    bool runs_through(PrefillUnitLevel level, std::uint32_t boundaries) {
        if (static_cast<std::uint32_t>(level) > static_cast<std::uint32_t>(opt.level)) return true;
        std::lock_guard<std::mutex> lock(mu);
        return granted > boundaries;
    }
    // A unit boundary of run_from at `level`: the unit in progress ends; the next one runs `next_kind` in `next_layer`.
    void boundary(PrefillUnitLevel level, std::int32_t next_layer, const char* next_kind) {
        if (static_cast<std::uint32_t>(level) > static_cast<std::uint32_t>(opt.level)) return;
        unit_ended();
        in_layer = next_layer == layer ? in_layer + 1U : 0U;
        layer = next_layer;
        kind = next_kind;
        ordinal = kind_count[{layer, std::string(kind)}]++;
        std::unique_lock<std::mutex> lock(mu);
        if (--granted == 0U) {
            lock.unlock();
            drain();
            lock.lock();
            parked = true;
            cv.notify_all();
            cv.wait(lock, [&] { return granted > 0U || cancel_req; });
            if (cancel_req) throw TaskCancelled{};
            parked = false;
        }
        lock.unlock();
        unit_started();
    }
    void run_worker() {
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return granted > 0U || cancel_req; });
            if (cancel_req) {
                cancelled = finished = parked = true;
                m->cancel_broken = true;  // even an unstarted abandoned task needs run/import before extend
                m->defer_next = 0;        // and drops its one-shot decoder-deferral request
                m->task = nullptr;
                cv.notify_all();
                return;
            }
            parked = false;
        }
        bool ok = false;
        try {
            check(hipSetDevice(device), "task device");
            unit_started();
            result = owner->run_from(tokens, start);
            unit_ended();  // the last unit ends with the result
            drain();
            ok = true;
        } catch (const TaskCancelled&) {
            cancelled = true;
        } catch (...) {
            error = std::current_exception();
        }
        if (!ok) {
            m->cancel_broken = true;  // the sequence's state is partial
            m->defer_next = 0;
            // an error path: a resident Channel of an earlier leased run is dropped too (the peer is told at the next
            // leased run and starts fresh with this rank)
            (void)m->lease.reset_if_idle();
            try {
                drain();
            } catch (...) {
            }
        }
        std::lock_guard<std::mutex> lock(mu);
        m->task = nullptr;
        finished = parked = true;
        cv.notify_all();
    }
    ~State() {
        for (auto& [a, b] : events) {
            if (a != nullptr) (void)hipEventDestroy(a);
            if (b != nullptr) (void)hipEventDestroy(b);
        }
    }
};

PrefillTask::PrefillTask(std::unique_ptr<State> s) : s_(std::move(s)) {}

PrefillTask::~PrefillTask() {
    if (!s_) return;
    cancel();
    if (s_->worker.joinable()) s_->worker.join();
}

std::uint32_t PrefillTask::step(std::uint32_t max_units) {
    auto& s = *s_;
    if (max_units == 0U) throw std::invalid_argument("deepseek41 prefill task: step needs max_units >= 1");
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(s.mu);
    if (s.finished) return 0U;
    const std::uint32_t before = s.units;
    s.granted = max_units;
    s.parked = false;
    s.cv.notify_all();
    s.cv.wait(lock, [&] { return s.parked; });
    s.walls.push_back(seconds_since(t0) * 1e3);
    if (s.error) std::rethrow_exception(s.error);
    return s.units - before;
}

bool PrefillTask::done() const noexcept {
    std::lock_guard<std::mutex> lock(s_->mu);
    return s_->finished;
}

std::uint32_t PrefillTask::units_done() const noexcept { return s_->units; }

std::uint32_t PrefillTask::units_within(double budget_ms) const {
    // The layers repeat their units: the units after the one in progress are predicted by the previous layer's units
    // from the same (kind, ordinal) on, cyclically (the next layer like the previous one), each by its device time,
    // + 10 % and 0.5 ms of host overhead. Without such a template (the first layers, a kind the previous layer did not
    // have, e.g. the Engram pieces), one unit.
    const auto& s = *s_;
    std::vector<std::pair<std::string, double>> tpl;
    for (std::uint32_t i = 0; i < s.timed; ++i)
        if (s.timings[i].layer == s.layer - 1 && s.layer > 0) tpl.emplace_back(s.timings[i].kind, s.timings[i].device_ms);
    std::size_t at = tpl.size();
    for (std::size_t i = 0, seen = 0; i < tpl.size(); ++i)
        if (tpl[i].first == s.kind && seen++ == s.ordinal) {
            at = i;
            break;
        }
    if (at == tpl.size()) return 1U;
    std::uint32_t n = 0;
    double sum = 0.0;
    for (std::size_t i = at; n < 4096U; ++n, i = (i + 1U) % tpl.size()) {
        const double t = tpl[i].second * 1.1 + 0.5;
        if (n > 0U && sum + t > budget_ms) break;
        sum += t;
    }
    return std::max<std::uint32_t>(1U, n);
}

const PrefillResult& PrefillTask::result() const {
    const auto& s = *s_;
    if (s.error) std::rethrow_exception(s.error);
    if (s.cancelled) throw std::logic_error("deepseek41 prefill task: cancelled");
    if (!s.finished) throw std::logic_error("deepseek41 prefill task: not done");
    return s.result;
}

const std::vector<PrefillUnitTiming>& PrefillTask::unit_timings() const noexcept { return s_->timings; }
const std::vector<double>& PrefillTask::step_walls() const noexcept { return s_->walls; }

void PrefillTask::cancel() {
    auto& s = *s_;
    std::unique_lock<std::mutex> lock(s.mu);
    if (s.finished) return;
    s.cancel_req = true;
    s.cv.notify_all();
    s.cv.wait(lock, [&] { return s.finished; });
}

namespace {
// The global rows of `rank`'s local rows in a run of T rows: with row_split (world 2) window k of W rows belongs to rank
// owners.owner(k) and a rank's rows are compacted in window order; otherwise local rows = global rows (the run's own mapping).
std::vector<std::uint32_t> rank_global_rows(bool split, std::uint32_t T, std::uint32_t W, std::uint32_t rank,
                                            ds41::prefill_tuning::WindowOwners owners) {
    std::vector<std::uint32_t> rows;
    rows.reserve(split ? T / 2U + W : T);
    for (std::uint32_t g = 0; g < T; ++g)
        if (!split || owners.owner(g / W) == rank) rows.push_back(g);
    return rows;
}
}  // namespace

std::unique_ptr<PrefillTask> DevicePrefill::begin_run(std::span<const std::uint32_t> tokens, const PrefillTaskOptions& task) {
    return begin_from(tokens, false, task);
}
std::unique_ptr<PrefillTask> DevicePrefill::begin_extend(std::span<const std::uint32_t> tokens, const PrefillTaskOptions& task) {
    return begin_from(tokens, true, task);
}

std::unique_ptr<PrefillTask> DevicePrefill::begin_from(std::span<const std::uint32_t> tokens, bool extend, const PrefillTaskOptions& task) {
    auto& m = *impl_;
    if (m.task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    if (extend && (m.broken || m.cancel_broken)) throw std::logic_error("deepseek41 prefill: the sequence was abandoned (cancelled task); run() first");
    auto s = std::make_unique<PrefillTask::State>();
    s->owner = this;
    s->m = &m;
    s->tokens.assign(tokens.begin(), tokens.end());
    s->start = extend ? m.rows_done : 0U;
    s->opt = task;
    m.embed_run = std::exchange(m.embed_next, {});
    check(hipGetDevice(&s->device), "task device");
    m.task = s.get();
    auto* raw = s.get();
    s->worker = std::thread([raw] { raw->run_worker(); });
    return std::unique_ptr<PrefillTask>(new PrefillTask(std::move(s)));
}

void DevicePrefill::set_precision_for_new_sequence(bool dense,bool attention) {
    if(impl_->task)throw std::logic_error("cannot change precision during a prefill task");
#ifndef STRIX_HAS_DS41_PREFILL_FP16_LT
    if(dense)throw std::invalid_argument("FP16 prefill backend not built");
#endif
    impl_->options.fp16_dense=dense;impl_->options.bf16_attention=attention;impl_->broken=true;
}

void DevicePrefill::set_cone(bool on) {
    if (impl_->task) throw std::logic_error("cannot change the cone during a prefill task");
    impl_->options.cone = on;
}

void DevicePrefill::apply_levers() {
    if (impl_->task) throw std::logic_error("cannot apply levers during a prefill task");
    auto& m = *impl_;
    PrefillOptions o = m.options;
    m.resolve_levers(o, m.requested);
#ifndef STRIX_HAS_DS41_PREFILL_FP16_LT
    if (o.fp16_dense) throw std::invalid_argument("FP16 prefill backend not built");
#endif
    if (o.fast_attention && o.fast_attention_flash) m.prepare_flash_mirrors();
    m.options = o;
    m.broken = true;  // like set_precision_for_new_sequence: the next run() starts a new sequence
}

void DevicePrefill::release_lease() {
    if (impl_->task) throw std::logic_error("deepseek41 prefill: release_lease during a prefill task");
    impl_->lease.reset();
}

void DevicePrefill::set_dense_select(bool on) {
    if (impl_->task) throw std::logic_error("cannot change the dense selector during a prefill task");
    auto& m = *impl_;
    m.dense_select = on;
    m.dense_q_b = on || m.env_dense_q_b;
    m.dense_o_a = on || m.env_dense_o_a;
    m.broken = true;
    m.rebuild_dense_classes();  // the routes of q_b / o_a changed
}

void DevicePrefill::set_precision_for_new_sequence(const PrefillOptions& p) {
    if (impl_->task) throw std::logic_error("cannot change precision during a prefill task");
    if (p.fast_attention && p.fast_attention_flash) impl_->prepare_flash_mirrors();
    set_precision_for_new_sequence(p.fp16_dense, p.bf16_attention);
    auto& o = impl_->options;
    o.fp16_projections = p.fp16_projections;
    o.prompt_q8_f16 = p.prompt_q8_f16;
    o.approx_layer_first = p.approx_layer_first;
    o.approx_layer_end = p.approx_layer_end;
    o.fp16_min_rows = p.fp16_min_rows;
    o.fp16_keep_a8 = p.fp16_keep_a8;
    o.fp16_fast = p.fp16_fast;
    o.fp16_wsplit = p.fp16_wsplit;
    o.null_ulp_layer = p.null_ulp_layer;
    o.null_seed = p.null_seed;
    o.trace = p.trace;
    o.fast_attention = p.fast_attention;
    o.fast_attention_flash = p.fast_attention_flash;
    o.fast_moe = p.fast_moe;
    o.fast_dense = p.fast_dense;
    o.decoder_replay_rows = p.decoder_replay_rows;
    o.decoder_replay_override = p.decoder_replay_override;
    o.fast_engram = p.fast_engram;
    o.fast_shared = p.fast_shared;
    o.fast_moe_f16 = p.fast_moe_f16;
    o.fast_i4 = p.fast_i4;
    // no process-wide switch: run_from installs these options as the precision of its own execution (another
    // DevicePrefill of the process keeps its own; strix/ds41_prefill_precision.hpp)
    impl_->rebuild_dense_classes();             // the FAST dense routes of this owner changed
}

PrefillResult DevicePrefill::run(std::span<const std::uint32_t> tokens) {
    if (impl_->task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    impl_->embed_run = std::exchange(impl_->embed_next, {});
    return run_from(tokens, 0U);
}

// The same local scope check guards prefix lookups (including full hits) and the request vote.
// Lookup runs before the request reaches the other rank, so it must not allocate mirrors or exchange.
static std::string d1_scope_missing(const DevicePrefill::Impl& m, bool captures_allow_route) {
    const auto& o = m.options;
    if (!m.distributed() && !pair_defaults::profile_resolution().allow_pending) return " one rank";
    const char* baseline = strix::envcfg::text("STRIX_DS41_BASELINE");
    const bool baseline_on = baseline && *baseline && std::string_view(baseline) != "0";
    std::string missing;
    const auto& c = m.model.config;
    const std::string tname = m.distributed() ? o.communicator->transport_name() : "";
    const bool transport_ok = !m.distributed() || tname.starts_with("usb4-host:") || tname.starts_with("usb4") ||
                              tname.starts_with("rdma") || tname.starts_with("tcp") ||
                              tname.find("rdma") != std::string::npos;
    // Validate DS41-Flash architectural geometry rather than 1017-Q2's exact byte count so 1214 admits D1 FAST/TURBO.
    const bool model_ok = m.file != nullptr && m.file->size() > 0U && c.num_hidden_layers == 40U &&
                          c.hidden_size == 5120U && c.moe_intermediate_size == 2304U &&
                          c.n_routed_experts == 384U && c.num_experts_per_tok == 6U;
    const std::pair<bool, const char*> terms[] = {
        {transport_ok, "transport"}, {m.moe_window_auto, "moe-window"},
        {model_ok, "weights-file"},
        {m.dense_select, "dense-select"}, {m.split_min_rows == PrefillOptions{}.split_min_rows, "split-min-rows"},
        {!m.moe_joint, "moe-joint"}, {m.joint_max_rows == PrefillOptions{}.joint_max_rows, "joint-max-rows"},
        {m.async_gather, "async-gather"}, {m.pack, "pack"}, {m.overlap, "overlap"}, {m.moe_persist, "moe-persist"},
        {m.staged_gather_allowed, "staged-gather"}, {m.early_q_b, "early-q-b"}, {m.task == nullptr, "task"},
        {captures_allow_route, "snapshots"}, {m.embed_next.empty(), "embeds"}, {!baseline_on, "baseline"}};
    for (const auto& [ok, name] : terms)
        if (!ok) missing += std::string(" ") + name;
    return missing;
}

DevicePrefill::PrefixRoute DevicePrefill::prefix_route(std::uint32_t prompt_rows) const {
    const auto& m = *impl_;
    if (!d1_scope_missing(m, true).empty()) return PrefixRoute::previous;
    const auto resolution = pair_defaults::resolve_prefill_profile(pair_defaults::profile_resolution(), m.options,
        prompt_rows, 1U, strix::device::hip_cost_device_identity(), true);
    const auto* d1 = resolution ? resolution->find("d1_prefill") : nullptr;
    if (!d1 || d1->value != "1") return PrefixRoute::previous;
    // The W4A4 layer set depends on this particular execution.
    if (w4a4::decline_reason(true, false, m.expert_tp) == nullptr) return PrefixRoute::fresh_only;
    return PrefixRoute::d1;
}

namespace {
struct D1OptionsScope {
    PrefillOptions& active;
    PrefillOptions previous;
    explicit D1OptionsScope(PrefillOptions& options) : active(options), previous(options) { apply_d1_prefill(active); }
    ~D1OptionsScope() { active = std::move(previous); }
};
}  // namespace

PrefillResult DevicePrefill::run_full_prompt(std::span<const std::uint32_t> tokens, serve::PrefillSnapshotPolicy snapshots,
                                              PrefillPrefix prefix, std::uint32_t first_rows) {
    auto& m = *impl_;
    const auto& startup = pair_defaults::profile_resolution();
    const bool pieces = first_rows != 0U;
    if (pieces && (!startup.is_turbo() || first_rows >= tokens.size() || prefix.resume || prefix.block ||
                   first_rows % 8U != 0U || tokens.size() > m.options.max_positions))
        throw std::invalid_argument("deepseek41 D1: invalid first piece");
    const auto first = pieces ? tokens.first(first_rows) : tokens;
    if (startup.profile != strix::profile::Name::fast && !startup.is_turbo()) return run(tokens);
    if (!m.distributed() && !startup.allow_pending) {
        auto single = run(first);
        single.profile_route = "previous: one rank (the band rows bind the pair)";
        return single;
    }

    const auto& o = m.options;
    const auto capacity = o.max_rows != 0U ? o.max_rows : o.max_positions;
    const bool pinned = prefix.aligned(tokens.size(), capacity, o.window_rows, m.snap_next);
    if ((prefix.block != 0U || prefix.resume != 0U) &&
        (!pinned || (prefix.resume && (prefix.resume != m.rows_done || m.broken || m.cancel_broken || m.state_incomplete))))
        throw std::invalid_argument("deepseek41 D1: unaligned or incomplete prefix");
    std::string missing = d1_scope_missing(m, pinned || snapshots.permits_prefill(m.snap_next.size()));
    const bool scope = missing.empty();
    // One sequence per forward: a multi-slot server keeps idle group-pass storage (group_members, run_group only), which
    // neither runs here nor changes this pass's arithmetic, so it is not a live lane.
    const std::string device_product = scope ? strix::device::hip_cost_device_identity() : std::string{};
    const auto resolution = pair_defaults::resolve_prefill_profile(startup, o, tokens.size(), 1U, device_product, scope);
    const std::string option_decline =
        scope && !resolution ? pair_defaults::prefill_profile_decline(startup, o, tokens.size(), device_product, scope) : std::string{};
    // With a known promotion scope the prompt's profile receipt goes to stderr ("profile {json}"): the line the promotion
    // draft reads levers.LEVER.promotion_reference from. Nothing is printed without the scope.
    if (resolution && o.promotion.known())
        for (const auto& entry : resolution->entries)
            if (!entry.promotion_reference.empty()) {
                std::fprintf(stderr, "profile %s\n", resolution->json().c_str());
                break;
            }
    const auto* d1 = resolution ? resolution->find("d1_prefill") : nullptr;
    // Bounded replay runs only on a fresh admitted D1 request without retained checkpoints.
    const auto* replay = resolution ? resolution->find("decoder_replay") : nullptr;
    bool local = d1 && d1->value == "1";
    // The decline line names this rank's first failing condition (stderr only; the route is unchanged).
    const char* why = local ? "" : !scope ? "outside the measured execution:" : !resolution ? "options outside the measured composition" : "no band row applies";
    if (!option_decline.empty()) missing = " " + option_decline;

    // Either rank may decline before any arithmetic changes. The startup profile handshake
    // already agrees the tier and explicit switches. This exchange agrees the request's route.
    if (local) {
        try {
            m.prepare_flash_mirrors();
            if ((pieces || prefix.resume) && !m.restore_pos.p) m.restore_pos = Dev<std::uint64_t>(ds41::attn::kWindow);
        } catch (const std::runtime_error&) {
            clear_allocation_error();
            local = false;
            why = "flash mirrors unavailable";
        }
    }
    if (local && !m.prepare_draft_images()) {
        local = false;
        why = "draft images unavailable";
    }
    // The D1 vote also agrees the opt-in W4A4 layer set, row threshold and physical limits
    // before allocating. A separate allocation vote releases both ranks on either failure.
    const bool d1_w4a4 = m.distributed() && !pieces && prefix.resume == 0U && w4a4::decline_reason(true, false, m.expert_tp) == nullptr;
    const std::uint32_t w4a4_min = w4a4_min_rows();
    std::vector<std::uint8_t> w4a4_mask;
    std::string w4a4_memory;
    ds41::w4a4_cache::Window w4a4_window;
    if (local && d1_w4a4) {
        if (const auto a8 = w4a4::extra_a8()) {
            w4a4_mask = ds41::w4a4_cache::layer_mask(m.planned_layer_rows(static_cast<std::uint32_t>(tokens.size())), w4a4_min, *a8);
            w4a4_memory = m.check_w4a4(w4a4_mask, static_cast<std::uint32_t>(tokens.size()), w4a4_window);
        } else w4a4_memory = w4a4::kBadA8;
    }
    constexpr std::uint64_t kD1W4a4Vote = 0x5734413444315734ULL;
    // The weight rule enters the same word: a pair whose ranks name different rules has no paired D1.
    constexpr std::uint64_t kD1W4a4S16Vote = 0x5331364D53453136ULL;
    // Expert-TP partition and local intermediate width enter the same word: EP and TP (1152) are distinct numerical identities.
    constexpr std::uint64_t kD1W4a4TpVote = 0x5450313135325450ULL;
    const std::uint64_t w4a4_vote_word =
        d1_w4a4 ? kD1W4a4Vote ^ (ds41::w4a4_cache::weight_s16() ? kD1W4a4S16Vote : 0U) ^
                      (m.expert_tp ? (kD1W4a4TpVote ^ std::uint64_t{m.w4a4_inter()}) : 0U)
                : 0U;
    using Vote = ds41::w4a4_cache::Vote;
    Vote w4a4_vote;
    if (local && d1_w4a4 && w4a4_memory.empty())
        w4a4_vote = {w4a4_min, w4a4_window.rows, m.w4a4_cache_fit(w4a4_mask, w4a4_window)};
    // A different checkpoint set would change the decoder cone and the subsequent exchanges.
    const std::array<std::uint32_t, 3> shape{prefix.resume, prefix.block, snapshots.defer_on_admission ? 1U : 0U};
    const auto seed = fnv_bytes(shape.data(), sizeof(shape));
    const auto plan = fnv_bytes(m.snap_next.data(), m.snap_next.size() * sizeof(std::uint32_t),
                                pieces ? fnv_bytes(&first_rows, sizeof(first_rows), seed) : seed);
    const std::array<std::uint64_t, 6> mine{tokens.size(), local ? resolution->fingerprint() ^ w4a4_vote_word : 0U,
                                            w4a4_vote.word(), ds41::w4a4_cache::layer_bits(w4a4_mask), plan,
                                            ds41::w4a4_cache::down_a8_bits(w4a4_mask)};
    std::array<std::uint64_t, 6> peer{};
    bool admitted = local;
    if (m.distributed()) {
        o.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)),
            strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x44315046U, 0U});
        if (peer[0] != mine[0]) throw std::runtime_error("deepseek41 D1: ranks disagree on prompt length");
        if (peer[4] != mine[4]) throw std::runtime_error("deepseek41 D1: ranks disagree on prefix or snapshot plan");
        admitted = pair_defaults::paired_d1(mine[1], peer[1]);
    }
    auto deferred = snapshots.release_if_admitted(admitted, m.snap_next);
    if (m.distributed() && (!admitted || !d1_w4a4)) {  // W4A4 is not this request's route: the pair holds none of its memory
        m.w4a4_pair_mask = 0U;
        m.release_w4a4(!ds41::w4a4_cache::memory_short(w4a4_memory));
    }
    if (!admitted) {
        const std::string reason = local ? "peer not admitted" : std::string(why) + missing;
        strix::profile::record_decline({"ds41-d1", "D1", "previous", strix::profile::DeclineOrigin::backend,
            m.distributed() ? "paired" : "single-rank", reason}, std::cerr);
        if (!m.distributed())
            std::fprintf(stderr, "deepseek41 D1: single rank declined: %s%s\n", why, missing.c_str());
        else std::fprintf(stderr, "deepseek41 D1: %zu prompt tokens, no paired D1 admission (this rank: %s%s; peer: %s); previous prefill route\n",
                     tokens.size(), local ? "admitted" : why, missing.c_str(), peer[1] != 0U ? "admitted" : "declined");
        auto previous = run(first);
        previous.profile_route = "previous: " + reason;
        return previous;
    }
    std::fprintf(stderr, "%s\n", d1->ladder.c_str());
    // the same words on both ranks: the same decision
    const auto agreed = ds41::w4a4_cache::agree(w4a4_vote, Vote::unpack(peer[2]), mine[3], peer[3], mine[5], peer[5]);
    bool w4a4_pair = d1_w4a4 && agreed.rows != 0U;
    bool w4a4_alloc_failed = false;  // either rank's allocation failed: a memory decline, the tables go too
    if (d1_w4a4 && !w4a4_pair) {
        if (mine[2] != 0U && peer[2] != 0U && (mine[3] != peer[3] || mine[5] != peer[5]))
            w4a4::decline_once("the ranks disagree on W4A4 layers (check STRIX_DS41_W4A4_A8_LAYERS and STRIX_DS41_W4A4_MIN_ROWS)");
        else if (mine[2] != 0U && peer[2] != 0U)
            w4a4::decline_once(("the ranks disagree on STRIX_DS41_W4A4_MIN_ROWS (this rank: " + std::to_string(mine[2] & 0xFFFFFFFFU) +
                                "; peer: " + std::to_string(peer[2] & 0xFFFFFFFFU) + ")").c_str());
        else
            w4a4::decline_once(("both ranks must admit W4A4 (this rank: " + (w4a4_memory.empty() ? std::string("admitted") : w4a4_memory) +
                                "; peer: " + (peer[2] != 0U ? "admitted" : "declined") + ")").c_str());
    }
    if (w4a4_pair) {  // both ranks admitted: allocate now, then agree that both allocations succeeded
        w4a4_window.rows = agreed.rows;
        const std::string allocated = m.allocate_w4a4(w4a4_mask, w4a4_window, agreed.codes);
        const std::array<std::uint64_t, 1> ok{allocated.empty() ? 1U : 0U};
        std::array<std::uint64_t, 1> peer_ok{};
        o.communicator->exchange_host(std::as_bytes(std::span(ok)), std::as_writable_bytes(std::span(peer_ok)),
            strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x44315741U, 0U});
        w4a4_pair = ok[0] != 0U && peer_ok[0] != 0U;
        w4a4_alloc_failed = !w4a4_pair;
        if (!w4a4_pair)
            w4a4::decline_once(("both ranks need their W4A4 allocation (this rank: " + (allocated.empty() ? std::string("allocated") : allocated) +
                                "; peer: " + (peer_ok[0] != 0U ? "allocated" : "failed") + ")").c_str());
    }
    if (w4a4_pair && !m.snap_next.empty()) {
        // This unqualified arithmetic has no reusable D1 state. Do not retain its
        // checkpoint rings or widen the cone beyond the voted row plan.
        deferred += m.snap_next.size();
        m.snap_next.clear();
    }
    if (d1_w4a4) {
        m.w4a4_pair_mask = w4a4_pair ? mine[3] : 0U;
        m.w4a4_pair_min_rows = w4a4_pair ? w4a4_min : 0U;
        m.w4a4_pair_down = w4a4_pair ? mine[5] : 0U;
        if (!w4a4_pair) m.release_w4a4(!w4a4_alloc_failed && !ds41::w4a4_cache::memory_short(w4a4_memory));
    }
    // The vote admits this request only: a later run / extend outside this route (an explicit arm of the quality runner,
    // a group pass) declines W4A4 again instead of inheriting the agreement. The memory stays (resident codes).
    struct ForgetVote {
        Impl& m;
        ~ForgetVote() {
            m.w4a4_pair_mask = 0U;
            m.w4a4_pair_min_rows = 0U;
            m.w4a4_pair_down = 0U;
        }
    } forget_vote{m};

    // The change is sequence-local. Explicit arms, group passes, continuations and later requests keep their own options.
    D1OptionsScope restore(m.options);
    std::string route = w4a4_pair ? (m.expert_tp ? "d1+w4a4+tp-i" + std::to_string(m.w4a4_inter()) : std::string("d1+w4a4")) : std::string("d1");
    if (w4a4_pair) std::fprintf(stderr, "deepseek41 D1: STRIX_MOE_EXPERT_GEMM=w4a4 (explicit, ungated): D1 + W4A4 routed experts on the A4 layers\n");
    if (const auto bound = pair_defaults::resolved_replay_rows(*resolution); !pieces && replay && bound != 0U && !prefix.resume && m.snap_next.empty()) {
        std::fprintf(stderr, "%s\n", replay->ladder.c_str());
        m.options.decoder_replay_rows = bound;
        route += "+r" + std::to_string(bound);
    } else if (replay && replay->ladder_lowered) {
        route += " (replay declined: " + replay->ladder + ")";
    }
    if (prefix.resume) route += " (prefix)";
    auto result = prefix.resume ? run_from(tokens.subspan(prefix.resume), prefix.resume, true) : run(first);
    if (pieces) {
        m.d1_piece_total = static_cast<std::uint32_t>(tokens.size());
        route = "d1 (pieces)";
    }
    result.d1_admitted = true;
    result.profile_route = std::move(route);
    if (const auto id = m.arms.identity(); !id.empty()) result.profile_route += "+" + id;
    result.deferred_snapshots = deferred;
    return result;
}

PrefillResult DevicePrefill::extend_d1_piece(std::span<const std::uint32_t> tokens, std::uint32_t start) {
    auto& m = *impl_;
    const auto total = m.d1_piece_total;
    if (!start || start != m.rows_done || start >= total || tokens.empty() || tokens.size() > total - start ||
        m.task || m.broken || m.cancel_broken || !m.snap_next.empty() || !m.embed_next.empty())
        throw std::logic_error("deepseek41 D1: no matching piece vote");
    D1OptionsScope restore(m.options);
    auto result = run_from(tokens, start, true);
    if (m.rows_done < total) m.d1_piece_total = total;
    result.d1_admitted = true;
    result.profile_route = "d1 (pieces)";
    if (const auto id = m.arms.identity(); !id.empty()) result.profile_route += "+" + id;
    return result;
}

PrefillResult DevicePrefill::extend(std::span<const std::uint32_t> tokens) {
    if (impl_->task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    if (impl_->broken || impl_->cancel_broken) throw std::logic_error("deepseek41 prefill: the sequence was abandoned (cancelled task); run() first");
    impl_->embed_run = std::exchange(impl_->embed_next, {});
    return run_from(tokens, impl_->rows_done);
}

std::uint32_t DevicePrefill::positions() const noexcept { return impl_->rows_done; }

PrefillResult DevicePrefill::run_from(std::span<const std::uint32_t> tokens, std::uint32_t start, bool d1_resume) {
    auto& m = *impl_;
    const bool chain_piece = m.d1_piece_total != 0U;
    using Ahead = ds41::EngramOverlap;
    Ahead incoming, outgoing;
    if (m.engram_projection) incoming = std::exchange(m.engram_projection->pending, {});
    m.d1_piece_total = 0;
    if (m.options.fast_dense) (void)m.prepare_draft_images();
    // this object's FAST dense / MoE precision for every dispatch of the run (thread of the run: caller or task worker)
    const ds41::PrefillPrecisionScope precision_scope(ds41::PrefillPrecision{m.options.fast_dense, m.options.fast_moe, m.options.fast_moe_f16,
                                                                       m.options.fast_i4});
    // provided embedding rows of this run (none: text, nothing below changes)
    const strix::session::EmbedSplice embeds = std::exchange(m.embed_run, {});
    const ds41::RnWideOff own_kernels;  // the prefill keeps its own Q8_0 x A8 kernels (P12: the multi-row form is -1 %)
    // stream_experts: layer `layer`'s experts into slot layer % 2 (on the prefetch thread or inline)
    const auto load_experts = [&m](std::uint32_t layer) {
        const auto t0 = std::chrono::steady_clock::now();
        auto& slot = m.slots[layer % 2U];
        slot.layer = -1;
        DirectLoader loader(m.gguf);
        for (auto& [kind, d] : slot.kinds) {
            const auto& [offset, bytes] = m.expert_extent.at("blk." + std::to_string(layer) + "." + expert_kind_tensor(kind));
            loader.load(offset, bytes, d.p);
        }
        loader.ready();
        slot.layer = static_cast<std::int32_t>(layer);
        m.expert_read_seconds += seconds_since(t0);
    };
    const auto start_prefetch = [&m, load_experts](std::uint32_t layer) {
        if (layer >= m.options.layers) return;
        m.prefetch = std::thread([&m, load_experts, layer] {
            try {
                load_experts(layer);
            } catch (...) {
                m.prefetch_error = std::current_exception();
            }
        });
    };
    const auto join_prefetch = [&m] {
        if (!m.prefetch.joinable()) return;
        const auto t0 = std::chrono::steady_clock::now();
        m.prefetch.join();
        m.expert_wait_seconds += seconds_since(t0);
        if (m.prefetch_error) std::rethrow_exception(std::exchange(m.prefetch_error, nullptr));
    };
    m.expert_read_seconds = m.expert_wait_seconds = 0.0;
    if (m.options.stream_experts) {
        join_prefetch();
        if (m.slots[0].layer != 0) load_experts(0U);
        if (m.slots[1].layer != 1) start_prefetch(1U);
    }
    const auto& c = m.model.config;
    namespace attn = ds41::attn;
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());  // rows of this run, at positions [P0, P0 + T)
    const std::uint32_t P0 = start;
    m.flash_run = P0 == 0U || d1_resume;
    // every run (fresh, extend, group pass, a run started again) converts its compressed-KV mirrors itself: nothing a
    // previous run, an imported state or an abandoned run left in kv16 is trusted
    m.kv16_held.invalidate();
    for (auto& sq : m.group) sq.kv16_held.invalidate();
    bool flash_reported = false;
    const std::uint32_t max_rows = m.options.max_rows != 0U ? m.options.max_rows : m.options.max_positions;
    if (T == 0U || T > max_rows || std::uint64_t{P0} + T > m.options.max_positions)
        throw std::invalid_argument("deepseek41 prefill: rows outside 1..max_rows or positions beyond max_positions");
    if (P0 % m.options.window_rows != 0U) throw std::invalid_argument("deepseek41 prefill: extend needs the rows so far to be a multiple of window_rows");
    // group pass (run_group): the members' rows concatenated, the plan forced on the pass; nullptr = one sequence
    const PrefillGroupPlan* const grp = m.grp;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    const bool native_prompt = m.options.native && !m.task && !grp && !m.defer_next && !m.engram_projection &&
                               m.options.layer_span.dense_coverage > 0 && m.options.layer_span.warm_manifest.empty();
    const bool gu_first = native_prompt && m.options.native->begin_prefill_banks();
    // Whole-layer holds can evict ordinary residents. The transient reader
    // can recycle only prompt slots and needs both banks intact.
    const bool whole_prompt = native_prompt && m.options.world == 1U && !m.options.native->prompt_experts() &&
        m.options.layer_span.stage_full_layer(T, c.num_experts_per_tok, c.n_routed_experts);
    struct PromptScratch {
        Impl& owner;
        bool active = false;
        ~PromptScratch() {
            if (!active) return;
            // An exception can leave work on a secondary attention lane.
            if (hipDeviceSynchronize() != hipSuccess) std::terminate();
            owner.moe.reset();
            owner.moe_tail = nullptr;
            owner.moe_tail_bytes = 0;
            static_cast<LayerTemps&>(owner) = LayerTemps{};
            owner.streams[0].p = owner.streams[1].p = nullptr;
            owner.prefill_ring.p = nullptr;
            owner.ring16.p = owner.kv16.p = nullptr;
            owner.options.native->return_prompt_bytes();
        }
    } prompt_scratch{m};
    const bool lease_scratch = m.options.native && m.options.native->can_borrow_prompt_bytes() &&
                               m.moe_persist && !m.external_moe_only && !m.task && !grp && !m.defer_next;
    if (lease_scratch) {
        const auto capacity = std::size_t{max_rows} + 4U * m.options.window_rows;
        const auto storage = prefill_row_storage(m.options, capacity, m.split_min_rows);
        const bool compact = m.options.world == 1U || storage.exchange < capacity || gu_first || whole_prompt ||
                             m.options.native->prompt_experts();
        LayerTemps temps;
        const auto plan = temps.allocate_layer_temps(m.model, m.options, storage, m.q_banks, compact, 0, true);
        const auto moe_bytes = ds41::prefill_moe_layout(m.options.moe_chunk_rows, c.num_experts_per_tok,
            c.n_routed_experts / m.options.world, c.hidden_size, c.moe_intermediate_size, 0).bytes;
        const auto padded = [](std::uint64_t n) { return (n + 511U) & ~std::uint64_t{255}; };
        const auto size = [&](const auto& d) { return padded(d.n * sizeof(*d.p)); };
        const auto bytes = padded(plan.total_bytes) + padded(moe_bytes) + size(m.streams[0]) + size(m.streams[1]) +
                           size(m.prefill_ring) + size(m.ring16) + size(m.kv16);
        if (auto* ptr = static_cast<std::uint8_t*>(m.options.native->borrow_prompt_bytes(bytes))) {
            prompt_scratch.active = true;
            const auto bind = [&]<class U>(Dev<U>& d) {
                if (d.n) d = Dev<U>::borrow(ptr, d.n);
                ptr += size(d);
            };
            bind(m.streams[0]);
            bind(m.streams[1]);
            bind(m.prefill_ring);
            bind(m.ring16);
            bind(m.kv16);
            m.moe.reset();
            m.moe_tail = ptr;
            m.moe_tail_bytes = moe_bytes;
            temps.allocate_layer_temps(m.model, m.options, storage, m.q_banks, compact, 0, false, ptr + padded(moe_bytes));
            static_cast<LayerTemps&>(m) = std::move(temps);
            m.prefill_ring.zero(m.stream);
            if (m.ring16.p) m.ring16.zero(m.stream);
        }
    }
    if (m.options.native && !m.streams[0].p) {
        m.streams[0] = Dev<float>(m.streams[0].n);
        m.streams[1] = Dev<float>(m.streams[1].n);
        m.prefill_ring = Dev<std::uint8_t>(m.prefill_ring.n);
        m.prefill_ring.zero(m.stream);
        if (m.ring16.n) m.prepare_flash_mirrors();
    }
    if (m.options.native && !m.q.p) {
        const auto capacity = std::size_t{max_rows} + 4U * m.options.window_rows;
        const auto storage = prefill_row_storage(m.options, capacity, m.split_min_rows);
        LayerTemps temps;
        temps.allocate_layer_temps(m.model, m.options, storage, m.q_banks,
                                   m.options.world == 1U || storage.exchange < capacity || m.options.native->prompt_experts());
        static_cast<LayerTemps&>(m) = std::move(temps);
    }
#endif
    // the solo sequence's whole-prompt route pin (a group pass routes by its plan: every member a fresh whole prompt)
    if (grp == nullptr) (void)m.prompt_seq.begin(DevicePrefill::prompt_tile_lever(m.options), kPromptTileRows, P0, T);
    std::vector<std::uint64_t> positions;
    if (grp) m.pos64.upload(grp->pos, m.stream);
    else {
        positions.resize(T);
        std::iota(positions.begin(), positions.end(), std::uint64_t{P0});
        m.pos64.upload(positions, m.stream);
    }
    if (d1_resume) {
        // Canonical cache bytes contain no BF16 scratch. Rebuild the previous window in
        // exactly the same absolute slots that ring_copy_kernel restores on each layer.
        const std::uint32_t count = std::min(P0, attn::kWindow);
        std::array<std::uint64_t, attn::kWindow> history{};
        for (std::uint32_t i = 0; i < count; ++i) history[i] = P0 - count + i;
        m.restore_pos.upload(history, m.stream);
        check(hipStreamSynchronize(m.stream), "restore positions");
    }
    m.snap_points = std::exchange(m.snap_next, {});
    for (const auto p : m.snap_points)
        if (p <= P0 || p >= P0 + T || p % m.options.window_rows != 0U)
            throw std::invalid_argument("deepseek41 prefill: snapshot point outside the run or not a multiple of window_rows");
    m.captured_points = std::exchange(m.capture_next, true) ? m.snap_points.size() : 0U;
    while (m.snap_rings.size() < m.captured_points * m.options.layers)
        m.snap_rings.emplace_back(std::size_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes);
    for (const auto t : tokens)
        if (t >= c.vocab_size) throw std::invalid_argument("deepseek41 prefill: token outside the vocabulary");
    embeds.validate(T, c.hidden_size);
    const std::vector<std::uint8_t> embed_extras = embeds.empty() ? std::vector<std::uint8_t>{} : embeds.extras_rows(T);
    const std::uint32_t H = c.hidden_size, hc = c.hc_mult, K = c.num_experts_per_tok, I = c.moe_intermediate_size;
    const std::uint32_t QA = c.q_lora_rank, QH = c.num_attention_heads * c.head_dim, OL = c.o_groups * c.o_lora_rank;
    const std::uint32_t W = m.options.window_rows, C = m.options.chunk_rows, D = attn::kHeadDim;
    hipStream_t st = m.stream;
    PrefillResult result;
    result.layers.assign(m.options.layers, PrefillLayerTiming{});
    if (P0 == 0U) m.broken = m.cancel_broken = false;
    bool moe_growth_failed = false;  // stop retrying a refused allocation on every layer
    // PrefillTask: a unit boundary (run() / extend(): none). Cut points only between enqueues with no exchange in
    // flight; loops whose count differs between the ranks are padded so both ranks see the same list of units.
    const auto cut = [&](PrefillUnitLevel level, std::int32_t next_layer, const char* kind) {
        if (m.task != nullptr) m.task->boundary(level, next_layer, kind);
    };
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    struct NativeDrain {
        HipTierSite* site;
        hipStream_t stream;
        ~NativeDrain() { if (site) site->drain(stream); }
    } native_drain{m.options.native, st};
    // Transient leases end before any task boundary.
    const auto transient_experts = gu_first ? 1U : m.options.native ? m.options.native->prompt_experts() : 0U;
    const bool publish_routes = gu_first || (transient_experts && m.options.world == 1U && !m.task && !grp);
    Dev<unsigned> partition_ids;
    Dev<float> partition_slots;
    std::vector<unsigned> predictions;
    // The host waits only for the route copy. Shared work queued behind
    // this event continues while the storage owner pins the measured union.
    struct RouteFence {
        unsigned* ids = nullptr;
        hipEvent_t ready = nullptr;
        ~RouteFence() {
            if (ready) {
                (void)hipEventSynchronize(ready);
                (void)hipEventDestroy(ready);
            }
            if (ids) (void)hipHostFree(ids);
        }
        std::span<const unsigned> join(std::size_t n) const {
            check(hipEventSynchronize(ready), "route publication");
            return {ids, n};
        }
    } route_fence;
    const bool native_span = !transient_experts && m.options.native && !m.task && m.options.layer_span.dense_coverage > 0;
    const bool stage_full = native_span && m.options.layer_span.stage_full_layer(T, K, c.n_routed_experts);
    const bool native_union = native_span && !stage_full;
    const auto local_experts = c.n_routed_experts / m.options.world;
    Dev<std::uint32_t> held_map;
    const bool stage_prompt = !gu_first && transient_experts && !m.task && m.options.layer_span.stage_full_layer(T, K, c.n_routed_experts);
    if (native_span || transient_experts) held_map = Dev<std::uint32_t>(3U + local_experts);
    Dev<float> sample_x, sample_weights;
    Dev<unsigned> sample_ids;
    if (native_union && T >= 1024) {
        sample_x = Dev<float>(512ULL*H);
        sample_weights = Dev<float>(512ULL*K);
        sample_ids = Dev<unsigned>(512ULL*K);
    }

#endif
    std::int32_t cut_layer = -1;
    const auto t_run = std::chrono::steady_clock::now();
    if (m.w4a4_routed) m.w4a4_routed->begin_prompt();
    // Rows each layer computes. Without the cone every layer runs every row. With it (the full 40 layers): encoder
    // layers every row; decoder layer L its attention input from x0 (layer 20: every row, for the compressor and the
    // index keys every decoder reads), its window K/V from k0 and its whole output from o0, as plan_suffix_replay
    // gives them, rounded down to the attention window so the windows of every layer line up (the extra rows are exact).
    // Decoder deferral (set_decoder_deferral, STRIX_DS41_DEFER_DECODER default on): admitted when the continuation's
    // own cone, as this code plans it (rounded down to W, with the draft rows), starts at least one attention window
    // after the continuation's first row in every decoder layer, so it reads no decoder ring entry of this run.
    const std::uint32_t first_decoder = ds41::SuffixReplayGeometry{}.first_decoder;
    // the bounded decoder replay's bound (0 off) and oracle form, agreed by both ranks with the deferral below
    // (PrefillOptions::decoder_replay_rows, else the environment). A run from position 0 only: a later run (extend)
    // continues from the bounded state with the exact plan. v1 bounds a fresh prompt's whole run: a run whose decoder
    // cone a later piece takes over (a decoder-deferral request), that writes in-run snapshot states, or a group pass
    // needs every decoder row, so it takes the exact plan (bound 0, reported in decoder_replay_rows) instead of
    // refusing; the caller's piece plan decides, the same on both ranks (agreed below).
    const std::uint32_t deferral_rows = std::exchange(m.defer_next, 0U);
    const std::uint32_t requested = P0 != 0U ? 0U : (m.options.decoder_replay_override || m.options.decoder_replay_rows != 0U) ? m.options.decoder_replay_rows : prefill_decoder_replay_rows();
    const std::uint32_t bounded = deferral_rows != 0U || !m.snap_points.empty() || grp != nullptr ? 0U : requested;
    const bool bounded_oracle = bounded != 0U && prefill_decoder_replay_oracle();
    result.decoder_replay_rows = bounded;
    result.decoder_replay_oracle = bounded_oracle;
    bool defer = false, paired_lead = false, half_bf16 = false, half_i8 = false, flexible_lead = false, full_peer_lead = false;
    {
        static strix::lever_cache<bool> defer_on_cache{strix::ds41::defer_decoder_default};
        const bool defer_on = defer_on_cache.get();
        if (deferral_rows != 0U && defer_on && m.options.cone && m.options.layers == c.num_hidden_layers && m.options.layers > first_decoder &&
            m.snap_points.empty() && (P0 + T) % W == 0U && grp == nullptr) {
            ds41::SuffixReplayGeometry g;
            g.layers = c.num_hidden_layers;
            g.draft_rows = m.options.draft_rows;
            defer = true;
            for (const auto& pl : ds41::plan_suffix_replay(g, 0U, deferral_rows).layers)
                if (pl.layer >= first_decoder && pl.out_begin / W * W < attn::kWindow) defer = false;
        }
        if (grp == nullptr && m.distributed() && (m.options.cone || bounded != 0U) && m.options.layers == c.num_hidden_layers) {  // both ranks: the same decision
            // Piggyback on the run vote. A smaller bank on either rank preserves the one-message protocol.
            const auto wire_rows = m.options.fast_moe ? (std::size_t{T} + 2U * W - 1U) / (2U * W) * W : 2048U;
            const bool offer = m.wide_joint && m.external_moe_only && m.task == nullptr && m.options.row_split &&
                               (m.options.fast_moe ? T >= 1024U : T == 4096U) &&
                               T >= m.split_min_rows && (m.k2.active() || m.routed_rot_lut.capacity() >= T) &&
                               m.options.communicator->max_bytes() >= wire_rows * H * sizeof(float);
            const bool is_usb4 = m.options.communicator->transport_name().starts_with("usb4");
            const bool int8_ok = m.arms.want_wire_int8 && (H % dist::block_partials::kValues == 0U);
            std::uint32_t wire = ds41::joint_wire_offer(offer, m.options.fast_moe, m.arms.want_half_bf16,
                offer && is_usb4, m.arms.want_full_peer_lead, int8_ok);
            // Allow native non-staged row_split usb4 prefill (transfer()) to use i8b64 half_sum too.
            if (m.options.row_split && T >= m.split_min_rows && !m.staged_half && is_usb4 && int8_ok)
                wire |= ds41::kJointWireInt8;
            const std::array<std::uint32_t, 4> mine{defer ? 1U : 0U, defer ? deferral_rows : 0U,
                                                    bounded | (bounded_oracle ? 0x80000000U : 0U), wire};
            std::array<std::uint32_t, 4> other{};
            m.options.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(other)),
                                                  dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x64656631U, P0});
            flexible_lead = (wire & other[3] & ds41::kJointWireFlex) != 0U;
            paired_lead = (wire & other[3] & ds41::kJointWireSplit) != 0U && (flexible_lead || T == 4096U);
            half_i8 = (wire & other[3] & ds41::kJointWireInt8) != 0U;
            half_bf16 = !half_i8 && (wire & other[3] & ds41::kJointWireBf16) != 0U;
            full_peer_lead = flexible_lead && (half_bf16 || half_i8) && (wire & other[3] & ds41::kJointWireFullLead) != 0U;
            if (!std::equal(mine.begin(), mine.begin() + 3, other.begin()))
                throw std::runtime_error("deepseek41 prefill: the ranks disagree on the decoder deferral or the bounded decoder replay of the run at " + std::to_string(P0));
        }
        if (half_i8) {
            if (!m.half_wire_invalid.p) m.half_wire_invalid = Dev<unsigned>(1U);
            check(hipMemsetAsync(m.half_wire_invalid.p, 0, sizeof(unsigned), st), "zero half wire invalid");
        }
    }
    // bounded decoder replay (FAST policy ds41-decoder-replay-bounded-v1): v1 is a fresh prompt's whole cone only
    if (bounded != 0U) {
        if (m.options.draft_rows > bounded)
            throw std::invalid_argument("ds41-decoder-replay-bounded-v1: draft_rows = " + std::to_string(m.options.draft_rows) +
                                        " exceeds R = " + std::to_string(bounded));
        if (ds41::bounded_replay_floor_unit % W != 0U)
            throw std::invalid_argument("ds41-decoder-replay-bounded-v1: window_rows = " + std::to_string(W) +
                                        " must divide the fixed floor unit = " + std::to_string(ds41::bounded_replay_floor_unit));
        if (bounded % attn::kWindow != 0U || bounded % W != 0U)
            throw std::invalid_argument("ds41-decoder-replay-bounded-v1: the bound must be a multiple of 128 and of window_rows");
        if (bounded < ds41::bounded_replay_min_rows)
            throw std::invalid_argument("ds41-decoder-replay-bounded-v1: bounds below " + std::to_string(ds41::bounded_replay_min_rows) +
                                        " rows fail the DS41 FAST quality gate (R = 128: dNLL +0.01406 > +0.00991)");
        // its plan replaces the cone (also without options.cone: the quality runner's all-rows form, whose head rows lie
        // inside the bound)
        if (m.options.layers != c.num_hidden_layers || !m.snap_points.empty() || defer || m.state_incomplete || grp != nullptr ||
            (!m.options.cone && m.options.quality_head_rows > bounded))
            throw std::invalid_argument("ds41-decoder-replay-bounded-v1 (v1): a fresh prompt's whole-model run only (no cached prefix, "
                                        "no in-run snapshot points, no decoder deferral, no group pass, head rows inside the bound)");
        // floored window keys only on the flash and exact attention forms: never the f16wmma (spilling) or BF16 forms
        for (std::uint32_t layer = first_decoder; layer < m.options.layers; ++layer)
            if (m.bf16_at(layer) || (m.fast_attn_at(layer) && !m.flash_attn_at(layer)))
                throw std::invalid_argument("ds41-decoder-replay-bounded-v1: decoder layer " + std::to_string(layer) +
                                            " would take the f16wmma or BF16 attention form (only flash or exact take a key floor)");
    }
    m.exact_dense_from = bounded != 0U ? first_decoder : 0xFFFFFFFFU;  // both modes (bounded and oracle): one dense form
    result.decoder_deferred = defer;
    if (defer) result.next_token = 0xFFFFFFFFU;
    struct Rows { std::uint32_t x0 = 0, k0 = 0, o0 = 0, kf = 0; };  // kf: the window key floor (0 none)
    std::vector<Rows> rows(m.options.layers);
    if ((m.options.cone || bounded != 0U) && m.options.layers == c.num_hidden_layers && grp == nullptr) {  // a group pass: every row in every layer (exact)
        ds41::SuffixReplayGeometry g;
        g.layers = c.num_hidden_layers;
        g.draft_rows = m.options.draft_rows;
        const auto plan = bounded != 0U && !bounded_oracle ? ds41::plan_bounded_replay(g, 0U, T, bounded) : ds41::plan_suffix_replay(g, 0U, T);
        const auto down = [&](std::uint64_t v) { return static_cast<std::uint32_t>(v / W * W); };
        // ds41-decoder-replay-bounded-v1: fixed 256-row floor, independent of scheduling window_rows.
        static_assert(ds41::bounded_replay_floor_unit == attn::kMaxCallRows);
        const auto key_cut = bounded != 0U ? static_cast<std::uint32_t>(ds41::bounded_replay_key_floor(T, bounded)) : 0U;
        for (const auto& pl : plan.layers) {
            if (pl.layer >= m.options.layers) continue;
            auto& r = rows[pl.layer];
            r.o0 = down(pl.out_begin);
            r.k0 = down(pl.kv_begin);
            if (bounded != 0U && pl.layer >= first_decoder) {
                r.kf = key_cut;
                r.o0 = std::max(r.o0, key_cut);
                r.k0 = std::max(r.k0, key_cut);
                // Clamping also protects Release and the oracle: no query below the key floor.
                assert(r.o0 >= r.kf && r.k0 >= r.kf);
            }
            r.x0 = m.roles[pl.layer].owns_kv ? 0U : r.k0;
        }
        // in-run snapshot points: also the cone of the state at p (one contiguous suffix per layer: the union)
        for (const auto p : m.snap_points) {
            ds41::SuffixReplayGeometry gp = g;
            gp.draft_rows = 0;
            for (const auto& pl : ds41::plan_suffix_replay(gp, 0U, p - P0).layers) {
                if (pl.layer >= m.options.layers) continue;
                auto& r = rows[pl.layer];
                r.o0 = std::min(r.o0, down(pl.out_begin));
                r.k0 = std::min(r.k0, down(pl.kv_begin));
                r.x0 = m.roles[pl.layer].owns_kv ? 0U : r.k0;
            }
        }
        if (defer) {  // decoder layers: no output and no window rows; a compressed-KV source keeps every input row
            for (std::uint32_t l = first_decoder; l < m.options.layers; ++l) {
                auto& r = rows[l];
                r.o0 = r.k0 = T;
                r.x0 = m.roles[l].owns_kv ? 0U : T;
            }
        }
        result.row_layers = 0;
        for (const auto& r : rows) result.row_layers += T - r.o0;
        // the continuation of a deferred run: no decoder layer may read a ring entry of that run (rows before P0)
        if (m.state_incomplete && P0 != 0U)
            for (std::uint32_t l = first_decoder; l < m.options.layers; ++l)
                if (rows[l].o0 < attn::kWindow)
                    throw std::logic_error("deepseek41 prefill: this run's decoder cone reaches into the previous run, which deferred its decoder");
    } else if (m.state_incomplete && P0 != 0U) {
        throw std::logic_error("deepseek41 prefill: a run without the cone cannot continue a deferred run");
    } else {
        result.row_layers = std::uint64_t{T} * m.options.layers;
    }

    // STRIX_MOE_EXPERT_GEMM=w4a4 for this run, decided once before any layer from the row plan above (nullptr: the layers
    // of w4a4_layer run on the shared W4A4 body; "": not asked; else the decline reason). A layer takes W4A4 when it is
    // one of the policy's A4 layers, its total rows (T - o0, the same on both ranks) reach the row threshold and its step
    // table was admitted. Two ranks: only after a D1 vote admitted it on both ranks (the switch is read once per process;
    // the threshold and the memory were voted), so a rank pair never runs one half in W4A4 and the other in A8. One rank:
    // the memory admission here, for this run's layers.
    std::string w4a4_why;
    const char* w4a4_run = "";
    std::vector<std::uint8_t> w4a4_layer;
    std::uint32_t w4a4_min = 0;
    if (::strix::moe_core::expert_gemm::override_from_env() == ::strix::moe_core::expert_gemm::Override::w4a4) {
        w4a4_run = w4a4::decline_reason(m.options.fast_moe, m.options.fast_i4 > 0 || (m.options.fast_i4 < 0 && ds41::fast_profile::moe_i4_on()),
                                        m.expert_tp);
        if (w4a4_run == nullptr && m.distributed() && m.w4a4_pair_mask == 0U)
            w4a4_run = "two ranks outside a voted route (the D1 vote agrees the switch and the memory of both ranks)";
        if (w4a4_run == nullptr) {
            w4a4_min = m.distributed() ? m.w4a4_pair_min_rows : w4a4_min_rows();
            std::vector<std::uint32_t> layer_rows(m.options.layers);
            for (std::size_t l = 0; l < layer_rows.size(); ++l) layer_rows[l] = T - rows[l].o0;
            if (m.distributed()) {
                // A step table retained from a different prompt is not a vote.
                w4a4_layer = ds41::w4a4_cache::layer_mask(layer_rows, w4a4_min, {~m.w4a4_pair_mask, m.w4a4_pair_down});
            } else if (const auto a8 = w4a4::extra_a8()) {
                w4a4_layer = ds41::w4a4_cache::layer_mask(layer_rows, w4a4_min, *a8);
                w4a4_why = m.admit_w4a4(w4a4_layer, T);
                if (!w4a4_why.empty()) w4a4_run = w4a4_why.c_str();
            } else w4a4_run = w4a4::kBadA8;
        }
        w4a4::decline_once(w4a4_run);
    }

    // Rows of this rank. row_split (world 2): window k of W rows belongs to owners.owner(k), and a rank computes its rows
    // compacted in window order ("local rows", each with its own position); otherwise local rows = global rows.
    // The window table replaces wi * W arithmetic: a window belongs to one sequence (member), starts at its row0 in the
    // run's rows, has `rows` rows (the last window of a sequence may be partial) from position pos0, and sits at the
    // local row lrow0 of its owner. A group pass numbers the windows of each member from its own first window (k % 2 of
    // the member's window index: the owner of every row is the one of its solo run), the members one after the other.
    const bool split = m.distributed() && m.options.row_split && (grp != nullptr ? grp->split : T >= m.split_min_rows);
    // A snapshot can need an interior peer window. Keep striped ownership
    // for those runs, group passes and cones with unequal per-layer extents.
    const bool full_split = split && !grp && m.snap_points.empty() &&
        std::all_of(rows.begin(), rows.end(), [](const Rows& range) {
            return !range.x0 && !range.k0 && !range.o0;
        });
    const auto owners = ds41::prefill_tuning::window_owners(T, W, full_split);
    const bool joint_sel = grp != nullptr ? grp->joint : T <= m.joint_max_rows;  // the joint MoE pass (forced in a group pass)
    const std::uint32_t me = m.options.rank, peer = 1U - me;
    struct Win { std::uint32_t seg = 0, row0 = 0, rows = 0, owner = 0, lrow0 = 0, pos0 = 0; };
    std::vector<std::uint32_t> seg_row0{0U}, seg_rows{T};
    if (grp != nullptr) {
        seg_row0 = grp->seg_row0;
        seg_rows = grp->seg_rows;
    }
    const auto nseg = static_cast<std::uint32_t>(seg_rows.size());
    std::vector<Win> wins;
    std::array<std::uint32_t, 2> lcount{};                       // local rows so far, per rank
    std::vector<std::array<std::uint32_t, 2>> seg_lbase(nseg), seg_lrows(nseg);  // per member, per rank: first local row, local rows
    std::vector<std::uint32_t> seg_last_win(nseg);
    std::uint32_t seg_rows_max = 0;
    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
        seg_rows_max = std::max(seg_rows_max, seg_rows[sg]);
        seg_lbase[sg] = {lcount[0], lcount[1]};
        for (std::uint32_t j = 0; j * W < seg_rows[sg]; ++j) {
            Win w;
            w.seg = sg;
            w.row0 = seg_row0[sg] + j * W;
            w.rows = std::min(W, seg_rows[sg] - j * W);
            w.pos0 = (grp != nullptr ? 0U : P0) + j * W;
            w.owner = split ? owners.owner(j) : me;
            w.lrow0 = lcount[w.owner];
            lcount[w.owner] += w.rows;
            wins.push_back(w);
        }
        seg_last_win[sg] = static_cast<std::uint32_t>(wins.size()) - 1U;
        seg_lrows[sg] = {lcount[0] - seg_lbase[sg][0], lcount[1] - seg_lbase[sg][1]};
    }
    const auto nw = static_cast<std::uint32_t>(wins.size());
    std::vector<std::uint32_t> mine_wins;  // the windows of this rank, in local row order
    for (std::uint32_t k = 0; k < nw; ++k)
        if (wins[k].owner == me) mine_wins.push_back(k);
    const auto windows_before = [&](std::uint32_t rank, std::uint32_t k) { return split ? owners.before(rank, k) : k; };
    const auto local_of = [&](std::uint32_t rank, std::uint32_t g0) { return windows_before(rank, g0 / W) * W; };  // g0: window start (cone rows; a group pass: 0)
    const auto window_owner = [&](std::uint32_t k) { return split ? owners.owner(k) : me; };  // one sequence (the draft seed)
    const std::uint32_t Tn = lcount[me], Tp = split ? lcount[peer] : 0U;
    if (std::size_t{Tn} * c.hc_mult * c.hidden_size > m.streams[0].n) throw std::logic_error("deepseek41 prefill: local rows exceed the residual streams");
    if (std::max(Tn, Tp) > m.dtokens.n) throw std::logic_error("deepseek41 prefill: rank rows exceed local storage");
    const bool last_local = wins[nw - 1U].owner == me;
    std::vector<std::uint32_t> global_row;
    global_row.reserve(Tn);
    std::array<std::vector<std::uint64_t>, 2> lpos;  // per rank: the positions of its local rows
    for (const auto& w : wins)
        for (std::uint32_t i = 0; i < w.rows; ++i) {
            if (w.owner == me) global_row.push_back(w.row0 + i);
            lpos[w.owner].push_back(std::uint64_t{w.pos0} + i);
        }
    m.lpos64.upload(lpos[me], st);
    if (split && Tp) m.ppos64.upload(lpos[peer], st);
    // the same ranges in this rank's local rows
    std::vector<Rows> lrows(m.options.layers);
    for (std::uint32_t l = 0; l < m.options.layers; ++l)
        lrows[l] = {local_of(me, rows[l].x0), local_of(me, rows[l].k0), local_of(me, rows[l].o0)};
    result.last_row_local = last_local;
    result.local_rows = Tn;
    // draft_rows: the seed is the run's last rows; this rank captures its own (a suffix of its local rows)
    // (a group pass keeps one seed per member, below)
    const std::uint32_t seed_n = grp != nullptr ? 0U : std::min(m.options.draft_rows, T), seed_begin = T - seed_n;
    std::uint32_t seed_l0 = Tn;
    for (std::uint32_t l = 0; l < Tn; ++l)
        if (global_row[l] >= seed_begin) {
            seed_l0 = l;
            break;
        }
    const std::uint32_t seed_own = Tn - seed_l0;
    // Group pass seeds: member sg's last min(draft_rows, rows) rows. This rank's rows of them (a suffix of the member's
    // local rows: local row gs_l0[sg], gs_own[sg] rows) are packed in member order into group_seed, the peer's (gs_peer[sg]
    // rows) arrive in o in the same order; every member's rows then go to its own seed in position order.
    const std::uint32_t gseed_rows = grp != nullptr ? m.options.draft_rows : 0U;
    std::vector<std::uint32_t> gs_n(nseg, 0U), gs_begin(nseg, 0U), gs_l0(nseg, 0U), gs_own(nseg, 0U), gs_peer(nseg, 0U);
    std::uint32_t gs_own_total = 0, gs_peer_total = 0;
    if (gseed_rows != 0U) {
        for (std::uint32_t sg = 0; sg < nseg; ++sg) {
            gs_n[sg] = std::min(gseed_rows, seg_rows[sg]);
            gs_begin[sg] = seg_rows[sg] - gs_n[sg];  // member-relative first seed row
            std::array<std::uint32_t, 2> cnt{};
            for (const auto& w : wins)
                if (w.seg == sg)
                    for (std::uint32_t i = 0; i < w.rows; ++i)
                        if (w.pos0 + i >= gs_begin[sg]) ++cnt[w.owner];
            gs_own[sg] = cnt[me];
            gs_peer[sg] = split ? cnt[peer] : 0U;
            gs_l0[sg] = seg_lbase[sg][me] + seg_lrows[sg][me] - gs_own[sg];
            gs_own_total += gs_own[sg];
            gs_peer_total += gs_peer[sg];
        }
    }
    // Draft structural paths remain opt-in until the paired device gates pass.
    const auto structure_enabled = [](const char* name, bool fallback = false) {
        const char* baseline = ::strix::levers::raw("STRIX_DS41_BASELINE");
        const char* value = ::strix::envcfg::lookup_unrecorded(name);
        return !(baseline && std::strcmp(baseline, "1") == 0) && (value ? std::strcmp(value, "1") == 0 : fallback);
    };
    // The communicator and Channel must never progress the same transport together. Task scheduling can park and run
    // other communicator users; it retains its existing route until that ownership is qualified.
    prefill_lease::Request lease_request;
    lease_request.requested = structure_enabled("STRIX_DS41_PREFILL_LEASE");
    if (lease_request.requested) {
        const char* persist = ::strix::levers::raw("STRIX_DS41_PREFILL_LEASE_PERSIST");
        lease_request.persist = persist != nullptr && std::strcmp(persist, "1") == 0;
    }
    lease_request.distributed = m.distributed();
    lease_request.task = m.task != nullptr;
    const auto lease_decision = prefill_lease::resolve(lease_request);
    // One common control round, even for an off vote. Solo runs have no communicator.
    prefill_lease::Offer lease_peer;
    if (m.distributed()) {
        const prefill_lease::Binding binding{&m.options.communicator->transport(), st, me};
        lease_peer = m.lease.negotiate(lease_decision, binding, [&](const auto& mine, auto& other) {
            m.options.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(other)),
                                                  dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x6C736532U, P0});
        });
    }
    prefill_lease::Scope<prefill_xport::Exchange> lease_scope(m.lease);  // yields after the Channel's users below are gone
    prefill_xport::Exchange* const prefill_channel = m.lease.acquire(
        lease_decision, lease_peer, [&] { m.options.communicator->release_transport(st); },
        [&](std::uint64_t generation) {
            prefill_xport::Exchange::Options opt;
            opt.rank = me;
            opt.epoch = generation;  // a stale peer Channel is refused by its first trailer, not by the drain deadline
            opt.stream = st;
            opt.capacity = std::max(std::size_t{16} << 20U, m.half_own.n * sizeof(float));
            opt.depth = 4;
            return std::make_unique<prefill_xport::Exchange>(m.options.communicator->transport(), opt);
        });
    if (lease_decision.requested) {
        const auto* reason = lease_decision.effective && !lease_peer.enabled ? "peer-declined" : lease_decision.reason;
        if (!prefill_channel)
            ::strix::profile::record_decline({"STRIX_DS41_PREFILL_LEASE", "1", "0", ::strix::profile::DeclineOrigin::backend,
                                               "phase=prefill", reason}, std::cerr);
        std::fprintf(stderr, "ds41 prefill lease: requested=1 effective=%u reason=%s%s%s generation=%llu\n", prefill_channel ? 1U : 0U,
                     reason,
                     prefill_channel ? " pairing=" : "", prefill_channel ? m.lease.last_pairing().reason : "",
                     static_cast<unsigned long long>(m.lease.generation()));
    }
    prefill_xport::Runtime prefill_runtime;
    prefill_xport::Communicator prefill_wire(m.options.communicator, prefill_channel, prefill_runtime);
    using PrefillRawCommunicator = prefill_xport::Communicator;
    using PrefillRawExchange = xport::Ds41RawSlotsExchange<PrefillRawCommunicator, hipStream_t, dist::Tag>;
    using PrefillStagedRawExchange = xport::Ds41RawSlotsStagedExchange<PrefillRawCommunicator, hipStream_t, dist::Tag>;
    std::uint64_t exchange_seq = 0;
    const auto start_gather = [&] {
        if (!m.async_gather) return;
        check(hipEventRecord(m.gather_ready, st), "gather ready");
        check(hipStreamWaitEvent(m.comm_stream, m.gather_ready, 0), "gather ready");
    };
    const auto exchange_rows = [&](const void* own, std::uint32_t own_rows, void* dst, std::uint32_t peer_rows, std::size_t row_bytes,
                                   std::uint32_t layer) {
        const std::uint32_t n = std::max(own_rows, peer_rows);
        const auto per = static_cast<std::uint32_t>(std::max<std::size_t>(1U, (std::size_t{16} << 20U) / row_bytes));
        hipStream_t gs = m.async_gather ? m.comm_stream : st;
        for (std::uint32_t p0 = 0; p0 < n; p0 += per) {
            const std::uint32_t pn = std::min(per, n - p0);
            xport::ds41_exchange_raw_slots(prefill_wire, gs,
                const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(own)) + std::size_t{p0} * row_bytes,
                static_cast<std::uint8_t*>(dst) + std::size_t{p0} * row_bytes, std::size_t{pn} * row_bytes,
                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, ++exchange_seq}, [] {});
        }
    };
    // the same for several fields of the same rows (own buffers at this rank's first row, destinations at the peer's),
    // packed into one message per piece
    struct Field { const void* own; void* dst; std::size_t row_bytes; };
    const auto pack_of = [](std::initializer_list<Field> fields) {
        PackFields pf;
        for (const auto& f : fields) {
            pf.src[pf.count] = static_cast<const std::uint32_t*>(f.own);
            pf.dst[pf.count] = static_cast<std::uint32_t*>(f.dst);
            pf.words[pf.count] = static_cast<std::uint32_t>(f.row_bytes / 4U);
            pf.stride += pf.words[pf.count];
            ++pf.count;
        }
        return pf;
    };
    const auto exchange_fields = [&](std::initializer_list<Field> fields, std::uint32_t own_rows, std::uint32_t peer_rows,
                                     std::uint32_t layer, bool contiguous = false) {
        if (!m.pack || fields.size() == 1U) {
            for (const auto& f : fields) exchange_rows(f.own, own_rows, f.dst, peer_rows, f.row_bytes, layer);
            return;
        }
        const std::uint32_t n = std::max(own_rows, peer_rows);
        if (n == 0U) return;
        const PackFields pf = pack_of(fields);
        // on the stream the exchange runs on (async: the communication stream, after its wait for the producers)
        hipStream_t us = m.async_gather ? m.comm_stream : st;
        hipLaunchKernelGGL(pack_rows_kernel, dim3(n), dim3(256), 0, us, pf, m.pack_send.p);
        check(hipGetLastError(), "pack rows");
        exchange_rows(m.pack_send.p, n, m.pack_recv.p, n, std::size_t{pf.stride} * 4U, layer);
        if (contiguous && !peer_rows) return;
        hipLaunchKernelGGL(unpack_rows_kernel, dim3(contiguous ? peer_rows : n), dim3(256), 0, us, pf, m.pack_recv.p);
        check(hipGetLastError(), "unpack rows");
    };
    const auto join_gather = [&] {
        if (!m.async_gather) return;
        check(hipEventRecord(m.gathered, m.comm_stream), "gathered");
        check(hipStreamWaitEvent(st, m.gathered, 0), "gather join");
    };
    std::array<bool, 3> seed_started{};
    const bool seed_early = structure_enabled("STRIX_DS41_SEED_EARLY") && prefill_wire.active() &&
                            split && m.async_gather && m.options.layers >= 4U;
    const auto assemble_seed = [&](std::uint32_t j, bool early) {
        const std::size_t rb = std::size_t{hc} * H * 4U;
        if (split) {
            start_gather();
            exchange_rows(m.seed_local[j].p, seed_own, m.seed_peer[j].p, seed_n - seed_own, rb, 1100U + j);
            if (!early) join_gather();
        }
        const hipStream_t copy_stream = early ? m.comm_stream : st;
        std::uint32_t own = 0, other = 0;
        for (std::uint32_t g = seed_begin; g < T;) {
            const std::uint32_t end = split ? std::min(T, (g / W + 1U) * W) : T;
            const bool mine = !split || window_owner(g / W) == me;
            auto* src = mine ? m.seed_local[j].p + std::size_t{own} * hc * H : m.seed_peer[j].p + std::size_t{other} * hc * H;
            check(hipMemcpyAsync(m.seed[j].p + std::size_t{g - seed_begin} * hc * H, src,
                                std::size_t{end - g} * rb, hipMemcpyDeviceToDevice, copy_stream), "seed order");
            (mine ? own : other) += end - g;
            g = end;
        }
        seed_started[j] = true;
    };
    // group pass: every member's seed rows of captured layer j into its own seed in position order (one exchange for all members)
    const auto assemble_group_seed = [&](std::uint32_t j) {
        const std::size_t rb = std::size_t{hc} * H * 4U;
        // All layer work has joined. Preserve local rows before scattering into the same
        // allocation. The gather waits for this copy and joins before either view is reused.
        if (gs_own_total)
            check(hipMemcpyAsync(m.q.p, m.group_seed[j].p, gs_own_total * rb, hipMemcpyDeviceToDevice, st), "group seed staging");
        if (split) {
            // The wire pads to the larger count. Do not send stale attention data.
            if (gs_peer_total > gs_own_total)
                check(hipMemsetAsync(m.q.p + std::size_t{gs_own_total} * hc * H, 0,
                                     (gs_peer_total - gs_own_total) * rb, st), "group seed padding");
            start_gather();
            exchange_rows(m.q.p, gs_own_total, m.o.p, gs_peer_total, rb, 1100U + j);
            join_gather();
        }
        std::uint32_t own = 0, other = 0;
        for (std::uint32_t sg = 0; sg < nseg; ++sg)
            for (std::uint32_t g = gs_begin[sg]; g < seg_rows[sg];) {
                const std::uint32_t end = split ? std::min(seg_rows[sg], (g / W + 1U) * W) : seg_rows[sg];
                const bool mine = !split || (g / W) % 2U == me;
                const auto* src = mine ? m.q.p + std::size_t{own} * hc * H : m.o.p + std::size_t{other} * hc * H;
                check(hipMemcpyAsync(m.group[sg].seed[j].p + std::size_t{g - gs_begin[sg]} * hc * H, src, std::size_t{end - g} * rb,
                                     hipMemcpyDeviceToDevice, st), "seed order");
                (mine ? own : other) += end - g;
                g = end;
            }
    };
    // row_split, staged MoE input (m.staged_gather): packed on the main stream straight into the pinned send buffer and
    // put on the wire right after the router, so it crosses while the shared expert runs (a pack kernel or a copy on the
    // communication stream waits behind the shared expert's kernels); unpacked from the pinned receive buffer
    PackFields moe_input_pack{};
    const std::int8_t* routed_codes = nullptr;
    const float* routed_steps = nullptr;
    std::optional<PrefillStagedRawExchange> moe_input_exchange;
    const char* baseline_value = ::strix::levers::raw("STRIX_DS41_BASELINE");
    const bool baseline_run = baseline_value && std::strcmp(baseline_value, "1") == 0;
    const bool skip_norm_sums = !baseline_run &&
        strix::envcfg::flag("STRIX_DS41_PREFILL_SKIP_NORM_SUMS", false, strix::EnvFlagMatch::exact);
    // Resumable USB4 half sums change where each rank posts the half-sum chunks, so both ranks must agree. The D1
    // request vote never covers this path (D1 declines task runs), so task runs vote here, before the first unit:
    // a rank-local switch would leave one rank blocked mid-unit on a half-sum tag its peer posts only at moe.sum.
    const bool resume_usb4 = !baseline_run && m.task && !grp && split && !m.options.stream_experts &&
        m.options.communicator->transport_name().starts_with("usb4") &&
        strix::envcfg::flag("STRIX_DS41_PREFILL_OVERLAP_USB4", false, strix::EnvFlagMatch::exact);
    if (m.task != nullptr && grp == nullptr && m.distributed()) {  // both ranks of a task run: the same round
        constexpr std::uint32_t kUsb4ResumeVote = 0x55534252U;
        const std::array<std::uint32_t, 1> mine{resume_usb4 ? kUsb4ResumeVote : 0U};
        std::array<std::uint32_t, 1> other{};
        m.options.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(other)),
                                              dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x75736272U, P0});
        if (mine[0] != other[0])
            throw std::runtime_error(std::string("deepseek41 prefill: the ranks disagree on STRIX_DS41_PREFILL_OVERLAP_USB4 (this rank: ") +
                                     (resume_usb4 ? "on" : "off") + "; peer: " + (other[0] != 0U ? "on" : "off") +
                                     ") of the run at " + std::to_string(P0) + "; set it on both ranks or neither");
    }
    const bool overlap_input = !baseline_run && split && m.async_gather && m.task == nullptr && grp == nullptr && !m.options.timing &&
                               strix::envcfg::flag("STRIX_DS41_PREFILL_OVERLAP_INPUT", m.external_moe_only, strix::EnvFlagMatch::exact);
    const std::uint32_t auto_joint_cap = m.wide_joint && m.external_moe_only ?
        ds41::joint_bank_limit(m.routed_rot_lut.capacity()) : 0U;
    bool want_joint = false, compact_input = false;
    std::uint32_t* route_ids = nullptr;
    float* route_weights = nullptr;
    std::function<void()> deferred_shared;
    bool staged_on_comm = false;
    std::uint32_t moe_input_rows = 0;  // > 0: a staged MoE input is on the wire (rows of the message)
    // both ranks take the same path (staged_gather and the buffer size are the same on both): the same messages
    const auto begin_moe_input = [&](const Rows& R, std::uint32_t own0, std::uint32_t own_rows, std::uint32_t layer) {
        const std::uint32_t n = std::max(own_rows, Tp - local_of(peer, R.o0));
        if (m.k2.replaces(layer)) {
            // The inactive residual holds peer F32 rows until hc_post. The bank consumes
            // [peer; own] as two views, so no local copy or A8 round trip is needed.
            auto* dst = m.streams[1 - m.cur].p;
            auto* src = m.x.p + std::size_t{own0} * H;
            const auto np = Tp - local_of(peer, R.o0);
            const Field ids_field{route_ids, m.peer_ids.p, K * 4U};
            const Field weights_field{route_weights, m.peer_route_w.p, K * 4U};
            moe_input_pack = pack_of({Field{src, dst, H * sizeof(float)}, ids_field, weights_field});
            const auto bytes = std::size_t{n} * moe_input_pack.stride * sizeof(std::uint32_t);
            auto* send = m.staged_gather && m.pack && n ? static_cast<std::uint32_t*>(prefill_wire.send_staging(bytes)) : nullptr;
            if (overlap_input || !send) start_gather();
            if (!send) {
                // The device pack buffers fit routes but not an F32 hidden row.
                exchange_rows(src, own_rows, dst, np, H * sizeof(float), layer);
                exchange_fields({ids_field, weights_field}, own_rows, np, layer);
                return;
            }
            const auto producer = overlap_input ? m.comm_stream : st;
            if (own_rows) {
                hipLaunchKernelGGL(pack_rows_kernel, dim3(own_rows), dim3(256), 0, producer, moe_input_pack, send);
                check(hipGetLastError(), "pack K2 rows");
            }
            staged_on_comm = overlap_input;
            moe_input_exchange.emplace(prefill_wire, producer, send, bytes,
                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, ++exchange_seq});
            moe_input_rows = n;
            return;
        }
        const bool rotated = m.routed_rot_lut.replaces(layer);
        // Fork after routing. Only the rotated path has a separate input image
        // in the inactive residual. The shared expert reads the original A8.
        const bool fork_input = rotated && overlap_input;
        if (fork_input) start_gather();
        const hipStream_t producer = fork_input ? m.comm_stream : st;
        const auto group = rotated ? 64U : 32U;
        const std::size_t p0 = compact_input ? 0U : local_of(peer, R.o0);
        const std::size_t offset = std::size_t{own0} * H;
        if (rotated) {
            // The next residual is dead until FFN hc_post. Keep the shared
            // expert's A8g32 input intact while the rotated rows cross.
            auto* spare = m.streams[1 - m.cur].p;
            const std::size_t peer_elements = std::size_t{Tp - local_of(peer, R.o0)} * H;
            auto* codes = compact_input ? m.peer_xcodes.p + peer_elements : reinterpret_cast<std::int8_t*>(spare);
            auto* steps = compact_input ? m.peer_xdeltas.p + peer_elements / group : spare + std::size_t{n} * H / sizeof(float);
            const auto size = std::size_t{own_rows} * H;
            if (own_rows)
                check(hip_rot_lut325::stage_a8({own_rows, H, {m.x.p + offset, size}, {codes, size},
                                                {steps, size / group}}, producer), "stage routed input");
            routed_codes = codes;
            routed_steps = steps;
        } else {
            routed_codes = m.xcodes.p + offset;
            routed_steps = m.xdeltas.p + offset / group;
        }
        const auto fields = {Field{routed_codes, m.peer_xcodes.p + p0 * H, H},
                             Field{routed_steps, m.peer_xdeltas.p + p0 * H / group, H / group * 4U},
                             Field{route_ids, m.peer_ids.p + p0 * K, K * 4U},
                             Field{route_weights, m.peer_route_w.p + p0 * K, K * 4U}};
        moe_input_pack = pack_of(fields);
        const auto& pf = moe_input_pack;
        const std::size_t bytes = std::size_t{n} * pf.stride * 4U;
        auto* send = m.staged_gather && m.pack && n > 0U ? static_cast<std::uint32_t*>(prefill_wire.send_staging(bytes)) : nullptr;
        if (send == nullptr) {
            if (!fork_input) start_gather();
            if (rotated) exchange_fields(fields, own_rows, Tp - local_of(peer, R.o0), layer, compact_input);
            return;
        }
        hipLaunchKernelGGL(pack_rows_kernel, dim3(n), dim3(256), 0, producer, pf, send);
        check(hipGetLastError(), "pack rows");
        moe_input_exchange.emplace(prefill_wire, producer, send, bytes,
            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, ++exchange_seq});
        staged_on_comm = fork_input;
        moe_input_rows = n;
    };

    // fresh sequence: every layer's attention state cleared (extend keeps it)
    const auto zero_state = [&](Impl::LayerState& L) {
        L.ring.zero(st);
        if (L.kv_cache.p) {
            L.kv_cache.zero(st);
            L.idx_cache.zero(st);
            for (int k = 0; k < 2; ++k) {
                L.carry[k].zero(st);
                L.carry_valid[k].zero(st);
            }
            L.carry_cur = 0;
        }
        if (L.idx.p) L.idx_count.zero(st);
    };
    for (std::uint32_t l = 0; P0 == 0U && l < m.options.layers; ++l) {
        if (grp != nullptr) {
            for (std::uint32_t sg = 0; sg < nseg; ++sg) zero_state(m.group[sg].attn[l]);
        } else {
            zero_state(m.attn[l]);
        }
    }
    // the state of the member / of the sequence a window belongs to (member sg: its own; solo: the full-size one)
    const auto seq_attn = [&](std::uint32_t sg) -> std::vector<Impl::LayerState>& { return grp != nullptr ? m.group[sg].attn : m.attn; };
    const auto seq_ring = [&](std::uint32_t sg) -> Dev<std::uint8_t>& { return grp != nullptr ? m.group[sg].prefill_ring : m.prefill_ring; };
    const auto seq_capacity = [&](std::uint32_t sg) { return grp != nullptr ? m.group[sg].prefill_capacity : m.prefill_capacity; };
    // BF16 mirrors of member sg's ring / compressed entries (ds41-attn-bf16flash-v1; solo: the full-size ones)
    const auto seq_ring16 = [&](std::uint32_t sg) -> std::uint16_t* { return grp != nullptr ? m.group[sg].ring16.p : m.ring16.p; };
    const auto seq_kv16 = [&](std::uint32_t sg) -> std::uint16_t* { return grp != nullptr ? m.group[sg].kv16.p : m.kv16.p; };
    const auto seq_kv16_held = [&](std::uint32_t sg) -> ds41::Kv16Mirror& { return grp != nullptr ? m.group[sg].kv16_held : m.kv16_held; };
    const bool kv16_reuse = prefill_kv16_reuse();
    const bool index_segments_on = prefill_index_segments();
    // group pass: this rank's dense route of (layer, site) (PrefillGroupPlan::dense); solo: none (the selectors decide)
    const auto grp_route = [&](std::uint32_t layer, std::uint32_t site) {
        return grp != nullptr ? grp->dense.at(std::size_t{layer} * ds41::kDenseSites + site) : prefill_plan::DenseRoute::none;
    };
    const auto pin_exact = [&](std::uint32_t layer, std::uint32_t site) { return grp_route(layer, site) == prefill_plan::DenseRoute::dense_exact; };
    const auto grp_dense = [&](std::uint32_t layer, std::uint32_t site) {
        const auto r = grp_route(layer, site);
        return r == prefill_plan::DenseRoute::dense_exact || r == prefill_plan::DenseRoute::dense_fast ||
               r == prefill_plan::DenseRoute::prompt_tile;
    };
    // the weight dense() needs for the explicit prompt tile (nullptr: the tile is off for this call). Solo: the whole
    // prompt's pin (every call of a pinned prompt, whatever the rows of the call or of the piece). Group pass: only a
    // site whose members all took the tile.
    const auto prompt_weight = [&](std::uint32_t layer, std::uint32_t site, const std::string& name) -> const ManifestTensor* {
        if (!m.prompt_q8_at(layer)) return nullptr;
        if (grp == nullptr && !m.prompt_tile_pinned(layer)) return nullptr;
        if (grp != nullptr && grp_route(layer, site) != prefill_plan::DenseRoute::prompt_tile) return nullptr;
        return m.tensors.at(name);
    };
    m.candidates.zero(st);

    // Engram rows of every token (hash of the whole prompt): inline with overlap
    // off, otherwise a pinned read-ahead producer with independent layer readiness.
    std::vector<std::uint8_t> engram_bytes;
    const std::uint8_t* engram_data = nullptr;
    const std::uint32_t engram_cols = m.model.engram.rows_per_token();
    std::vector<std::uint32_t> engram_layers;
    std::vector<ds41::EngramRowRequest> requests;
    std::unique_ptr<core::HipHostReady> engram_ready;
    std::vector<std::promise<void>> engram_signals;
    std::vector<std::shared_future<void>> engram_futures;
    std::future<double> engram_job;  // destroyed (joined) before gates, promises and requests
    bool engram_split_read = true, engram_layer_blocks = false;
    // Engram rows read in pieces (one read-ahead block per Engram chunk of every layer, in the order the layer runs them):
    // a chunk's kernels wait only for their own rows, so the first Engram layer runs while the rest of its rows still
    // come off the disk (a new prompt's rows are random 4 KiB reads; the layer used to wait for all of them). Same rows,
    // same kernels: bitwise identical. Default on; STRIX_DS41_ENGRAM_PIECE_READ=0: one block per layer / first + rest.
    std::size_t engram_piece_blocks = 0;  // blocks per layer (0: off)
    std::uint32_t engram_piece_rows = 0;
    constexpr auto shape = ds41::dense_geometry::kGeometry;
    constexpr unsigned quarter = shape.engram_rows / Ahead::quarters;
    constexpr std::size_t per_layer = std::size_t{Ahead::capacity} * shape.engram_rows;
    constexpr std::size_t ahead_row_bytes = shape.engram_columns / 256U * 264U;
    constexpr std::size_t pinned_bytes = 2U * Ahead::capacity * ahead_row_bytes;
    constexpr std::size_t tile_elements = std::size_t{quarter} * shape.engram_columns;
    constexpr std::size_t extra = 2U * per_layer * sizeof(float) + pinned_bytes + tile_elements * 2U +
        Ahead::slice * (ahead_row_bytes + shape.engram_columns * sizeof(float)) + 4U * 256U;
    static_assert(extra <= 512U * 1024U * 1024U);
    m.join_engram_ahead();  // the previous run's lookahead: its rows are in the payload cache (or it failed: read below)
    const bool project = [&] {
        if (!overlap_input || !m.staged_gather || !m.pack || (d1_resume && !chain_piece) || !embeds.empty() ||
            !ds41::fast_profile::overlap_engram(m.options.fast_engram)) return false;
        const auto& startup = pair_defaults::profile_resolution();
        const auto* mode = ::strix::levers::raw("STRIX_DS41_ENGRAM_F16_PF");
        return (startup.profile == strix::profile::Name::fast || startup.is_turbo()) && !(mode && *mode == '0');
    }();
    if (!project && m.engram_projection) m.engram_projection.reset();
    auto engram_next = std::exchange(m.engram_next, {});
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (P0 == 0U) m.hasher->reset();
        if (m.hasher->positions() != P0) throw std::logic_error("deepseek41 prefill: Engram history out of step");
        const std::uint32_t per_token = m.hasher->layers() * engram_cols;
        // Windows enumerate local rows in token order. Keep history for every position, table IDs only for this rank.
        std::vector<std::uint64_t> ids(std::size_t{Tn} * per_token);
        std::size_t next_local = 0;
        // Gate only: plain history is the negative control; a full padding sequence is the dead-row oracle.
        std::optional<ds41::EngramHasher> plain_hasher;
        std::vector<std::uint64_t> padding_row, plain_row, oracle_row;
        bool dead_matches = true, dead_differs = false;
        if (m.options.verify_embed_extras && !embeds.empty()) {
            plain_hasher = *m.hasher;
            plain_row.resize(per_token);
            oracle_row.resize(per_token);
            ds41::EngramHasher padding(m.model.engram);
            const auto all = padding.hash_sequence(std::vector<std::uint32_t>(m.model.engram.max_ngram_size, m.model.engram.pad_id));
            padding_row.assign(all.end() - per_token, all.end());
        }
        for (std::uint32_t t = 0; t < T; ++t) {
            if (grp != nullptr && t != 0U) {  // a member's history starts at its first row (nobody continues the hasher after a group pass)
                for (std::uint32_t sg = 1; sg < nseg; ++sg)
                    if (seg_row0[sg] == t) m.hasher->reset();
            }
            // a provided (image) row is a dead n-gram position
            const auto token = !embed_extras.empty() && embed_extras[t] != 0U ? ds41::engram_dead_token(tokens[t]) : tokens[t];
            const bool owned = next_local < global_row.size() && global_row[next_local] == t;
            if (!owned && !plain_hasher) {
                m.hasher->advance(token);
                continue;
            }
            auto one = owned ? std::span(ids).subspan(next_local * per_token, per_token) : std::span(oracle_row);
            m.hasher->push(token, one);
            if (owned) ++next_local;
            if (plain_hasher) {
                plain_hasher->push(tokens[t], plain_row);
                if (embed_extras[t] != 0U) {
                    dead_matches = dead_matches && std::equal(one.begin(), one.end(), padding_row.begin());
                    dead_differs = dead_differs || !std::equal(one.begin(), one.end(), plain_row.begin());
                }
            }
        }
        if (next_local != Tn) throw std::logic_error("deepseek41 prefill: unordered Engram window rows");
        result.embed_dead_hash_checked = dead_matches && dead_differs;
        requests.reserve(m.engram_requests(Tn));
        for (std::uint32_t li = 0; li < m.model.engram.layer_ids.size(); ++li) {
            if (m.model.engram.layer_ids[li] < m.options.first_layer || m.model.engram.layer_ids[li] >= m.options.layers) continue;
            engram_layers.push_back(li);
            for (std::uint32_t t = 0; t < Tn; ++t)  // this rank's rows
                for (std::uint32_t k = 0; k < engram_cols; ++k)
                    requests.push_back({li, ids[std::size_t{t} * per_token + li * engram_cols + k]});
        }
        // lookahead: this rank's Engram rows of the next run (its history continues this run's), read after this run's own
        if (!project || !Tn || incoming.rows != Tn || incoming.piece != std::min(C, Tn) ||
            !incoming.matches(P0, tokens, m.engram_ahead_requests, requests)) incoming.done = 0;
        m.engram_ahead_requests.clear();
        if (!requests.empty()) (void)m.ensure_engram_reader();
        if (grp == nullptr && !engram_next.empty() && !requests.empty() && m.engram_reader && m.engram_reader->payload_cache()) {  // without a cache nothing is reused
            if (rank_global_rows(split, T, W, me, owners) != global_row) throw std::logic_error("deepseek41 prefill: Engram lookahead row map");
            const auto Tx = static_cast<std::uint32_t>(engram_next.size());
            const bool split_next = m.distributed() && m.options.row_split && Tx >= m.split_min_rows;
            const auto next_rows = rank_global_rows(split_next, Tx, W, me,
                ds41::prefill_tuning::window_owners(Tx, W, full_split && !m.options.cone));
            // Separate allocations: the ordinary Engram temporaries alias live FFN storage.
            const auto local_count = static_cast<unsigned>(next_rows.size());
            const auto piece = std::min(C, local_count);
            if (project && local_count <= Ahead::capacity && piece && piece % Ahead::slice == 0 &&
                engram_layers.size() <= 2U && std::ranges::all_of(engram_layers, [&](auto li) {
                    return m.options.shared_engram_f8.contains("blk." + std::to_string(m.model.engram.layer_ids[li]) + ".engram_kv.weight");
                })) {
                if (!m.engram_projection) {
                    std::size_t available = 0, total = 0;
                    if (hipMemGetInfo(&available, &total) == hipSuccess && available >= 2U * extra) {
                        auto cache = std::make_unique<Impl::ProjectionCache>();
                        cache->output = Dev<float>(2U * per_layer);
                        cache->input = Dev<float>(Ahead::slice * shape.engram_columns);
                        cache->rows = Dev<std::uint8_t>(Ahead::slice * ahead_row_bytes);
                        cache->tile = Dev<std::uint16_t>(tile_elements);
                        check(strix::host_pin::allocate(reinterpret_cast<void**>(&cache->pinned), pinned_bytes, hipHostMallocDefault),
                              "engram lookahead pinned");
                        m.engram_projection = std::move(cache);
                    }
                }
                if (m.engram_projection) {
                    m.engram_projection->ready.store(false, std::memory_order_relaxed);
                    outgoing.start = P0 + T;
                    outgoing.rows = local_count;
                    outgoing.piece = piece;
                }
            }
            ds41::EngramHasher h = *m.hasher;
            std::vector<std::uint64_t> nids(next_rows.size() * per_token);
            std::size_t local = 0;
            for (std::uint32_t t = 0; t < Tx; ++t) {
                if (local < next_rows.size() && next_rows[local] == t) {
                    h.push(engram_next[t], std::span(nids).subspan(local * per_token, per_token));
                    ++local;
                } else h.advance(engram_next[t]);
            }
            for (const auto li : engram_layers)
                for (std::size_t t = 0; t < next_rows.size(); ++t)
                    for (std::uint32_t k = 0; k < engram_cols; ++k)
                        m.engram_ahead_requests.push_back({li, nids[std::size_t{t} * per_token + li * engram_cols + k]});
        }
        if (outgoing.piece) outgoing.tokens = std::move(engram_next);
        auto* const projection = outgoing.piece ? m.engram_projection.get() : nullptr;
        static strix::lever_cache<bool> ahead_log_cache{[] { return strix::envcfg::flag("STRIX_DS41_ENGRAM_LOOKAHEAD_LOG", false); }};
        const bool ahead_log = ahead_log_cache.get();
        const auto own_stats = ahead_log && m.engram_reader ? m.engram_reader->stats() : ds41::EngramReaderStats{};
        const auto start_ahead = [&m, P0, T, own_stats, ahead_log, projection] {  // after this run's own read (the reader serves one caller at a time)
            if (ahead_log && m.engram_reader) {
                const auto s = m.engram_reader->stats();
                std::fprintf(stderr, "engram lookahead: run at %u, %u rows: own read %llu requests, %llu cache hits, %llu misses, %.3f s busy; next run %zu requests\n",
                             P0, T, static_cast<unsigned long long>(s.requests - own_stats.requests),
                             static_cast<unsigned long long>(s.payload_hits - own_stats.payload_hits),
                             static_cast<unsigned long long>(s.payload_misses - own_stats.payload_misses), s.busy_seconds - own_stats.busy_seconds,
                             m.engram_ahead_requests.size());
            }
            if (m.engram_ahead_requests.empty()) return;
            try {  // no thread: the next run reads its rows itself
                m.engram_ahead = std::thread([&m, ahead_log, projection] {
                    const auto t0 = std::chrono::steady_clock::now();
                    try {
                        const auto size = m.engram_ahead_requests.size() * 264U;
                        if (projection) {
                            std::span payload(projection->pinned, size);
                            m.engram_reader->read(m.engram_ahead_requests, payload);
                            if (Ahead::safe(payload)) projection->ready.store(true, std::memory_order_release);
                        } else {
                            m.engram_ahead_out.resize(size);
                            m.engram_reader->read(m.engram_ahead_requests, m.engram_ahead_out);
                        }
                    } catch (...) {  // a warm-up only: the next run reads what the cache misses
                    }
                    if (ahead_log) std::fprintf(stderr, "engram lookahead: next run's %zu requests read in %.3f s\n", m.engram_ahead_requests.size(), seconds_since(t0));
                });
            } catch (const std::system_error&) {
            }
        };
        const std::size_t bytes = requests.size() * ds41::engram_row_bytes;
        if (m.overlap) {
            if (m.engram_pinned_bytes < bytes) {
                if (m.engram_pinned != nullptr) check(strix::host_pin::release(m.engram_pinned), "engram pinned");
                m.engram_pinned = nullptr;
                m.engram_pinned_bytes = 0;
                check(strix::host_pin::allocate(reinterpret_cast<void**>(&m.engram_pinned), bytes, hipHostMallocDefault), "engram pinned");
                m.engram_pinned_bytes = bytes;
            }
            engram_data = m.engram_pinned;
            if (!requests.empty())
            {
                engram_split_read = strix::ds41::engram_split_read_default();
                engram_layer_blocks = structure_enabled("STRIX_DS41_ENGRAM_DEVICE_READY", true);
                // OFF retains the qualified first/rest read order. ON generalises
                // the same shared read-ahead loop to independently ready layers.
                const std::size_t layer_requests = std::size_t{Tn} * engram_cols;
                std::vector<std::size_t> offsets{0};
                static strix::lever_cache<bool> piece_read_cache{[] { return strix::envcfg::flag("STRIX_DS41_ENGRAM_PIECE_READ", true, strix::EnvFlagMatch::exact); }};
                const bool piece_read = piece_read_cache.get();
                if (engram_split_read && !engram_layer_blocks && Tn > 0U && piece_read) {
                    engram_piece_rows = m.task != nullptr && m.task->opt.engram_rows != 0U ? std::min(m.task->opt.engram_rows, C) : C;
                    engram_piece_blocks = (Tn + engram_piece_rows - 1U) / engram_piece_rows;
                    offsets.clear();
                    for (std::size_t at = 0; at < requests.size(); at += layer_requests)
                        for (std::size_t r0 = 0; r0 < Tn; r0 += engram_piece_rows) offsets.push_back(at + r0 * engram_cols);
                } else if (engram_split_read) {
                    if (engram_layer_blocks)
                        for (std::size_t at = layer_requests; at < requests.size(); at += layer_requests) offsets.push_back(at);
                    else if (engram_layers.size() >= 2U) offsets.push_back(layer_requests);
                }
                offsets.push_back(requests.size());
                const std::size_t blocks = offsets.size() - 1U;
                engram_signals = std::vector<std::promise<void>>(blocks);
                for (auto& signal : engram_signals) engram_futures.push_back(signal.get_future().share());
                if (engram_layer_blocks)
                    engram_ready = std::make_unique<core::HipHostReady>(blocks, st);
                engram_job = std::async(std::launch::async, [&m, &requests, &engram_signals, &engram_ready,
                                                           blocks, offsets = std::move(offsets), start_ahead]() {
                    const auto t1 = std::chrono::steady_clock::now();
                    const std::span<const ds41::EngramRowRequest> all(requests);
                    core::read_ahead_blocks(blocks,
                        [&](std::size_t block) {
                            m.engram_reader->read(all.subspan(offsets[block], offsets[block + 1U] - offsets[block]),
                                std::span<std::uint8_t>(m.engram_pinned + offsets[block] * 264U, (offsets[block + 1U] - offsets[block]) * 264U));
                        },
                        [&](std::size_t block) {
                            engram_signals[block].set_value();
                            if (engram_ready) engram_ready->publish(block);
                        },
                        [&](std::size_t block) {
                            std::memset(m.engram_pinned + offsets[block] * 264U, 0, (offsets[block + 1U] - offsets[block]) * 264U);
                        });
                    const double s = seconds_since(t1);
                    start_ahead();
                    return s;
                });
            }
        } else {
            engram_bytes.resize(bytes);
            if (!requests.empty()) m.engram_reader->read(requests, engram_bytes);
            engram_data = engram_bytes.data();
            if (!requests.empty()) start_ahead();
        }
        result.engram_seconds = seconds_since(t0);
    }
    const auto packed_quarter = [&](const auto* weights, unsigned q, std::uint16_t* tile,
                                    const float* input, float* output, unsigned rows, bool unpack) {
        ds41::F16RowsView view;
        view.width = view.x_stride = shape.engram_columns;
        view.count = quarter;
        view.out_stride = shape.engram_rows;
        view.x = input;
        view.out = output + q * quarter;
        view.weight = tile;
        view.rows = rows;
        if (unpack) {
            const auto* src = weights + std::size_t{q} * quarter * ds41::f8_row_bytes(view.width);
            core::mxfp8_quant::unpack_rows_f16<_Float16><<<dim3((view.width + 255U) / 256U, quarter), 256, 0, st>>>(
                src, view.width, tile);
            check(hipGetLastError(), "unpack Engram projection");
        }
        ds41::enqueue_engram_f16_rows(view, st, m.options.fast_engram);
    };
    // st orders the preceding injection before reuse of its cache slot. Only
    // publish a ticket after a successful run. No host wait on speculative I/O.
    bool consumed[2]{};
    const auto project_slice = [&] {
        if (!outgoing.piece || !m.engram_projection->ready.load(std::memory_order_acquire)) return;
        auto& cache = *m.engram_projection;
        const auto [slot, q, r] = outgoing.next();
        if (slot >= engram_layers.size() || (incoming.prefix(slot, 0) && !consumed[slot])) return;
        const auto id = m.model.engram.layer_ids[engram_layers[slot]];
        const auto* weights = m.options.shared_engram_f8.at("blk." + std::to_string(id) + ".engram_kv.weight");
        const auto* src = cache.pinned + (slot * outgoing.rows + r) * ahead_row_bytes;
        check(hipMemcpyAsync(cache.rows.p, src, Ahead::slice * ahead_row_bytes, hipMemcpyHostToDevice, st), "engram ahead rows");
        ds41::enqueue_engram_rows_bf16(cache.rows.p, Ahead::slice * engram_cols, cache.input.p, st);
        packed_quarter(weights, q, cache.tile.p, cache.input.p,
                       cache.output.p + slot * per_layer + r * shape.engram_rows, Ahead::slice, r == 0);
        outgoing.done += Ahead::slice;
    };
    const auto join_engram = [&](std::uint32_t layer, std::uint32_t row = 0xFFFFFFFFU) {  // row: the piece starting there
        if (!engram_job.valid()) return;
        if (layer != 0xFFFFFFFFU && (engram_piece_blocks != 0U) != (row != 0xFFFFFFFFU)) return;  // pieces: joined per piece
        const auto t0 = std::chrono::steady_clock::now();
        if (layer != 0xFFFFFFFFU) {
            const auto& ids = m.model.engram.layer_ids;
            const auto li = static_cast<std::uint32_t>(std::find(ids.begin(), ids.end(), layer) - ids.begin());
            const auto at = static_cast<std::size_t>(std::find(engram_layers.begin(), engram_layers.end(), li) - engram_layers.begin());
            const auto block = engram_piece_blocks != 0U ? at * engram_piece_blocks + row / engram_piece_rows
                               : !engram_split_read ? 0U : engram_layer_blocks ? at : std::min<std::size_t>(at, 1U);
            if (engram_ready) engram_ready->wait(block, st);
            else engram_futures.at(block).get();
        } else {
            result.engram_seconds += engram_job.get(); // propagates I/O failure before publishing run state
        }
        result.engram_wait_seconds += seconds_since(t0); // host submission/wait only, not a device timing
    };
    const auto engram_slot = [&](std::uint32_t layer) {
        const auto& ids = m.model.engram.layer_ids;
        const auto li = static_cast<std::uint32_t>(std::find(ids.begin(), ids.end(), layer) - ids.begin());
        return static_cast<unsigned>(std::find(engram_layers.begin(), engram_layers.end(), li) - engram_layers.begin());
    };

    Dev<std::uint32_t> run_tokens;  // overlap off: allocated per run
    const std::uint32_t* dtokens = nullptr;
    {
        std::vector<std::uint32_t> local_tokens(Tn);
        for (std::uint32_t l = 0; l < Tn; ++l) local_tokens[l] = tokens[global_row[l]];
        if (m.overlap) {
            if (Tn != 0U) m.dtokens.upload(local_tokens, st);
            dtokens = m.dtokens.p;
        } else {
            run_tokens = Dev<std::uint32_t>(Tn);
            run_tokens.upload(local_tokens, st);
            dtokens = run_tokens.p;
        }
    }
    // Provided embedding rows: this rank's rows of the splice, as (local row, rows, source) pieces, staged on the device;
    // the router's per-row image flag. A text run uploads nothing (the flags stay zero).
    struct EmbedPiece {
        std::uint32_t local = 0, rows = 0;
        std::size_t embed_at = 0;  // first row in embed_stage
    };
    std::vector<EmbedPiece> embed_pieces;
    // verify_embed_extras: this rank's first image row and first text row, whose residual streams the Engram check
    // compares across every Engram layer (upstream: an image row passes the layer unchanged, a text row does not).
    std::uint32_t verify_image_row = UINT32_MAX, verify_text_row = UINT32_MAX;
    if (!embeds.empty() || m.image_rows_set) {
        const std::size_t embed_width = c.hidden_size;
        std::vector<std::uint8_t> embed_flags(Tn, 0);
        std::vector<std::uint32_t> embed_local(T, UINT32_MAX);
        for (std::uint32_t l = 0; l < Tn; ++l) {
            embed_local[global_row[l]] = l;
            if (!embed_extras.empty()) embed_flags[l] = embed_extras[global_row[l]];
        }
        // A shorter replacement must also erase flags beyond its own rows before declaring the buffer clean.
        if (m.image_rows_set) m.image_rows.zero(st);
        if (Tn != 0U) m.image_rows.upload(embed_flags, st);
        m.image_rows_set = std::find(embed_flags.begin(), embed_flags.end(), std::uint8_t{1}) != embed_flags.end();
        if (m.options.verify_embed_extras && m.image_rows_set) {
            // Known-effect fixture on an actual uploaded image flag: zero scores, text selects 0, image selects 1.
            const auto at = static_cast<std::size_t>(std::find(embed_flags.begin(), embed_flags.end(), std::uint8_t{1}) - embed_flags.begin());
            verify_image_row = static_cast<std::uint32_t>(at);
            if (const auto text = std::find(embed_flags.begin(), embed_flags.end(), std::uint8_t{0}); text != embed_flags.end())
                verify_text_row = static_cast<std::uint32_t>(text - embed_flags.begin());
            Dev<float> x(256), weight(256 * 256), bias(256), image_bias(256), scores(256), weights(1);
            Dev<std::uint32_t> selected(1);
            x.zero(st);
            weight.zero(st);
            std::vector<float> b(256, 0.0F), bi(256, 0.0F);
            b[0] = 2.0F;
            bias.upload(b, st);
            bi[1] = 2.0F;
            image_bias.upload(bi, st);
            ds41::RouterView v;
            v.x = x.p; v.weight = weight.p; v.bias = bias.p; v.bias_image = image_bias.p;
            v.image_rows = m.image_rows.p + at;
            v.rows = 1; v.hidden = 256; v.experts = 256; v.top_k = 1;
            v.scores = scores.p; v.ids = selected.p; v.weights = weights.p;
            ds41::enqueue_prefill_router(v, st);
            const auto image_id = download(selected.p, 1, st).front();
            v.image_rows = nullptr;
            ds41::enqueue_prefill_router(v, st);
            result.embed_image_router_checked = image_id == 1U && download(selected.p, 1, st).front() == 0U;
        }
        std::size_t embed_at = 0;
        for (const auto& seg : embeds.segments)
            for (std::uint32_t i = 0; i < seg.rows; ++i)
                if (embed_local[seg.run_row + i] != UINT32_MAX) ++embed_at;
        if (embed_at > m.embed_stage.n / embed_width) m.embed_stage = Dev<std::uint16_t>(embed_at * embed_width);
        embed_at = 0;
        for (const auto& seg : embeds.segments) {
            for (std::uint32_t i = 0; i < seg.rows;) {  // maximal pieces of consecutive local rows
                const std::uint32_t piece_local = embed_local[seg.run_row + i];
                if (piece_local == UINT32_MAX) {
                    ++i;
                    continue;
                }
                std::uint32_t piece_rows = 1;
                while (i + piece_rows < seg.rows && embed_local[seg.run_row + i + piece_rows] == piece_local + piece_rows) ++piece_rows;
                check(hipMemcpyAsync(m.embed_stage.p + embed_at * embed_width, seg.data + std::size_t{i} * embed_width, std::size_t{piece_rows} * embed_width * 2U,
                                     hipMemcpyHostToDevice, st), "embed rows upload");
                embed_pieces.push_back({piece_local, piece_rows, embed_at});
                embed_at += piece_rows;
                i += piece_rows;
            }
        }
    }
    // dense-site routes by (rows, groups): one "expert" per group, slot = row * groups + group (overlap: kept across runs)
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::unique_ptr<DeviceSiteRoutes>> run_routes;
    auto& route_cache = m.overlap ? m.route_cache : run_routes;
    const auto site_routes = [&](std::uint32_t n, std::uint32_t groups) -> const ds41::PrefillExpertAssignmentsView& {
        auto& slot = route_cache[{n, groups}];
        if (!slot) slot = std::make_unique<DeviceSiteRoutes>(ds41::prefill_site_routes(n, groups, 16U), st);
        return slot->view;
    };
    const auto stream_now = [&] { return m.streams[m.cur].p; };
    const std::size_t stream_row = std::size_t{hc} * H;
    std::int32_t timed_layer = -1;
    auto t_layer = std::chrono::steady_clock::now();
    double comm_at_layer = 0.0, blocked_at_layer = 0.0, attn_s = 0.0, moe_s = 0.0;
    const auto comm_seconds = [&] { return m.distributed() ? m.options.communicator->stats().seconds : 0.0; };
    const auto blocked_seconds = [&] { return m.distributed() ? m.options.communicator->stats().finish_wait : 0.0; };
    const auto sync_time = [&](double& acc, auto&& body) {
        if (!m.options.timing) {
            body();
            return;
        }
        check(hipStreamSynchronize(st), "timing");
        const auto t0 = std::chrono::steady_clock::now();
        body();
        check(hipStreamSynchronize(st), "timing");
        acc += seconds_since(t0);
    };
    const auto close_layer = [&] {
        if (!m.options.timing || timed_layer < 0) return;
        check(hipStreamSynchronize(st), "layer end");
        result.layers[static_cast<std::size_t>(timed_layer)] = {seconds_since(t_layer), attn_s, moe_s, comm_seconds() - comm_at_layer,
                                                                 blocked_seconds() - blocked_at_layer};
    };
    auto t_head = t_run;

    std::vector<std::uint32_t> trace_router;  // options.trace: this layer's router ids until the layer's end
    const bool hc_fuse = prefill_hc_fuse();
    bool hc_mixed = false;  // hc_fuse: the next site's mixes came with the expansion before it
    const bool hc_collapse = hc_fuse && prefill_hc_collapse();
    bool packed_ffn = false;  // only between an attention collapse and its FFN expansion
    bool hc_collapsed = false;  // hc_collapse: the next site's collapsed rows are in x (written with the expansion)
    // hc_fuse, world 2: the MoE step's canonical rank sum y = (shared + low) + high is not stored; the ffn hc_post reads its
    // three terms where it read y (HcSiteView::sub_low / sub_high: the same expression and order, same bits). The terms, and
    // the staged half-sum lease holding one of them, wait here for that step; any other step stores y first (the old form).
    // The terms' buffers are rewritten only by the next layer's MoE; no task cut() lies between the sum and that hc_post.
    struct PendingSum {
        int layer = -1;
        std::uint32_t o0 = 0, rows = 0;
        const float *shared = nullptr, *low = nullptr, *high = nullptr;
    } pending_sum;
    std::optional<xport::Ds41HalfSumStagedExchange<PrefillRawCommunicator, hipStream_t, dist::Tag>> half_sum_lease;
    const auto settle_sum = [&](bool store) {  // store: y = the canonical sum (no reader takes the terms)
        if (pending_sum.layer >= 0 && store)
            ds41::enqueue_canonical_sum(pending_sum.shared, pending_sum.low, pending_sum.high, std::size_t{pending_sum.rows} * H,
                                        m.y.p + std::size_t{pending_sum.o0} * H, st);
        pending_sum = PendingSum{};
        if (half_sum_lease) half_sum_lease->release(st);
        half_sum_lease.reset();
    };
    // the collapse's mixes of a site from row r0 (attn: the previous layer's ffn mixes, identity before the first)
    const auto collapse_mixes = [&](const std::string& site, std::uint32_t r0) -> const ds41::HcMix* {
        return site == "attn" ? (m.identity_pre ? nullptr : m.mix_ffn.p + r0) : m.mix_attn.p + r0;
    };
    for (const auto& s : m.plan.steps) {
        const auto layer = static_cast<std::uint32_t>(std::max(s.layer, 0));
        // the MoE sum's only reader is this layer's ffn hc_post: every other step sees y stored
        if (pending_sum.layer >= 0 && !(s.op == Op::hc_post && s.site == "ffn" && s.layer == pending_sum.layer)) settle_sum(true);
        m.dense_exact = s.layer >= 0 && layer >= m.exact_dense_from;
        if (defer && (s.layer < 0 ? s.op == Op::head || s.op == Op::argmax : layer >= first_decoder)) {
            // deferred decoder: only a compressed-KV source's attention input and its compressor run (no head)
            const bool source = s.layer >= 0 && m.roles[layer].owns_kv;
            if (!source || !(s.op == Op::attention || ((s.op == Op::hc_mix || s.op == Op::hc_pre || s.op == Op::rms_norm) && s.site == "attn")))
                continue;
        }
        if (s.layer >= 0 && s.layer != cut_layer) {  // a layer starts: hc / norms / q_a / kv (and Engram)
            if (cut_layer >= 0) cut(PrefillUnitLevel::layer, s.layer, "pre");
            else if (m.task != nullptr) m.task->layer = s.layer, m.task->kind = "setup+pre";
            cut_layer = s.layer;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            const auto end = defer ? first_decoder : m.options.layers;
            if (stage_prompt && layer < end) m.options.native->stage_prompt(layer, Tn - lrows[layer].o0);
            if (m.options.native && !transient_experts && !native_union && layer < end) m.options.native->hold(layer, end, stage_full);
#endif
        }
        if (s.op == Op::head) cut(PrefillUnitLevel::layer, -1, "head");
        if (s.op == Op::hc_mix && s.site == "ffn") cut(PrefillUnitLevel::phase, s.layer, "ffn");  // ffn hc / norm, router, shared expert, MoE input
        const std::string p = "blk." + std::to_string(layer) + ".";
        // Group and bounded replay row counts do not represent the solo dense plan.
        const bool solo_wmma = !m.dense_exact && m.grp == nullptr && bounded == 0U;
        const Rows R0 = s.layer >= 0 ? rows[layer] : Rows{};   // global rows
        const Rows L0 = s.layer >= 0 ? lrows[layer] : Rows{};  // this rank's rows
        const std::uint32_t o0 = L0.o0, no = Tn - o0;  // this rank's output rows of the layer
        if (s.layer >= 0 && s.layer != timed_layer) {
            close_layer();
            timed_layer = s.layer;
            t_layer = std::chrono::steady_clock::now();
            comm_at_layer = comm_seconds();
            blocked_at_layer = blocked_seconds();
            attn_s = moe_s = 0.0;
        }
        if (s.op == Op::head) {
            close_layer();
            t_head = std::chrono::steady_clock::now();
        }
        switch (s.op) {
        case Op::embed:
            if (Tn != 0U) ds41::enqueue_embedding(m.devh("token_embd.weight"), dtokens, Tn, H, stream_now(), st);  // row_split: a rank may own no row
            for (const auto& e : embed_pieces)  // provided rows replace the lookup, in every residual stream copy
                strix::session::enqueue_embed_splice(stream_now(), hc, m.embed_stage.p + e.embed_at * H, H, embeds.format, e.local, e.rows, st);
            m.identity_pre = true;
            break;
        case Op::engram: {  // encoder layers only: every row
            join_engram(layer);
            const auto slot = engram_slot(layer);
            const auto* erow = engram_data + slot * std::size_t{Tn} * engram_cols * 264U;
            // pieces of E rows (C; a task: its engram_rows, every kernel here is per row: same bits); task units: one per
            // piece (padded to the rank with more pieces)
            const std::uint32_t E = m.task != nullptr && m.task->opt.engram_rows != 0U ? std::min(m.task->opt.engram_rows, C) : C;
            std::uint32_t engram_cut = 0;
            const std::uint32_t engram_most = (std::max(Tn, Tp) + E - 1U) / E;
            const auto residual_row = [&](std::uint32_t row) {
                return row == UINT32_MAX ? std::vector<float>{} : download(stream_now() + std::size_t{row} * stream_row, stream_row, st);
            };
            const auto image_before = residual_row(verify_image_row), text_before = residual_row(verify_text_row);
            for (std::uint32_t r0 = 0; r0 < Tn; r0 += E) {
                const std::uint32_t n = std::min(E, Tn - r0);
                cut(PrefillUnitLevel::finest, s.layer, "engram");
                ++engram_cut;
                join_engram(layer, r0);  // piece blocks: this chunk's rows only (else joined above)
                const bool cached = !r0 && incoming.prefix(slot, 0);
                float* const kv = cached ? m.engram_projection->output.p + slot * per_layer : m.ekv.p;
                if (!cached || incoming.prefix(slot, Ahead::quarters - 1U) < n) {
                    check(hipMemcpyAsync(m.erows.p, erow + std::size_t{r0} * engram_cols * 264U, std::size_t{n} * engram_cols * 264U,
                                         hipMemcpyHostToDevice, st), "engram rows");
                    ds41::enqueue_engram_rows_bf16(m.erows.p, n * engram_cols, m.emb.p, st);
                    const auto name = p + "engram_kv.weight";
                    if (const auto packed = m.options.shared_engram_f8.find(name); packed != m.options.shared_engram_f8.end()) {
                        for (unsigned q = 0; q < Ahead::quarters; ++q) {
                            const unsigned first = cached ? incoming.prefix(slot, q) : 0U;
                            if (first < n)
                                packed_quarter(packed->second, q, m.engram_tile.p, m.emb.p + first * shape.engram_columns,
                                               kv + first * shape.engram_rows, n - first, true);
                        }
                    } else {
                        ds41::F16RowsView v;
                        v.width = v.x_stride = engram_cols * 256U;
                        v.count = v.out_stride = H * (hc + 1U);
                        v.x = m.emb.p;
                        v.rows = n;
                        v.out = kv;
                        v.weight = m.devh(name);
                        ds41::enqueue_engram_f16_rows(v, st, m.options.fast_engram);
                    }
                }
                ds41::enqueue_engram_inject(stream_now() + std::size_t{r0} * stream_row, kv, m.devf(p + "engram_q_norm.weight"),
                                            m.devf(p + "engram_k_norm.weight"), n, H, 1e-20F, st,
                                            m.image_rows_set ? m.image_rows.p + r0 : nullptr);  // image rows: gate 0 (upstream)
            }
            if (incoming.done) consumed[slot] = true;
            for (; engram_cut < engram_most; ++engram_cut) cut(PrefillUnitLevel::finest, s.layer, "engram.pad");
            if (!m.overlap) check(hipStreamSynchronize(st), "engram");  // overlap: pinned rows, alive until the run's end
            if (!image_before.empty() || !text_before.empty())
                result.observe_embed_engram(image_before, residual_row(verify_image_row),
                                            text_before, residual_row(verify_text_row));
            break;
        }
        case Op::hc_mix: {
            if (no == 0U) break;  // row_split: none of this layer's output rows is this rank's
            if (hc_mixed) {  // computed with the expansion before it
                hc_mixed = false;
                break;
            }
            ds41::HcMixView v;
            v.stream = stream_now() + std::size_t{o0} * stream_row;
            v.fn = m.devh(s.weights[0]);
            v.base = m.devf(s.weights[1]);
            v.scale = m.devf(s.weights[2]);
            v.rows = no;
            v.hidden = H;
            v.iters = c.hc_sinkhorn_iters;
            v.hc_eps = static_cast<float>(c.hc_eps);
            v.norm_eps = 1e-20F;
            v.out = (s.site == "attn" ? m.mix_attn.p : m.mix_ffn.p) + o0;
            v.partial = m.mix_partial.p;
            ds41::enqueue_hc_mixes(v, st);
            break;
        }
        case Op::hc_pre: {
            const std::uint32_t r0 = s.site == "attn" ? L0.x0 : o0;
            if (r0 == Tn || hc_fuse) break;  // hc_fuse: read by the site's RMSNorm
            ds41::enqueue_hc_collapse(stream_now() + std::size_t{r0} * stream_row, collapse_mixes(s.site, r0), Tn - r0, H,
                                      m.x.p + std::size_t{r0} * H, st);
            break;
        }
        case Op::rms_norm: {
            // x in place (+ its A8 for q_a / kv / the experts); qr in place + its A8 for q_b
            const bool q = s.site == "q";
            const std::uint32_t r0 = s.site == "attn" ? L0.x0 : o0, n = q ? QA : H;
            if (r0 == Tn) break;
            ds41::NormView v;
            v.x = (q ? m.qr.p : m.x.p) + std::size_t{r0} * n;
            v.x_stride = n;
            v.weight = m.devf(s.weights[0]);
            v.rows = Tn - r0;
            v.n = n;
            v.eps = 1e-20F;
            v.out = const_cast<float*>(v.x);
            v.out_stride = n;
            if (!q && hc_collapsed) hc_collapsed = false;  // x holds the collapse, as hc_pre would have written it
            else if (!q && hc_fuse) {  // the collapse of the stream, as hc_pre
                v.x = nullptr;
                v.x_stride = 0;
                v.hc_stream = stream_now() + std::size_t{r0} * stream_row;
                v.mixes = collapse_mixes(s.site, r0);
            }
            v.codes = (q ? m.qcodes.p : m.xcodes.p) + std::size_t{r0} * n;
            v.deltas = (q ? m.qdeltas.p : m.xdeltas.p) + std::size_t{r0} * n / 32U;
            // Neither Q8_0 dense nor expert inputs consume the signed group sums.
            if (!skip_norm_sums) v.sums = (q ? m.qsums.p : m.xsums.p) + std::size_t{r0} * n / 32U;
            v.a8_stride = n;
            if (m.fast_at(q ? 4U : 3U, layer)) {
                auto& b = q ? m.qr16 : m.x16;
                if (b.n == 0U) b = Dev<std::uint16_t>(q ? m.qr.n : m.x.n);
                v.f16 = b.p + std::size_t{r0} * n;
                v.f16_stride = n;
            }
            ds41::enqueue_norm(v, st);
            break;
        }
        case Op::q_a: case Op::kv: {
            const std::uint32_t r0 = s.op == Op::q_a ? o0 : L0.k0;
            if (r0 == Tn) break;
            if (const auto* site = m.trellis_site(s.weights[0])) {  // STRIX_DS41_TRELLIS_PREFILL: the batch forward's site
                ds41::enqueue_trellis_linear_staged(*site, m.x.p + std::size_t{r0} * H,
                                                    s.op == Op::q_a ? m.qr.p + std::size_t{r0} * QA : m.kv.p + std::size_t{r0} * D, Tn - r0, H,
                                                    s.op == Op::q_a ? QA : D, false, st);
                break;
            }
            const bool fp16 = m.fp16_at(s.op == Op::q_a ? 1U : 2U, layer, Tn - r0);
            if (m.options.fp16_fast && fp16) {
                // q_a || kv: one GEMM over rows [min(o0, k0), Tn) when both are FP16 here (run at q_a, skipped at kv); never
                // when either is a bound trellis site (that one runs on its own above)
                const bool joint = o0 < Tn && L0.k0 < Tn && m.fp16_at(1U, layer, Tn - o0) && m.fp16_at(2U, layer, Tn - L0.k0) &&
                                   m.trellis_site(p + "attn_q_a.weight") == nullptr && m.trellis_site(p + "attn_kv.weight") == nullptr;
                if (joint && s.op == Op::kv) break;
                ds41::Q8A8DensePrefillView v[2];
                unsigned count = 0;
                for (const Op op : {Op::q_a, Op::kv}) {
                    if (op != s.op && !joint) continue;
                    auto& d = v[count++];
                    const std::uint32_t d0 = op == Op::q_a ? o0 : L0.k0;
                    d.weight = m.dev(op == Op::q_a ? s.weights[0] : p + "attn_kv.weight");
                    d.width = H;
                    d.count = op == Op::q_a ? QA : D;
                    d.rows = Tn - d0;
                    d.x_stride = H;
                    d.out = op == Op::q_a ? m.qr.p + std::size_t{d0} * QA : m.kv.p + std::size_t{d0} * D;
                    d.out_stride = d.count;
                }
                const std::uint32_t first = joint ? std::min(o0, L0.k0) : r0;
                m.fast(v, count, Tn - first, m.x16.p + std::size_t{first} * H, H, nullptr, st);
                break;
            }
            if (fp16 || (s.op == Op::q_a ? m.dense_q_a : m.dense_kv)) {
                ds41::Q8A8DensePrefillView v;
                v.weight = m.dev(s.weights[0]);
                v.width = H;
                v.count = s.op == Op::q_a ? QA : D;
                v.codes = m.xcodes.p + std::size_t{r0} * H;
                v.deltas = m.xdeltas.p + std::size_t{r0} * H / 32U;
                v.rows = Tn - r0;
                v.x_stride = H;
                v.out = s.op == Op::q_a ? m.qr.p + std::size_t{r0} * QA : m.kv.p + std::size_t{r0} * D;
                v.out_stride = v.count;
                v.exact = pin_exact(layer, s.op == Op::q_a ? ds41::kDenseQa : ds41::kDenseKv);
                m.dense(v, m.x.p + std::size_t{r0} * H, st, fp16,
                        prompt_weight(layer, s.op == Op::q_a ? ds41::kDenseQa : ds41::kDenseKv, s.weights[0]));
                break;
            }
            ds41::Q8A8PrefillView v;
            v.weight = m.dev(s.weights[0]);
            v.width = H;
            v.groups = 1;
            v.per_group = s.op == Op::q_a ? QA : D;
            v.routes = site_routes(Tn - r0, 1U);
            v.codes = m.xcodes.p + std::size_t{r0} * H;
            v.deltas = m.xdeltas.p + std::size_t{r0} * H / 32U;
            v.out = (s.op == Op::q_a ? m.qr.p + std::size_t{r0} * QA : m.kv.p + std::size_t{r0} * D);
            ds41::enqueue_q8_0_a8_prefill(v, st);
            break;
        }
        case Op::q_b: case Op::window_write: case Op::compress: case Op::index: case Op::o_a: case Op::o_b:
            break;  // inside the attention step
        case Op::attention: {
            cut(PrefillUnitLevel::phase, s.layer, "attn");  // projections, window K/V + compressor
            sync_time(attn_s, [&] {
                const auto& r = m.roles[layer];
                const auto Lof = [&](std::uint32_t sg) -> Impl::LayerState& { return seq_attn(sg)[layer]; };  // this layer's state of member sg
                // TP: this rank's heads [head0, head0 + heads) and o-groups [group0, group0 + groups)
                const bool tp = m.distributed() && m.options.tp_attention && !split;
                const std::uint32_t heads = tp ? c.num_attention_heads / 2U : c.num_attention_heads, head0 = tp ? m.options.rank * heads : 0U;
                const std::uint32_t groups = tp ? c.o_groups / 2U : c.o_groups, group0 = tp ? m.options.rank * groups : 0U;
                const std::uint32_t QL = heads * c.head_dim, OLL = groups * c.o_lora_rank;
                const auto q8_rows = [](const std::uint8_t* w, std::size_t first, std::uint32_t width) {
                    return w + first * (width / 32U) * 34U;  // Q8_0 rows: 34 bytes per 32 weights
                };
                auto t_part = std::chrono::steady_clock::now();
                const auto mark_part = [&](std::size_t k) {  // timing: the work since the previous mark into part k
                    if (!m.options.timing) return;
                    check(hipStreamSynchronize(st), "attention part");
                    for (auto& ln : m.lanes) check(hipStreamSynchronize(ln.stream), "attention part");
                    result.attention_parts[k] += seconds_since(t_part);
                    t_part = std::chrono::steady_clock::now();
                };
                // window drain (bitwise, schedule only): the --timing synchronisation at the window loop's edges
                const auto windows = window_policy(W, m.options.timing);
                const bool slab_stream = windows.slab_stream;
                const auto drain_windows = [&](unsigned bit) {
                    if ((windows.drain_mask & bit) == 0U) return;
                    check(hipStreamSynchronize(st), "window drain");
                    for (auto& ln : m.lanes) check(hipStreamSynchronize(ln.stream), "window drain");
                };
                const auto f16 = [&](const std::string& w, const float* in, std::uint32_t width, std::uint32_t count, float* out, std::uint32_t r0) {
                    if (r0 == Tn) return;
                    ds41::F16RowsView v;
                    v.weight = m.devh(w);
                    v.width = width;
                    v.count = count;
                    v.x = in + std::size_t{r0} * width;
                    v.rows = Tn - r0;
                    v.x_stride = width;
                    v.out_stride = count;
                    v.out = out + std::size_t{r0} * count;
                    ds41::enqueue_f16_rows(v, st, solo_wmma && m.options.fast_dense ? m.projection_flags.p : nullptr);
                };
                if (r.owns_kv) {
                    // this step writes the layer's compressed entries (its compressor, the peer's final entries): a mirror
                    // of them is stale from here
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) seq_kv16_held(sg).source_written(s.layer);
                    f16(p + "attn_compressor_kv.weight", m.x.p, H, D, m.ckv.p, L0.x0);
                    if (r.ratio == 2U) f16(p + "attn_compressor_gate.weight", m.x.p, H, D, m.cscore.p, L0.x0);
                }
                // STRIX_DS41_PREFILL_FINAL_KV: the gather starts after this rank's final entries (below)
                const bool final_kv = split && prefill_final_kv(layer);
                if (split && !final_kv) start_gather();  // window K/V and compressor inputs are ready; the indexer runs while they cross
                const auto index_projections = [&] {
                    if (!r.owns_index) return;
                    // STRIX_DS41_IDX_DIRECT: every window of the run selects all its positions (below): no projections
                    if (attn::hip::index_direct() && (std::uint64_t{P0} + seg_rows_max) / m.roles[static_cast<std::size_t>(r.kv_source)].ratio <= attn::kTopK) return;
                    f16(p + "indexer.attn_q_b.weight", m.qr.p, QA, attn::kIdxHeads * attn::kIdxDim, m.iq.p, o0);
                    f16(p + "indexer.proj.weight", m.x.p, H, attn::kIdxHeads, m.iw.p, o0);
                };
                if (!final_kv) index_projections();
                // ring and compressor: global window w0 (positions from w0), K/V rows from the window's owner
                const auto ring_write = [&](std::uint32_t sg, const float* kv, std::uint32_t w0, std::uint32_t n, const attn::RopeRows rope) {
                    attn::hip::WindowView v{};
                    v.kv = kv;
                    v.norm = m.devf(p + "attn_kv_a_norm.weight");
                    v.rope = rope;
                    v.pos = m.pos64.p + w0;
                    v.rows = n;
                    v.capacity = seq_capacity(sg);
                    v.ring = seq_ring(sg).p;
                    attn::hip::enqueue_window_write(v, st);
                    if (m.flash_attn_at(layer))   // the entries just written, as BF16
                        attn::hip::enqueue_attention_flash_mirror({v.ring, seq_ring16(sg), v.pos, n, v.capacity, true}, st);
                };
                const auto compress = [&](Impl::LayerState& L, const float* ckv, const float* cscore, std::uint32_t w0, std::uint32_t n) {
                    attn::hip::CompressView v{};
                    v.ratio = r.ratio;
                    v.rows = n;
                    v.kv = ckv;
                    v.score = cscore;
                    v.norm = m.devf(p + "attn_compressor_norm.weight");
                    v.wk = m.devh(p + "indexer.attn_k.weight");
                    v.knorm = m.devf(p + "indexer.k_norm.weight");
                    v.rope = (r.ratio == 2U ? m.rope_group : m.rope_comp) + w0;
                    v.pos = m.pos64.p + w0;
                    v.state_in = L.carry[L.carry_cur].p;
                    v.state_valid_in = L.carry_valid[L.carry_cur].p;
                    v.state_out = L.carry[1 - L.carry_cur].p;
                    v.state_valid_out = L.carry_valid[1 - L.carry_cur].p;
                    v.kv_cache = L.kv_cache.p;
                    v.idx_cache = L.idx_cache.p;
                    attn::hip::enqueue_compress(v, st);
                    L.carry_cur = 1 - L.carry_cur;
                };
                const auto ring_write_bulk = [&](std::uint32_t sg, const float* kv, const std::uint64_t* pos, const attn::RopeRows rope,
                                                 std::uint32_t n) {
                    const std::uint32_t cap = seq_capacity(sg);
                    const std::uint32_t step = !split ? cap : (cap >= 2U * W ? (cap / (2U * W)) * W : (cap > W ? cap - W : 1U));  // window-aligned in split mode so global span < cap
                    const float* norm = m.devf(p + "attn_kv_a_norm.weight");
                    for (std::uint32_t off = 0; off < n; off += step) {
                        const std::uint32_t take = std::min(step, n - off);
                        attn::hip::WindowView v{};
                        v.kv = kv + std::size_t{off} * D;
                        v.norm = norm;
                        v.rope = rope + off;
                        v.pos = pos + off;
                        v.rows = take;
                        v.capacity = cap;
                        v.ring = seq_ring(sg).p;
                        attn::hip::enqueue_window_write_bulk(v, st, m.flash_attn_at(layer) ? seq_ring16(sg) : nullptr);
                    }
                };
                const auto compress_bulk = [&](Impl::LayerState& L, const float* ckv, const float* cscore, const std::uint64_t* pos,
                                               const attn::RopeRows rope, std::uint32_t n) {
                    if (n == 0U) return;
                    attn::hip::CompressView v{};
                    v.ratio = r.ratio;
                    v.rows = n;
                    v.kv = ckv;
                    v.score = cscore;
                    v.norm = m.devf(p + "attn_compressor_norm.weight");
                    v.wk = m.devh(p + "indexer.attn_k.weight");
                    v.knorm = m.devf(p + "indexer.k_norm.weight");
                    v.rope = rope;
                    v.pos = pos;
                    v.state_in = L.carry[L.carry_cur].p;
                    v.state_valid_in = L.carry_valid[L.carry_cur].p;
                    v.state_out = L.carry[1 - L.carry_cur].p;
                    v.state_valid_out = L.carry_valid[1 - L.carry_cur].p;
                    v.kv_cache = L.kv_cache.p;
                    v.idx_cache = L.idx_cache.p;
                    attn::hip::enqueue_compress_bulk(v, st);
                    L.carry_cur = 1 - L.carry_cur;
                };
                xport::AheadPlan q_plan{split ? m.q_banks : 1U, Tn > o0 ? (Tn - o0 + C - 1U) / C : 0U, 0U};
                const auto q_bank = [&](std::uint32_t r0) {
                    if (q_plan.banks == 1U) return m.q.p;
                    return m.q.p + std::size_t{q_plan.bank((r0 - o0) / C)} * C * QL;
                };
                // q_b writes the chunk's bank and returns whether that bank contains the BF16 image.
                const bool q16_layer = m.flash_attn_at(layer) && prefill_flash_q16();
                // a solo prompt pinned on the tile runs every q_b chunk on it, those under dense_min_rows included (a
                // chunk's rows follow the piece: the batch kernel there would make the route depend on the cut)
                const bool q_b_pinned = grp == nullptr && m.prompt_tile_pinned(layer) &&
                                        m.tensors.at(p + "attn_q_b.weight")->ggml_type == 8U;
                const auto q_b_chunk = [&](std::uint32_t r0, std::uint32_t n) {
                    float* const q = q_bank(r0);
                    if (const auto* tl = m.trellis_layer(layer); tl != nullptr && !tl->q_b.empty()) {
                        // STRIX_DS41_TRELLIS_PREFILL: the batch forward's head-row slices, F32 normed qr in, F32 q out
                        if (tp || head0 != 0U) throw std::logic_error("deepseek41 prefill: the trellis q_b binding computes every head");
                        const std::size_t q_rows = QL / tl->q_b.size();
                        for (std::size_t k = 0; k < tl->q_b.size(); ++k)
                            ds41::enqueue_trellis_linear_staged(*tl->q_b[k], m.qr.p + std::size_t{r0} * QA, q + k * q_rows, n, QA, QL, false, st);
                        return false;
                    }
                    const bool fp16_q_b = m.fp16_at(4U, layer, n);
                    if (fp16_q_b && m.options.fp16_fast) {
                        ds41::Q8A8DensePrefillView v;
                        v.weight = q8_rows(m.dev(p + "attn_q_b.weight"), std::size_t{head0} * c.head_dim, QA);
                        v.width = QA;
                        v.count = QL;
                        v.rows = n;
                        v.x_stride = QA;
                        v.out = q;
                        v.out_stride = QL;
                        m.fast(&v, 1U, n, m.qr16.p + std::size_t{r0} * QA, QA, nullptr, st);
                    } else if (fp16_q_b || (m.dense_q_b && (grp != nullptr ? grp_dense(layer, ds41::kDenseQb) : n >= m.dense_min_rows || q_b_pinned))) {  // a group pass: the members' route
                        ds41::Q8A8DensePrefillView v;
                        v.weight = q8_rows(m.dev(p + "attn_q_b.weight"), std::size_t{head0} * c.head_dim, QA);
                        v.width = QA;
                        v.count = QL;
                        v.codes = m.qcodes.p + std::size_t{r0} * QA;
                        v.deltas = m.qdeltas.p + std::size_t{r0} * QA / 32U;
                        v.rows = n;
                        v.x_stride = QA;
                        v.out = q;
                        v.out_stride = QL;
                        v.exact = pin_exact(layer, ds41::kDenseQb);
                        // Flash layers may store the BF16 image after RoPE directly in the chunk's bank.
                        const attn::RopeRows qrope = (r.rope == attn::RopeKind::window ? m.lrope_window : m.lrope_comp) + r0;
                        if (!v.exact && !fp16_q_b && q16_layer && ds41::enqueue_q_b_rope_image(v, reinterpret_cast<std::uint16_t*>(q), qrope, st))
                            return true;
                        m.dense(v, m.qr.p + std::size_t{r0} * QA, st, fp16_q_b,
                                prompt_weight(layer, ds41::kDenseQb, p + "attn_q_b.weight"));
                    } else {
                        ds41::Q8A8PrefillView v;
                        v.weight = q8_rows(m.dev(p + "attn_q_b.weight"), std::size_t{head0} * c.head_dim, QA);
                        v.width = QA;
                        v.groups = 1;
                        v.per_group = QL;
                        v.routes = site_routes(n, 1U);
                        v.codes = m.qcodes.p + std::size_t{r0} * QA;
                        v.deltas = m.qdeltas.p + std::size_t{r0} * QA / 32U;
                        v.out = q;
                        ds41::enqueue_q8_0_a8_prefill(v, st);
                    }
                    return false;
                };
                std::array<bool, Impl::max_q_banks> q16_ahead{};
                // Every window K/V of the layer (rows from k0) and every compressed entry (rows from x0: below k0 only a KV
                // source in the cone, layer 20, whose entries every decoder layer reads) in row order on the main stream;
                // a row's index scores, selection and attention read only entries of rows up to its own, so the windows
                // after this are independent of each other.
                if (final_kv) {
                    // This rank's windows only, in row order: the ring entries (rows from k0) and the compressed entries
                    // (rows from x0). Windows start at even positions (P0 % window_rows == 0), so no ratio-2 pair spans
                    // two owners; the pending row after the run is the carry, sent by the last window's owner.
                    // A group pass: the same per member, on the member's state; ONE message holds every member's section
                    // (ring entries, compressed entries, carry), in member order.
                    const std::uint32_t lk0 = L0.k0, lx0 = L0.x0, pk0 = local_of(peer, R0.k0), px0 = local_of(peer, R0.x0);
                    const auto comp_of = [&](std::uint32_t n_rows) { return r.owns_kv ? n_rows / r.ratio : 0U; };
                    const std::uint32_t carry_words = r.owns_kv && r.ratio == 2U ? 2U * D + 1U : 0U;
                    const auto sub = [](std::uint32_t total, std::uint32_t first) { return total > first ? total - first : 0U; };
                    const auto words = [&](std::uint32_t ring, std::uint32_t comp) {
                        return ring * final_ring_words + comp * (final_kv_words + final_idx_words) + carry_words;
                    };
                    // a member's section of one rank: the local rows of its ring and compressed entries (solo: the cone's
                    // rows of the run), their counts, the words, and the offset in that rank's message
                    struct Sec { std::uint32_t ring_first = 0, ring_n = 0, comp_first = 0, comp_n = 0, words = 0, off = 0; };
                    std::vector<Sec> sec_me(nseg), sec_pe(nseg);
                    std::uint32_t own_words = 0, peer_words = 0;
                    const auto fill = [&](Sec& sc, std::uint32_t base, std::uint32_t local, std::uint32_t k_first, std::uint32_t x_first,
                                          std::uint32_t& total) {
                        sc.ring_first = base + (grp != nullptr ? 0U : k_first);
                        sc.ring_n = grp != nullptr ? local : sub(local, k_first);
                        // Contiguous owners share one causal boundary. The first
                        // half supplies its halo, the second the saved state tail.
                        if (owners.cut && !r.owns_kv && sc.ring_n > attn::kWindow) {
                            sc.ring_first += sc.ring_n - attn::kWindow;
                            sc.ring_n = attn::kWindow;
                        }
                        sc.comp_first = base + (grp != nullptr ? 0U : x_first);
                        sc.comp_n = comp_of(grp != nullptr ? local : sub(local, x_first));
                        sc.words = words(sc.ring_n, sc.comp_n);
                        sc.off = total;
                        total += sc.words;
                    };
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        fill(sec_me[sg], seg_lbase[sg][me], grp != nullptr ? seg_lrows[sg][me] : Tn, lk0, lx0, own_words);
                        fill(sec_pe[sg], seg_lbase[sg][peer], grp != nullptr ? seg_lrows[sg][peer] : Tp, pk0, px0, peer_words);
                    }
                    // Bulk per-segment ring write, flash mirror, and compress over contiguous local rows (exact schedule:
                    // same kernels and per-row math as the per-window loop, one launch per segment instead of per window).
                    const bool bulk_comp_ok = !r.owns_kv || r.ratio == 1U || ((W % 2U) == 0U && (grp != nullptr || (P0 % 2U) == 0U));
                    const attn::RopeRows lown_rope = r.rope == attn::RopeKind::window ? m.lrope_window : m.lrope_comp;
                    const attn::RopeRows lcomp_rope = r.ratio == 2U ? m.lrope_group : m.lrope_comp;
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        const auto& sc = sec_me[sg];
                        if (sc.ring_n != 0U)
                            ring_write_bulk(sg, m.kv.p + std::size_t{sc.ring_first} * D, m.lpos64.p + sc.ring_first,
                                            lown_rope + sc.ring_first, sc.ring_n);
                        if (r.owns_kv && bulk_comp_ok) {
                            const std::uint32_t comp_rows = grp != nullptr ? seg_lrows[sg][me] : sub(Tn, lx0);
                            if (comp_rows != 0U)
                                compress_bulk(Lof(sg), m.ckv.p + std::size_t{sc.comp_first} * D,
                                              m.cscore.p + std::size_t{sc.comp_first} * D, m.lpos64.p + sc.comp_first,
                                              lcomp_rope + sc.comp_first, comp_rows);
                        }
                    }
                    if (r.owns_kv && !bulk_comp_ok) {
                        for (std::uint32_t k = R0.x0 / W; k < nw; ++k) {
                            const auto& w = wins[k];
                            if (w.owner != me) continue;
                            const std::size_t at = std::size_t{w.lrow0} * D;
                            compress(Lof(w.seg), m.ckv.p + at, m.cscore.p + at, w.row0, w.rows);
                        }
                    }
                    const auto entries_of = [&](std::uint32_t sg, const Sec& sc, const std::uint64_t* pos_table, std::uint32_t* packed) {
                        FinalEntries fe;
                        fe.ring = reinterpret_cast<std::uint32_t*>(seq_ring(sg).p);
                        fe.capacity = seq_capacity(sg);
                        fe.kv_cache = reinterpret_cast<std::uint32_t*>(Lof(sg).kv_cache.p);
                        fe.idx_cache = reinterpret_cast<std::uint32_t*>(Lof(sg).idx_cache.p);
                        fe.ratio = r.owns_kv ? r.ratio : 1U;
                        fe.ring_pos = pos_table + sc.ring_first;
                        fe.ring_rows = sc.ring_n;
                        fe.comp_pos = pos_table + sc.comp_first;
                        fe.comp_rows = sc.comp_n;
                        fe.packed = packed;
                        return fe;
                    };
                    const auto seg_last_local = [&](std::uint32_t sg) { return wins[seg_last_win[sg]].owner == me; };
                    // staged (m.staged_gather): packed straight into the pinned send buffer, unpacked from the receive buffer,
                    // so the message crosses while the indexer projections run instead of after them
                    const std::size_t entry_bytes = std::size_t{std::max(own_words, peer_words)} * 4U;
                    auto* staged_send = m.staged_gather && entry_bytes > 0U
                                            ? static_cast<std::uint32_t*>(prefill_wire.send_staging(entry_bytes)) : nullptr;
                    std::uint32_t* const send_words = staged_send ? staged_send : m.pack_send.p;
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        const FinalEntries fe = entries_of(sg, sec_me[sg], m.lpos64.p, send_words + sec_me[sg].off);
                        if (fe.ring_rows + fe.comp_rows) {
                            final_entries_kernel<true><<<fe.ring_rows + fe.comp_rows, 128, 0, st>>>(fe);
                            check(hipGetLastError(), "final entries pack");
                        }
                    }
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        auto& Ls = Lof(sg);
                        const std::size_t carry_at = std::size_t{sec_me[sg].off} + sec_me[sg].words - carry_words;
                        if (carry_words && seg_last_local(sg)) {  // after this rank's last compress: the run's pending row (or none)
                            check(hipMemcpyAsync(send_words + carry_at, Ls.carry[Ls.carry_cur].p, std::size_t{2U * D} * 4U, hipMemcpyDefault, st),
                                  "carry");
                            check(hipMemcpyAsync(send_words + carry_at + 2U * D, Ls.carry_valid[Ls.carry_cur].p, 4U, hipMemcpyDefault, st),
                                  "carry");
                        }
                    }
                    std::optional<PrefillStagedRawExchange> entries_exchange;
                    const std::uint32_t* recv_words = m.pack_recv.p;
                    if (staged_send) {
                        entries_exchange.emplace(prefill_wire, st, staged_send, entry_bytes,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, ++exchange_seq});
                        index_projections();  // while the entries cross
                        // A task can park and share scratch. Keep its existing single-chunk admission rule.
                        if (m.early_q_b && o0 < Tn && (m.task == nullptr || m.task->runs_through(PrefillUnitLevel::finest, 1U))) {
                            q_plan.limit = m.task == nullptr ? m.early_q_b_chunks : 1U;
                            mark_part(0);  // timing: the q_b into its own part, as in the loop
                            for (std::uint32_t unit = 0; unit < q_plan.ahead(); ++unit) {
                                const std::uint32_t r0 = o0 + unit * C;
                                q16_ahead[unit] = q_b_chunk(r0, std::min(C, Tn - r0));
                            }
                            mark_part(2);
                        }
                        mark_part(0);  // timing: the wait for the peer's entries into its own part (5), not the projections
                        recv_words = static_cast<const std::uint32_t*>(entries_exchange->finish(st));
                        mark_part(5);
                    } else {
                        start_gather();
                        index_projections();  // while the entries cross
                        mark_part(0);
                        exchange_rows(m.pack_send.p, own_words, m.pack_recv.p, peer_words, 4U, layer);
                        join_gather();
                        mark_part(5);
                    }
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        const FinalEntries fe = entries_of(sg, sec_pe[sg], m.ppos64.p, const_cast<std::uint32_t*>(recv_words) + sec_pe[sg].off);
                        if (fe.ring_rows + fe.comp_rows) {
                            final_entries_kernel<false><<<fe.ring_rows + fe.comp_rows, 128, 0, st>>>(fe);
                            check(hipGetLastError(), "final entries unpack");
                            // Publish received keys before chunk_ready on both exchange paths.
                            if (fe.ring_rows && m.flash_attn_at(layer))
                                attn::hip::enqueue_attention_flash_mirror(
                                    {seq_ring(sg).p, seq_ring16(sg), fe.ring_pos, fe.ring_rows, seq_capacity(sg), true}, st);
                        }
                    }
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        auto& Ls = Lof(sg);
                        if (carry_words && !seg_last_local(sg)) {
                            const std::size_t peer_carry = std::size_t{sec_pe[sg].off} + sec_pe[sg].words - carry_words;
                            check(hipMemcpyAsync(Ls.carry[1 - Ls.carry_cur].p, recv_words + peer_carry, std::size_t{2U * D} * 4U,
                                                 hipMemcpyDefault, st),
                                  "carry");
                            check(hipMemcpyAsync(Ls.carry_valid[1 - Ls.carry_cur].p, recv_words + peer_carry + 2U * D, 4U, hipMemcpyDefault, st),
                                  "carry");
                            Ls.carry_cur = 1 - Ls.carry_cur;
                        }
                    }
                    if (staged_send) entries_exchange->release(st);
                } else if (split) {  // the peer's window K/V (rows from k0) and compressor inputs (rows from x0)
                    const std::uint32_t pk0 = local_of(peer, R0.k0), px0 = local_of(peer, R0.x0);
                    const Field kv{m.kv.p + std::size_t{L0.k0} * D, m.peer_kv.p + std::size_t{pk0} * D, D * 4U};
                    const Field ckv{m.ckv.p + std::size_t{L0.x0} * D, m.peer_ckv.p + std::size_t{px0} * D, D * 4U};
                    const Field cscore{m.cscore.p + std::size_t{L0.x0} * D, m.peer_cscore.p + std::size_t{px0} * D, D * 4U};
                    mark_part(0);  // timing: the exchange and its wait into part 5
                    if (!r.owns_kv) {
                        exchange_fields({kv}, Tn - L0.k0, Tp - pk0, layer);
                    } else if (R0.x0 == R0.k0) {  // the same rows for all three (every encoder layer)
                        if (r.ratio == 2U) exchange_fields({kv, ckv, cscore}, Tn - L0.x0, Tp - px0, layer);
                        else exchange_fields({kv, ckv}, Tn - L0.x0, Tp - px0, layer);
                    } else {  // a KV source in the cone (layer 20): the window K/V of fewer rows than the compressor inputs
                        exchange_fields({kv}, Tn - L0.k0, Tp - pk0, layer);
                        if (r.ratio == 2U) exchange_fields({ckv, cscore}, Tn - L0.x0, Tp - px0, layer);
                        else exchange_fields({ckv}, Tn - L0.x0, Tp - px0, layer);
                    }
                    join_gather();
                    mark_part(5);
                }
                if (P0 != 0U) {  // extend: the layer's last window positions before the run, into their slots of the run's ring
                    const std::uint32_t first = P0 > attn::kWindow ? P0 - attn::kWindow : 0U;
                    ring_copy_kernel<<<P0 - first, 160, 0, st>>>(reinterpret_cast<const std::uint32_t*>(Lof(0U).ring.p), AttentionHost::ring_capacity,
                                                                 reinterpret_cast<std::uint32_t*>(m.prefill_ring.p), m.prefill_capacity, first);
                    check(hipGetLastError(), "ring restore");
                    if (m.flash_attn_at(layer))
                        attn::hip::enqueue_attention_flash_mirror(
                            {m.prefill_ring.p, m.ring16.p, m.restore_pos.p, P0 - first, m.prefill_capacity, true}, st);
                }
                mark_part(0);
                const attn::RopeRows rope_rows = r.rope == attn::RopeKind::window ? m.rope_window : m.rope_comp;
                const attn::RopeRows lrope_rows = r.rope == attn::RopeKind::window ? m.lrope_window : m.lrope_comp;
                if (!final_kv && !split && grp == nullptr) {
                    if (T > R0.k0)
                        ring_write_bulk(0U, m.kv.p + std::size_t{R0.k0} * D, m.pos64.p + R0.k0, rope_rows + R0.k0, T - R0.k0);
                    if (r.owns_kv && T > R0.x0) {
                        const attn::RopeRows crope = (r.ratio == 2U ? m.rope_group : m.rope_comp) + R0.x0;
                        compress_bulk(Lof(0U), m.ckv.p + std::size_t{R0.x0} * D, m.cscore.p + std::size_t{R0.x0} * D,
                                      m.pos64.p + R0.x0, crope, T - R0.x0);
                    }
                } else {
                    for (std::uint32_t k = R0.x0 / W; !final_kv && k < nw; ++k) {
                        const auto& w = wins[k];
                        const bool mine = w.owner == me;
                        const std::size_t at = std::size_t{w.lrow0} * D;  // the window's first row among its owner's local rows
                        if (w.row0 >= R0.k0) ring_write(w.seg, (mine ? m.kv.p : m.peer_kv.p) + at, w.row0, w.rows, rope_rows + w.row0);
                        if (r.owns_kv) compress(Lof(w.seg), (mine ? m.ckv.p : m.peer_ckv.p) + at, (mine ? m.cscore.p : m.peer_cscore.p) + at, w.row0, w.rows);
                    }
                }
                if (m.flash_attn_at(layer) && r.ratio != 0U) {   // the layer's compressed entries so far, as BF16 (per member: its own cache)
                    // once per (KV source, entries): the layers that read one source share its mirror (the source's
                    // step above invalidated it before writing; STRIX_DS41_PREFILL_KV16_REUSE=0: every layer converts)
                    const std::uint32_t src_ratio = m.roles[static_cast<std::size_t>(r.kv_source)].ratio;
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        const std::uint32_t entries = (grp != nullptr ? grp->seg_rows[sg] : P0 + T) / src_ratio;  // include restored entries
                        if (entries != 0U && seq_kv16_held(sg).claim(r.kv_source, entries, kv16_reuse))
                            attn::hip::enqueue_attention_flash_mirror({seq_attn(sg)[static_cast<std::size_t>(r.kv_source)].kv_cache.p, seq_kv16(sg), nullptr,
                                                                       entries, 0U, false}, st);
                    }
                }
                mark_part(1);
                if (defer && layer >= first_decoder) return;  // deferred: the compressed entries are in; no rows, no ring save
                // TP: the peer's K-half of the chunk at `pending` (if any), then y = h0 + h1 of its rows
                std::uint32_t pending = T;
                float* staged_half = nullptr;
                std::optional<PrefillRawExchange> halves_exchange;
                std::optional<PrefillStagedRawExchange> staged_halves_exchange;
                const auto close_halves = [&] {
                    if (pending == T) return;
                    const std::uint32_t n = std::min(C, Tn - pending);
                    const float* peer = m.y_other.p;
                    if (staged_half) peer = static_cast<const float*>(staged_halves_exchange->finish(st));
                    else halves_exchange->finish(st);
                    const float* own = staged_half ? staged_half : m.y_own.p;
                    const float* h0 = m.options.rank == 0U ? own : peer;
                    const float* h1 = m.options.rank == 0U ? peer : own;
                    const std::uint32_t count = n * H;
                    core::tp_join::tp_join_kernel<<<(count + 255U) / 256U, 256, 0, st>>>(
                        h0, h1, m.y.p + std::size_t{pending} * H, core::tp_join::Sum{count});
                    check(hipGetLastError(), "add halves");
                    if (staged_half) staged_halves_exchange->release(st);
                    staged_halves_exchange.reset();
                    halves_exchange.reset();
                    staged_half = nullptr;
                    pending = T;
                };
                // task units: one per chunk (TP form: none, a chunk's wo_b halves are in flight across chunks); the
                // rank with fewer chunks pads with empty units
                const auto chunk_count = [&](std::uint32_t rows, std::uint32_t first) { return rows > first ? (rows - first + C - 1U) / C : 0U; };
                std::uint32_t chunks_cut = 0, chunks_most = chunk_count(Tn, o0);
                if (split) chunks_most = std::max(chunks_most, chunk_count(Tp, local_of(peer, R0.o0)));
                for (std::uint32_t r0 = o0; r0 < Tn; r0 += C) {  // this rank's rows
                    const std::uint32_t n = std::min(C, Tn - r0);
                    if (!tp) {
                        cut(PrefillUnitLevel::finest, s.layer, "attn.chunk");
                        ++chunks_cut;
                    }
                    const auto q_unit = (r0 - o0) / C;
                    const bool q16_chunk = q_unit < q_plan.ahead() ? q16_ahead[q_unit] : q_b_chunk(r0, n);
                    mark_part(2);
                    drain_windows(1U);
                    if (!slab_stream) {
                        check(hipEventRecord(m.chunk_ready, st), "chunk ready");
                        for (auto& ln : m.lanes) check(hipStreamWaitEvent(ln.stream, m.chunk_ready, 0), "lane wait");
                    }
                    // STRIX_DS41_PREFILL_O_A8_FUSED (default on, =0 off): the attention combine writes o's A8 codes, deltas
                    // and sums (enqueue_quantize_a8's bits, from the same values it stores) instead of a separate pass.
                    // The exact attention and the flash attention (ds41-attn-bf16flash-v1: the same combine code over its
                    // one-slot partial, attention_flash_combine_kernel) take it; the f16wmma and BF16 hi/lo forms keep the
                    // separate pass (their combines are not qualified against it here).
                    const bool fast_o_a = m.options.fp16_fast && m.fp16_at(8U, layer, n);
                    const bool o_a8_combine = !m.bf16_at(layer) && (!m.fast_attn_at(layer) || m.flash_attn_at(layer));
                    const bool o_a8_fused = !fast_o_a && o_a8_combine && prefill_o_a8_fused();
                    // ds41-attn-bf16flash-v1: the chunk's flash calls, one per run of windows (ds41_flash_runs.hpp)
                    std::vector<ds41::flash_runs::Run> flash_runs;
                    std::vector<attn::hip::AttentionView> flash_views;
                    // this rank's windows of the chunk in local order (a chunk starts at a window; a group pass has one chunk): the
                    // window's rows, its window number in the run (candidate slot), and the member whose state it uses
                    const std::size_t jw0 = grp != nullptr ? 0U : r0 / W;
                    const auto in_chunk = [&](std::size_t jw) { return jw < mine_wins.size() && wins[mine_wins[jw]].lrow0 < r0 + n; };
                    // The indexer views of chunk window jw (scratch: lane jw % lanes) and what its step launches.
                    static const bool tensor_index = strix::env_flag_default_off("STRIX_DS41_HIP_INDEX_BF16");
                    const bool tensor_scores = tensor_index && m.fast_attn_at(layer) && (!r.candidate_user || W >= 64U);
                    const auto index_views = [&](std::size_t jw, attn::hip::IndexView& iv, attn::hip::SelectView& sv) {
                        const auto& win = wins[mine_wins[jw]];
                        const std::uint32_t w0 = win.lrow0, Rw = win.rows;
                        // the window's candidate slot: its number among this rank's windows (the source layer and the
                        // user layers of a run walk the same windows, so they meet in the same slot)
                        if (jw >= m.cand_slots) throw std::logic_error("deepseek41 prefill: a rank's windows exceed the candidate slots");
                        auto& L = Lof(win.seg);
                        const std::uint32_t ibase = grp != nullptr ? seg_lbase[win.seg][me] : 0U;
                        auto& ln = m.lanes[jw % m.lanes.size()];
                        const std::uint64_t* pos = m.lpos64.p + w0;
                        const std::uint32_t ratio = m.roles[static_cast<std::size_t>(r.kv_source)].ratio;
                        const std::uint32_t count = (win.pos0 + Rw) / ratio;  // the last row's (pos + 1) / ratio
                        iv.rows = Rw;
                        iv.ratio = ratio;
                        iv.max_count = count;
                        iv.q = m.iq.p + std::size_t{w0} * attn::kIdxHeads * attn::kIdxDim;
                        iv.w = m.iw.p + std::size_t{w0} * attn::kIdxHeads;
                        iv.rope = lrope_rows + w0;
                        iv.pos = pos;
                        iv.idx_cache = seq_attn(win.seg)[static_cast<std::size_t>(r.kv_source)].idx_cache.p;
                        iv.scores = ln.index_scores.p;
                        iv.qprep = ln.index_qprep.p;
                        sv.rows = Rw;
                        sv.ratio = ratio;
                        sv.max_count = count;
                        sv.topk = attn::kTopK;
                        sv.cand_blocks = attn::kCandBlocks;
                        sv.block_size = attn::kCandBlockSize;
                        sv.pool = r.candidate_source ? attn::Pool::candidate_source
                                  : r.candidate_user ? attn::Pool::candidate_user : attn::Pool::plain;
                        sv.pos = pos;
                        sv.scores = ln.index_scores.p;
                        sv.candidates = m.candidates.p + jw * m.cand_window_words;
                        sv.keys = ln.select_keys.p;
                        sv.idx = L.idx.p + std::size_t{w0 - ibase} * attn::kTopK;
                        sv.idx_count = L.idx_count.p + (w0 - ibase);
                        if (count == 0U) return ds41::index_segments::Kind::empty;
                        const auto kind = ds41::index_segments::kind_of(count, attn::kTopK, attn::hip::index_direct());
                        if (kind == ds41::index_segments::Kind::scored) {
                            if (sv.pool == attn::Pool::candidate_user && count > attn::kCandBlocks * attn::kCandBlockSize && attn::hip::index_candidate_filter()) {
                                iv.candidates = sv.candidates;
                                iv.block_size = sv.block_size;
                                sv.compact = true;
                            }
                            iv.tensor_scores = tensor_scores;
                        }
                        return kind;
                    };
                    // STRIX_DS41_PREFILL_INDEX_SEGMENTS=1 (opt-in; ds41_index_segments.hpp): the chunk's windows in groups
                    // of up to four with different lane scratches, one segment launch per kernel and group instead of one
                    // per window. The groups run in window order on the first lane's stream (two groups share scratch)
                    // and the other lanes wait for the last one before their attention reads the index lists. The views
                    // and score arithmetic match the per-window calls for both scalar and BF16 scores.
                    const bool seg_index = r.owns_index &&
                        ds41::index_segments::admitted(index_segments_on, static_cast<std::uint32_t>(m.lanes.size()));
                    if (seg_index) {
                        using ds41::index_segments::Kind;
                        const auto lane_count = static_cast<std::uint32_t>(m.lanes.size());
                        hipStream_t is = slab_stream ? st : m.lanes[0].stream;
                        std::array<attn::hip::IndexView, ds41::index_segments::kMaxGroupWindows> ivs;
                        std::array<attn::hip::SelectView, ds41::index_segments::kMaxGroupWindows> svs, dvs;
                        std::size_t nv = 0, nd = 0, jend = jw0;
                        while (in_chunk(jend)) ++jend;
                        for (std::size_t jw = jw0; jw < jend; ++jw) {
                            attn::hip::IndexView iv{};
                            attn::hip::SelectView sv{};
                            switch (index_views(jw, iv, sv)) {
                            case Kind::empty:
                                check(hipMemsetAsync(sv.idx_count, 0, std::size_t{sv.rows} * 4U, is), "empty top-k");
                                break;
                            case Kind::direct:
                                dvs[nd++] = sv;
                                break;
                            case Kind::scored:
                                ivs[nv] = iv;
                                svs[nv++] = sv;
                                break;
                            }
                            if (!ds41::index_segments::closes_group(jw, jw0, jend, lane_count)) continue;
                            if (nd != 0U) attn::hip::enqueue_select_direct_segments(std::span(dvs.data(), nd), is);
                            if (nv != 0U) {
                                attn::hip::enqueue_index_scores_segments(std::span(ivs.data(), nv), is);
                                attn::hip::enqueue_select_segments(std::span(svs.data(), nv), is);
                            }
                            nv = nd = 0;
                        }
                        if (!slab_stream) {
                            check(hipEventRecord(m.index_ready, is), "index ready");
                            for (std::size_t k = 1; k < m.lanes.size(); ++k)
                                check(hipStreamWaitEvent(m.lanes[k].stream, m.index_ready, 0), "lane index wait");
                        }
                    }
                    for (std::size_t jw = jw0; in_chunk(jw); ++jw) {
                        const auto& win = wins[mine_wins[jw]];
                        const std::uint32_t w0 = win.lrow0, Rw = win.rows;
                        // the member's idx / idx_count rows are numbered from its first local row (solo: the run's)
                        const std::uint32_t ibase = grp != nullptr ? seg_lbase[win.seg][me] : 0U;
                        auto& ln = m.lanes[jw % m.lanes.size()];
                        hipStream_t ls = slab_stream ? st : ln.stream;
                        const std::uint64_t* pos = m.lpos64.p + w0;
                        const attn::RopeRows rope = lrope_rows + w0;
                        if (r.owns_index && !seg_index) {  // the window's indexer on its lane
                            attn::hip::IndexView iv{};
                            attn::hip::SelectView sv{};
                            switch (index_views(jw, iv, sv)) {
                            case ds41::index_segments::Kind::empty:
                                check(hipMemsetAsync(sv.idx_count, 0, std::size_t{sv.rows} * 4U, ls), "empty top-k");
                                break;
                            case ds41::index_segments::Kind::direct:  // every position selected
                                attn::hip::enqueue_select_direct(sv, ls);
                                break;
                            case ds41::index_segments::Kind::scored:
                                attn::hip::enqueue_index_scores(iv, ls);
                                attn::hip::enqueue_select(sv, ls);
                                break;
                            }
                        }
                        attn::hip::AttentionView v{};
                        v.rows = Rw;
                        v.capacity = seq_capacity(win.seg);
                        v.topk = attn::kTopK;
                        v.heads = heads;
                        v.q = q_bank(r0) + std::size_t{w0 - r0} * QL;
                        v.sink = m.devf(p + "attn_sinks.weight") + head0;
                        v.rope = rope;
                        v.pos = pos;
                        v.ring = seq_ring(win.seg).p;
                        if (r.ratio != 0U) {
                            const auto& src = seq_attn(win.seg)[static_cast<std::size_t>(r.index_source)];
                            v.kv_cache = seq_attn(win.seg)[static_cast<std::size_t>(r.kv_source)].kv_cache.p;
                            v.idx = src.idx.p + std::size_t{w0 - ibase} * attn::kTopK;
                            v.idx_count = src.idx_count.p + (w0 - ibase);
                        }
                        v.partial = ln.attn_partial.p;
                        v.tickets = ln.attn_tickets.p;
                        v.key_floor = R0.kf != 0U ? static_cast<std::uint32_t>(P0 + R0.kf) : 0U;  // bounded decoder replay: no window key below the cut
                        v.o = m.o.p + std::size_t{w0 - r0} * QL;
                        if (o_a8_fused) {
                            v.codes = m.ocodes.p + std::size_t{w0 - r0} * QL;
                            v.deltas = m.odeltas.p + std::size_t{w0 - r0} * QL / 32U;
                            v.sums = m.osums.p + std::size_t{w0 - r0} * QL / 32U;
                        }
                        if(m.bf16_at(layer)) attn::hip::enqueue_attention_bf16_prefill(v,ls);
                        else if (m.flash_attn_at(layer)) {
                            if (heads % 32U != 0U) throw std::invalid_argument("ds41-attn-bf16flash-v1: requires a multiple of 32 heads");
                            v.ring16 = seq_ring16(win.seg);
                            v.kv16 = seq_kv16(win.seg);
                            if (v.ring16 == nullptr || (r.ratio != 0U && v.kv16 == nullptr))
                                throw std::logic_error("ds41-attn-bf16flash-v1: missing mirror of the window's sequence");
                            if (q16_chunk) v.q16 = reinterpret_cast<const std::uint16_t*>(q_bank(r0)) + std::size_t{w0 - r0} * QL;
                            // one call per run of the chunk's windows, after the lanes join (ds41_flash_runs.hpp)
                            if (ds41::flash_runs::append(flash_runs, win.seg, w0, Rw, static_cast<std::uint32_t>(jw))) flash_views.push_back(v);
                            if (!flash_reported) {
                                std::fprintf(stderr, "deepseek41 prefill effective attention: ds41-attn-bf16flash-v1 q16=%d\n", q16_chunk ? 1 : 0);
                                flash_reported = true;
                            }
                        } else if (m.fast_attn_at(layer)) attn::hip::enqueue_attention_f16wmma_prefill(v, ls);
                        else attn::hip::enqueue_attention(v, ls);
                    }
                    close_halves();  // the previous chunk's wo_b halves crossed meanwhile; y_own is free again
                    if (!slab_stream) for (auto& ln : m.lanes) {
                        check(hipEventRecord(ln.done, ln.stream), "lane done");
                        check(hipStreamWaitEvent(st, ln.done, 0), "chunk join");
                    }
                    // every window's index list is in: the chunk's flash attention, one call per run (the runs share the
                    // chunk-sized partial in stream order)
                    for (std::size_t k = 0; k < flash_runs.size(); ++k) {
                        attn::hip::AttentionView fv = flash_views[k];
                        fv.rows = flash_runs[k].rows;
                        fv.partial = m.flash_partial.p ? m.flash_partial.p : m.streams[1 - m.cur].p;
                        static strix::lever_cache<bool> fused{[] { return strix::envcfg::flag("STRIX_DS41_FLASH_POST_HEAD", false); }};
                        if (fused.get()) fv.partial = nullptr;
                        // The dense FP16 and trellis consumers still read the FP32 heads.
                        if (fv.codes && !m.fp16_at(8U, layer, n) && !m.trellis_layer(layer)) fv.o = nullptr;
                        fv.tickets = nullptr;
                        if (fv.rows > m.options.chunk_rows) throw std::logic_error("ds41-attn-bf16flash-v1: a flash run exceeds the chunk partial");
                        attn::hip::enqueue_attention_flash_prefill(fv, st);
                    }
                    mark_part(3);
                    drain_windows(2U);
                    if (!fast_o_a && !o_a8_fused) ds41::enqueue_quantize_a8(m.o.p, QL, n, m.ocodes.p, m.odeltas.p, m.osums.p, st);
                    const bool o_low_a8 = prefill_o_low_a8_fused();
                    bool o_low_quantized = false;  // every o-group's dense call wrote its A8 of o_low
                    const auto* trellis_attn = m.trellis_layer(layer);  // STRIX_DS41_TRELLIS_PREFILL (nullptr: Q8_0)
                    if (trellis_attn != nullptr && !trellis_attn->o_a.empty()) {
                        // one site per o-group, as the batch forward's per-group calls: o[n][QL] F32 -> o_low[n][OLL] F32
                        if (tp) throw std::logic_error("deepseek41 prefill: the trellis o_a binding computes every o-group");
                        const std::size_t o_width = QH / c.o_groups;
                        for (std::size_t g = 0; g < trellis_attn->o_a.size(); ++g)
                            ds41::enqueue_trellis_linear_staged(*trellis_attn->o_a[g], m.o.p + g * o_width, m.o_low.p + g * c.o_lora_rank, n, QL,
                                                                OLL, false, st);
                    } else {
                        ds41::Q8A8PrefillView v;
                        v.width = QH / c.o_groups;
                        v.weight = q8_rows(m.dev(p + "attn_output_a.weight"), std::size_t{group0} * c.o_lora_rank, v.width);
                        v.groups = groups;
                        v.per_group = c.o_lora_rank;
                        v.routes = site_routes(n, groups);
                        v.codes = m.ocodes.p;
                        v.deltas = m.odeltas.p;
                        v.out = m.o_low.p;
                        if (fast_o_a) {
                            // the o-groups: one FP16 conversion of the row, one GEMM per group, one finish
                            ds41::Q8A8DensePrefillView d;
                            d.weight = v.weight;
                            d.width = v.width;
                            d.count = c.o_lora_rank;
                            d.rows = n;
                            d.x_stride = QL;
                            d.out = m.o_low.p;
                            d.out_stride = OLL;
                            m.fast(&d, 1U, n, nullptr, 0U, m.o.p, st, groups);
                        } else if(m.fp16_at(8U, layer, n)) {
                            for(unsigned g=0;g<groups;++g){
                                ds41::Q8A8DensePrefillView d;
                                d.weight=q8_rows(v.weight,std::size_t(g)*c.o_lora_rank,v.width);
                                d.width=v.width;d.count=c.o_lora_rank;d.rows=n;d.x_stride=QL;
                                d.codes=m.ocodes.p+g*v.width;d.deltas=m.odeltas.p+g*v.width/32U;
                                d.out=m.o_low.p+g*c.o_lora_rank;d.out_stride=OLL;
                                m.dense(d,m.o.p+g*v.width,st,true);
                            }
                        } else if (m.dense_o_a && (grp != nullptr ? grp_dense(layer, ds41::kDenseOa) : n >= m.dense_min_rows)) {
                            // one dense call per o-group (the same group products as the grouped batch kernel); under the
                            // FAST dense form all groups in one batched launch of the shared core (same bits, no A8 out)
                            ds41::Q8A8DensePrefillView all;
                            all.exact = pin_exact(layer, ds41::kDenseOa);
                            all.weight = v.weight, all.width = v.width, all.count = c.o_lora_rank, all.rows = n, all.x_stride = QL;
                            all.codes = m.ocodes.p, all.deltas = m.odeltas.p, all.out = m.o_low.p, all.out_stride = OLL;
                            if (m.options.fast_dense && m.arms.want_dense_a8 && !m.dense_exact && n >= ds41::fast_profile::dense_min_rows()) {
                                all.a8_codes = m.olcodes.p;
                                all.a8_deltas = m.oldeltas.p;
                                all.a8_sums = m.olsums.p;
                                all.a8_stride = OLL;
                                o_low_quantized = ds41::enqueue_fast_a8(all, groups, nullptr, 0.0F, st);
                            }
                            const bool batched = o_low_quantized || ds41::enqueue_q8_0_a8_fast_dense_groups(
                                all, groups, std::size_t{c.o_lora_rank} * (v.width / 32U) * 34U, st);
                            o_low_quantized = o_low_quantized || (o_low_a8 && !batched);
                            for (unsigned g = 0; !batched && g < groups; ++g) {
                                ds41::Q8A8DensePrefillView d;
                                d.weight = q8_rows(v.weight, std::size_t{g} * c.o_lora_rank, v.width);
                                d.width = v.width;
                                d.exact = pin_exact(layer, ds41::kDenseOa);
                                d.count = c.o_lora_rank;
                                d.rows = n;
                                d.x_stride = QL;
                                d.codes = m.ocodes.p + g * v.width;
                                d.deltas = m.odeltas.p + g * v.width / 32U;
                                d.out = m.o_low.p + g * c.o_lora_rank;
                                d.out_stride = OLL;
                                if (o_low_a8) {
                                    d.a8_codes = m.olcodes.p + g * c.o_lora_rank;
                                    d.a8_deltas = m.oldeltas.p + g * c.o_lora_rank / 32U;
                                    d.a8_sums = m.olsums.p + g * c.o_lora_rank / 32U;
                                    d.a8_stride = OLL;
                                }
                                const bool written = m.dense(d, m.o.p + g * v.width, st, false);
                                o_low_quantized = o_low_quantized && written;
                            }
                        } else ds41::enqueue_q8_0_a8_prefill(v, st);
                    }
                    const bool fast_o_b = m.options.fp16_fast && m.fp16_at(16U, layer, n);
                    const bool trellis_o_b = trellis_attn != nullptr && !trellis_attn->o_b.empty();
                    if (!fast_o_b && !o_low_quantized && !trellis_o_b)
                        ds41::enqueue_quantize_a8(m.o_low.p, OLL, n, m.olcodes.p, m.oldeltas.p, m.olsums.p, st);
                    if (trellis_o_b) {
                        // STRIX_DS41_TRELLIS_PREFILL: the batch forward's K-half column slices, slice 0 into y then slice 1 added
                        if (tp) throw std::logic_error("deepseek41 prefill: the trellis o_b binding sums both K-halves on this rank");
                        const std::size_t half = OL / 2U;
                        for (std::size_t k = 0; k < trellis_attn->o_b.size(); ++k)
                            ds41::enqueue_trellis_linear_staged(*trellis_attn->o_b[k], m.o_low.p + k * half, m.y.p + std::size_t{r0} * H, n, OLL, H,
                                                                k == 1U, st);
                    } else {
                        // wo_b as two K-halves h0 (columns 0..4095) + h1 (4096..8191): h0 into y, then h1 accumulated
                        const bool fp16_o_b = m.fp16_at(16U, layer, n);
                        ds41::Q8A8DensePrefillView v;
                        v.weight = m.dev(p + "attn_output_b.weight");
                        v.width = OL / 2U;
                        v.row_width = OL;
                        v.count = H;
                        v.rows = n;
                        v.x_stride = OLL;
                        v.out = m.y.p + std::size_t{r0} * H;
                        v.out_stride = H;
                        v.exact = pin_exact(layer, ds41::kDenseOb);
                        if (tp) {
                            // this rank's K-half, exchanged; y = h0 + h1
                            v.k_offset = m.options.rank * (OL / 2U);
                            v.codes = m.olcodes.p;
                            v.deltas = m.oldeltas.p;
                            const std::size_t bytes = std::size_t{n} * H * 4U;
                            staged_half = static_cast<float*>(prefill_wire.send_staging(bytes));
                            v.out = staged_half ? staged_half : m.y_own.p;
                            if (fast_o_b) m.fast(&v, 1U, n, nullptr, 0U, m.o_low.p, st);
                            else m.dense(v,m.o_low.p,st,fp16_o_b);
                            const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, r0 / C};
                            if (staged_half) staged_halves_exchange.emplace(prefill_wire, st, staged_half, bytes, tag);
                            else halves_exchange.emplace(prefill_wire, st, m.y_own.p, m.y_other.p, bytes, tag);
                            pending = r0;
                        } else if (fast_o_b) {
                            v.width = OL;  // the whole K in one GEMM
                            m.fast(&v, 1U, n, nullptr, 0U, m.o_low.p, st);
                        } else if (split && m.options.fast_dense && m.arms.want_single_ob && !fp16_o_b && !m.dense_exact && !v.exact &&
                                   n >= ds41::fast_profile::dense_min_rows() && OLL == OL && OL == 8192U) {
                            v.width = OL;
                            v.codes = m.olcodes.p;
                            v.deltas = m.oldeltas.p;
                            if (!ds41::enqueue_q8_0_a8_fast_core(v, st)) {
                                v.width = OL / 2U;
                                v.k_parts = 2U;
                                m.dense(v, m.o_low.p, st, false);
                            }
                        } else if (!fp16_o_b && prefill_o_b_one()) {
                            v.k_parts = 2U;  // h0 + h1, one call
                            v.codes = m.olcodes.p;
                            v.deltas = m.oldeltas.p;
                            m.dense(v, m.o_low.p, st, false);
                        } else {
                            for (std::uint32_t part = 0; part < 2U; ++part) {
                                v.k_offset = part * (OL / 2U);
                                v.codes = m.olcodes.p + part * (OL / 2U);
                                v.deltas = m.oldeltas.p + part * (OL / 2U) / 32U;
                                v.accumulate = part == 1U;
                                m.dense(v,m.o_low.p+part*(OL/2U),st,fp16_o_b);
                            }
                        }
                    }
                    mark_part(4);
                }
                for (; !tp && chunks_cut < chunks_most; ++chunks_cut) cut(PrefillUnitLevel::finest, s.layer, "attn.pad");
                close_halves();
                mark_part(4);
                for (std::size_t k = 0; k < m.captured_points; ++k) {  // the ring at each in-run snapshot point
                    auto& ring = m.snap_rings[k * m.options.layers + layer];
                    check(hipMemcpyAsync(ring.p, Lof(0U).ring.p, Lof(0U).ring.n, hipMemcpyDeviceToDevice, st), "snapshot ring");
                    const std::uint32_t end = m.snap_points[k], first = end > attn::kWindow ? end - attn::kWindow : 0U;
                    ring_copy_kernel<<<end - first, 160, 0, st>>>(reinterpret_cast<const std::uint32_t*>(m.prefill_ring.p), m.prefill_capacity,
                                                                  reinterpret_cast<std::uint32_t*>(ring.p), AttentionHost::ring_capacity, first);
                    check(hipGetLastError(), "snapshot ring copy");
                }
                for (std::uint32_t sg = 0; sg < nseg; ++sg) {  // the live window of each sequence into its decode ring
                    const std::uint32_t end = P0 + seg_rows[sg], first = end > attn::kWindow ? end - attn::kWindow : 0U;
                    ring_copy_kernel<<<end - first, 160, 0, st>>>(reinterpret_cast<const std::uint32_t*>(seq_ring(sg).p), seq_capacity(sg),
                                                                  reinterpret_cast<std::uint32_t*>(Lof(sg).ring.p), AttentionHost::ring_capacity, first);
                    check(hipGetLastError(), "ring copy");
                }
            });
            break;
        }
        case Op::hc_post: {
            const int next = 1 - m.cur;
            // hc_fuse: the expansion + the next site's mixes when the next step is that site's hc_mix over the same rows
            // (attn: the ffn site; ffn: layer + 1's attention unless an Engram inject or the ULP diagnostic comes between)
            const auto* nx = &s + 1;
            const bool attn = s.site == "attn";
            const bool next_mix = hc_fuse && no > 0U && nx != m.plan.steps.data() + m.plan.steps.size() && nx->op == Op::hc_mix &&
                                  nx->site == (attn ? "ffn" : "attn") && nx->layer == s.layer + (attn ? 0 : 1) &&
                                  (attn || (layer + 1U < m.options.layers && lrows[layer + 1U].o0 == o0 &&
                                            m.options.null_ulp_layer != static_cast<int>(layer)));
            // ffn: the MoE step's canonical sum read in place (its three terms over these rows) by the collapse site or the
            // expansion alone (enqueue_hc_site takes the terms only there), else y stored
            const bool sum_in = !attn && pending_sum.layer == s.layer && pending_sum.o0 == o0 && pending_sum.rows == no &&
                                (!next_mix || (hc_collapse && lrows[layer + 1U].x0 == o0));
            if (!sum_in) settle_sum(true);
            const float* sub = sum_in ? pending_sum.shared : m.y.p + std::size_t{o0} * H;
            const float* sub_low = sum_in ? pending_sum.low : nullptr;
            const float* sub_high = sum_in ? pending_sum.high : nullptr;
            if (next_mix) {
                // as enqueue_hc_expand + enqueue_hc_mixes (the next hc_mix is skipped)
                ds41::HcSiteView v;
                v.rows = no;
                v.hidden = H;
                v.sub = sub;
                v.sub_low = sub_low;
                v.sub_high = sub_high;
                v.residual = stream_now() + std::size_t{o0} * stream_row;
                v.expand_mixes = (attn ? m.mix_attn.p : m.mix_ffn.p) + o0;
                v.stream = m.streams[next].p + std::size_t{o0} * stream_row;
                v.fn = m.devh(nx->weights[0]);
                v.base = m.devf(nx->weights[1]);
                v.scale = m.devf(nx->weights[2]);
                v.iters = c.hc_sinkhorn_iters;
                v.hc_eps = static_cast<float>(c.hc_eps);
                v.mix_norm_eps = 1e-20F;
                v.mixes_out = (attn ? m.mix_ffn.p : m.mix_attn.p) + o0;
                v.partial = m.mix_partial.p;
                v.counters = m.hc_counters.p;
                v.launches = 1;
                v.form = 2;
                v.tile = no >= 8U ? 8U : 0U;  // 0: by the row count (1, 2 or 4)
                // the next site's collapse uses this expansion's mixes (mix_attn after attn, mix_ffn after ffn) from its
                // first row: o0 for the ffn site, the next layer's x0 for its attention
                if (hc_collapse && (attn || lrows[layer + 1U].x0 == o0)) {
                    v.collapse_out = m.x.p + std::size_t{o0} * H;
                    hc_collapsed = true;
                }
                const bool bf16_site = v.sub && v.fn && v.form == 2 && v.launches == 1 && !v.norm_weight;
                const bool bf16 = bf16_site && m.options.fast_dense && m.arms.want_hc_bf16 && !m.dense_exact;
                const bool pack = attn && bf16 && v.collapse_out;
                ds41::enqueue_hc_site(v, st, bf16, pack ? ds41::HcPacked::output :
                    packed_ffn ? ds41::HcPacked::input : ds41::HcPacked::none);
                packed_ffn = pack;
                hc_mixed = true;
            } else if (packed_ffn) {
                ds41::enqueue_hc_expand_packed_input(sub, stream_now() + std::size_t{o0} * stream_row, m.mix_ffn.p + o0,
                    no, H, m.streams[next].p + std::size_t{o0} * stream_row, st, sub_low, sub_high);
                packed_ffn = false;
            } else if (no > 0U)
                ds41::enqueue_hc_expand(sub, stream_now() + std::size_t{o0} * stream_row,
                                        (s.site == "attn" ? m.mix_attn.p : m.mix_ffn.p) + o0, no, H, m.streams[next].p + std::size_t{o0} * stream_row,
                                        st, sub_low, sub_high, m.options.fast_dense && m.arms.want_hc_bf16 && !m.dense_exact);
            settle_sum(false);  // the terms are read (stream order): the staged half-sum lease goes back
            m.cur = next;
            if (s.site == "ffn") {
                m.identity_pre = false;
                if (m.options.null_ulp_layer == static_cast<int>(layer) && no > 0U) {
                    const std::size_t count = std::size_t{no} * stream_row;
                    check(strix::core::null_ulp::enqueue(stream_now() + std::size_t{o0} * stream_row, count, m.options.null_seed, st), "ulp flip");
                    result.null_nudged += count;
                }
                if (m.options.trace) {
                    PrefillLayerTrace t;
                    t.router_ids = std::move(trace_router);
                    trace_router.clear();
                    if (m.roles[layer].owns_index) {
                        const auto idx = download(m.attn[layer].idx.p, std::size_t{Tn} * attn::kTopK, st);
                        const auto cnt = download(m.attn[layer].idx_count.p, Tn, st);
                        t.index_sets.resize(Tn);
                        for (std::uint32_t r = 0; r < Tn; ++r) {
                            std::uint64_t h = 0;
                            const std::uint32_t k = std::min<std::uint32_t>(cnt[r], attn::kTopK);
                            for (std::uint32_t j = 0; j < k; ++j) {
                                std::uint64_t x = idx[std::size_t{r} * attn::kTopK + j] + 0x9E3779B97F4A7C15ULL;
                                x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
                                x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
                                h += x ^ (x >> 31);
                            }
                            t.index_sets[r] = h ^ (std::uint64_t{k} << 48);
                        }
                    }
                    if (no > 0U) {
                        row_hash_kernel<<<no, 256, 0, st>>>(stream_now() + std::size_t{o0} * stream_row, stream_row, m.trace_hash.p);
                        check(hipGetLastError(), "row hash");
                        t.row_hashes = download(m.trace_hash.p, no, st);
                    }
                    const std::uint32_t tail = std::min(std::max(m.options.quality_head_rows, 1U), Tn);
                    t.tail = download(stream_now() + std::size_t{Tn - tail} * stream_row, std::size_t{tail} * stream_row, st);
                    result.trace.push_back(std::move(t));
                }
                if (m.options.stream_hashes)  // the last row's stream, on its owner (row_split: 0 on the other rank)
                    result.stream_hashes.push_back(last_local ? fnv_bytes(download(stream_now() + std::size_t{Tn - 1U} * stream_row, stream_row, st).data(),
                                                                          stream_row * 4U)
                                                              : 0U);
                if (gseed_rows != 0U && layer + 1U >= m.options.layers - 3U && layer + 1U < m.options.layers) {
                    // group pass: this rank's seed rows of every member, packed in member order
                    const auto j = layer + 4U - m.options.layers;
                    std::uint32_t at = 0;
                    for (std::uint32_t sg = 0; sg < nseg; ++sg) {
                        if (gs_own[sg] != 0U)
                            check(hipMemcpyAsync(m.group_seed[j].p + std::size_t{at} * stream_row, stream_now() + std::size_t{gs_l0[sg]} * stream_row,
                                                 std::size_t{gs_own[sg]} * stream_row * 4U, hipMemcpyDeviceToDevice, st), "seed rows");
                        at += gs_own[sg];
                    }
                }
                if (seed_n != 0U && layer + 1U >= m.options.layers - 3U && layer + 1U < m.options.layers) {
                    const auto j = layer + 4U - m.options.layers;
                    if (seed_own != 0U)
                        check(hipMemcpyAsync(m.seed_local[j].p, stream_now() + std::size_t{seed_l0} * stream_row,
                                             std::size_t{seed_own} * stream_row * 4U, hipMemcpyDeviceToDevice, st), "seed rows");
                    if (seed_early && !defer) assemble_seed(j, true);
                }
            }
            break;
        }
        case Op::router: {
            const std::uint32_t peer_count = split ? Tp - local_of(peer, R0.o0) : 0U;
            want_joint = split &&
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                !transient_experts &&
#endif
                (m.moe_joint || joint_sel || ds41::moe_joint_layer(peer_count, no, auto_joint_cap) ||
                (prefill_joint_layer() && ds41::moe_joint_layer(peer_count, no, prefill_joint_layer_rows())));
            // Reuse the peer arrays as [peer; own] without growing the arena. The send reads
            // max(np, no) rows, but unpack must never write padding over the first own row.
            compact_input = want_joint && m.pack && m.external_moe_only && m.routed_rot_lut.replaces(layer) &&
                            peer_count + no <= m.routed_rot_lut.capacity() && ds41::joint_input_fits(peer_count, no, m.peer_xcodes.n / H);
            const std::size_t route_at = std::size_t{compact_input ? peer_count : o0} * K;
            route_ids = (compact_input ? m.peer_ids.p : m.ids.p) + route_at;
            route_weights = (compact_input ? m.peer_route_w.p : m.route_w.p) + route_at;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            predictions.clear();
#endif
            if (no == 0U) {
                if (m.options.routing_loads) result.routing_loads.emplace_back(c.n_routed_experts, 0U);
                if (split) begin_moe_input(R0, o0, no, layer);  // nothing of this rank's crosses, but the gather still pairs with the peer's
                break;
            }
            ds41::RouterView v;
            v.x = m.x.p + std::size_t{o0} * H;
            if (m.options.shared_router_bf16.contains(s.weights[0])) v.weight_bf16 = m.devh(s.weights[0]);
            else v.weight = m.devf(s.weights[0]);
            v.bias = m.devf(s.weights[1]);
            v.bias_image = m.devf(s.weights[2]);
            v.image_rows = m.image_rows.p + o0;
            v.rows = no;
            v.hidden = H;
            v.experts = c.n_routed_experts;
            v.top_k = K;
            v.route_scale = static_cast<float>(c.routed_scaling_factor);
            v.scores = m.scores.p;
            v.ids = route_ids;
            v.weights = route_weights;
            ds41::enqueue_prefill_router(v, st, solo_wmma && m.options.fast_dense && !m.router_layers.empty() ? &m.router_layers[layer] : nullptr,
                                         m.router_flags.p);
            if (m.options.trace) trace_router = download(route_ids, std::size_t{no} * K, st);
            if (split) begin_moe_input(R0, o0, no, layer);  // the MoE input of this rank's rows is ready; the shared expert runs while it crosses
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            if (native_union) {
                // Only compact route metadata crosses the boundary. All
                // expert bytes stay in the target's registered arena.
                if (no >= 1024 && layer+1 < (defer ? first_decoder : m.options.layers)) {
                    const auto next = std::find_if(m.plan.steps.begin(),m.plan.steps.end(),[&](const auto& step) {
                        return step.op == Op::router && step.layer == static_cast<int>(layer+1);
                    });
                    if (next != m.plan.steps.end()) {
                        const auto pitch = std::size_t{H}*sizeof(float);
                        check(hipMemcpy2DAsync(sample_x.p,pitch,v.x,(no/512)*pitch,pitch,512,
                                               hipMemcpyDeviceToDevice,st),"span router sample");
                        auto probe = v;
                        probe.x = sample_x.p;
                        probe.rows = 512;
                        probe.image_rows = nullptr;
                        probe.weight = nullptr;
                        probe.weight_bf16 = nullptr;
                        if (m.options.shared_router_bf16.contains(next->weights[0]))
                            probe.weight_bf16 = m.devh(next->weights[0]);
                        else probe.weight = m.devf(next->weights[0]);
                        probe.bias = m.devf(next->weights[1]);
                        probe.bias_image = m.devf(next->weights[2]);
                        probe.ids = sample_ids.p;
                        probe.weights = sample_weights.p;
                        ds41::enqueue_prefill_router(probe,st);
                        predictions = ::strix::exec::LayerSpanPrefill::predictions(
                            download(sample_ids.p,512ULL*K,st),c.n_routed_experts,m.options.layer_span.bank_width);
                    }
                }
            }
            if (((native_union && !split) || publish_routes) && no) {
                if (!route_fence.ready) {
                    check(hipHostMalloc(reinterpret_cast<void**>(&route_fence.ids), std::size_t{T} * K * sizeof(unsigned),
                                        hipHostMallocDefault), "route staging");
                    check(hipEventCreateWithFlags(&route_fence.ready, hipEventDisableTiming), "route event");
                }
                check(hipMemcpyAsync(route_fence.ids, route_ids, std::size_t{no} * K * sizeof(unsigned),
                                     hipMemcpyDeviceToHost, st), "route copy");
                check(hipEventRecord(route_fence.ready, st), "route publication");
            }
#endif
            if (m.options.routing_loads) {  // per-expert entries of this layer's output rows
                const auto ids = download(route_ids, std::size_t{no} * K, st);
                auto load = ::strix::exec::LayerSpanPrefill::counts(ids, c.n_routed_experts);
                result.routing_loads.push_back(std::move(load));
            }
            break;
        }
        case Op::shared_expert: {
            if (no == 0U) break;
            const auto run_shared = [&, o0, no] {
                if (const auto* gate = m.trellis_site(s.weights[0])) {
                    // STRIX_DS41_TRELLIS_PREFILL: the batch forward's whole shared expert (gate, up, clamped SwiGLU in F32,
                    // down) from the F32 normed x, kTrellisSharedRows rows at a time
                    const auto* up = m.trellis_site(s.weights[1]);
                    const auto* down = m.trellis_site(s.weights[2]);
                    if (up == nullptr || down == nullptr) throw std::logic_error("deepseek41 prefill: a partial trellis shared expert");
                    const std::size_t need = std::size_t{Impl::kTrellisSharedRows} * I;
                    if (m.tr_gate.n < need) {
                        m.tr_gate = Dev<float>(need);
                        m.tr_up = Dev<float>(need);
                        m.tr_act = Dev<float>(need);
                    }
                    for (std::uint32_t r = 0; r < no; r += Impl::kTrellisSharedRows) {
                        const std::uint32_t n = std::min(Impl::kTrellisSharedRows, no - r);
                        const float* x = m.x.p + std::size_t{o0 + r} * H;
                        ds41::enqueue_trellis_linear_staged(*gate, x, m.tr_gate.p, n, H, I, false, st);
                        ds41::enqueue_trellis_linear_staged(*up, x, m.tr_up.p, n, H, I, false, st);
                        ds41::enqueue_swiglu_f32(m.tr_gate.p, m.tr_up.p, n, I, static_cast<float>(c.swiglu_limit), m.tr_act.p, st);
                        ds41::enqueue_trellis_linear_staged(*down, m.tr_act.p, m.shared.p + std::size_t{o0 + r} * H, n, I, H, false, st);
                    }
                    return;
                }
                const auto gate_row = row_bytes(ds41::WeightFormat::q8_0, H), down_row = row_bytes(ds41::WeightFormat::q8_0, I);
                // FAST lever ds41-shared-f16-v1 (PrefillOptions::fast_shared): gate and up as two Q8_0 x A8 products on the FAST
                // dense core into FP32, the exact epilogue swiglu_a8 (clamped SwiGLU + A8 of the activations, the CUDA FAST form),
                // then down on the same core into this rank's shared rows. Below the FAST dense row floor, or for a view the
                // core does not take, the exact expert kernels below (the whole expert in one form).
                if (m.options.fast_shared && no >= m.fast_shared_min_rows) {
                    constexpr std::uint32_t kSharedFastRows = ds41::dense_geometry::kPolicy.shared_fast_rows;
                    const std::uint32_t pass = std::min(no, kSharedFastRows);
                    const auto product = [&](const std::uint8_t* weight, std::uint32_t width, std::uint32_t count, const std::int8_t* codes,
                                             const float* deltas, float* out, std::uint32_t rows) {
                        ds41::Q8A8DensePrefillView v;
                        v.weight = weight;
                        v.width = width;
                        v.count = count;
                        v.codes = codes;
                        v.deltas = deltas;
                        v.rows = rows;
                        v.x_stride = width;
                        v.out = out;
                        v.out_stride = count;
                        return v;
                    };
                    const auto* wg = static_cast<const std::uint8_t*>(m.dev(s.weights[0]));
                    const auto* wu = static_cast<const std::uint8_t*>(m.dev(s.weights[1]));
                    const auto* wd = static_cast<const std::uint8_t*>(m.dev(s.weights[2]));
                    const std::int8_t* xc = m.xcodes.p + std::size_t{o0} * H;
                    const float* xd = m.xdeltas.p + std::size_t{o0} * H / 32U;
                    float* out = m.shared.p + std::size_t{o0} * H;
                    if (ds41::q8_0_a8_fast_core_supported(product(wg, H, I, xc, xd, out, pass)) &&
                        ds41::q8_0_a8_fast_core_supported(product(wu, H, I, xc, xd, out, pass)) &&
                        ds41::q8_0_a8_fast_core_supported(product(wd, I, H, m.sh_codes.p, m.sh_deltas.p, out, no))) {
                        reserve_shared_fast(m.sh_gate, m.sh_up, std::size_t{kSharedFastRows} * I, [](unsigned) {});
                        for (std::uint32_t r = 0; r < no; r += kSharedFastRows) {
                            const std::uint32_t n = std::min(kSharedFastRows, no - r);
                            const std::int8_t* c0 = xc + std::size_t{r} * H;
                            const float* d0 = xd + std::size_t{r} * H / 32U;
                            if (m.options.fast_shared && m.arms.want_shared_a8 && !m.dense_exact) {
                                auto gu = product(wg, H, I, c0, d0, m.sh_gate.p, n);
                                gu.a8_codes = m.sh_codes.p + std::size_t{r} * I;
                                gu.a8_deltas = m.sh_deltas.p + std::size_t{r} * I / 32U;
                                gu.a8_sums = m.sh_sums.p + std::size_t{r} * I / 32U;
                                gu.a8_stride = I;
                                if (ds41::enqueue_fast_a8(gu, 1U, wu, static_cast<float>(c.swiglu_limit), st)) continue;
                            }
                            (void)ds41::enqueue_q8_0_a8_fast_core(product(wg, H, I, c0, d0, m.sh_gate.p, n), st);
                            (void)ds41::enqueue_q8_0_a8_fast_core(product(wu, H, I, c0, d0, m.sh_up.p, n), st);
                            ds41::enqueue_swiglu_a8(m.sh_gate.p, m.sh_up.p, n, I, static_cast<float>(c.swiglu_limit),
                                                    m.sh_codes.p + std::size_t{r} * I, m.sh_deltas.p + std::size_t{r} * I / 32U,
                                                    m.sh_sums.p + std::size_t{r} * I / 32U, st);
                        }
                        (void)ds41::enqueue_q8_0_a8_fast_core(product(wd, I, H, m.sh_codes.p, m.sh_deltas.p, out, no), st);
                        return;
                    }
                }
                const auto& routes = site_routes(no, 1U);
                ds41::PrefillGateUpView gu;
                gu.gate = m.dev(s.weights[0]);
                gu.up = m.dev(s.weights[1]);
                gu.expert_stride_bytes = gate_row * I;
                gu.row_bytes = gate_row;
                gu.hidden = H;
                gu.inter = I;
                gu.routes = routes;
                gu.codes = m.xcodes.p + std::size_t{o0} * H;
                gu.deltas = m.xdeltas.p + std::size_t{o0} * H / 32U;
                gu.limit = static_cast<float>(c.swiglu_limit);
                gu.act_codes = m.sh_codes.p;
                gu.act_deltas = m.sh_deltas.p;
                gu.act_sums = m.sh_sums.p;
                ds41::enqueue_prefill_gate_up(ds41::WeightFormat::q8_0, gu, st);
                ds41::PrefillDownView dv;
                dv.weights = m.dev(s.weights[2]);
                dv.expert_stride_bytes = down_row * H;
                dv.row_bytes = down_row;
                dv.width = I;
                dv.outputs = H;
                dv.routes = routes;
                dv.codes = m.sh_codes.p;
                dv.deltas = m.sh_deltas.p;
                dv.out = m.shared.p + std::size_t{o0} * H;
                ds41::enqueue_prefill_down(ds41::WeightFormat::q8_0, dv, st);
            };
            // The plan step is stable. Capture its row bounds by value across dispatch iterations.
            if (!full_peer_lead && want_joint && overlap_input && staged_on_comm && moe_input_rows && m.staged_half &&
                m.external_moe_only && no + (Tp - local_of(peer, R0.o0)) <= m.routed_rot_lut.capacity())
                deferred_shared = run_shared;
            else
                sync_time(moe_s, run_shared);
            break;
        }
        case Op::routed_experts:
            break;  // with the combine, chunk by chunk
        case Op::combine: {
            sync_time(moe_s, [&] {
                const std::uint32_t moe_half = m.expert_tp ? 0U : m.options.rank;  // expert TP: every slot in half 0
                if (m.options.stream_experts) {
                    // this layer's slot was filled meanwhile; the other slot (layer - 1, finished) takes layer + 1
                    if (m.slots[layer % 2U].layer != static_cast<std::int32_t>(layer)) join_prefetch();
                    if (m.slots[layer % 2U].layer != static_cast<std::int32_t>(layer)) load_experts(layer);
                    join_prefetch();
                    start_prefetch(layer + 1U);
                    if (m.slots[layer % 2U].layer != static_cast<std::int32_t>(layer))
                        throw std::logic_error("deepseek41 prefill: expert slot not loaded");
                }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                if (native_union && !split && no) {
                    const auto union_ids = route_fence.join(std::size_t{no} * K);
                    m.options.native->hold_union(layer, union_ids, K, m.options.layer_span.dense_coverage,
                                                 m.options.layer_span.warm_per_layer, predictions);
                }
                const unsigned staged_prefix = stage_prompt ? m.options.native->join_prompt(layer) : 0U;
                const auto lookahead = [&] {
                    const auto end = defer ? first_decoder : m.options.layers;
                    if (layer + 1U < end)
                        m.options.native->lookahead_prompt(layer, end, Tn - lrows[layer + 1U].o0, st);
                };
                const bool partitioned = transient_experts && staged_prefix < local_experts;
#endif
                const auto finish_moe = [&](bool streamed) {
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    if (m.options.native) {
                        if (!partitioned) m.options.native->advance(layer, st, native_union);
                        return;
                    }
#endif
                    if (!m.moe_persist || streamed) check(hipStreamSynchronize(st), "moe");
                };
                auto w = m.moe_weights(layer);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                if (stage_full || (native_union && !split && no) || staged_prefix == local_experts)
                    check(::strix::moe_core::stage_held_routes(w.resident, local_experts, held_map.p, st), "held expert map");
                if (stage_prompt && !partitioned)
                    lookahead();
#endif
                // After attention expansion, only the staged input prefix is live.
                // All combines consume the slots on st before FFN hc_post writes this residual.
                if (m.external_raw.p) w.borrowed_raw = m.external_raw.p;
                else if (m.slot_offset) w.borrowed_raw = m.streams[1 - m.cur].p + m.slot_offset;
                // Window size is arithmetic-independent (S4 on/off hashes equal). A rank-local
                // allocation fallback changes timing only; no cross-rank exchange is needed.
                const std::uint32_t pass_rows = std::max(no, split ? Tp - local_of(peer, R0.o0) : 0U);
                const auto task_cap = m.task != nullptr ? m.task->opt.moe_chunk_rows : 0U;
                const auto base_rows = task_cap != 0U ? std::min(task_cap, m.options.moe_chunk_rows) : m.options.moe_chunk_rows;
                auto desired_rows = ds41::bounded_moe_window_rows(m.options.moe_chunk_rows, C, pass_rows,
                    prefill_moe_window_cap(), prefill_moe_pass_window() && m.moe_window_auto, task_cap);
                const bool admitted_w4a4 = w4a4_run == nullptr;
                if (admitted_w4a4) desired_rows = m.w4a4_routed->window();
                const auto make_moe = [&](std::uint32_t rows) {
                    return m.make_moe_scratch(w, rows, admitted_w4a4 ? w4a4::pass_bytes(rows, m.w4a4_inter()) : 0U);
                };
                std::unique_ptr<ds41::PrefillMoe> layer_moe;
                auto& scratch = m.moe_persist ? m.moe : layer_moe;
                // Voted W4A4 already owns the arena. On the ordinary path
                // establish the base window before attempting optional growth.
                // Only a fully external partition can keep a compact arena across layers.
                // Consume each window before reusing its slots on the same stream.
                if (!scratch) scratch = make_moe(m.k2.active() ? m.k2.max_rows() : m.external_moe_only ? m.routed_rot_lut.capacity() :
                                                 (admitted_w4a4 ? desired_rows : base_rows));
                if (!m.external_moe_only && !moe_growth_failed && scratch->chunk_rows() < desired_rows) {
                    check(hipStreamSynchronize(st), "moe window grow");
                    const auto owned = m.distributed() ? m.expert_end - m.expert_first : c.n_routed_experts;
                    const auto bytes = ds41::prefill_moe_layout(desired_rows, K, owned, w.hidden, w.inter, w.down_width).bytes;
                    std::size_t free_bytes = 0, total_bytes = 0;
                    // The full replacement is additional storage until the old scratch can be freed.
                    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
                        clear_allocation_error();
                        moe_growth_failed = true;
                    } else {
                        // A paired W4A4 refusal may be due to UMA pressure.
                        // Keep optional A8 growth inside both readings too.
                        if (w4a4_run && *w4a4_run) {
                            const auto joint = ds41::prefill_joint_layout(desired_rows, K, w.hidden).bytes;
                            free_bytes = ds41::w4a4_cache::budget(free_bytes, total_bytes, joint, ::strix::host_memory::read_meminfo());
                        }
                        if (bytes <= free_bytes && !ds41::try_grow_moe_scratch(scratch, bytes, free_bytes, [&] { return make_moe(desired_rows); })) {
                            clear_allocation_error();
                            moe_growth_failed = true;
                        }
                    }
                }
                scratch->set_weights(w);
                ds41::PrefillMoe& moe = *scratch;
                const std::uint32_t MC = moe.chunk_rows();
                // A task's MoE chunk TMC <= MC: the same PrefillMoe (no second scratch) on views of TMC rows (chunk 0 of
                // the view; the outputs are indexed relative to the view's first row). Rows are independent in the MoE,
                // so the bits are those of the MC chunks. Without a task (or TMC = MC) the chunks of MC rows as before.
                const std::uint32_t TMC = m.task != nullptr && m.task->opt.moe_chunk_rows != 0U ? std::min(m.task->opt.moe_chunk_rows, MC) : MC;
                const auto pieces = [&](std::uint32_t n) { return TMC == MC ? moe.chunks(n) : (n + TMC - 1U) / TMC; };
                const auto view = [&](const ds41::PrefillMoeInputs& a, std::uint32_t r0, std::uint32_t cap = 0U) {
                    ds41::PrefillMoeInputs v = a;
                    v.rows = std::min(cap != 0U ? cap : TMC, a.rows - r0);
                    if (a.source_rows) v.source_rows = a.source_rows + std::size_t{r0} * H;
                    v.ids = a.ids + std::size_t{r0} * K;
                    v.weights = a.weights + std::size_t{r0} * K;
                    v.codes = a.codes + std::size_t{r0} * H;
                    v.deltas = a.deltas + std::size_t{r0} * H / (w.external_slots && split ? 64U : 32U);
                    if (a.shared != nullptr) v.shared = a.shared + std::size_t{r0} * H;
                    return v;
                };
                // shared W4A4 body (STRIX_MOE_EXPERT_GEMM=w4a4: opt-in, FAST MoE, an A4 layer of the policy, admitted for
                // the run above; world 1 or two expert-parallel ranks, resident or slot-streamed experts): the layer's step
                // table is made on its first pass. A full image serves every piece, or the inactive residual holds one
                // expert range at a time. The status survives all pieces and is read after the prompt (settle).
                const char* w4a4_decline = w4a4_run;
                if (w4a4_decline == nullptr) w4a4_decline = w4a4::layer_reason(layer, K, c.n_routed_experts, H, m.w4a4_inter());
                w4a4::decline_once(w4a4_decline);
                // below the row threshold (or not admitted) the layer keeps the A8 route: no step table, no encode
                const bool use_w4a4 = w4a4_decline == nullptr && m.w4a4_routed != nullptr && layer < w4a4_layer.size() && w4a4_layer[layer] != 0U;
                const auto* w4a4_gate = static_cast<const std::uint8_t*>(w.gate);
                const auto* w4a4_up = static_cast<const std::uint8_t*>(w.up);
                const auto* w4a4_down = static_cast<const std::uint8_t*>(w.down);
                // the slot rows of `piece` (rows <= MC) into the MoE's raw slots: this rank's held experts only
                // route kRouteGateUp (a ":down" A8 fallback): W4A4 gate / up writes h to the raw slots, then the incumbent
                // A8 down of the same experts turns them into the down slot rows the combine reads
                const bool w4a4_full = use_w4a4 && w4a4_layer[layer] == ds41::w4a4_cache::kRouteFull;
                const bool external = w.external_slots || use_w4a4;
                const ds41::PrefillMoe::SlotPass slot_pass = [&](const ds41::PrefillMoeInputs& piece, void*) {
                    if (w.external_slots && m.k2.replaces(layer)) {  // the F32 rows, passes of the bank's rows (EP2: own experts' slots)
                        m.k2.enqueue(layer, piece.source_rows, piece.ids, moe.raw_slots(), piece.rows, w.limit, st);
                        return;
                    }
                    if (w.external_slots) {
                        // Split rows already carry the same staged input as decode.
                        const auto capacity = m.routed_rot_lut.capacity();
                        for (unsigned r = 0; r < piece.rows; r += capacity) {
                            const auto slot = std::size_t{r} * K;
                            const auto at = std::size_t{r} * H;
                            const auto rows = std::min(capacity, piece.rows - r);
                            if (split)
                                m.routed_rot_lut.enqueue_staged(layer, piece.codes + at, piece.deltas + at / 64U,
                                    piece.ids + slot, moe.raw_slots() + slot * H, rows, w.limit, st);
                            else
                                m.routed_rot_lut.enqueue(layer, piece.source_rows + at, piece.ids + slot,
                                    moe.raw_slots() + slot * H, rows, w.limit, st);
                        }
                        return;
                    }
                    // The current residual stays live. The next one is dead
                    // from the attention expansion through this layer's last
                    // slot pass. FFN hc_post then overwrites it on this stream.
                    auto& spare = m.streams[1 - m.cur];
                    m.w4a4_routed->run(layer, w4a4_gate, w4a4_up, w4a4_down, piece.ids, piece.rows, piece.codes, piece.deltas, w.limit,
                                       moe, st, {spare.p, spare.n}, w4a4_full);
                    if (!w4a4_full) moe.down_from_slots(piece, st);
                };
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                // Sweep the union of peer and own routes once. A lease spans all
                // row windows, but never a task boundary or a wire exchange.
                const auto transient_pass = [&](const ds41::PrefillMoeInputs& a, float* dst_a,
                                                const ds41::PrefillMoeInputs& b, float* dst_b) {
                    const unsigned rows = a.rows + b.rows;
                    if (!rows) {
                        if (staged_prefix) m.options.native->advance(layer, st, true);
                        return;
                    }
                    const auto n = std::size_t{rows} * K;
                    const auto a_n = std::size_t{a.rows} * K;
                    const auto b_n = std::size_t{b.rows} * K;
                    std::vector<unsigned> ids;
                    if (publish_routes && !split) {
                        const auto published = route_fence.join(n);
                        ids.assign(published.begin(), published.end());
                    } else if (publish_routes && split && n <= std::size_t{T} * K) {
                        if (a_n) {
                            if (!route_fence.ready) {
                                check(hipHostMalloc(reinterpret_cast<void**>(&route_fence.ids), std::size_t{T} * K * sizeof(unsigned),
                                                    hipHostMallocDefault), "route staging");
                                check(hipEventCreateWithFlags(&route_fence.ready, hipEventDisableTiming), "route event");
                            }
                            check(hipMemcpyAsync(route_fence.ids + b_n, a.ids, a_n * sizeof(unsigned),
                                                 hipMemcpyDeviceToHost, st), "route copy");
                            check(hipEventRecord(route_fence.ready, st), "route publication");
                        }
                        const auto published = route_fence.join(n);
                        ids.reserve(n);
                        if (a_n) ids.insert(ids.end(), published.begin() + static_cast<std::ptrdiff_t>(b_n), published.end());
                        if (b_n) ids.insert(ids.end(), published.begin(), published.begin() + static_cast<std::ptrdiff_t>(b_n));
                    } else {
                        if (a.rows) ids = download(a.ids, a_n, st);
                        if (b.rows) {
                            const auto more = download(b.ids, b_n, st);
                            ids.insert(ids.end(), more.begin(), more.end());
                        }
                    }
                    const unsigned first = m.distributed() ? m.expert_first : 0U;
                    // Reuse the normal raw arena for the first window. Only
                    // later windows need extra storage between partitions.
                    const unsigned head = std::min(MC, a.rows ? a.rows : b.rows);
                    // After gather the next residual is dead until FFN hc_post.
                    // Borrow whole windows only. The second view restarts its
                    // window grid, even when the first ends with a short tail.
                    auto& spare = m.streams[1 - m.cur];
                    const auto capacity = spare.n / (std::size_t{K} * H);
                    const auto end_row = native_residual_end(a.rows, rows, MC, capacity);
                    const auto extra = (rows - end_row) * K * H;
                    if (partition_slots.n < extra) partition_slots = Dev<float>(extra);
                    if (partition_ids.n < n) partition_ids = Dev<unsigned>(n);
                    const auto run_group = [&](const auto& masked, bool last) {
                        partition_ids.upload(masked, st);
                        // The attention lanes have joined. Reuse their upload
                        // fence to recycle the host mask while the GPU runs.
                        if (!gu_first && !last)
                            check(hipEventRecord(m.chunk_ready, st), "partition mask uploaded");
                        const auto run = [&](const ds41::PrefillMoeInputs& input, unsigned offset, float* out) {
                            for (unsigned r = 0; r < input.rows; r += MC) {
                                const auto original = view(input, r, MC);
                                auto part = original;
                                const auto at = offset + r;
                                part.ids = partition_ids.p + std::size_t{at} * K;
                                std::vector<unsigned> counts(local_experts);
                                const auto entries = std::span(masked).subspan(std::size_t{at} * K, std::size_t{part.rows} * K);
                                for (unsigned id : entries)
                                    if (id >= first && id - first < local_experts) ++counts[id - first];
                                part.partition_counts = counts;
                                auto* slots = !at ? moe.raw_slots() : at < end_row ?
                                    spare.p + std::size_t{at - head} * K * H :
                                    partition_slots.p + (at - end_row) * K * H;
                                moe.enqueue_partition(part, original, slots, last ? out + std::size_t{r} * H : nullptr,
                                                      moe_half, !m.distributed(), st);
                            }
                        };
                        run(a, 0U, dst_a);
                        run(b, a.rows, dst_b);
                    };
                    if (gu_first) {
                        std::vector<unsigned> masked(ids.size());
                        m.options.native->prefill_banks(layer, ids, w, reinterpret_cast<std::int32_t*>(held_map.p), st,
                            [&](const auto& weights, auto group, auto down, bool last) {
                                std::vector<bool> active(c.n_routed_experts);
                                for (unsigned id : group) active.at(first + id) = true;
                                for (std::size_t i = 0; i < ids.size(); ++i)
                                    masked[i] = active.at(ids[i]) ? ids[i] : c.n_routed_experts;
                                moe.set_weights(weights);
                                moe.wait_before_down(std::move(down));
                                run_group(masked, last);
                            });
                        return;
                    }
                    bool carried = false;
                    const auto bank = ::strix::exec::native_prompt_bank(transient_experts);
                    native_prompt_groups(ids, c.n_routed_experts, first, local_experts, bank, staged_prefix,
                                         [&](auto group, const auto& masked, auto remaining, bool ready) {
                        const bool last = remaining.empty();
                        if (!ready && !carried) m.options.native->hold_union(layer, group, K, 1.0, 0, {});
                        // The lease covers every unmasked route. Snapshot again
                        // after each publication, before either view consumes it.
                        auto leased = w;
                        check(::strix::moe_core::stage_held_routes(leased.resident, local_experts, held_map.p, st),
                              "transient expert map");
                        moe.set_weights(leased);
                        carried = !last && transient_experts > 1U;
                        auto next = std::min<std::size_t>(bank, remaining.size());
                        if (carried) next = m.options.native->stage_chunk(layer, remaining, st);
                        else if (last && stage_prompt && transient_experts > 1U)
                            lookahead();
                        run_group(masked, last);
                        if (carried) {
                            m.options.native->join_chunk(st);
                            check(hipEventSynchronize(m.chunk_ready), "partition mask reuse");
                        } else m.options.native->advance(layer, st, true);
                        return next;
                    });
                };
#endif
                const auto half_piece = [&](const ds41::PrefillMoeInputs& a, std::uint32_t k, float* out) {
                    if (external) {  // the same pieces (TMC = MC: chunk k of MC rows), the half sum of the W4A4 slots
                        const auto piece = view(a, k * TMC);
                        slot_pass(piece, st);
                        moe.half_from_slots(piece, moe_half, out + std::size_t{k} * TMC * H, st);
                    } else if (TMC == MC) moe.enqueue_half(a, k, moe_half, out, st);  // expert TP: every slot in half 0
                    else moe.enqueue_half(view(a, k * TMC), 0U, moe_half, out + std::size_t{k} * TMC * H, st);
                };
                ds41::PrefillMoeInputs in;
                in.source_rows = m.x.p + std::size_t{o0} * H;
                in.rows = no;
                in.ids = route_ids;
                in.weights = route_weights;
                in.codes = m.xcodes.p + std::size_t{o0} * H;
                in.deltas = m.xdeltas.p + std::size_t{o0} * H / 32U;
                in.shared = m.shared.p + std::size_t{o0} * H;
                float* y = m.y.p + std::size_t{o0} * H;
                // world 2, y = (shared + low) + high of this rank's rows (low: rank 0's half on both ranks); hc_fuse: not
                // stored, this layer's ffn hc_post reads the three terms in place (pending_sum), same bits
                const auto sum_rows = [&](const float* low, const float* high) {
                    if (no == 0U) return;
                    if (hc_fuse) pending_sum = PendingSum{s.layer, o0, no, in.shared, low, high};
                    else ds41::enqueue_canonical_sum(in.shared, low, high, std::size_t{no} * H, y, st);
                };
                float* own = m.half_own.p + std::size_t{o0} * H;
                float* other = m.half_other.p + std::size_t{o0} * H;
                // world 2: chunk ch's half sums cross in pieces of C rows (messages <= 21 MB) on the communication stream,
                // issued while chunk ch + 1's half runs on the main stream; then y = (shared + low) + high of chunk ch
                const auto exchange_chunk = [&](std::uint32_t ch) {
                    const std::uint32_t r0 = ch * MC, n = std::min(MC, no - r0);
                    hipStream_t cs = m.comm_stream;
                    check(hipStreamWaitEvent(cs, m.half_ready[ch % 2U], 0), "half ready");
                    for (std::uint32_t p0 = 0; p0 < n; p0 += C) {
                        const std::uint32_t pn = std::min(C, n - p0);
                        const std::uint32_t next_pn = p0 + pn < n ? std::min(C, n - (p0 + pn)) : 0U;
                        const std::size_t at = std::size_t{r0 + p0} * H;
                        xport::ds41_exchange_half_sum_hinted(prefill_wire, cs, own + at, other + at,
                            std::size_t{pn} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, (r0 + p0) / std::min(C, MC)},
                            std::size_t{next_pn} * H * 4U, [] {});
                    }
                    check(hipEventRecord(m.half_received, cs), "half received");
                    check(hipStreamWaitEvent(st, m.half_received, 0), "half join");
                    const float* low = (m.options.rank == 0U ? own : other) + std::size_t{r0} * H;
                    const float* high = (m.options.rank == 0U ? other : own) + std::size_t{r0} * H;
                    if (!hc_fuse)  // hc_fuse: sum_rows after the last chunk (the same terms, row for row)
                        ds41::enqueue_canonical_sum(in.shared + std::size_t{r0} * H, low, high, std::size_t{n} * H, y + std::size_t{r0} * H, st);
                };
                if (split) {
                    // the MoE input of the peer's output rows; this rank's half of the peer's rows first, sent while this
                    // rank's own rows run; the peer's half of this rank's rows comes back; y = (shared + low) + high
                    const bool k2_split = m.k2.replaces(layer);
                    const std::uint32_t np = Tp - local_of(peer, R0.o0), p0 = compact_input || k2_split ? 0U : Tp - np;
                    const bool joint = !k2_split && want_joint && (!w.external_slots ||
                        (m.external_moe_only && np + no <= TMC && np + no <= m.routed_rot_lut.capacity()));
                    // K2 streams both views in bounded passes even when the full layer exceeds MC.
                    const bool half_compressed = half_bf16 || half_i8;
                    const auto half_wire_bytes = [&](std::size_t elems) -> std::size_t {
                        if (half_i8) return xport::exchange_payload_bytes(xport::ExchangeFormat::i8b64, 1U, elems);
                        if (half_bf16) return elems * sizeof(std::uint16_t);
                        return elems * sizeof(float);
                    };
                    const auto pack_half_wire = [&](void* dst, const float* src, std::size_t elems, hipStream_t s_pack) {
                        if (half_i8) {
                            check(xport::hip::enqueue_pack(xport::ExchangeFormat::i8b64, s_pack,
                                xport::hip::PackArgs{dst, src, elems, m.half_wire_invalid.p, {}}), "pack half sum i8b64");
                        } else {
                            check(xport::hip::convert_bf16_wire<true>(dst, src, elems, s_pack), "pack half sum");
                        }
                    };
                    const auto widen_half_wire = [&](float* dst, const void* src, std::size_t elems, hipStream_t s_widen) {
                        if (half_i8) {
                            check(xport::hip::enqueue_widen<xport::ExchangeFormat::i8b64>(s_widen, src, dst, elems), "widen half sum i8b64");
                        } else if (half_bf16) {
                            check(xport::hip::convert_bf16_wire<false>(dst, src, elems, s_widen), "widen half sum");
                        }
                    };
                    const auto lead = ds41::joint_lead_rows(paired_lead && (joint || k2_split) && w.external_slots, np, no,
                                                            half_compressed, flexible_lead, full_peer_lead);
                    if (w.external_slots && !k2_split) {
                        in.codes = routed_codes;
                        in.deltas = routed_steps;
                    }
                    if (moe_input_rows > 0U) {  // staged at the router: already on the wire
                        // Local routed codes and scales must also be ready on st.
                        if (staged_on_comm) {
                            if (!deferred_shared && outgoing.piece) project_slice();
                            join_gather();
                        }
                        const auto* recv = static_cast<const std::uint32_t*>(moe_input_exchange->finish(st));
                        if (np) {
                            hipLaunchKernelGGL(unpack_rows_kernel, dim3(np), dim3(256), 0, st, moe_input_pack, recv);
                            check(hipGetLastError(), "unpack rows");
                        }
                        moe_input_exchange->release(st);
                        moe_input_exchange.reset();
                        moe_input_rows = 0;
                    } else if (w.external_slots) {
                        join_gather();
                    } else {
                        exchange_fields({Field{m.xcodes.p + std::size_t{o0} * H, m.peer_xcodes.p + std::size_t{p0} * H, H},
                                         Field{m.xdeltas.p + std::size_t{o0} * H / 32U, m.peer_xdeltas.p + std::size_t{p0} * H / 32U, H / 32U * 4U},
                                         Field{route_ids, m.peer_ids.p + std::size_t{p0} * K, K * 4U},
                                         Field{route_weights, m.peer_route_w.p + std::size_t{p0} * K, K * 4U}},
                                        no, np, layer);
                        join_gather();
                    }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    if (native_union && (no || np)) {
                        // Peer routes are valid only after the gather. Rebuild
                        // chronological order for the recency score.
                        const auto local_ids = no ? download(route_ids,std::size_t{no}*K,st) : std::vector<unsigned>{};
                        const auto remote_ids = np ? download(m.peer_ids.p+std::size_t{p0}*K,std::size_t{np}*K,st) : std::vector<unsigned>{};
                        std::vector<unsigned> ids;
                        ids.reserve(local_ids.size()+remote_ids.size());
                        for (const auto& win : wins) {
                            const auto& source = win.owner == me ? local_ids : remote_ids;
                            const auto first = win.owner == me ? o0 : p0;
                            const auto start = std::max(win.lrow0,first);
                            if (start >= win.lrow0+win.rows) continue;
                            const auto at = std::size_t{start-first}*K;
                            const auto count = std::size_t{win.lrow0+win.rows-start}*K;
                            ids.insert(ids.end(),source.data()+at,source.data()+at+count);
                        }
                        m.options.native->hold_union(layer,ids,K,m.options.layer_span.dense_coverage,
                                                     m.options.layer_span.warm_per_layer,predictions);
                    }
#endif
                    ds41::PrefillMoeInputs pin;
                    if (k2_split) pin.source_rows = m.streams[1 - m.cur].p;
                    pin.rows = np;
                    pin.ids = m.peer_ids.p + std::size_t{p0} * K;
                    pin.weights = m.peer_route_w.p + std::size_t{p0} * K;
                    pin.codes = m.peer_xcodes.p + std::size_t{p0} * H;
                    pin.deltas = m.peer_xdeltas.p + std::size_t{p0} * H / (w.external_slots ? 64U : 32U);
                    // both ranks send max(np, no) rows (the same message size); staged: in one message
                    const std::uint32_t nmax = std::max(np, no);
                    const std::size_t half_bytes = std::size_t{nmax} * H * 4U;
                    const dist::Tag half_tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U};
                    if (lead) {
                        // Each post precedes independent work on st. Finish before reusing the wire.
                        // Pack into the idle receive slice. Its FP32 source is then dead and
                        // becomes the receive buffer. Finish releases the send before widening.
                        const auto exchange_slice = [&](std::size_t offset, std::size_t count, dist::Tag tag,
                                                        std::size_t next_bytes, auto overlap) {
                            auto* src = m.half_other.p + offset;
                            auto* dst = m.half_recv.p + offset;
                            if (!half_compressed) {
                                xport::ds41_exchange_half_sum_hinted(prefill_wire, st, src, dst,
                                    count * sizeof(float), tag, next_bytes, overlap);
                                return;
                            }
                            pack_half_wire(dst, src, count, st);
                            xport::ds41_exchange_half_sum_hinted(prefill_wire, st, dst, src,
                                half_wire_bytes(count), tag, next_bytes, overlap);
                        };
                        const auto widen_slice = [&](std::size_t offset, std::size_t count) {
                            widen_half_wire(m.half_recv.p + offset, m.half_other.p + offset, count, st);
                        };
                        const std::size_t at = std::size_t{lead} * H;
                        const auto tail = std::size_t{nmax} * H - at;
                        const std::size_t tail_hint = tail ? half_wire_bytes(tail) : 0U;
                        const auto half_range = [&](const ds41::PrefillMoeInputs& input, std::uint32_t first,
                                                    std::uint32_t end, float* out) {
                            for (auto r = first; r < end; r += TMC)
                                half_piece(view(input, r, end - r), 0U, out + std::size_t{r} * H);
                        };
                        half_range(pin, 0U, lead, m.half_other.p);
                        exchange_slice(0U, at, half_tag, tail_hint, [&] {
                            if (k2_split) {
                                half_range(pin, lead, np, m.half_other.p);
                                half_range(in, 0U, no, m.half_own.p);
                                return;
                            }
                            if (lead == np) {
                                half_piece(in, 0U, m.half_own.p);
                                return;
                            }
                            moe.enqueue_half_joint(view(pin, lead), in, moe_half, m.half_other.p + at,
                                                   m.half_own.p, st, nullptr, &slot_pass, nullptr);
                        });
                        // Window ownership can differ by a partial window. Send equal lengths
                        // from the local-sized half buffers without converting stale rows.
                        if (np < nmax)
                            check(hipMemsetAsync(m.half_other.p + std::size_t{np} * H, 0,
                                                 std::size_t{nmax - np} * H * sizeof(float), st), "pad half sum");
                        if (!tail) widen_slice(0U, at);
                        else exchange_slice(at, tail,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 1U}, 0U, [&] {
                                // The lead has finished. Widen it while the tail is in flight.
                                widen_slice(0U, at);
                                if (deferred_shared) {
                                    deferred_shared();
                                    deferred_shared = {};
                                }
                            });
                        if (no > lead) widen_slice(at, std::size_t{no} * H - at);
                        sum_rows(me == 0U ? m.half_own.p : m.half_recv.p, me == 0U ? m.half_recv.p : m.half_own.p);
                        finish_moe(false);
                        return;
                    }
                    // A task parks only at a boundary its grant runs out at, and the scheduler may then run other exchanges
                    // (which also write the send buffer the peer half sums would build up in): staged only if every MoE unit
                    // of this layer runs now (same unit and grant on both ranks), and if this size takes the host path
                    // (the same route table on both ranks); otherwise the copy path through half_other / half_recv.
                    float* peer_half = m.staged_half && nmax > 0U &&
                                               (m.task == nullptr || joint ||
                                                m.task->runs_through(PrefillUnitLevel::finest, pieces(np) + pieces(no) + 1U))
                                           ? static_cast<float*>(prefill_wire.send_staging(half_bytes))
                                           : nullptr;
                    const bool staged = peer_half != nullptr;
                    // held past this step when the ffn hc_post reads the sum in place (settle_sum releases it there)
                    auto& prefill_half_exchange = half_sum_lease;
                    if (!staged) peer_half = m.half_other.p;
                    xport::HalfSumProgress progress;
                    const auto transfer = [&](auto work) {
                        const auto row = progress.next_row;
                        const auto count = std::min(C, nmax - row);
                        const auto next_count = row + count < nmax ? std::min(C, nmax - (row + count)) : 0U;
                        const std::size_t next_bytes = next_count
                            ? (half_i8 ? half_wire_bytes(std::size_t{next_count} * H) : std::size_t{next_count} * H * sizeof(float))
                            : 0U;
                        const auto offset = std::size_t{row} * H;
                        const auto elems = std::size_t{count} * H;
                        const auto tag = dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, row / C};
                        if (half_i8) {
                            auto* src = m.half_other.p + offset;
                            auto* dst = m.half_recv.p + offset;
                            const auto live = row < np ? std::min(count, np - row) : 0U;
                            if (live < count)
                                check(hipMemsetAsync(src + std::size_t{live} * H, 0,
                                                     std::size_t{count - live} * H * sizeof(float), m.comm_stream), "pad half sum");
                            pack_half_wire(dst, src, elems, m.comm_stream);
                            xport::ds41_exchange_half_sum_hinted(prefill_wire, m.comm_stream,
                                dst, src, half_wire_bytes(elems), tag, next_bytes, work);
                            widen_half_wire(dst, src, elems, m.comm_stream);
                        } else {
                            xport::ds41_exchange_half_sum_hinted(prefill_wire, m.comm_stream,
                                m.half_other.p + offset, m.half_recv.p + offset, elems * sizeof(float), tag, next_bytes, work);
                        }
                        progress.next_row += count;
                    };
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    if (partitioned) {
                        cut(PrefillUnitLevel::finest, s.layer, "moe.joint");
                        transient_pass(pin, peer_half, in, m.half_own.p);
                        check(hipEventRecord(m.half_ready[0], st), "peer half ready");
                        if (staged) prefill_half_exchange.emplace(prefill_wire, st, peer_half, half_bytes, half_tag);
                    } else
#endif
                    if (joint) {  // one expert pass over [peer rows; own rows], the peer rows' half sums first
                        cut(PrefillUnitLevel::finest, s.layer, "moe.joint");
                        const std::function<void()> post_peer = [&] {
                            prefill_half_exchange.emplace(prefill_wire, st, peer_half, half_bytes, half_tag);
                        };
                        moe.enqueue_half_joint(pin, in, moe_half, peer_half, m.half_own.p, st, m.half_ready[0],
                                               external ? &slot_pass : nullptr, staged ? &post_peer : nullptr);
                    } else {  // task units: one per chunk pass (chunks(np) + chunks(no): the same count on both ranks)
                        for (std::uint32_t ch = 0; ch < pieces(np); ++ch) {
                            cut(PrefillUnitLevel::finest, s.layer, "moe.peer");
                            half_piece(pin, ch, peer_half);
                        }
                        check(hipEventRecord(m.half_ready[0], st), "peer half ready");
                        // staged: on the wire as soon as the peer rows are done, while the own rows below run
                        if (staged) prefill_half_exchange.emplace(prefill_wire, st, peer_half, half_bytes, half_tag);
                        for (std::uint32_t ch = 0; ch < pieces(no); ++ch) {
                            cut(PrefillUnitLevel::finest, s.layer, "moe.own");
                            const auto compute = [&] { half_piece(in, ch, m.half_own.p); };
                            if (resume_usb4 && !staged && progress.can_post(pieces(no) - ch, pieces(np), nmax)) {
                                // The task drains both streams before parking. RX stays in its
                                // private arena until the sum, never in the shared wire slot.
                                if (!progress.next_row)
                                    check(hipStreamWaitEvent(m.comm_stream, m.half_ready[0], 0), "peer half ready");
                                transfer(compute);
                            } else compute();
                        }
                    }
                    if (deferred_shared) {
                        deferred_shared();
                        deferred_shared = {};
                    }
                    // task: the half sums' exchange and the canonical sum as their own unit (two-pass form: the joint
                    // pass is one unit already); the same place on both ranks
                    if (!joint) cut(PrefillUnitLevel::finest, s.layer, "moe.sum");
                    if (staged) {
                        const auto* recv = static_cast<const float*>(prefill_half_exchange->finish(st));
                        const float* low = me == 0U ? m.half_own.p : recv;
                        const float* high = me == 0U ? recv : m.half_own.p;
                        sum_rows(low, high);
                        if (pending_sum.layer < 0) {  // stored (or no rows): the lease goes back now
                            prefill_half_exchange->release(st);
                            prefill_half_exchange.reset();
                        }
                        finish_moe(m.options.stream_experts);
                        return;
                    }
                    hipStream_t cs = m.comm_stream;
                    if (!progress.next_row) check(hipStreamWaitEvent(cs, m.half_ready[0], 0), "peer half ready");
                    while (progress.next_row < nmax) transfer([] {});
                    check(hipEventRecord(m.half_received, cs), "half received");
                    check(hipStreamWaitEvent(st, m.half_received, 0), "half join");
                    const float* low = me == 0U ? m.half_own.p : m.half_recv.p;
                    const float* high = me == 0U ? m.half_recv.p : m.half_own.p;
                    sum_rows(low, high);
                    // a per-layer scratch is freed here; with streamed experts the slot is overwritten next
                    finish_moe(m.options.stream_experts);
                    return;
                }
                if (!m.distributed()) {  // world 1: the combine chunk by chunk (task: pieces of TMC rows)
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    if (partitioned) {
                        cut(PrefillUnitLevel::finest, s.layer, "moe.chunk");
                        transient_pass(in, y, {}, nullptr);
                        return;
                    }
#endif
                    for (std::uint32_t ch = 0; ch < pieces(no); ++ch) {
                        cut(PrefillUnitLevel::finest, s.layer, "moe.chunk");
                        if (external) {
                            const auto piece = view(in, ch * TMC);
                            slot_pass(piece, st);
                            moe.enqueue_combine_slots(piece, y + std::size_t{ch} * TMC * H, st);
                        } else if (TMC == MC) moe.enqueue_combine(in, ch, y, st);
                        else moe.enqueue_combine(view(in, ch * TMC), 0U, y + std::size_t{ch} * TMC * H, st);
                    }
                    finish_moe(m.options.stream_experts);
                    return;
                }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                if (partitioned) transient_pass(in, own, {}, nullptr);
#endif
                const std::uint32_t chunks = moe.chunks(no);
                for (std::uint32_t ch = 0; ch < chunks; ++ch) {
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    if (!partitioned) {
#endif
                    if (external) {  // chunk ch of MC rows (enqueue_half's chunk), the half sum of the W4A4 slots
                        const auto piece = view(in, ch * MC, MC);
                        slot_pass(piece, st);
                        moe.half_from_slots(piece, moe_half, own + std::size_t{ch} * MC * H, st);
                    } else moe.enqueue_half(in, ch, moe_half, own, st);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                    }
#endif
                    check(hipEventRecord(m.half_ready[ch % 2U], st), "half ready");
                    if (ch > 0U) exchange_chunk(ch - 1U);
                }
                if (m.distributed() && chunks > 0U) exchange_chunk(chunks - 1U);
                if (hc_fuse && m.distributed() && chunks > 0U)  // every chunk joined on st: the whole rows' terms
                    sum_rows(m.options.rank == 0U ? own : other, m.options.rank == 0U ? other : own);
                // a per-layer scratch is freed here; with streamed experts the slot is overwritten next
                finish_moe(m.options.stream_experts);
            });
            break;
        }
        case Op::head: {
            // Borrow the rank's HybridDevice window, using prefill's private one-row pack scratch.
            // STRIX_DS41_TRELLIS_PREFILL: the batch forward's vocabulary slices (this rank's head slice; no Q8_0 head)
            const auto* trellis_head = m.options.trellis != nullptr && !m.options.trellis->head.empty() ? &m.options.trellis->head : nullptr;
            const bool bound_head = m.options.hybrid_head != nullptr || trellis_head != nullptr;
            const auto hybrid_head = [&](const float* input, unsigned rows, float* output) {
                const auto* matrix = m.options.hybrid_head;
                if (!matrix && trellis_head != nullptr) {
                    for (const auto& [sl, site] : *trellis_head) {
                        if (sl.first < m.head_slice.first || sl.first + sl.count > m.head_slice.first + m.head_slice.count)
                            throw std::logic_error("ds41 prefill: trellis head partition mismatch");
                        ds41::enqueue_trellis_linear_staged(*site, input, output + (sl.first - m.head_slice.first), rows, H, m.head_slice.count,
                                                            false, st);
                    }
                    return true;
                }
                if (!matrix) return false;
                if (matrix->columns != H || matrix->rows != m.head_slice.count)
                    throw std::logic_error("ds41 prefill: hybrid head partition mismatch");
                check(hip_rot_lut::project_integer_group(input, rows, H, reinterpret_cast<std::uint32_t*>(m.hcodes.p),
                    m.hdeltas.p, 1U, 1U, [&](std::size_t) { return hip_rot_lut::IntegerTarget{matrix, output}; }, st),
                    "hybrid prefill head");
                return true;
            };
            if (grp != nullptr) {
                // group pass: each member's last row (on the rank owning it) collapsed and normed as in its solo run; the
                // world-2 exchange of the rows is ONE message for every member; the head product and the argmax run once
                // over the N rows (every row's arithmetic is the one-row kernel's: the lanes sum the groups in the same order)
                const std::uint32_t N = nseg;
                for (std::uint32_t sg = 0; sg < N; ++sg) {
                    const auto& lw = wins[seg_last_win[sg]];
                    if (lw.owner != me) continue;
                    const std::size_t last_row = std::size_t{lw.lrow0} + lw.rows - 1U;
                    float* hrow = m.gh.p + std::size_t{sg} * H;
                    ds41::enqueue_hc_collapse(stream_now() + last_row * stream_row, m.identity_pre ? nullptr : m.mix_ffn.p + last_row, 1, H, hrow, st);
                    ds41::enqueue_rms_norm(hrow, m.devf("output_norm.weight"), 1, H, H, 1e-20F, hrow, st);
                }
                if (split) {
                    prefill_wire.exchange(st, m.gh.p, m.gh_peer.p, std::size_t{N} * H * 4U,
                                          dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 3U, T - 1U});
                    for (std::uint32_t sg = 0; sg < N; ++sg)
                        if (wins[seg_last_win[sg]].owner != me)
                            check(hipMemcpyAsync(m.gh.p + std::size_t{sg} * H, m.gh_peer.p + std::size_t{sg} * H, std::size_t{H} * 4U,
                                                 hipMemcpyDeviceToDevice, st), "head row");
                }
                ds41::enqueue_quantize_a8(m.gh.p, H, N, m.gcodes.p, m.gdeltas.p, m.gsums.p, st);
                const std::uint32_t HC = m.head_slice.count;
                const bool projected = hybrid_head(m.gh.p, N, m.gl_own.p);
                for (std::uint32_t r0 = 0; !projected && r0 < N; r0 += 8U) {
                    const std::uint32_t nr = std::min(8U, N - r0);
                    ds41::Q8A8View hv;
                    hv.weight = m.dev("output.weight");
                    hv.width = H;
                    hv.count = HC;
                    hv.per_group = HC;
                    hv.codes = m.gcodes.p + std::size_t{r0} * H;
                    hv.deltas = m.gdeltas.p + std::size_t{r0} * H / 32U;
                    hv.rows = nr;
                    hv.x_stride = H;
                    hv.out_stride = HC;
                    hv.out = m.gl_own.p + std::size_t{r0} * HC;
                    ds41::enqueue_q8_0_a8(hv, st);
                }
                if (m.distributed() && m.options.gather_logits) {
                    const auto other = ds41::vocab_slice(c.vocab_size, 2U, 1U - m.options.rank);
                    prefill_wire.exchange(st, m.gl_own.p, m.gl_other.p, std::size_t{N} * other.count * 4U,
                                          dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 1U, T - 1U});
                }
                break;
            }
            if(m.options.quality_head_rows>1 && !m.options.cone) {
                unsigned nr=std::min(m.options.quality_head_rows,Tn),first=Tn-nr;
                ds41::enqueue_hc_collapse(stream_now()+std::size_t(first)*stream_row,m.identity_pre?nullptr:m.mix_ffn.p+first,nr,H,m.quality_h.p,st);
                ds41::enqueue_rms_norm(m.quality_h.p,m.devf("output_norm.weight"),nr,H,H,1e-20F,m.quality_h.p,st);
                ds41::enqueue_quantize_a8(m.quality_h.p,H,nr,m.quality_codes.p,m.quality_deltas.p,m.quality_sums.p,st);
                ds41::Q8A8DensePrefillView q;
                q.weight=bound_head ? nullptr : m.dev("output.weight");q.width=H;q.count=m.head_slice.count;q.codes=m.quality_codes.p;q.deltas=m.quality_deltas.p;
                q.rows=nr;q.x_stride=H;q.out_stride=q.count;q.out=m.quality_logits.p;
                if (!hybrid_head(m.quality_h.p, nr, q.out)) ds41::enqueue_q8_0_a8_dense_prefill(q,st);
                auto own=download(q.out,std::size_t(nr)*q.count,st);
                result.teacher_logits.assign(std::size_t(nr)*c.vocab_size,0);
                std::vector<float> other;
                auto sl=ds41::vocab_slice(c.vocab_size,2U,1U-m.options.rank);
                if(m.distributed()) {
                    prefill_wire.exchange(st,q.out,m.quality_logits.p+std::size_t(nr)*q.count,std::size_t(nr)*q.count*4U,
                        dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control),4U,T-1U});
                    other=download(m.quality_logits.p+std::size_t(nr)*q.count,std::size_t(nr)*sl.count,st);
                }
                for(unsigned r=0;r<nr;++r) {
                    std::copy_n(own.data()+std::size_t(r)*q.count,q.count,result.teacher_logits.data()+std::size_t(r)*c.vocab_size+m.head_slice.first);
                    if(m.distributed())std::copy_n(other.data()+std::size_t(r)*sl.count,sl.count,result.teacher_logits.data()+std::size_t(r)*c.vocab_size+sl.first);
                }
            }

            const std::size_t last = Tn - 1U;  // the last row, local on its owner
            if (last_local) {
                ds41::enqueue_hc_collapse(stream_now() + last * stream_row, m.identity_pre ? nullptr : m.mix_ffn.p + last, 1, H, m.h.p, st);
                ds41::enqueue_rms_norm(m.h.p, m.devf("output_norm.weight"), 1, H, H, 1e-20F, m.h.p, st);
            }
            if (split)
                prefill_wire.exchange(st, last_local ? m.h.p : m.h_peer.p, last_local ? m.h_peer.p : m.h.p, std::size_t{H} * 4U,
                                                 dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 3U, T - 1U});
            ds41::enqueue_quantize_a8(m.h.p, H, 1, m.hcodes.p, m.hdeltas.p, m.hsums.p, st);
            ds41::Q8A8View v;
            v.weight = bound_head ? nullptr : m.dev("output.weight");
            v.width = H;
            v.count = m.head_slice.count;
            v.per_group = m.head_slice.count;
            v.codes = m.hcodes.p;
            v.deltas = m.hdeltas.p;
            v.rows = 1;
            v.x_stride = H;
            v.out_stride = m.head_slice.count;
            check(hipMemsetAsync(m.logits.p, 0, std::size_t{c.vocab_size} * 4U, st), "logits");
            v.out = m.logits.p + m.head_slice.first;
            if (!hybrid_head(m.h.p, 1U, v.out)) ds41::enqueue_q8_0_a8(v, st);
            if (m.distributed() && m.options.gather_logits) {
                const auto other = ds41::vocab_slice(c.vocab_size, 2U, 1U - m.options.rank);
                prefill_wire.exchange(st, m.logits.p + m.head_slice.first, m.logits.p + other.first, std::size_t{other.count} * 4U,
                                                 dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 1U, T - 1U});
            }
            break;
        }
        case Op::argmax: {
            if (grp != nullptr) {
                const std::uint32_t N = nseg, HC = m.head_slice.count;
                if (m.distributed()) {
                    const auto& sl = m.head_slice;
                    ds41::enqueue_argmax(m.gl_own.p, N, sl.count, HC, sl.first, m.gpartial.p, m.gcand_own.p, st);
                    prefill_wire.exchange(st, m.gcand_own.p, m.gcand_other.p, std::size_t{N} * sizeof(ds41::ArgmaxCandidate),
                                          dist::Tag{static_cast<std::uint32_t>(dist::TagKind::argmax), 0U, T - 1U});
                    const auto* first = m.options.rank == 0U ? m.gcand_own.p : m.gcand_other.p;
                    const auto* second = m.options.rank == 0U ? m.gcand_other.p : m.gcand_own.p;
                    ds41::enqueue_combine_argmax(first, second, N, m.gbest.p, st);
                } else {
                    const auto r0 = ds41::vocab_slice(c.vocab_size, 2U, 0U), r1 = ds41::vocab_slice(c.vocab_size, 2U, 1U);
                    ds41::enqueue_argmax(m.gl_own.p + r0.first, N, r0.count, HC, r0.first, m.gpartial.p, m.gcand0.p, st);
                    ds41::enqueue_argmax(m.gl_own.p + r1.first, N, r1.count, HC, r1.first, m.gpartial.p, m.gcand1.p, st);
                    ds41::enqueue_combine_argmax(m.gcand0.p, m.gcand1.p, N, m.gbest.p, st);
                }
                const auto best = download(m.gbest.p, N, st);
                const auto own_logits = download(m.gl_own.p, std::size_t{N} * HC, st);
                std::vector<float> other_logits;
                const auto other_slice = ds41::vocab_slice(c.vocab_size, 2U, 1U - m.options.rank);
                const bool gathered_logits = m.distributed() && m.options.gather_logits;
                if (gathered_logits) other_logits = download(m.gl_other.p, std::size_t{N} * other_slice.count, st);
                m.group_results.assign(N, PrefillResult{});
                for (std::uint32_t sg = 0; sg < N; ++sg) {
                    if (best[sg].finite == 0U) throw std::runtime_error("deepseek41 prefill: non-finite logits");
                    auto& gr = m.group_results[sg];
                    gr.next_token = best[sg].index;
                    gr.logits.assign(c.vocab_size, 0.0F);  // as a solo run: world 2 without gather_logits keeps this rank's slice only
                    std::copy_n(own_logits.data() + std::size_t{sg} * HC, HC, gr.logits.data() + m.head_slice.first);
                    if (gathered_logits)
                        std::copy_n(other_logits.data() + std::size_t{sg} * other_slice.count, other_slice.count, gr.logits.data() + other_slice.first);
                    gr.head_seconds = seconds_since(t_head);
                    gr.last_row_local = wins[seg_last_win[sg]].owner == me;
                }
                break;
            }
            if (m.distributed()) {
                const auto& sl = m.head_slice;
                ds41::enqueue_argmax(m.logits.p + sl.first, 1, sl.count, sl.count, sl.first, m.partial.p, m.cand_own.p, st);
                prefill_wire.exchange(st, m.cand_own.p, m.cand_other.p, sizeof(ds41::ArgmaxCandidate),
                                                 dist::Tag{static_cast<std::uint32_t>(dist::TagKind::argmax), 0U, T - 1U});
                const auto* first = m.options.rank == 0U ? m.cand_own.p : m.cand_other.p;
                const auto* second = m.options.rank == 0U ? m.cand_other.p : m.cand_own.p;
                ds41::enqueue_combine_argmax(first, second, 1, m.best.p, st);
            } else {
                const auto r0 = ds41::vocab_slice(c.vocab_size, 2U, 0U), r1 = ds41::vocab_slice(c.vocab_size, 2U, 1U);
                ds41::enqueue_argmax(m.logits.p + r0.first, 1, r0.count, r0.count, r0.first, m.partial.p, m.cand0.p, st);
                ds41::enqueue_argmax(m.logits.p + r1.first, 1, r1.count, r1.count, r1.first, m.partial.p, m.cand1.p, st);
                ds41::enqueue_combine_argmax(m.cand0.p, m.cand1.p, 1, m.best.p, st);
            }
            const auto best = download(m.best.p, 1, st)[0];
            if (best.finite == 0U) throw std::runtime_error("deepseek41 prefill: non-finite logits");
            result.next_token = best.index;
            result.logits = download(m.logits.p, c.vocab_size, st);
            result.head_seconds = seconds_since(t_head);
            break;
        }
        }
    }
    settle_sum(true);  // a plan ending at a MoE step (no hc_post after it): y as the old form left it
    join_engram(0xFFFFFFFFU);
    if (seed_n != 0U && !defer) {
        for (std::uint32_t j = 0; j < 3U; ++j)
            if (!seed_started[j]) assemble_seed(j, false);
        if (seed_early) join_gather(); // all three async receive/reorder consumers complete before handoff
    }
    if (gseed_rows != 0U)
        for (std::uint32_t j = 0; j < 3U; ++j) assemble_group_seed(j);
    prefill_wire.drain(); // validates every receipt before run state is published
    lease_scope.drained();  // the communicator owns the transport again; a persistent Channel stays resident, idle
    check(hipStreamSynchronize(st), "prefill");
    if (half_i8 && m.half_wire_invalid.p) {
        const auto bad = download(m.half_wire_invalid.p, 1U, st)[0];
        if (bad != 0U) {
            m.broken = true;
            throw std::runtime_error("deepseek41 prefill: non-finite value in i8b64 half_sum wire (" +
                                     std::to_string(bad) + " lanes)");
        }
    }
    // The W4A4 status of every layer of this run, read once, before any run state is published: a failed plan leaves
    // the sequence unpublished and abandoned (run() first; the wire is already drained, so the peer is not left waiting).
    if (m.w4a4_routed) {
        w4a4::Routed::Timing timing;
        try {
            timing = m.w4a4_routed->settle(st);
        } catch (...) {
            m.broken = true;
            throw;
        }
        if (w4a4_run == nullptr) {  // one line per run: the encode cost E, the layers on each route and the pass window MC
            const auto on = static_cast<unsigned>(std::count_if(w4a4_layer.begin(), w4a4_layer.end(),
                                                                [](std::uint8_t r) { return r != ds41::w4a4_cache::kRouteA8; }));
            result.w4a4_layers = on;
            result.w4a4_mask = ds41::w4a4_cache::layer_bits(w4a4_layer);
            const auto down_a8 = ds41::w4a4_cache::down_a8_bits(w4a4_layer);
            result.w4a4_down_mask = down_a8;
            const auto a8 = ::strix::fast_profile::layer_ranges(m.options.layers, [&](unsigned l) { return !w4a4_layer[l]; });
            // cached_layers: this run's layers with resident codes; cache_hits: those that needed no encode this run
            std::fprintf(stderr, "ds41 w4a4 summary: layers_w4a4=%u layers_a8=%u encodes=%u encode_ms=%.1f steps_ms=%.1f min_rows=%u mc=%u rows=%u "
                                 "cached_layers=%u cache_hits=%u a8_layers=%s w4a4_mask=%llx down_a8_mask=%llx weight=%s\n",
                         on, m.options.layers - on, timing.encodes, timing.encode_ms, timing.steps_ms, w4a4_min, timing.capacity, T,
                         m.w4a4_routed->cached_layers(w4a4_layer), timing.cache_hits, a8.c_str(),
                         static_cast<unsigned long long>(result.w4a4_mask), static_cast<unsigned long long>(down_a8),
                         w4a4::weight_rule_name());
        }
    }
    m.seed_rows = defer ? 0U : seed_n;
    m.seed_first = P0 + seed_begin;
    if (m.options.stream_experts) {
        join_prefetch();
        start_prefetch(0U);  // the next run starts at layer 0 (slot 0 is free: layer 0 + 2k finished)
        result.expert_read_seconds = m.expert_read_seconds;
        result.expert_wait_seconds = m.expert_wait_seconds;
    }
    if (grp != nullptr) {
        // the members' states; the live solo sequence is discarded (the next single-sequence operation starts with run())
        m.group_used = nseg;
        m.group_seed_borrowed = m.options.draft_rows != 0U;
        for (std::uint32_t sg = 0; sg < nseg; ++sg) {
            auto& sq = m.group[sg];
            sq.rows_done = seg_rows[sg];
            sq.local_rows_done = seg_lrows[sg][me];
            sq.last_row_local = wins[seg_last_win[sg]].owner == me;
            sq.seed_rows = gs_n[sg];
            sq.seed_first = seg_rows[sg] - gs_n[sg];
        }
        m.rows_done = 0;
        m.local_rows_done = 0;
        m.last_row_local = true;
        m.state_incomplete = false;
        m.seed_rows = 0;
        m.solo_discarded = true;
    } else {
        m.rows_done = P0 + T;
        m.local_rows_done = Tn;
        m.last_row_local = last_local;
        m.state_incomplete = defer;
        m.group_used = 0;
        m.solo_discarded = false;
    }
#ifdef STRIX_HAS_DS41_PREFILL_FP16_LT
    if (m.fast_used) {
        // FP16 output form: no value of this run may have left the FP16 range (checked after the timed run)
        m.fast_used = false;
        if (const unsigned bad = m.dense_fp16.take_nonfinite(m.stream); bad != 0U)
            throw std::runtime_error("FP16 output form: " + std::to_string(bad) + " non-finite projection outputs");
    }
#endif
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    // The main stream has joined the attention lanes and the last MoE
    // consumer. KV, residual streams and draft seeds live outside LayerTemps.
    if (native_span && !grp && !defer && !outgoing.done) {
        m.moe.reset();
        static_cast<LayerTemps&>(m) = LayerTemps{};
    }
#endif
    result.seconds = seconds_since(t_run);
    if (outgoing.done) m.engram_projection->pending = std::move(outgoing);
    return result;
}

std::vector<std::pair<std::string, std::uint64_t>> DevicePrefill::state_hashes() const {
    const auto& m = *impl_;
    if (m.state_incomplete) throw std::logic_error("deepseek41 prefill: the last run deferred its decoder (its continuation completes the state)");
    namespace attn = ds41::attn;
    std::vector<std::pair<std::string, std::uint64_t>> out;
    const std::uint32_t T = m.rows_done;
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& L = m.attn[l];
        const std::string at = "@" + std::to_string(l);
        const auto ring = download(L.ring.p, L.ring.n, m.stream);
        out.emplace_back("ring" + at, ring_window_hash(ring.data(), T));
        if (r.owns_kv) {
            const std::size_t entries = T / r.ratio;
            const auto kv = download(L.kv_cache.p, entries * attn::kKvEntryBytes, m.stream);
            const auto ix = download(L.idx_cache.p, entries * attn::kIdxEntryBytes, m.stream);
            out.emplace_back("kv" + at, fnv_bytes(kv.data(), kv.size()));
            out.emplace_back("idx_keys" + at, fnv_bytes(ix.data(), ix.size()));
            if (r.ratio == 2U) {
                const auto carry = download(L.carry[L.carry_cur].p, L.carry[L.carry_cur].n, m.stream);
                const auto valid = download(L.carry_valid[L.carry_cur].p, 1, m.stream);
                out.emplace_back("carry" + at, valid[0] != 0U ? fnv_bytes(carry.data(), carry.size() * 4U) : 0U);
            }
        }
        if (r.owns_index) {  // the last row's selection, on the rank that computed the row (row_split: 0 on the other)
            if (!m.last_row_local) {
                out.emplace_back("topk" + at, 0U);
            } else {
                const std::uint32_t last = m.local_rows_done - 1U;
                const auto count = download(L.idx_count.p + last, 1, m.stream)[0];
                const auto idx = download(L.idx.p + std::size_t{last} * attn::kTopK, count, m.stream);
                out.emplace_back("topk" + at, fnv_bytes(idx.data(), idx.size() * 4U, count));
            }
        }
    }
    return out;
}

void DevicePrefill::import_state(const AttentionState& s) {
    auto& m = *impl_;
    if (m.task != nullptr) throw std::logic_error("deepseek41 prefill: import while a task owns the instance");
    namespace attn = ds41::attn;
    const auto fail = [](const std::string& what) { throw std::invalid_argument("deepseek41 prefill: import_state: " + what); };
    if (s.layers.size() != m.options.layers) fail("layer count differs");
    if (s.tokens.size() != s.position || s.position == 0U) fail("token history length != position, or an empty state");
    if (s.position % m.options.window_rows != 0U || s.position >= m.options.max_positions) fail("position not a multiple of window_rows or no room left");
    if (s.prompt_route > static_cast<std::uint8_t>(prefill_plan::PromptRoutePin::tile)) fail("unknown prompt route pin");
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& L = m.attn[l];
        const auto& S = s.layers[l];
        if (S.owns_kv != r.owns_kv || S.owns_index != r.owns_index || (r.owns_kv && S.ratio != r.ratio)) fail("roles of layer " + std::to_string(l));
        if (S.ring.size() != L.ring.n) fail("ring size of layer " + std::to_string(l));
        if (r.owns_kv) {
            const std::size_t entries = s.position / r.ratio;
            if (S.kv.size() != entries * attn::kKvEntryBytes || S.idx_keys.size() != entries * attn::kIdxEntryBytes) fail("caches of layer " + std::to_string(l));
            if (r.ratio == 2U && S.carry_valid && S.carry.size() != L.carry[0].n) fail("carry of layer " + std::to_string(l));
        }
    }
    for (const auto t : s.tokens)  // kEngramDeadBit: a provided (image) row of the history
        if ((t & ~ds41::kEngramDeadBit) >= m.model.config.vocab_size) fail("token outside the vocabulary");
    m.cancel_broken = true;
    hipStream_t st = m.stream;
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        auto& L = m.attn[l];
        const auto& S = s.layers[l];
        check(hipMemcpyAsync(L.ring.p, S.ring.data(), L.ring.n, hipMemcpyHostToDevice, st), "import ring");
        if (r.owns_kv) {
            m.kv16_held.source_written(static_cast<std::int32_t>(l));
            L.kv_cache.zero(st);
            L.idx_cache.zero(st);
            check(hipMemcpyAsync(L.kv_cache.p, S.kv.data(), S.kv.size(), hipMemcpyHostToDevice, st), "import kv");
            check(hipMemcpyAsync(L.idx_cache.p, S.idx_keys.data(), S.idx_keys.size(), hipMemcpyHostToDevice, st), "import idx");
            for (int k = 0; k < 2; ++k) {
                L.carry[k].zero(st);
                L.carry_valid[k].zero(st);
            }
            L.carry_cur = 0;
            if (r.ratio == 2U && S.carry_valid) {
                check(hipMemcpyAsync(L.carry[0].p, S.carry.data(), S.carry.size() * 4U, hipMemcpyHostToDevice, st), "import carry");
                check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(L.carry_valid[0].p), 1, 1, st), "import carry");
            }
        }
    }
    if (m.engram_projection) m.engram_projection->pending = {};
    m.hasher->reset();
    for (const auto t : s.tokens) m.hasher->advance(t);
    m.rows_done = s.position;
    m.d1_piece_total = 0;
    m.local_rows_done = 0;
    m.last_row_local = false;
    check(hipStreamSynchronize(st), "import state");
    m.cancel_broken = false;
    m.state_incomplete = false;  // a complete state replaces a deferred run's (only after the import succeeded)
    m.defer_next = 0;
    m.solo_discarded = false;    // the single sequence is the imported one again
    m.prompt_seq.import(static_cast<prefill_plan::PromptRoutePin>(s.prompt_route));  // its continuation keeps the state's pin
}

// The attention state of one sequence: `layers` its per-layer state, T its rows, local_rows the rows this rank computed of
// them (row_split) and last_local_row whether the last one is this rank's (what export_state / export_state(segment) share)
static AttentionState export_sequence(const DevicePrefill::Impl& m, const std::vector<DevicePrefill::Impl::LayerState>& layers, std::uint32_t T,
                                      std::uint32_t local_rows, bool last_local_row) {
    namespace attn = ds41::attn;
    // the last row's index count is read at local_rows - 1: a rank holding the last row holds at least that row
    if (last_local_row && local_rows == 0U) throw std::logic_error("deepseek41 prefill: export of a state without local rows");
    AttentionState s;
    s.position = T;
    s.layers.resize(m.options.layers);
    if (m.overlap) {  // the same bytes with two stream synchronisations instead of several per layer
        const auto get = [&](auto& v, const auto* p, std::size_t n) {
            v.resize(n);
            if (n != 0U) check(hipMemcpyAsync(v.data(), p, n * sizeof(*p), hipMemcpyDeviceToHost, m.stream), "export");
        };
        std::vector<std::uint32_t> valid(m.options.layers, 0U), count(m.options.layers, 0U);
        const std::uint32_t last = local_rows - 1U;
        for (std::uint32_t l = 0; l < m.options.layers; ++l) {
            const auto& r = m.roles[l];
            const auto& L = layers[l];
            if (r.owns_kv && r.ratio == 2U)
                check(hipMemcpyAsync(&valid[l], L.carry_valid[L.carry_cur].p, 4, hipMemcpyDeviceToHost, m.stream), "export");
            if (r.owns_index && last_local_row) check(hipMemcpyAsync(&count[l], L.idx_count.p + last, 4, hipMemcpyDeviceToHost, m.stream), "export");
        }
        for (std::uint32_t l = 0; l < m.options.layers; ++l) {
            const auto& r = m.roles[l];
            const auto& L = layers[l];
            auto& S = s.layers[l];
            S.owns_kv = r.owns_kv;
            S.owns_index = r.owns_index;
            S.ratio = r.ratio;
            get(S.ring, L.ring.p, L.ring.n);
            if (r.owns_kv) {
                const std::size_t entries = T / r.ratio;
                get(S.kv, L.kv_cache.p, entries * attn::kKvEntryBytes);
                get(S.idx_keys, L.idx_cache.p, entries * attn::kIdxEntryBytes);
                if (r.ratio == 2U) get(S.carry, L.carry[L.carry_cur].p, L.carry[L.carry_cur].n);
            }
        }
        check(hipStreamSynchronize(m.stream), "export");  // the counts and the carries' flags are on the host now
        for (std::uint32_t l = 0; l < m.options.layers; ++l) {
            const auto& r = m.roles[l];
            const auto& L = layers[l];
            auto& S = s.layers[l];
            if (r.owns_kv && r.ratio == 2U) S.carry_valid = valid[l] != 0U;
            if (r.owns_index) {
                S.topk_known = last_local_row;
                if (last_local_row) get(S.topk, L.idx.p + std::size_t{last} * attn::kTopK, count[l]);
            }
        }
        check(hipStreamSynchronize(m.stream), "export");
        return s;
    }
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& L = layers[l];
        auto& S = s.layers[l];
        S.owns_kv = r.owns_kv;
        S.owns_index = r.owns_index;
        S.ratio = r.ratio;
        S.ring = download(L.ring.p, L.ring.n, m.stream);
        if (r.owns_kv) {
            const std::size_t entries = T / r.ratio;
            S.kv = download(L.kv_cache.p, entries * attn::kKvEntryBytes, m.stream);
            S.idx_keys = download(L.idx_cache.p, entries * attn::kIdxEntryBytes, m.stream);
            if (r.ratio == 2U) {
                S.carry = download(L.carry[L.carry_cur].p, L.carry[L.carry_cur].n, m.stream);
                S.carry_valid = download(L.carry_valid[L.carry_cur].p, 1, m.stream)[0] != 0U;
            }
        }
        if (r.owns_index) {
            S.topk_known = last_local_row;
            if (last_local_row) {
                const std::uint32_t last = local_rows - 1U;
                const auto count = download(L.idx_count.p + last, 1, m.stream)[0];
                S.topk = download(L.idx.p + std::size_t{last} * attn::kTopK, count, m.stream);
            }
        }
    }
    return s;
}

AttentionState DevicePrefill::export_state() const {
    const auto& m = *impl_;
    if (m.state_incomplete) throw std::logic_error("deepseek41 prefill: the last run deferred its decoder (its continuation completes the state)");
    // after run_group the single sequence was discarded (rows 0): its members export by segment
    if (m.solo_discarded) throw std::logic_error("deepseek41 prefill: the last pass was a group: export_state(segment)");
    auto s = export_sequence(m, m.attn, m.rows_done, m.local_rows_done, m.last_row_local);
    s.prompt_route = static_cast<std::uint8_t>(m.prompt_seq.pin());
    return s;
}

std::uint8_t DevicePrefill::prompt_route(std::uint64_t prompt_rows) const noexcept { return prompt_route_of(impl_->options, prompt_rows); }
void DevicePrefill::set_prompt_rows(std::uint64_t prompt_rows) { impl_->prompt_seq.declare(prompt_rows); }

AttentionState DevicePrefill::export_state(std::size_t segment) const {
    const auto& m = *impl_;
    if (segment >= m.group_used) throw std::out_of_range("deepseek41 prefill: no such member in the last group pass");
    const auto& sq = m.group[segment];
    auto s = export_sequence(m, sq.attn, sq.rows_done, sq.local_rows_done, sq.last_row_local);
    s.prompt_route = prompt_route_of(m.options, sq.rows_done);  // a member is a fresh whole prompt (its plan's pin)
    return s;
}

// ---- group pass ----
std::uint32_t DevicePrefill::route_class(std::uint32_t rows) const noexcept {
    const auto& m = *impl_;
    // Every row-count threshold of a fresh solo run of `rows` rows that can change its bits, evaluated on its own rows:
    //   bit 0: the row-split attention (world 2, rows >= split_min_rows; below: the tensor-parallel form)
    //   bit 1: the joint MoE pass of the row split (rows <= joint_max_rows, or STRIX_DS41_PREFILL_JOINT=1)
    //   bits 8..15: the dense route class: every projection site's route (batch / exact dense / FAST dense) and K split on
    //     each rank and layer, from the member's own rows, split and cone (Impl::dense_plan; it replaces PR #591's bit 2,
    //     which refused q_b / o_a dense rows, and covers the FAST dense form's 128-row threshold)
    //   kSoloRouteClass: rows outside 1..group_rows or more than 256 distinct plans (group_capacity rejects the bit)
    // Not encoded (bitwise equal whichever runs: "same bits"): f16 rows lanes / tiled / wide, the dense selector's tall /
    // CTA / wave forms (each output row is its own K chain), MoE sparse vs dense experts and the relaxed MoE's batch
    // packing (every entry is the declared product of its row), the hc site's tile, the Engram read pieces; attention
    // (exact, BF16, f16wmma, flash) runs per window on the member's own view, with no row-count switch.
    std::uint32_t k = 0;
    const bool split = m.distributed() && m.options.row_split && rows >= m.split_min_rows;
    if (split) k |= 1U;
    if (split && (m.moe_joint || rows <= m.joint_max_rows)) k |= 2U;
    k |= rows != 0U && rows < m.dense_class.size() ? m.dense_class[rows] : kSoloRouteClass;
    return k;
}

prefill_plan::DensePlan DevicePrefill::dense_plan(std::uint32_t rows) const { return impl_->dense_plan(rows); }

std::uint32_t DevicePrefill::group_members() const noexcept { return static_cast<std::uint32_t>(impl_->group.size()); }
std::uint32_t DevicePrefill::group_rows() const noexcept { return impl_->group.empty() ? 0U : impl_->options.group_rows; }

serve::PrefillGroupCapacity DevicePrefill::group_capacity() const noexcept {
    const auto& m = *impl_;
    const auto& o = m.options;
    serve::PrefillGroupCapacity cap;
    const char* declined = group_decline_reason(o);
    cap.members = declined == nullptr ? m.group.size() : 0U;
    cap.rows = std::min(o.chunk_rows, o.max_rows != 0U ? o.max_rows : o.max_positions);
    cap.member_rows = group_rows();
    if (cap.members >= 2U && cap.rows >= 2U) {
        cap.max_members_per_pass = cap.members;
        cap.max_rows_per_pass = cap.rows;
    }
    cap.window_rows = o.window_rows;
    if (m.cand_window_words != 0U) cap.windows = m.cand_slots;
    cap.local_rows = m.streams[0].n / (std::size_t{m.model.config.hc_mult} * m.model.config.hidden_size);
    cap.split_class_mask = 1U;
    cap.rejected_class_mask = kSoloRouteClass;  // the dense route class of every member is represented (bit 2 of #591 retired)
    cap.fast = o.fast_dense || o.fast_moe || o.fast_attention || o.bf16_attention || o.prompt_q8_f16;
    // the prompt tile's group identity is pending on a device: grouped only on an explicit request (serve::qualify_fast)
    cap.group_requires_request = o.prompt_q8_f16 && !ds41::kGroupPromptTileQualified;
    cap.reason = declined != nullptr ? declined :
                 cap.members < 2U ? "no-group-storage" : "eligible-routes-only; member-dense-dispatch-mismatch-solo";
    return cap;
}

DevicePrefill::DraftSeed DevicePrefill::draft_seed(std::size_t segment) const noexcept {
    const auto& m = *impl_;
    if (segment >= m.group_used) return DraftSeed{};
    const auto& sq = m.group[segment];
    return DraftSeed{{sq.seed[0].p, sq.seed[1].p, sq.seed[2].p}, sq.seed_rows, sq.seed_first, m.model.config.hc_mult * m.model.config.hidden_size};
}

std::uint64_t DevicePrefill::group_state_bytes(const PrefillOptions& o) {
    namespace attn = ds41::attn;
    if (o.group_members == 0U) return 0U;
    const auto roles = attn::released_plan();
    const std::uint64_t pg = o.group_rows;
    std::uint64_t per_member = 0;
    for (std::uint32_t l = 0; l < o.layers; ++l) {
        const auto& r = roles[l];
        per_member += std::uint64_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes + 256U;
        if (r.owns_kv) per_member += (pg / r.ratio + 1U) * (attn::kKvEntryBytes + attn::kIdxEntryBytes) + 2U * (2U * attn::kHeadDim * 4U + 4U) + 1024U;
        if (r.owns_index) per_member += pg * attn::kTopK * 4U + pg * 4U + 512U;
    }
    per_member += (pg + o.window_rows + attn::kWindow) * attn::kWindowEntryBytes + 256U;  // the window ring
    // Three member slices (hc 4, hidden 8192 as a bound). Packed rows reuse these and attention scratch.
    per_member += std::min(pg, std::uint64_t{o.draft_rows}) * 3U * 4U * 8192U * 4U;
    // head scratch per member: the last row, its quantisation, the logits blocks (both vocabulary slices), candidates
    per_member += 8192U * 4U * 2U + 8192U + 8192U / 32U * 8U + 2U * 65536U * 4U * 2U + 1024U;
    // ds41-attn-bf16flash-v1: the member's BF16 mirrors (prepare_flash_mirrors): the window ring and the compressed entries
    const bool flash = o.fast_attention_flash || ds41::fast_profile::attention_flash();
    if (flash) {
        std::uint32_t rmin = 0;
        for (std::uint32_t l = 0; l < o.layers; ++l) if (roles[l].ratio != 0U && (rmin == 0U || roles[l].ratio < rmin)) rmin = roles[l].ratio;
        per_member += 2ULL * attn::kHeadDim * ((pg + o.window_rows + attn::kWindow) + (rmin != 0U ? pg / rmin + 1U : 0U)) + 2U * 256U;
    }
    if (per_member != 0U && o.group_members > std::numeric_limits<std::uint64_t>::max() / per_member)
        throw std::overflow_error("deepseek41 prefill: group_state_bytes overflows");
    return per_member * o.group_members;
}

std::vector<PrefillResult> DevicePrefill::run_group(std::span<const PrefillSegment> segments) {
    auto& m = *impl_;
    if (m.group.empty()) throw std::logic_error("deepseek41 prefill: run_group needs PrefillOptions::group_members > 0");
    if (m.task != nullptr) throw std::logic_error("deepseek41 prefill: run_group during a task");
    const auto n = static_cast<std::uint32_t>(segments.size());
    if (n < 2U || n > m.group.size()) throw std::invalid_argument("deepseek41 prefill: run_group takes 2..group_members sequences");
    const auto& o = m.options;
    if (!group_options_supported(o))
        throw std::logic_error(std::string("deepseek41 prefill: run_group declined: ") + group_decline_reason(o));
    if (!m.embed_next.empty()) throw std::invalid_argument("deepseek41 prefill: run_group refuses an embedding splice");
    if (!m.snap_next.empty()) throw std::invalid_argument("deepseek41 prefill: run_group refuses snapshot points");
    const std::uint32_t max_rows = o.max_rows != 0U ? o.max_rows : o.max_positions;
    PrefillGroupPlan plan;
    std::vector<std::uint32_t> tokens;
    std::uint32_t windows = 0, total = 0;
    const auto capacity = group_capacity();
    std::uint64_t local_rows = 0;
    const std::uint32_t cls = route_class(static_cast<std::uint32_t>(segments[0].tokens.size()));
    if ((cls & kSoloRouteClass) != 0U) throw std::invalid_argument("deepseek41 prefill: run_group: member-dense-route-class-unrepresented");
    std::vector<prefill_plan::DensePlan> member_plans;
    member_plans.reserve(n);
    for (const auto& seg : segments) {
        const auto rows = static_cast<std::uint32_t>(seg.tokens.size());
        if (rows == 0U || rows > o.group_rows) throw std::invalid_argument("deepseek41 prefill: a group member has 0 rows or more than group_rows");
        if ((route_class(rows) & 0xFFU) != (cls & 0xFFU)) throw std::invalid_argument("deepseek41 prefill: the group members have different route classes");
        if (route_class(rows) != cls) throw std::invalid_argument("deepseek41 prefill: run_group: member-dense-dispatch-mismatch");
        // As in the scheduler, rank zero owns the first window of every member
        // and bounds both ranks. Check before either rank starts a collective.
        local_rows += capacity.local_count(rows, cls);
        if (local_rows > capacity.local_rows)
            throw std::invalid_argument("deepseek41 prefill: the group's local rows exceed the residual streams");
        member_plans.push_back(m.dense_plan(rows));
        plan.seg_row0.push_back(total);
        plan.seg_rows.push_back(rows);
        for (std::uint32_t i = 0; i < rows; ++i) plan.pos.push_back(i);
        tokens.insert(tokens.end(), seg.tokens.begin(), seg.tokens.end());
        total += rows;
        windows += (rows + o.window_rows - 1U) / o.window_rows;
    }
    // one chunk of rows (the attention chunk loop, the MoE chunk and the row buffers hold the whole group), and a candidate slot per window
    if (total > std::min(o.chunk_rows, max_rows)) throw std::invalid_argument("deepseek41 prefill: the group's rows exceed chunk_rows / max_rows");
    if (m.cand_window_words != 0U && windows > m.cand_slots)  // a rank never has more local windows than the group has windows
        throw std::invalid_argument("deepseek41 prefill: the group's windows exceed the candidate slots");
    plan.split = (cls & 1U) != 0U;
    plan.joint = (cls & 2U) != 0U;
    {   // the members' common route of every site of this rank (equal classes: no two members that run a site differ)
        std::vector<const prefill_plan::DensePlan*> ptr;
        for (const auto& mp : member_plans) ptr.push_back(&mp);
        plan.dense.resize(std::size_t{o.layers} * ds41::kDenseSites);
        bool mismatch = false;
        for (std::uint32_t l = 0; l < o.layers; ++l)
            for (std::uint32_t site = 0; site < ds41::kDenseSites; ++site)
                plan.dense[std::size_t{l} * ds41::kDenseSites + site] = prefill_plan::common_route(ptr, o.rank, l, site, mismatch);
        if (mismatch) throw std::logic_error("deepseek41 prefill: run_group: member-dense-dispatch-mismatch (equal classes, different routes)");
    }
    // Packed capture aliases the previous member slices starting at layer
    // layers-3. Join outstanding drafter reads before allowing another pass,
    // even if a solo run has since cleared group_used. Vote failures together.
    std::exception_ptr setup_failure;
    try {
        if (m.group_seed_borrowed) {
            const auto consumer = static_cast<hipStream_t>(o.group_seed_consumer_stream);
            check(consumer ? hipStreamSynchronize(consumer) : hipDeviceSynchronize(), "group seed consumers");
            m.group_seed_borrowed = false;
        }
        if (o.fast_attention && o.fast_attention_flash) m.prepare_flash_mirrors(n);
    } catch (...) {
        setup_failure = std::current_exception();
    }
    if (m.distributed()) {  // both ranks: the same contract, members and canonical plans before the first layer collective
        std::uint32_t rows_fnv = 2166136261U;
        for (const auto r : plan.seg_rows) rows_fnv = (rows_fnv ^ r) * 16777619U;
        const auto dense_fingerprint = prefill_plan::fingerprint(member_plans);
        const std::array<std::uint32_t, 10> mine{setup_failure ? 0U : ds41::kGroupContractVersion, n, cls & 0xFFU, rows_fnv, m.options.fast_dense ? 1U : 0U,
                                                m.options.fast_moe ? 1U : 0U,
                                                m.options.fast_attention ? (m.options.fast_attention_flash ? 2U : 1U) : 0U,
                                                m.options.bf16_attention ? 1U : 0U,
                                                static_cast<std::uint32_t>(dense_fingerprint),
                                                static_cast<std::uint32_t>(dense_fingerprint >> 32)};
        std::array<std::uint32_t, 10> other{};
        m.options.communicator->exchange_host(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(other)),
                                              dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x67727031U, n});
        if (!setup_failure && other != mine) throw std::runtime_error("deepseek41 prefill: run_group: the ranks disagree on the group contract / members / dense plans");
    }
    if (setup_failure) std::rethrow_exception(setup_failure);
    m.defer_next = 0;  // exact levers off in a group pass: decoder deferral, Engram lookahead (snapshot points refused above)
    m.engram_next.clear();
    m.group_results.clear();
    m.grp = &plan;
    PrefillResult common;
    try {
        common = run_from(tokens, 0U);
    } catch (...) {
        m.grp = nullptr;
        m.group_used = 0;
        throw;
    }
    m.grp = nullptr;
    std::vector<PrefillResult> out = std::move(m.group_results);
    m.group_results.clear();
    if (out.size() != n) throw std::logic_error("deepseek41 prefill: the group pass produced no head results");
    for (std::uint32_t i = 0; i < n; ++i) {
        auto& r = out[i];
        r.layers = common.layers;
        r.seconds = common.seconds;
        r.engram_seconds = common.engram_seconds;
        r.engram_wait_seconds = common.engram_wait_seconds;
        r.expert_read_seconds = common.expert_read_seconds;
        r.expert_wait_seconds = common.expert_wait_seconds;
        r.row_layers = std::uint64_t{plan.seg_rows[i]} * o.layers;
        r.local_rows = m.group[i].local_rows_done;
    }
    return out;
}

void DevicePrefill::set_engram_lookahead(std::span<const std::uint32_t> next) {
    static strix::lever_cache<bool> on_cache{strix::ds41::engram_lookahead_default};
    const bool on = on_cache.get();
    impl_->engram_next.assign(next.begin(), next.end());
    if (!on) impl_->engram_next.clear();
}

void DevicePrefill::set_embed_rows(strix::session::EmbedSplice splice) {
    if (impl_->task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    impl_->embed_next = std::move(splice);
}

std::vector<std::uint16_t> DevicePrefill::embedding_rows(std::span<const std::uint32_t> tokens) const {
    const auto& m = *impl_;
    const std::size_t width = m.model.config.hidden_size;
    std::vector<std::uint16_t> out(tokens.size() * width);
    const std::uint16_t* table = m.devh("token_embd.weight");
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= m.model.config.vocab_size) throw std::invalid_argument("deepseek41 prefill: token outside the vocabulary");
        check(hipMemcpy(out.data() + i * width, table + std::size_t{tokens[i]} * width, width * 2U, hipMemcpyDeviceToHost), "embedding rows");
    }
    return out;
}

void DevicePrefill::set_decoder_deferral(std::uint32_t next_rows) {
    if (impl_->task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    impl_->defer_next = next_rows;
}

void DevicePrefill::set_snapshot_points(std::vector<std::uint32_t> positions, bool capture) {
    if (impl_->task != nullptr) throw std::logic_error("deepseek41 prefill: a task is in progress");
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    impl_->snap_next = std::move(positions);
    impl_->capture_next = capture;
}

AttentionState DevicePrefill::export_state_at(std::uint32_t position) const {
    const auto& m = *impl_;
    if (m.state_incomplete) throw std::logic_error("deepseek41 prefill: the last run deferred its decoder (its continuation completes the state)");
    namespace attn = ds41::attn;
    const auto it = std::find(m.snap_points.begin(), m.snap_points.end(), position);
    if (m.captured_points == 0U || it == m.snap_points.end() || position > m.rows_done)
        throw std::invalid_argument("deepseek41 prefill: export_state_at: not a snapshot point of the last run");
    const std::size_t k = static_cast<std::size_t>(it - m.snap_points.begin());
    AttentionState s;
    s.position = position;
    s.prompt_route = static_cast<std::uint8_t>(m.prompt_seq.pin());  // the run's whole prompt, not the rows up to p
    s.layers.resize(m.options.layers);
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& L = m.attn[l];
        auto& S = s.layers[l];
        S.owns_kv = r.owns_kv;
        S.owns_index = r.owns_index;
        S.ratio = r.ratio;
        S.ring = download(m.snap_rings[k * m.options.layers + l].p, L.ring.n, m.stream);
        if (r.owns_kv) {
            const std::size_t entries = position / r.ratio;
            S.kv = download(L.kv_cache.p, entries * attn::kKvEntryBytes, m.stream);
            S.idx_keys = download(L.idx_cache.p, entries * attn::kIdxEntryBytes, m.stream);
            if (r.ratio == 2U) {  // after an odd last row no group is pending: the compressor leaves zeros, invalid
                S.carry.assign(L.carry[L.carry_cur].n, 0.0F);
                S.carry_valid = false;
            }
        }
        S.topk_known = !r.owns_index;
    }
    return s;
}

}  // namespace strix::deepseek41
