// Hy4 / Hy4.1 42-layer CUDA forward orchestration (zero __global__ kernels; dispatches shared src/cuda/core/ ops).

#include "cuda/models/hy4/hy4_cuda_forward.hpp"

#include "cuda/core/block_chain.cuh"
#include "cuda/core/dense/q8_a8_packed.cuh"
#include "cuda/core/engram_row_prep.cuh"
#include "cuda/core/hc_collapse_rms.cuh"
#include "cuda/core/head_screened.cuh"
#include "cuda/core/int4_g128.cuh"
#include "cuda/core/mla_ops.cuh"
#include "ops/glu/glu.hpp"
#include "ops/norm/norm.hpp"
#include "ops/rope/rope.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/cuda/core/dense.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/nvfp4.hpp"
#include "strix/cuda_core/dense_big.hpp"
#include "strix/engram/hasher.hpp"
#include "strix/env_flags.hpp"
#include "strix/head_argmax.hpp"
#include "strix/hy4/presets.hpp"
#include "strix/serve/head_raster.hpp"
#include "strix/model_data/hy4_1_flash_int4.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/vision/mrope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#endif

namespace strix::hy4::cuda_backend {
namespace {

namespace mla = ::strix::cuda::core::mla_ops;
namespace q8a8 = ::strix::cuda::core::dense;
namespace i4 = ::strix::cuda::core::int4_g128;
namespace hck = ::strix::cuda::core::hc;
namespace eng = ::strix::cuda::core::engram;
namespace bcc = ::strix::cuda::core::block_chain;
namespace bc = ::strix::spec::block_chain;
namespace cc = ::strix::cuda_core;
namespace gi = ::strix::attn::group_indexer;
namespace cr = ::strix::attn::cache_rows;

constexpr float kIndexHeadScale = 0.02209708691207961F;  // (1 / sqrt(16)) * (1 / sqrt(128)) = 0x3CB504F3
constexpr std::uint32_t kMaxMlaSplits = 34U;  // >= ceil((2048 + 8) / 64) for row-invariant 64-key Split-KV
constexpr std::uint32_t kMaxSlots = 128U;     // Multi-slot cohort ceiling (bounded by cc::kMaxRows & stack seen[])

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4 cuda forward: ") + what + ": " + cudaGetErrorString(err));
    }
}

std::uint32_t next_pow2_u32(std::uint32_t v) noexcept {
    if (v <= 1U) return 1U;
    return std::bit_ceil(v);
}

cc::WeightFormat to_cc_format(const DeviceTensor& t) {
    if (t.encoding == TensorEncoding::bf16 || t.ggml_type == 30U) return cc::WeightFormat::bf16;
    if (t.encoding == TensorEncoding::q8_0 || t.ggml_type == 8U) return cc::WeightFormat::q8_0;
    if (t.encoding == TensorEncoding::f32 || t.ggml_type == 0U) return cc::WeightFormat::f32;
    throw std::runtime_error("hy4 cuda forward: unsupported dense weight format for " + t.name);
}

cc::DenseWeight make_dense_weight(const DeviceTensor* t, std::uint32_t in_cols, std::uint32_t out_rows) {
    if (!t || !t->data) throw std::runtime_error("hy4 cuda forward: null weight tensor");
    cc::DenseWeight w{};
    w.data = t->data;
    w.format = to_cc_format(*t);
    w.in = in_cols;
    w.out = out_rows;
    return w;
}

struct NvmlSnapshot {
    bool ok = false;
    std::uint64_t total = 0;
    std::uint64_t free = 0;
    std::uint64_t used = 0;
};

NvmlSnapshot query_nvml_by_pci(const std::string& pci_bus_id) noexcept {
    NvmlSnapshot out{};
    if (pci_bus_id.empty()) return out;
    struct NvmlMemInfo {
        std::uint64_t total;
        std::uint64_t free;
        std::uint64_t used;
    };
#if defined(_WIN32)
    HMODULE lib = ::LoadLibraryA("nvml.dll");
    if (!lib) return out;
    auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(::GetProcAddress(lib, name)); };
    auto close = [&] { ::FreeLibrary(lib); };
#else
    void* lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return out;
    auto sym = [&](const char* name) -> void* { return ::dlsym(lib, name); };
    auto close = [&] { ::dlclose(lib); };
#endif
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using HandleFn = int (*)(const char*, void**);
    using InfoFn = int (*)(void*, NvmlMemInfo*);
    const auto init_fn = reinterpret_cast<InitFn>(sym("nvmlInit_v2"));
    const auto shut_fn = reinterpret_cast<ShutdownFn>(sym("nvmlShutdown"));
    const auto handle_fn = reinterpret_cast<HandleFn>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto info_fn = reinterpret_cast<InfoFn>(sym("nvmlDeviceGetMemoryInfo"));
    if (!init_fn || !shut_fn || !handle_fn || !info_fn) {
        close();
        return out;
    }
    if (init_fn() != 0) {
        close();
        return out;
    }
    void* dev = nullptr;
    NvmlMemInfo mi{};
    if (handle_fn(pci_bus_id.c_str(), &dev) == 0 && dev != nullptr && info_fn(dev, &mi) == 0) {
        out.ok = true;
        out.total = mi.total;
        out.free = mi.free;
        out.used = mi.used;
    }
    (void)shut_fn();
    close();
    return out;
}

struct DevBuf {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    DevBuf() = default;
    explicit DevBuf(std::size_t n) : bytes(std::max<std::size_t>(n, 16U)) {
        check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc workspace");
    }
    ~DevBuf() {
        if (ptr) (void)cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), bytes(std::exchange(o.bytes, 0U)) {}
    DevBuf& operator=(DevBuf&&) = delete;
    template <class T>
    T* as() const noexcept {
        return static_cast<T*>(ptr);
    }
};

struct PinnedBuf {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    PinnedBuf() = default;
    explicit PinnedBuf(std::size_t n) : bytes(std::max<std::size_t>(n, 16U)) {
        check_cuda(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault), "cudaHostAlloc");
    }
    ~PinnedBuf() {
        if (ptr) (void)cudaFreeHost(ptr);
    }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), bytes(std::exchange(o.bytes, 0U)) {}
    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) (void)cudaFreeHost(ptr);
            ptr = std::exchange(o.ptr, nullptr);
            bytes = std::exchange(o.bytes, 0U);
        }
        return *this;
    }
    template <class T>
    T* as() const noexcept {
        return static_cast<T*>(ptr);
    }
};

bool has_all_engram_weights(const Hy4CudaLayerWeights& lw) noexcept {
    return lw.engram_kv != nullptr && lw.engram_kv->data != nullptr &&
           lw.engram_kv_b != nullptr && lw.engram_kv_b->data != nullptr &&
           lw.engram_gate != nullptr && lw.engram_gate->data != nullptr &&
           lw.engram_hc_scale != nullptr && lw.engram_hc_scale->data != nullptr &&
           lw.engram_lookup_norm != nullptr && lw.engram_lookup_norm->data != nullptr &&
           lw.engram_pre_gamma != nullptr && lw.engram_pre_gamma->data != nullptr;
}

// Lightweight segmented CUDA Graph cache: captures position-independent GPU sub-stages on first execution
// with cudaStreamCaptureModeThreadLocal and replays them with a single cudaGraphLaunch thereafter.
template <class Key>
class SegmentedGraphPool {
public:
    struct Entry {
        Key key{};
        double capture_ms = 0.0;
        std::vector<cudaGraphExec_t> stages;
    };

    explicit SegmentedGraphPool(std::size_t stage_count = 0U, std::size_t max_entries = 32U)
        : stage_count_(stage_count), max_entries_(max_entries) {}

    ~SegmentedGraphPool() { clear(); }
    SegmentedGraphPool(const SegmentedGraphPool&) = delete;
    SegmentedGraphPool& operator=(const SegmentedGraphPool&) = delete;

    void configure(std::size_t stage_count, std::size_t max_entries = 32U) {
        clear();
        stage_count_ = stage_count;
        max_entries_ = max_entries;
    }

    void clear() noexcept {
        for (auto& e : entries_) {
            for (auto& g : e.stages) {
                if (g != nullptr) {
                    (void)cudaGraphExecDestroy(g);
                    g = nullptr;
                }
            }
        }
        entries_.clear();
    }

    double capture_ms() const noexcept {
        double ms = 0.0;
        for (const auto& entry : entries_) ms += entry.capture_ms;
        return ms;
    }

    Entry* find_or_create(const Key& key) {
        for (auto& e : entries_) {
            if (e.key == key) return &e;
        }
        if (entries_.size() >= max_entries_ || stage_count_ == 0U) return nullptr;
        Entry e{};
        e.key = key;
        e.stages.assign(stage_count_, nullptr);
        entries_.push_back(std::move(e));
        return &entries_.back();
    }

    template <class Fn>
    static void run_stage(Entry* entry, std::size_t stage, cudaStream_t stream, Fn&& work) {
        if (entry == nullptr || stage >= entry->stages.size()) {
            work();
            return;
        }
        cudaGraphExec_t& exec = entry->stages[stage];
        if (exec != nullptr) {
            check_cuda(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        cudaGraph_t graph = nullptr;
        try {
            work();
        } catch (...) {
            (void)cudaStreamEndCapture(stream, &graph);
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0U);
        (void)cudaGraphDestroy(graph);
        check_cuda(inst_err, "cudaGraphInstantiate");
        entry->capture_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        check_cuda(cudaGraphLaunch(exec, stream), "cudaGraphLaunch first");
    }

private:
    std::size_t stage_count_ = 0U;
    std::size_t max_entries_ = 32U;
    std::vector<Entry> entries_;
};

}  // namespace

struct Hy4CudaForward::Impl {
    ForwardOptions opts;
    std::unique_ptr<Hy4CudaForwardScaffold> scaffold;
    Config cfg;
    std::uint32_t active_layers = 0;
    std::uint32_t num_slots = 1;
    std::uint32_t max_rows = 128;
    std::uint32_t split_max_rows = 8;
    std::vector<std::uint32_t> slot_pos;
    std::vector<std::uint32_t> slot_pending_rows;
    std::vector<std::vector<std::uint32_t>> slot_tokens;
    std::optional<EngramRows> engram_hash;
    std::vector<std::uint32_t> engram_ordinals;  // layer -> active slot index or UINT32_MAX

    cudaStream_t stream = nullptr;
    cudaStream_t engram_copy_stream = nullptr;
    std::vector<DevBuf> kv_allocs;
    std::vector<DevBuf> ws_allocs;
    std::uint64_t kv_bytes = 0;
    std::uint64_t ws_bytes = 0;

    // Per-layer KV & indexer caches (multi-slot: [num_slots, per_slot_rows, width]).
    std::vector<std::uint16_t*> latent;
    std::vector<std::uint32_t> latent_ring;  // >0 for sliding ring, 0 for indexed linear
    std::vector<std::size_t> latent_slot_stride;  // uint16 elements between slot slices per layer
    std::vector<std::uint16_t*> tkeys;
    std::vector<std::uint16_t*> gkeys;
    std::size_t tkeys_slot_stride = 0;
    std::size_t gkeys_slot_stride = 0;
    std::uint32_t token_ring_slots = 0;
    std::uint32_t group_cap = 0;

    // Precomputed BF16-valued RoPE tables [context, 32].
    float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;

    // Multimodal per-slot image rows & KV-aligned M-RoPE table overrides (null / unallocated on text-only paths).
    struct SlotImage {
        struct Span {
            std::uint64_t first = 0;
            std::uint32_t count = 0;
            std::uint64_t row = 0;
        };
        std::uint64_t generation = 0;
        std::uint32_t native_from = 0;
        std::uint32_t override_until = 0;
        std::uint32_t token = 0;
        std::uint32_t row_count = 0;
        std::vector<Span> spans;
        std::uint16_t* rows = nullptr;  // device BF16 [row_count][hidden]
        std::vector<float> cos_idx, sin_idx, cos_swa, sin_swa;  // host [override_until][32]
        SlotImage() = default;
        SlotImage(const SlotImage&) = delete;
        SlotImage& operator=(const SlotImage&) = delete;
        ~SlotImage() {
            if (rows) (void)cudaFree(rows);
        }
    };
    struct MropeTables {
        float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;
        std::uint32_t capacity = 0;
        std::uint32_t dirty = 0;
        std::uint64_t loaded_gen = 0;
        void free_all() noexcept {
            if (cos_idx) (void)cudaFree(cos_idx);
            if (sin_idx) (void)cudaFree(sin_idx);
            if (cos_swa) (void)cudaFree(cos_swa);
            if (sin_swa) (void)cudaFree(sin_swa);
            cos_idx = sin_idx = cos_swa = sin_swa = nullptr;
            capacity = dirty = 0;
            loaded_gen = 0;
        }
    } mrope;
    std::vector<std::shared_ptr<SlotImage>> slot_images;
    std::uint64_t next_image_gen = 1ULL;

    // Activation & scratch buffers (sized for max_rows).
    std::uint32_t* d_tok_ids = nullptr;
    std::uint32_t* d_img_row_ids = nullptr;
    struct DecodeInput {
        std::uint32_t pos;
        std::uint32_t tokens[i4::kMaxUnionRows];
        std::uint8_t gates[i4::kMaxUnionRows];
    };
    DecodeInput* d_decode = nullptr;
    std::uint32_t* d_pos0 = nullptr;
    std::uint32_t *d_cohort_slots = nullptr, *d_cohort_pos = nullptr;
    std::uint32_t *d_pool_slots = nullptr, *d_pool_groups = nullptr;
    std::uint32_t* d_argmax_out = nullptr;
    void* d_argmax_ws = nullptr;
    float *x0 = nullptr, *x1 = nullptr, *xn = nullptr, *f = nullptr;
    float *hc_partial = nullptr, *hc_mix = nullptr;
    float *gate = nullptr, *qa = nullptr, *qv = nullptr, *ckv = nullptr;
    float *q_lat = nullptr, *o_lat = nullptr, *o = nullptr;
    std::uint16_t* qt = nullptr;
    float *split_m = nullptr, *split_l = nullptr, *split_o = nullptr;
    float *ik = nullptr, *iq = nullptr, *hw = nullptr;
    std::uint32_t *skeys = nullptr, *ilist = nullptr, *list_n = nullptr;
    float *g = nullptr, *up = nullptr, *act = nullptr;
    float *rlog = nullptr, *rweights = nullptr, *z = nullptr, *acc = nullptr, *routed = nullptr, *shared = nullptr;
    std::uint32_t* routes = nullptr;
    float *act_scratch = nullptr, *rawdots = nullptr;
    std::size_t act_scratch_bytes = 0U;
    void* union_plan = nullptr;
    void* csr_ws = nullptr;
    i4::PrefillCsrPlan csr_plan{};
    std::uint32_t* moe_status = nullptr;
    // R=1 Q8_0 x A8 (__dp4a) activation quantization scratch (opt-in/gated via STRIX_HY4_CUDA_R1_DP4A).
    std::int8_t* d_a8_codes = nullptr;
    float* d_a8_deltas = nullptr;
    std::int32_t* d_a8_sums = nullptr;
    std::uint32_t a8_max_elems = 0U;
    // Prefill IMMA (sm_120a 1,000 TOPS s8 Tensor Core) activation A8 & tiled Q8_0 repack scratch.
    std::int8_t* d_pf_a8_codes = nullptr;
    float* d_pf_a8_deltas = nullptr;
    std::int32_t* d_pf_a8_sums = nullptr;
    std::size_t pf_a8_max_elems = 0U;
    std::uint8_t* d_q8_tiled_codes = nullptr;
    std::uint16_t* d_q8_tiled_scales = nullptr;
    std::size_t q8_tiled_max_elems = 0U;
    struct Q8SplitEntry {
        const std::int8_t* codes = nullptr;
        const std::uint16_t* scales = nullptr;
        std::uint32_t rows = 0U;
        std::uint32_t width = 0U;
    };
    struct Q8SplitMultiKey {
        std::array<const void*, 4> weights{};
        std::uint32_t count = 0U;
        bool operator==(const Q8SplitMultiKey&) const = default;
    };
    struct Q8SplitMultiKeyHash {
        std::size_t operator()(const Q8SplitMultiKey& k) const noexcept {
            std::size_t h = static_cast<std::size_t>(k.count);
            for (std::uint32_t i = 0U; i < k.count; ++i) {
                h ^= std::hash<const void*>{}(k.weights[i]) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
            }
            return h;
        }
    };
    DeviceArena q8_split_arena;
    std::unordered_map<const void*, Q8SplitEntry> q8_split_cache;
    std::unordered_map<Q8SplitMultiKey, Q8SplitEntry, Q8SplitMultiKeyHash> q8_split_multi_cache;
    cc::BigCtx* big_ctx = nullptr;

    // Engram scratch & persistent async read-ahead worker (overlaps NVMe Engram reads and dedicated-stream H2D
    // staging with GPU layers 0..41, double-buffered across prefill chunks so chunk c+1 Ord 0 prefetches and
    // transfers into its own device bank during chunk c layers 31..41).
    static constexpr std::size_t kMaxEngramOrdinals = 8U;
    static constexpr std::size_t kEngramStageBanks = 2U;
    std::uint8_t* d_erows = nullptr;
    std::size_t engram_stage_slots = 1U;
    std::size_t engram_slot_bytes = 0U;
    std::uint8_t* d_gate_off = nullptr;
    float *d_e = nullptr, *d_kvout = nullptr;
    std::array<std::vector<PinnedBuf>, kEngramStageBanks> h_engram_stage;
    std::array<std::array<cudaEvent_t, kMaxEngramOrdinals>, kEngramStageBanks> engram_h2d_events{};
    PinnedBuf h_gate_off_pin;
    PinnedBuf h_tok_pin;
    PinnedBuf h_img_row_ids_pin;
    PinnedBuf h_decode_pin;
    PinnedBuf h_argmax_pin;
    PinnedBuf h_cohort_slots_pin;
    PinnedBuf h_cohort_pos_pin;
    PinnedBuf h_pool_slots_pin;
    PinnedBuf h_pool_groups_pin;
    std::uint32_t active_engram_ordinals = 0U;
    std::array<std::uint32_t, kMaxEngramOrdinals> active_engram_table_ords{};
    std::vector<std::uint32_t> engram_span_starts;

    struct AsyncEngram {
        static constexpr std::uint32_t kMaxNgramTail = 4U;
        struct RowTail {
            std::array<std::uint32_t, kMaxNgramTail> tokens{};
            std::uint32_t len = 0U;
        };
        struct Job {
            std::uint32_t R = 0U;
            std::uint32_t num_ordinals = 0U;
            std::uint32_t stage_bank = 0U;
            bool speculative = false;
            std::vector<RowTail> row_tails;
        };

        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread worker;
        bool stop = false;
        std::uint64_t gen = 0ULL;
        Job job;
        bool busy = false;
        bool active = false;
        bool copy_submitted = false;
        std::array<bool, kEngramStageBanks> bank_copy_pending{};
        std::uint32_t active_bank = 0U;
        bool lookahead_active = false;
        std::uint32_t lookahead_slot = 0U;
        std::uint32_t lookahead_pos0 = 0U;
        std::uint32_t lookahead_R = 0U;
        std::uint32_t lookahead_bank = 0U;
        std::array<bool, kMaxEngramOrdinals> ready{};
        std::array<std::size_t, kMaxEngramOrdinals> bytes{};
        std::exception_ptr error;
        std::chrono::steady_clock::time_point submit_ts{};
        std::vector<std::uint64_t> row_ids;
        std::vector<engram::RowRequest> reqs_ord0;
        std::vector<engram::RowRequest> reqs_rest;
        std::vector<std::uint8_t> rest_scratch;
    } async_engram;

    // Output logits & results.
    std::uint32_t max_head_rows = 8U;
    float* d_logits = nullptr;
    float* d_rows_hidden = nullptr;  // [max_head_rows, hidden] output_norm hidden of last forward_rows / step / prefill
    std::vector<float> host_logits;
    std::vector<std::uint32_t> host_greedy;
    bool timing = false;
    bool graphs_enabled = true;
    bool whole_graphs_enabled = true;
    bool engram_wait_stats = false;
    std::uint32_t engram_spec_batch = 2U;
    std::uint32_t engram_host_wait_us = 0U;
    bool engram_rt_priority = false;
    std::uint64_t engram_whole_steps = 0U;
    std::uint64_t engram_whole_all_staged = 0U;
    std::uint64_t engram_whole_split_launches = 0U;
    std::uint64_t engram_wait_blocked = 0U;
    double engram_wait_ms_total = 0.0;
    std::uint64_t engram_reason_busy = 0U;
    std::uint64_t engram_reason_err = 0U;
    std::uint64_t engram_reason_wrong_R = 0U;
    std::uint64_t engram_reason_wrong_bank = 0U;
    std::array<std::uint64_t, 4> engram_reason_ord_not_ready{};
    std::array<std::uint64_t, 4> engram_ord_waits{};
    std::array<double, 4> engram_ord_wait_ms{};
    std::uint64_t engram_job_count = 0U;
    double engram_job_total_us = 0.0;
    bool short_mla_buckets = false;
    bool mma1_r2_enabled = true;
    bool dfly_lm_head_mma1_enabled = true;
    bool r1_dp4a_enabled = false;
    bool fused_hc_expand_enabled = true;
    bool q8_split_pack_enabled = true;
    bool q8_split_multi_enabled = true;
    bool a8_producer_fusion_enabled = true;
    bool fuse_vb_a8 = false;
    bool int4_raw_bf16_enabled = false;
    ::strix::exec::PrefillOperandPolicy configured_prefill_policy{};
    ::strix::exec::PrefillOperandPolicy prefill_policy{};
    ::strix::exec::PrefillOperandDecision active_prefill_decision{};
    bool nvfp4_decode = false;
    bool inline_round = false;
    StepTimingMs* active_tm = nullptr;
    StepTimingMs last_time{};
    // Auto-enabled EXACT Cauchy-Schwarz screened greedy LM head when free VRAM allows (rollback: STRIX_HY4_SCREENED_LM_HEAD=0).
    bool screened_head_on = false;
    std::unique_ptr<::strix::cuda::core::head_screened::ResidentScreen> screened_bf16;
    std::unique_ptr<::strix::cuda::core::head_screened::ResidentQ8Screen> screened_q8;

    // Segmented CUDA Graphs for R=1..8 trunk decode/verify & multi-slot cohorts.
    struct TrunkGraphKey {
        std::uint32_t R = 0U;
        bool use_mma = false;
        bool fuse_head_hc = false;
        bool use_nvfp4 = false;  // A chunk and a cohort of the same size can use different projections.
        bool operator==(const TrunkGraphKey&) const = default;
    };
    SegmentedGraphPool<TrunkGraphKey> trunk_graphs;

    struct HeadGraphKey {
        std::uint32_t R = 0U;
        bool head_all = false;
        bool use_mma = false;
        bool screened = false;
        bool hc_done = false;
        bool operator==(const HeadGraphKey&) const = default;
    };
    SegmentedGraphPool<HeadGraphKey> head_graphs;

    // Whole-span d_pos0 CUDA Graphs for R=1..8 trunk decode/verify (5 spans split strictly at Engram layers,
    // or 1 single graph when Engram is inactive; rollback: STRIX_HY4_CUDA_WHOLE_GRAPHS=0).
    struct WholeSpanGraphKey {
        std::uint32_t R = 0U;
        std::uint32_t kv_bucket = 0U;   // 0: sparse, otherwise captured dense KV bound
        std::uint8_t head_mode = 0U;    // 0: none, 1: head_last, 2: head_all
        std::uint8_t engram_bank = 0U;  // double-buffered h_engram_stage bank (0 or 1)
        bool use_mma = false;
        bool lm_mma = false;
        bool use_screened = false;
        bool engram_on = false;
        bool capture_dfly_hidden = false;
        bool all_staged = false;
        bool operator==(const WholeSpanGraphKey&) const = default;
    };
    SegmentedGraphPool<WholeSpanGraphKey> whole_trunk_graphs;

    std::uint32_t mma1_min_rows_cfg = 1U;
    std::uint32_t active_mma_min_rows = 1U;

    // DFly2 v4.1 parallel block drafter state.
    struct DflyState {
        bool on = false;
        bool confidence = false;
        bool full_lc = false;
        bool shared_base_head = false;
        bool int4_head = false;
        ::strix::spec::BlockPolicy policy = ::strix::spec::hy4_dfly2_v41();
        bc::BlockChainTraits traits{};
        std::uint32_t layers = 0U;
        std::uint32_t ff = 0U;
        std::uint32_t fill = 120009U;
        std::uint32_t budget = 2048U;
        std::uint32_t max_rows = 8U;
        std::uint32_t max_k = 7U;
        std::array<std::uint32_t, ::strix::spec::max_draft_layers> share{};
        std::vector<std::uint32_t> share_to_idx;  // trunk layer -> draft layer index or UINT32_MAX

        // Fixed device predecessor hidden + 1-step rewind backup (for spec::probe_verify_step).
        float* prev_hidden = nullptr;
        float* prev_hidden_backup = nullptr;
        std::uint32_t prev_pos = UINT32_MAX;
        std::uint32_t prev_pos_backup = UINT32_MAX;
        bool can_rewind = false;

        // Sparse DSA selection ring for pos >= 2048 (P2-1 fix).
        // A full 16-row verify must leave pos0 - 1 intact for rollback.
        static constexpr std::uint32_t sel_slots = 32U;
        std::uint32_t* sel_lists = nullptr;   // [layers * sel_slots * 2048]
        std::uint32_t* sel_counts = nullptr;  // [layers * sel_slots]
        std::vector<std::uint32_t> sel_pos;   // [layers * sel_slots]

        // DFly2 scratch buffers (fixed pointers for CUDA Graph capture).
        float *x = nullptr, *y = nullptr, *cat = nullptr, *eh = nullptr, *e = nullptr;
        float *g = nullptr, *up = nullptr, *act = nullptr;
        float *lc_lat = nullptr, *lc_gh = nullptr, *lc_uh = nullptr, *conf_in = nullptr;
        float* conf_dev = nullptr;
        std::uint32_t* block_toks_dev = nullptr;
        struct Result {
            std::uint32_t picks[8], status[8];
            float confidence[8];
            std::uint32_t second[8];
            float gap[8];
        };
        Result* result = nullptr;
        std::uint32_t *picks_dev = nullptr, *status_dev = nullptr;
        ::strix::head_argmax::Pick* lc_partials = nullptr;
        bcc::LcTop2Partial* top2_partials = nullptr;
        PinnedBuf result_pin;

        struct DflyGraphKey {
            std::uint32_t k = 0U;
            std::uint32_t n = 0U;
            bool confidence = false;
            bool operator==(const DflyGraphKey&) const = default;
        };
        SegmentedGraphPool<DflyGraphKey> graphs;

        struct DflyWholeGraphKey {
            std::uint32_t k = 0U;
            std::uint32_t n = 0U;
            std::uint32_t kv_bucket = 0U;
            bool confidence = false;
            bool operator==(const DflyWholeGraphKey&) const = default;
        };
        SegmentedGraphPool<DflyWholeGraphKey> whole_graphs;

        std::uint64_t blocks = 0ULL;
        double ms = 0.0;
        std::string summary;
    } df;

    // HC specs matching strix::hy4::preset.
    ::strix::hc::Spec hc_sub{};
    ::strix::hc::Spec hc_head{};

    template <class T>
    T* alloc_kv(std::size_t count) {
        const std::size_t bytes = std::max<std::size_t>(count * sizeof(T), 16U);
        kv_allocs.emplace_back(bytes);
        kv_bytes += kv_allocs.back().bytes;
        return kv_allocs.back().as<T>();
    }

    template <class T>
    T* alloc_ws(std::size_t count) {
        const std::size_t bytes = std::max<std::size_t>(count * sizeof(T), 16U);
        ws_allocs.emplace_back(bytes);
        ws_bytes += ws_allocs.back().bytes;
        return ws_allocs.back().as<T>();
    }

    explicit Impl(const ForwardOptions& options) : opts(options), timing(options.timing) {
        if (opts.context == 0U) throw std::invalid_argument("hy4 cuda forward: context must be > 0");
        if (opts.slots == 0U || opts.slots > kMaxSlots) {
            throw std::invalid_argument("hy4 cuda forward: slots must be in 1..128");
        }
        num_slots = opts.slots;
        split_max_rows = std::max<std::uint32_t>(8U, num_slots);
        slot_pos.assign(num_slots, 0U);
        slot_pending_rows.assign(num_slots, 0U);
        slot_tokens.resize(num_slots);
        slot_images.resize(num_slots);

        // 1. Load resident weights via Phase 1 streaming loader.
        // Promote compact int4_g128 DFly2 draft head under FAST/TURBO (lossless under greedy verify;
        // rollback via STRIX_HY4_DFLY_INT4_HEAD=0; EXACT keeps default false).
        LoaderOptions loader_opts = opts.loader;
        check_cuda(cudaSetDevice(opts.loader.device_index), "cudaSetDevice");
        const bool default_nvfp4 = loader_opts.nvfp4_dense ||
            (opts.prefill_tier == ::strix::exec::PrefillTier::turbo && cc::nvfp4_supported());
        loader_opts.nvfp4_dense = ::strix::envcfg::strict_flag("STRIX_HY4_CUDA_NVFP4_DENSE", default_nvfp4);
        const char* nvfp4_env = ::strix::envcfg::lookup_unrecorded("STRIX_HY4_CUDA_NVFP4_DENSE");
        loader_opts.nvfp4_dense_implicit = loader_opts.nvfp4_dense && !opts.loader.nvfp4_dense &&
                                           (!nvfp4_env || !*nvfp4_env);
        if (::strix::exec::prefill_tier_admits_bit_changing(opts.prefill_tier)) {
            loader_opts.dfly_int4_head = true;
        }
        scaffold = Hy4CudaForwardScaffold::load(loader_opts);
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

        cfg = scaffold->config();
        active_layers = static_cast<std::uint32_t>(scaffold->layers().size());
        if (active_layers == 0U) throw std::runtime_error("hy4 cuda forward: zero active layers loaded");
        if (cfg.indexed.size() < active_layers || cfg.heads.size() < active_layers) {
            throw std::runtime_error("hy4 cuda forward: config layer arrays shorter than active_layers");
        }
        if (cfg.kv_lora != 512U || cfg.qk_rope != 64U) {
            throw std::invalid_argument("hy4 cuda forward: unsupported MLA geometry (requires kv_lora=512, qk_rope=64)");
        }
        bool any_indexed = false;
        bool any_sliding = false;
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            if (cfg.indexed[l] != 0U) {
                any_indexed = true;
            } else {
                any_sliding = true;
            }
        }
        if (any_indexed && (cfg.index_dim != 128U || cfg.index_heads != 16U || cfg.index_ratio != 4U)) {
            throw std::invalid_argument(
                "hy4 cuda forward: unsupported indexer geometry (requires index_dim=128, index_heads=16, index_ratio=4)");
        }
        if (any_sliding && cfg.window == 0U) {
            throw std::invalid_argument("hy4 cuda forward: sliding layer requires window > 0");
        }

        engram_ordinals.assign(active_layers, UINT32_MAX);
        active_engram_ordinals = 0U;
        const auto& layers = scaffold->layers();
        for (std::size_t ord = 0; ord < cfg.engram_layers.size(); ++ord) {
            const std::uint32_t l = cfg.engram_layers[ord];
            if (l < active_layers && engram_ordinals[l] == UINT32_MAX && has_all_engram_weights(layers[l])) {
                if (active_engram_ordinals >= kMaxEngramOrdinals) {
                    throw std::runtime_error("hy4 cuda forward: too many Engram layers");
                }
                engram_ordinals[l] = active_engram_ordinals;
                active_engram_table_ords[active_engram_ordinals] = static_cast<std::uint32_t>(ord);
                ++active_engram_ordinals;
            }
        }

        engram_span_starts.clear();
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            if (engram_ordinals[l] != UINT32_MAX) {
                engram_span_starts.push_back(l);
            }
        }

        hc_sub = preset::hc_spec(::strix::hc::Site::sublayer);
        hc_sub.hidden = cfg.hidden;
        hc_sub.pre_eps = hc_sub.post_eps = cfg.hc_eps;
        hc_sub.norm_eps = cfg.rms_eps;
        hc_head = preset::hc_spec(::strix::hc::Site::head);
        hc_head.hidden = cfg.hidden;
        hc_head.pre_eps = hc_head.post_eps = cfg.hc_eps;
        hc_head.norm_eps = cfg.rms_eps;

        // 2. Allocate KV + indexer caches and workspace buffers FIRST so Engram PR-3 RAM sizing sees final RSS.
        graphs_enabled = opts.enable_cuda_graphs && ::strix::envcfg::flag("STRIX_HY4_CUDA_GRAPHS", true);
        whole_graphs_enabled = graphs_enabled && ::strix::envcfg::flag("STRIX_HY4_CUDA_WHOLE_GRAPHS", true);
        engram_wait_stats = ::strix::envcfg::flag("STRIX_HY4_CUDA_ENGRAM_WAIT_STATS", false);
        engram_spec_batch = ::strix::envcfg::number<std::uint32_t>("STRIX_HY4_CUDA_ENGRAM_SPEC_BATCH", 2U, 0U, 2U);
        engram_host_wait_us =
            ::strix::envcfg::number<std::uint32_t>("STRIX_HY4_CUDA_ENGRAM_HOST_WAIT_US", 0U, 0U, 5000U);
        engram_rt_priority = ::strix::envcfg::flag("STRIX_HY4_CUDA_ENGRAM_RT_PRIORITY", false);
        short_mla_buckets = ::strix::envcfg::flag("STRIX_HY4_CUDA_SHORT_MLA_BUCKETS", false);
        const bool env_mma1_r2 = ::strix::envcfg::flag("STRIX_HY4_CUDA_MMA1_R2", true);
        mma1_r2_enabled = opts.q8_prefill_mma1 && env_mma1_r2;
        dfly_lm_head_mma1_enabled = opts.dfly_lm_head_mma1 && env_mma1_r2;
        r1_dp4a_enabled = ::strix::envcfg::flag("STRIX_HY4_CUDA_R1_DP4A", false);
        fused_hc_expand_enabled = ::strix::envcfg::flag("STRIX_HY4_FUSED_HC_EXPAND", true);
        q8_split_pack_enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_Q8_SPLIT_PACK", true);
        q8_split_multi_enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_Q8_SPLIT_MULTI", true);
        inline_round = ::strix::envcfg::flag("STRIX_HY4_CUDA_INLINE_ROUND", true);
        fuse_vb_a8 = ::strix::envcfg::strict_flag("STRIX_HY4_CUDA_FUSE_VB_A8", false);
        a8_producer_fusion_enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_A8_PRODUCER_FUSE", true);
        // Promote BF16 MoE rawdots under FAST/TURBO tall-prefill IMMA (cos ~ 0.999993 vs F32 rawdots;
        // rollback via STRIX_CUDA_INT4_RAW_BF16=0; EXACT keeps default false).
        int4_raw_bf16_enabled = ::strix::envcfg::strict_flag(
            "STRIX_CUDA_INT4_RAW_BF16", ::strix::exec::prefill_tier_admits_bit_changing(opts.prefill_tier));
        ::strix::exec::PrefillEnvNames pf_env{};
        pf_env.legacy_imma = "STRIX_HY4_PREFILL_IMMA";
        pf_env.legacy_q8_imma = "STRIX_HY4_PREFILL_Q8_IMMA";
        configured_prefill_policy = ::strix::exec::resolve_prefill_operand_policy_from_env(opts.prefill_tier, pf_env);
        prefill_policy = configured_prefill_policy;
        mma1_min_rows_cfg = mma1_r2_enabled
            ? ::strix::envcfg::number<std::uint32_t>("STRIX_HY4_CUDA_MMA1_MIN_ROWS", 1U, 1U, 128U)
            : 9U;
        active_mma_min_rows = mma1_min_rows_cfg;
        max_rows = resolve_max_chunk_rows();
        allocate_caches();
        allocate_workspaces();
        build_rope_tables();
        build_screened_head();
        allocate_dfly();
        if (const auto bytes = scaffold->summary().nvfp4_workspace_bytes) {
            check_cuda(cc::nvfp4_reserve_workspace(bytes, stream), "Hy4 NVFP4 graph workspace");
            ws_bytes += bytes;
        }
        build_q8_split_pack_cache();

        if (graphs_enabled) {
            // Stages per trunk graph: 3 stages per layer (pre_rope, absorb_qt, post_mla_ffn_and_next_pre_rope) + embed stage.
            trunk_graphs.configure(3U * static_cast<std::size_t>(active_layers) + 1U, 32U);
            head_graphs.configure(1U, 32U);
        }
        if (whole_graphs_enabled) {
            // Whole-span d_pos0 trunk graphs: 1 span when Engram is inactive, else (engram_layers + 1) spans (5 for 42L Hy4.1).
            whole_trunk_graphs.configure(engram_span_starts.size() + 1U, 128U);
        }

        check_cuda(cudaStreamSynchronize(stream), "init sync");

        // 3. Initialize Engram hasher, dedicated async H2D stream/events & out-of-core Windows/Linux RowReader if any
        //    active layer has full Engram weights.
        if (opts.enable_engram && active_engram_ordinals > 0U && cfg.engram_heads() > 0U && scaffold->has_engram()) {
            engram_hash.emplace(cfg);
            scaffold->init_engram_reader(opts.engram_direct_io, opts.engram_threads, opts.engram_cache_bytes);
            try {
                init_engram_async_resources();
                start_engram_worker();
            } catch (...) {
                stop_engram_worker();
                destroy_engram_async_resources();
                throw;
            }
        }
    }

    ~Impl() {
        (void)cudaSetDevice(opts.loader.device_index);
        stop_engram_worker();
        if (engram_wait_stats && engram_whole_steps > 0U) {
            const double avg_job_us = (engram_job_count > 0U)
                ? (engram_job_total_us / static_cast<double>(engram_job_count))
                : 0.0;
            std::fprintf(stderr,
                         "[hy4_engram_wait] steps=%llu all_staged=%llu split=%llu blocked_waits=%llu wait_ms=%.3f "
                         "reason_busy=%llu reason_err=%llu reason_wrong_R=%llu reason_wrong_bank=%llu "
                         "reason_ord_not_ready=[%llu,%llu,%llu,%llu] "
                         "ord_waits=[%llu,%llu,%llu,%llu] ord_wait_ms=[%.3f,%.3f,%.3f,%.3f] "
                         "job_count=%llu job_total_us=%.1f avg_job_us=%.1f\n",
                         static_cast<unsigned long long>(engram_whole_steps),
                         static_cast<unsigned long long>(engram_whole_all_staged),
                         static_cast<unsigned long long>(engram_whole_split_launches),
                         static_cast<unsigned long long>(engram_wait_blocked),
                         engram_wait_ms_total,
                         static_cast<unsigned long long>(engram_reason_busy),
                         static_cast<unsigned long long>(engram_reason_err),
                         static_cast<unsigned long long>(engram_reason_wrong_R),
                         static_cast<unsigned long long>(engram_reason_wrong_bank),
                         static_cast<unsigned long long>(engram_reason_ord_not_ready[0]),
                         static_cast<unsigned long long>(engram_reason_ord_not_ready[1]),
                         static_cast<unsigned long long>(engram_reason_ord_not_ready[2]),
                         static_cast<unsigned long long>(engram_reason_ord_not_ready[3]),
                         static_cast<unsigned long long>(engram_ord_waits[0]),
                         static_cast<unsigned long long>(engram_ord_waits[1]),
                         static_cast<unsigned long long>(engram_ord_waits[2]),
                         static_cast<unsigned long long>(engram_ord_waits[3]),
                         engram_ord_wait_ms[0],
                         engram_ord_wait_ms[1],
                         engram_ord_wait_ms[2],
                         engram_ord_wait_ms[3],
                         static_cast<unsigned long long>(engram_job_count),
                         engram_job_total_us,
                         avg_job_us);
        }
        if (engram_copy_stream) {
            (void)cudaStreamSynchronize(engram_copy_stream);
        }
        if (stream) {
            (void)cudaStreamSynchronize(stream);
        }
        df.whole_graphs.clear();
        df.graphs.clear();
        whole_trunk_graphs.clear();
        head_graphs.clear();
        trunk_graphs.clear();
        slot_images.clear();
        mrope.free_all();
        destroy_engram_async_resources();
        if (stream) {
            if (scaffold->summary().nvfp4_workspace_bytes) cc::nvfp4_release_workspace(stream);
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (big_ctx != nullptr) {
            cc::dense_big_ctx_destroy(big_ctx);
            big_ctx = nullptr;
        }
        q8_split_multi_cache.clear();
        q8_split_cache.clear();
        q8_split_arena.release();
    }

    std::uint8_t* engram_device_rows(std::uint32_t stage_bank, std::uint32_t slot) const noexcept {
        const std::size_t bank = stage_bank % kEngramStageBanks;
        return d_erows + (bank * engram_stage_slots + static_cast<std::size_t>(slot)) * engram_slot_bytes;
    }

    void init_engram_async_resources() {
        int least_prio = 0, greatest_prio = 0;
        const cudaError_t prio_err = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        if (prio_err == cudaSuccess && greatest_prio != least_prio) {
            check_cuda(cudaStreamCreateWithPriority(&engram_copy_stream, cudaStreamNonBlocking, greatest_prio),
                       "cudaStreamCreateWithPriority engram_copy_stream");
        } else {
            check_cuda(cudaStreamCreateWithFlags(&engram_copy_stream, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags engram_copy_stream");
        }
        for (std::size_t bank = 0U; bank < kEngramStageBanks; ++bank) {
            for (std::uint32_t slot = 0U; slot < active_engram_ordinals; ++slot) {
                check_cuda(cudaEventCreateWithFlags(&engram_h2d_events[bank][slot], cudaEventDisableTiming),
                           "cudaEventCreateWithFlags engram_h2d_events");
            }
        }
    }

    void destroy_engram_async_resources() noexcept {
        if (engram_copy_stream) {
            (void)cudaStreamSynchronize(engram_copy_stream);
        }
        for (auto& bank_evs : engram_h2d_events) {
            for (auto& ev : bank_evs) {
                if (ev != nullptr) {
                    (void)cudaEventDestroy(ev);
                    ev = nullptr;
                }
            }
        }
        if (engram_copy_stream) {
            (void)cudaStreamDestroy(engram_copy_stream);
            engram_copy_stream = nullptr;
        }
    }

    void start_engram_worker() {
        const std::size_t init_eheads = cfg.engram_heads();
        const std::size_t max_job_rows = std::max<std::size_t>(max_rows, 1U);
        async_engram.row_ids.resize(init_eheads);
        async_engram.reqs_ord0.reserve(max_job_rows * init_eheads);
        async_engram.reqs_rest.reserve(max_job_rows * std::size_t{active_engram_ordinals} * init_eheads);
        async_engram.worker = std::thread([this, max_job_rows] {
            if (engram_rt_priority) {
#if defined(_WIN32)
                if (!::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_HIGHEST)) {
                    std::fprintf(stderr, "warning: SetThreadPriority(THREAD_PRIORITY_HIGHEST) failed (%lu)\n",
                                 ::GetLastError());
                }
#elif defined(__unix__) || defined(__APPLE__)
                if (::setpriority(PRIO_PROCESS, 0, -5) != 0) {
                    std::fprintf(stderr, "warning: setpriority(-5) failed (errno=%d)\n", errno);
                }
#endif
            }
            const cudaError_t worker_dev_err = cudaSetDevice(opts.loader.device_index);
            std::uint64_t seen_gen = 0ULL;
            AsyncEngram::Job local_job;
            local_job.row_tails.reserve(max_job_rows);
            for (;;) {
                std::chrono::steady_clock::time_point local_submit_ts{};
                {
                    std::unique_lock<std::mutex> lk(async_engram.mu);
                    async_engram.cv_work.wait(lk, [&] { return async_engram.stop || async_engram.gen > seen_gen; });
                    if (async_engram.stop) break;
                    seen_gen = async_engram.gen;
                    local_job.R = async_engram.job.R;
                    local_job.num_ordinals = async_engram.job.num_ordinals;
                    local_job.stage_bank = async_engram.job.stage_bank;
                    local_job.speculative = async_engram.job.speculative;
                    local_job.row_tails.assign(async_engram.job.row_tails.begin(),
                                               async_engram.job.row_tails.end());
                    if (engram_wait_stats) {
                        local_submit_ts = async_engram.submit_ts;
                    }
                }
                auto record_job_done = [&] {
                    if (engram_wait_stats) {
                        ++engram_job_count;
                        engram_job_total_us +=
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - local_submit_ts)
                                .count();
                    }
                };
                const std::uint32_t R = local_job.R;
                const std::uint32_t n_ord = local_job.num_ordinals;
                const std::uint32_t bank = local_job.stage_bank % static_cast<std::uint32_t>(kEngramStageBanks);
                const bool speculative = local_job.speculative;
                auto& stage_bank = h_engram_stage[bank];
                try {
                    check_cuda(worker_dev_err, "engram worker cudaSetDevice");
                    auto* reader = scaffold->engram_reader();
                    const std::uint32_t eheads = cfg.engram_heads();
                    const std::size_t raw_row_b = scaffold->engram_tables().row_format.bytes();
                    const bool multi_table = scaffold->engram_tables().multi_table();
                    const std::size_t row_bytes = std::size_t{eheads} * raw_row_b;
                    const std::size_t per_ord_bytes = std::size_t{R} * row_bytes;

                    auto stage_ordinal_h2d = [&](std::uint32_t slot, std::size_t copy_bytes, bool flush) {
                        if (copy_bytes > 0U) {
                            check_cuda(cudaMemcpyAsync(engram_device_rows(bank, slot),
                                                       stage_bank[slot].as<std::uint8_t>(),
                                                       copy_bytes, cudaMemcpyHostToDevice, engram_copy_stream),
                                       "engram async erows H2D");
                        }
                        check_cuda(cudaEventRecord(engram_h2d_events[bank][slot], engram_copy_stream),
                                   "engram async erows event record");
                        // Flush pushbuffer immediately on WDDM so the Copy Engine overlaps DMA with earlier layers.
                        if (flush) (void)cudaStreamQuery(engram_copy_stream);
                    };

                    auto fill_row_reqs = [&](std::uint32_t r_idx, std::uint32_t table_ord,
                                             std::vector<engram::RowRequest>& dst) {
                        const auto& tail = local_job.row_tails[r_idx];
                        const std::span<const std::uint32_t> toks(tail.tokens.data(), tail.len);
                        const std::uint32_t pos_idx = tail.len - 1U;
                        if (multi_table) {
                            engram_hash->at_local(toks, pos_idx, table_ord, async_engram.row_ids);
                        } else {
                            engram_hash->at(toks, pos_idx, table_ord, async_engram.row_ids);
                        }
                        const std::uint32_t table_id = multi_table ? table_ord : 0U;
                        for (const std::uint64_t rid : async_engram.row_ids) {
                            dst.push_back(engram::RowRequest{table_id, rid});
                        }
                    };

                    if (n_ord == 0U) {
                        {
                            std::lock_guard<std::mutex> lk(async_engram.mu);
                            async_engram.busy = false;
                            record_job_done();
                        }
                        async_engram.cv_done.notify_all();
                        continue;
                    }

                    // Publish L1 and L11 independently by default. For speculative decode,
                    // STRIX_HY4_CUDA_ENGRAM_SPEC_BATCH controls how many leading ordinals publish
                    // individually (2: ord0, ord1, [ord2,ord3]; 1: ord0, [ord1..]; 0: all in one call).
                    const auto first_batch = (!speculative && R >= 64U)
                        ? n_ord
                        : std::min(n_ord, speculative ? engram_spec_batch : 2U);
                    for (std::uint32_t slot = 0U; slot < first_batch; ++slot) {
                        const std::uint32_t table_ord = active_engram_table_ords[slot];
                        async_engram.reqs_ord0.clear();
                        const std::size_t need_ord0 = std::size_t{R} * eheads;
                        if (async_engram.reqs_ord0.capacity() < need_ord0) {
                            async_engram.reqs_ord0.reserve(need_ord0);
                        }
                        for (std::uint32_t r = 0U; r < R; ++r) {
                            fill_row_reqs(r, table_ord, async_engram.reqs_ord0);
                        }
                        std::span<std::uint8_t> dst(stage_bank[slot].as<std::uint8_t>(), per_ord_bytes);
                        if (speculative) reader->read_speculative(async_engram.reqs_ord0, dst, eheads, 0U);
                        else reader->read(async_engram.reqs_ord0, dst);
                        stage_ordinal_h2d(slot, per_ord_bytes, true);
                        {
                            std::lock_guard<std::mutex> lk(async_engram.mu);
                            async_engram.bytes[slot] = per_ord_bytes;
                            async_engram.ready[slot] = true;
                            if (slot + 1U == n_ord) {
                                async_engram.busy = false;
                                record_job_done();
                            }
                        }
                        async_engram.cv_done.notify_all();
                    }
                    if (first_batch < n_ord) {
                        const std::uint32_t rest_ords = n_ord - first_batch;
                        async_engram.reqs_rest.clear();
                        const std::size_t need_rest = std::size_t{rest_ords} * R * eheads;
                        if (async_engram.reqs_rest.capacity() < need_rest) {
                            async_engram.reqs_rest.reserve(need_rest);
                        }
                        for (std::uint32_t r = 0U; r < R; ++r) {
                            for (std::uint32_t slot = first_batch; slot < n_ord; ++slot) {
                                fill_row_reqs(r, active_engram_table_ords[slot], async_engram.reqs_rest);
                            }
                        }
                        const std::size_t total_rest = std::size_t{rest_ords} * per_ord_bytes;
                        if (async_engram.rest_scratch.size() < total_rest) {
                            async_engram.rest_scratch.resize(total_rest);
                        }
                        const std::span<std::uint8_t> rest_out(async_engram.rest_scratch.data(), total_rest);
                        if (speculative) {
                            reader->read_speculative(async_engram.reqs_rest, rest_out,
                                                     std::size_t{rest_ords} * eheads, 0U);
                        } else {
                            reader->read(async_engram.reqs_rest, rest_out);
                        }
                        for (std::uint32_t r = 0U; r < R; ++r) {
                            for (std::uint32_t slot = first_batch; slot < n_ord; ++slot) {
                                const std::size_t src_off = (std::size_t{r} * rest_ords + (slot - first_batch)) * row_bytes;
                                const std::size_t dst_off = std::size_t{r} * row_bytes;
                                std::memcpy(stage_bank[slot].as<std::uint8_t>() + dst_off,
                                            async_engram.rest_scratch.data() + src_off,
                                            row_bytes);
                            }
                        }
                        for (std::uint32_t slot = first_batch; slot < n_ord; ++slot) {
                            stage_ordinal_h2d(slot, per_ord_bytes, slot + 1U == n_ord);
                        }
                        {
                            std::lock_guard<std::mutex> lk(async_engram.mu);
                            for (std::uint32_t slot = first_batch; slot < n_ord; ++slot) {
                                async_engram.bytes[slot] = per_ord_bytes;
                                async_engram.ready[slot] = true;
                            }
                            async_engram.busy = false;
                            record_job_done();
                        }
                        async_engram.cv_done.notify_all();
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lk(async_engram.mu);
                        async_engram.error = std::current_exception();
                        for (std::uint32_t slot = 0U; slot < n_ord; ++slot) async_engram.ready[slot] = true;
                        async_engram.busy = false;
                        record_job_done();
                    }
                    async_engram.cv_done.notify_all();
                }
            }
        });
    }

    void stop_engram_worker() noexcept {
        if (!async_engram.worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(async_engram.mu);
            async_engram.stop = true;
        }
        async_engram.cv_work.notify_all();
        async_engram.worker.join();
    }

    // The final ordinal event covers all earlier copies on the same stream.
    void finish_engram_bank(std::uint32_t bank) {
        if (!async_engram.worker.joinable()) return;
        std::lock_guard<std::mutex> lk(async_engram.mu);
        auto& pending = async_engram.bank_copy_pending;
        pending[bank % kEngramStageBanks] = false;
        async_engram.copy_submitted = std::any_of(pending.begin(), pending.end(), [](bool b) { return b; });
    }

    void wait_engram_idle() noexcept {
        if (!async_engram.worker.joinable()) return;
        bool need_copy_sync = false;
        {
            std::unique_lock<std::mutex> lk(async_engram.mu);
            if (async_engram.busy) {
                async_engram.cv_done.wait(lk, [&] { return !async_engram.busy; });
            }
            need_copy_sync = async_engram.copy_submitted;
            async_engram.copy_submitted = false;
            async_engram.bank_copy_pending = {};
            async_engram.active = false;
            async_engram.lookahead_active = false;
        }
        if (need_copy_sync && engram_copy_stream) {
            (void)cudaStreamSynchronize(engram_copy_stream);
        }
    }

    struct EngramIdleGuard {
        Impl* self = nullptr;
        void dismiss() noexcept { self = nullptr; }
        ~EngramIdleGuard() noexcept {
            if (self) {
                if (std::uncaught_exceptions() > 0 && self->stream) {
                    (void)cudaStreamSynchronize(self->stream);
                }
                self->wait_engram_idle();
            }
        }
    };

    struct TokenRollbackGuard {
        Impl* self = nullptr;
        std::uint32_t slot = 0U;
        std::size_t restore_size = 0U;
        bool discard_spec = false;
        bool committed = false;

        void commit() noexcept { committed = true; }

        ~TokenRollbackGuard() noexcept {
            if (!committed && self) {
                self->wait_engram_idle();
                auto& toks = self->slot_tokens[slot];
                if (toks.size() > restore_size) {
                    toks.resize(restore_size);
                }
                if (discard_spec) {
                    if (auto* reader = self->scaffold->engram_reader()) {
                        try {
                            reader->discard_speculative();
                        } catch (...) {
                        }
                    }
                }
            }
        }
    };

    struct CohortRollbackGuard {
        Impl* self = nullptr;
        std::span<const std::uint32_t> slots_ref;
        bool committed = false;

        void commit() noexcept { committed = true; }

        ~CohortRollbackGuard() noexcept {
            if (!committed && self) {
                self->wait_engram_idle();
                for (const std::uint32_t s : slots_ref) {
                    if (s < self->slot_tokens.size() && !self->slot_tokens[s].empty()) {
                        self->slot_tokens[s].pop_back();
                    }
                }
            }
        }
    };

    void validate_slot(std::uint32_t slot) const {
        if (slot >= num_slots) {
            throw std::out_of_range("hy4 cuda forward: slot index out of range");
        }
    }

    std::uint16_t* slot_latent(std::uint32_t l, std::uint32_t slot) const noexcept {
        return latent[l] + static_cast<std::size_t>(slot) * latent_slot_stride[l];
    }

    std::uint16_t* slot_tkeys(std::uint32_t l, std::uint32_t slot) const noexcept {
        return tkeys[l] + static_cast<std::size_t>(slot) * tkeys_slot_stride;
    }

    std::uint16_t* slot_gkeys(std::uint32_t l, std::uint32_t slot) const noexcept {
        return gkeys[l] + static_cast<std::size_t>(slot) * gkeys_slot_stride;
    }

    void validate_chunk(std::span<const std::uint32_t> chunk, std::uint32_t pos0) const {
        const std::size_t R = chunk.size();
        if (R == 0U || R > max_rows) {
            throw std::invalid_argument("hy4 cuda forward: chunk size out of range");
        }
        if (pos0 > opts.context || R > static_cast<std::size_t>(opts.context - pos0)) {
            throw std::out_of_range("hy4 cuda forward: sequence exceeds allocated context");
        }
        for (const std::uint32_t tok : chunk) {
            if (tok >= cfg.vocab) throw std::out_of_range("hy4 cuda forward: token ID outside vocab");
        }
    }

    [[nodiscard]] const SlotImage* slot_image(std::uint32_t slot) const noexcept {
        return slot < slot_images.size() ? slot_images[slot].get() : nullptr;
    }

    void clear_slot_image(std::uint32_t slot) {
        if (slot >= slot_images.size() || !slot_images[slot]) return;
        wait_engram_idle();
        if (stream) check_cuda(cudaStreamSynchronize(stream), "slot image clear sync");
        if (mrope.loaded_gen == slot_images[slot]->generation) mrope.loaded_gen = 0ULL;
        slot_images[slot].reset();
    }

    void bind_slot_image(std::uint32_t slot, const ::strix::vision::ImagePromptPlan& plan,
                         const std::array<std::uint8_t, 32>& axis) {
        validate_slot(slot);
        if (slot_images.size() < num_slots) slot_images.resize(num_slots);
        clear_slot_image(slot);
        if (plan.empty()) return;
        if (plan.width != cfg.hidden || plan.token >= cfg.vocab) {
            throw std::invalid_argument("hy4 cuda forward: image plan width or token disagrees with model");
        }
        if (cfg.qk_rope != 64U) {
            throw std::invalid_argument("hy4 cuda forward: M-RoPE binding expects qk_rope == 64");
        }
        for (unsigned j = 0U; j < 32U; ++j) {
            if (axis[j] > 2U) throw std::invalid_argument("hy4 cuda forward: M-RoPE axis out of range");
        }
        const std::uint64_t native_from = plan.native_from();
        const std::uint64_t until = std::min<std::uint64_t>(plan.override_until(cfg.index_ratio), opts.context);
        if (native_from > opts.context || until > opts.context) {
            throw std::invalid_argument("hy4 cuda forward: image prompt exceeds forward context");
        }
        if (plan.positions.size() < until) {
            throw std::invalid_argument("hy4 cuda forward: image plan lacks KV-aligned M-RoPE positions");
        }
        const std::size_t total_rows = plan.rows.size() / plan.width;
        if (total_rows == 0U || plan.rows.size() != total_rows * plan.width) {
            throw std::invalid_argument("hy4 cuda forward: invalid image row buffer");
        }
        for (const auto& sp : plan.spans) {
            if (sp.first > native_from || sp.count > native_from - sp.first ||
                sp.row > total_rows || sp.count > total_rows - sp.row) {
                throw std::invalid_argument("hy4 cuda forward: image span out of bounds");
            }
        }

        std::uint64_t max_coord = 0ULL;
        for (std::uint64_t p = 0ULL; p < until; ++p) {
            for (const auto v : plan.positions[static_cast<std::size_t>(p)]) {
                if (v < 0 || static_cast<std::uint64_t>(v) >= opts.context) {
                    throw std::invalid_argument("hy4 cuda forward: M-RoPE position outside forward context");
                }
                max_coord = std::max<std::uint64_t>(max_coord, static_cast<std::uint64_t>(v));
            }
        }
        auto img = std::make_shared<SlotImage>();
        img->generation = next_image_gen++;
        img->native_from = static_cast<std::uint32_t>(native_from);
        img->override_until = static_cast<std::uint32_t>(until);
        img->token = plan.token;
        img->row_count = static_cast<std::uint32_t>(total_rows);
        img->spans.reserve(plan.spans.size());
        for (const auto& sp : plan.spans) img->spans.push_back({sp.first, sp.count, sp.row});

        const std::uint32_t pairs = cfg.qk_rope / 2U;
        const auto native_extent = static_cast<std::uint32_t>(max_coord + 1ULL);
        const std::span<const std::array<std::int64_t, 3>> pos_span(plan.positions.data(), img->override_until);
        const auto gather_pair = [&](float theta, std::vector<float>& out_cos, std::vector<float>& out_sin) {
            std::vector<float> nc(std::size_t{native_extent} * pairs), ns(std::size_t{native_extent} * pairs);
            ::strix::ops::rope::build_native_table(theta, pairs, 0U, native_extent,
                                                   ::strix::ops::rope::Round::bf16, nc.data(), ns.data());
            out_cos.resize(std::size_t{img->override_until} * pairs);
            out_sin.resize(std::size_t{img->override_until} * pairs);
            ::strix::vision::mrope_gather_split_rows<32>(nc, ns, pos_span, axis, out_cos, out_sin);
        };
        gather_pair(cfg.rope_theta_indexed, img->cos_idx, img->sin_idx);
        gather_pair(cfg.rope_theta_sliding, img->cos_swa, img->sin_swa);

        const std::size_t row_bytes = plan.rows.size() * sizeof(std::uint16_t);
        check_cuda(cudaMalloc(&img->rows, row_bytes), "hy4 slot image rows alloc");
        check_cuda(cudaMemcpyAsync(img->rows, plan.rows.data(), row_bytes, cudaMemcpyHostToDevice, stream),
                   "hy4 slot image rows upload");
        check_cuda(cudaStreamSynchronize(stream), "hy4 slot image upload sync");
        slot_images[slot] = std::move(img);
    }

    void ensure_mrope_loaded(const SlotImage& img, std::uint32_t min_rows) {
        const std::uint32_t pairs = cfg.qk_rope / 2U;
        const std::uint32_t want = std::min(opts.context, std::max(img.override_until, min_rows));
        if (want > mrope.capacity) {
            check_cuda(cudaStreamSynchronize(stream), "mrope grow sync");
            mrope.free_all();
            const std::uint32_t cap = std::min(opts.context, std::max(want, std::min(opts.context, 4096U)));
            const std::size_t bytes = std::size_t{cap} * pairs * sizeof(float);
            try {
                check_cuda(cudaMalloc(&mrope.cos_idx, bytes), "mrope cos_idx alloc");
                check_cuda(cudaMalloc(&mrope.sin_idx, bytes), "mrope sin_idx alloc");
                check_cuda(cudaMalloc(&mrope.cos_swa, bytes), "mrope cos_swa alloc");
                check_cuda(cudaMalloc(&mrope.sin_swa, bytes), "mrope sin_swa alloc");
                check_cuda(cudaMemcpyAsync(mrope.cos_idx, cos_idx, bytes, cudaMemcpyDeviceToDevice, stream),
                           "mrope cos_idx init");
                check_cuda(cudaMemcpyAsync(mrope.sin_idx, sin_idx, bytes, cudaMemcpyDeviceToDevice, stream),
                           "mrope sin_idx init");
                check_cuda(cudaMemcpyAsync(mrope.cos_swa, cos_swa, bytes, cudaMemcpyDeviceToDevice, stream),
                           "mrope cos_swa init");
                check_cuda(cudaMemcpyAsync(mrope.sin_swa, sin_swa, bytes, cudaMemcpyDeviceToDevice, stream),
                           "mrope sin_swa init");
            } catch (...) {
                mrope.free_all();
                throw;
            }
            mrope.capacity = cap;
            mrope.dirty = 0U;
            mrope.loaded_gen = 0ULL;
        }
        if (mrope.loaded_gen == img.generation) return;
        if (mrope.dirty > img.override_until) {
            const std::size_t off = std::size_t{img.override_until} * pairs;
            const std::size_t bytes = std::size_t{mrope.dirty - img.override_until} * pairs * sizeof(float);
            check_cuda(cudaMemcpyAsync(mrope.cos_idx + off, cos_idx + off, bytes, cudaMemcpyDeviceToDevice, stream),
                       "mrope cos_idx restore");
            check_cuda(cudaMemcpyAsync(mrope.sin_idx + off, sin_idx + off, bytes, cudaMemcpyDeviceToDevice, stream),
                       "mrope sin_idx restore");
            check_cuda(cudaMemcpyAsync(mrope.cos_swa + off, cos_swa + off, bytes, cudaMemcpyDeviceToDevice, stream),
                       "mrope cos_swa restore");
            check_cuda(cudaMemcpyAsync(mrope.sin_swa + off, sin_swa + off, bytes, cudaMemcpyDeviceToDevice, stream),
                       "mrope sin_swa restore");
        }
        if (img.override_until != 0U) {
            const std::size_t bytes = std::size_t{img.override_until} * pairs * sizeof(float);
            check_cuda(cudaMemcpyAsync(mrope.cos_idx, img.cos_idx.data(), bytes, cudaMemcpyHostToDevice, stream),
                       "mrope cos_idx upload");
            check_cuda(cudaMemcpyAsync(mrope.sin_idx, img.sin_idx.data(), bytes, cudaMemcpyHostToDevice, stream),
                       "mrope sin_idx upload");
            check_cuda(cudaMemcpyAsync(mrope.cos_swa, img.cos_swa.data(), bytes, cudaMemcpyHostToDevice, stream),
                       "mrope cos_swa upload");
            check_cuda(cudaMemcpyAsync(mrope.sin_swa, img.sin_swa.data(), bytes, cudaMemcpyHostToDevice, stream),
                       "mrope sin_swa upload");
        }
        mrope.dirty = img.override_until;
        mrope.loaded_gen = img.generation;
    }

    [[nodiscard]] std::pair<const float*, const float*> rope_tables_for_slot(std::uint32_t slot, bool idx,
                                                                             std::uint32_t first_pos,
                                                                             std::uint32_t end_pos) {
        const auto* img = slot_image(slot);
        if (!img || first_pos >= img->override_until) {
            return idx ? std::pair<const float*, const float*>{cos_idx, sin_idx}
                       : std::pair<const float*, const float*>{cos_swa, sin_swa};
        }
        ensure_mrope_loaded(*img, std::max(img->override_until, end_pos));
        return idx ? std::pair<const float*, const float*>{mrope.cos_idx, mrope.sin_idx}
                   : std::pair<const float*, const float*>{mrope.cos_swa, mrope.sin_swa};
    }

    [[nodiscard]] static std::optional<std::uint32_t> find_image_row(const SlotImage& img,
                                                                     std::uint32_t position) noexcept {
        for (const auto& sp : img.spans) {
            if (position >= sp.first && position - sp.first < sp.count) {
                return static_cast<std::uint32_t>(sp.row + (position - sp.first));
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] bool is_image_position(std::uint32_t slot, std::uint32_t position) const noexcept {
        const auto* img = slot_image(slot);
        return img != nullptr && position < img->native_from && find_image_row(*img, position).has_value();
    }

    [[nodiscard]] std::uint32_t engram_token_at(std::uint32_t slot, std::uint32_t position,
                                                std::uint32_t tok) const noexcept {
        return is_image_position(slot, position) ? ::strix::engram::dead_token(tok) : tok;
    }

    [[nodiscard]] bool engram_position_off(std::uint32_t slot, std::uint32_t position,
                                           std::uint32_t tok) const noexcept {
        return tok == cfg.pad_token || is_image_position(slot, position);
    }

    // Overwrites any rows in `dst` [count, hidden] (FP32) whose position lies in `img->spans` with the slot's
    // BF16 image rows widened to FP32 via the shared cc::embedding_rows (zero new kernels; no-op when img == nullptr).
    void splice_image_embeddings_range(const SlotImage* img, const std::uint32_t* toks, std::uint32_t pos0,
                                       std::uint32_t count, float* dst, std::uint32_t scratch_row_offset = 0U) {
        if (!img || count == 0U || pos0 >= img->native_from) return;
        if (scratch_row_offset > max_rows || count > max_rows - scratch_row_offset) {
            throw std::out_of_range("hy4 cuda forward: image splice scratch offset out of range");
        }
        cc::DenseWeight img_table{};
        img_table.data = img->rows;
        img_table.format = cc::WeightFormat::bf16;
        img_table.in = cfg.hidden;
        img_table.out = img->row_count;
        auto* h_ids = h_img_row_ids_pin.as<std::uint32_t>() + scratch_row_offset;
        auto* d_ids = d_img_row_ids + scratch_row_offset;
        for (std::uint32_t r = 0U; r < count;) {
            const auto row = find_image_row(*img, pos0 + r);
            if (!row) {
                ++r;
                continue;
            }
            const std::uint32_t r0 = r;
            while (r < count) {
                const auto cur = find_image_row(*img, pos0 + r);
                if (!cur) break;
                if (toks && toks[r] != img->token) {
                    throw std::invalid_argument(
                        "hy4 cuda forward: replaced image position does not carry image token");
                }
                h_ids[r] = *cur;
                ++r;
            }
            const std::uint32_t run_len = r - r0;
            check_cuda(cudaMemcpyAsync(d_ids + r0, h_ids + r0, std::size_t{run_len} * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "image row ids H2D");
            check_cuda(cc::embedding_rows(img_table, d_ids + r0, dst + std::size_t{r0} * cfg.hidden, run_len, stream),
                       "splice image embedding_rows");
        }
    }

    [[nodiscard]] AsyncEngram::RowTail snapshot_row_tail(std::uint32_t slot,
                                                         std::span<const std::uint32_t> toks,
                                                         std::uint32_t pos_idx) const {
        const std::uint32_t ngram_w = std::max<std::uint32_t>(1U, cfg.ngram);
        if (ngram_w > AsyncEngram::kMaxNgramTail) {
            throw std::invalid_argument("hy4 cuda forward: engram ngram exceeds snapshot tail capacity");
        }
        if (pos_idx >= toks.size()) {
            throw std::out_of_range("hy4 cuda forward: engram token position out of range");
        }
        const std::uint32_t len = std::min<std::uint32_t>(pos_idx, ngram_w - 1U) + 1U;
        AsyncEngram::RowTail tail{};
        tail.len = len;
        for (std::uint32_t k = 0U; k < len; ++k) {
            const std::uint32_t src_pos = pos_idx + 1U - len + k;
            tail.tokens[k] = engram_token_at(slot, src_pos, toks[src_pos]);
        }
        return tail;
    }

    [[nodiscard]] AsyncEngram::RowTail snapshot_row_tail_with_next(std::uint32_t slot,
                                                                   std::span<const std::uint32_t> prefix_toks,
                                                                   std::span<const std::uint32_t> next_chunk,
                                                                   std::uint32_t next_pos0,
                                                                   std::uint32_t r) const {
        const std::uint32_t ngram_w = std::max<std::uint32_t>(1U, cfg.ngram);
        if (ngram_w > AsyncEngram::kMaxNgramTail) {
            throw std::invalid_argument("hy4 cuda forward: engram ngram exceeds snapshot tail capacity");
        }
        if (next_pos0 > prefix_toks.size() || r >= next_chunk.size()) {
            throw std::out_of_range("hy4 cuda forward: engram lookahead token position out of range");
        }
        const std::uint32_t abs_pos = next_pos0 + r;
        const std::uint32_t len = std::min<std::uint32_t>(abs_pos, ngram_w - 1U) + 1U;
        AsyncEngram::RowTail tail{};
        tail.len = len;
        for (std::uint32_t k = 0U; k < len; ++k) {
            const std::uint32_t src_pos = abs_pos + 1U - len + k;
            const std::uint32_t raw_tok = (src_pos < next_pos0) ? prefix_toks[src_pos] : next_chunk[src_pos - next_pos0];
            tail.tokens[k] = engram_token_at(slot, src_pos, raw_tok);
        }
        return tail;
    }

    [[nodiscard]] std::uint32_t kick_engram_prefetch(std::uint32_t slot, std::uint32_t pos0, std::uint32_t R,
                                                     bool speculative) {
        if (!async_engram.worker.joinable() || active_engram_ordinals == 0U) return 0U;
        const auto& toks = slot_tokens[slot];
        auto* gate_off_h = h_gate_off_pin.as<std::uint8_t>();

        // Adopt in-flight cross-chunk prefill lookahead if it already matches (slot, pos0, R).
        if (!speculative && async_engram.lookahead_active &&
            async_engram.lookahead_slot == slot && async_engram.lookahead_pos0 == pos0 &&
            async_engram.lookahead_R == R) {
            const std::uint32_t bank = async_engram.lookahead_bank;
            async_engram.lookahead_active = false;
            for (std::uint32_t r = 0U; r < R; ++r) {
                gate_off_h[r] = engram_position_off(slot, pos0 + r, toks[pos0 + r]) ? 1U : 0U;
            }
            return bank;
        }

        wait_engram_idle();
        bool any_active = false;
        for (std::uint32_t r = 0U; r < R; ++r) {
            const bool is_off = engram_position_off(slot, pos0 + r, toks[pos0 + r]);
            gate_off_h[r] = is_off ? 1U : 0U;
            if (!is_off) any_active = true;
        }
        if (!any_active) return 0U;

        {
            std::lock_guard<std::mutex> lk(async_engram.mu);
            async_engram.job.R = R;
            async_engram.job.num_ordinals = active_engram_ordinals;
            async_engram.job.stage_bank = 0U;
            async_engram.job.speculative = speculative;
            async_engram.job.row_tails.resize(R);
            for (std::uint32_t r = 0U; r < R; ++r) {
                async_engram.job.row_tails[r] = snapshot_row_tail(slot, toks, pos0 + r);
            }
            async_engram.error = nullptr;
            for (std::uint32_t ord = 0U; ord < active_engram_ordinals; ++ord) {
                async_engram.ready[ord] = false;
                async_engram.bytes[ord] = 0U;
            }
            async_engram.busy = true;
            if (engram_wait_stats) async_engram.submit_ts = std::chrono::steady_clock::now();
            async_engram.active = true;
            async_engram.copy_submitted = true;
            async_engram.bank_copy_pending[0] = true;
            async_engram.active_bank = 0U;
            async_engram.lookahead_active = false;
            ++async_engram.gen;
        }
        async_engram.cv_work.notify_one();
        return 0U;
    }

    // Kicks chunk c+1's Engram prefetch into the alternate pinned+device bank right after chunk c's last Engram
    // layer (layer 31), overlapping chunk c+1's NVMe read + async H2D copy with chunk c's layers 31..41 GPU compute.
    [[nodiscard]] bool kick_engram_lookahead(std::uint32_t slot, std::uint32_t next_pos0,
                                             std::span<const std::uint32_t> next_chunk,
                                             std::uint32_t next_bank) {
        if (!async_engram.worker.joinable() || active_engram_ordinals == 0U || next_chunk.empty()) return false;
        const auto next_R = static_cast<std::uint32_t>(next_chunk.size());
        bool any_active = false;
        for (std::uint32_t r = 0U; r < next_R; ++r) {
            if (!engram_position_off(slot, next_pos0 + r, next_chunk[r])) {
                any_active = true;
                break;
            }
        }
        if (!any_active) return false;

        const std::uint32_t bank = next_bank % static_cast<std::uint32_t>(kEngramStageBanks);
        const auto& prefix_toks = slot_tokens[slot];
        {
            std::unique_lock<std::mutex> lk(async_engram.mu);
            if (async_engram.busy) {
                async_engram.cv_done.wait(lk, [&] { return !async_engram.busy; });
            }
            if (async_engram.bank_copy_pending[bank] && active_engram_ordinals > 0U) {
                cudaEvent_t last_ev = engram_h2d_events[bank][active_engram_ordinals - 1U];
                lk.unlock();
                if (last_ev != nullptr) {
                    check_cuda(cudaEventSynchronize(last_ev), "engram lookahead bank sync");
                }
                lk.lock();
                async_engram.bank_copy_pending[bank] = false;
            }
            async_engram.job.R = next_R;
            async_engram.job.num_ordinals = active_engram_ordinals;
            async_engram.job.stage_bank = bank;
            async_engram.job.speculative = false;
            async_engram.job.row_tails.resize(next_R);
            for (std::uint32_t r = 0U; r < next_R; ++r) {
                async_engram.job.row_tails[r] = snapshot_row_tail_with_next(slot, prefix_toks, next_chunk, next_pos0, r);
            }
            async_engram.error = nullptr;
            for (std::uint32_t ord = 0U; ord < active_engram_ordinals; ++ord) {
                async_engram.ready[ord] = false;
                async_engram.bytes[ord] = 0U;
            }
            async_engram.busy = true;
            if (engram_wait_stats) async_engram.submit_ts = std::chrono::steady_clock::now();
            async_engram.active = true;
            async_engram.copy_submitted = true;
            async_engram.bank_copy_pending[bank] = true;
            async_engram.active_bank = bank;
            async_engram.lookahead_active = true;
            async_engram.lookahead_slot = slot;
            async_engram.lookahead_pos0 = next_pos0;
            async_engram.lookahead_R = next_R;
            async_engram.lookahead_bank = bank;
            ++async_engram.gen;
        }
        async_engram.cv_work.notify_one();
        return true;
    }

    void kick_engram_prefetch_cohort(std::span<const std::uint32_t> slots_in,
                                     std::span<const std::uint32_t> pos_in,
                                     std::span<const std::uint32_t> toks_in) {
        if (!async_engram.worker.joinable() || active_engram_ordinals == 0U) return;
        wait_engram_idle();
        const auto R = static_cast<std::uint32_t>(slots_in.size());
        auto* gate_off_h = h_gate_off_pin.as<std::uint8_t>();
        bool any_active = false;
        for (std::uint32_t r = 0U; r < R; ++r) {
            const bool is_off = engram_position_off(slots_in[r], pos_in[r], toks_in[r]);
            gate_off_h[r] = is_off ? 1U : 0U;
            if (!is_off) any_active = true;
        }
        if (!any_active) return;

        check_cuda(cudaMemcpyAsync(d_gate_off, gate_off_h, R, cudaMemcpyHostToDevice, stream), "engram gate_off H2D");
        {
            std::lock_guard<std::mutex> lk(async_engram.mu);
            async_engram.job.R = R;
            async_engram.job.num_ordinals = active_engram_ordinals;
            async_engram.job.stage_bank = 0U;
            async_engram.job.speculative = false;
            async_engram.job.row_tails.resize(R);
            for (std::uint32_t r = 0U; r < R; ++r) {
                async_engram.job.row_tails[r] = snapshot_row_tail(slots_in[r], slot_tokens[slots_in[r]], pos_in[r]);
            }
            async_engram.error = nullptr;
            for (std::uint32_t ord = 0U; ord < active_engram_ordinals; ++ord) {
                async_engram.ready[ord] = false;
                async_engram.bytes[ord] = 0U;
            }
            async_engram.busy = true;
            if (engram_wait_stats) async_engram.submit_ts = std::chrono::steady_clock::now();
            async_engram.active = true;
            async_engram.copy_submitted = true;
            async_engram.bank_copy_pending[0] = true;
            async_engram.active_bank = 0U;
            async_engram.lookahead_active = false;
            ++async_engram.gen;
        }
        async_engram.cv_work.notify_one();
    }

    std::uint64_t query_free_vram_bytes() const noexcept {
        const auto nvml = query_nvml_by_pci(scaffold->summary().pci_bus_id);
        if (nvml.ok) return nvml.free;
        std::size_t f_b = 0U, t_b = 0U;
        if (cudaMemGetInfo(&f_b, &t_b) == cudaSuccess) return static_cast<std::uint64_t>(f_b);
        return 0ULL;
    }

    std::uint64_t estimate_kv_bytes(std::uint32_t cand_rows) const noexcept {
        const std::uint64_t lat_w = static_cast<std::uint64_t>(cfg.kv_lora) + cfg.qk_rope;
        const std::uint64_t tk_slots = next_pow2_u32(gi::token_ring_slots(preset::indexer, cand_rows));
        const std::uint64_t g_cap = gi::group_cache_slots(preset::indexer, opts.context);
        const std::uint64_t tk_stride = tk_slots * cfg.index_dim;
        const std::uint64_t gk_stride = g_cap * cfg.index_dim;
        std::uint64_t total = 0ULL;
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            if (cfg.indexed.at(l) == 0U) {
                const std::uint64_t ring = cr::window_ring(cfg.window, cand_rows);
                total += static_cast<std::uint64_t>(num_slots) * ring * lat_w * sizeof(std::uint16_t);
            } else {
                total += static_cast<std::uint64_t>(num_slots) * opts.context * lat_w * sizeof(std::uint16_t);
                total += static_cast<std::uint64_t>(num_slots) * tk_stride * sizeof(std::uint16_t);
                total += static_cast<std::uint64_t>(num_slots) * gk_stride * sizeof(std::uint16_t);
            }
        }
        return total;
    }

    std::uint64_t estimate_workspace_bytes(std::uint32_t cand_rows) const noexcept {
        const std::uint64_t R = cand_rows;
        const std::uint64_t H = cfg.hidden;
        std::uint32_t max_heads = 0U;
        for (std::uint32_t l = 0U; l < active_layers; ++l) max_heads = std::max(max_heads, cfg.heads.at(l));
        const std::uint64_t qk = cfg.qk_head();
        const std::uint64_t kl = cfg.kv_lora;
        const std::uint64_t row_w = kl + cfg.qk_rope;
        const std::uint64_t vd = cfg.v_head;
        const std::uint64_t ff = std::max(cfg.dense_ff, cfg.shared_ff);
        const std::uint64_t K = cfg.top_k;
        const std::uint64_t L = cfg.latent;
        const std::uint64_t I = cfg.expert_ff;
        const std::uint64_t g_cap =
            std::max<std::uint64_t>(gi::group_cache_slots(preset::indexer, opts.context), 1ULL);
        const std::uint64_t head_rows = std::max(std::min<std::uint32_t>(cand_rows, 16U), num_slots);
        const std::uint64_t eheads = cfg.engram_heads();
        const std::uint64_t raw_row_b = scaffold->has_engram() ? scaffold->engram_tables().row_format.bytes() : 192ULL;

        std::uint64_t bytes = 0ULL;
        bytes += R * (6ULL * sizeof(std::uint32_t));
        bytes += R * (8ULL * H + 2ULL * H + 8ULL) * sizeof(float);
        bytes += std::max(hck::mix_partial_floats(hc_sub, cand_rows),
                          hck::mix_partial_floats(hc_head, static_cast<std::uint32_t>(head_rows))) *
                 sizeof(float);
        bytes += R * (max_heads * vd + cfg.q_lora + max_heads * qk + row_w +
                      max_heads * kl + max_heads * kl + max_heads * vd) *
                 sizeof(float);
        bytes += R * (max_heads * row_w) * sizeof(std::uint16_t);
        bytes += R * (cfg.index_dim + cfg.index_heads * cfg.index_dim + cfg.index_heads) * sizeof(float);
        bytes += R * (g_cap + gi::max_tokens(preset::indexer) + 1ULL) * sizeof(std::uint32_t);
        bytes += R * (3ULL * ff + cfg.experts + 2ULL * L + 2ULL * H + K * I + K * L) * sizeof(float);
        bytes += R * (K * sizeof(std::uint32_t) + K * sizeof(float));
        bytes += i4::prefill_csr_workspace_bytes(cand_rows, cfg.top_k, cfg.experts);
        const std::uint64_t est_stage_slots = std::max<std::uint64_t>(1ULL, active_engram_ordinals);
        const std::uint64_t est_slot_bytes = (std::max<std::uint64_t>(R * eheads * raw_row_b, 16ULL) + 255ULL) & ~255ULL;
        bytes += kEngramStageBanks * est_stage_slots * est_slot_bytes +
                 R * (1ULL + (eheads * cfg.engram_dim + 5ULL * H) * sizeof(float));

        bytes += head_rows * (cfg.vocab + H) * sizeof(float);
        bytes += static_cast<std::uint64_t>(split_max_rows) * max_heads * kMaxMlaSplits * (2ULL + kl) * sizeof(float);
        bytes += 4ULL * opts.context * (cfg.qk_rope / 2U) * sizeof(float);
        if (::strix::exec::prefill_operand_needs_scratch(prefill_policy, cand_rows)) {
            const std::size_t max_in = std::max<std::size_t>({
                static_cast<std::size_t>(H), static_cast<std::size_t>(ff),
                static_cast<std::size_t>(max_heads * kl), static_cast<std::size_t>(max_heads * vd),
                std::size_t{cfg.q_lora}, static_cast<std::size_t>(eheads * cfg.engram_dim),
                static_cast<std::size_t>(L), 32U});
            const std::size_t max_q8 = std::max<std::size_t>({
                static_cast<std::size_t>(ff * H), static_cast<std::size_t>(max_heads * vd * H),
                static_cast<std::size_t>(max_heads * qk * cfg.q_lora),
                static_cast<std::size_t>(max_heads * kl * vd),
                static_cast<std::size_t>(max_heads * kl * cfg.qk_nope),
                static_cast<std::size_t>(5ULL * H * eheads * cfg.engram_dim), 512U});
            const auto sp = ::strix::exec::plan_prefill_imma_scratch(
                cand_rows, max_in, max_q8, prefill_policy.q8_imma_enabled);
            bytes += static_cast<std::uint64_t>(sp.total_bytes);
        }
        bytes += scaffold->summary().nvfp4_workspace_bytes;
        if (scaffold->has_dfly()) bytes += 96ULL << 20U;
        return bytes;
    }

    std::uint32_t resolve_max_chunk_rows() const noexcept {
        const std::uint32_t cap = std::min<std::uint32_t>(kMaxChunkRows, i4::kMaxPrefillRows);
        if (opts.max_chunk_rows > 0U) {
            return std::clamp(std::max(opts.max_chunk_rows, num_slots), 1U, cap);
        }
        const std::uint32_t floor_rows = std::clamp(std::max<std::uint32_t>(128U, num_slots), 1U, cap);
        const std::uint32_t ctx_cap = std::clamp(std::max(opts.context, floor_rows), floor_rows, cap);
        const std::uint64_t free_vram = query_free_vram_bytes();
        if (free_vram == 0ULL) return floor_rows;

        std::uint64_t screen_est = 0ULL;
        if (const auto* out = scaffold->globals().output; out && out->data) {
            const bool is_bf16 = (out->encoding == TensorEncoding::bf16 || out->ggml_type == 30U);
            screen_est = is_bf16 ? (std::uint64_t{cfg.vocab} * cfg.hidden * 2ULL)
                                 : (std::uint64_t{cfg.vocab} * cfg.hidden / 2ULL);
        }
        constexpr std::uint64_t kDriverHeadroomBytes = 1ULL << 30U;  // 1 GiB driver/graph/fragmentation cushion
        constexpr std::array<std::uint32_t, 5> kCandidates{2048U, 1024U, 512U, 256U, 128U};
        for (const std::uint32_t cand : kCandidates) {
            if (cand > ctx_cap || cand < floor_rows) continue;
            const std::uint64_t kv_est = estimate_kv_bytes(cand);
            if (free_vram <= kv_est) continue;
            const std::uint64_t free_after_kv = free_vram - kv_est;
            const std::uint64_t ws_est = estimate_workspace_bytes(cand);
            const std::uint64_t min_post_kv =
                std::max<std::uint64_t>(ws_est + screen_est + kDriverHeadroomBytes,
                                        cand >= 2048U ? (4ULL << 30U) : 0ULL);
            if (free_after_kv >= min_post_kv) return cand;
        }
        return floor_rows;
    }

    void allocate_caches() {
        const std::uint32_t lat_w = cfg.kv_lora + cfg.qk_rope;  // 576
        latent.assign(active_layers, nullptr);
        latent_ring.assign(active_layers, 0U);
        latent_slot_stride.assign(active_layers, 0U);
        tkeys.assign(active_layers, nullptr);
        gkeys.assign(active_layers, nullptr);

        token_ring_slots = next_pow2_u32(gi::token_ring_slots(preset::indexer, max_rows));
        group_cap = gi::group_cache_slots(preset::indexer, opts.context);
        tkeys_slot_stride = std::size_t{token_ring_slots} * cfg.index_dim;
        gkeys_slot_stride = std::size_t{group_cap} * cfg.index_dim;

        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            if (cfg.indexed.at(l) == 0U) {
                const std::uint32_t ring = cr::window_ring(cfg.window, max_rows);
                latent_ring[l] = ring;
                latent_slot_stride[l] = std::size_t{ring} * lat_w;
                latent[l] = alloc_kv<std::uint16_t>(std::size_t{num_slots} * latent_slot_stride[l]);
            } else {
                latent_ring[l] = 0U;
                latent_slot_stride[l] = std::size_t{opts.context} * lat_w;
                latent[l] = alloc_kv<std::uint16_t>(std::size_t{num_slots} * latent_slot_stride[l]);
                tkeys[l] = alloc_kv<std::uint16_t>(std::size_t{num_slots} * tkeys_slot_stride);
                gkeys[l] = alloc_kv<std::uint16_t>(std::size_t{num_slots} * gkeys_slot_stride);
            }
        }
    }

    void allocate_workspaces() {
        const std::size_t R = max_rows;
        const std::size_t H = cfg.hidden;
        std::uint32_t max_heads = 0U;
        for (std::uint32_t l = 0U; l < active_layers; ++l) max_heads = std::max(max_heads, cfg.heads.at(l));
        const std::size_t qk = cfg.qk_head();       // 256
        const std::size_t kl = cfg.kv_lora;         // 512
        const std::size_t row_w = kl + cfg.qk_rope; // 576
        const std::size_t vd = cfg.v_head;          // 256
        const std::size_t ff = std::max(cfg.dense_ff, cfg.shared_ff);
        const std::size_t K = cfg.top_k;
        const std::size_t L = cfg.latent;
        const std::size_t I = cfg.expert_ff;

        d_tok_ids = alloc_ws<std::uint32_t>(R);
        d_img_row_ids = alloc_ws<std::uint32_t>(R);
        d_decode = alloc_ws<DecodeInput>(1U);
        d_pos0 = &d_decode->pos;
        d_cohort_slots = alloc_ws<std::uint32_t>(R);
        d_cohort_pos = alloc_ws<std::uint32_t>(R);
        d_pool_slots = alloc_ws<std::uint32_t>(R);
        d_pool_groups = alloc_ws<std::uint32_t>(R);
        max_head_rows = std::max(std::min<std::uint32_t>(max_rows, 16U), num_slots);
        d_argmax_out = alloc_ws<std::uint32_t>(max_head_rows);
        d_argmax_ws = alloc_ws<std::uint8_t>(std::max<std::size_t>(cc::kArgmaxWorkspaceBytes, 65536U));
        d_logits = alloc_ws<float>(std::size_t{max_head_rows} * cfg.vocab);
        d_rows_hidden = alloc_ws<float>(std::size_t{max_head_rows} * H);

        x0 = alloc_ws<float>(R * 4U * H);
        x1 = alloc_ws<float>(R * 4U * H);
        xn = alloc_ws<float>(R * H);
        f = alloc_ws<float>(R * H);
        hc_partial = alloc_ws<float>(std::max(hck::mix_partial_floats(hc_sub, max_rows),
                                              hck::mix_partial_floats(hc_head, max_head_rows)));
        hc_mix = alloc_ws<float>(R * 8U);

        gate = alloc_ws<float>(R * max_heads * vd);
        qa = alloc_ws<float>(R * cfg.q_lora);
        qv = alloc_ws<float>(R * max_heads * qk);
        ckv = alloc_ws<float>(R * row_w);
        q_lat = alloc_ws<float>(R * max_heads * kl);
        qt = alloc_ws<std::uint16_t>(R * max_heads * row_w);
        o_lat = alloc_ws<float>(R * max_heads * kl);
        o = alloc_ws<float>(R * max_heads * vd);

        // Split-KV scratch for decode/verify & cohort rows (row-invariant fixed-chunk split-KV -> 0 ULP vs R=1!).
        const std::size_t split_rows = split_max_rows;
        split_m = alloc_ws<float>(split_rows * max_heads * kMaxMlaSplits);
        split_l = alloc_ws<float>(split_rows * max_heads * kMaxMlaSplits);
        split_o = alloc_ws<float>(split_rows * max_heads * kMaxMlaSplits * kl);

        // Indexer scratch.
        ik = alloc_ws<float>(R * cfg.index_dim);
        iq = alloc_ws<float>(R * cfg.index_heads * cfg.index_dim);
        hw = alloc_ws<float>(R * cfg.index_heads);
        skeys = alloc_ws<std::uint32_t>(R * std::max<std::size_t>(group_cap, 1U));
        ilist = alloc_ws<std::uint32_t>(R * gi::max_tokens(preset::indexer));
        list_n = alloc_ws<std::uint32_t>(R);

        // FFN & MoE scratch.
        g = alloc_ws<float>(R * ff);
        up = alloc_ws<float>(R * ff);
        act = alloc_ws<float>(R * ff);
        rlog = alloc_ws<float>(R * cfg.experts);
        routes = alloc_ws<std::uint32_t>(R * K);
        rweights = alloc_ws<float>(R * K);
        z = alloc_ws<float>(R * L);
        acc = alloc_ws<float>(R * L);
        routed = alloc_ws<float>(R * H);
        shared = alloc_ws<float>(R * H);
        act_scratch_bytes = R * K * I * sizeof(float);
        act_scratch = alloc_ws<float>(R * K * I);
        rawdots = alloc_ws<float>(R * K * L);
        union_plan = alloc_ws<std::uint8_t>(::strix::moe::expert_union::plan_bytes);
        const std::size_t csr_bytes = i4::prefill_csr_workspace_bytes(max_rows, cfg.top_k, cfg.experts);
        csr_ws = alloc_ws<std::uint8_t>(csr_bytes);
        csr_plan = i4::bind_prefill_csr_plan(csr_ws, max_rows, cfg.top_k, cfg.experts);
        moe_status = alloc_ws<std::uint32_t>(4U);
        check_cuda(cudaMemsetAsync(moe_status, 0, 4U * sizeof(std::uint32_t), stream), "clear moe_status");

        const std::size_t dfly_ff_w = scaffold->has_dfly() ? std::size_t{scaffold->dfly()->geometry.ff} : 0U;
        const std::size_t dfly_lc_w = scaffold->has_dfly() ? std::size_t{scaffold->dfly()->geometry.lc_ff} : 0U;
        const std::size_t max_in = std::max<std::size_t>({
            H, 2U * H, ff, max_heads * kl, max_heads * vd, std::size_t{cfg.q_lora},
            std::size_t{cfg.engram_heads()} * cfg.engram_dim, L, dfly_ff_w, dfly_lc_w, 32U});
        a8_max_elems = static_cast<std::uint32_t>((max_in + 31U) & ~std::size_t{31U});
        d_a8_codes = alloc_ws<std::int8_t>(a8_max_elems);
        d_a8_deltas = alloc_ws<float>(a8_max_elems / 32U);
        d_a8_sums = alloc_ws<std::int32_t>(a8_max_elems / 32U);

        if (::strix::exec::prefill_operand_needs_scratch(prefill_policy, max_rows)) {
            const std::size_t pf_in = std::max<std::size_t>({
                H, ff, max_heads * kl, max_heads * vd, std::size_t{cfg.q_lora},
                std::size_t{cfg.engram_heads()} * cfg.engram_dim, L, 32U});
            const std::size_t max_q8 = std::max<std::size_t>({
                ff * H, max_heads * vd * H, max_heads * qk * std::size_t{cfg.q_lora},
                max_heads * kl * vd, max_heads * kl * std::size_t{cfg.qk_nope},
                5U * H * std::size_t{cfg.engram_heads()} * cfg.engram_dim, 512U});
            const auto sp = ::strix::exec::plan_prefill_imma_scratch(
                max_rows, pf_in, max_q8, prefill_policy.q8_imma_enabled);
            pf_a8_max_elems = sp.a8_max_elems;
            d_pf_a8_codes = alloc_ws<std::int8_t>(sp.a8_max_elems);
            d_pf_a8_deltas = alloc_ws<float>(sp.a8_groups);
            d_pf_a8_sums = alloc_ws<std::int32_t>(sp.a8_groups);
            if (sp.q8_tiled_elems > 0U) {
                q8_tiled_max_elems = sp.q8_tiled_elems;
                d_q8_tiled_codes = alloc_ws<std::uint8_t>(sp.q8_tiled_elems);
                d_q8_tiled_scales = alloc_ws<std::uint16_t>(sp.q8_tiled_groups);
            }
        }

        // Engram scratch (double-buffered pinned host + device staging banks, one slot per active Engram ordinal,
        // enabling dedicated-stream async H2D overlap within chunks and cross-chunk async read-ahead).
        const std::size_t eheads = cfg.engram_heads();
        const std::size_t raw_row_b = scaffold->has_engram() ? scaffold->engram_tables().row_format.bytes() : 192U;
        const std::size_t erows_bytes = R * eheads * raw_row_b;
        engram_stage_slots = std::max<std::size_t>(1U, active_engram_ordinals);
        engram_slot_bytes = (std::max<std::size_t>(erows_bytes, 16U) + 255U) & ~std::size_t{255U};
        d_erows = alloc_ws<std::uint8_t>(kEngramStageBanks * engram_stage_slots * engram_slot_bytes);
        d_gate_off = alloc_ws<std::uint8_t>(R);
        d_e = alloc_ws<float>(R * eheads * cfg.engram_dim);
        d_kvout = alloc_ws<float>(R * 5U * H);
        for (std::size_t bank = 0U; bank < kEngramStageBanks; ++bank) {
            h_engram_stage[bank].clear();
            h_engram_stage[bank].reserve(engram_stage_slots);
            for (std::size_t slot = 0U; slot < engram_stage_slots; ++slot) {
                h_engram_stage[bank].emplace_back(erows_bytes);
            }
        }
        h_gate_off_pin = PinnedBuf(R);
        h_tok_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_img_row_ids_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_decode_pin = PinnedBuf(sizeof(DecodeInput));
        h_argmax_pin = PinnedBuf(max_head_rows * sizeof(std::uint32_t));
        h_cohort_slots_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_cohort_pos_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_pool_slots_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_pool_groups_pin = PinnedBuf(R * sizeof(std::uint32_t));
    }

    void build_rope_tables() {
        const std::uint32_t pairs = cfg.qk_rope / 2U;  // 32
        const std::size_t n = std::size_t{opts.context} * pairs;
        auto upload = [&](float theta, float*& d_cos, float*& d_sin) {
            std::vector<float> hc(n), hs(n);
            ::strix::ops::rope::build_native_table(theta, pairs, 0U, opts.context,
                                                   ::strix::ops::rope::Round::bf16, hc.data(), hs.data());
            d_cos = alloc_ws<float>(n);
            d_sin = alloc_ws<float>(n);
            check_cuda(cudaMemcpyAsync(d_cos, hc.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream), "rope cos H2D");
            check_cuda(cudaMemcpyAsync(d_sin, hs.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream), "rope sin H2D");
        };
        upload(cfg.rope_theta_indexed, cos_idx, sin_idx);
        upload(cfg.rope_theta_sliding, cos_swa, sin_swa);
    }

    void build_screened_head() {
        screened_bf16.reset();
        screened_q8.reset();
        screened_head_on = false;
        const bool allow_screen = ::strix::envcfg::flag("STRIX_HY4_SCREENED_LM_HEAD", true);
        if (!allow_screen || !::strix::core::screened_head_plan::enabled()) return;
        const auto* out = scaffold->globals().output;
        if (!out || !out->data) return;
        namespace hs = ::strix::cuda::core::head_screened;
        namespace plan = ::strix::core::screened_head_plan;
        const unsigned lanes = std::min<unsigned>(max_head_rows, plan::kMaxLanes);
        const auto fmt = to_cc_format(*out);

        const std::uint64_t free_vram = query_free_vram_bytes();
        const std::uint64_t est_plane_bytes = (fmt == cc::WeightFormat::bf16)
            ? (std::uint64_t{cfg.vocab} * cfg.hidden * 2ULL)
            : (std::uint64_t{cfg.vocab} * cfg.hidden / 2ULL);
        const std::uint64_t est_scratch_bytes =
            static_cast<std::uint64_t>(plan::lanes_layout(cfg.vocab, hs::ResidentScreen::kCapacity, lanes).bytes);
        constexpr std::uint64_t kMinVramHeadroomBytes = 1ULL << 30U;
        if (free_vram < est_plane_bytes + est_scratch_bytes + kMinVramHeadroomBytes) return;

        try {
            if (fmt == cc::WeightFormat::q8_0) {
                if (cfg.hidden % 32U != 0U) return;
                const std::size_t q8_stride = std::size_t{cfg.hidden / 32U} * 34U;
                auto sc = std::make_unique<hs::ResidentQ8Screen>(
                    static_cast<const std::uint8_t*>(out->data), q8_stride, cfg.vocab, cfg.hidden,
                    0.0F, stream, plan::kQ8PlaneBits, lanes);
                if (sc && sc->usable()) {
                    ws_bytes += sc->device_bytes();
                    screened_q8 = std::move(sc);
                    screened_head_on = true;
                }
            } else if (fmt == cc::WeightFormat::bf16) {
                auto sc = std::make_unique<hs::ResidentScreen>(
                    static_cast<const std::uint16_t*>(out->data), cfg.vocab, cfg.hidden,
                    0.0F, stream, plan::plane_bits(), lanes);
                if (sc && sc->usable()) {
                    ws_bytes += sc->device_bytes();
                    screened_bf16 = std::move(sc);
                    screened_head_on = true;
                }
            }
        } catch (const std::exception&) {
            screened_bf16.reset();
            screened_q8.reset();
            screened_head_on = false;
        }
    }

    void build_q8_split_pack_cache() {
        q8_split_multi_cache.clear();
        q8_split_cache.clear();
        q8_split_arena.release();
        if (!q8_split_pack_enabled || !prefill_policy.q8_imma_enabled || d_pf_a8_codes == nullptr ||
            max_rows < prefill_policy.min_rows) {
            return;
        }
        struct CandGroup {
            std::array<const DeviceTensor*, 4> tws{};
            std::array<std::uint32_t, 4> rows{};
            std::uint32_t n = 0U;
            std::uint32_t total_rows = 0U;
            std::uint32_t width = 0U;
            std::uint64_t code_bytes = 0ULL;
            std::uint64_t scale_bytes = 0ULL;
            std::size_t order = 0U;
        };
        std::vector<CandGroup> cands;
        cands.reserve(static_cast<std::size_t>(active_layers) * 16U);
        std::unordered_map<const void*, std::size_t> seen;
        auto valid_q8_tensor = [](const DeviceTensor* tw, std::uint32_t rows, std::uint32_t width) noexcept -> bool {
            if (!tw || !tw->data || rows == 0U || width == 0U) return false;
            if (tw->encoding != TensorEncoding::q8_0 && tw->ggml_type != 8U) return false;
            if ((width % 64U) != 0U || (rows % 16U) != 0U) return false;
            const std::uint64_t raw_bytes =
                static_cast<std::uint64_t>(rows) * (static_cast<std::uint64_t>(width) / 32ULL) * 34ULL;
            return raw_bytes <= tw->byte_size;
        };
        auto add_single = [&](const DeviceTensor* tw, std::uint32_t rows, std::uint32_t width) {
            if (!valid_q8_tensor(tw, rows, width)) return;
            if (!seen.emplace(tw->data, cands.size()).second) return;
            CandGroup c{};
            c.tws[0] = tw;
            c.rows[0] = rows;
            c.n = 1U;
            c.total_rows = rows;
            c.width = width;
            c.code_bytes = q8a8::q8_split_code_bytes(rows, width);
            c.scale_bytes = q8a8::q8_split_scale_count(rows, width) * sizeof(std::uint16_t);
            c.order = cands.size();
            cands.push_back(c);
        };
        auto add_siblings = [&](const std::array<const DeviceTensor*, 4>& tws,
                                const std::array<std::uint32_t, 4>& rows,
                                std::uint32_t n, std::uint32_t width) {
            if (!q8_split_multi_enabled || n < 2U) {
                for (std::uint32_t i = 0U; i < n; ++i) add_single(tws[i], rows[i], width);
                return;
            }
            bool ok = true;
            std::uint32_t total = 0U;
            for (std::uint32_t i = 0U; i < n; ++i) {
                if (!valid_q8_tensor(tws[i], rows[i], width) || seen.find(tws[i]->data) != seen.end()) {
                    ok = false;
                    break;
                }
                for (std::uint32_t j = 0U; j < i; ++j) {
                    if (tws[i]->data == tws[j]->data) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                total += rows[i];
            }
            if (!ok) {
                for (std::uint32_t i = 0U; i < n; ++i) add_single(tws[i], rows[i], width);
                return;
            }
            CandGroup c{};
            c.tws = tws;
            c.rows = rows;
            c.n = n;
            c.total_rows = total;
            c.width = width;
            c.code_bytes = q8a8::q8_split_code_bytes(total, width);
            c.scale_bytes = q8a8::q8_split_scale_count(total, width) * sizeof(std::uint16_t);
            c.order = cands.size();
            for (std::uint32_t i = 0U; i < n; ++i) seen.emplace(tws[i]->data, c.order);
            cands.push_back(c);
        };

        const std::uint32_t qk = cfg.qk_head();
        const std::uint32_t kl = cfg.kv_lora;
        const std::uint32_t row_w = kl + cfg.qk_rope;
        const std::uint32_t vd = cfg.v_head;
        const std::uint32_t e_in = cfg.engram_heads() * cfg.engram_dim;
        const auto& layers = scaffold->layers();
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            const auto& lw = layers[l];
            const std::uint32_t H = lw.heads;
            if (lw.indexed) {
                add_siblings({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, lw.indexer_attn_k},
                             {H * vd, cfg.q_lora, row_w, cfg.index_dim}, 4U, cfg.hidden);
            } else {
                add_siblings({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, nullptr},
                             {H * vd, cfg.q_lora, row_w, 0U}, 3U, cfg.hidden);
            }
            add_single(lw.attn_output, cfg.hidden, H * vd);
            add_single(lw.attn_q_b, H * qk, cfg.q_lora);
            add_single(lw.attn_k_b, H * kl, cfg.qk_nope);
            add_single(lw.attn_v_b, H * vd, kl);
            if (lw.indexed) {
                add_single(lw.indexer_attn_q_b, cfg.index_heads * cfg.index_dim, cfg.q_lora);
                add_single(lw.indexer_proj, cfg.index_heads, cfg.hidden);
            }
            if (lw.dense) {
                add_siblings({lw.ffn_gate, lw.ffn_up, nullptr, nullptr},
                             {cfg.dense_ff, cfg.dense_ff, 0U, 0U}, 2U, cfg.hidden);
                add_single(lw.ffn_down, cfg.hidden, cfg.dense_ff);
            } else {
                add_siblings({lw.ffn_routed_down, lw.ffn_gate_shexp, lw.ffn_up_shexp, nullptr},
                             {cfg.latent, cfg.shared_ff, cfg.shared_ff, 0U}, 3U, cfg.hidden);
                add_single(lw.ffn_routed_up, cfg.hidden, cfg.latent);
                add_single(lw.ffn_down_shexp, cfg.hidden, cfg.shared_ff);
            }
            if (lw.has_engram && lw.engram_kv != nullptr) {
                add_single(lw.engram_kv, 5U * cfg.hidden, e_in);
            }
        }
        if (cands.empty()) return;

        // Prioritize largest GEMM groups first so even under tight VRAM headroom, the heaviest Q8_0 matrices get Q8SplitPack.
        std::sort(cands.begin(), cands.end(), [](const CandGroup& a, const CandGroup& b) {
            const std::uint64_t ea = static_cast<std::uint64_t>(a.total_rows) * a.width;
            const std::uint64_t eb = static_cast<std::uint64_t>(b.total_rows) * b.width;
            return (ea != eb) ? (ea > eb) : (a.order < b.order);
        });

        const std::uint64_t free_vram = query_free_vram_bytes();
        constexpr std::uint64_t kSplitPackHeadroomBytes = 1536ULL << 20U;  // 1.5 GiB headroom cushion
        if (free_vram <= kSplitPackHeadroomBytes) return;
        const std::uint64_t budget = free_vram - kSplitPackHeadroomBytes;

        std::vector<CandGroup> selected;
        std::vector<std::uint64_t> sizes;
        selected.reserve(cands.size());
        sizes.reserve(cands.size() * 2U);
        std::uint64_t used = 0ULL;
        constexpr std::uint64_t kAlign = 256ULL;
        auto align_up_256 = [](std::uint64_t n) noexcept -> std::uint64_t {
            return (n + (kAlign - 1ULL)) & ~(kAlign - 1ULL);
        };
        for (const auto& c : cands) {
            const std::uint64_t need = align_up_256(c.code_bytes) + align_up_256(c.scale_bytes);
            if (used + need > budget) continue;
            used += need;
            selected.push_back(c);
            sizes.push_back(c.code_bytes);
            sizes.push_back(c.scale_bytes);
        }
        // Under pressure keep the original Q8_0 prefill path and leave the
        // remaining memory for graph captures instead of a partial duplicate.
        if (scaffold->summary().nvfp4_dense_bytes && selected.size() != cands.size()) return;
        if (selected.empty()) return;

        try {
            const auto res = q8_split_arena.plan(sizes, 2ULL << 30U, kAlign);
            q8_split_arena.commit();
            q8_split_cache.reserve(selected.size() * 4U);
            q8_split_multi_cache.reserve(selected.size() * 2U);
            for (std::size_t i = 0U; i < selected.size(); ++i) {
                const auto& c = selected[i];
                auto* dst_codes = static_cast<std::int8_t*>(q8_split_arena.resolve(res[2U * i + 0U]));
                auto* dst_scales = static_cast<std::uint16_t*>(q8_split_arena.resolve(res[2U * i + 1U]));
                const std::size_t row_bytes = static_cast<std::size_t>(c.width / 32U) * 34U;
                const std::size_t groups_per_row = static_cast<std::size_t>(c.width / 32U);
                std::size_t row_off = 0U;
                for (std::uint32_t j = 0U; j < c.n; ++j) {
                    auto* sub_codes = dst_codes + row_off * c.width;
                    auto* sub_scales = dst_scales + row_off * groups_per_row;
                    check_cuda(q8a8::launch_q8_0_split_pack(static_cast<const std::uint8_t*>(c.tws[j]->data), row_bytes,
                                                            c.rows[j], c.width, sub_codes, sub_scales, stream),
                               "q8_0_split_pack init");
                    q8_split_cache.emplace(c.tws[j]->data, Q8SplitEntry{sub_codes, sub_scales, c.rows[j], c.width});
                    row_off += c.rows[j];
                }
                if (c.n >= 2U) {
                    Q8SplitMultiKey mk{};
                    mk.count = c.n;
                    for (std::uint32_t j = 0U; j < c.n; ++j) mk.weights[j] = c.tws[j]->data;
                    q8_split_multi_cache.emplace(mk, Q8SplitEntry{dst_codes, dst_scales, c.total_rows, c.width});
                }
            }
            ws_bytes += q8_split_arena.allocated_bytes();
        } catch (const std::exception&) {
            q8_split_multi_cache.clear();
            q8_split_cache.clear();
            q8_split_arena.release();
        }
    }

    void allocate_dfly() {
        df.share_to_idx.assign(active_layers, UINT32_MAX);
        if (!scaffold->has_dfly() || active_layers != cfg.layers) return;

        const auto& dw = *scaffold->dfly();
        const auto& geo = dw.geometry;
        if (!geo.attn_causal || !geo.attn_post_proj_norm) {
            throw std::runtime_error("hy4 cuda forward: DFly2 requires causal attention and post_proj_norm");
        }
        if (!geo.has_logit_correction) {
            throw std::runtime_error("hy4 cuda forward: CUDA DFly2 currently requires v4.1 logit_correction");
        }
        if (geo.layers == 0U || geo.layers > ::strix::spec::max_draft_layers ||
            geo.target_kv_layers.size() < geo.layers) {
            throw std::runtime_error("hy4 cuda forward: DFly2 draft layer count or KV-share map is invalid");
        }

        auto policy = geo.is_v41() ? ::strix::spec::hy4_dfly2_v41() : ::strix::spec::hy4_dfly2();
        policy.block = geo.block;
        policy.fill_token = geo.mask_id;
        policy.share_budget = geo.target_index_topk;
        policy.mask = geo.attn_causal ? ::strix::spec::BlockMask::causal : ::strix::spec::BlockMask::bidirectional;
        policy.fusion = geo.fuse012 ? ::strix::spec::Fusion::fuse012 : ::strix::spec::Fusion::slot0;
        policy.correction = geo.has_hidden_correction;
        policy.logit_correction = geo.has_logit_correction;
        policy.anchor_proposes = geo.sample_from_anchor;
        policy.prefix_in_block = policy.prefix_in_block && policy.mask == ::strix::spec::BlockMask::causal;
        policy.draft_layers = geo.layers;
        policy.target_layer_count = geo.layers;
        policy.target_layers = {};
        for (std::uint32_t i = 0U; i < geo.layers; ++i) {
            const std::uint32_t tl = geo.target_kv_layers[i];
            if (tl >= active_layers || cfg.indexed.at(tl) == 0U || cfg.heads.at(tl) != 32U) {
                throw std::runtime_error("hy4 cuda forward: DFly2 KV-share layer is not an indexed 32-head layer");
            }
            policy.target_layers[i] = static_cast<std::uint16_t>(tl);
            df.share[i] = tl;
            df.share_to_idx[tl] = i;
        }
        ::strix::spec::validate(policy);

        bc::BlockChainTraits traits{};
        traits.fusion = policy.fusion;
        traits.correction = bc::ChainCorrection::logit_low_rank;
        traits.anchor_proposes = geo.sample_from_anchor;
        traits.confidence_with_lc = geo.confidence_with_lc;
        traits.hidden = geo.hidden;
        traits.vocab = cfg.vocab;
        traits.candidates = 0U;  // Full-vocab fused LC argmax
        traits.lc_ff = geo.lc_ff;
        traits.lc_rank = geo.lc_rank;
        traits.lc_slots = geo.lc_slots;
        bc::validate(traits);

        const bool default_conf = ::strix::model_data::hy4_1_flash_int4::drafter::policy::block_confidence;
        df.policy = policy;
        df.traits = traits;
        df.layers = geo.layers;
        df.ff = geo.ff;
        df.fill = policy.fill_token;
        df.budget = policy.share_budget;
        df.full_lc = dw.full_lc;
        df.shared_base_head = dw.shared_base_head;
        df.int4_head = (dw.lm_head_int4 != nullptr);
        df.confidence = dw.has_confidence && ::strix::envcfg::flag("STRIX_HY4_DFLY_CONFIDENCE", default_conf);
        df.max_rows = std::min<std::uint32_t>(max_head_rows, 8U);
        df.max_k = bc::max_proposals_for_rows(df.traits, df.max_rows);

        const std::size_t H = cfg.hidden;
        const std::size_t R = df.max_rows;
        const std::size_t K = df.max_k;
        const std::size_t ffw = std::max<std::size_t>({std::size_t{df.ff}, H, std::size_t{df.traits.lc_ff}});

        df.prev_hidden = alloc_ws<float>(H);
        df.prev_hidden_backup = alloc_ws<float>(H);
        df.prev_pos = UINT32_MAX;
        df.prev_pos_backup = UINT32_MAX;
        df.can_rewind = false;

        const std::size_t sel_rows = std::size_t{df.layers} * df.sel_slots;
        df.sel_lists = alloc_ws<std::uint32_t>(sel_rows * gi::max_tokens(preset::indexer));
        df.sel_counts = alloc_ws<std::uint32_t>(sel_rows);
        df.sel_pos.assign(sel_rows, UINT32_MAX);

        df.x = alloc_ws<float>(R * H);
        df.y = alloc_ws<float>(K * H);
        df.cat = alloc_ws<float>(2U * H);
        df.eh = alloc_ws<float>(H);
        df.e = alloc_ws<float>(H);
        df.g = alloc_ws<float>(R * ffw);
        df.up = alloc_ws<float>(R * ffw);
        df.act = alloc_ws<float>(R * ffw);
        df.lc_lat = alloc_ws<float>(df.traits.lc_rank);
        df.lc_gh = alloc_ws<float>(K * df.traits.lc_ff);
        df.lc_uh = alloc_ws<float>(K * df.traits.lc_ff);
        df.conf_in = alloc_ws<float>(bc::confidence_width(df.traits));
        df.result = alloc_ws<DflyState::Result>(1U);
        df.conf_dev = df.result->confidence;
        df.block_toks_dev = d_decode->tokens;
        df.picks_dev = df.result->picks;
        df.status_dev = df.result->status;
        df.lc_partials = alloc_ws<::strix::head_argmax::Pick>(bcc::kFullLogitCorrMaxBlocks);

        df.top2_partials = alloc_ws<bcc::LcTop2Partial>(bcc::kFullLogitCorrMaxBlocks);
        df.result_pin = PinnedBuf(sizeof(DflyState::Result));

        if (graphs_enabled) {
            // Stages: 0 = embed+fusion, 1 + 3*i + {0,1,2} for each draft layer, 1 + 3*layers = post-trunk + LC chain.
            df.graphs.configure(3U * static_cast<std::size_t>(df.layers) + 2U, 32U);
        }
        if (whole_graphs_enabled) {
            df.whole_graphs.configure(1U, 128U);
        }

        const char* lc_tag = (dw.lc_out && dw.lc_out->encoding == TensorEncoding::int4_g128) ? "int4_g128"
                           : (dw.lc_out && dw.lc_out->encoding == TensorEncoding::q8_0) ? "q8_0" : "bf16";
        df.summary = std::string("dfly2 v4.1 ") + (dw.format == dfly::PackFormat::q8_0 ? "q8" : "bf16") +
                     (df.traits.fusion == ::strix::spec::Fusion::fuse012 ? " fuse012" : " slot0") +
                     " full-lc lc-out=" + lc_tag + " split-lc" +
                     (df.int4_head ? " int4-head"
                                   : (df.shared_base_head ? " shared-base-head" : " own-head")) +
                     (df.confidence ? " confidence" : "") +
                     (df.policy.prefix_in_block ? " hybrid" : "") +
                     (whole_graphs_enabled ? " whole-cuda-graphs" : (graphs_enabled ? " cuda-graphs" : "")) +
                     " block=" + std::to_string(df.policy.block) +
                     " layers=" + std::to_string(df.layers) +
                     " GiB=" + std::to_string(static_cast<double>(scaffold->summary().dfly_requested_bytes) / 1073741824.0);
        df.on = true;
    }

    void dfly_capture_hidden_device(const float* device_row, std::uint32_t position) {
        if (!df.on || device_row == nullptr) return;
        check_cuda(cudaMemcpyAsync(df.prev_hidden, device_row, std::size_t{cfg.hidden} * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream),
                   "dfly retain predecessor hidden");
        df.prev_pos = position;
    }

    void dfly_backup_predecessor() {
        if (!df.on) return;
        if (df.prev_pos != UINT32_MAX) {
            check_cuda(cudaMemcpyAsync(df.prev_hidden_backup, df.prev_hidden,
                                       std::size_t{cfg.hidden} * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "dfly backup predecessor");
        }
        df.prev_pos_backup = df.prev_pos;
    }

    bool dfly_room_check(std::uint64_t p, std::uint32_t R) const noexcept {
        const std::uint32_t min_rows = bc::min_block_rows(df.traits);
        if (!df.on || R < min_rows || R > df.max_rows || p == 0ULL || R > opts.context ||
            p > static_cast<std::uint64_t>(opts.context - R)) {
            return false;
        }
        if (df.prev_pos != static_cast<std::uint32_t>(p - 1ULL)) return false;
        const auto prev = static_cast<std::uint32_t>(p - 1ULL);
        if (gi::dense(preset::indexer, prev)) return true;
        const std::uint32_t slot = prev % df.sel_slots;
        for (std::uint32_t i = 0U; i < df.layers; ++i) {
            if (df.sel_pos[std::size_t{i} * df.sel_slots + slot] != prev) return false;
        }
        return true;
    }

    void run_dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out,
                        float* confidence, std::span<const std::uint32_t> prefix, DflyLcOptions lc) {
        if (!df.on) throw std::logic_error("hy4 cuda forward: dfly_block called without DFly2 loaded");
        if (confidence != nullptr && !df.confidence) {
            throw std::logic_error("hy4 cuda forward: confidence requested but DFly2 confidence head disabled");
        }
        const auto n = static_cast<std::uint32_t>(prefix.size());
        if (n != 0U && !df.policy.prefix_in_block) {
            throw std::invalid_argument("hy4 cuda forward: DFly2 policy does not accept prefix rows");
        }
        const std::uint32_t R = (k == 0U) ? 0U : ::strix::spec::rows_needed(df.policy, n, k);
        if (k == 0U || k > ::strix::spec::max_drafts(df.policy, n) || R > df.max_rows) {
            throw std::invalid_argument("hy4 cuda forward: DFly2 block rows outside max_rows");
        }
        if (k > df.traits.lc_slots || k > scaffold->dfly()->lc_slot_scale_host.size()) {
            throw std::invalid_argument("hy4 cuda forward: DFly2 proposals exceed logit_correction slots");
        }
        if (!dfly_room_check(p, R)) {
            throw std::invalid_argument("hy4 cuda forward: DFly2 block position or predecessor not ready");
        }

        const auto t0 = std::chrono::steady_clock::now();
        active_mma_min_rows = mma1_min_rows_cfg;
        active_prefill_decision = {};
        active_tm = nullptr;
        const auto& dw = *scaffold->dfly();
        const auto& gl = scaffold->globals();
        const std::uint32_t H = cfg.hidden;
        const std::uint32_t heads = 32U;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t rope = cfg.qk_rope;       // 64
        const std::uint32_t row_w = kl + rope;        // 576
        const std::uint32_t vd = cfg.v_head;          // 256
        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(qk));

        // 1. Async H2D of block token IDs [anchor, prefix..., fill...] and anchor/last-prefix token for LC slot 0.
        std::uint32_t h_btoks[i4::kMaxUnionRows];
        h_btoks[0] = anchor;
        for (std::uint32_t r = 0U; r < n; ++r) h_btoks[1U + r] = prefix[r];
        for (std::uint32_t r = 1U + n; r < R; ++r) h_btoks[r] = df.fill;
        upload_decode(p, {h_btoks, R}, false);
        const auto* h_anc = h_btoks + n;

        const bool want_conf = (confidence != nullptr);
        const bool pred_dense = gi::dense(preset::indexer, p - 1U);
        const auto* slot_img = slot_image(0U);
        const bool has_image = (slot_img != nullptr && p < slot_img->override_until);
        const bool top2 = lc.second != nullptr;
        const bool rescore = lc.device_ids != nullptr;
        if (top2 != (lc.gap != nullptr) || rescore != (lc.count != 0U) || lc.count > 64U || (rescore && top2))
            throw std::invalid_argument("invalid DFly2 LC outputs or shortlist");
        // Cached graphs bind the default head, output addresses and argmax.
        const bool graph_ok = !timing && !has_image && !top2 && !rescore;
        const bool use_dfly_whole = whole_graphs_enabled && graph_ok;

        const auto emb_w = make_dense_weight(gl.token_embd, H, cfg.vocab);
        const std::size_t row0_off = std::size_t{bc::proposal_row_offset(df.traits) + n} * H;
        const bool use_int4_head = (dw.lm_head_int4 != nullptr);
        const DeviceTensor* head_t = (dw.lm_head != nullptr) ? dw.lm_head : gl.output;
        const cc::DenseWeight head_w = use_int4_head ? cc::DenseWeight{} : make_dense_weight(head_t, H, cfg.vocab);
        if (rescore && (use_int4_head || head_w.format != cc::WeightFormat::bf16))
            throw std::invalid_argument("DFly2 shortlist requires a BF16 head");
        const cc::DenseArith head_arith =
            (dfly_lm_head_mma1_enabled && k >= 2U) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
        const bcc::LogitCorrWeightFormat lc_out_fmt = [&] {
            if (dw.lc_out->encoding == TensorEncoding::int4_g128 || dw.lc_out->ggml_type == dfly::kGgmlInt4G128)
                return bcc::LogitCorrWeightFormat::int4_g128;
            if (dw.lc_out->encoding == TensorEncoding::q8_0 || dw.lc_out->ggml_type == dfly::kGgmlQ8_0)
                return bcc::LogitCorrWeightFormat::q8_0;
            return bcc::LogitCorrWeightFormat::bf16;
        }();
        const bool split_q8 = (dw.lc_gate_e->encoding == TensorEncoding::q8_0 || dw.lc_gate_e->ggml_type == 8U) &&
                              (dw.lc_up_e->encoding == TensorEncoding::q8_0 || dw.lc_up_e->ggml_type == 8U);
        const std::uint32_t conf_width = bc::confidence_width(df.traits);
        const cc::DenseWeight conf_w = want_conf
            ? make_dense_weight(dw.confidence_weight, conf_width, 1U)
            : cc::DenseWeight{};

        auto emit_stage0 = [&] {
            check_cuda(cc::embedding_rows(emb_w, df.block_toks_dev, df.x, R, stream), "dfly emb");
            if (emb_w.format != cc::WeightFormat::bf16) {
                check_cuda(mla::enqueue_bf16_round_bias(df.x, nullptr, R, H, stream), "dfly emb bf16");
            }
            if (has_image) {
                splice_image_embeddings_range(slot_img, &anchor, p, 1U, df.x, 0U);
            }
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.x, H, static_cast<const float*>(dw.enorm->data),
                           df.cat, H, 1U, H, cfg.rms_eps, stream),
                       "dfly enorm");
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.prev_hidden, H, static_cast<const float*>(dw.hnorm->data),
                           df.cat + H, H, 1U, H, cfg.rms_eps, stream),
                       "dfly hnorm");
            linear_q8_single(dw.eh_proj, df.cat, df.eh, 2U * H, H, 1U, true);
            if (df.traits.fusion == ::strix::spec::Fusion::fuse012) {
                // Gate the anchor and first two masks, skipping lexical prefix rows.
                const std::uint32_t fslots = bc::fusion_slots(df.traits, R - n);
                check_cuda(bcc::enqueue_fuse_slots_bf16(
                               df.x, df.eh,
                               static_cast<const float*>(dw.fusion_gate0->data),
                               static_cast<const float*>(dw.fusion_gate1->data),
                               static_cast<const float*>(dw.fusion_gate2->data),
                               H, n == 0U ? fslots : 1U, stream),
                           "dfly fuse012");
                if (n != 0U && fslots > 1U) {
                    check_cuda(bcc::enqueue_fuse_slots_bf16(
                                   df.x + std::size_t{n + 1U} * H, df.eh,
                                   static_cast<const float*>(dw.fusion_gate1->data),
                                   static_cast<const float*>(dw.fusion_gate2->data), nullptr,
                                   H, fslots - 1U, stream),
                               "dfly fuse012 masks");
                }
            } else {
                check_cuda(mla::enqueue_add_bf16(df.x, df.eh, df.x, H, stream), "dfly slot0 fuse");
            }
        };

        auto emit_layer_a = [&](std::uint32_t layer_idx) {
            const auto& dl = dw.layers[layer_idx];
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.x, H, static_cast<const float*>(dl.attn_norm->data),
                           xn, H, R, H, cfg.rms_eps, stream),
                       "dfly attn_norm");
            linear_q8_multi({dl.attn_gate, dl.attn_q_a, dl.attn_kv_a_mqa, nullptr},
                            {gate, qa, ckv, nullptr},
                            {heads * vd, cfg.q_lora, row_w, 0U}, 3U, xn, H, R, true);
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           qa, cfg.q_lora, static_cast<const float*>(dl.attn_q_a_norm->data),
                           qa, cfg.q_lora, R, cfg.q_lora, cfg.rms_eps, stream),
                       "dfly q_a_norm");
            linear_q8_single(dl.attn_q_b, qa, qv, cfg.q_lora, heads * qk, R, true);
        };

        auto emit_layer_b = [&](std::uint32_t layer_idx) {
            const auto& dl = dw.layers[layer_idx];
            absorb_q8_bf16(dl.attn_k_b, R, heads);
        };

        auto emit_layer_c = [&](std::uint32_t layer_idx) {
            const auto& dl = dw.layers[layer_idx];
            check_cuda(mla::enqueue_head_q8_linear_f32(
                           static_cast<const std::uint8_t*>(dl.attn_v_b->data), o_lat, o,
                           R, heads, kl, vd, heads * kl, kl, heads * vd, vd, true, stream),
                       "dfly v_b expand");
            check_cuda(mla::enqueue_sigmoid_gate_bf16(o, gate, o, std::size_t{R} * heads * vd, stream),
                       "dfly sigmoid gate");
            linear_q8_single(dl.attn_output, o, f, heads * vd, H, R, true);
            if (dl.post_attention_norm != nullptr) {
                check_cuda(mla::enqueue_rmsnorm_bf16_double(
                               f, H, static_cast<const float*>(dl.post_attention_norm->data),
                               f, H, R, H, cfg.rms_eps, stream),
                           "dfly post_attn_norm");
            }
            check_cuda(mla::enqueue_add_bf16(df.x, f, df.x, std::size_t{R} * H, stream), "dfly attn resid");

            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.x, H, static_cast<const float*>(dl.ffn_norm->data),
                           xn, H, R, H, cfg.rms_eps, stream),
                       "dfly ffn_norm");
            linear_q8_multi({dl.ffn_gate, dl.ffn_up, nullptr, nullptr},
                            {df.g, df.up, nullptr, nullptr},
                            {df.ff, df.ff, 0U, 0U}, 2U, xn, H, R, true);
            check_cuda(mla::enqueue_swiglu_bf16(df.g, df.up, df.act, std::size_t{R} * df.ff,
                                                ::strix::ops::glu::no_clamp, stream),
                       "dfly swiglu");
            linear_q8_single(dl.ffn_down, df.act, f, df.ff, H, R, true);
            check_cuda(mla::enqueue_add_bf16(df.x, f, df.x, std::size_t{R} * H, stream), "dfly ffn resid");
        };

        auto emit_final_stage = [&] {
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.x + row0_off, H, static_cast<const float*>(dw.final_norm->data),
                           df.y, H, k, H, cfg.rms_eps, stream),
                       "dfly final_norm");
            // Shortlist rescoring computes the base dot itself.
            if (!rescore && use_int4_head) {
                check_cuda(i4::enqueue_linear_rows(
                               static_cast<const std::uint8_t*>(dw.lm_head_int4->data),
                               df.y, d_logits, k, H, cfg.vocab, stream),
                           "dfly lm_head int4_g128");
            } else if (!rescore) {
                check_cuda(cc::dense_rows(head_w, df.y, d_logits, k, nullptr, stream, head_arith), "dfly lm_head");
            }

            // Batch hidden-half W_h @ lc_hnorm(y_0..y_{k-1}) ONCE for all k slots (FP32 unrounded).
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           df.y, H, static_cast<const float*>(dw.lc_hnorm->data),
                           xn, H, k, H, cfg.rms_eps, stream),
                       "dfly lc_hnorm");
            linear_q8_multi({dw.lc_gate_h, dw.lc_up_h, nullptr, nullptr},
                            {df.lc_gh, df.lc_uh, nullptr, nullptr},
                            {df.traits.lc_ff, df.traits.lc_ff, 0U, 0U}, 2U, xn, H, k, false);

            // Autoregressive k-slot LC chain entirely on device (zero host syncs, L2-resident W_e, full-vocab int4 lc_out!).
            for (std::uint32_t j = 0U; j < k; ++j) {
                const float* yj = df.y + std::size_t{j} * H;
                const float slot_scale = dw.lc_slot_scale_host.at(j);
                const std::uint32_t* tok_dev = (j == 0U) ? df.block_toks_dev + n : (df.picks_dev + (j - 1U));
                check_cuda(cc::embedding_rows(emb_w, tok_dev, df.e, 1U, stream), "dfly lc emb");
                if (emb_w.format != cc::WeightFormat::bf16) {
                    check_cuda(mla::enqueue_bf16_round_bias(df.e, nullptr, 1U, H, stream), "dfly lc emb bf16");
                }
                if (j == 0U && has_image) {
                    splice_image_embeddings_range(slot_img, h_anc, p + n, 1U, df.e, 1U);
                }
                check_cuda(mla::enqueue_rmsnorm_bf16_double(
                               df.e, H, static_cast<const float*>(dw.lc_enorm->data),
                               df.cat, H, 1U, H, cfg.rms_eps, stream),
                           "dfly lc_enorm");

                const float* gh_bias = df.lc_gh + std::size_t{j} * df.traits.lc_ff;
                const float* uh_bias = df.lc_uh + std::size_t{j} * df.traits.lc_ff;
                if (split_q8) {
                    mla::Q8MultiDesc d{};
                    d.w[0] = static_cast<const std::uint8_t*>(dw.lc_gate_e->data);
                    d.bias[0] = gh_bias;
                    d.y[0] = df.g;
                    d.out[0] = df.traits.lc_ff;
                    d.w[1] = static_cast<const std::uint8_t*>(dw.lc_up_e->data);
                    d.bias[1] = uh_bias;
                    d.y[1] = df.up;
                    d.out[1] = df.traits.lc_ff;
                    d.n = 2U;
                    d.round_bf16 = true;
                    check_cuda(enqueue_q8(d, df.cat, H, 1U), "dfly lc W_e multi");
                } else {
                    linear_q8_single(dw.lc_gate_e, df.cat, df.g, H, df.traits.lc_ff, 1U, true, gh_bias);
                    linear_q8_single(dw.lc_up_e, df.cat, df.up, H, df.traits.lc_ff, 1U, true, uh_bias);
                }
                check_cuda(mla::enqueue_swiglu_bf16(df.g, df.up, df.act, df.traits.lc_ff,
                                                    ::strix::ops::glu::no_clamp, stream),
                           "dfly lc swiglu");
                linear_q8_single(dw.lc_down, df.act, df.lc_lat, df.traits.lc_ff, df.traits.lc_rank, 1U, true);

                if (want_conf) {
                    if (df.traits.confidence_with_lc) {
                        check_cuda(bcc::enqueue_concat_scaled_bf16(
                                       yj, df.lc_lat, slot_scale, H, df.traits.lc_rank, df.conf_in, stream),
                                   "dfly conf concat");
                        check_cuda(cc::dense_rows(conf_w, df.conf_in, df.conf_dev + j, 1U, nullptr, stream,
                                                  cc::DenseArith::fp32),
                                   "dfly conf dot");
                    } else {
                        check_cuda(cc::dense_rows(conf_w, yj, df.conf_dev + j, 1U, nullptr, stream,
                                                  cc::DenseArith::fp32),
                                   "dfly conf dot");
                    }
                }

                const auto* weights = static_cast<const std::uint8_t*>(dw.lc_out->data);
                if (rescore) {
                    check_cuda(bcc::enqueue_rescore_top64_lc(
                                   lc.device_ids + j * lc.count, static_cast<const std::uint16_t*>(head_t->data),
                                   yj, weights, lc_out_fmt, df.lc_lat, slot_scale, cfg.vocab, H, df.traits.lc_rank,
                                   lc.count, df.lc_partials, df.picks_dev + j, df.status_dev + j, stream),
                               "dfly rescore_top64_lc");
                    continue;
                }
                if (top2) {
                    check_cuda(bcc::enqueue_full_vocab_lc_top2(
                                   d_logits + std::size_t{j} * cfg.vocab, weights, lc_out_fmt,
                                   df.lc_lat, slot_scale, cfg.vocab, df.traits.lc_rank, df.top2_partials,
                                   df.picks_dev + j, df.result->second + j, df.result->gap + j,
                                   df.status_dev + j, stream),
                               "dfly full_vocab_lc_top2");
                    continue;
                }
                check_cuda(bcc::enqueue_full_vocab_lc_argmax(
                               d_logits + std::size_t{j} * cfg.vocab,
                               static_cast<const std::uint8_t*>(dw.lc_out->data), lc_out_fmt,
                               df.lc_lat, slot_scale, cfg.vocab, df.traits.lc_rank,
                               df.lc_partials, df.picks_dev + j, df.status_dev + j, stream),
                           "dfly full_vocab_lc_argmax");
            }
        };

        if (use_dfly_whole) {
            // Whole-span d_pos0 DFly2 CUDA Graph: collapses all 17 stages + 25 eager launches into 1 single graph!
            const std::uint32_t end_kv = p + R;
            std::uint32_t dfly_bucket = 5U;
            std::uint32_t dfly_split_max_kv = kMaxMlaSplits * 64U;
            if (!pred_dense) {
                dfly_bucket = 0U;
                dfly_split_max_kv = gi::max_tokens(preset::indexer) + R;
            } else if (end_kv <= 64U) {
                dfly_bucket = 1U;
                dfly_split_max_kv = 64U;
            } else if (end_kv <= 256U) {
                dfly_bucket = 2U;
                dfly_split_max_kv = 256U;
            } else if (end_kv <= 512U) {
                dfly_bucket = 3U;
                dfly_split_max_kv = 512U;
            } else if (end_kv <= 1024U) {
                dfly_bucket = 4U;
                dfly_split_max_kv = 1024U;
            }
            auto* wg = df.whole_graphs.find_or_create(DflyState::DflyWholeGraphKey{k, n, dfly_bucket, want_conf});
            SegmentedGraphPool<DflyState::DflyWholeGraphKey>::run_stage(wg, 0U, stream, [&] {
                emit_stage0();
                for (std::uint32_t i = 0U; i < df.layers; ++i) {
                    const auto& dl = dw.layers[i];
                    const std::uint32_t share_l = df.share[i];
                    emit_layer_a(i);
                    check_cuda(mla::enqueue_rope_interleaved_bf16(
                                   qv, R, heads, heads * qk, qk, cfg.qk_nope, rope / 2U,
                                   cos_idx, sin_idx, 0U, nullptr, stream, d_pos0, qt, heads * row_w, row_w, kl),
                               "dfly dpos0 q rope");
                    check_cuda(mla::enqueue_ckv_norm_rope_store_bf16(
                                   ckv, static_cast<const float*>(dl.attn_kv_a_norm->data), latent[share_l], R, kl, cfg.rms_eps,
                                   rope / 2U, cos_idx, sin_idx, 0U, 0U, stream, d_pos0),
                               "ckv norm rope store");
                    emit_layer_b(i);
                    mla::MlaAttentionParams ap{};
                    ap.qt = qt;
                    ap.latent = latent[share_l];
                    ap.sinks = static_cast<const float*>(dl.attn_sinks->data);
                    ap.out = o_lat;
                    ap.split_m = split_m;
                    ap.split_l = split_l;
                    ap.split_o = split_o;
                    ap.rows = R;
                    ap.heads = heads;
                    ap.pos0 = 0U;
                    ap.window = 0U;
                    ap.max_splits = kMaxMlaSplits;
                    ap.scale = attn_scale;
                    ap.d_pos0 = d_pos0;
                    ap.split_max_kv = dfly_split_max_kv;
                    if (!pred_dense) {
                        const auto stride = gi::max_tokens(preset::indexer);
                        const auto base = std::size_t{i} * df.sel_slots;
                        check_cuda(mla::enqueue_selection_ring(
                                       df.sel_lists + base * stride, df.sel_counts + base, ilist, list_n,
                                       1U, stride, df.sel_slots, d_pos0, true, stream),
                                   "dfly gather predecessor");
                        ap.sparse_lists = ilist;
                        ap.sparse_counts = list_n;
                        ap.list_stride = stride;
                        ap.shared_sparse_list = true;
                    }
                    check_cuda(mla::enqueue_mla_attention(ap, stream), "dfly dpos0 mla attention");
                    emit_layer_c(i);
                }
                emit_final_stage();
            });
        } else {
            auto* g_entry = (graphs_enabled && graph_ok)
                ? df.graphs.find_or_create(DflyState::DflyGraphKey{k, n, want_conf})
                : nullptr;
            auto run_stage = [&](std::size_t idx, auto&& fn) {
                SegmentedGraphPool<DflyState::DflyGraphKey>::run_stage(g_entry, idx, stream, fn);
            };

            // 2. Stage 0: Embedding + MTP Fusion (fuse012 / slot0).
            run_stage(0U, emit_stage0);

            // 3. 5 DFly2 DSA draft layers sharing target KV caches of layers {25, 29, 33, 37, 41}.
            const std::uint32_t sel_slot = (p - 1U) % df.sel_slots;
            for (std::uint32_t i = 0U; i < df.layers; ++i) {
                const auto& dl = dw.layers[i];
                const std::uint32_t share_l = df.share[i];
                const std::size_t base_stage = 1U + 3U * static_cast<std::size_t>(i);

                run_stage(base_stage + 0U, [&] { emit_layer_a(i); });

                // Position-dependent RoPE + shared KV latent store at p .. p + R - 1.
                const auto [df_cos_idx, df_sin_idx] = rope_tables_for_slot(0U, true, p, p + R);
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               qv, R, heads, heads * qk, qk, cfg.qk_nope, rope / 2U, df_cos_idx, df_sin_idx, p, nullptr,
                               stream, nullptr, qt, heads * row_w, row_w, kl),
                           "dfly q rope");
                check_cuda(mla::enqueue_ckv_norm_rope_store_bf16(
                               ckv, static_cast<const float*>(dl.attn_kv_a_norm->data), latent[share_l], R, kl, cfg.rms_eps,
                               rope / 2U, df_cos_idx, df_sin_idx, p, 0U, stream),
                           "ckv norm rope store");

                run_stage(base_stage + 1U, [&] { emit_layer_b(i); });

                // Position-dependent MLA attention (dense causal for p-1 < 2048, shared predecessor sparse list + causal suffix for p-1 >= 2048).
                mla::MlaAttentionParams ap{};
                ap.qt = qt;
                ap.latent = latent[share_l];
                ap.sinks = static_cast<const float*>(dl.attn_sinks->data);
                ap.out = o_lat;
                ap.split_m = split_m;
                ap.split_l = split_l;
                ap.split_o = split_o;
                ap.rows = R;
                ap.heads = heads;
                ap.pos0 = p;
                ap.window = 0U;
                ap.max_splits = kMaxMlaSplits;
                ap.scale = attn_scale;
                if (!pred_dense) {
                    const std::size_t sel_row = std::size_t{i} * df.sel_slots + sel_slot;
                    ap.sparse_lists = df.sel_lists + sel_row * gi::max_tokens(preset::indexer);
                    ap.sparse_counts = df.sel_counts + sel_row;
                    ap.list_stride = gi::max_tokens(preset::indexer);
                    ap.shared_sparse_list = true;
                }
                check_cuda(mla::enqueue_mla_attention(ap, stream), "dfly mla attention");

                run_stage(base_stage + 2U, [&] { emit_layer_c(i); });
            }

            // 4. Final Stage: final_norm + shared base LM head + batched W_h + k-slot autoregressive full-vocab LC + confidence!
            const std::size_t post_stage = 1U + 3U * static_cast<std::size_t>(df.layers);
            run_stage(post_stage, emit_final_stage);
        }

        // 5. Async D2H of k drafted token IDs + status + optional confidence, then single sync.
        auto* result = df.result_pin.as<DflyState::Result>();
        const auto* h_picks = result->picks;
        const auto* h_status = result->status;
        const auto* h_conf = result->confidence;
        const auto bytes = top2 ? sizeof(*result) : (want_conf ? offsetof(DflyState::Result, second)
                                                              : offsetof(DflyState::Result, confidence));
        check_cuda(cudaMemcpyAsync(result, df.result, bytes, cudaMemcpyDeviceToHost, stream), "dfly results D2H");
        check_cuda(cudaStreamSynchronize(stream), "dfly block sync");

        for (std::uint32_t j = 0U; j < k; ++j) {
            if (h_status[j] != 0U) {
                throw std::runtime_error("hy4 cuda forward: invalid candidate or non-finite LC scores in DFly2");
            }
            out[j] = h_picks[j];
            if (top2) {
                lc.second[j] = result->second[j];
                lc.gap[j] = result->gap[j];
            }
        }
        if (want_conf) {
            for (std::uint32_t j = 0U; j < k; ++j) {
                confidence[j] = bc::confidence_probability(h_conf[j], dw.confidence_bias);
            }
        }
        ++df.blocks;
        df.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- Dense linear dispatch helpers -----------------------------------------------------------------------------

    cudaError_t enqueue_q8(const mla::Q8MultiDesc& d, const float* x, std::uint32_t width, std::uint32_t rows) {
        // Packing is opportunistic. Keep the raw launch intact on any segment miss.
        if (rows >= 1U && rows <= 8U && !q8_split_cache.empty()) {
            mla::Q8SplitMultiDesc packed{};
            packed.n = d.n;
            packed.round_bf16 = d.round_bf16;
            for (std::uint32_t i = 0; i < d.n; ++i) {
                const auto it = q8_split_cache.find(d.w[i]);
                if (it == q8_split_cache.end() || it->second.rows != d.out[i] || it->second.width != width)
                    return mla::enqueue_q8_linear_f32_multi(d, x, width, rows, stream);
                packed.w[i] = {it->second.codes, it->second.scales};
                packed.bias[i] = d.bias[i];
                packed.y[i] = d.y[i];
                packed.out[i] = d.out[i];
            }
            return mla::enqueue_q8_linear_f32_multi(packed, x, width, rows, stream);
        }
        return mla::enqueue_q8_linear_f32_multi(d, x, width, rows, stream);
    }

    void dense_rows_batched(const cc::DenseWeight& w, const float* x, float* y,
                            std::uint32_t R, cc::DenseArith arith, const char* what) {
        for (std::uint32_t off = 0U; off < R; off += cc::kMaxRows) {
            const std::uint32_t n = std::min<std::uint32_t>(R - off, cc::kMaxRows);
            check_cuda(cc::dense_rows(w, x + std::size_t{off} * w.in, y + std::size_t{off} * w.out,
                                      n, nullptr, stream, arith),
                       what);
        }
    }

    void dense_rows_multi_batched(const cc::DenseWeight* ws, float* const* ys, std::uint32_t count,
                                  const float* x, std::uint32_t R, cc::DenseArith arith, const char* what) {
        for (std::uint32_t off = 0U; off < R; off += cc::kMaxRows) {
            const std::uint32_t n = std::min<std::uint32_t>(R - off, cc::kMaxRows);
            float* yp[4]{};
            for (std::uint32_t i = 0U; i < count; ++i) {
                yp[i] = ys[i] + std::size_t{off} * ws[i].out;
            }
            check_cuda(cc::dense_rows_multi(ws, yp, static_cast<int>(count),
                                            x + std::size_t{off} * ws[0].in, n, nullptr, stream, arith),
                       what);
        }
    }

    // Returns true only when the gated A8 epilogue replaced the float store.
    bool q8_imma_project(const std::uint8_t* q8_w, const float* bias, std::uint32_t total_out, std::uint32_t width,
                         std::uint32_t per_group, std::int8_t* codes, float* deltas,
                         std::uint32_t R, std::uint32_t x_stride, float* y, std::uint32_t out_stride,
                         bool round_bf16, q8a8::SigmoidGateA8 gated = {}) {
        if (!q8_split_cache.empty() && (width % 64U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(codes) & 15U) == 0U) &&
            (per_group == total_out || ((per_group % 64U) == 0U && (total_out % per_group) == 0U))) {
            if (const auto it = q8_split_cache.find(q8_w);
                it != q8_split_cache.end() && it->second.rows == total_out && it->second.width == width) {
                q8a8::SplitQ8A8GemmDesc sd{};
                sd.w_codes = it->second.codes;
                sd.w_scales = it->second.scales;
                sd.bias = bias;
                sd.count = total_out;
                sd.per_group = per_group;
                sd.width = width;
                sd.codes = codes;
                sd.deltas = deltas;
                sd.rows = R;
                sd.x_stride = x_stride;
                sd.gate_a8 = gated;
                sd.out = gated.gate ? nullptr : y;
                sd.out_stride = out_stride;
                sd.round_bf16 = round_bf16;
                check_cuda(q8a8::launch_q8_0_split_a8_gemm_prefill(sd, stream), "prefill q8_0_split_a8_gemm");
                return gated.gate != nullptr;
            }
        }
        const auto dispatch = ::strix::exec::select_q8_a8_imma_dispatch(
            width, total_out, per_group,
            reinterpret_cast<std::uintptr_t>(q8_w),
            reinterpret_cast<std::uintptr_t>(codes));
        if (dispatch == ::strix::exec::Q8A8ImmaDispatch::raw_gemm64) {
            const std::size_t row_bytes =
                std::size_t{width / ::strix::exec::kPrefillA8GroupSize} * ::strix::exec::kPrefillQ8BlockBytes;
            q8a8::RawQ8A8GemmDesc gd{};
            gd.weight = q8_w;
            gd.bias = bias;
            gd.weight_row_bytes = row_bytes;
            gd.count = total_out;
            gd.per_group = per_group;
            gd.width = width;
            gd.codes = codes;
            gd.deltas = deltas;
            gd.rows = R;
            gd.x_stride = x_stride;
            gd.out = y;
            gd.out_stride = out_stride;
            gd.round_bf16 = round_bf16;
            check_cuda(q8a8::launch_q8_0_a8_gemm_prefill(gd, stream), "prefill q8_0_a8_gemm64");
            return false;
        }
        q8a8::enqueue_q8_tiled_repack(q8_w, d_q8_tiled_codes, d_q8_tiled_scales, total_out, width, stream);
        q8a8::Q8A8View v{};
        v.tiled.codes = d_q8_tiled_codes;
        v.tiled.scales = d_q8_tiled_scales;
        v.tiled.rows = total_out;
        v.tiled.width = width;
        v.split = 1U;
        v.first = 0U;
        v.count = total_out;
        v.per_group = per_group;
        v.k_offset = 0U;
        v.width = width;
        v.x.codes = codes;
        v.x.deltas = deltas;
        v.x.sums = nullptr;
        v.x.rows = R;
        v.x.width = x_stride;
        v.x.stride = x_stride;
        v.out = y;
        v.out_stride = out_stride;
        v.accumulate = false;
        v.pdl = false;
        v.k_halves = 1U;
        ::strix::cuda::core::DensePlan plan{};
        plan.count = total_out;
        plan.width = width;
        plan.rows = R;
        plan.mode = (R <= 8U) ? ::strix::cuda::core::DenseMode::decode : ::strix::cuda::core::DenseMode::prefill;
        plan.stream = stream;
        q8a8::enqueue_q8_0_a8_tiled(v, plan);
        if (round_bf16 || bias != nullptr) {
            check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, total_out, stream), "prefill imma bf16_round_bias");
        }
        return false;
    }

    [[nodiscard]] bool can_prefill_linear_a8(std::uint32_t R, std::uint32_t in_cols) const noexcept {
        return !nvfp4_decode && a8_producer_fusion_enabled && active_prefill_decision.q8_a8_imma &&
               d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr && R > 0U &&
               (in_cols % 32U) == 0U &&
               static_cast<std::size_t>(R) * static_cast<std::size_t>(in_cols) <= pf_a8_max_elems;
    }

    [[nodiscard]] bool can_prefill_linear_q8_single(const DeviceTensor* tw, std::uint32_t R,
                                                    std::uint32_t in_cols, std::uint32_t out_rows) const noexcept {
        return !nvfp4_decode && tw != nullptr && (tw->encoding == TensorEncoding::q8_0 || tw->ggml_type == 8U) &&
               d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr &&
               ::strix::exec::admit_q8_a8_imma_linear(
                   active_prefill_decision, R, in_cols, out_rows, pf_a8_max_elems, q8_tiled_max_elems);
    }

    [[nodiscard]] bool can_prefill_head_q8_imma(std::uint32_t R, std::uint32_t heads,
                                                std::uint32_t head_in, std::uint32_t head_out) const noexcept {
        return d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr &&
               ::strix::exec::admit_q8_a8_imma_grouped(
                   active_prefill_decision, R, heads, head_in, head_out, pf_a8_max_elems, q8_tiled_max_elems);
    }

    [[nodiscard]] bool can_direct_bf16_qt(const Hy4CudaLayerWeights& lw, std::uint32_t R) const noexcept {
        if (!a8_producer_fusion_enabled || lw.attn_k_b == nullptr || lw.attn_k_b->data == nullptr) return false;
        const std::uint32_t H = lw.heads;
        const std::uint32_t kl = cfg.kv_lora;
        const std::uint32_t nope = cfg.qk_nope;
        if (!can_prefill_head_q8_imma(R, H, nope, kl)) return false;
        if ((nope % 64U) != 0U || (kl % 64U) != 0U || ((reinterpret_cast<std::uintptr_t>(d_pf_a8_codes) & 15U) != 0U)) {
            return false;
        }
        const auto* q8_w = static_cast<const std::uint8_t*>(lw.attn_k_b->data);
        if (const auto it = q8_split_cache.find(q8_w);
            it != q8_split_cache.end() && it->second.rows == H * kl && it->second.width == nope) {
            return true;
        }
        return ::strix::exec::select_q8_a8_imma_dispatch(
                   nope, H * kl, kl,
                   reinterpret_cast<std::uintptr_t>(q8_w),
                   reinterpret_cast<std::uintptr_t>(d_pf_a8_codes)) == ::strix::exec::Q8A8ImmaDispatch::raw_gemm64;
    }

    void q8_imma_project_bf16(const std::uint8_t* q8_w, std::uint32_t total_out, std::uint32_t width,
                              std::uint32_t per_group, std::int8_t* codes, float* deltas,
                              std::uint32_t R, std::uint32_t x_stride, std::uint16_t* y_bf16,
                              std::uint32_t out_stride, std::uint32_t out_group_stride) {
        if (!q8_split_cache.empty() && (width % 64U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(codes) & 15U) == 0U) &&
            (per_group == total_out || ((per_group % 64U) == 0U && (total_out % per_group) == 0U))) {
            if (const auto it = q8_split_cache.find(q8_w);
                it != q8_split_cache.end() && it->second.rows == total_out && it->second.width == width) {
                q8a8::SplitQ8A8GemmDesc sd{};
                sd.w_codes = it->second.codes;
                sd.w_scales = it->second.scales;
                sd.count = total_out;
                sd.per_group = per_group;
                sd.width = width;
                sd.codes = codes;
                sd.deltas = deltas;
                sd.rows = R;
                sd.x_stride = x_stride;
                sd.out_bf16 = y_bf16;
                sd.out_stride = out_stride;
                sd.out_group_stride = out_group_stride;
                sd.round_bf16 = true;
                check_cuda(q8a8::launch_q8_0_split_a8_gemm_prefill(sd, stream), "prefill q8_0_split_a8_gemm_bf16");
                return;
            }
        }
        const std::size_t row_bytes =
            std::size_t{width / ::strix::exec::kPrefillA8GroupSize} * ::strix::exec::kPrefillQ8BlockBytes;
        q8a8::RawQ8A8GemmDesc gd{};
        gd.weight = q8_w;
        gd.weight_row_bytes = row_bytes;
        gd.count = total_out;
        gd.per_group = per_group;
        gd.width = width;
        gd.codes = codes;
        gd.deltas = deltas;
        gd.rows = R;
        gd.x_stride = x_stride;
        gd.out_bf16 = y_bf16;
        gd.out_stride = out_stride;
        gd.out_group_stride = out_group_stride;
        gd.round_bf16 = true;
        check_cuda(q8a8::launch_q8_0_a8_gemm_prefill(gd, stream), "prefill q8_0_a8_gemm64_bf16");
    }

    static cc::DenseWeight compact_weight(const DeviceTensor* t, std::uint32_t in, std::uint32_t out) {
        if (t->dims[0] != in || t->dims[1] != out) throw std::runtime_error("Hy4 NVFP4 shape: " + t->name);
        return {t->nvfp4_data, cc::WeightFormat::nvfp4, out, in, t->nvfp4_scale, t->nvfp4_splits};
    }

    bool linear_q8_single(const DeviceTensor* tw, const float* x, float* y,
                          std::uint32_t in_cols, std::uint32_t out_rows, std::uint32_t R,
                          bool round_bf16, const float* bias = nullptr,
                          bool x_a8_ready = false, std::size_t a8_row_offset = 0U,
                          q8a8::SigmoidGateA8 gated = {}) {
        if (nvfp4_decode && tw->nvfp4_data) {
            const auto w = compact_weight(tw, in_cols, out_rows);
            if (inline_round && R <= 8U && (round_bf16 || bias)) {
                const cc::Nvfp4Job job{w, y, nullptr};
                check_cuda(cc::nvfp4_dense_rows_round(&job, 1, x, R, bias, stream), "Hy4 NVFP4 round bias");
                return false;
            }
            check_cuda(cc::nvfp4_dense_rows(w, x, y, R, nullptr, stream),
                       "Hy4 NVFP4 dense");
            if (round_bf16 || bias)
                check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, out_rows, stream), "NVFP4 round bias");
            return false;  // No A8 activation was produced.
        }
        if (tw->encoding == TensorEncoding::q8_0 || tw->ggml_type == 8U) {
            if (d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr &&
                ::strix::exec::admit_q8_a8_imma_linear(
                    active_prefill_decision, R, in_cols, out_rows, pf_a8_max_elems, q8_tiled_max_elems)) {
                std::int8_t* c_ptr = gated.codes ? gated.codes : d_pf_a8_codes;
                float* d_ptr = gated.deltas ? gated.deltas : d_pf_a8_deltas;
                if (x_a8_ready) {
                    c_ptr += a8_row_offset * static_cast<std::size_t>(in_cols);
                    d_ptr += a8_row_offset * static_cast<std::size_t>(in_cols / 32U);
                } else {
                    check_cuda(q8a8::launch_quantize_a8(x, R, in_cols / 32U, in_cols,
                                                        d_pf_a8_codes, d_pf_a8_deltas, nullptr, in_cols, stream),
                               "prefill quantize_a8 single");
                }
                q8_imma_project(static_cast<const std::uint8_t*>(tw->data), bias, out_rows, in_cols, out_rows,
                                c_ptr, d_ptr, R, in_cols, y, out_rows, round_bf16);
                return true;
            }
            if (R == 1U && r1_dp4a_enabled && (in_cols % 32U == 0U) && in_cols <= a8_max_elems && out_rows >= 64U) {
                check_cuda(q8a8::launch_quantize_a8(x, 1U, in_cols / 32U, in_cols,
                                                    d_a8_codes, d_a8_deltas, d_a8_sums, in_cols, stream),
                           "r1 quantize_a8");
                q8a8::PackedQ8A8Rows pv{};
                pv.weight = static_cast<const std::uint8_t*>(tw->data);
                pv.weight_row_bytes = std::size_t{in_cols / 32U} * 34U;
                pv.first = 0U;
                pv.count = out_rows;
                pv.per_group = out_rows;
                pv.k_offset = 0U;
                pv.width = in_cols;
                pv.codes = d_a8_codes;
                pv.deltas = d_a8_deltas;
                pv.rows = 1U;
                pv.x_stride = in_cols;
                pv.out = y;
                pv.out_stride = out_rows;
                pv.accumulate = false;
                check_cuda(q8a8::launch_packed_q8_a8(pv, stream), "r1 packed_q8_a8");
                if (round_bf16 || bias != nullptr) {
                    check_cuda(mla::enqueue_bf16_round_bias(y, bias, 1U, out_rows, stream), "r1 dp4a bf16_round_bias");
                }
                return false;
            }
            if (R >= active_mma_min_rows && opts.q8_prefill_mma1 && (in_cols % 32U == 0U) && (out_rows % 16U == 0U)) {
                const auto w = make_dense_weight(tw, in_cols, out_rows);
                if (round_bf16 && !bias && R <= 8U) {
                    check_cuda(cc::dense_q8_mma1_rows_round(&w, &y, 1, x, R, stream), "q8 mma1 round");
                    return false;
                }
                dense_rows_batched(w, x, y, R, cc::DenseArith::mma1, "dense_rows q8 mma1");
                if (round_bf16 || bias != nullptr) {
                    check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, out_rows, stream), "bf16_round_bias");
                }
                return false;
            }
            mla::Q8MultiDesc d{};
            d.w[0] = static_cast<const std::uint8_t*>(tw->data);
            d.bias[0] = bias;
            d.y[0] = y;
            d.out[0] = out_rows;
            d.n = 1U;
            d.round_bf16 = round_bf16;
            check_cuda(enqueue_q8(d, x, in_cols, R), "q8_linear_f32");
            return false;
        }
        const auto w = make_dense_weight(tw, in_cols, out_rows);
        const cc::DenseArith arith = (R >= active_mma_min_rows && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
        dense_rows_batched(w, x, y, R, arith, "dense_rows fallback");
        if (round_bf16 || bias != nullptr) {
            check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, out_rows, stream), "bf16_round_bias fallback");
        }
        return false;
    }

    bool linear_q8_multi(const std::array<const DeviceTensor*, 4>& tws,
                         const std::array<float*, 4>& ys,
                         const std::array<std::uint32_t, 4>& outs,
                         std::uint32_t count, const float* x, std::uint32_t in_cols,
                         std::uint32_t R, bool round_bf16, bool x_a8_ready = false) {
        if (nvfp4_decode) {
            cc::Nvfp4Job jobs[4]{};
            std::uint32_t n = 0;
            for (std::uint32_t i = 0; i < count; ++i) {
                if (tws[i]->nvfp4_data)
                    jobs[n++] = {compact_weight(tws[i], in_cols, outs[i]), ys[i], nullptr};
            }
            if (n) {
                const bool fuse_round = inline_round && R <= 8U && round_bf16;
                check_cuda(fuse_round ? cc::nvfp4_dense_rows_round(jobs, n, x, R, nullptr, stream)
                                      : cc::nvfp4_dense_rows_multi(jobs, n, x, R, stream), "Hy4 NVFP4 multi");
                for (std::uint32_t i = 0; i < count; ++i) {
                    if (!tws[i]->nvfp4_data)
                        linear_q8_single(tws[i], x, ys[i], in_cols, outs[i], R, round_bf16);
                    else if (round_bf16 && !fuse_round)
                        check_cuda(mla::enqueue_bf16_round_bias(ys[i], nullptr, R, outs[i], stream), "NVFP4 round");
                }
                return false;
            }
        }
        bool all_q8 = true;
        bool all_mma_ok = (R >= active_mma_min_rows && opts.q8_prefill_mma1 && (in_cols % 32U == 0U));
        for (std::uint32_t i = 0U; i < count; ++i) {
            const bool is_q8 = (tws[i]->encoding == TensorEncoding::q8_0 || tws[i]->ggml_type == 8U);
            all_q8 = all_q8 && is_q8;
            all_mma_ok = all_mma_ok && ((outs[i] % 16U) == 0U);
        }
        if (all_q8 && active_prefill_decision.q8_a8_imma &&
            d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr) {
            bool all_imma_ok = true;
            std::uint32_t sum_out = 0U;
            for (std::uint32_t i = 0U; i < count; ++i) {
                sum_out += outs[i];
                if (!::strix::exec::admit_q8_a8_imma_linear(
                        active_prefill_decision, R, in_cols, outs[i], pf_a8_max_elems, q8_tiled_max_elems)) {
                    all_imma_ok = false;
                    break;
                }
            }
            if (all_imma_ok) {
                if (!x_a8_ready) {
                    check_cuda(q8a8::launch_quantize_a8(x, R, in_cols / 32U, in_cols,
                                                        d_pf_a8_codes, d_pf_a8_deltas, nullptr, in_cols, stream),
                               "prefill quantize_a8 multi");
                }
                if (q8_split_multi_enabled && !q8_split_multi_cache.empty() && count >= 2U &&
                    (in_cols % 64U) == 0U && ((reinterpret_cast<std::uintptr_t>(d_pf_a8_codes) & 15U) == 0U)) {
                    Q8SplitMultiKey mk{};
                    mk.count = count;
                    for (std::uint32_t i = 0U; i < count; ++i) mk.weights[i] = tws[i]->data;
                    if (const auto it = q8_split_multi_cache.find(mk);
                        it != q8_split_multi_cache.end() && it->second.rows == sum_out && it->second.width == in_cols) {
                        q8a8::SplitQ8A8GemmDesc sd{};
                        sd.w_codes = it->second.codes;
                        sd.w_scales = it->second.scales;
                        sd.count = sum_out;
                        sd.per_group = sum_out;
                        sd.width = in_cols;
                        sd.codes = d_pf_a8_codes;
                        sd.deltas = d_pf_a8_deltas;
                        sd.rows = R;
                        sd.x_stride = in_cols;
                        sd.round_bf16 = round_bf16;
                        sd.multi_out.n = count;
                        std::uint32_t cum = 0U;
                        for (std::uint32_t i = 0U; i < count; ++i) {
                            cum += outs[i];
                            sd.multi_out.out[i] = ys[i];
                            sd.multi_out.out_stride[i] = outs[i];
                            sd.multi_out.row_end[i] = cum;
                        }
                        check_cuda(q8a8::launch_q8_0_split_a8_gemm_prefill(sd, stream),
                                   "prefill q8_0_split_a8_gemm_multi");
                        return true;
                    }
                }
                for (std::uint32_t i = 0U; i < count; ++i) {
                    q8_imma_project(static_cast<const std::uint8_t*>(tws[i]->data), nullptr, outs[i], in_cols, outs[i],
                                    d_pf_a8_codes, d_pf_a8_deltas, R, in_cols, ys[i], outs[i], round_bf16);
                }
                return true;
            }
        }
        if (all_q8 && R == 1U && r1_dp4a_enabled && (in_cols % 32U == 0U) && in_cols <= a8_max_elems) {
            check_cuda(q8a8::launch_quantize_a8(x, 1U, in_cols / 32U, in_cols,
                                                d_a8_codes, d_a8_deltas, d_a8_sums, in_cols, stream),
                       "r1 multi quantize_a8");
            for (std::uint32_t i = 0U; i < count; ++i) {
                q8a8::PackedQ8A8Rows pv{};
                pv.weight = static_cast<const std::uint8_t*>(tws[i]->data);
                pv.weight_row_bytes = std::size_t{in_cols / 32U} * 34U;
                pv.first = 0U;
                pv.count = outs[i];
                pv.per_group = outs[i];
                pv.k_offset = 0U;
                pv.width = in_cols;
                pv.codes = d_a8_codes;
                pv.deltas = d_a8_deltas;
                pv.rows = 1U;
                pv.x_stride = in_cols;
                pv.out = ys[i];
                pv.out_stride = outs[i];
                pv.accumulate = false;
                check_cuda(q8a8::launch_packed_q8_a8(pv, stream), "r1 multi packed_q8_a8");
                if (round_bf16) {
                    check_cuda(mla::enqueue_bf16_round_bias(ys[i], nullptr, 1U, outs[i], stream), "r1 multi bf16_round");
                }
            }
            return false;
        }
        if (all_q8 && all_mma_ok) {
            cc::DenseWeight ws[4]{};
            float* yp[4]{};
            for (std::uint32_t i = 0U; i < count; ++i) {
                ws[i] = make_dense_weight(tws[i], in_cols, outs[i]);
                yp[i] = ys[i];
            }
            if (round_bf16 && R <= 8U) {
                check_cuda(cc::dense_q8_mma1_rows_round(ws, yp, static_cast<int>(count), x, R, stream),
                           "multi q8 mma1 round");
                return false;
            }
            dense_rows_multi_batched(ws, yp, count, x, R, cc::DenseArith::mma1, "dense_rows_multi q8 mma1");
            if (round_bf16) {
                for (std::uint32_t i = 0U; i < count; ++i) {
                    check_cuda(mla::enqueue_bf16_round_bias(ys[i], nullptr, R, outs[i], stream), "bf16_round multi");
                }
            }
            return false;
        }
        if (all_q8) {
            mla::Q8MultiDesc d{};
            d.n = count;
            d.round_bf16 = round_bf16;
            for (std::uint32_t i = 0U; i < count; ++i) {
                d.w[i] = static_cast<const std::uint8_t*>(tws[i]->data);
                d.y[i] = ys[i];
                d.out[i] = outs[i];
            }
            check_cuda(enqueue_q8(d, x, in_cols, R), "q8_linear_f32_multi");
            return false;
        }
        for (std::uint32_t i = 0U; i < count; ++i) {
            linear_q8_single(tws[i], x, ys[i], in_cols, outs[i], R, round_bf16);
        }
        return false;
    }

    // Returns true only when the gated A8 epilogue replaced the float store.
    bool head_q8_linear(const DeviceTensor* tw, const float* x, float* y,
                        std::uint32_t R, std::uint32_t heads,
                        std::uint32_t head_in, std::uint32_t head_out,
                        std::uint32_t x_row_stride, std::uint32_t x_head_stride,
                        std::uint32_t y_row_stride, std::uint32_t y_head_stride,
                        bool round_bf16, const char* what, bool x_a8_ready = false, q8a8::SigmoidGateA8 gated = {}) {
        if (d_pf_a8_codes != nullptr && d_q8_tiled_codes != nullptr &&
            x_row_stride == heads * x_head_stride && y_head_stride == head_out &&
            y_row_stride == heads * head_out &&
            ::strix::exec::admit_q8_a8_imma_grouped(
                active_prefill_decision, R, heads, head_in, head_out, pf_a8_max_elems, q8_tiled_max_elems)) {
            if (!x_a8_ready) {
                check_cuda(q8a8::launch_quantize_a8(x, R * heads, head_in / 32U, x_head_stride,
                                                    d_pf_a8_codes, d_pf_a8_deltas, nullptr, head_in, stream),
                           "prefill head quantize_a8");
            }
            return q8_imma_project(static_cast<const std::uint8_t*>(tw->data), nullptr, heads * head_out, head_in, head_out,
                            d_pf_a8_codes, d_pf_a8_deltas, R, heads * head_in, y, heads * head_out, round_bf16, gated);
        }
        if (R == 1U && r1_dp4a_enabled && (head_in % 32U == 0U) &&
            std::size_t{heads} * head_in <= a8_max_elems && y_head_stride == head_out) {
            check_cuda(q8a8::launch_quantize_a8(x, heads, head_in / 32U, x_head_stride,
                                                d_a8_codes, d_a8_deltas, d_a8_sums, head_in, stream),
                       "r1 head quantize_a8");
            q8a8::PackedQ8A8Rows pv{};
            pv.weight = static_cast<const std::uint8_t*>(tw->data);
            pv.weight_row_bytes = std::size_t{head_in / 32U} * 34U;
            pv.first = 0U;
            pv.count = heads * head_out;
            pv.per_group = head_out;
            pv.k_offset = 0U;
            pv.width = head_in;
            pv.codes = d_a8_codes;
            pv.deltas = d_a8_deltas;
            pv.rows = 1U;
            pv.x_stride = heads * head_in;
            pv.out = y;
            pv.out_stride = heads * head_out;
            pv.accumulate = false;
            check_cuda(q8a8::launch_packed_q8_a8(pv, stream), what);
            if (round_bf16) {
                check_cuda(mla::enqueue_bf16_round_bias(y, nullptr, 1U, heads * head_out, stream), "r1 head bf16_round");
            }
            return false;
        }
        check_cuda(mla::enqueue_head_q8_linear_f32(
                       static_cast<const std::uint8_t*>(tw->data), x, y,
                       R, heads, head_in, head_out, x_row_stride, x_head_stride,
                       y_row_stride, y_head_stride, round_bf16, stream),
                   what);
        return false;
    }

    // ---- Stage runners ---------------------------------------------------------------------------------------------

    void upload_decode(std::uint32_t pos, std::span<const std::uint32_t> tokens, bool gates) {
        auto* input = h_decode_pin.as<DecodeInput>();
        *input = {};
        input->pos = pos;
        std::memcpy(input->tokens, tokens.data(), tokens.size_bytes());
        if (gates) std::memcpy(input->gates, h_gate_off_pin.as<std::uint8_t>(), tokens.size());
        check_cuda(cudaMemcpyAsync(d_decode, input, sizeof(DecodeInput), cudaMemcpyHostToDevice, stream),
                   "decode inputs H2D");
    }

    std::size_t wait_engram_ordinal(std::uint32_t slot, double& io_ms) {
        const bool measure = timing || engram_wait_stats;
        const auto t_io0 = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        bool already_ready = false;
        std::size_t total_bytes = 0U;
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lk(async_engram.mu);
            already_ready = async_engram.ready[slot];
            if (already_ready) {
                total_bytes = async_engram.bytes[slot];
                err = async_engram.error;
            }
        }
        if (!already_ready) {
            // Flush already-enqueued GPU span to WDDM before waiting on NVMe I/O so GPU overlaps with Engram worker.
            if (!timing) (void)cudaStreamQuery(stream);
            std::unique_lock<std::mutex> lk(async_engram.mu);
            async_engram.cv_done.wait(lk, [&] { return async_engram.ready[slot]; });
            total_bytes = async_engram.bytes[slot];
            err = async_engram.error;
        }
        if (err) std::rethrow_exception(err);
        if (measure) {
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
            if (timing) io_ms += elapsed_ms;
            if (engram_wait_stats && !already_ready) {
                ++engram_wait_blocked;
                engram_wait_ms_total += elapsed_ms;
                if (slot < 4U) {
                    ++engram_ord_waits[slot];
                    engram_ord_wait_ms[slot] += elapsed_ms;
                }
            }
        }
        return total_bytes;
    }

    void wait_engram_h2d_on_stream(std::uint32_t stage_bank, std::uint32_t slot) {
        const std::uint32_t bank = stage_bank % static_cast<std::uint32_t>(kEngramStageBanks);
        check_cuda(cudaStreamWaitEvent(stream, engram_h2d_events[bank][slot], 0U), "engram h2d wait event");
    }

    void run_engram_gpu(const Hy4CudaLayerWeights& lw, std::uint32_t slot, std::uint32_t stage_bank,
                        std::uint32_t R, double& gpu_ms, const std::uint8_t* gates) {
        const auto t_gpu0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::uint32_t eheads = cfg.engram_heads();
        const auto row_fmt = scaffold->engram_tables().row_format;

        ::strix::engram::RowPrepView pv{};
        pv.form = ::strix::engram::RowPrepForm::head_rms_bf16;
        pv.fmt = row_fmt;
        pv.rows = engram_device_rows(stage_bank, slot);
        pv.row_count = std::size_t{R} * eheads;
        pv.out = d_e;
        pv.norm_weight = static_cast<const float*>(lw.engram_lookup_norm->data);
        pv.heads = eheads;
        pv.eps = cfg.engram_norm_eps;
        check_cuda(eng::enqueue_row_prep(pv, stream), "engram row_prep");

        linear_q8_single(lw.engram_kv, d_e, d_kvout, eheads * cfg.engram_dim, 5U * cfg.hidden, R,
                         true, static_cast<const float*>(lw.engram_kv_b->data));

        check_cuda(eng::enqueue_inject_normalized_bf16(
                       x0, d_kvout, static_cast<const float*>(lw.engram_gate->data),
                       static_cast<const float*>(lw.engram_hc_scale->data),
                       static_cast<const float*>(lw.engram_pre_gamma->data),
                       gates, R, cfg.hidden, cfg.engram_norm_eps, stream),
                   "engram inject_normalized_bf16");
        if (timing) {
            check_cuda(cudaStreamSynchronize(stream), "engram timing sync");
            gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count();
        }
    }

    void run_engram(const Hy4CudaLayerWeights& lw, std::uint32_t slot, std::uint32_t stage_bank,
                    std::uint32_t /*pos0*/, std::uint32_t R,
                    double& io_ms, double& gpu_ms) {
        if (!async_engram.worker.joinable() || !async_engram.active ||
            slot >= active_engram_ordinals || !has_all_engram_weights(lw)) {
            return;
        }
        (void)wait_engram_ordinal(slot, io_ms);
        wait_engram_h2d_on_stream(stage_bank, slot);
        run_engram_gpu(lw, slot, stage_bank, R, gpu_ms, d_gate_off);
    }

    hck::FusedHcRmsView make_hc_rms_view(const ::strix::hc::Spec& spec, const float* stream_in,
                                         const DeviceTensor* fn, const DeviceTensor* base, const DeviceTensor* scale,
                                         const DeviceTensor* norm_w, std::uint32_t R, float* out_normed,
                                         bool store_a8 = false) const noexcept {
        hck::FusedHcRmsView v{};
        v.spec = spec;
        v.mix_epsilon = ::strix::hc::MixEpsilon::inside_sqrt;
        v.norm_form = ::strix::ops::norm::OutputForm::bf16_double;
        v.rows = R;
        v.stream = stream_in;
        v.fn_f32 = static_cast<const float*>(fn->data);
        v.base = static_cast<const float*>(base->data);
        v.scale = static_cast<const float*>(scale->data);
        v.gain = static_cast<const float*>(norm_w->data);
        v.rms_eps = cfg.rms_eps;
        v.partial = hc_partial;
        v.mixes = hc_mix;
        v.output = out_normed;
        if (store_a8) {
            v.a8_codes = d_pf_a8_codes;
            v.a8_deltas = d_pf_a8_deltas;
        }
        return v;
    }

    void run_hc_collapse_rms(const ::strix::hc::Spec& spec, const float* stream_in,
                             const DeviceTensor* fn, const DeviceTensor* base, const DeviceTensor* scale,
                             const DeviceTensor* norm_w, std::uint32_t R, float* out_normed,
                             bool store_a8 = false) {
        const auto v = make_hc_rms_view(spec, stream_in, fn, base, scale, norm_w, R, out_normed, store_a8);
        check_cuda(hck::enqueue_mix_collapse_rms(v, stream), "hc_mix_collapse_rms");
    }

    void run_hc_expand_collapse_rms(const ::strix::hc::Spec& expand_spec, const float* sub,
                                    const float* residual, float* stream_out,
                                    const hck::FusedHcRmsView& next_view) {
        check_cuda(hck::enqueue_hc_expand_mix_collapse_rms(expand_spec, sub, residual, hc_mix, stream_out, next_view,
                                                           stream),
                   "hc_expand_mix_collapse_rms");
    }

    // Split attention/FFN helpers keeping x0 fixed as the live residual across every layer boundary
    // (attn hc_expand writes x0 -> x1; ffn reads x1 and writes x1 -> x0) so CUDA Graph captures stay invariant.
    // Returns true if d_pf_a8_codes/deltas currently hold valid A8 quantization of `qa` for all R rows.
    bool run_attn_pre_rope(const Hy4CudaLayerWeights& lw, std::uint32_t R, bool hc_done = false,
                           bool xn_a8_ready = false, std::uint32_t precompute_hw_dense_n = UINT32_MAX) {
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t row_w = kl + cfg.qk_rope; // 576
        const std::uint32_t vd = cfg.v_head;          // 256

        if (!hc_done) {
            xn_a8_ready = can_prefill_linear_a8(R, cfg.hidden);
            run_hc_collapse_rms(hc_sub, x0, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, lw.attn_norm, R, xn,
                                xn_a8_ready);
        }
        bool xn_a8_valid = false;
        if (lw.indexed) {
            xn_a8_valid = linear_q8_multi({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, lw.indexer_attn_k},
                                          {gate, qa, ckv, ik},
                                          {H * vd, cfg.q_lora, row_w, cfg.index_dim}, 4U, xn, cfg.hidden, R, true,
                                          xn_a8_ready);
            if (precompute_hw_dense_n < R) {
                const std::uint32_t sparse_n = R - precompute_hw_dense_n;
                linear_q8_single(lw.indexer_proj, xn + std::size_t{precompute_hw_dense_n} * cfg.hidden, hw,
                                 cfg.hidden, cfg.index_heads, sparse_n, false, nullptr,
                                 xn_a8_valid, precompute_hw_dense_n);
            }
        } else {
            (void)linear_q8_multi({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, nullptr},
                                  {gate, qa, ckv, nullptr},
                                  {H * vd, cfg.q_lora, row_w, 0U}, 3U, xn, cfg.hidden, R, true,
                                  xn_a8_ready);
        }
        const bool qa_a8 = can_prefill_linear_a8(R, cfg.q_lora);
        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       qa, cfg.q_lora, static_cast<const float*>(lw.attn_q_a_norm->data),
                       qa, cfg.q_lora, R, cfg.q_lora, cfg.rms_eps, stream,
                       qa_a8 ? d_pf_a8_codes : nullptr, qa_a8 ? d_pf_a8_deltas : nullptr),
                   "attn_q_a_norm");
        const bool qb_imma = linear_q8_single(lw.attn_q_b, qa, qv, cfg.q_lora, H * qk, R, true, nullptr, qa_a8);
        return qa_a8 || qb_imma;
    }

    void absorb_q8_bf16(const DeviceTensor* w, std::uint32_t rows, std::uint32_t heads) {
        const auto qk = cfg.qk_head();
        const auto width = cfg.kv_lora + cfg.qk_rope;
        check_cuda(mla::enqueue_head_q8_linear_f32(
                       static_cast<const std::uint8_t*>(w->data), qv, nullptr, rows, heads, cfg.qk_nope,
                       cfg.kv_lora, heads * qk, qk, heads * width, width, true, stream, qt),
                   "absorb q8 into qt");
    }

    bool direct_q8_qt(const Hy4CudaLayerWeights& lw, std::uint32_t rows) const {
        // Keep quantized activation routes on their original arithmetic.
        return cfg.qk_nope <= 512U && lw.attn_k_b &&
               (lw.attn_k_b->encoding == TensorEncoding::q8_0 || lw.attn_k_b->ggml_type == 8U) &&
               !(rows == 1U && r1_dp4a_enabled) &&
               !can_prefill_head_q8_imma(rows, lw.heads, cfg.qk_nope, cfg.kv_lora) &&
               (reinterpret_cast<std::uintptr_t>(lw.attn_k_b->data) & 15U) == 0U;
    }

    void run_attn_absorb_qt(const Hy4CudaLayerWeights& lw, std::uint32_t R, bool direct_qt = false,
                            bool direct_q8 = false) {
        const auto t_hq0 = (active_tm != nullptr) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();
        const std::uint32_t kl = cfg.kv_lora;
        const std::uint32_t rope = cfg.qk_rope;
        if (direct_qt) {
            const std::uint32_t row_w = kl + rope;
            check_cuda(q8a8::launch_quantize_a8(qv, R * H, cfg.qk_nope / 32U, qk,
                                                d_pf_a8_codes, d_pf_a8_deltas, nullptr, cfg.qk_nope, stream),
                       "prefill head quantize_a8 direct_qt");
            q8_imma_project_bf16(static_cast<const std::uint8_t*>(lw.attn_k_b->data), H * kl, cfg.qk_nope, kl,
                                 d_pf_a8_codes, d_pf_a8_deltas, R, H * cfg.qk_nope, qt, H * row_w, row_w);
        } else if (direct_q8) {
            absorb_q8_bf16(lw.attn_k_b, R, H);
        } else {
            head_q8_linear(lw.attn_k_b, qv, q_lat, R, H, cfg.qk_nope, kl, H * qk, qk, H * kl, kl, true, "attn_k_b absorb");
            check_cuda(mla::enqueue_pack_mla_query_bf16(q_lat, qv, qt, R, H, kl, cfg.qk_nope, rope, stream),
                       "pack_mla_query_bf16");
        }
        if (active_tm != nullptr) {
            check_cuda(cudaStreamSynchronize(stream), "attn_k_b timing sync");
            active_tm->attn_head_q8 +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hq0).count();
        }
    }

    bool run_attn_post_mla(const Hy4CudaLayerWeights& lw, std::uint32_t R, bool fuse_ffn_hc = false,
                           bool o_lat_a8_ready = false) {
        const std::uint32_t H = lw.heads;
        const std::uint32_t kl = cfg.kv_lora;
        const std::uint32_t vd = cfg.v_head;
        const auto t_vb0 = (active_tm != nullptr) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool o_a8 = a8_producer_fusion_enabled && can_prefill_linear_q8_single(lw.attn_output, R, H * vd, cfg.hidden);
        q8a8::SigmoidGateA8 gated{};
        if (fuse_vb_a8 && o_a8 && R > 16U && vd % 32U == 0U) {
            // V_b still reads d_pf_a8. Reuse its dead float output for disjoint packed codes and scales.
            auto* codes = reinterpret_cast<std::int8_t*>(o);
            gated = {gate, codes, reinterpret_cast<float*>(codes + std::size_t{R} * H * vd)};
        }
        const bool fused = head_q8_linear(lw.attn_v_b, o_lat, o, R, H, kl, vd, H * kl, kl, H * vd, vd,
                                          true, "attn_v_b expand", o_lat_a8_ready, gated);
        if (active_tm != nullptr) {
            check_cuda(cudaStreamSynchronize(stream), "attn_v_b timing sync");
            active_tm->attn_head_q8 +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vb0).count();
        }
        const auto t_op0 = (active_tm != nullptr) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!fused) {
            check_cuda(mla::enqueue_sigmoid_gate_bf16(
                           o, gate, o_a8 ? nullptr : o, std::size_t{R} * H * vd, stream,
                           o_a8 ? d_pf_a8_codes : nullptr, o_a8 ? d_pf_a8_deltas : nullptr),
                       "attn sigmoid gate");
        }
        linear_q8_single(lw.attn_output, o, f, H * vd, cfg.hidden, R, true, nullptr, o_a8, 0U,
                         fused ? gated : q8a8::SigmoidGateA8{});
        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       f, cfg.hidden, static_cast<const float*>(lw.post_attention_norm->data),
                       f, cfg.hidden, R, cfg.hidden, cfg.rms_eps, stream),
                   "post_attention_norm");
        bool ffn_xn_a8 = false;
        if (fuse_ffn_hc) {
            ffn_xn_a8 = can_prefill_linear_a8(R, cfg.hidden);
            const auto ffn_v = make_hc_rms_view(hc_sub, x1, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                                lw.ffn_norm, R, xn, ffn_xn_a8);
            run_hc_expand_collapse_rms(hc_sub, f, x0, x1, ffn_v);
        } else {
            check_cuda(hck::enqueue_hc_expand(hc_sub, R, f, x0, hc_mix, x1, stream), "attn hc_expand");
        }
        if (active_tm != nullptr) {
            check_cuda(cudaStreamSynchronize(stream), "attn_out timing sync");
            active_tm->attn_proj +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_op0).count();
        }
        return ffn_xn_a8;
    }

    bool run_ffn_body(const Hy4CudaLayerWeights& lw, std::uint32_t R, bool ffn_hc_done = false,
                      const Hy4CudaLayerWeights* next_attn_lw = nullptr, bool fuse_head_hc = false,
                      bool ffn_xn_a8_ready = false) {
        // Reads live residual from x1 (written by attn hc_expand) and writes updated residual back to x0!
        if (!ffn_hc_done) {
            ffn_xn_a8_ready = can_prefill_linear_a8(R, cfg.hidden);
            run_hc_collapse_rms(hc_sub, x1, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, lw.ffn_norm, R, xn,
                                ffn_xn_a8_ready);
        }

        if (lw.dense) {
            linear_q8_multi({lw.ffn_gate, lw.ffn_up, nullptr, nullptr},
                            {g, up, nullptr, nullptr},
                            {cfg.dense_ff, cfg.dense_ff, 0U, 0U}, 2U, xn, cfg.hidden, R, true, ffn_xn_a8_ready);
            const bool act_a8 = a8_producer_fusion_enabled &&
                                can_prefill_linear_q8_single(lw.ffn_down, R, cfg.dense_ff, cfg.hidden);
            check_cuda(mla::enqueue_swiglu_bf16(g, up, act_a8 ? nullptr : act, std::size_t{R} * cfg.dense_ff,
                                                ::strix::ops::glu::no_clamp, stream,
                                                act_a8 ? d_pf_a8_codes : nullptr, act_a8 ? d_pf_a8_deltas : nullptr),
                       "dense swiglu");
            linear_q8_single(lw.ffn_down, act, f, cfg.dense_ff, cfg.hidden, R, true, nullptr, act_a8);
        } else {
            const auto router_w = make_dense_weight(lw.ffn_gate_inp, cfg.hidden, cfg.experts);
            if (R > cc::kMaxRows && active_prefill_decision.big_router_gemm &&
                router_w.format == cc::WeightFormat::bf16 && cc::dense_big_supported(router_w)) {
                if (big_ctx == nullptr) big_ctx = cc::dense_big_ctx_create();
                cc::BigAct b_act{};
                check_cuda(cc::dense_big_split(xn, R, cfg.hidden, cc::WeightFormat::bf16, 1, &b_act, stream, big_ctx),
                           "router dense_big_split");
                check_cuda(cc::dense_big_gemm(router_w, b_act, rlog, nullptr, cc::BigEpi::none, stream, big_ctx),
                           "router dense_big_gemm");
            } else if (!(router_w.format == cc::WeightFormat::bf16 && R <= i4::kMaxUnionRows &&
                         ::strix::serve::router_rows_split_enabled()) &&
                       R >= active_mma_min_rows && opts.q8_prefill_mma1) {
                dense_rows_batched(router_w, xn, rlog, R, cc::DenseArith::mma1, "router dense_rows mma1");
            } else {
                check_cuda(cc::dense_fp32_rows_grid(router_w, xn, rlog, R, stream),
                           "router dense_fp32_rows_grid");
            }
            check_cuda(mla::enqueue_sigmoid_route_select_ascending(
                           R, rlog, cfg.experts, static_cast<const float*>(lw.exp_probs_b->data),
                           cfg.top_k, cfg.routed_scale, routes, rweights, stream),
                       "router select");

            linear_q8_multi({lw.ffn_routed_down, lw.ffn_gate_shexp, lw.ffn_up_shexp, nullptr},
                            {z, g, up, nullptr},
                            {cfg.latent, cfg.shared_ff, cfg.shared_ff, 0U}, 3U, xn, cfg.hidden, R, true,
                            ffn_xn_a8_ready);

            i4::MoeShape ms{};
            ms.hidden = cfg.latent;
            ms.intermediate = cfg.expert_ff;
            ms.experts = cfg.experts;
            ms.top_k = cfg.top_k;
            ms.rows = R;

            i4::MoeBindings mb{};
            mb.input = z;
            mb.input_bf16_exact = true;  // linear_q8_multi above requests round_bf16 for z.
            if (lw.ffn_gate_up_exps != nullptr) {
                mb.gate = static_cast<const std::uint8_t*>(lw.ffn_gate_up_exps->data);
                mb.up = nullptr;
                mb.fused_gate_up = true;
            } else {
                mb.gate = static_cast<const std::uint8_t*>(lw.ffn_gate_exps->data);
                mb.up = static_cast<const std::uint8_t*>(lw.ffn_up_exps->data);
                mb.fused_gate_up = false;
            }
            mb.down = static_cast<const std::uint8_t*>(lw.ffn_down_exps->data);
            mb.routes = routes;
            mb.route_weights = rweights;
            mb.base = nullptr;
            mb.act_scratch = act_scratch;
            mb.rawdots = rawdots;
            mb.combined = acc;
            mb.status = moe_status;
            mb.swiglu_limit = cfg.swiglu_limit;
            mb.combine_mode = i4::CombineMode::bf16_steps;
            mb.raw_bf16 = int4_raw_bf16_enabled && active_prefill_decision.int4_moe_imma;

            if (active_tm != nullptr) {
                check_cuda(cudaStreamSynchronize(stream), "ffn_pre_moe timing sync");
            }
            const auto t_moe0 = (active_tm != nullptr) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (scaffold->moe_split_scales()) {
                // The shared overload checks 64 B payload and 4 B scale alignment before launch.
                // Split weights cannot be passed to the interleaved prefill kernels.
                if (mb.fused_gate_up) throw std::logic_error("split MoE requires unfused gate/up");
                const i4::MoeSplitScales scales{
                    static_cast<const float*>(lw.ffn_gate_exps_scales->data),
                    static_cast<const float*>(lw.ffn_up_exps_scales->data),
                    static_cast<const float*>(lw.ffn_down_exps_scales->data)};
                mb.raw_bf16 = false;
                for (std::uint32_t off = 0; off < R; off += i4::kMaxUnionRows) {
                    ms.rows = std::min(R - off, i4::kMaxUnionRows);
                    mb.input = z + std::size_t{off} * ms.hidden;
                    mb.routes = routes + std::size_t{off} * ms.top_k;
                    mb.route_weights = rweights + std::size_t{off} * ms.top_k;
                    mb.combined = acc + std::size_t{off} * ms.hidden;
                    auto* plan = static_cast<::strix::moe::expert_union::Plan*>(union_plan);
                    check_cuda(ms.rows == 1U ? i4::enqueue_moe_decode_r1(ms, mb, scales, stream)
                                             : i4::enqueue_moe_union(ms, mb, plan, scales, stream),
                               "int4_g128 split MoE (requires aligned payloads and scales)");
                }
            } else if (R == 1U) {
                check_cuda(i4::enqueue_moe_decode_r1(ms, mb, stream), "int4_g128 moe decode_r1");
            } else if (R <= i4::kMaxUnionRows) {
                check_cuda(i4::enqueue_moe_union(
                               ms, mb, static_cast<::strix::moe::expert_union::Plan*>(union_plan), stream),
                           "int4_g128 moe union");
            } else if (::strix::exec::MoeA8ScratchAliasLayout a8_layout{};
                       d_pf_a8_codes != nullptr &&
                       ::strix::exec::admit_int4_g128_moe_imma(
                           active_prefill_decision, R, cfg.latent, cfg.top_k, cfg.expert_ff,
                           pf_a8_max_elems, act_scratch_bytes, &a8_layout)) {
                auto* base = reinterpret_cast<std::uint8_t*>(act_scratch);
                i4::MoeA8Scratch a8{};
                a8.x_codes = d_pf_a8_codes;
                a8.x_deltas = d_pf_a8_deltas;
                a8.x_sums = d_pf_a8_sums;
                a8.act_codes = reinterpret_cast<std::int8_t*>(base + a8_layout.codes_offset);
                a8.act_deltas = reinterpret_cast<float*>(base + a8_layout.deltas_offset);
                a8.act_sums = reinterpret_cast<std::int32_t*>(base + a8_layout.sums_offset);
                check_cuda(i4::enqueue_moe_prefill_a8_imma(ms, mb, csr_plan, a8, stream),
                           "int4_g128 moe prefill a8 imma");
            } else {
                check_cuda(i4::enqueue_moe_prefill(ms, mb, csr_plan, stream), "int4_g128 moe prefill");
            }
            if (active_tm != nullptr) {
                check_cuda(cudaStreamSynchronize(stream), "ffn_moe timing sync");
                active_tm->ffn_moe +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_moe0).count();
            }

            const bool act_a8 = a8_producer_fusion_enabled &&
                                can_prefill_linear_q8_single(lw.ffn_down_shexp, R, cfg.shared_ff, cfg.hidden);
            check_cuda(mla::enqueue_swiglu_bf16(g, up, act_a8 ? nullptr : act, std::size_t{R} * cfg.shared_ff,
                                                ::strix::ops::glu::no_clamp, stream,
                                                act_a8 ? d_pf_a8_codes : nullptr, act_a8 ? d_pf_a8_deltas : nullptr),
                       "shexp swiglu");
            linear_q8_single(lw.ffn_down_shexp, act, shared, cfg.shared_ff, cfg.hidden, R, true, nullptr, act_a8);
            // The dense residual epilogue adds before rounding. Here both operands
            // must already be BF16 before the separately rounded sum.
            linear_q8_single(lw.ffn_routed_up, acc, routed, cfg.latent, cfg.hidden, R, true);
            check_cuda(mla::enqueue_add_bf16(routed, shared, f, std::size_t{R} * cfg.hidden, stream), "add routed+shared");
        }

        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       f, cfg.hidden, static_cast<const float*>(lw.post_ffw_norm->data),
                       f, cfg.hidden, R, cfg.hidden, cfg.rms_eps, stream),
                   "post_ffw_norm");
        bool next_xn_a8 = false;
        if (next_attn_lw != nullptr) {
            next_xn_a8 = can_prefill_linear_a8(R, cfg.hidden);
            const auto next_v = make_hc_rms_view(hc_sub, x0, next_attn_lw->hc_attn_fn, next_attn_lw->hc_attn_base,
                                                 next_attn_lw->hc_attn_scale, next_attn_lw->attn_norm, R, xn,
                                                 next_xn_a8);
            run_hc_expand_collapse_rms(hc_sub, f, x1, x0, next_v);
        } else if (fuse_head_hc) {
            const auto& gl = scaffold->globals();
            const auto head_v = make_hc_rms_view(hc_head, x0, gl.output_hc_fn, gl.output_hc_base,
                                                 gl.output_hc_scale, gl.output_norm, R, d_rows_hidden);
            run_hc_expand_collapse_rms(hc_sub, f, x1, x0, head_v);
        } else {
            check_cuda(hck::enqueue_hc_expand(hc_sub, R, f, x1, hc_mix, x0, stream), "ffn hc_expand");
        }
        return next_xn_a8;
    }

    // Graph-capturable device-pointer d_pos0 attention middle for slot 0 whole-span CUDA Graphs.
    void run_attn_pos_and_mla_dpos0(const Hy4CudaLayerWeights& lw, std::uint32_t R,
                                    bool sparse_mode, std::uint32_t dense_split_max_kv) {
        const std::uint32_t l = lw.layer;
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t rope = cfg.qk_rope;       // 64
        const std::uint32_t row_w = kl + rope;        // 576
        const float* cos_t = lw.indexed ? cos_idx : cos_swa;
        const float* sin_t = lw.indexed ? sin_idx : sin_swa;
        std::uint16_t* lat_ptr = slot_latent(l, 0U);

        const bool direct_q8 = direct_q8_qt(lw, R);
        check_cuda(mla::enqueue_rope_interleaved_bf16(
                       qv, R, H, H * qk, qk, cfg.qk_nope, rope / 2U, cos_t, sin_t, 0U, nullptr, stream, d_pos0,
                       direct_q8 ? qt : nullptr, H * row_w, row_w, kl),
                   "dpos0 q rope");
        check_cuda(mla::enqueue_ckv_norm_rope_store_bf16(
                       ckv, static_cast<const float*>(lw.attn_kv_a_norm->data), lat_ptr, R, kl, cfg.rms_eps,
                       rope / 2U, cos_t, sin_t, 0U, latent_ring[l], stream, d_pos0),
                   "ckv norm rope store");

        if (lw.indexed) {
            std::uint16_t* tk_ptr = slot_tkeys(l, 0U);
            std::uint16_t* gk_ptr = slot_gkeys(l, 0U);
            check_cuda(mla::enqueue_ik_norm_store_bf16(
                           ik, static_cast<const float*>(lw.indexer_k_norm->data), tk_ptr, R,
                           cfg.index_dim, cfg.rms_eps, 0U, token_ring_slots, stream, d_pos0),
                       "indexer norm store");

            mla::IndexerPoolParams pp{};
            pp.token_ring = tk_ptr;
            pp.ring_slots = token_ring_slots;
            pp.w_value_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_value->data);
            pp.w_gate_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_gate->data);
            pp.ape = static_cast<const float*>(lw.indexer_ape->data);
            pp.norm_w = static_cast<const float*>(lw.indexer_compressor_norm->data);
            pp.cos_table = cos_idx;
            pp.sin_table = sin_idx;
            pp.group_keys = gk_ptr;
            pp.first_group = 0U;
            pp.num_groups = 0U;
            pp.rms_eps = cfg.rms_eps;
            pp.d_pos0 = d_pos0;
            pp.rows = R;
            check_cuda(mla::enqueue_indexer_pool_groups(pp, stream), "dpos0 indexer pool groups");

            if (sparse_mode) {
                linear_q8_single(lw.indexer_attn_q_b, qa, iq, cfg.q_lora, cfg.index_heads * cfg.index_dim, R, true);
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               iq, R, cfg.index_heads, cfg.index_heads * cfg.index_dim,
                               cfg.index_dim, cfg.index_dim / 2U, cfg.index_dim / 4U,
                               cos_idx, sin_idx, 0U, nullptr, stream, d_pos0),
                           "dpos0 indexer q rope");
                linear_q8_single(lw.indexer_proj, xn, hw, cfg.hidden, cfg.index_heads, R, false);

                mla::IndexerSelectParams sp{};
                sp.group_keys = gk_ptr;
                sp.iq = iq;
                sp.hw = hw;
                sp.score_keys = skeys;
                sp.lists = ilist;
                sp.counts = list_n;
                sp.rows = R;
                sp.pos0 = 0U;
                sp.group_cap = group_cap;
                sp.pick_groups = gi::pick_count(preset::indexer);
                sp.ratio = cfg.index_ratio;
                sp.list_stride = gi::max_tokens(preset::indexer);
                sp.head_scale = kIndexHeadScale;
                sp.d_pos0 = d_pos0;
                sp.max_pos = 0U;
                check_cuda(mla::enqueue_indexer_score_select(sp, stream), "dpos0 indexer score select");
                if (df.on && df.share_to_idx[l] != UINT32_MAX) {
                    const auto base = std::size_t{df.share_to_idx[l]} * df.sel_slots;
                    check_cuda(mla::enqueue_selection_ring(
                                   ilist, list_n, df.sel_lists + base * sp.list_stride, df.sel_counts + base,
                                   R, sp.list_stride, df.sel_slots, d_pos0, false, stream),
                               "dfly scatter selections");
                }
            }
        }

        run_attn_absorb_qt(lw, R, false, direct_q8);

        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(qk));
        const float* sinks = static_cast<const float*>(lw.attn_sinks->data);
        mla::MlaAttentionParams ap{};
        ap.qt = qt;
        ap.latent = lat_ptr;
        ap.sinks = sinks;
        ap.out = o_lat;
        ap.split_m = split_m;
        ap.split_l = split_l;
        ap.split_o = split_o;
        ap.rows = R;
        ap.heads = H;
        ap.pos0 = 0U;
        ap.max_splits = kMaxMlaSplits;
        ap.scale = attn_scale;
        ap.d_pos0 = d_pos0;
        if (!lw.indexed) {
            ap.window = cfg.window;
            ap.ring_mask = latent_ring[l] - 1U;
            ap.split_max_kv = sparse_mode ? cfg.window : std::min(cfg.window, dense_split_max_kv);
            check_cuda(mla::enqueue_mla_attention(ap, stream), "dpos0 mla attention sliding");
        } else if (!sparse_mode) {
            ap.window = 0U;
            ap.split_max_kv = dense_split_max_kv;
            check_cuda(mla::enqueue_mla_attention(ap, stream), "dpos0 mla attention indexed dense");
        } else {
            ap.window = 0U;
            ap.sparse_lists = ilist;
            ap.sparse_counts = list_n;
            ap.list_stride = gi::max_tokens(preset::indexer);
            ap.split_max_kv = gi::max_tokens(preset::indexer);
            check_cuda(mla::enqueue_mla_attention(ap, stream), "dpos0 mla attention indexed sparse");
        }
    }

    // Position-dependent middle of attention: RoPE, KV store, compressed indexer (+ DFly2 sparse capture),
    // K_b absorption (optional graph stage), and absorbed MLA attention for a single slot.
    // Returns true if d_pf_a8_codes/deltas directly hold A8 quantization of MLA output (skipping FP32 o_lat + quantize_a8).
    bool run_attn_pos_and_mla(const Hy4CudaLayerWeights& lw, std::uint32_t slot, std::uint32_t pos0, std::uint32_t R,
                              SegmentedGraphPool<TrunkGraphKey>::Entry* g_entry, std::size_t absorb_stage,
                              bool qa_a8_ready = false, bool hw_ready = false) {
        const std::uint32_t l = lw.layer;
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t rope = cfg.qk_rope;       // 64
        const std::uint32_t row_w = kl + rope;        // 576
        const auto [cos_t, sin_t] = rope_tables_for_slot(slot, lw.indexed, pos0, pos0 + R);
        std::uint16_t* lat_ptr = slot_latent(l, slot);
        const bool direct_qt = (g_entry == nullptr) && can_direct_bf16_qt(lw, R);
        const bool direct_q8 = !direct_qt && direct_q8_qt(lw, R);

        check_cuda(mla::enqueue_rope_interleaved_bf16(
                       qv, R, H, H * qk, qk, cfg.qk_nope, rope / 2U, cos_t, sin_t, pos0, nullptr, stream, nullptr,
                       (direct_qt || direct_q8) ? qt : nullptr, H * row_w, row_w, kl),
                   "q rope");
        check_cuda(mla::enqueue_ckv_norm_rope_store_bf16(
                       ckv, static_cast<const float*>(lw.attn_kv_a_norm->data), lat_ptr, R, kl, cfg.rms_eps,
                       rope / 2U, cos_t, sin_t, pos0, latent_ring[l], stream),
                   "ckv norm rope store");

        std::uint32_t dense_n = R;
        std::uint32_t sparse_n = 0U;
        if (lw.indexed) {
            std::uint16_t* tk_ptr = slot_tkeys(l, slot);
            std::uint16_t* gk_ptr = slot_gkeys(l, slot);
            check_cuda(mla::enqueue_ik_norm_store_bf16(
                           ik, static_cast<const float*>(lw.indexer_k_norm->data), tk_ptr, R,
                           cfg.index_dim, cfg.rms_eps, pos0, token_ring_slots, stream),
                       "indexer norm store");

            const std::uint32_t g_first = pos0 / cfg.index_ratio;
            const std::uint32_t g_end = (pos0 + R) / cfg.index_ratio;
            if (g_end > g_first) {
                const auto [cs_idx_pool, sn_idx_pool] = rope_tables_for_slot(
                    slot, true, g_first * cfg.index_ratio, (g_end - 1U) * cfg.index_ratio + 1U);
                mla::IndexerPoolParams pp{};
                pp.token_ring = tk_ptr;
                pp.ring_slots = token_ring_slots;
                pp.w_value_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_value->data);
                pp.w_gate_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_gate->data);
                pp.ape = static_cast<const float*>(lw.indexer_ape->data);
                pp.norm_w = static_cast<const float*>(lw.indexer_compressor_norm->data);
                pp.cos_table = cs_idx_pool;
                pp.sin_table = sn_idx_pool;
                pp.group_keys = gk_ptr;
                pp.first_group = g_first;
                pp.num_groups = g_end - g_first;
                pp.rms_eps = cfg.rms_eps;
                check_cuda(mla::enqueue_indexer_pool_groups(pp, stream), "indexer pool groups");
            }

            dense_n = 0U;
            while (dense_n < R && gi::dense(preset::indexer, pos0 + dense_n)) ++dense_n;
            sparse_n = R - dense_n;
            if (sparse_n > 0U) {
                linear_q8_single(lw.indexer_attn_q_b, qa + std::size_t{dense_n} * cfg.q_lora, iq,
                                 cfg.q_lora, cfg.index_heads * cfg.index_dim, sparse_n, true, nullptr,
                                 qa_a8_ready, dense_n);
                const auto [cs_idx_q, sn_idx_q] = rope_tables_for_slot(slot, true, pos0 + dense_n, pos0 + R);
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               iq, sparse_n, cfg.index_heads, cfg.index_heads * cfg.index_dim,
                               cfg.index_dim, cfg.index_dim / 2U, cfg.index_dim / 4U,
                               cs_idx_q, sn_idx_q, pos0 + dense_n, nullptr, stream),
                           "indexer q rope");
                if (!hw_ready) {
                    linear_q8_single(lw.indexer_proj, xn + std::size_t{dense_n} * cfg.hidden, hw,
                                     cfg.hidden, cfg.index_heads, sparse_n, false);
                }

                mla::IndexerSelectParams sp{};
                sp.group_keys = gk_ptr;
                sp.iq = iq;
                sp.hw = hw;
                sp.score_keys = skeys;
                sp.lists = ilist;
                sp.counts = list_n;
                sp.rows = sparse_n;
                sp.pos0 = pos0 + dense_n;
                sp.group_cap = group_cap;
                sp.pick_groups = gi::pick_count(preset::indexer);
                sp.ratio = cfg.index_ratio;
                sp.list_stride = gi::max_tokens(preset::indexer);
                sp.head_scale = kIndexHeadScale;
                check_cuda(mla::enqueue_indexer_score_select(sp, stream), "indexer score select");

                // P2-1 fix: capture DSA sparse selections for DFly2 KV-share layers (slot 0 only) on step / prefill / verify!
                if (slot == 0U && df.on && df.share_to_idx[l] != UINT32_MAX) {
                    const std::uint32_t di = df.share_to_idx[l];
                    const std::uint32_t stride = gi::max_tokens(preset::indexer);
                    const std::uint32_t r_start = (sparse_n > df.sel_slots) ? (sparse_n - df.sel_slots) : 0U;
                    for (std::uint32_t r = r_start; r < sparse_n; ++r) {
                        const std::uint32_t pos_r = pos0 + dense_n + r;
                        const std::size_t dst_row = std::size_t{di} * df.sel_slots + (pos_r % df.sel_slots);
                        check_cuda(cudaMemcpyAsync(df.sel_lists + dst_row * stride, ilist + std::size_t{r} * stride,
                                                   std::size_t{stride} * sizeof(std::uint32_t),
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "dfly capture sparse list");
                        check_cuda(cudaMemcpyAsync(df.sel_counts + dst_row, list_n + r, sizeof(std::uint32_t),
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "dfly capture sparse count");
                        df.sel_pos[dst_row] = pos_r;
                    }
                }
            }
        }

        // K_b absorb + pack BF16 qt (graphed when g_entry != nullptr).
        SegmentedGraphPool<TrunkGraphKey>::run_stage(g_entry, absorb_stage, stream, [&] {
            run_attn_absorb_qt(lw, R, direct_qt, direct_q8);
        });

        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(qk));
        const float* sinks = static_cast<const float*>(lw.attn_sinks->data);
        const bool fuse_mla_a8 = a8_producer_fusion_enabled && active_prefill_decision.flash_mla_prefill &&
                                 can_prefill_head_q8_imma(R, H, kl, cfg.v_head);
        const auto t_mla0 = (active_tm != nullptr) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!lw.indexed) {
            mla::MlaAttentionParams ap{};
            ap.qt = qt;
            ap.latent = lat_ptr;
            ap.sinks = sinks;
            ap.out = o_lat;
            ap.split_m = split_m;
            ap.split_l = split_l;
            ap.split_o = split_o;
            ap.rows = R;
            ap.heads = H;
            ap.pos0 = pos0;
            ap.window = cfg.window;
            ap.ring_mask = latent_ring[l] - 1U;
            ap.max_splits = kMaxMlaSplits;
            ap.scale = attn_scale;
            ap.fast_flash_prefill = active_prefill_decision.flash_mla_prefill;
            if (fuse_mla_a8) {
                ap.out_a8_codes = d_pf_a8_codes;
                ap.out_a8_deltas = d_pf_a8_deltas;
                ap.out_a8_only = true;
            }
            check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention sliding");
        } else {
            if (dense_n > 0U) {
                mla::MlaAttentionParams ap{};
                ap.qt = qt;
                ap.latent = lat_ptr;
                ap.sinks = sinks;
                ap.out = o_lat;
                ap.split_m = split_m;
                ap.split_l = split_l;
                ap.split_o = split_o;
                ap.rows = dense_n;
                ap.heads = H;
                ap.pos0 = pos0;
                ap.window = 0U;
                ap.max_splits = kMaxMlaSplits;
                ap.scale = attn_scale;
                ap.fast_flash_prefill = active_prefill_decision.flash_mla_prefill;
                if (fuse_mla_a8) {
                    ap.out_a8_codes = d_pf_a8_codes;
                    ap.out_a8_deltas = d_pf_a8_deltas;
                    ap.out_a8_only = true;
                }
                check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention indexed dense");
            }
            if (sparse_n > 0U) {
                mla::MlaAttentionParams ap{};
                ap.qt = qt + std::size_t{dense_n} * H * row_w;
                ap.latent = lat_ptr;
                ap.sinks = sinks;
                ap.out = o_lat + std::size_t{dense_n} * H * kl;
                ap.split_m = split_m;
                ap.split_l = split_l;
                ap.split_o = split_o;
                ap.sparse_lists = ilist;
                ap.sparse_counts = list_n;
                ap.list_stride = gi::max_tokens(preset::indexer);
                ap.rows = sparse_n;
                ap.heads = H;
                ap.pos0 = pos0 + dense_n;
                ap.window = 0U;
                ap.max_splits = kMaxMlaSplits;
                ap.scale = attn_scale;
                ap.fast_flash_prefill = active_prefill_decision.flash_mla_prefill;
                if (fuse_mla_a8) {
                    ap.out_a8_codes = d_pf_a8_codes + std::size_t{dense_n} * H * kl;
                    ap.out_a8_deltas = d_pf_a8_deltas + std::size_t{dense_n} * H * (kl / 32U);
                    ap.out_a8_only = true;
                }
                check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention indexed sparse");
            }
        }
        if (active_tm != nullptr) {
            check_cuda(cudaStreamSynchronize(stream), "mla_attn timing sync");
            active_tm->attn_mla +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mla0).count();
        }
        return fuse_mla_a8;
    }

    // Batched multi-slot cohort attention middle: per-row RoPE, per-slot KV & indexer cache store/pool/select,
    // graphed K_b absorption, and batched multi-slot MLA attention (1 token per active slot).
    void run_attn_pos_and_mla_cohort(const Hy4CudaLayerWeights& lw, std::uint32_t N, std::uint32_t max_pos,
                                     bool any_sparse, std::uint32_t pool_count,
                                     std::uint32_t slot0_row, std::uint32_t slot0_pos,
                                     bool any_mrope, const std::uint32_t* h_slots, const std::uint32_t* h_pos,
                                     const std::uint32_t* h_pslots, const std::uint32_t* h_pgroups,
                                     SegmentedGraphPool<TrunkGraphKey>::Entry* g_entry, std::size_t absorb_stage) {
        const std::uint32_t l = lw.layer;
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t rope = cfg.qk_rope;       // 64
        const std::uint32_t row_w = kl + rope;        // 576
        const float* cos_t = lw.indexed ? cos_idx : cos_swa;
        const float* sin_t = lw.indexed ? sin_idx : sin_swa;

        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       ckv, row_w, static_cast<const float*>(lw.attn_kv_a_norm->data),
                       ckv, row_w, N, kl, cfg.rms_eps, stream),
                   "attn_kv_a_norm");
        if (lw.indexed) {
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           ik, cfg.index_dim, static_cast<const float*>(lw.indexer_k_norm->data),
                           ik, cfg.index_dim, N, cfg.index_dim, cfg.rms_eps, stream),
                       "indexer k_norm");
        }
        const bool direct_q8 = direct_q8_qt(lw, N);
        if (!any_mrope) {
            check_cuda(mla::enqueue_rope_interleaved_bf16(
                           qv, N, H, H * qk, qk, cfg.qk_nope, rope / 2U, cos_t, sin_t, 0U, d_cohort_pos, stream,
                           nullptr, direct_q8 ? qt : nullptr, H * row_w, row_w, kl),
                       "cohort q rope");
            check_cuda(mla::enqueue_rope_interleaved_bf16(
                           ckv, N, 1U, row_w, row_w, kl, rope / 2U, cos_t, sin_t, 0U, d_cohort_pos, stream),
                       "cohort k rope");
        } else {
            for (std::uint32_t r = 0U; r < N; ++r) {
                const auto [cs, sn] = rope_tables_for_slot(h_slots[r], lw.indexed, h_pos[r], h_pos[r] + 1U);
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               qv + std::size_t{r} * H * qk, 1U, H, H * qk, qk, cfg.qk_nope, rope / 2U,
                               cs, sn, h_pos[r], nullptr, stream, nullptr,
                               direct_q8 ? qt + std::size_t{r} * H * row_w : nullptr, H * row_w, row_w, kl),
                           "cohort mrope q rope");
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               ckv + std::size_t{r} * row_w, 1U, 1U, row_w, row_w, kl, rope / 2U,
                               cs, sn, h_pos[r], nullptr, stream),
                           "cohort mrope k rope");
            }
        }
        check_cuda(mla::enqueue_store_bf16_rows_batched(
                       ckv, row_w, latent[l], N, row_w, d_cohort_slots, d_cohort_pos,
                       latent_slot_stride[l], latent_ring[l], stream),
                   "cohort store latent");

        if (lw.indexed) {
            check_cuda(mla::enqueue_store_bf16_rows_batched(
                           ik, cfg.index_dim, tkeys[l], N, cfg.index_dim, d_cohort_slots, d_cohort_pos,
                           tkeys_slot_stride, token_ring_slots, stream),
                       "cohort store tkeys");

            if (pool_count > 0U) {
                if (!any_mrope) {
                    mla::IndexerPoolParams pp{};
                    pp.token_ring = tkeys[l];
                    pp.ring_slots = token_ring_slots;
                    pp.w_value_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_value->data);
                    pp.w_gate_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_gate->data);
                    pp.ape = static_cast<const float*>(lw.indexer_ape->data);
                    pp.norm_w = static_cast<const float*>(lw.indexer_compressor_norm->data);
                    pp.cos_table = cos_idx;
                    pp.sin_table = sin_idx;
                    pp.group_keys = gkeys[l];
                    pp.first_group = 0U;
                    pp.num_groups = pool_count;
                    pp.rms_eps = cfg.rms_eps;
                    pp.slot_ids = d_pool_slots;
                    pp.group_ids = d_pool_groups;
                    pp.token_slot_stride = tkeys_slot_stride;
                    pp.group_slot_stride = gkeys_slot_stride;
                    check_cuda(mla::enqueue_indexer_pool_groups(pp, stream), "cohort indexer pool groups");
                } else {
                    for (std::uint32_t k = 0U; k < pool_count; ++k) {
                        const std::uint32_t ps = h_pslots[k];
                        const std::uint32_t pg = h_pgroups[k];
                        const auto [cs_p, sn_p] = rope_tables_for_slot(
                            ps, true, pg * cfg.index_ratio, pg * cfg.index_ratio + 1U);
                        mla::IndexerPoolParams pp{};
                        pp.token_ring = slot_tkeys(l, ps);
                        pp.ring_slots = token_ring_slots;
                        pp.w_value_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_value->data);
                        pp.w_gate_q8 = static_cast<const std::uint8_t*>(lw.indexer_compressor_gate->data);
                        pp.ape = static_cast<const float*>(lw.indexer_ape->data);
                        pp.norm_w = static_cast<const float*>(lw.indexer_compressor_norm->data);
                        pp.cos_table = cs_p;
                        pp.sin_table = sn_p;
                        pp.group_keys = slot_gkeys(l, ps);
                        pp.first_group = pg;
                        pp.num_groups = 1U;
                        pp.rms_eps = cfg.rms_eps;
                        check_cuda(mla::enqueue_indexer_pool_groups(pp, stream), "cohort mrope indexer pool group");
                    }
                }
            }

            if (any_sparse) {
                linear_q8_single(lw.indexer_attn_q_b, qa, iq, cfg.q_lora, cfg.index_heads * cfg.index_dim, N, true);
                if (!any_mrope) {
                    check_cuda(mla::enqueue_rope_interleaved_bf16(
                                   iq, N, cfg.index_heads, cfg.index_heads * cfg.index_dim,
                                   cfg.index_dim, cfg.index_dim / 2U, cfg.index_dim / 4U,
                                   cos_idx, sin_idx, 0U, d_cohort_pos, stream),
                               "cohort indexer q rope");
                } else {
                    for (std::uint32_t r = 0U; r < N; ++r) {
                        const auto [cs_q, sn_q] = rope_tables_for_slot(h_slots[r], true, h_pos[r], h_pos[r] + 1U);
                        check_cuda(mla::enqueue_rope_interleaved_bf16(
                                       iq + std::size_t{r} * cfg.index_heads * cfg.index_dim, 1U, cfg.index_heads,
                                       cfg.index_heads * cfg.index_dim, cfg.index_dim, cfg.index_dim / 2U,
                                       cfg.index_dim / 4U, cs_q, sn_q, h_pos[r], nullptr, stream),
                                   "cohort mrope indexer q rope");
                    }
                }
                linear_q8_single(lw.indexer_proj, xn, hw, cfg.hidden, cfg.index_heads, N, false);

                mla::IndexerSelectParams sp{};
                sp.group_keys = gkeys[l];
                sp.iq = iq;
                sp.hw = hw;
                sp.score_keys = skeys;
                sp.lists = ilist;
                sp.counts = list_n;
                sp.rows = N;
                sp.pos0 = 0U;
                sp.group_cap = group_cap;
                sp.pick_groups = gi::pick_count(preset::indexer);
                sp.ratio = cfg.index_ratio;
                sp.list_stride = gi::max_tokens(preset::indexer);
                sp.head_scale = kIndexHeadScale;
                sp.slot_ids = d_cohort_slots;
                sp.positions = d_cohort_pos;
                sp.group_slot_stride = gkeys_slot_stride;
                sp.max_pos = max_pos;
                check_cuda(mla::enqueue_indexer_score_select(sp, stream), "cohort indexer score select");

                if (df.on && slot0_row != UINT32_MAX && !gi::dense(preset::indexer, slot0_pos) &&
                    df.share_to_idx[l] != UINT32_MAX) {
                    const std::uint32_t di = df.share_to_idx[l];
                    const std::uint32_t stride = gi::max_tokens(preset::indexer);
                    const std::size_t dst_row = std::size_t{di} * df.sel_slots + (slot0_pos % df.sel_slots);
                    check_cuda(cudaMemcpyAsync(df.sel_lists + dst_row * stride, ilist + std::size_t{slot0_row} * stride,
                                               std::size_t{stride} * sizeof(std::uint32_t),
                                               cudaMemcpyDeviceToDevice, stream),
                               "cohort dfly capture sparse list");
                    check_cuda(cudaMemcpyAsync(df.sel_counts + dst_row, list_n + slot0_row, sizeof(std::uint32_t),
                                               cudaMemcpyDeviceToDevice, stream),
                               "cohort dfly capture sparse count");
                    df.sel_pos[dst_row] = slot0_pos;
                }
            }
        }

        // K_b absorb + pack BF16 qt (graphed when g_entry != nullptr).
        SegmentedGraphPool<TrunkGraphKey>::run_stage(g_entry, absorb_stage, stream, [&] {
            run_attn_absorb_qt(lw, N, false, direct_q8);
        });

        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(qk));
        const float* sinks = static_cast<const float*>(lw.attn_sinks->data);
        mla::MlaAttentionParams ap{};
        ap.qt = qt;
        ap.latent = latent[l];
        ap.sinks = sinks;
        ap.out = o_lat;
        ap.split_m = split_m;
        ap.split_l = split_l;
        ap.split_o = split_o;
        ap.rows = N;
        ap.heads = H;
        ap.pos0 = 0U;
        ap.max_splits = kMaxMlaSplits;
        ap.scale = attn_scale;
        ap.slot_ids = d_cohort_slots;
        ap.positions = d_cohort_pos;
        ap.latent_slot_stride = latent_slot_stride[l];
        ap.max_pos = max_pos;
        ap.split_max_rows = split_max_rows;
        if (!lw.indexed) {
            ap.window = cfg.window;
            ap.ring_mask = latent_ring[l] - 1U;
            check_cuda(mla::enqueue_mla_attention(ap, stream), "cohort mla attention sliding");
        } else {
            ap.window = 0U;
            if (any_sparse) {
                ap.sparse_lists = ilist;
                ap.sparse_counts = list_n;
                ap.list_stride = gi::max_tokens(preset::indexer);
            }
            check_cuda(mla::enqueue_mla_attention(ap, stream), "cohort mla attention indexed");
        }
    }

    enum class VerifyWarmup { none, split, staged };

    // Constructor only. Exercise the normal capture, first launch and sync on the
    // initial dense bucket. Other buckets stay lazy until their KV prefix exists.
    void prewarm_verify_graphs() {
        const auto limit = std::min({max_rows, max_head_rows, opts.context, i4::kMaxUnionRows});
        const std::uint32_t token = cfg.pad_token == 0U ? 1U : 0U;
        if (token >= cfg.vocab) return;
        auto& tokens = slot_tokens[0];
        for (std::uint32_t rows = 1U; rows <= limit; ++rows) {
            tokens.assign(rows, token);
            run_chunk(0U, tokens, 0U, true, false, false, true, {}, VerifyWarmup::split);
            if (async_engram.worker.joinable() && !engram_span_starts.empty()) {
                run_chunk(0U, tokens, 0U, true, false, false, true, {}, VerifyWarmup::staged);
            }
        }
        last_time = {};
    }

    // Executes R tokens starting at pos0 on `slot` through all active trunk layers, optionally running the LM head
    // on either all R rows (head_all = true) or just the last row R-1 (head_last = true).
    void run_chunk(std::uint32_t slot, std::span<const std::uint32_t> chunk, std::uint32_t pos0,
                   bool head_all, bool head_last, bool copy_logits_to_host, bool speculative,
                   std::span<const std::uint32_t> next_chunk_lookahead = {},
                   VerifyWarmup warmup = VerifyWarmup::none) {
        validate_chunk(chunk, pos0);
        const auto R = static_cast<std::uint32_t>(chunk.size());
        if (head_all && R > max_head_rows) {
            throw std::invalid_argument("hy4 cuda forward: head_rows exceeds max_head_rows");
        }

        const auto t_total0 = std::chrono::steady_clock::now();
        StepTimingMs tm{};

        // 0. Kick off (or adopt cross-chunk lookahead for) async Engram NVMe read-ahead immediately so it overlaps
        // with embedding + layers 0..30.
        EngramIdleGuard idle_guard{this};
        const std::uint32_t cur_engram_bank = kick_engram_prefetch(slot, pos0, R, speculative);
        bool lookahead_kicked = false;

        // Use whole-span d_pos0 CUDA Graphs (5 spans split strictly at Engram layers, or 1 graph when Engram inactive)
        // for slot-0 R <= 8 decode/verify when not doing per-stage timing; fallback cleanly to segmented/eager graphs
        // under STRIX_HY4_CUDA_WHOLE_GRAPHS=0, on pos0 straddling 2048, or on pos0 >= 2048 with DFly2 sparse capture.
        active_mma_min_rows = mma1_min_rows_cfg;
        nvfp4_decode = R <= 8U && scaffold->summary().nvfp4_dense_bytes != 0;
        active_prefill_decision = ::strix::exec::admit_prefill_operands(
            prefill_policy, ::strix::exec::PrefillPassContext{R, speculative, /*cohort=*/false});
        active_tm = timing ? &tm : nullptr;
        const bool chunk_mma = (R >= active_mma_min_rows && opts.q8_prefill_mma1);
        const bool fuse_hc = fused_hc_expand_enabled;
        const bool fuse_head_hc = fuse_hc && (head_all || (head_last && R == 1U)) && (R <= max_head_rows);
        const bool want_head = head_all || head_last;
        const std::uint32_t head_rows = head_all ? R : 1U;
        if (want_head && head_rows > max_head_rows) {
            throw std::invalid_argument("hy4 cuda forward: head_rows exceeds max_head_rows");
        }
        const auto& layers = scaffold->layers();
        const auto& gl = scaffold->globals();
        const auto emb_w = make_dense_weight(gl.token_embd, cfg.hidden, cfg.vocab);

        const auto* slot_img = slot_image(slot);
        const bool has_image_override = (slot_img != nullptr && pos0 < slot_img->override_until);
        const bool all_dense = gi::dense(preset::indexer, pos0 + R - 1U);
        const bool all_sparse = !gi::dense(preset::indexer, pos0);
        const bool whole_pos_ok = all_dense || all_sparse;
        const bool use_whole_graphs =
            whole_graphs_enabled && !timing && (slot == 0U) && (R <= i4::kMaxUnionRows) && whole_pos_ok &&
            !has_image_override;

        if (use_whole_graphs) {
            upload_decode(pos0, chunk, async_engram.active);

            const bool engram_on =
                async_engram.worker.joinable() && async_engram.active && !engram_span_starts.empty();
            const bool sparse_mode = all_sparse;
            const std::uint32_t end_kv = pos0 + R;
            std::uint32_t dense_split_max_kv = 2048U;
            if (!sparse_mode && end_kv <= 512U) {
                // Round the last row's prefix up to a pair of 64-key splits.
                dense_split_max_kv = short_mla_buckets ? ((end_kv + 127U) / 128U) * 128U : 512U;
            }
            const std::uint32_t kv_bucket = sparse_mode ? 0U : dense_split_max_kv;

            const bool use_screened_q8 = want_head && !copy_logits_to_host && screened_q8 && screened_q8->usable() &&
                                         head_rows <= screened_q8->max_lanes();
            const bool use_screened_bf16 = want_head && !copy_logits_to_host && !use_screened_q8 && screened_bf16 &&
                                           screened_bf16->usable() && head_rows <= screened_bf16->max_lanes();
            const bool use_screened = use_screened_q8 || use_screened_bf16;
            const cc::DenseArith lm_arith =
                (head_rows >= active_mma_min_rows && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
            const bool capture_dfly_hidden = want_head && !head_all && df.on;
            const std::uint8_t head_mode = !want_head ? 0U : ((head_all || R == 1U) ? 2U : 1U);

            // Only join an already completed job (R=1..8), unless opted into a bounded host grace wait.
            // A cold read that exceeds the wait overlaps the earlier spans via the 5-graph split path.
            bool all_staged = false;
            if (engram_on && R >= 1U && R <= i4::kMaxUnionRows && active_engram_ordinals > 0U) {
                std::unique_lock<std::mutex> lk(async_engram.mu);
                if (warmup == VerifyWarmup::staged) {
                    async_engram.cv_done.wait(lk, [&] { return !async_engram.busy; });
                } else if (engram_host_wait_us > 0U && warmup != VerifyWarmup::split && async_engram.busy &&
                           async_engram.job.R == R &&
                           (async_engram.job.stage_bank % kEngramStageBanks) == (cur_engram_bank % kEngramStageBanks)) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto deadline = t0 + std::chrono::microseconds(engram_host_wait_us);
                    // Spin under a tight deadline instead of MSVC wait_for, whose ms timer granularity can overshoot to 15 ms.
                    while (async_engram.busy && std::chrono::steady_clock::now() < deadline) {
                        lk.unlock();
                        std::this_thread::yield();
                        lk.lock();
                    }
                    if (engram_wait_stats) {
                        engram_wait_ms_total +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                }
                all_staged = warmup != VerifyWarmup::split && !async_engram.busy && !async_engram.error &&
                             async_engram.job.R == R &&
                             (async_engram.job.stage_bank % kEngramStageBanks) == (cur_engram_bank % kEngramStageBanks) &&
                             async_engram.ready[active_engram_ordinals - 1U];
                for (std::uint32_t ord = 0U; all_staged && ord < active_engram_ordinals; ++ord) {
                    all_staged = async_engram.ready[ord];
                }
                if (engram_wait_stats && !all_staged && warmup != VerifyWarmup::split) {
                    if (async_engram.busy) {
                        ++engram_reason_busy;
                        for (std::uint32_t ord = 0U; ord < active_engram_ordinals && ord < 4U; ++ord) {
                            if (!async_engram.ready[ord]) ++engram_reason_ord_not_ready[ord];
                        }
                    } else if (async_engram.error) {
                        ++engram_reason_err;
                    } else if (async_engram.job.R != R) {
                        ++engram_reason_wrong_R;
                    } else if ((async_engram.job.stage_bank % kEngramStageBanks) !=
                               (cur_engram_bank % kEngramStageBanks)) {
                        ++engram_reason_wrong_bank;
                    } else {
                        for (std::uint32_t ord = 0U; ord < active_engram_ordinals && ord < 4U; ++ord) {
                            if (!async_engram.ready[ord]) ++engram_reason_ord_not_ready[ord];
                        }
                    }
                }
            }
            if (all_staged) wait_engram_h2d_on_stream(cur_engram_bank, active_engram_ordinals - 1U);
            if (engram_wait_stats && engram_on) {
                ++engram_whole_steps;
                if (all_staged) ++engram_whole_all_staged;
                else ++engram_whole_split_launches;
            }
            auto* wg = whole_trunk_graphs.find_or_create(WholeSpanGraphKey{
                R, kv_bucket, head_mode, static_cast<std::uint8_t>(engram_on ? cur_engram_bank : 0U),
                chunk_mma, lm_arith == cc::DenseArith::mma1, use_screened, engram_on, capture_dfly_hidden, all_staged});

            auto emit_layer_range = [&](std::uint32_t l_begin, std::uint32_t l_end) {
                bool attn_hc_done = false;
                for (std::uint32_t l = l_begin; l < l_end; ++l) {
                    const auto& lw = layers[l];
                    run_attn_pre_rope(lw, R, attn_hc_done);
                    run_attn_pos_and_mla_dpos0(lw, R, sparse_mode, dense_split_max_kv);
                    const bool next_in_span = (l + 1U < l_end);
                    const Hy4CudaLayerWeights* next_hc_lw = (fuse_hc && next_in_span) ? &layers[l + 1U] : nullptr;
                    const bool fuse_last_head = fuse_head_hc && (l + 1U == active_layers);
                    run_attn_post_mla(lw, R, fuse_hc);
                    run_ffn_body(lw, R, fuse_hc, next_hc_lw, fuse_last_head);
                    attn_hc_done = (next_hc_lw != nullptr);
                }
            };

            auto emit_tail_head = [&] {
                if (!want_head) return;
                namespace hp = ::strix::cuda::core::head_argmax;
                const float* x_head = head_all ? x0 : (x0 + std::size_t{R - 1U} * 4U * cfg.hidden);
                if (!fuse_head_hc) {
                    run_hc_collapse_rms(hc_head, x_head, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                        gl.output_norm, head_rows, d_rows_hidden);
                }
                if (use_screened_q8) {
                    check_cuda(screened_q8->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                    head_rows, cfg.hidden),
                               "whole lm_head screened q8");
                } else if (use_screened_bf16) {
                    check_cuda(screened_bf16->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                      head_rows, cfg.hidden),
                               "whole lm_head screened bf16");
                } else {
                    const auto lm_w = make_dense_weight(gl.output, cfg.hidden, cfg.vocab);
                    check_cuda(cc::dense_rows(lm_w, d_rows_hidden, d_logits, head_rows, nullptr, stream, lm_arith),
                               "whole lm_head dense_rows");
                    check_cuda(cc::argmax_rows(d_logits, cfg.vocab, head_rows, d_argmax_out, d_argmax_ws, stream),
                               "whole argmax_rows");
                }
                if (capture_dfly_hidden) {
                    check_cuda(cudaMemcpyAsync(df.prev_hidden, d_rows_hidden, std::size_t{cfg.hidden} * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream),
                               "whole dfly retain predecessor hidden");
                }
            };

            if (!engram_on || all_staged) {
                SegmentedGraphPool<WholeSpanGraphKey>::run_stage(wg, 0U, stream, [&] {
                    check_cuda(cc::embedding_rows(emb_w, d_decode->tokens, xn, R, stream), "whole embedding_rows");
                    check_cuda(mla::enqueue_broadcast_4stream(xn, x0, R, cfg.hidden, stream), "whole broadcast_4stream");
                    std::uint32_t begin = 0U;
                    if (all_staged) {
                        for (const auto start : engram_span_starts) {
                            emit_layer_range(begin, start);
                            run_engram_gpu(layers[start], engram_ordinals[start], cur_engram_bank,
                                           R, tm.engram_gpu, d_decode->gates);
                            begin = start;
                        }
                    }
                    emit_layer_range(begin, active_layers);
                    emit_tail_head();
                });
                if (!speculative && !next_chunk_lookahead.empty()) {
                    (void)cudaStreamQuery(stream);
                    lookahead_kicked =
                        kick_engram_lookahead(slot, pos0 + R, next_chunk_lookahead, cur_engram_bank ^ 1U);
                }
            } else {
                // 5 whole-span graphs split strictly at the 4 Engram-injected layers!
                const std::uint32_t span0_end = engram_span_starts[0];
                SegmentedGraphPool<WholeSpanGraphKey>::run_stage(wg, 0U, stream, [&] {
                    check_cuda(cc::embedding_rows(emb_w, d_decode->tokens, xn, R, stream), "whole embedding_rows");
                    check_cuda(mla::enqueue_broadcast_4stream(xn, x0, R, cfg.hidden, stream), "whole broadcast_4stream");
                    emit_layer_range(0U, span0_end);
                });

                for (std::size_t s = 0U; s < engram_span_starts.size(); ++s) {
                    const std::uint32_t l_start = engram_span_starts[s];
                    const std::uint32_t l_end =
                        (s + 1U < engram_span_starts.size()) ? engram_span_starts[s + 1U] : active_layers;
                    const std::uint32_t ord_slot = engram_ordinals[l_start];
                    (void)wait_engram_ordinal(ord_slot, tm.engram_io);
                    wait_engram_h2d_on_stream(cur_engram_bank, ord_slot);
                    const bool is_last_span = (s + 1U == engram_span_starts.size());
                    SegmentedGraphPool<WholeSpanGraphKey>::run_stage(wg, s + 1U, stream, [&] {
                        run_engram_gpu(layers[l_start], ord_slot, cur_engram_bank, R, tm.engram_gpu, d_decode->gates);
                        emit_layer_range(l_start, l_end);
                        if (is_last_span) emit_tail_head();
                    });
                    if (is_last_span && !speculative && !next_chunk_lookahead.empty()) {
                        (void)cudaStreamQuery(stream);
                        lookahead_kicked =
                            kick_engram_lookahead(slot, pos0 + R, next_chunk_lookahead, cur_engram_bank ^ 1U);
                    }
                }
            }

            if (capture_dfly_hidden) {
                df.prev_pos = pos0 + R - 1U;
            }
            if (want_head) {
                auto* argmax_h = h_argmax_pin.as<std::uint32_t>();
                check_cuda(cudaMemcpyAsync(argmax_h, d_argmax_out, std::size_t{head_rows} * sizeof(std::uint32_t),
                                           cudaMemcpyDeviceToHost, stream),
                           "whole argmax D2H");
                if (copy_logits_to_host) {
                    host_logits.resize(std::size_t{head_rows} * cfg.vocab);
                    check_cuda(cudaMemcpyAsync(host_logits.data(), d_logits,
                                               host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                               "whole logits D2H");
                }
                check_cuda(cudaStreamSynchronize(stream), "whole head sync");
                host_greedy.assign(argmax_h, argmax_h + head_rows);
            } else {
                check_cuda(cudaStreamSynchronize(stream), "whole chunk sync");
            }
            if (sparse_mode && df.on) {
                // Replay writes the device ring even for verify chunks without a head.
                for (std::uint32_t i = 0; i < df.layers; ++i) {
                    for (std::uint32_t r = 0; r < R; ++r) {
                        const auto pos = pos0 + r;
                        df.sel_pos[std::size_t{i} * df.sel_slots + pos % df.sel_slots] = pos;
                    }
                }
            }
            if (engram_on) finish_engram_bank(cur_engram_bank);

            if (lookahead_kicked) idle_guard.dismiss();
            tm.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
            last_time = tm;
            return;
        }

        if (async_engram.active) {
            check_cuda(cudaMemcpyAsync(d_gate_off, h_gate_off_pin.as<std::uint8_t>(), R,
                                       cudaMemcpyHostToDevice, stream), "engram gate_off H2D");
        }
        auto* tok_h = h_tok_pin.as<std::uint32_t>();
        std::memcpy(tok_h, chunk.data(), std::size_t{R} * sizeof(std::uint32_t));
        check_cuda(cudaMemcpyAsync(d_tok_ids, tok_h, std::size_t{R} * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "token ids H2D");
        // Segmented / eager fallback path (prefill R > 8, timing, slot > 0, straddling 2048, sparse DFly2, image override, or STRIX_HY4_CUDA_WHOLE_GRAPHS=0).
        const bool use_graphs = graphs_enabled && !timing && (R <= i4::kMaxUnionRows) && !has_image_override;
        auto* tg = use_graphs ? trunk_graphs.find_or_create(TrunkGraphKey{R, chunk_mma, fuse_head_hc, nvfp4_decode}) : nullptr;

        // 1. Embedding + optional image splice + 4-stream broadcast (and fused with layer 0 pre_rope when graphed and L0 has no Engram).
        const auto t_emb0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool fuse_l0_pre = (tg != nullptr) && (engram_ordinals[0] == UINT32_MAX);
        SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, 0U, stream, [&] {
            check_cuda(cc::embedding_rows(emb_w, d_tok_ids, xn, R, stream), "embedding_rows");
            if (has_image_override) {
                splice_image_embeddings_range(slot_img, chunk.data(), pos0, R, xn);
            }
            check_cuda(mla::enqueue_broadcast_4stream(xn, x0, R, cfg.hidden, stream), "broadcast_4stream");
            if (fuse_l0_pre) {
                run_attn_pre_rope(layers[0], R, false);
            }
        });
        if (timing) {
            check_cuda(cudaStreamSynchronize(stream), "embed timing sync");
            tm.embed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_emb0).count();
        }

        // 2. 42 trunk layers.
        // Fuses hc_expand + next hc_mix_collapse_rms across all sublayer, non-Engram layer, and final-head boundaries
        // (0 ULP exact), and when graphed fuses post_mla_ffn[l] with pre_rope[l+1] across non-Engram boundaries.
        std::uint32_t chunk_dense_n = 0U;
        while (chunk_dense_n < R && gi::dense(preset::indexer, pos0 + chunk_dense_n)) ++chunk_dense_n;
        const bool precompute_hw = (tg == nullptr) && (chunk_dense_n < R) && active_prefill_decision.q8_a8_imma;
        bool pre_rope_done = fuse_l0_pre;
        bool attn_hc_done = false;
        bool attn_xn_a8_ready = false;
        bool qa_a8_ready = false;
        bool hw_ready = false;
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            const auto& lw = layers[l];
            const std::size_t st_base = 1U + 3U * static_cast<std::size_t>(l);
            if (engram_ordinals[l] != UINT32_MAX) {
                const std::uint32_t ord_slot = engram_ordinals[l];
                run_engram(lw, ord_slot, cur_engram_bank, pos0, R, tm.engram_io, tm.engram_gpu);
                attn_xn_a8_ready = false;
                // Right after the last Engram layer (layer 31), kick chunk c+1's prefetch into the alternate
                // double-buffered pinned stage bank so Ord 0 overlaps with layers 31..41!
                if (!speculative && !lookahead_kicked && !next_chunk_lookahead.empty() &&
                    (ord_slot + 1U == active_engram_ordinals)) {
                    if (!timing) (void)cudaStreamQuery(stream);
                    lookahead_kicked =
                        kick_engram_lookahead(slot, pos0 + R, next_chunk_lookahead, cur_engram_bank ^ 1U);
                }
            }

            const auto t_a0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!pre_rope_done) {
                const std::uint32_t hw_dn = (precompute_hw && lw.indexed) ? chunk_dense_n : UINT32_MAX;
                SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, st_base + 0U, stream, [&] {
                    qa_a8_ready = run_attn_pre_rope(lw, R, attn_hc_done, attn_xn_a8_ready, hw_dn);
                });
                hw_ready = (hw_dn < R);
                if (timing) {
                    check_cuda(cudaStreamSynchronize(stream), "attn_pre timing sync");
                    tm.attn_proj +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
                }
            }
            const bool o_lat_a8_ready =
                run_attn_pos_and_mla(lw, slot, pos0, R, tg, st_base + 1U, qa_a8_ready, hw_ready);

            const bool next_is_plain = (l + 1U < active_layers) && (engram_ordinals[l + 1U] == UINT32_MAX);
            const bool fuse_next_pre = (tg != nullptr) && next_is_plain;
            const Hy4CudaLayerWeights* next_hc_lw = (fuse_hc && next_is_plain) ? &layers[l + 1U] : nullptr;
            const bool fuse_last_head = fuse_head_hc && (l + 1U == active_layers);
            if (timing) {
                const bool ffn_xn_a8_ready = run_attn_post_mla(lw, R, fuse_hc, o_lat_a8_ready);
                check_cuda(cudaStreamSynchronize(stream), "attn timing sync");
                tm.attention += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
                const auto t_f0 = std::chrono::steady_clock::now();
                const double moe_before = tm.ffn_moe;
                attn_xn_a8_ready = run_ffn_body(lw, R, fuse_hc, next_hc_lw, fuse_last_head, ffn_xn_a8_ready);
                check_cuda(cudaStreamSynchronize(stream), "ffn timing sync");
                const double ffn_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f0).count();
                tm.ffn += ffn_ms;
                tm.ffn_dense += std::max(0.0, ffn_ms - (tm.ffn_moe - moe_before));
                pre_rope_done = false;
                attn_hc_done = (next_hc_lw != nullptr);
            } else {
                bool next_xn_a8 = false;
                SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, st_base + 2U, stream, [&] {
                    const bool ffn_xn_a8_ready = run_attn_post_mla(lw, R, fuse_hc, o_lat_a8_ready);
                    next_xn_a8 = run_ffn_body(lw, R, fuse_hc, next_hc_lw, fuse_last_head, ffn_xn_a8_ready);
                    if (fuse_next_pre) {
                        qa_a8_ready = run_attn_pre_rope(layers[l + 1U], R, next_hc_lw != nullptr, next_xn_a8);
                        hw_ready = false;
                    }
                });
                pre_rope_done = fuse_next_pre;
                attn_hc_done = !fuse_next_pre && (next_hc_lw != nullptr);
                attn_xn_a8_ready = !fuse_next_pre && next_xn_a8;
                if ((l & 3U) == 0U) (void)cudaStreamQuery(stream);
            }
        }

        // 3. Output head + greedy argmax (writes output_norm hidden into d_rows_hidden for DFly2!).
        if (want_head) {
            const auto t_h0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const float* x_head = head_all ? x0 : (x0 + std::size_t{R - 1U} * 4U * cfg.hidden);
            namespace hp = ::strix::cuda::core::head_argmax;
            const bool use_screened_q8 = !copy_logits_to_host && screened_q8 && screened_q8->usable() &&
                                         head_rows <= screened_q8->max_lanes();
            const bool use_screened_bf16 = !copy_logits_to_host && !use_screened_q8 && screened_bf16 &&
                                           screened_bf16->usable() && head_rows <= screened_bf16->max_lanes();
            const bool use_screened = use_screened_q8 || use_screened_bf16;
            const cc::DenseArith lm_arith =
                (head_rows >= active_mma_min_rows && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
            auto* hg = use_graphs
                ? head_graphs.find_or_create(HeadGraphKey{R, head_all || R == 1U, lm_arith == cc::DenseArith::mma1,
                                                          use_screened, fuse_head_hc})
                : nullptr;
            if (use_screened) {
                SegmentedGraphPool<HeadGraphKey>::run_stage(hg, 0U, stream, [&] {
                    if (!fuse_head_hc) {
                        run_hc_collapse_rms(hc_head, x_head, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                            gl.output_norm, head_rows, d_rows_hidden);
                    }
                    if (use_screened_q8) {
                        check_cuda(screened_q8->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                        head_rows, cfg.hidden),
                                   "lm_head screened q8");
                    } else {
                        check_cuda(screened_bf16->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                          head_rows, cfg.hidden),
                                   "lm_head screened bf16");
                    }
                });
            } else {
                const auto lm_w = make_dense_weight(gl.output, cfg.hidden, cfg.vocab);
                SegmentedGraphPool<HeadGraphKey>::run_stage(hg, 0U, stream, [&] {
                    if (!fuse_head_hc) {
                        run_hc_collapse_rms(hc_head, x_head, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                            gl.output_norm, head_rows, d_rows_hidden);
                    }
                    check_cuda(cc::dense_rows(lm_w, d_rows_hidden, d_logits, head_rows, nullptr, stream, lm_arith),
                               "lm_head dense_rows");
                    check_cuda(cc::argmax_rows(d_logits, cfg.vocab, head_rows, d_argmax_out, d_argmax_ws, stream),
                               "argmax_rows");
                });
            }

            // Non-speculative single-tail passes on slot 0 immediately retain predecessor hidden for DFly2.
            if (slot == 0U && !head_all && df.on) {
                dfly_capture_hidden_device(d_rows_hidden, pos0 + R - 1U);
            }

            auto* argmax_h = h_argmax_pin.as<std::uint32_t>();
            check_cuda(cudaMemcpyAsync(argmax_h, d_argmax_out, std::size_t{head_rows} * sizeof(std::uint32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "argmax D2H");
            if (copy_logits_to_host) {
                host_logits.resize(std::size_t{head_rows} * cfg.vocab);
                check_cuda(cudaMemcpyAsync(host_logits.data(), d_logits,
                                           host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                           "logits D2H");
            }
            check_cuda(cudaStreamSynchronize(stream), "head sync");
            host_greedy.assign(argmax_h, argmax_h + head_rows);
            if (timing) {
                tm.head = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
            }
        } else {
            check_cuda(cudaStreamSynchronize(stream), "chunk sync");
        }
        if (async_engram.active) finish_engram_bank(cur_engram_bank);

        if (lookahead_kicked) idle_guard.dismiss();
        active_tm = nullptr;
        tm.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        last_time = tm;
    }

    // Batched multi-slot decode: runs one forward pass for N active slots simultaneously, reading all trunk
    // weights ONCE across all N slots (with segmented CUDA Graphs across all N <= max_head_rows).
    void run_cohort(std::span<const std::uint32_t> slots_in, std::span<const std::uint32_t> toks_in,
                    bool copy_logits_to_host) {
        const auto N = static_cast<std::uint32_t>(slots_in.size());
        if (N == 0U || slots_in.size() != toks_in.size() || N > num_slots || N > max_head_rows) {
            throw std::invalid_argument("hy4 cuda forward: invalid cohort batch size");
        }

        std::array<std::uint8_t, kMaxSlots> seen{};
        auto* h_slots = h_cohort_slots_pin.as<std::uint32_t>();
        auto* h_pos = h_cohort_pos_pin.as<std::uint32_t>();
        auto* h_toks = h_tok_pin.as<std::uint32_t>();
        auto* h_pslots = h_pool_slots_pin.as<std::uint32_t>();
        auto* h_pgroups = h_pool_groups_pin.as<std::uint32_t>();

        std::uint32_t max_pos = 0U;
        bool any_sparse = false;
        std::uint32_t pool_count = 0U;
        std::uint32_t slot0_row = UINT32_MAX;
        std::uint32_t slot0_pos = 0U;

        for (std::uint32_t r = 0U; r < N; ++r) {
            const std::uint32_t s = slots_in[r];
            const std::uint32_t tok = toks_in[r];
            if (s >= num_slots) throw std::out_of_range("hy4 cuda forward: cohort slot index out of range");
            if (seen[s] != 0U) throw std::invalid_argument("hy4 cuda forward: duplicate slot ID in cohort");
            seen[s] = 1U;
            if (slot_pending_rows[s] != 0U) {
                throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending on cohort slot");
            }
            const std::uint32_t p = slot_pos[s];
            if (p >= opts.context) {
                throw std::out_of_range("hy4 cuda forward: cohort slot exceeds allocated context");
            }
            if (tok >= cfg.vocab) {
                throw std::out_of_range("hy4 cuda forward: cohort token ID outside vocab");
            }
            h_slots[r] = s;
            h_pos[r] = p;
            h_toks[r] = tok;
            if (p > max_pos) max_pos = p;
            if (!gi::dense(preset::indexer, p)) any_sparse = true;
            if ((p + 1U) % cfg.index_ratio == 0U) {
                h_pslots[pool_count] = s;
                h_pgroups[pool_count] = p / cfg.index_ratio;
                ++pool_count;
            }
            if (s == 0U) {
                slot0_row = r;
                slot0_pos = p;
            }
        }

        wait_engram_idle();
        CohortRollbackGuard rollback{this, slots_in, false};
        for (std::uint32_t r = 0U; r < N; ++r) {
            slot_tokens[slots_in[r]].push_back(toks_in[r]);
        }

        const auto t_total0 = std::chrono::steady_clock::now();
        StepTimingMs tm{};

        // 0. Kick async Engram NVMe/CLOCK prefetch for all N active slots.
        // Decode cohorts strictly never admit BM=64 prefill IMMA (enforced by shared PrefillOperandPolicy).
        const auto& summary = scaffold->summary();
        nvfp4_decode = N <= summary.nvfp4_cohort_max_rows && summary.nvfp4_dense_bytes != 0;
        active_prefill_decision = ::strix::exec::admit_prefill_operands(
            prefill_policy, ::strix::exec::PrefillPassContext{N, /*speculative=*/false, /*cohort=*/true});
        active_tm = timing ? &tm : nullptr;
        EngramIdleGuard idle_guard{this};
        kick_engram_prefetch_cohort(slots_in, std::span<const std::uint32_t>(h_pos, N), toks_in);

        // 1. Single H2D transfer of token IDs, slot IDs, positions, and closing indexer groups before layer 0.
        const auto t_emb0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        check_cuda(cudaMemcpyAsync(d_tok_ids, h_toks, std::size_t{N} * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "cohort token ids H2D");
        check_cuda(cudaMemcpyAsync(d_cohort_slots, h_slots, std::size_t{N} * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "cohort slot ids H2D");
        check_cuda(cudaMemcpyAsync(d_cohort_pos, h_pos, std::size_t{N} * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "cohort pos H2D");
        if (pool_count > 0U) {
            check_cuda(cudaMemcpyAsync(d_pool_slots, h_pslots, std::size_t{pool_count} * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "cohort pool slots H2D");
            check_cuda(cudaMemcpyAsync(d_pool_groups, h_pgroups, std::size_t{pool_count} * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "cohort pool groups H2D");
        }

        // Use Blackwell Tensor Core MMA1 for cohort sizes >= mma1_min_rows_cfg (fallback >= 4 when mma1_r2 off).
        bool any_image_override = false;
        for (std::uint32_t r = 0U; r < N; ++r) {
            const auto* img = slot_image(h_slots[r]);
            if (img != nullptr && h_pos[r] < img->override_until) {
                any_image_override = true;
                break;
            }
        }
        active_mma_min_rows = mma1_r2_enabled ? mma1_min_rows_cfg : 4U;
        const bool cohort_mma = (N >= active_mma_min_rows && opts.q8_prefill_mma1);
        const bool fuse_hc = fused_hc_expand_enabled;
        const bool fuse_head_hc = fuse_hc;
        const bool use_graphs = graphs_enabled && !timing && (N <= max_head_rows) && !any_image_override;
        auto* tg = use_graphs ? trunk_graphs.find_or_create(TrunkGraphKey{N, cohort_mma, fuse_head_hc, nvfp4_decode}) : nullptr;
        const auto& layers = scaffold->layers();

        const auto emb_w = make_dense_weight(scaffold->globals().token_embd, cfg.hidden, cfg.vocab);
        const bool fuse_l0_pre = (tg != nullptr) && (engram_ordinals[0] == UINT32_MAX);
        SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, 0U, stream, [&] {
            check_cuda(cc::embedding_rows(emb_w, d_tok_ids, xn, N, stream), "cohort embedding_rows");
            if (any_image_override) {
                for (std::uint32_t r = 0U; r < N; ++r) {
                    splice_image_embeddings_range(slot_image(h_slots[r]), &toks_in[r], h_pos[r], 1U,
                                                  xn + std::size_t{r} * cfg.hidden, r);
                }
            }
            check_cuda(mla::enqueue_broadcast_4stream(xn, x0, N, cfg.hidden, stream), "cohort broadcast_4stream");
            if (fuse_l0_pre) {
                run_attn_pre_rope(layers[0], N, false);
            }
        });
        if (timing) {
            check_cuda(cudaStreamSynchronize(stream), "cohort embed timing sync");
            tm.embed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_emb0).count();
        }

        // 2. 42 trunk layers — weights read ONCE across all N cohort slots!
        bool pre_rope_done = fuse_l0_pre;
        bool attn_hc_done = false;
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            const auto& lw = layers[l];
            const std::size_t st_base = 1U + 3U * static_cast<std::size_t>(l);
            if (engram_ordinals[l] != UINT32_MAX) {
                run_engram(lw, engram_ordinals[l], 0U, 0U, N, tm.engram_io, tm.engram_gpu);
            }

            const auto t_a0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!pre_rope_done) {
                SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, st_base + 0U, stream, [&] {
                    run_attn_pre_rope(lw, N, attn_hc_done);
                });
            }
            run_attn_pos_and_mla_cohort(lw, N, max_pos, any_sparse, pool_count, slot0_row, slot0_pos,
                                        any_image_override, h_slots, h_pos, h_pslots, h_pgroups, tg, st_base + 1U);

            const bool next_is_plain = (l + 1U < active_layers) && (engram_ordinals[l + 1U] == UINT32_MAX);
            const bool fuse_next_pre = (tg != nullptr) && next_is_plain;
            const Hy4CudaLayerWeights* next_hc_lw = (fuse_hc && next_is_plain) ? &layers[l + 1U] : nullptr;
            const bool fuse_last_head = fuse_head_hc && (l + 1U == active_layers);
            if (timing) {
                run_attn_post_mla(lw, N, fuse_hc);
                check_cuda(cudaStreamSynchronize(stream), "cohort attn timing sync");
                tm.attention += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
                const auto t_f0 = std::chrono::steady_clock::now();
                run_ffn_body(lw, N, fuse_hc, next_hc_lw, fuse_last_head);
                check_cuda(cudaStreamSynchronize(stream), "cohort ffn timing sync");
                tm.ffn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f0).count();
                pre_rope_done = false;
                attn_hc_done = (next_hc_lw != nullptr);
            } else {
                SegmentedGraphPool<TrunkGraphKey>::run_stage(tg, st_base + 2U, stream, [&] {
                    run_attn_post_mla(lw, N, fuse_hc);
                    run_ffn_body(lw, N, fuse_hc, next_hc_lw, fuse_last_head);
                    if (fuse_next_pre) {
                        run_attn_pre_rope(layers[l + 1U], N, next_hc_lw != nullptr);
                    }
                });
                pre_rope_done = fuse_next_pre;
                attn_hc_done = !fuse_next_pre && (next_hc_lw != nullptr);
                if ((l & 3U) == 0U) (void)cudaStreamQuery(stream);
            }
        }

        // 3. Batched LM head + greedy argmax across all N slots (reads LM head ONCE!).
        const auto t_h0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto& gl = scaffold->globals();
        namespace hp = ::strix::cuda::core::head_argmax;
        const bool use_screened_q8 = !copy_logits_to_host && screened_q8 && screened_q8->usable() &&
                                     N <= screened_q8->max_lanes();
        const bool use_screened_bf16 = !copy_logits_to_host && !use_screened_q8 && screened_bf16 &&
                                       screened_bf16->usable() && N <= screened_bf16->max_lanes();
        const bool use_screened = use_screened_q8 || use_screened_bf16;
        const cc::DenseArith lm_arith =
            (N >= active_mma_min_rows && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
        auto* hg = use_graphs
            ? head_graphs.find_or_create(HeadGraphKey{N, true, lm_arith == cc::DenseArith::mma1,
                                                      use_screened, fuse_head_hc})
            : nullptr;
        if (use_screened) {
            SegmentedGraphPool<HeadGraphKey>::run_stage(hg, 0U, stream, [&] {
                if (!fuse_head_hc) {
                    run_hc_collapse_rms(hc_head, x0, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                        gl.output_norm, N, d_rows_hidden);
                }
                if (use_screened_q8) {
                    check_cuda(screened_q8->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                    N, cfg.hidden),
                               "cohort lm_head screened q8");
                } else {
                    check_cuda(screened_bf16->enqueue(d_rows_hidden, hp::EmitIndexOrNone{d_argmax_out}, stream,
                                                      N, cfg.hidden),
                               "cohort lm_head screened bf16");
                }
            });
        } else {
            const auto lm_w = make_dense_weight(gl.output, cfg.hidden, cfg.vocab);
            SegmentedGraphPool<HeadGraphKey>::run_stage(hg, 0U, stream, [&] {
                if (!fuse_head_hc) {
                    run_hc_collapse_rms(hc_head, x0, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                        gl.output_norm, N, d_rows_hidden);
                }
                check_cuda(cc::dense_rows(lm_w, d_rows_hidden, d_logits, N, nullptr, stream, lm_arith),
                           "cohort lm_head dense_rows");
                check_cuda(cc::argmax_rows(d_logits, cfg.vocab, N, d_argmax_out, d_argmax_ws, stream),
                           "cohort argmax_rows");
            });
        }

        if (df.on && slot0_row != UINT32_MAX) {
            dfly_capture_hidden_device(d_rows_hidden + std::size_t{slot0_row} * cfg.hidden, slot0_pos);
            df.can_rewind = false;
        }

        auto* argmax_h = h_argmax_pin.as<std::uint32_t>();
        check_cuda(cudaMemcpyAsync(argmax_h, d_argmax_out, std::size_t{N} * sizeof(std::uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cohort argmax D2H");
        if (copy_logits_to_host) {
            host_logits.resize(std::size_t{N} * cfg.vocab);
            check_cuda(cudaMemcpyAsync(host_logits.data(), d_logits,
                                       host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                       "cohort logits D2H");
        }
        check_cuda(cudaStreamSynchronize(stream), "cohort head sync");
        if (async_engram.active) finish_engram_bank(0U);
        host_greedy.assign(argmax_h, argmax_h + N);
        if (timing) {
            tm.head = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
        }

        for (std::uint32_t r = 0U; r < N; ++r) {
            slot_pos[slots_in[r]] += 1U;
        }
        rollback.commit();

        active_tm = nullptr;
        tm.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        last_time = tm;
    }
};

// ---- Public API ----------------------------------------------------------------------------------------------------

Hy4CudaForward::Hy4CudaForward(const ForwardOptions& options) : impl_(std::make_unique<Impl>(options)) {
    if (impl_->whole_graphs_enabled && !impl_->timing && ::strix::envcfg::flag("STRIX_HY4_CUDA_PREWARM_VERIFY_GRAPHS", true)) {
        impl_->prewarm_verify_graphs();
        reset();
    }
}
Hy4CudaForward::~Hy4CudaForward() = default;

void Hy4CudaForward::reset() noexcept {
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        try {
            reader->discard_speculative();
        } catch (...) {
        }
    }
    std::fill(impl_->slot_pos.begin(), impl_->slot_pos.end(), 0U);
    std::fill(impl_->slot_pending_rows.begin(), impl_->slot_pending_rows.end(), 0U);
    for (auto& toks : impl_->slot_tokens) toks.clear();
    impl_->host_greedy.clear();
    impl_->df.prev_pos = UINT32_MAX;
    impl_->df.prev_pos_backup = UINT32_MAX;
    impl_->df.can_rewind = false;
    std::fill(impl_->df.sel_pos.begin(), impl_->df.sel_pos.end(), UINT32_MAX);
}

void Hy4CudaForward::reset_slot(std::uint32_t slot) {
    impl_->validate_slot(slot);
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        try {
            reader->discard_speculative();
        } catch (...) {
        }
    }
    if (slot == 0U) {
        impl_->df.prev_pos = UINT32_MAX;
        impl_->df.prev_pos_backup = UINT32_MAX;
        impl_->df.can_rewind = false;
        std::fill(impl_->df.sel_pos.begin(), impl_->df.sel_pos.end(), UINT32_MAX);
    }
    impl_->slot_pos[slot] = 0U;
    impl_->slot_pending_rows[slot] = 0U;
    impl_->slot_tokens[slot].clear();
    impl_->clear_slot_image(slot);
}

void Hy4CudaForward::bind_slot_image(std::uint32_t slot, const ::strix::vision::ImagePromptPlan& plan,
                                     const std::array<std::uint8_t, 32>& axis) {
    impl_->bind_slot_image(slot, plan, axis);
}

void Hy4CudaForward::clear_slot_image(std::uint32_t slot) {
    impl_->clear_slot_image(slot);
}

bool Hy4CudaForward::has_slot_image(std::uint32_t slot) const noexcept {
    return impl_->slot_image(slot) != nullptr;
}

const std::vector<float>& Hy4CudaForward::step(std::uint32_t token) {
    if (impl_->slot_pending_rows[0] != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before step()");
    }
    const std::uint32_t p = impl_->slot_pos[0];
    const std::array<std::uint32_t, 1> one{token};
    impl_->validate_chunk(one, p);
    impl_->wait_engram_idle();
    impl_->dfly_backup_predecessor();
    Impl::TokenRollbackGuard rollback{impl_.get(), 0U, impl_->slot_tokens[0].size(), false};
    impl_->slot_tokens[0].push_back(token);
    impl_->run_chunk(0U, one, p, false, true, true, false);
    impl_->slot_pos[0] = p + 1U;
    impl_->df.can_rewind = true;
    rollback.commit();
    return impl_->host_logits;
}

std::uint32_t Hy4CudaForward::step_greedy(std::uint32_t token) {
    if (impl_->slot_pending_rows[0] != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before step_greedy()");
    }
    const std::uint32_t p = impl_->slot_pos[0];
    const std::array<std::uint32_t, 1> one{token};
    impl_->validate_chunk(one, p);
    impl_->wait_engram_idle();
    if (impl_->df.on) impl_->dfly_backup_predecessor();
    Impl::TokenRollbackGuard rollback{impl_.get(), 0U, impl_->slot_tokens[0].size(), false};
    impl_->slot_tokens[0].push_back(token);
    impl_->run_chunk(0U, one, p, false, true, false, false);
    impl_->slot_pos[0] = p + 1U;
    impl_->df.can_rewind = true;
    rollback.commit();
    return impl_->host_greedy.at(0);
}

void Hy4CudaForward::rewind() {
    if (impl_->slot_pending_rows[0] != 0U) {
        throw std::logic_error("hy4 cuda forward: cannot rewind while forward_rows is pending");
    }
    if (!impl_->df.can_rewind || impl_->slot_pos[0] == 0U || impl_->slot_tokens[0].empty()) {
        throw std::logic_error("hy4 cuda forward: rewind called without a preceding single-token step");
    }
    impl_->wait_engram_idle();
    --impl_->slot_pos[0];
    impl_->slot_tokens[0].pop_back();
    if (impl_->df.on) {
        if (impl_->df.prev_pos_backup != UINT32_MAX) {
            check_cuda(cudaMemcpyAsync(impl_->df.prev_hidden, impl_->df.prev_hidden_backup,
                                       std::size_t{impl_->cfg.hidden} * sizeof(float),
                                       cudaMemcpyDeviceToDevice, impl_->stream),
                       "dfly rewind restore");
            check_cuda(cudaStreamSynchronize(impl_->stream), "dfly rewind sync");
        }
        impl_->df.prev_pos = impl_->df.prev_pos_backup;
    }
    impl_->df.can_rewind = false;
}

void Hy4CudaForward::forward_rows(std::span<const std::uint32_t> tokens_in, bool fetch_logits) {
    if (impl_->slot_pending_rows[0] != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows already pending");
    }
    if (tokens_in.empty() || tokens_in.size() > impl_->max_head_rows) {
        throw std::invalid_argument("hy4 cuda forward: forward_rows count outside 1..max_head_rows");
    }
    const std::uint32_t p0 = impl_->slot_pos[0];
    impl_->validate_chunk(tokens_in, p0);
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        reader->discard_speculative();
    }
    Impl::TokenRollbackGuard rollback{impl_.get(), 0U, impl_->slot_tokens[0].size(), true};
    impl_->slot_tokens[0].insert(impl_->slot_tokens[0].end(), tokens_in.begin(), tokens_in.end());
    impl_->run_chunk(0U, tokens_in, p0, true, false, fetch_logits, true);
    impl_->slot_pending_rows[0] = static_cast<std::uint32_t>(tokens_in.size());
    impl_->df.can_rewind = false;
    rollback.commit();
}

std::span<const std::uint32_t> Hy4CudaForward::rows_greedy() const noexcept {
    return impl_->host_greedy;
}

const std::vector<float>& Hy4CudaForward::rows_logits() const noexcept {
    return impl_->host_logits;
}

const float* Hy4CudaForward::rows_hidden() const noexcept {
    return impl_->d_rows_hidden;
}

void Hy4CudaForward::commit_rows(std::uint32_t accepted) {
    if (impl_->slot_pending_rows[0] == 0U) {
        throw std::logic_error("hy4 cuda forward: commit_rows called without pending forward_rows");
    }
    if (accepted > impl_->slot_pending_rows[0]) {
        throw std::invalid_argument("hy4 cuda forward: commit_rows accepted > pending_rows");
    }
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        reader->commit_speculative(accepted);
    }
    const std::uint32_t dropped = impl_->slot_pending_rows[0] - accepted;
    if (dropped > 0U && impl_->slot_tokens[0].size() >= dropped) {
        impl_->slot_tokens[0].resize(impl_->slot_tokens[0].size() - dropped);
    }
    impl_->slot_pos[0] += accepted;
    if (accepted > 0U && impl_->df.on) {
        impl_->dfly_capture_hidden_device(
            impl_->d_rows_hidden + std::size_t{accepted - 1U} * impl_->cfg.hidden, impl_->slot_pos[0] - 1U);
    }
    impl_->slot_pending_rows[0] = 0U;
    impl_->df.can_rewind = false;
}

bool Hy4CudaForward::has_dfly() const noexcept { return impl_->df.on; }
bool Hy4CudaForward::dfly_confidence() const noexcept { return impl_->df.on && impl_->df.confidence; }
::strix::spec::BlockPolicy Hy4CudaForward::dfly_policy() const {
    if (!impl_->df.on) throw std::logic_error("hy4 cuda forward: DFly2 not loaded");
    return impl_->df.policy;
}
bool Hy4CudaForward::dfly_room(std::uint64_t p, std::uint32_t R) const noexcept {
    return impl_->dfly_room_check(p, R);
}
void Hy4CudaForward::dfly_hidden(const float* device_row, std::uint32_t position) {
    impl_->dfly_capture_hidden_device(device_row, position);
}
void Hy4CudaForward::dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out,
                                float* confidence, std::span<const std::uint32_t> prefix, DflyLcOptions lc) {
    impl_->run_dfly_block(anchor, p, k, out, confidence, prefix, lc);
}
std::uint64_t Hy4CudaForward::dfly_blocks() const noexcept { return impl_->df.blocks; }
double Hy4CudaForward::dfly_ms() const noexcept { return impl_->df.ms; }
void Hy4CudaForward::reset_dfly_stats() noexcept {
    impl_->df.blocks = 0ULL;
    impl_->df.ms = 0.0;
}
std::string Hy4CudaForward::dfly_summary_line() const { return impl_->df.summary; }

std::uint32_t Hy4CudaForward::prefill(std::span<const std::uint32_t> prompt,
                                      std::uint32_t chunk_rows,
                                      bool fetch_last_logits) {
    return prefill_slot(0U, prompt, chunk_rows, fetch_last_logits);
}

std::uint32_t Hy4CudaForward::prefill_slot(std::uint32_t slot,
                                           std::span<const std::uint32_t> prompt,
                                           std::uint32_t chunk_rows,
                                           bool fetch_last_logits) {
    impl_->validate_slot(slot);
    if (impl_->slot_pending_rows[slot] != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before prefill()");
    }
    if (prompt.empty()) {
        throw std::invalid_argument("hy4 cuda forward: empty prompt");
    }
    if (impl_->slot_pos[slot] > impl_->opts.context ||
        prompt.size() > static_cast<std::size_t>(impl_->opts.context - impl_->slot_pos[slot])) {
        throw std::out_of_range("hy4 cuda forward: sequence exceeds allocated context");
    }
    for (const std::uint32_t tok : prompt) {
        if (tok >= impl_->cfg.vocab) {
            throw std::out_of_range("hy4 cuda forward: token ID outside vocab");
        }
    }
    const std::uint32_t step_sz = (chunk_rows == 0U)
        ? impl_->max_rows
        : std::clamp(chunk_rows, 1U, impl_->max_rows);

    impl_->wait_engram_idle();
    Impl::EngramIdleGuard prefill_guard{impl_.get()};
    std::size_t off = 0U;
    while (off < prompt.size()) {
        const std::size_t n = std::min<std::size_t>(step_sz, prompt.size() - off);
        const bool is_last = (off + n == prompt.size());
        const auto sub = prompt.subspan(off, n);
        const std::size_t next_off = off + n;
        const std::size_t next_n =
            (next_off < prompt.size()) ? std::min<std::size_t>(step_sz, prompt.size() - next_off) : 0U;
        const auto next_sub =
            (next_n > 0U) ? prompt.subspan(next_off, next_n) : std::span<const std::uint32_t>{};
        const std::uint32_t p0 = impl_->slot_pos[slot];
        impl_->validate_chunk(sub, p0);
        Impl::TokenRollbackGuard rollback{impl_.get(), slot, impl_->slot_tokens[slot].size(), false};
        impl_->slot_tokens[slot].insert(impl_->slot_tokens[slot].end(), sub.begin(), sub.end());
        impl_->run_chunk(slot, sub, p0, false, is_last, is_last && fetch_last_logits, false, next_sub);
        impl_->slot_pos[slot] = p0 + static_cast<std::uint32_t>(n);
        if (slot == 0U) impl_->df.can_rewind = false;
        rollback.commit();
        off += n;
    }
    return impl_->host_greedy.at(0);
}

std::span<const std::uint32_t> Hy4CudaForward::forward_cohort(std::span<const std::uint32_t> slot_ids,
                                                              std::span<const std::uint32_t> token_ids,
                                                              bool fetch_logits) {
    impl_->run_cohort(slot_ids, token_ids, fetch_logits);
    return impl_->host_greedy;
}

const std::vector<float>& Hy4CudaForward::last_logits() const noexcept { return impl_->host_logits; }
const Config& Hy4CudaForward::config() const noexcept { return impl_->cfg; }
std::uint32_t Hy4CudaForward::active_layers() const noexcept { return impl_->active_layers; }
std::uint32_t Hy4CudaForward::slots() const noexcept { return impl_->num_slots; }
std::uint32_t Hy4CudaForward::max_chunk_rows() const noexcept { return impl_->max_rows; }
std::uint32_t Hy4CudaForward::position() const noexcept { return impl_->slot_pos[0]; }
std::uint32_t Hy4CudaForward::position(std::uint32_t slot) const {
    impl_->validate_slot(slot);
    return impl_->slot_pos[slot];
}
std::uint32_t Hy4CudaForward::context() const noexcept { return impl_->opts.context; }
const std::vector<std::uint32_t>& Hy4CudaForward::token_history() const noexcept { return impl_->slot_tokens[0]; }
const std::vector<std::uint32_t>& Hy4CudaForward::token_history(std::uint32_t slot) const {
    impl_->validate_slot(slot);
    return impl_->slot_tokens[slot];
}
const Hy4CudaForwardScaffold& Hy4CudaForward::scaffold() const noexcept { return *impl_->scaffold; }
bool Hy4CudaForward::screened_head_active() const noexcept { return impl_->screened_head_on; }
bool Hy4CudaForward::r1_dp4a_active() const noexcept { return impl_->r1_dp4a_enabled; }
bool Hy4CudaForward::mma1_r2_active() const noexcept { return impl_->mma1_r2_enabled; }
bool Hy4CudaForward::fused_hc_expand_active() const noexcept { return impl_->fused_hc_expand_enabled; }
double Hy4CudaForward::graph_capture_ms() const noexcept {
    return impl_->trunk_graphs.capture_ms() + impl_->head_graphs.capture_ms() +
           impl_->whole_trunk_graphs.capture_ms() + impl_->df.graphs.capture_ms() +
           impl_->df.whole_graphs.capture_ms();
}

bool Hy4CudaForward::whole_graphs_active() const noexcept { return impl_->whole_graphs_enabled; }
bool Hy4CudaForward::dfly_int4_head_active() const noexcept { return impl_->df.on && impl_->df.int4_head; }
bool Hy4CudaForward::moe_fused_gate_up_active() const noexcept { return impl_->scaffold->moe_fused_gate_up(); }
::strix::exec::PrefillTier Hy4CudaForward::prefill_tier() const noexcept { return impl_->prefill_policy.tier; }
const ::strix::exec::PrefillOperandPolicy& Hy4CudaForward::prefill_policy() const noexcept {
    return impl_->prefill_policy;
}
bool Hy4CudaForward::prefill_imma_active() const noexcept {
    return impl_->prefill_policy.imma_enabled && (impl_->d_pf_a8_codes != nullptr);
}
bool Hy4CudaForward::prefill_q8_imma_active() const noexcept {
    return impl_->prefill_policy.q8_imma_enabled && (impl_->d_pf_a8_codes != nullptr) &&
           (impl_->d_q8_tiled_codes != nullptr);
}
bool Hy4CudaForward::prefill_q8_split_pack_active() const noexcept {
    return prefill_q8_imma_active() && !impl_->q8_split_cache.empty();
}
std::size_t Hy4CudaForward::q8_split_pack_tensors() const noexcept { return impl_->q8_split_cache.size(); }
void Hy4CudaForward::set_prefill_imma(bool on) noexcept {
    if (!on) {
        impl_->prefill_policy.imma_enabled = false;
        impl_->prefill_policy.q8_imma_enabled = false;
    } else if (impl_->d_pf_a8_codes != nullptr) {
        impl_->prefill_policy = impl_->configured_prefill_policy;
        impl_->prefill_policy.imma_enabled = true;
        if (impl_->d_q8_tiled_codes == nullptr) {
            impl_->prefill_policy.q8_imma_enabled = false;
        }
    }
}
bool Hy4CudaForward::parallel_csr_active() const noexcept {
    return impl_->csr_plan.block_counts != nullptr && impl_->csr_plan.max_blocks >= 2U;
}
std::uint32_t Hy4CudaForward::csr_max_blocks() const noexcept { return impl_->csr_plan.max_blocks; }
const StepTimingMs& Hy4CudaForward::last_timing() const noexcept { return impl_->last_time; }
void Hy4CudaForward::set_timing(bool on) noexcept { impl_->timing = on; }

MemoryUsageSnapshot Hy4CudaForward::query_memory_usage() const {
    MemoryUsageSnapshot snap{};
    snap.kv_cache_bytes = impl_->kv_bytes;
    snap.workspace_bytes = impl_->ws_bytes;
    const auto nvml = query_nvml_by_pci(impl_->scaffold->summary().pci_bus_id);
    snap.nvml_available = nvml.ok;
    snap.nvml_total_bytes = nvml.total;
    snap.nvml_used_bytes = nvml.used;
    snap.nvml_free_bytes = nvml.free;
    const auto pm = query_process_memory_bytes();
    snap.host_rss_bytes = pm.current_rss_bytes;
    snap.host_peak_rss_bytes = pm.peak_rss_bytes;
    return snap;
}

std::optional<engram::ReaderStats> Hy4CudaForward::engram_stats() const {
    if (auto* r = impl_->scaffold->engram_reader()) return r->stats();
    return std::nullopt;
}

}  // namespace strix::hy4::cuda_backend
