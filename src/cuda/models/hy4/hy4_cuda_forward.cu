// Hy4 / Hy4.1 42-layer CUDA forward orchestration (zero __global__ kernels; dispatches shared src/cuda/core/ ops).

#include "cuda/models/hy4/hy4_cuda_forward.hpp"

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
#include "strix/cuda_core/dense.hpp"
#include "strix/env_flags.hpp"
#include "strix/hy4/presets.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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
#endif

namespace strix::hy4::cuda_backend {
namespace {

namespace mla = ::strix::cuda::core::mla_ops;
namespace i4 = ::strix::cuda::core::int4_g128;
namespace hck = ::strix::cuda::core::hc;
namespace eng = ::strix::cuda::core::engram;
namespace cc = ::strix::cuda_core;
namespace gi = ::strix::attn::group_indexer;
namespace cr = ::strix::attn::cache_rows;

constexpr float kIndexHeadScale = 0.02209708691207961F;  // (1 / sqrt(16)) * (1 / sqrt(128)) = 0x3CB504F3
constexpr std::uint32_t kMaxMlaSplits = 16U;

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

}  // namespace

struct Hy4CudaForward::Impl {
    ForwardOptions opts;
    std::unique_ptr<Hy4CudaForwardScaffold> scaffold;
    Config cfg;
    std::uint32_t active_layers = 0;
    std::uint32_t max_rows = 128;
    std::uint32_t pos = 0;
    std::uint32_t pending_rows = 0;
    std::vector<std::uint32_t> tokens;
    std::optional<EngramRows> engram_hash;
    std::vector<std::uint32_t> engram_ordinals;  // layer -> active slot index or UINT32_MAX

    cudaStream_t stream = nullptr;
    std::vector<DevBuf> kv_allocs;
    std::vector<DevBuf> ws_allocs;
    std::uint64_t kv_bytes = 0;
    std::uint64_t ws_bytes = 0;

    // Per-layer KV & indexer caches.
    std::vector<std::uint16_t*> latent;
    std::vector<std::uint32_t> latent_ring;  // >0 for sliding ring, 0 for indexed linear
    std::vector<std::uint16_t*> tkeys;
    std::vector<std::uint16_t*> gkeys;
    std::uint32_t token_ring_slots = 0;
    std::uint32_t group_cap = 0;

    // Precomputed BF16-valued RoPE tables [context, 32].
    float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;

    // Activation & scratch buffers (sized for max_rows).
    std::uint32_t* d_tok_ids = nullptr;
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
    void* union_plan = nullptr;
    void* csr_ws = nullptr;
    i4::PrefillCsrPlan csr_plan{};
    std::uint32_t* moe_status = nullptr;

    // Engram scratch & persistent async read-ahead worker (overlaps NVMe Engram reads with GPU layers 0..30).
    static constexpr std::size_t kMaxEngramOrdinals = 8U;
    std::uint8_t* d_erows = nullptr;
    std::uint8_t* d_gate_off = nullptr;
    float *d_e = nullptr, *d_kvout = nullptr;
    std::vector<PinnedBuf> h_erows_pin;
    PinnedBuf h_gate_off_pin;
    PinnedBuf h_tok_pin;
    PinnedBuf h_argmax_pin;
    std::uint32_t active_engram_ordinals = 0U;
    std::array<std::uint32_t, kMaxEngramOrdinals> active_engram_table_ords{};

    struct AsyncEngram {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread worker;
        bool stop = false;
        std::uint64_t gen = 0ULL;
        std::uint32_t pos0 = 0U;
        std::uint32_t R = 0U;
        std::uint32_t num_ordinals = 0U;
        bool speculative = false;
        bool active = false;
        std::array<bool, kMaxEngramOrdinals> ready{};
        std::array<std::size_t, kMaxEngramOrdinals> bytes{};
        std::exception_ptr error;
        std::vector<std::uint64_t> row_ids;
        std::vector<engram::RowRequest> reqs_ord0;
        std::vector<engram::RowRequest> reqs_rest;
        std::vector<std::uint8_t> rest_scratch;
    } async_engram;

    // Output logits & results.
    std::uint32_t max_head_rows = 8U;
    float* d_logits = nullptr;
    std::vector<float> host_logits;
    std::vector<std::uint32_t> host_greedy;
    bool timing = false;
    StepTimingMs last_time{};
    // Opt-in EXACT Cauchy-Schwarz screened greedy LM head (cuda/core/head_screened.cuh, STRIX_HY4_SCREENED_LM_HEAD=1).
    bool screened_head_on = false;
    std::unique_ptr<::strix::cuda::core::head_screened::ResidentScreen> screened_bf16;
    std::unique_ptr<::strix::cuda::core::head_screened::ResidentQ8Screen> screened_q8;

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
        max_rows = std::clamp(opts.max_chunk_rows, 1U, i4::kMaxPrefillRows);

        // 1. Load resident weights via Phase 1 streaming loader.
        scaffold = Hy4CudaForwardScaffold::load(opts.loader);
        check_cuda(cudaSetDevice(opts.loader.device_index), "cudaSetDevice");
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

        hc_sub = preset::hc_spec(::strix::hc::Site::sublayer);
        hc_sub.hidden = cfg.hidden;
        hc_sub.pre_eps = hc_sub.post_eps = cfg.hc_eps;
        hc_sub.norm_eps = cfg.rms_eps;
        hc_head = preset::hc_spec(::strix::hc::Site::head);
        hc_head.hidden = cfg.hidden;
        hc_head.pre_eps = hc_head.post_eps = cfg.hc_eps;
        hc_head.norm_eps = cfg.rms_eps;

        // 2. Allocate KV + indexer caches and workspace buffers FIRST so Engram PR-3 RAM sizing sees final RSS.
        allocate_caches();
        allocate_workspaces();
        build_rope_tables();
        build_screened_head();

        // 3. Initialize Engram hasher & out-of-core Windows/Linux RowReader if any active layer has full Engram weights.
        if (opts.enable_engram && active_engram_ordinals > 0U && cfg.engram_heads() > 0U && scaffold->has_engram()) {
            engram_hash.emplace(cfg);
            scaffold->init_engram_reader(opts.engram_direct_io, opts.engram_threads, opts.engram_cache_bytes);
            start_engram_worker();
        }
        check_cuda(cudaStreamSynchronize(stream), "init sync");
    }

    ~Impl() {
        stop_engram_worker();
        if (stream) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    void start_engram_worker() {
        async_engram.row_ids.resize(cfg.engram_heads());
        async_engram.worker = std::thread([this] {
            std::uint64_t seen_gen = 0ULL;
            for (;;) {
                std::uint32_t pos0 = 0U, R = 0U, n_ord = 0U;
                bool speculative = false;
                {
                    std::unique_lock<std::mutex> lk(async_engram.mu);
                    async_engram.cv_work.wait(lk, [&] { return async_engram.stop || async_engram.gen > seen_gen; });
                    if (async_engram.stop) break;
                    seen_gen = async_engram.gen;
                    pos0 = async_engram.pos0;
                    R = async_engram.R;
                    n_ord = async_engram.num_ordinals;
                    speculative = async_engram.speculative;
                }
                try {
                    auto* reader = scaffold->engram_reader();
                    const std::uint32_t eheads = cfg.engram_heads();
                    const std::size_t raw_row_b = scaffold->engram_tables().row_format.bytes();
                    const bool multi_table = scaffold->engram_tables().multi_table();
                    const std::size_t row_bytes = std::size_t{eheads} * raw_row_b;
                    const std::size_t per_ord_bytes = std::size_t{R} * row_bytes;

                    auto fill_row_reqs = [&](std::uint32_t pos_idx, std::uint32_t table_ord,
                                             std::vector<engram::RowRequest>& dst) {
                        if (multi_table) {
                            engram_hash->at_local(tokens, pos_idx, table_ord, async_engram.row_ids);
                        } else {
                            engram_hash->at(tokens, pos_idx, table_ord, async_engram.row_ids);
                        }
                        const std::uint32_t table_id = multi_table ? table_ord : 0U;
                        for (const std::uint64_t rid : async_engram.row_ids) {
                            dst.push_back(engram::RowRequest{table_id, rid});
                        }
                    };

                    // 1. Fetch slot 0 (normally layer 1 / ordinal 0) first so GPU can consume it immediately after layer 0.
                    if (n_ord > 0U) {
                        const std::uint32_t table_ord0 = active_engram_table_ords[0];
                        async_engram.reqs_ord0.clear();
                        async_engram.reqs_ord0.reserve(std::size_t{R} * eheads);
                        for (std::uint32_t r = 0U; r < R; ++r) {
                            fill_row_reqs(pos0 + r, table_ord0, async_engram.reqs_ord0);
                        }
                        std::span<std::uint8_t> dst0(h_erows_pin[0].as<std::uint8_t>(), per_ord_bytes);
                        if (speculative) {
                            reader->read_speculative(async_engram.reqs_ord0, dst0, eheads, 0U);
                        } else {
                            reader->read(async_engram.reqs_ord0, dst0);
                        }
                        {
                            std::lock_guard<std::mutex> lk(async_engram.mu);
                            async_engram.bytes[0] = per_ord_bytes;
                            async_engram.ready[0] = true;
                        }
                        async_engram.cv_done.notify_all();
                    }

                    // 2. Fetch slots 1..n_ord-1 in one combined token-major parallel batch while GPU executes layers 1..10.
                    // Token-major ordering ensures token_index == r for speculative cache admission gating.
                    if (n_ord > 1U) {
                        const std::uint32_t rest_ords = n_ord - 1U;
                        async_engram.reqs_rest.clear();
                        async_engram.reqs_rest.reserve(std::size_t{rest_ords} * R * eheads);
                        for (std::uint32_t r = 0U; r < R; ++r) {
                            for (std::uint32_t slot = 1U; slot < n_ord; ++slot) {
                                fill_row_reqs(pos0 + r, active_engram_table_ords[slot], async_engram.reqs_rest);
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
                            for (std::uint32_t slot = 1U; slot < n_ord; ++slot) {
                                const std::size_t src_off = (std::size_t{r} * rest_ords + (slot - 1U)) * row_bytes;
                                const std::size_t dst_off = std::size_t{r} * row_bytes;
                                std::memcpy(h_erows_pin[slot].as<std::uint8_t>() + dst_off,
                                            async_engram.rest_scratch.data() + src_off,
                                            row_bytes);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(async_engram.mu);
                            for (std::uint32_t slot = 1U; slot < n_ord; ++slot) {
                                async_engram.bytes[slot] = per_ord_bytes;
                                async_engram.ready[slot] = true;
                            }
                        }
                        async_engram.cv_done.notify_all();
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lk(async_engram.mu);
                        async_engram.error = std::current_exception();
                        for (std::uint32_t slot = 0U; slot < n_ord; ++slot) async_engram.ready[slot] = true;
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

    void wait_engram_idle() noexcept {
        if (!async_engram.worker.joinable()) return;
        std::unique_lock<std::mutex> lk(async_engram.mu);
        if (!async_engram.active) return;
        async_engram.cv_done.wait(lk, [&] {
            for (std::uint32_t slot = 0U; slot < async_engram.num_ordinals; ++slot) {
                if (!async_engram.ready[slot]) return false;
            }
            return true;
        });
        async_engram.active = false;
    }

    struct EngramIdleGuard {
        Impl* self = nullptr;
        ~EngramIdleGuard() noexcept {
            if (self) self->wait_engram_idle();
        }
    };

    struct TokenRollbackGuard {
        Impl* self = nullptr;
        std::size_t restore_size = 0U;
        bool discard_spec = false;
        bool committed = false;

        void commit() noexcept { committed = true; }

        ~TokenRollbackGuard() noexcept {
            if (!committed && self) {
                self->wait_engram_idle();
                if (self->tokens.size() > restore_size) {
                    self->tokens.resize(restore_size);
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

    void kick_engram_prefetch(std::uint32_t pos0, std::uint32_t R, bool speculative) {
        if (!async_engram.worker.joinable() || active_engram_ordinals == 0U) return;
        wait_engram_idle();
        auto* gate_off_h = h_gate_off_pin.as<std::uint8_t>();
        bool any_active = false;
        for (std::uint32_t r = 0U; r < R; ++r) {
            const bool is_pad = (tokens[pos0 + r] == cfg.pad_token);
            gate_off_h[r] = is_pad ? 1U : 0U;
            if (!is_pad) any_active = true;
        }
        if (!any_active) return;

        check_cuda(cudaMemcpyAsync(d_gate_off, gate_off_h, R, cudaMemcpyHostToDevice, stream), "engram gate_off H2D");
        {
            std::lock_guard<std::mutex> lk(async_engram.mu);
            async_engram.pos0 = pos0;
            async_engram.R = R;
            async_engram.num_ordinals = active_engram_ordinals;
            async_engram.speculative = speculative;
            async_engram.error = nullptr;
            for (std::uint32_t slot = 0U; slot < active_engram_ordinals; ++slot) {
                async_engram.ready[slot] = false;
                async_engram.bytes[slot] = 0U;
            }
            async_engram.active = true;
            ++async_engram.gen;
        }
        async_engram.cv_work.notify_one();
    }

    void allocate_caches() {
        const std::uint32_t lat_w = cfg.kv_lora + cfg.qk_rope;  // 576
        latent.assign(active_layers, nullptr);
        latent_ring.assign(active_layers, 0U);
        tkeys.assign(active_layers, nullptr);
        gkeys.assign(active_layers, nullptr);

        token_ring_slots = next_pow2_u32(gi::token_ring_slots(preset::indexer, max_rows));
        group_cap = gi::group_cache_slots(preset::indexer, opts.context);

        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            if (cfg.indexed.at(l) == 0U) {
                const std::uint32_t ring = cr::window_ring(cfg.window, max_rows);
                latent_ring[l] = ring;
                latent[l] = alloc_kv<std::uint16_t>(std::size_t{ring} * lat_w);
            } else {
                latent_ring[l] = 0U;
                latent[l] = alloc_kv<std::uint16_t>(std::size_t{opts.context} * lat_w);
                tkeys[l] = alloc_kv<std::uint16_t>(std::size_t{token_ring_slots} * cfg.index_dim);
                gkeys[l] = alloc_kv<std::uint16_t>(std::size_t{group_cap} * cfg.index_dim);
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
        max_head_rows = std::min<std::uint32_t>(max_rows, 16U);
        d_argmax_out = alloc_ws<std::uint32_t>(max_head_rows);
        d_argmax_ws = alloc_ws<std::uint8_t>(std::max<std::size_t>(cc::kArgmaxWorkspaceBytes, 65536U));
        d_logits = alloc_ws<float>(std::size_t{max_head_rows} * cfg.vocab);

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

        // Split-KV scratch for R <= 4 decode/verify rows.
        constexpr std::size_t kSplitMaxR = 4U;
        split_m = alloc_ws<float>(kSplitMaxR * max_heads * kMaxMlaSplits);
        split_l = alloc_ws<float>(kSplitMaxR * max_heads * kMaxMlaSplits);
        split_o = alloc_ws<float>(kSplitMaxR * max_heads * kMaxMlaSplits * kl);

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
        act_scratch = alloc_ws<float>(R * K * I);
        rawdots = alloc_ws<float>(R * K * L);
        union_plan = alloc_ws<std::uint8_t>(::strix::moe::expert_union::plan_bytes);
        const std::size_t csr_bytes = i4::prefill_csr_workspace_bytes(max_rows, cfg.top_k, cfg.experts);
        csr_ws = alloc_ws<std::uint8_t>(csr_bytes);
        csr_plan = i4::bind_prefill_csr_plan(csr_ws, max_rows, cfg.top_k, cfg.experts);
        moe_status = alloc_ws<std::uint32_t>(4U);
        check_cuda(cudaMemsetAsync(moe_status, 0, 4U * sizeof(std::uint32_t), stream), "clear moe_status");

        // Engram scratch (one pinned host slot per active Engram ordinal for async read-ahead).
        const std::size_t eheads = cfg.engram_heads();
        const std::size_t raw_row_b = scaffold->has_engram() ? scaffold->engram_tables().row_format.bytes() : 192U;
        const std::size_t erows_bytes = R * eheads * raw_row_b;
        d_erows = alloc_ws<std::uint8_t>(erows_bytes);
        d_gate_off = alloc_ws<std::uint8_t>(R);
        d_e = alloc_ws<float>(R * eheads * cfg.engram_dim);
        d_kvout = alloc_ws<float>(R * 5U * H);
        h_erows_pin.clear();
        h_erows_pin.reserve(std::max<std::size_t>(1U, active_engram_ordinals));
        for (std::size_t slot = 0U; slot < std::max<std::size_t>(1U, active_engram_ordinals); ++slot) {
            h_erows_pin.emplace_back(erows_bytes);
        }
        h_gate_off_pin = PinnedBuf(R);
        h_tok_pin = PinnedBuf(R * sizeof(std::uint32_t));
        h_argmax_pin = PinnedBuf(max_head_rows * sizeof(std::uint32_t));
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
        screened_head_on = ::strix::envcfg::flag("STRIX_HY4_SCREENED_LM_HEAD", false);
        if (!screened_head_on || !::strix::core::screened_head_plan::enabled()) return;
        const auto* out = scaffold->globals().output;
        if (!out || !out->data) return;
        namespace hs = ::strix::cuda::core::head_screened;
        namespace plan = ::strix::core::screened_head_plan;
        const unsigned lanes = std::min<unsigned>(max_head_rows, plan::kMaxLanes);
        const auto fmt = to_cc_format(*out);
        if (fmt == cc::WeightFormat::q8_0) {
            if (cfg.hidden % 32U != 0U) return;
            const std::size_t q8_stride = std::size_t{cfg.hidden / 32U} * 34U;
            auto sc = std::make_unique<hs::ResidentQ8Screen>(
                static_cast<const std::uint8_t*>(out->data), q8_stride, cfg.vocab, cfg.hidden,
                0.0F, stream, plan::kQ8PlaneBits, lanes);
            if (sc && sc->usable()) {
                ws_bytes += sc->device_bytes();
                screened_q8 = std::move(sc);
            }
        } else if (fmt == cc::WeightFormat::bf16) {
            auto sc = std::make_unique<hs::ResidentScreen>(
                static_cast<const std::uint16_t*>(out->data), cfg.vocab, cfg.hidden,
                0.0F, stream, plan::plane_bits(), lanes);
            if (sc && sc->usable()) {
                ws_bytes += sc->device_bytes();
                screened_bf16 = std::move(sc);
            }
        }
    }

    // ---- Dense linear dispatch helpers -----------------------------------------------------------------------------

    void linear_q8_single(const DeviceTensor* tw, const float* x, float* y,
                          std::uint32_t in_cols, std::uint32_t out_rows, std::uint32_t R,
                          bool round_bf16, const float* bias = nullptr) {
        if (tw->encoding == TensorEncoding::q8_0 || tw->ggml_type == 8U) {
            if (R >= 9U && opts.q8_prefill_mma1 && (in_cols % 32U == 0U) && (out_rows % 16U == 0U)) {
                const auto w = make_dense_weight(tw, in_cols, out_rows);
                check_cuda(cc::dense_rows(w, x, y, R, nullptr, stream, cc::DenseArith::mma1), "dense_rows q8 mma1");
                if (round_bf16 || bias != nullptr) {
                    check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, out_rows, stream), "bf16_round_bias");
                }
                return;
            }
            mla::Q8MultiDesc d{};
            d.w[0] = static_cast<const std::uint8_t*>(tw->data);
            d.bias[0] = bias;
            d.y[0] = y;
            d.out[0] = out_rows;
            d.n = 1U;
            d.round_bf16 = round_bf16;
            check_cuda(mla::enqueue_q8_linear_f32_multi(d, x, in_cols, R, stream), "q8_linear_f32");
            return;
        }
        const auto w = make_dense_weight(tw, in_cols, out_rows);
        const cc::DenseArith arith = (R >= 9U && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
        check_cuda(cc::dense_rows(w, x, y, R, nullptr, stream, arith), "dense_rows fallback");
        if (round_bf16 || bias != nullptr) {
            check_cuda(mla::enqueue_bf16_round_bias(y, bias, R, out_rows, stream), "bf16_round_bias fallback");
        }
    }

    void linear_q8_multi(const std::array<const DeviceTensor*, 4>& tws,
                         const std::array<float*, 4>& ys,
                         const std::array<std::uint32_t, 4>& outs,
                         std::uint32_t count, const float* x, std::uint32_t in_cols,
                         std::uint32_t R, bool round_bf16) {
        bool all_q8 = true;
        bool all_mma_ok = (R >= 9U && opts.q8_prefill_mma1 && (in_cols % 32U == 0U));
        for (std::uint32_t i = 0U; i < count; ++i) {
            const bool is_q8 = (tws[i]->encoding == TensorEncoding::q8_0 || tws[i]->ggml_type == 8U);
            all_q8 = all_q8 && is_q8;
            all_mma_ok = all_mma_ok && ((outs[i] % 16U) == 0U);
        }
        if (all_q8 && all_mma_ok) {
            cc::DenseWeight ws[4]{};
            float* yp[4]{};
            for (std::uint32_t i = 0U; i < count; ++i) {
                ws[i] = make_dense_weight(tws[i], in_cols, outs[i]);
                yp[i] = ys[i];
            }
            check_cuda(cc::dense_rows_multi(ws, yp, static_cast<int>(count), x, R, nullptr, stream, cc::DenseArith::mma1),
                       "dense_rows_multi q8 mma1");
            if (round_bf16) {
                for (std::uint32_t i = 0U; i < count; ++i) {
                    check_cuda(mla::enqueue_bf16_round_bias(ys[i], nullptr, R, outs[i], stream), "bf16_round multi");
                }
            }
            return;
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
            check_cuda(mla::enqueue_q8_linear_f32_multi(d, x, in_cols, R, stream), "q8_linear_f32_multi");
            return;
        }
        for (std::uint32_t i = 0U; i < count; ++i) {
            linear_q8_single(tws[i], x, ys[i], in_cols, outs[i], R, round_bf16);
        }
    }

    // ---- Stage runners ---------------------------------------------------------------------------------------------

    void run_engram(const Hy4CudaLayerWeights& lw, std::uint32_t slot,
                    std::uint32_t /*pos0*/, std::uint32_t R,
                    double& io_ms, double& gpu_ms) {
        if (!async_engram.worker.joinable() || !async_engram.active ||
            slot >= active_engram_ordinals || !has_all_engram_weights(lw)) {
            return;
        }

        const auto t_io0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Flush already-enqueued GPU layers (e.g. layer 0 or layers 1..10) to WDDM before waiting on NVMe I/O
        // so the GPU runs in parallel with the async Engram worker even when --timing is disabled.
        if (!timing) (void)cudaStreamQuery(stream);
        std::size_t total_bytes = 0U;
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(async_engram.mu);
            async_engram.cv_done.wait(lk, [&] { return async_engram.ready[slot]; });
            total_bytes = async_engram.bytes[slot];
            err = async_engram.error;
        }
        if (err) std::rethrow_exception(err);
        if (timing) {
            io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
        }

        const auto t_gpu0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::uint32_t eheads = cfg.engram_heads();
        const auto row_fmt = scaffold->engram_tables().row_format;
        check_cuda(cudaMemcpyAsync(d_erows, h_erows_pin[slot].as<std::uint8_t>(), total_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "engram erows H2D");

        ::strix::engram::RowPrepView pv{};
        pv.form = ::strix::engram::RowPrepForm::head_rms_bf16;
        pv.fmt = row_fmt;
        pv.rows = d_erows;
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
                       d_gate_off, R, cfg.hidden, cfg.engram_norm_eps, stream),
                   "engram inject_normalized_bf16");
        if (timing) {
            check_cuda(cudaStreamSynchronize(stream), "engram timing sync");
            gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count();
        }
    }

    void run_hc_collapse_rms(const ::strix::hc::Spec& spec, const float* stream_in,
                             const DeviceTensor* fn, const DeviceTensor* base, const DeviceTensor* scale,
                             const DeviceTensor* norm_w, std::uint32_t R, float* out_normed) {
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
        check_cuda(hck::enqueue_mix_collapse_rms(v, stream), "hc_mix_collapse_rms");
    }

    void run_attention(const Hy4CudaLayerWeights& lw, std::uint32_t pos0, std::uint32_t R) {
        const std::uint32_t l = lw.layer;
        const std::uint32_t H = lw.heads;
        const std::uint32_t qk = cfg.qk_head();       // 256
        const std::uint32_t kl = cfg.kv_lora;         // 512
        const std::uint32_t rope = cfg.qk_rope;       // 64
        const std::uint32_t row_w = kl + rope;        // 576
        const std::uint32_t vd = cfg.v_head;          // 256
        const float* cos_t = lw.indexed ? cos_idx : cos_swa;
        const float* sin_t = lw.indexed ? sin_idx : sin_swa;

        // 1. Fused HC collapse + attn_norm -> xn [R, 3072].
        run_hc_collapse_rms(hc_sub, x0, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, lw.attn_norm, R, xn);

        // 2. Same-input projections from xn: gate, q_a, kv_a_mqa, (+ indexer.attn_k if indexed).
        if (lw.indexed) {
            linear_q8_multi({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, lw.indexer_attn_k},
                            {gate, qa, ckv, ik},
                            {H * vd, cfg.q_lora, row_w, cfg.index_dim}, 4U, xn, cfg.hidden, R, true);
        } else {
            linear_q8_multi({lw.attn_gate, lw.attn_q_a, lw.attn_kv_a_mqa, nullptr},
                            {gate, qa, ckv, nullptr},
                            {H * vd, cfg.q_lora, row_w, 0U}, 3U, xn, cfg.hidden, R, true);
        }

        // 3. Query path: q_a_norm -> q_b -> interleaved RoPE on q_rope [192..255].
        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       qa, cfg.q_lora, static_cast<const float*>(lw.attn_q_a_norm->data),
                       qa, cfg.q_lora, R, cfg.q_lora, cfg.rms_eps, stream),
                   "attn_q_a_norm");
        linear_q8_single(lw.attn_q_b, qa, qv, cfg.q_lora, H * qk, R, true);
        check_cuda(mla::enqueue_rope_interleaved_bf16(
                       qv, R, H, H * qk, qk, cfg.qk_nope, rope / 2U, cos_t, sin_t, pos0, nullptr, stream),
                   "q rope");

        // 4. KV path: kv_a_norm on [0..511] + interleaved RoPE on [512..575] -> BF16 cache store.
        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       ckv, row_w, static_cast<const float*>(lw.attn_kv_a_norm->data),
                       ckv, row_w, R, kl, cfg.rms_eps, stream),
                   "attn_kv_a_norm");
        check_cuda(mla::enqueue_rope_interleaved_bf16(
                       ckv, R, 1U, row_w, row_w, kl, rope / 2U, cos_t, sin_t, pos0, nullptr, stream),
                   "k rope");
        check_cuda(mla::enqueue_store_bf16_rows(ckv, row_w, latent[l], R, row_w, pos0, latent_ring[l], stream),
                   "store latent");

        // 5. Compressed Group Indexer (indexed DSA layers only).
        std::uint32_t dense_n = R;
        std::uint32_t sparse_n = 0U;
        if (lw.indexed) {
            check_cuda(mla::enqueue_rmsnorm_bf16_double(
                           ik, cfg.index_dim, static_cast<const float*>(lw.indexer_k_norm->data),
                           ik, cfg.index_dim, R, cfg.index_dim, cfg.rms_eps, stream),
                       "indexer k_norm");
            check_cuda(mla::enqueue_store_bf16_rows(
                           ik, cfg.index_dim, tkeys[l], R, cfg.index_dim, pos0, token_ring_slots, stream),
                       "store tkeys");

            const std::uint32_t g_first = pos0 / cfg.index_ratio;
            const std::uint32_t g_end = (pos0 + R) / cfg.index_ratio;
            if (g_end > g_first) {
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
                                 cfg.q_lora, cfg.index_heads * cfg.index_dim, sparse_n, true);
                check_cuda(mla::enqueue_rope_interleaved_bf16(
                               iq, sparse_n, cfg.index_heads, cfg.index_heads * cfg.index_dim,
                               cfg.index_dim, cfg.index_dim / 2U, cfg.index_dim / 4U,
                               cos_idx, sin_idx, pos0 + dense_n, nullptr, stream),
                           "indexer q rope");
                linear_q8_single(lw.indexer_proj, xn + std::size_t{dense_n} * cfg.hidden, hw,
                                 cfg.hidden, cfg.index_heads, sparse_n, false);

                mla::IndexerSelectParams sp{};
                sp.group_keys = gkeys[l];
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
            }
        }

        // 6. Query absorption (attn_k_b per head: [H, 192] -> [H, 512]) + pack BF16 qt [R, H, 576].
        check_cuda(mla::enqueue_head_q8_linear_f32(
                       static_cast<const std::uint8_t*>(lw.attn_k_b->data), qv, q_lat,
                       R, H, cfg.qk_nope, kl, H * qk, qk, H * kl, kl, true, stream),
                   "attn_k_b absorb");
        check_cuda(mla::enqueue_pack_mla_query_bf16(q_lat, qv, qt, R, H, kl, cfg.qk_nope, rope, stream),
                   "pack_mla_query_bf16");

        // 7. Absorbed MLA attention core with learnable sinks.
        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(qk));
        const float* sinks = static_cast<const float*>(lw.attn_sinks->data);
        if (!lw.indexed) {
            mla::MlaAttentionParams ap{};
            ap.qt = qt;
            ap.latent = latent[l];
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
            check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention sliding");
        } else {
            if (dense_n > 0U) {
                mla::MlaAttentionParams ap{};
                ap.qt = qt;
                ap.latent = latent[l];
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
                check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention indexed dense");
            }
            if (sparse_n > 0U) {
                mla::MlaAttentionParams ap{};
                ap.qt = qt + std::size_t{dense_n} * H * row_w;
                ap.latent = latent[l];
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
                check_cuda(mla::enqueue_mla_attention(ap, stream), "mla attention indexed sparse");
            }
        }

        // 8. Output expansion (attn_v_b per head: [H, 512] -> [H, 256]) -> sigmoid gate -> attn_output -> post_norm -> HC expand.
        check_cuda(mla::enqueue_head_q8_linear_f32(
                       static_cast<const std::uint8_t*>(lw.attn_v_b->data), o_lat, o,
                       R, H, kl, vd, H * kl, kl, H * vd, vd, true, stream),
                   "attn_v_b expand");
        check_cuda(mla::enqueue_sigmoid_gate_bf16(o, gate, o, std::size_t{R} * H * vd, stream), "attn sigmoid gate");
        linear_q8_single(lw.attn_output, o, f, H * vd, cfg.hidden, R, true);
        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       f, cfg.hidden, static_cast<const float*>(lw.post_attention_norm->data),
                       f, cfg.hidden, R, cfg.hidden, cfg.rms_eps, stream),
                   "post_attention_norm");
        check_cuda(hck::enqueue_hc_expand(hc_sub, R, f, x0, hc_mix, x1, stream), "attn hc_expand");
        std::swap(x0, x1);
    }

    void run_ffn(const Hy4CudaLayerWeights& lw, std::uint32_t R) {
        // 1. Fused HC collapse + ffn_norm -> xn [R, 3072].
        run_hc_collapse_rms(hc_sub, x0, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, lw.ffn_norm, R, xn);

        if (lw.dense) {
            // Layer 0 dense SwiGLU FFN (unclamped).
            linear_q8_multi({lw.ffn_gate, lw.ffn_up, nullptr, nullptr},
                            {g, up, nullptr, nullptr},
                            {cfg.dense_ff, cfg.dense_ff, 0U, 0U}, 2U, xn, cfg.hidden, R, true);
            check_cuda(mla::enqueue_swiglu_bf16(g, up, act, std::size_t{R} * cfg.dense_ff,
                                                ::strix::ops::glu::no_clamp, stream),
                       "dense swiglu");
            linear_q8_single(lw.ffn_down, act, f, cfg.dense_ff, cfg.hidden, R, true);
        } else {
            // LatentMoE (layers 1..41).
            const auto router_w = make_dense_weight(lw.ffn_gate_inp, cfg.hidden, cfg.experts);
            const cc::DenseArith r_arith = (R >= 9U && opts.q8_prefill_mma1) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
            check_cuda(cc::dense_rows(router_w, xn, rlog, R, nullptr, stream, r_arith), "router dense_rows");
            check_cuda(mla::enqueue_sigmoid_route_select_ascending(
                           R, rlog, cfg.experts, static_cast<const float*>(lw.exp_probs_b->data),
                           cfg.top_k, cfg.routed_scale, routes, rweights, stream),
                       "router select");

            // Fused latent down + shared gate + shared up.
            linear_q8_multi({lw.ffn_routed_down, lw.ffn_gate_shexp, lw.ffn_up_shexp, nullptr},
                            {z, g, up, nullptr},
                            {cfg.latent, cfg.shared_ff, cfg.shared_ff, 0U}, 3U, xn, cfg.hidden, R, true);

            // Native 68 B/group int4_g128 routed experts (R=1 decode / R=2..8 union / R=9..128 grouped prefill).
            i4::MoeShape ms{};
            ms.hidden = cfg.latent;
            ms.intermediate = cfg.expert_ff;
            ms.experts = cfg.experts;
            ms.top_k = cfg.top_k;
            ms.rows = R;

            i4::MoeBindings mb{};
            mb.input = z;
            mb.gate = static_cast<const std::uint8_t*>(lw.ffn_gate_exps->data);
            mb.up = static_cast<const std::uint8_t*>(lw.ffn_up_exps->data);
            mb.down = static_cast<const std::uint8_t*>(lw.ffn_down_exps->data);
            mb.routes = routes;
            mb.route_weights = rweights;
            mb.base = nullptr;
            mb.act_scratch = act_scratch;
            mb.rawdots = rawdots;
            mb.combined = acc;
            mb.status = moe_status;
            mb.fused_gate_up = false;
            mb.swiglu_limit = cfg.swiglu_limit;
            mb.combine_mode = i4::CombineMode::bf16_steps;

            if (R == 1U) {
                check_cuda(i4::enqueue_moe_decode_r1(ms, mb, stream), "int4_g128 moe decode_r1");
            } else if (R <= i4::kMaxUnionRows) {
                check_cuda(i4::enqueue_moe_union(
                               ms, mb, static_cast<::strix::moe::expert_union::Plan*>(union_plan), stream),
                           "int4_g128 moe union");
            } else {
                check_cuda(i4::enqueue_moe_prefill(ms, mb, csr_plan, stream), "int4_g128 moe prefill");
            }

            // Shared expert SwiGLU (unclamped) + down, and routed latent up.
            check_cuda(mla::enqueue_swiglu_bf16(g, up, act, std::size_t{R} * cfg.shared_ff,
                                                ::strix::ops::glu::no_clamp, stream),
                       "shexp swiglu");
            linear_q8_single(lw.ffn_down_shexp, act, shared, cfg.shared_ff, cfg.hidden, R, true);
            linear_q8_single(lw.ffn_routed_up, acc, routed, cfg.latent, cfg.hidden, R, true);
            check_cuda(mla::enqueue_add_bf16(routed, shared, f, std::size_t{R} * cfg.hidden, stream), "add routed+shared");
        }

        check_cuda(mla::enqueue_rmsnorm_bf16_double(
                       f, cfg.hidden, static_cast<const float*>(lw.post_ffw_norm->data),
                       f, cfg.hidden, R, cfg.hidden, cfg.rms_eps, stream),
                   "post_ffw_norm");
        check_cuda(hck::enqueue_hc_expand(hc_sub, R, f, x0, hc_mix, x1, stream), "ffn hc_expand");
        std::swap(x0, x1);
    }

    // Executes R tokens starting at pos0 through all active trunk layers, optionally running the LM head
    // on either all R rows (head_all = true) or just the last row R-1 (head_last = true).
    void run_chunk(std::span<const std::uint32_t> chunk, std::uint32_t pos0,
                   bool head_all, bool head_last, bool copy_logits_to_host, bool speculative) {
        validate_chunk(chunk, pos0);
        const auto R = static_cast<std::uint32_t>(chunk.size());
        if (head_all && R > max_head_rows) {
            throw std::invalid_argument("hy4 cuda forward: head_rows exceeds max_head_rows");
        }

        const auto t_total0 = std::chrono::steady_clock::now();
        StepTimingMs tm{};

        // 0. Kick off async Engram NVMe read-ahead immediately so it overlaps with embedding + layer 0..30.
        // Always drain the async Engram worker before leaving run_chunk (normal return or exception).
        EngramIdleGuard idle_guard{this};
        kick_engram_prefetch(pos0, R, speculative);

        // 1. Embedding + 4-stream broadcast.
        const auto t_emb0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto* tok_h = h_tok_pin.as<std::uint32_t>();
        std::memcpy(tok_h, chunk.data(), std::size_t{R} * sizeof(std::uint32_t));
        check_cuda(cudaMemcpyAsync(d_tok_ids, tok_h, std::size_t{R} * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "token ids H2D");
        const auto emb_w = make_dense_weight(scaffold->globals().token_embd, cfg.hidden, cfg.vocab);
        check_cuda(cc::embedding_rows(emb_w, d_tok_ids, xn, R, stream), "embedding_rows");
        check_cuda(mla::enqueue_broadcast_4stream(xn, x0, R, cfg.hidden, stream), "broadcast_4stream");
        if (timing) {
            check_cuda(cudaStreamSynchronize(stream), "embed timing sync");
            tm.embed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_emb0).count();
        }

        // 2. 42 trunk layers.
        const auto& layers = scaffold->layers();
        for (std::uint32_t l = 0U; l < active_layers; ++l) {
            const auto& lw = layers[l];
            if (engram_ordinals[l] != UINT32_MAX) {
                run_engram(lw, engram_ordinals[l], pos0, R, tm.engram_io, tm.engram_gpu);
            }

            const auto t_a0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            run_attention(lw, pos0, R);
            if (timing) {
                check_cuda(cudaStreamSynchronize(stream), "attn timing sync");
                tm.attention += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a0).count();
            }

            const auto t_f0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            run_ffn(lw, R);
            if (timing) {
                check_cuda(cudaStreamSynchronize(stream), "ffn timing sync");
                tm.ffn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f0).count();
            } else if ((l & 3U) == 0U) {
                (void)cudaStreamQuery(stream);
            }
        }

        // 3. Output head + greedy argmax.
        if (head_all || head_last) {
            const auto t_h0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const std::uint32_t head_rows = head_all ? R : 1U;
            if (head_rows > max_head_rows) {
                throw std::invalid_argument("hy4 cuda forward: head_rows exceeds max_head_rows");
            }
            const float* x_head = head_all ? x0 : (x0 + std::size_t{R - 1U} * 4U * cfg.hidden);
            const auto& gl = scaffold->globals();
            run_hc_collapse_rms(hc_head, x_head, gl.output_hc_fn, gl.output_hc_base, gl.output_hc_scale,
                                gl.output_norm, head_rows, xn);
            namespace hp = ::strix::cuda::core::head_argmax;
            const bool use_screened_q8 = !copy_logits_to_host && screened_q8 && screened_q8->usable() &&
                                         head_rows <= screened_q8->max_lanes();
            const bool use_screened_bf16 = !copy_logits_to_host && !use_screened_q8 && screened_bf16 &&
                                           screened_bf16->usable() && head_rows <= screened_bf16->max_lanes();
            if (use_screened_q8) {
                check_cuda(screened_q8->enqueue(xn, hp::EmitIndexOrNone{d_argmax_out}, stream, head_rows, cfg.hidden),
                           "lm_head screened q8");
            } else if (use_screened_bf16) {
                check_cuda(screened_bf16->enqueue(xn, hp::EmitIndexOrNone{d_argmax_out}, stream, head_rows, cfg.hidden),
                           "lm_head screened bf16");
            } else {
                const auto lm_w = make_dense_weight(gl.output, cfg.hidden, cfg.vocab);
                const cc::DenseArith lm_arith = (head_rows >= 9U) ? cc::DenseArith::mma1 : cc::DenseArith::fp32;
                check_cuda(cc::dense_rows(lm_w, xn, d_logits, head_rows, nullptr, stream, lm_arith), "lm_head dense_rows");
                check_cuda(cc::argmax_rows(d_logits, cfg.vocab, head_rows, d_argmax_out, d_argmax_ws, stream), "argmax_rows");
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

        tm.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        last_time = tm;
    }
};

// ---- Public API ----------------------------------------------------------------------------------------------------

Hy4CudaForward::Hy4CudaForward(const ForwardOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Hy4CudaForward::~Hy4CudaForward() = default;

void Hy4CudaForward::reset() noexcept {
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        try {
            reader->discard_speculative();
        } catch (...) {
        }
    }
    impl_->pos = 0U;
    impl_->pending_rows = 0U;
    impl_->tokens.clear();
    impl_->host_greedy.clear();
}

const std::vector<float>& Hy4CudaForward::step(std::uint32_t token) {
    if (impl_->pending_rows != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before step()");
    }
    const std::uint32_t p = impl_->pos;
    const std::array<std::uint32_t, 1> one{token};
    impl_->validate_chunk(one, p);
    impl_->wait_engram_idle();
    Impl::TokenRollbackGuard rollback{impl_.get(), impl_->tokens.size(), false};
    impl_->tokens.push_back(token);
    impl_->run_chunk(one, p, false, true, true, false);
    impl_->pos = p + 1U;
    rollback.commit();
    return impl_->host_logits;
}

std::uint32_t Hy4CudaForward::step_greedy(std::uint32_t token) {
    if (impl_->pending_rows != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before step_greedy()");
    }
    const std::uint32_t p = impl_->pos;
    const std::array<std::uint32_t, 1> one{token};
    impl_->validate_chunk(one, p);
    impl_->wait_engram_idle();
    Impl::TokenRollbackGuard rollback{impl_.get(), impl_->tokens.size(), false};
    impl_->tokens.push_back(token);
    impl_->run_chunk(one, p, false, true, false, false);
    impl_->pos = p + 1U;
    rollback.commit();
    return impl_->host_greedy.at(0);
}

void Hy4CudaForward::forward_rows(std::span<const std::uint32_t> tokens_in, bool fetch_logits) {
    if (impl_->pending_rows != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows already pending");
    }
    if (tokens_in.empty() || tokens_in.size() > impl_->max_head_rows) {
        throw std::invalid_argument("hy4 cuda forward: forward_rows count outside 1..max_head_rows");
    }
    const std::uint32_t p0 = impl_->pos;
    impl_->validate_chunk(tokens_in, p0);
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        reader->discard_speculative();
    }
    Impl::TokenRollbackGuard rollback{impl_.get(), impl_->tokens.size(), true};
    impl_->tokens.insert(impl_->tokens.end(), tokens_in.begin(), tokens_in.end());
    impl_->run_chunk(tokens_in, p0, true, false, fetch_logits, true);
    impl_->pending_rows = static_cast<std::uint32_t>(tokens_in.size());
    rollback.commit();
}

std::span<const std::uint32_t> Hy4CudaForward::rows_greedy() const noexcept {
    return impl_->host_greedy;
}

const std::vector<float>& Hy4CudaForward::rows_logits() const noexcept {
    return impl_->host_logits;
}

void Hy4CudaForward::commit_rows(std::uint32_t accepted) {
    if (impl_->pending_rows == 0U) {
        throw std::logic_error("hy4 cuda forward: commit_rows called without pending forward_rows");
    }
    if (accepted > impl_->pending_rows) {
        throw std::invalid_argument("hy4 cuda forward: commit_rows accepted > pending_rows");
    }
    impl_->wait_engram_idle();
    if (auto* reader = impl_->scaffold->engram_reader()) {
        reader->commit_speculative(accepted);
    }
    const std::uint32_t dropped = impl_->pending_rows - accepted;
    if (dropped > 0U && impl_->tokens.size() >= dropped) {
        impl_->tokens.resize(impl_->tokens.size() - dropped);
    }
    impl_->pos += accepted;
    impl_->pending_rows = 0U;
}

std::uint32_t Hy4CudaForward::prefill(std::span<const std::uint32_t> prompt,
                                      std::uint32_t chunk_rows,
                                      bool fetch_last_logits) {
    if (impl_->pending_rows != 0U) {
        throw std::logic_error("hy4 cuda forward: uncommitted forward_rows pending before prefill()");
    }
    if (prompt.empty()) {
        throw std::invalid_argument("hy4 cuda forward: empty prompt");
    }
    if (impl_->pos > impl_->opts.context ||
        prompt.size() > static_cast<std::size_t>(impl_->opts.context - impl_->pos)) {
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

    std::size_t off = 0U;
    while (off < prompt.size()) {
        const std::size_t n = std::min<std::size_t>(step_sz, prompt.size() - off);
        const bool is_last = (off + n == prompt.size());
        const auto sub = prompt.subspan(off, n);
        const std::uint32_t p0 = impl_->pos;
        impl_->validate_chunk(sub, p0);
        impl_->wait_engram_idle();
        Impl::TokenRollbackGuard rollback{impl_.get(), impl_->tokens.size(), false};
        impl_->tokens.insert(impl_->tokens.end(), sub.begin(), sub.end());
        impl_->run_chunk(sub, p0, false, is_last, is_last && fetch_last_logits, false);
        impl_->pos = p0 + static_cast<std::uint32_t>(n);
        rollback.commit();
        off += n;
    }
    return impl_->host_greedy.at(0);
}

const std::vector<float>& Hy4CudaForward::last_logits() const noexcept { return impl_->host_logits; }
const Config& Hy4CudaForward::config() const noexcept { return impl_->cfg; }
std::uint32_t Hy4CudaForward::active_layers() const noexcept { return impl_->active_layers; }
std::uint32_t Hy4CudaForward::position() const noexcept { return impl_->pos; }
std::uint32_t Hy4CudaForward::context() const noexcept { return impl_->opts.context; }
const std::vector<std::uint32_t>& Hy4CudaForward::token_history() const noexcept { return impl_->tokens; }
const Hy4CudaForwardScaffold& Hy4CudaForward::scaffold() const noexcept { return *impl_->scaffold; }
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
