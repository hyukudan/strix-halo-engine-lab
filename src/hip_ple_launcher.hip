#include "strix/weight/decoder_format.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "core/gemv_tree.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/decline.hpp"
#include <iostream>
#include "strix/hip_wave32_dpp.hpp"
#include "core/ordered_reduce.hpp"
#include "core/ple_value_norm.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/known_prefill_limits.hpp"
#include "strix/hip_ple_launcher.hpp"
#include "strix/ple_projection_format.hpp"
#include "strix/ple_projection_tile.hpp"

#include "strix/dispatch_resources.hpp"
#include "strix/prepared_tensor_views.hpp"
#include "strix/ple_embedding_lookup.hpp"
#include "strix/ple_paged.hpp"
#include "strix/ple_reclaim.hpp"
#include "strix/ple_gap_witness.hpp"
#include "strix/ple_staged_gather.hpp"
#include "strix/iq4_nl.hpp"
#include "strix/ple_workspace.hpp"
#include "strix/graph_ple.hpp"
#include "strix/ple_device_gather.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/prefill_identity.hpp"
#include "hip_q8_rows_gemv.hpp"
#include "hip_dense_f16_tiled.hpp"
#include "core/bf16_rows_f16.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <thread>
#include <vector>
#include <string>
#include <string_view>
#include <utility>
#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace strix {
// STRIX_PLE_GAP_WITNESS=1 (or STRIX_PLE_ROLLING_STATS=1): diagnostic only; see strix/ple_gap_witness.hpp.
// Brackets the host PLE gather of an eager decode step and of a verify window with two timing events on the
// execution stream; no bytes, launches or synchronizations of the default path change.
namespace ple_gap {
struct HipEvents {
    using Event = hipEvent_t;
    using Stream = hipStream_t;
    static bool create(Event& e) noexcept { return hipEventCreate(&e) == hipSuccess; }
    static void destroy(Event& e) noexcept { (void)hipEventDestroy(e); }
    static bool record(Event& e, Stream s) noexcept { return hipEventRecord(e, s) == hipSuccess; }
    static bool query(Event& e) noexcept { return hipEventQuery(e) == hipSuccess; }
    static bool elapsed(float& ms, Event& a, Event& b) noexcept { return hipEventElapsedTime(&ms, a, b) == hipSuccess; }
};
using HipSite = Site<HipEvents>;
HipSite& eager_site() { static HipSite site("eager-decode"); return site; }
HipSite& window_site() { static HipSite site("verify-window"); return site; }
double since_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace ple_gap

// STRIX_PLE_WINDOW_WARM (default on; =0, STRIX_QPF2K_DEFAULTS=0 or STRIX_BASELINE=1 turn it off): decode cache
// warming for the next verify window's PLE rows. The MTP draft loop reports
// each window row's input token as soon as the host knows it (the pending token when the draft chain starts, each
// draft after its step); the row's n-gram table rows are hashed from the last published history exactly as launch()
// hashes them and a worker loads their pages into the rolling-residency decode cache (Turn::warm). No bytes are
// handed to the window: its launch() runs unchanged and its leased gather finds the pages cached. A wrong guess
// (stale history, rejected or padded rows, a min-p stop) only leaves warm pages that the decode quota evicts.
namespace ple_window_warm {
namespace {
struct Warmer {
    std::mutex mutex;
    std::condition_variable wake;
    std::thread thread;
    bool stop = false;
    // Registered by the last verify launch() (source) and the last history publication (history).
    std::weak_ptr<ple_reclaim::ResidencyManager::Turn> turn;
    std::uintptr_t table = 0;
    std::uint64_t generation = 0;
    PleHistoryHashContract contract{};
    bool source = false, history_valid = false;
    std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1> history{};
    // The cycle being warmed: row ids of rows [0, rows), queued rows not yet loaded.
    std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1> previous{};
    std::array<std::uint64_t, 8U * PleHistoryHashContract::maximum_heads> ids{};
    std::uint32_t rows = 0, queued_from = 0, heads = 0;
    bool cycle = false;
    unsigned jobs = 0;   // queued or running warm calls
    std::chrono::steady_clock::time_point warmed_at;
    // STRIX_CYCLE_TIMING counters.
    unsigned long long cycles = 0, warmed_rows = 0, row_reads = 0, pages_read = 0, errors = 0, windows = 0,
        window_rows = 0, matched_rows = 0, pending_at_window = 0;
    double warm_ms = 0, ahead_ms = 0, warm_wait_ms = 0;
    unsigned long long ahead_n = 0;
    bool timing = ::strix::levers::raw("STRIX_CYCLE_TIMING") != nullptr;
    ~Warmer() {
        {
            const std::lock_guard lock(mutex);
            stop = true;
        }
        wake.notify_all();
        if (thread.joinable()) thread.join();
        if (ple_gap::enabled() && cycles)
            std::fprintf(stderr, "ple-gap warm-worker: cycles=%llu rows-warmed=%llu pages-read=%llu worker-ms=%.3f "
                "worker-read-wait-ms=%.3f (background, not in exposed) errors=%llu windows=%llu rows=%llu matched=%llu "
                "warm-running-at-window=%llu warm-done-ahead-ms=%.4f (%llu windows)\n",
                cycles, warmed_rows, pages_read, warm_ms, warm_wait_ms, errors, windows, window_rows, matched_rows,
                pending_at_window, ahead_n ? ahead_ms / static_cast<double>(ahead_n) : 0.0, ahead_n);
        if (!timing || !cycles) return;
        std::fprintf(stderr, "window PLE warm: %llu cycles, rows warmed %llu, row reads %llu, pages read %llu, warm %.4f ms/cycle, "
            "errors %llu; %llu windows: rows %llu matched %llu, warm done %.4f ms before window start (%llu windows), "
            "warm still running at window start %llu\n",
            cycles, warmed_rows, row_reads, pages_read, warm_ms / static_cast<double>(cycles), errors, windows, window_rows,
            matched_rows, ahead_n ? ahead_ms / static_cast<double>(ahead_n) : 0.0, ahead_n, pending_at_window);
    }
    // Caller holds mutex: hashes the cycle's next row and queues it.
    void add(std::uint32_t token) {
        if (!cycle || rows >= 8U) return;
        const auto context = static_cast<std::size_t>(contract.ngram_size - 1U);
        const auto hash = hash_ple_token(contract, token, std::span<const std::uint32_t>(previous.data(), context));
        if (hash.row_count != heads) { cycle = false; return; }
        std::copy_n(hash.row_ids.begin(), heads, ids.begin() + static_cast<std::size_t>(rows) * heads);
        std::copy_n(hash.next_context.begin(), context, previous.begin());
        ++rows;
        if (!thread.joinable()) thread = std::thread([this] { run(); });
        wake.notify_one();
    }
    void run() noexcept {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [this] { return stop || (cycle && queued_from < rows); });
            if (stop) return;
            const std::vector<std::uint64_t> batch(ids.begin() + static_cast<std::size_t>(queued_from) * heads,
                ids.begin() + static_cast<std::size_t>(rows) * heads);
            const auto count = rows - queued_from;
            queued_from = rows;
            const auto owner = turn.lock();
            const auto address = table;
            const auto gen = generation;
            ++jobs;
            lock.unlock();
            std::uint64_t read = 0;
            bool failed = !owner;
            const auto t0 = std::chrono::steady_clock::now();
            ple_reclaim::DirectActivity activity;
            if (owner) {
                // Worker reads are background: their joins count as hidden wait, never as demand (exposed) wait.
                const ple_reclaim::DirectReadScope scope(true, &activity);
                try { read = owner->warm(address, gen, batch); } catch (...) { failed = true; }
            }
            const auto t1 = std::chrono::steady_clock::now();
            lock.lock();
            --jobs;
            warm_wait_ms += static_cast<double>(activity.wait_ns) / 1e6;
            warmed_at = t1;
            warmed_rows += count; row_reads += batch.size(); pages_read += read; errors += failed ? 1U : 0U;
            warm_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }
};
Warmer& warmer() {
    static Warmer instance;
    return instance;
}
}  // namespace

bool enabled() noexcept {
    static const bool on = qpf2k::ple_window_warm_switch(
        ::strix::levers::raw("STRIX_PLE_WINDOW_WARM"), ::strix::levers::raw("STRIX_QPF2K_DEFAULTS"), ::strix::levers::raw("STRIX_BASELINE"));
    return on;
}
void begin(std::uint32_t token) noexcept {
    if (!enabled()) return;
    auto& w = warmer();
    const std::lock_guard lock(w.mutex);
    try {
        w.cycle = w.source && w.history_valid && !w.turn.expired();
        if (!w.cycle) return;
        w.previous = w.history; w.rows = 0; w.queued_from = 0; w.heads = w.contract.head_count;
        if (!w.heads || w.heads > PleHistoryHashContract::maximum_heads) { w.cycle = false; return; }
        ++w.cycles;
        w.add(token);
    } catch (...) { w.cycle = false; }
}
void draft(std::uint32_t step, std::uint32_t token) noexcept {
    if (!enabled()) return;
    auto& w = warmer();
    const std::lock_guard lock(w.mutex);
    try {
        if (w.cycle && step + 1U == w.rows) w.add(token);
    } catch (...) { w.cycle = false; }
}
namespace {
// launch(): a verify window starts; compares its row ids with the warmed ones and ends the cycle.
void window(std::span<const PleHistoryHashResult> hashes, std::chrono::steady_clock::time_point start) noexcept {
    if (!enabled()) return;
    auto& w = warmer();
    const std::lock_guard lock(w.mutex);
    if (!w.cycle) return;
    ++w.windows; w.window_rows += hashes.size();
    for (std::size_t r = 0; r < hashes.size() && r < w.rows; ++r)
        if (hashes[r].row_count == w.heads &&
            std::equal(hashes[r].row_ids.begin(), hashes[r].row_ids.begin() + w.heads, w.ids.begin() + r * w.heads)) ++w.matched_rows;
    if (w.jobs || w.queued_from < w.rows) ++w.pending_at_window;
    else if (w.queued_from) {
        w.ahead_ms += std::chrono::duration<double, std::milli>(start - w.warmed_at).count(); ++w.ahead_n;
    }
    w.cycle = false;
}
void register_source(const std::shared_ptr<ple_reclaim::ResidencyManager::Turn>& turn, const RuntimeTensorBinding& table,
    const PleHistoryHashContract& contract) noexcept {
    if (!enabled()) return;
    auto& w = warmer();
    const std::lock_guard lock(w.mutex);
    w.source = static_cast<bool>(turn);
    if (!turn) return;
    w.turn = turn; w.table = table.address; w.generation = table.allocation_generation; w.contract = contract;
}
void register_history(const PleHistoryHashResult& hash) noexcept {
    if (!enabled()) return;
    auto& w = warmer();
    const std::lock_guard lock(w.mutex);
    w.history_valid = hash.context_count && hash.context_count <= w.history.size();
    std::copy_n(hash.next_context.begin(), std::min<std::size_t>(hash.context_count, w.history.size()), w.history.begin());
}
}  // namespace
}  // namespace ple_window_warm

namespace {

namespace value_norm_math = core::ple_value_norm;

constexpr std::uint32_t kThreads = 256;
constexpr std::uint64_t kLauncherTag =
    0x504c454c41554e32ULL;
constexpr std::uint64_t fnv_offset =
    14695981039346656037ULL;
constexpr std::uint64_t fnv_prime =
    1099511628211ULL;

using hip_ggml::Q8Block;
using hip_ggml::IQ4XSBlock;

using WeightKind = ::strix::weight::DecoderFormat;

using SmallWeightKind = ::strix::weight::DecoderFormat;

struct TensorPair {
    const ManifestTensor* manifest = nullptr;
    const RuntimeTensorBinding* runtime = nullptr;
};

struct PleTensors {
    TensorPair table;
    TensorPair key;
    TensorPair value;
    TensorPair norm_key;
    TensorPair norm_query;
    TensorPair norm_conv;
    TensorPair conv;
};

void hash_u64(
    std::uint64_t& hash,
    std::uint64_t value) noexcept {
    for (unsigned shift = 0;
         shift < 64;
         shift += 8) {
        hash ^= (value >> shift) & 0xffULL;
        hash *= fnv_prime;
    }
}

void check_hip(
    hipError_t error,
    const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(
            std::string(operation) +
            ": " +
            hipGetErrorString(error));
    }
}

void validate_config(
    const HipPleLauncherConfig& config) {
    if (const auto error =
            config.model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    if (config.activation !=
        HipActivationStorage::bf16) {
        throw std::invalid_argument(
            "HIP PLE v1 targets canonical BF16 activations only");
    }
    if (config.stream_activation.has_value() &&
        *config.stream_activation != HipActivationStorage::bf16 &&
        *config.stream_activation != HipActivationStorage::fp32) {
        throw std::invalid_argument(
            "HIP PLE supports BF16 or FP32 HC streams only");
    }
    // Described Qwen PLE geometry: 16 n-gram heads (ngram 3 x 8), conv 4, four HC streams. The gather and the
    // projections take the head width at run time (multiple of 32: Q8_0 block rows); Flash Next 160, the
    // described 35B-A3B contract 128.
    if (config.model.ple_head_count() != 16 ||
        config.model.ple_head_dim() == 0 || config.model.ple_head_dim() % 32U != 0 ||
        config.model.ple_head_dim() > 160 ||
        config.model.ple_conv_kernel_size != 4 ||
        config.model.ngram_size != 3 ||
        config.model.hc_count != 4) {
        throw std::invalid_argument(
            "HIP PLE v1 requires the described Qwen PLE geometry (16 heads, width %32 <= 160, conv 4, ngram 3, 4 HC)");
    }
}

WeightKind weight_kind(
    std::uint32_t type) {
    switch (type) {
    case 0: return WeightKind::f32;
    case 1: return WeightKind::f16;
    case ple_projection::ggml_q8_0: return WeightKind::q8_0;
    case 23: return WeightKind::iq4_xs;
#define STRIX_GGML_KIND_MAP(kind, type) case type: return WeightKind::kind;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_MAP) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_MAP) STRIX_GGML_KIND_MAP(iq4_nl, 20)
#undef STRIX_GGML_KIND_MAP
    case ple_projection::ggml_bf16: return WeightKind::bf16;
    default:
        throw std::invalid_argument(
            "HIP PLE projection supports F32, F16, BF16, Q8_0 and IQ4_XS");
    }
}

SmallWeightKind small_weight_kind(
    std::uint32_t type) {
    switch (type) {
    case 0: return SmallWeightKind::f32;
    case 1: return SmallWeightKind::f16;
    case 30: return SmallWeightKind::bf16;
    default:
        throw std::invalid_argument(
            "HIP PLE norm/conv supports F32, F16 and BF16");
    }
}

using numeric::bf16_bits::bf16_to_float;
using numeric::bf16_bits::float_to_bf16;

template <WeightKind Kind>
__device__ float load_weight(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature);

template <>
__device__ float load_weight<WeightKind::f32>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return static_cast<const float*>(
        weights)[
        row * row_width +
        feature];
}

template <>
__device__ float load_weight<WeightKind::f16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return __half2float(
        static_cast<const __half*>(
            weights)[
            row * row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::bf16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return bf16_to_float(
        static_cast<
            const std::uint16_t*>(
                weights)[
            row * row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::q8_0>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return hip_ggml::q8_0_value(weights, row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::iq4_xs>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return hip_ggml::iq4_xs_value(weights, row_width, row, feature);
}

__device__ float load_small(
    const void* values,
    SmallWeightKind kind,
    std::uint64_t index) {
    switch (kind) {
    case SmallWeightKind::f32:
        return static_cast<
            const float*>(values)[index];
    case SmallWeightKind::f16:
        return __half2float(
            static_cast<
                const __half*>(values)[index]);
    case SmallWeightKind::bf16:
        return bf16_to_float(
            static_cast<
                const std::uint16_t*>(
                    values)[index]);
        default: break;
    }
    return 0.0F;
}

#define STRIX_GGML_KIND_LOAD(kind, type)                                                          \
    template <>                                                                                   \
    __device__ float load_weight<WeightKind::kind>(                                               \
        const void* weights, std::uint32_t row_width, std::uint64_t row, std::uint32_t feature) { \
        return hip_ggml::element<type>(weights, row_width, row, feature);                        \
    }
STRIX_GGML_KINDS_K(STRIX_GGML_KIND_LOAD) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_LOAD) STRIX_GGML_KIND_LOAD(iq4_nl, 20)
#undef STRIX_GGML_KIND_LOAD

std::uint32_t ggml_type_of(WeightKind kind) {
    switch (kind) {
#define STRIX_GGML_KIND_TYPE(k, type) case WeightKind::k: return type;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_TYPE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_TYPE) STRIX_GGML_KIND_TYPE(iq4_nl, 20)
#undef STRIX_GGML_KIND_TYPE
    default: return 0;
    }
}

std::uint64_t required_weight_bytes(
    WeightKind kind,
    std::uint32_t input_width,
    std::uint64_t output_rows) {
    switch (kind) {
    case WeightKind::f32:
        return
            static_cast<std::uint64_t>(
                input_width) *
            output_rows * 4ULL;
    case WeightKind::f16:
    case WeightKind::bf16:
        return
            static_cast<std::uint64_t>(
                input_width) *
            output_rows * 2ULL;
    case WeightKind::q8_0:
        if (input_width % 32U != 0) {
            throw std::invalid_argument(
                "Q8_0 PLE projection width must divide 32");
        }
        return
            static_cast<std::uint64_t>(
                input_width / 32U) *
            output_rows *
            sizeof(Q8Block);
    case WeightKind::iq4_xs:
        if (input_width % 256U != 0) {
            throw std::invalid_argument(
                "IQ4_XS PLE projection width must divide 256");
        }
        return
            static_cast<std::uint64_t>(
                input_width / 256U) *
            output_rows *
            sizeof(IQ4XSBlock);
    default: {
        const auto g = hip_ggml::geometry(ggml_type_of(kind));
        if (g.elements == 0 || input_width % g.elements != 0) {
            throw std::invalid_argument("weight width is not a multiple of its GGUF block");
        }
        return static_cast<std::uint64_t>(input_width / g.elements) * output_rows * g.bytes;
    }
    }
    throw std::logic_error(
        "unreachable PLE weight kind");
}

std::uint64_t small_weight_bytes(
    SmallWeightKind kind,
    std::uint64_t elements) {
    switch (kind) {
    case SmallWeightKind::f32:
        return elements * 4ULL;
    case SmallWeightKind::f16:
    case SmallWeightKind::bf16:
        return elements * 2ULL;
        default: break;
    }
    throw std::logic_error(
        "unreachable PLE small weight kind");
}

// HC stream element access: BF16 (canonical) or FP32 streams; the arithmetic around them is unchanged.
__device__ __forceinline__ float ple_stream_load(const std::uint16_t* p) { return bf16_to_float(*p); }
__device__ __forceinline__ float ple_stream_load(const float* p) { return *p; }
__device__ __forceinline__ void ple_stream_store(std::uint16_t* p, float v) { *p = float_to_bf16(v); }
__device__ __forceinline__ void ple_stream_store(float* p, float v) { *p = v; }

// True when the launcher's HC streams are FP32 (activation stays BF16).
bool ple_fp32_streams(const HipPleLauncherConfig& config) noexcept {
    return hip_stream_storage(config.activation, config.stream_activation) == HipActivationStorage::fp32;
}

template <WeightKind Kind>
struct ProjectBf16ToFp32 {
    using Input = std::uint16_t;
    using Output = float;
    static constexpr std::uint32_t threads = kThreads;
    static __device__ __forceinline__ float activation(const Input* input, std::uint32_t feature) { return bf16_to_float(input[feature]); }
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature) {
        return load_weight<Kind>(weights, width, row, feature);
    }
    static __device__ __forceinline__ Output finish(float sum) { return sum; }
};

// Same 256-leaf DAG as rows_kernel<ProjectBf16ToFp32<q8_0>> (core/gemv_tree.hpp) inside one wave per row:
// leaf t=8*lane+local accumulates features t, t+256, ... in order, then the
// LDS tree (strides 128..8 are lane shuffles 16..1, strides 4..1 are local).
__global__ __launch_bounds__(256) void project_wave8_q8_bf16_to_fp32_kernel(
    const std::uint16_t* input, const void* weights,
    std::uint32_t input_width, std::uint32_t output_width, float* output) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    float partial[8]{};
    const auto* blocks = static_cast<const Q8Block*>(weights) + static_cast<std::uint64_t>(row) * (input_width / 32U);
    for (std::uint32_t chunk = 0; chunk < input_width; chunk += kThreads) {
        const auto feature = chunk + 8U * lane;
        if (feature < input_width) {
            const auto& block = blocks[feature / 32U];
#pragma unroll
            for (unsigned local = 0; local < 8; ++local)
                partial[local] += bf16_to_float(input[feature + local]) *
                    (__half2float(block.scale) * static_cast<float>(block.values[feature % 32U + local]));
        }
    }
#pragma unroll
    for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) {
            const auto partner = strix::hip_wave32_dpp::down_tree32(partial[local], distance);
            if (lane < distance) partial[local] += partner;
        }
    }
    if (lane == 0) {
        partial[0] += partial[4]; partial[1] += partial[5];
        partial[2] += partial[6]; partial[3] += partial[7];
        partial[0] += partial[2]; partial[1] += partial[3];
        partial[0] += partial[1];
        output[row] = partial[0];
    }
}

// Weight kinds of the wave8 rows kernel: the eight weights of features feature .. feature + 7 of one
// output row as float, each the value load_weight<Kind> returns for it, and the eight BF16
// activations of the same features as float.
//   q8_0: width % 32 == 0 (the eight features sit in one block); activations read element-wise.
//   bf16: width % 8 == 0, weights, input rows and the input stride 16-byte aligned; weights and
//         activations read as one 16-byte vector each.
template <WeightKind Kind>
struct Wave8Weights;

template <>
struct Wave8Weights<WeightKind::q8_0> {
    static __device__ __forceinline__ void weights(const void* weights, std::uint32_t width, std::uint32_t row,
                                                   std::uint32_t feature, float (&weight)[8]) {
        const auto& block = (static_cast<const Q8Block*>(weights) + static_cast<std::uint64_t>(row) * (width / 32U))[feature / 32U];
#pragma unroll
        for (unsigned local = 0; local < 8; ++local)
            weight[local] = __half2float(block.scale) * static_cast<float>(block.values[feature % 32U + local]);
    }
    static __device__ __forceinline__ void activations(const std::uint16_t* input, float (&activation)[8]) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) activation[local] = bf16_to_float(input[local]);
    }
};

template <>
struct Wave8Weights<WeightKind::bf16> {
    static __device__ __forceinline__ void unpack(const uint4 bits, float (&value)[8]) {
        const std::uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
        for (unsigned word = 0; word < 4; ++word) {
            value[2U * word] = bf16_to_float(static_cast<std::uint16_t>(words[word]));
            value[2U * word + 1U] = bf16_to_float(static_cast<std::uint16_t>(words[word] >> 16U));
        }
    }
    static __device__ __forceinline__ void weights(const void* weights, std::uint32_t width, std::uint32_t row,
                                                   std::uint32_t feature, float (&weight)[8]) {
        unpack(*reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(weights) +
                                               static_cast<std::uint64_t>(row) * width + feature), weight);
    }
    static __device__ __forceinline__ void activations(const std::uint16_t* input, float (&activation)[8]) {
        unpack(*reinterpret_cast<const uint4*>(input), activation);
    }
};

// project_wave8_q8_bf16_to_fp32_kernel for Rows inputs at once, tiles times over consecutive groups of
// Rows rows (input and output advance by Rows strides per tile): the eight weights of a lane are read
// once per tile and applied to every row of the tile with that row's own leaf accumulation and tree.
// Per row this is the 256-leaf DAG of core::gemv_tree::rows_kernel<ProjectBf16ToFp32<Kind>>: leaf
// t = 8 * lane + local accumulates features t, t + 256, ... in ascending order as sum += activation *
// weight from +0 (the same expression), then the tree folds leaf t + stride into leaf t for strides
// 128 .. 1 (strides 128 .. 8 are the lane shuffles 16 .. 1 of the same local leaf, strides 4 .. 1 the
// local pairs), so every row is bit-identical to its block-per-output launch.
template <WeightKind Kind, unsigned Rows>
__global__ __launch_bounds__(256) void project_wave8_bf16_to_fp32_rows_kernel(
    const std::uint16_t* input, std::uint32_t input_stride, const void* weights,
    std::uint32_t input_width, std::uint32_t output_width, float* output, std::uint32_t output_stride,
    std::uint32_t tiles) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    for (std::uint32_t tile = 0; tile < tiles; ++tile) {
        const auto* tile_input = input + static_cast<std::uint64_t>(tile) * Rows * input_stride;
        float partial[Rows][8]{};
        for (std::uint32_t chunk = 0; chunk < input_width; chunk += kThreads) {
            const auto feature = chunk + 8U * lane;
            if (feature < input_width) {
                float weight[8];
                Wave8Weights<Kind>::weights(weights, input_width, row, feature, weight);
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r) {
                    float activation[8];
                    Wave8Weights<Kind>::activations(tile_input + r * input_stride + feature, activation);
#pragma unroll
                    for (unsigned local = 0; local < 8; ++local)
                        partial[r][local] += activation[local] * weight[local];
                }
            }
        }
        auto* tile_output = output + static_cast<std::uint64_t>(tile) * Rows * output_stride;
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
#pragma unroll
            for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
                for (unsigned local = 0; local < 8; ++local) {
                    const auto partner = strix::hip_wave32_dpp::down_tree32(partial[r][local], distance);
                    if (lane < distance) partial[r][local] += partner;
                }
            }
            if (lane == 0) {
                auto* p = partial[r];
                p[0] += p[4]; p[1] += p[5];
                p[2] += p[6]; p[3] += p[7];
                p[0] += p[2]; p[1] += p[3];
                p[0] += p[1];
                tile_output[static_cast<std::uint64_t>(r) * output_stride + row] = p[0];
            }
        }
    }
}

// Rows * tiles consecutive rows of one projection (outputs per row, output stride = outputs).
template <WeightKind Kind, unsigned Rows>
void launch_wave8_rows(const std::uint16_t* input, std::uint32_t input_stride, const void* weights, std::uint32_t width,
    std::uint32_t outputs, float* output, std::uint32_t tiles, auto stream) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wave8_bf16_to_fp32_rows_kernel<Kind, Rows>),
        dim3((outputs + 7U) / 8U), dim3(256), 0, stream, input, input_stride, weights, width, outputs, output, outputs, tiles);
}

// The launch shapes of the rows paths: count <= 8 rows (one tile of count rows; eight rows as two
// tiles of four, since eight register-resident rows run 3x slower than two four-row passes) and the
// prefill wide group of kPleWideRows rows (tiles of four). False when count is outside 1 .. 8.
template <WeightKind Kind>
bool launch_wave8_rows_count(std::uint32_t count, const std::uint16_t* input, std::uint32_t input_stride, const void* weights,
    std::uint32_t width, std::uint32_t outputs, float* output, auto stream) {
    const auto launch = [&](auto rows, std::uint32_t tiles) {
        launch_wave8_rows<Kind, decltype(rows)::value>(input, input_stride, weights, width, outputs, output, tiles, stream);
    };
    switch (count) {
    case 1: launch(std::integral_constant<unsigned, 1>{}, 1U); return true;
    case 2: launch(std::integral_constant<unsigned, 2>{}, 1U); return true;
    case 3: launch(std::integral_constant<unsigned, 3>{}, 1U); return true;
    case 4: launch(std::integral_constant<unsigned, 4>{}, 1U); return true;
    case 5: launch(std::integral_constant<unsigned, 5>{}, 1U); return true;
    case 6: launch(std::integral_constant<unsigned, 6>{}, 1U); return true;
    case 7: launch(std::integral_constant<unsigned, 7>{}, 1U); return true;
    case 8: launch(std::integral_constant<unsigned, 4>{}, 2U); return true;
    default: return false;
    }
}
constexpr unsigned kWave8WideTile = 4U;
template <WeightKind Kind>
void launch_wave8_rows_wide(std::uint32_t rows, const std::uint16_t* input, std::uint32_t input_stride, const void* weights,
    std::uint32_t width, std::uint32_t outputs, float* output, auto stream) {
    launch_wave8_rows<Kind, kWave8WideTile>(input, input_stride, weights, width, outputs, output, rows / kWave8WideTile, stream);
}

// Select the wave8 rows form for a key/value pair and a strided input. Scalar uses the per-row projection.
ple_projection::Rows wave8_rows_admit(std::uint32_t key, std::uint32_t value, const void* key_weights, const void* value_weights,
    std::uint32_t width, const void* input, std::uint64_t stride, bool bf16_rows) {
    const auto aligned = (reinterpret_cast<std::uintptr_t>(key_weights) | reinterpret_cast<std::uintptr_t>(value_weights) |
                          reinterpret_cast<std::uintptr_t>(input) | stride) % 16U == 0U;
    return ple_projection::rows(key, value, width, aligned, stride / 2U <= UINT32_MAX, bf16_rows);
}

__device__ __forceinline__ void grouped_norm_lane(
    const float* input, const void* norm_weight, SmallWeightKind norm_kind,
    float* output, std::uint32_t hidden_size, float epsilon, std::uint32_t lane,
    std::uint64_t base, float* reduction, float& inverse_rms) {
    float square = 0.0F;
    for (std::uint32_t feature = lane;
         feature < hidden_size;
         feature += kThreads) {
        const float value =
            input[base + feature];
        square = value_norm_math::square_add(square, value);
    }
    reduction[lane] = square;
    __syncthreads();

    for (std::uint32_t stride =
             kThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (lane < stride) {
            reduction[lane] +=
                reduction[
                    lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        inverse_rms =
            rsqrtf(
                reduction[0] /
                    static_cast<float>(
                        hidden_size) +
                epsilon);
    }
    __syncthreads();

    for (std::uint32_t feature = lane;
         feature < hidden_size;
         feature += kThreads) {
        const auto index =
            base + feature;
        output[index] = value_norm_math::scale(
            input[index], inverse_rms, load_small(norm_weight, norm_kind, index));
    }
}

struct PleValueNorm {
    const float* value;
    float* gated;
    const void* norm;
    SmallWeightKind norm_kind;
    float* normalized;
};

template <typename StreamT = std::uint16_t, bool FuseValueNorm = false>
__global__ void normalize_key_and_gate_kernel(
    float* key,
    const StreamT* query,
    const void* key_norm,
    SmallWeightKind key_norm_kind,
    const void* query_norm,
    SmallWeightKind query_norm_kind,
    float* gates,
    std::uint32_t hidden_size,
    std::uint32_t hc_count,
    float epsilon, PleValueNorm value_norm) {
    const auto stream =
        static_cast<std::uint32_t>(
            blockIdx.x);
    const auto lane =
        static_cast<std::uint32_t>(
            threadIdx.x);
    if (stream >= hc_count) {
        return;
    }

    __shared__ float key_reduce[kThreads];
    __shared__ float query_reduce[kThreads];
    __shared__ float inverse_key;
    __shared__ float inverse_query;

    float key_square = 0.0F;
    float query_square = 0.0F;
    const auto base =
        static_cast<std::uint64_t>(
            stream) *
        hidden_size;

    for (std::uint32_t feature = lane;
         feature < hidden_size;
         feature += kThreads) {
        const float k =
            key[base + feature];
        const float q =
            ple_stream_load(
                &query[base + feature]);
        key_square += k * k;
        query_square += q * q;
    }

    key_reduce[lane] =
        key_square;
    query_reduce[lane] =
        query_square;
    __syncthreads();

    for (std::uint32_t stride =
             kThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (lane < stride) {
            key_reduce[lane] +=
                key_reduce[
                    lane + stride];
            query_reduce[lane] +=
                query_reduce[
                    lane + stride];
        }
        __syncthreads();
    }

    if (lane == 0) {
        inverse_key =
            rsqrtf(
                key_reduce[0] /
                    static_cast<float>(
                        hidden_size) +
                epsilon);
        inverse_query =
            rsqrtf(
                query_reduce[0] /
                    static_cast<float>(
                        hidden_size) +
                epsilon);
    }
    __syncthreads();

    float dot = 0.0F;
    for (std::uint32_t feature = lane;
         feature < hidden_size;
         feature += kThreads) {
        const auto index =
            base + feature;
        const float normalized_key =
            key[index] *
            inverse_key *
            load_small(
                 key_norm,
                 key_norm_kind,
                 index);
        key[index] =
            normalized_key;

        const float normalized_query =
            ple_stream_load(
                &query[index]) *
            inverse_query *
            load_small(
                 query_norm,
                 query_norm_kind,
                 index);
        dot +=
            normalized_key *
            normalized_query;
    }

    key_reduce[lane] = dot;
    __syncthreads();
    for (std::uint32_t stride =
             kThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (lane < stride) {
            key_reduce[lane] +=
                key_reduce[
                    lane + stride];
        }
        __syncthreads();
    }

    if (lane == 0) {
        const float score =
            key_reduce[0] /
            sqrtf(
                static_cast<float>(
                    hidden_size));
        const float magnitude =
            sqrtf(
                fmaxf(
                    fabsf(score),
                    1e-6F));
        const float signed_root =
            score > 0.0F
                ? magnitude
                : score < 0.0F
                    ? -magnitude
                    : 0.0F;
        gates[stream] =
            1.0F /
            (1.0F +
             expf(-signed_root));
    }

    if constexpr (FuseValueNorm) {
        __syncthreads();
        const float gate = gates[stream];
        for (std::uint32_t feature = lane; feature < hidden_size; feature += kThreads) {
            value_norm.gated[base + feature] = value_norm_math::gated_product(value_norm.value[feature], gate);
        }
        // Each lane reads its own gated values, with the original FP32 rounding
        // before the norm's sum of squares. Reuse the gate's LDS reduction.
        grouped_norm_lane(value_norm.gated, value_norm.norm, value_norm.norm_kind,
            value_norm.normalized, hidden_size, epsilon, lane, base, key_reduce, inverse_key);
    }
}

__global__ void gated_value_kernel(
    const float* value,
    const float* gates,
    float* gated,
    std::uint32_t hidden_size,
    std::uint32_t hc_count) {
    const auto index =
        static_cast<std::uint64_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;
    const auto total =
        static_cast<std::uint64_t>(
            hidden_size) *
        hc_count;
    if (index >= total) {
        return;
    }
    const auto stream =
        static_cast<std::uint32_t>(
            index /
            hidden_size);
    const auto feature =
        static_cast<std::uint32_t>(
            index %
            hidden_size);
    gated[index] =
        value[feature] *
        gates[stream];
}

__global__ void grouped_norm_kernel(
    const float* input,
    const void* norm_weight,
    SmallWeightKind norm_kind,
    float* output,
    std::uint32_t hidden_size,
    std::uint32_t hc_count,
    float epsilon) {
    const auto stream =
        static_cast<std::uint32_t>(
            blockIdx.x);
    const auto lane =
        static_cast<std::uint32_t>(
            threadIdx.x);
    if (stream >= hc_count) {
        return;
    }

    __shared__ float reduction[kThreads];
    __shared__ float inverse_rms;
    grouped_norm_lane(input, norm_weight, norm_kind, output, hidden_size, epsilon,
        lane, static_cast<std::uint64_t>(stream) * hidden_size, reduction, inverse_rms);
}

template <typename StreamT = std::uint16_t>
__global__ void conv_residual_kernel(
    const StreamT* hidden,
    const float* gated,
    const float* normalized,
    std::uint16_t* conv_state,
    const void* conv_weight,
    SmallWeightKind conv_kind,
    StreamT* output,
    std::uint32_t channels,
    std::uint32_t history,
    std::uint32_t kernel_size,
    std::uint32_t dilation, std::uint32_t* graph_status = nullptr) {
    if (graph_status && atomicAdd(graph_status, 0U) != 0U) return;
    const auto channel =
        static_cast<std::uint32_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;
    if (channel >= channels) {
        return;
    }

    auto* state =
        conv_state +
        static_cast<std::uint64_t>(
            channel) *
        history;

    float conv = 0.0F;
    for (std::uint32_t tap = 0;
         tap < kernel_size;
         ++tap) {
        const auto lag =
            (kernel_size - 1U - tap) *
            dilation;
        const float value =
            lag == 0
                ? normalized[channel]
                : bf16_to_float(
                      state[
                          history -
                          lag]);
        conv +=
            value *
            load_small(
                conv_weight,
                conv_kind,
                static_cast<std::uint64_t>(
                    channel) *
                    kernel_size +
                tap);
    }

    for (std::uint32_t index = 0;
         index + 1U < history;
         ++index) {
        state[index] =
            state[index + 1U];
    }
    state[history - 1U] =
        float_to_bf16(
            normalized[channel]);

    const float silu =
        conv /
        (1.0F +
         expf(-conv));
    ple_stream_store(
        &output[channel],
        ple_stream_load(
            &hidden[channel]) +
            gated[channel] +
            silu);
}

// Rows form of the per-row PLE tail for the T rows of a prefill block (blockIdx.y is the row).
// Each row keeps the per-row kernels' arithmetic: the same per-lane strided sums, LDS trees,
// gate, gated product, norm and convolution tap order. The convolution state of every row is
// the bf16 of the previous rows' normalized values, so a row's taps read either the old state
// (lag beyond the block's start) or the bf16 of an earlier row's normalized value; the state
// after the block is written either by a separate kernel or by the last row
// of the convolution using a snapshot of the old state.
// Gate (normalize_key_and_gate_kernel) and grouped norm of the gated value (gated_value_kernel,
// grouped_norm_kernel) of one row's stream; the normalized values overwrite the row's key, which
// the per-row path does not read after the gate.
template <bool Snapshot>
__global__ void ple_rows_gate_norm_kernel(
    float* key, std::uint32_t key_stride,
    const float* value, std::uint32_t value_stride,
    const std::uint16_t* query, std::uint32_t query_stride,
    const void* key_norm, SmallWeightKind key_norm_kind,
    const void* query_norm, SmallWeightKind query_norm_kind,
    const void* conv_norm, SmallWeightKind conv_norm_kind,
    float* gates, std::uint32_t hidden_size, std::uint32_t hc_count, float epsilon,
    const std::uint16_t* conv_state, std::uint16_t* snapshot, std::uint32_t history) {
    const auto stream = static_cast<std::uint32_t>(blockIdx.x);
    const auto row = static_cast<std::uint32_t>(blockIdx.y);
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    if (stream >= hc_count) return;
    key += static_cast<std::uint64_t>(row) * key_stride;
    value += static_cast<std::uint64_t>(row) * value_stride;
    query += static_cast<std::uint64_t>(row) * query_stride;

    __shared__ float key_reduce[kThreads];
    __shared__ float query_reduce[kThreads];
    __shared__ float inverse_key;
    __shared__ float inverse_query;
    __shared__ float gate;
    __shared__ float inverse_rms;

    float key_square = 0.0F;
    float query_square = 0.0F;
    const auto base = static_cast<std::uint64_t>(stream) * hidden_size;
    if constexpr (Snapshot) {
        if (row == 0U) {
            const auto first = base * history;
            const auto count = static_cast<std::uint64_t>(hidden_size) * history;
            for (std::uint64_t i = lane; i < count; i += kThreads) snapshot[first + i] = conv_state[first + i];
        }
    }
    for (std::uint32_t feature = lane; feature < hidden_size; feature += kThreads) {
        const float k = key[base + feature];
        const float q = bf16_to_float(query[base + feature]);
        key_square += k * k;
        query_square += q * q;
    }
    // Halving trees of key_reduce/query_reduce, levels 16..1 in wave 0 registers (core/ordered_reduce.hpp: same pairing
    // and bits, 3 barriers per tree instead of 9). The barrier after each lane-0 block is the reuse barrier.
    namespace tree = ::strix::core::ordered_reduce;
    float* const square_reduce[2] = {key_reduce, query_reduce};
    float squares[2] = {key_square, query_square};
    tree::tree_to_lane0<kThreads, 2U>(square_reduce, squares, lane);
    if (lane == 0) {
        inverse_key = rsqrtf(squares[0] / static_cast<float>(hidden_size) + epsilon);
        inverse_query = rsqrtf(squares[1] / static_cast<float>(hidden_size) + epsilon);
    }
    __syncthreads();

    float dot = 0.0F;
    for (std::uint32_t feature = lane; feature < hidden_size; feature += kThreads) {
        const auto index = base + feature;
        const float normalized_key = key[index] * inverse_key * load_small(key_norm, key_norm_kind, index);
        const float normalized_query =
            bf16_to_float(query[index]) * inverse_query * load_small(query_norm, query_norm_kind, index);
        dot += normalized_key * normalized_query;
    }
    dot = tree::tree_to_lane0<kThreads>(key_reduce, dot, lane);
    if (lane == 0) {
        const float score = dot / sqrtf(static_cast<float>(hidden_size));
        const float magnitude = sqrtf(fmaxf(fabsf(score), 1e-6F));
        const float signed_root = score > 0.0F ? magnitude : score < 0.0F ? -magnitude : 0.0F;
        gate = 1.0F / (1.0F + expf(-signed_root));
        gates[static_cast<std::uint64_t>(row) * hc_count + stream] = gate;
    }
    __syncthreads();

    const float g = gate;
    float square = 0.0F;
    for (std::uint32_t feature = lane; feature < hidden_size; feature += kThreads) {
        const float gated = value_norm_math::gated_product(value[feature], g);
        square += gated * gated;
    }
    square = tree::tree_to_lane0<kThreads>(key_reduce, square, lane);
    if (lane == 0) inverse_rms = rsqrtf(square / static_cast<float>(hidden_size) + epsilon);
    __syncthreads();
    for (std::uint32_t feature = lane; feature < hidden_size; feature += kThreads) {
        const auto index = base + feature;
        const float gated = value_norm_math::gated_product(value[feature], g);
        key[index] = gated * inverse_rms * load_small(conv_norm, conv_norm_kind, index);
    }
}

// The convolution state after `rows` rows is the last `history` entries of old state ++ bf16(rows).
__device__ __forceinline__ void ple_rows_write_history(const float* normalized, std::uint32_t stride,
    const std::uint16_t* old, std::uint16_t* next, std::uint32_t channel, std::uint32_t history, std::uint32_t rows) {
    for (std::uint32_t index = 0; index < history; ++index) {
        const auto source = rows + index;  // ascending also permits old == next
        next[index] = source < history ? old[source]
            : float_to_bf16(normalized[static_cast<std::uint64_t>(source - history) * stride + channel]);
    }
}

template <bool CommitHistory>
__global__ void ple_rows_conv_residual_kernel(
    const std::uint16_t* hidden, std::uint32_t hidden_stride,
    const float* value, std::uint32_t value_stride,
    const float* gates,
    const float* normalized, std::uint32_t normalized_stride,
    const std::uint16_t* conv_state, const void* conv_weight, SmallWeightKind conv_kind,
    std::uint16_t* output, std::uint32_t output_stride,
    std::uint32_t hidden_size, std::uint32_t hc_count, std::uint32_t history, std::uint32_t kernel_size,
    std::uint32_t dilation, std::uint32_t* graph_status, std::uint16_t* next_state) {
    if (graph_status && atomicAdd(graph_status, 0U) != 0U) return;
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = static_cast<std::uint32_t>(blockIdx.y);
    if (channel >= hidden_size * hc_count) return;
    const auto* state = conv_state + static_cast<std::uint64_t>(channel) * history;

    float conv = 0.0F;
    for (std::uint32_t tap = 0; tap < kernel_size; ++tap) {
        const auto lag = (kernel_size - 1U - tap) * dilation;
        float value_at;
        if (lag == 0) value_at = normalized[static_cast<std::uint64_t>(row) * normalized_stride + channel];
        else if (row >= lag)
            value_at = bf16_to_float(float_to_bf16(
                normalized[static_cast<std::uint64_t>(row - lag) * normalized_stride + channel]));
        else value_at = bf16_to_float(state[history + row - lag]);
        conv += value_at *
            load_small(conv_weight, conv_kind, static_cast<std::uint64_t>(channel) * kernel_size + tap);
    }
    const auto stream = channel / hidden_size, feature = channel % hidden_size;
    const float gated = value_norm_math::gated_product(value[static_cast<std::uint64_t>(row) * value_stride + feature],
        gates[static_cast<std::uint64_t>(row) * hc_count + stream]);
    const float silu = conv / (1.0F + expf(-conv));
    output[static_cast<std::uint64_t>(row) * output_stride + channel] =
        float_to_bf16(bf16_to_float(hidden[static_cast<std::uint64_t>(row) * hidden_stride + channel]) + gated + silu);
    if constexpr (CommitHistory) {
        if (row + 1U == gridDim.y)
            ple_rows_write_history(normalized, normalized_stride, state, next_state + static_cast<std::uint64_t>(channel) * history,
                channel, history, gridDim.y);
    }
}

// The convolution state after `rows` rows: the last `history` entries of old state ++ bf16(rows).
__global__ void ple_rows_conv_state_kernel(
    const float* normalized, std::uint32_t normalized_stride, std::uint16_t* conv_state,
    std::uint32_t channels, std::uint32_t history, std::uint32_t rows, std::uint32_t* graph_status) {
    if (graph_status && atomicAdd(graph_status, 0U) != 0U) return;
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    auto* state = conv_state + static_cast<std::uint64_t>(channel) * history;
    ple_rows_write_history(normalized, normalized_stride, state, state, channel, history, rows);
}

// Arguments of the rows-form PLE tail (prefill rows and the test fixture).
struct PleTailRows {
    float* keys; std::uint32_t key_stride;
    const float* values; std::uint32_t value_stride;
    const std::uint16_t* input; std::uint32_t input_stride;
    std::uint16_t* output; std::uint32_t output_stride;
    std::uint16_t* conv_state;
    const void *norm_key, *norm_query, *norm_conv, *conv;
    SmallWeightKind norm_key_kind, norm_query_kind, norm_conv_kind, conv_kind;
    float* gates;
    std::uint32_t rows, hidden_size, hc_count, kernel_size, ngram_size;
    float epsilon;
};
bool ple_fused_decode_tail() {
    static const bool enabled = strix::envcfg::flag("STRIX_DECODE_PLE_FUSED", true);
    return enabled;
}

void enqueue_ple_tail_one(const PleTailRows& t, float* gated, float* normalized,
    bool fuse_value_norm, std::uint32_t* graph_status, hipStream_t stream) {
    const auto channels = t.hidden_size * t.hc_count;
    const auto blocks = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(channels) + kThreads - 1U) / kThreads);
    const auto history = (t.kernel_size - 1U) * t.ngram_size;
    if (fuse_value_norm) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(normalize_key_and_gate_kernel<std::uint16_t, true>),
            dim3(t.hc_count), dim3(kThreads), 0, stream, t.keys, t.input, t.norm_key, t.norm_key_kind,
            t.norm_query, t.norm_query_kind, t.gates, t.hidden_size, t.hc_count, t.epsilon,
            (PleValueNorm{t.values, gated, t.norm_conv, t.norm_conv_kind, normalized}));
        check_hip(hipGetLastError(), "HIP PLE gate and value norm launch");
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(normalize_key_and_gate_kernel<std::uint16_t, false>),
            dim3(t.hc_count), dim3(kThreads), 0, stream, t.keys, t.input, t.norm_key, t.norm_key_kind,
            t.norm_query, t.norm_query_kind, t.gates, t.hidden_size, t.hc_count, t.epsilon, PleValueNorm{});
        check_hip(hipGetLastError(), "HIP PLE key/query gate launch");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_value_kernel, dim3(blocks), dim3(kThreads), 0, stream,
            t.values, t.gates, gated, t.hidden_size, t.hc_count);
        check_hip(hipGetLastError(), "HIP PLE gated value launch");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, grouped_norm_kernel, dim3(t.hc_count), dim3(kThreads), 0, stream,
            gated, t.norm_conv, t.norm_conv_kind, normalized, t.hidden_size, t.hc_count, t.epsilon);
        check_hip(hipGetLastError(), "HIP PLE conv norm launch");
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(conv_residual_kernel<std::uint16_t>), dim3(blocks), dim3(kThreads), 0, stream,
        t.input, gated, normalized, t.conv_state, t.conv, t.conv_kind, t.output, channels, history,
        t.kernel_size, t.ngram_size, graph_status);
    check_hip(hipGetLastError(), "HIP PLE convolution launch");
}

void enqueue_ple_tail_rows(const PleTailRows& t, std::uint32_t* graph_status, hipStream_t stream,
    std::uint16_t* history_snapshot = nullptr) {
    // An empty row span has no output and must leave the convolution history alone.
    if (t.rows == 0U) return;
    const auto channels = t.hidden_size * t.hc_count;
    const auto history = (t.kernel_size - 1U) * t.ngram_size;
    const auto blocks = (channels + kThreads - 1U) / kThreads;
    const auto launch = [&]<bool CommitHistory>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(ple_rows_gate_norm_kernel<CommitHistory>),
            dim3(t.hc_count, t.rows), dim3(kThreads), 0, stream, t.keys, t.key_stride, t.values, t.value_stride,
            t.input, t.input_stride, t.norm_key, t.norm_key_kind, t.norm_query, t.norm_query_kind, t.norm_conv,
            t.norm_conv_kind, t.gates, t.hidden_size, t.hc_count, t.epsilon, t.conv_state, history_snapshot, history);
        check_hip(hipGetLastError(), "HIP PLE rows gate/norm launch");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(ple_rows_conv_residual_kernel<CommitHistory>),
            dim3(blocks, t.rows), dim3(kThreads), 0, stream, t.input, t.input_stride, t.values, t.value_stride,
            t.gates, t.keys, t.key_stride, CommitHistory ? history_snapshot : t.conv_state, t.conv, t.conv_kind,
            t.output, t.output_stride, t.hidden_size, t.hc_count, history, t.kernel_size, t.ngram_size,
            graph_status, t.conv_state);
        check_hip(hipGetLastError(), "HIP PLE rows convolution launch");
    };
    if (history_snapshot) {
        launch.template operator()<true>();
        return;
    }
    launch.template operator()<false>();
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, ple_rows_conv_state_kernel, dim3(blocks), dim3(kThreads), 0, stream,
        t.keys, t.key_stride, t.conv_state, channels, history, t.rows, graph_status);
    check_hip(hipGetLastError(), "HIP PLE rows convolution state launch");
}

template <WeightKind Kind>
void launch_projection(
    const std::uint16_t* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    float* output) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        HIP_KERNEL_NAME(
            core::gemv_tree::rows_kernel<ProjectBf16ToFp32<Kind>>),
        dim3(output_width),
        dim3(kThreads),
        0, hip_execution_stream(),
        input,
        reinterpret_cast<
            const void*>(
                weights.address),
        input_width,
        output_width,
        output);
    check_hip(
        hipGetLastError(),
        "HIP PLE projection launch");
}

void launch_projection_by_kind(
    std::uint32_t type,
    const std::uint16_t* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    float* output) {
    switch (weight_kind(type)) {
    case WeightKind::f32:
        launch_projection<
            WeightKind::f32>(
                input,
                weights,
                input_width,
                output_width,
                output);
        return;
    case WeightKind::f16:
        launch_projection<
            WeightKind::f16>(
                input,
                weights,
                input_width,
                output_width,
                output);
        return;
    case WeightKind::bf16:
        launch_projection<
            WeightKind::bf16>(
                input,
                weights,
                input_width,
                output_width,
                output);
        return;
    case WeightKind::q8_0:
        if (ple_projection::q8_gemv(type, input_width)) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_wave8_q8_bf16_to_fp32_kernel, dim3((output_width + 7U) / 8U), dim3(256), 0,
                hip_execution_stream(), input, reinterpret_cast<const void*>(weights.address), input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP PLE wave8 Q8 projection launch");
            return;
        }
        launch_projection<
            WeightKind::q8_0>(
                input,
                weights,
                input_width,
                output_width,
                output);
        return;
    case WeightKind::iq4_xs:
        launch_projection<
            WeightKind::iq4_xs>(
                input,
                weights,
                input_width,
                output_width,
                output);
        return;
#define STRIX_GGML_KIND_CASE(KIND, type) \
    case WeightKind::KIND: \
        launch_projection< \
            WeightKind::KIND>( \
                input, \
                weights, \
                input_width, \
                output_width, \
                output); \
        return;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE) STRIX_GGML_KIND_CASE(iq4_nl, 20)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
}

bool contains(
    std::string_view text,
    std::string_view needle) {
    return text.find(needle) !=
        std::string_view::npos;
}

TensorPair tensor_pair(
    const ExecutionDispatchContext& context,
    std::uint32_t index) {
    if (context.resources == nullptr ||
        context.resources->
            model_manifest == nullptr) {
        throw std::invalid_argument(
            "HIP PLE requires model manifest");
    }
    if (index >=
        context.resources->
            model_manifest->
            tensors.size()) {
        throw std::out_of_range(
            "PLE tensor index exceeds manifest");
    }
    return TensorPair{
        &context.resources->
            model_manifest->
            tensors[index],
        &resolve_dispatch_tensor(
            context,
            index),
    };
}

PleTensors identify_tensors(
    const ExecutionDispatchContext& context,
    const HipPleLauncherConfig& config) {
    PleTensors result;

    const auto hc_hidden=config.model.hidden_size*config.model.hc_count;
    if(const auto* cached=context.prepared_tensor_views) {
        if(!context.resources) throw std::invalid_argument("prepared PLE roles require retained resources");
        cached->validate_stage_scope(context.resources->distributed_stage,context.step_id);
        cached->validate_source_handles(context.resources->model_manifest,context.resources->model_weights,context.resources->tensor_access);
        const auto& r=cached->ple_roles(context.execution_identity,context.step_id);
        result={tensor_pair(context,r.table),tensor_pair(context,r.key),tensor_pair(context,r.value),tensor_pair(context,r.norm_key),
            tensor_pair(context,r.norm_query),tensor_pair(context,r.norm_conv),tensor_pair(context,r.conv)};
    } else {
    const auto& table_access =
        resolve_dispatch_tensor_access(
            context, 0);
    if (table_access.tensor_indices.size() !=
        1U) {
        throw std::invalid_argument(
            "HIP PLE requires exactly one n-gram table");
    }
    result.table =
        tensor_pair(
            context,
            table_access.tensor_indices[0]);

    const auto& parameter_access =
        resolve_dispatch_tensor_access(
            context, 1);

    std::uint32_t key = 0;
    std::uint32_t value = 0;
    std::uint32_t norm_key = 0;
    std::uint32_t norm_query = 0;
    std::uint32_t norm_conv = 0;
    std::uint32_t conv = 0;

    for (const auto index :
         parameter_access.tensor_indices) {
        const auto pair =
            tensor_pair(
                context,
                index);
        const auto& tensor =
            *pair.manifest;
        if (tensor.role !=
            TensorRole::ple_parameter) {
            continue;
        }

        if (contains(
                tensor.name,
                "ple_norm_key")) {
            result.norm_key = pair;
            ++norm_key;
        } else if (contains(
                       tensor.name,
                       "ple_norm_query")) {
            result.norm_query = pair;
            ++norm_query;
        } else if (contains(
                       tensor.name,
                       "ple_norm_conv")) {
            result.norm_conv = pair;
            ++norm_conv;
        } else if (contains(
                       tensor.name,
                       "ple_conv1d")) {
            result.conv = pair;
            ++conv;
        } else if (contains(
                       tensor.name,
                       "ple_key")) {
            result.key = pair;
            ++key;
        } else if (contains(
                       tensor.name,
                       "ple_value")) {
            result.value = pair;
            ++value;
        }
    }

    if (key != 1 ||
        value != 1 ||
        norm_key != 1 ||
        norm_query != 1 ||
        norm_conv != 1 ||
        conv != 1) {
        throw std::invalid_argument(
            "PLE parameter tensor family is missing or ambiguous");
    }

    }

    if (result.table.manifest->role !=
            TensorRole::ngram_table ||
        result.table.manifest->
            dimensions.size() < 2 ||
        result.table.manifest->
            dimensions[0] !=
            config.model.ple_head_dim()) {
        throw std::invalid_argument(
            "PLE table geometry does not match contract");
    }
    if (result.key.manifest->
            dimensions.size() < 2 ||
        result.key.manifest->
            dimensions[0] !=
            config.model.ple_embed_dim ||
        result.key.manifest->
            dimensions[1] !=
            hc_hidden ||
        result.value.manifest->
            dimensions.size() < 2 ||
        result.value.manifest->
            dimensions[0] !=
            config.model.ple_embed_dim ||
        result.value.manifest->
            dimensions[1] !=
            config.model.hidden_size) {
        throw std::invalid_argument(
            "PLE projection geometry does not match contract");
    }

    return result;
}

void validate_projection(
    const TensorPair& pair,
    std::uint32_t input,
    std::uint64_t output,
    const char* name) {
    if (pair.runtime == nullptr ||
        !runtime_tensor_gpu_visible(pair.runtime->storage) ||
        pair.runtime->address == 0) {
        throw std::invalid_argument(
            std::string(name) +
            " is not GPU-visible");
    }
    const auto required =
        required_weight_bytes(
            weight_kind(
                pair.manifest->ggml_type),
            input,
            output);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " binding is undersized");
    }
}

void validate_small(
    const TensorPair& pair,
    std::uint64_t elements,
    const char* name) {
    if (pair.runtime == nullptr ||
        !runtime_tensor_gpu_visible(pair.runtime->storage) ||
        pair.runtime->address == 0) {
        throw std::invalid_argument(
            std::string(name) +
            " is not GPU-visible");
    }
    const auto required =
        small_weight_bytes(
            small_weight_kind(
                pair.manifest->ggml_type),
            elements);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " binding is undersized");
    }
}

// The hash contract as a kernel argument: the shared layout of strix/ple_device_gather.hpp.
using DevicePleHistoryHash = ple_device::HistoryHash;
// Hot row cache operands of the device gather (strix/ple_device_gather.hpp): tags[slots] and
// rows[slots * width] BF16, the row ids of the gather's heads for the fill, and hit / miss counters.
struct DevicePleHotCache {
    std::uint64_t* tags;
    std::uint16_t* rows;
    std::uint64_t* row_ids;
    std::uint32_t* stats;
    std::uint32_t shift;
};
// Resident table format of the device gather (a trait of each kernel below; admission in
// ple_resident_row_bytes). Q5_1 decodes with weight::ggml_exact::q5_1_value and Q8_0 with the device
// Q8_0 element decoder (hip_ggml::q8_0_value). The host lookup decodes rows through ggml_dequant
// (llama.cpp's expressions kept verbatim), a separate decoder: the two routes are bit-equal by test
// (ple_device_gather_tests, graph_ple_tests, --device-ple-gather), not by shared code. Both end in
// the BF16 RNE epilogue of the host lookup; a non-finite block scale or
// minimum is refused through the graph status (the host lookup throws for it), so both routes give
// the same gathered bits or no output.
inline constexpr std::uint32_t kGraphPleTableScaleStatus = 64U;
// The incumbent captured gather (no cache). Its body stays in the kernel itself: the BF16 and Q8_0
// instantiations are then the machine code of the kernel before Q5_1 was admitted (compared per kernel in
// the generated gfx1151 assembly; forwarding to a force-inlined body changed their register allocation).
// Q5_1 is one more arm of the table trait. Keep the hash walk in step with device_ple_cached_hash_gather.
template <std::uint32_t TableType>
__global__ void graph_ple_gather_kernel(DevicePleHistoryHash h, const void* table,
    const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous,
    std::uint16_t* gathered, std::uint32_t vocabulary, std::uint64_t context,
    std::uint32_t* status) {
    if (atomicAdd(status, 0U)) return;
    if (*token >= vocabulary || *position >= context) { atomicOr(status, 16U); return; }
    std::uint64_t values[8]; values[0] = *token;
    bool cut = false;
    for (std::uint32_t shift = 1; shift < h.ngram; ++shift) {
        const auto value = *position == 0 ? h.eos : previous[h.ngram - 1U - shift];
        if (value >= vocabulary) { atomicOr(status, 16U); return; }
        cut = cut || value == h.eos; values[shift] = cut ? h.eos : value;
    }
    const auto element = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (element >= h.heads * h.width) return;
    const auto head = element / h.width;
    const auto ngram = head / h.heads_per_ngram + 2U;
    auto mixed = values[0] * h.multipliers[0];
    for (std::uint32_t shift = 1; shift < ngram; ++shift) mixed ^= values[shift] * h.multipliers[shift];
    const auto row = mixed % h.vocabularies[head] + h.offsets[head];
    const auto feature = element % h.width;
    if constexpr (TableType == 30U) {
        gathered[element] = static_cast<const std::uint16_t*>(table)[row * h.width + feature];
    } else if constexpr (TableType == 20U) {
        const auto* blocks = static_cast<const hip_ggml::IQ4NLBlock*>(table);
        const auto scale = __half_as_ushort(blocks[row * (h.width / 32U) + feature / 32U].d);
        if ((scale & 0x7c00U) == 0x7c00U) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(hip_ggml::iq4_nl_value(table, h.width, row, feature));
    } else if constexpr (TableType == 7U) {
        const auto* block = static_cast<const std::uint8_t*>(table) + (row * (h.width / 32U) + feature / 32U) * 24U;
        if (!weight::ggml_exact::q5_1_finite(block)) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(weight::ggml_exact::q5_1_value(block, feature % 32U));
    } else {
        static_assert(TableType == 8U, "unsupported resident PLE gather format");
        const auto* blocks = static_cast<const hip_ggml::Q8Block*>(table);
        const auto scale = __half_as_ushort(blocks[row * (h.width / 32U) + feature / 32U].scale);
        if ((scale & 0x7c00U) == 0x7c00U) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(hip_ggml::q8_0_value(table, h.width, row, feature));
    }
}
// Body of the device PLE hash + gather through the hot row cache (HotCache = true is its only
// instantiation): the hash walk and table trait of the kernel above plus a read-only probe (the fill is
// device_ple_cache_fill_kernel, after this kernel on the same stream). A hit reads the BF16 row a previous
// gather stored for the same table row, the bits the decode below would produce. The probe leaves each
// head's fill word (row id and hit bit) for the fill.
template <std::uint32_t TableType, bool HotCache>
__device__ __forceinline__ void device_ple_cached_hash_gather(const DevicePleHistoryHash& h, const void* table,
    const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous,
    std::uint16_t* gathered, std::uint32_t vocabulary, std::uint64_t context,
    std::uint32_t* status, const DevicePleHotCache* cache) {
    static_assert(HotCache, "the gather without the cache is graph_ple_gather_kernel");
    if (atomicAdd(status, 0U)) return;
    if (*token >= vocabulary || *position >= context) { atomicOr(status, 16U); return; }
    std::uint64_t values[8]; values[0] = *token;
    bool cut = false;
    for (std::uint32_t shift = 1; shift < h.ngram; ++shift) {
        const auto value = *position == 0 ? h.eos : previous[h.ngram - 1U - shift];
        if (value >= vocabulary) { atomicOr(status, 16U); return; }
        cut = cut || value == h.eos; values[shift] = cut ? h.eos : value;
    }
    const auto element = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (element >= h.heads * h.width) return;
    const auto head = element / h.width;
    const auto ngram = head / h.heads_per_ngram + 2U;
    auto mixed = values[0] * h.multipliers[0];
    for (std::uint32_t shift = 1; shift < ngram; ++shift) mixed ^= values[shift] * h.multipliers[shift];
    const auto row = mixed % h.vocabularies[head] + h.offsets[head];
    const auto feature = element % h.width;
    if constexpr (HotCache) {
        const auto slot = ple_device::hot_cache_slot(row, cache->shift);
        const bool hit = cache->tags[slot] == ple_device::hot_cache_tag(row);
        if (feature == 0U) {
            cache->row_ids[head] = ple_device::hot_cache_fill_word(row, hit);
            atomicAdd(cache->stats + (hit ? 0 : 1), 1U);
        }
        if (hit) { gathered[element] = cache->rows[slot * h.width + feature]; return; }
    }
    if constexpr (TableType == 30U) {
        gathered[element] = static_cast<const std::uint16_t*>(table)[row * h.width + feature];
    } else if constexpr (TableType == 20U) {
        const auto* blocks = static_cast<const hip_ggml::IQ4NLBlock*>(table);
        const auto scale = __half_as_ushort(blocks[row * (h.width / 32U) + feature / 32U].d);
        if ((scale & 0x7c00U) == 0x7c00U) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(hip_ggml::iq4_nl_value(table, h.width, row, feature));
    } else if constexpr (TableType == 7U) {
        const auto* block = static_cast<const std::uint8_t*>(table) + (row * (h.width / 32U) + feature / 32U) * 24U;
        if (!weight::ggml_exact::q5_1_finite(block)) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(weight::ggml_exact::q5_1_value(block, feature % 32U));
    } else {
        static_assert(TableType == 8U, "unsupported resident PLE gather format");
        const auto* blocks = static_cast<const hip_ggml::Q8Block*>(table);
        const auto scale = __half_as_ushort(blocks[row * (h.width / 32U) + feature / 32U].scale);
        if ((scale & 0x7c00U) == 0x7c00U) { atomicOr(status, kGraphPleTableScaleStatus); return; }
        gathered[element] = float_to_bf16(hip_ggml::q8_0_value(table, h.width, row, feature));
    }
}
#include "core/lowprec_hip/device_ple_cache_kernels.inc"
__global__ void graph_ple_history_kernel(const std::uint32_t* token, const std::uint64_t* position,
    const std::uint32_t* previous, std::uint32_t* next, std::uint32_t count,
    std::uint32_t eos, std::uint32_t* status) {
    if (threadIdx.x || atomicAdd(status, 0U)) return;
    for (std::uint32_t i = 0; i + 1U < count; ++i) next[i] = *position == 0 ? eos : previous[i + 1U];
    next[count - 1U] = *token;
}

struct PreparedPleLaunch {
    const HipPleLauncherConfig* config;
    ExecutionBufferAddress input, output, temporary;
    PleWorkspaceLayout workspace_layout;
    std::uint64_t expanded;
    PleTensors tensors;
    SessionStateAddress ngram_state, conv_state;
    PleHistoryHashContract hash_contract;
};
PreparedPleLaunch prepare_ple_launch(const ExecutionDispatchContext& context, void* user_data) {
    if (context.op !=
        SerialOp::ple) {
        throw std::invalid_argument(
            "HIP PLE launcher attached to wrong operator");
    }
    if (context.reads.size() != 1 ||
        context.writes.size() != 1 ||
        context.temporaries.size() != 1) {
        throw std::invalid_argument(
            "HIP PLE expects one hyper read/write and one workspace");
    }
    if (context.logical_rows != 1 ||
        context.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP PLE v1 supports only C1 one-row execution");
    }
    if (user_data == nullptr ||
        context.resources == nullptr ||
        ((!current_hip_launch_context() || !current_hip_launch_context()->graph_capture) &&
        context.resources->ple_embedding_lookup == nullptr)) {
        throw std::invalid_argument(
            "HIP PLE requires config and lookup backend");
    }

    const auto& config =
        *static_cast<
            HipPleLauncherConfig*>(
                user_data);
    validate_config(config);

    const auto input =
        resolve_dispatch_read(
            context, 0);
    const auto output =
        resolve_dispatch_write(
            context, 0);
    const auto temporary =
        resolve_dispatch_temporary(
            context, 0);
    const auto workspace_layout =
        build_ple_workspace_layout(
            config.model);

    const auto expanded =
        config.model.hidden_size *
        config.model.hc_count;
    const auto expanded_bytes =
        expanded *
        config.model.bytes_bf16;
    // HC stream buffers (input read, output write) are sized in stream bytes.
    const auto stream_bytes =
        ple_fp32_streams(config) ? expanded * sizeof(float) : expanded_bytes;

    if (input.bytes <
            stream_bytes ||
        output.bytes <
            stream_bytes ||
        temporary.bytes <
            workspace_layout.total_bytes) {
        throw std::invalid_argument(
            "HIP PLE buffers are undersized");
    }

    const auto tensors =
        identify_tensors(
            context,
            config);

    validate_projection(
        tensors.key,
        static_cast<std::uint32_t>(
            config.model.ple_embed_dim),
        expanded,
        "PLE key projection");
    validate_projection(
        tensors.value,
        static_cast<std::uint32_t>(
            config.model.ple_embed_dim),
        config.model.hidden_size,
        "PLE value projection");

    validate_small(
        tensors.norm_key,
        expanded,
        "PLE key norm");
    validate_small(
        tensors.norm_query,
        expanded,
        "PLE query norm");
    validate_small(
        tensors.norm_conv,
        expanded,
        "PLE conv norm");
    validate_small(
        tensors.conv,
        config.model.ple_conv_kernel_size *
            expanded,
        "PLE convolution");

    const auto ngram_state =
        resolve_dispatch_state(
            context,
            SessionStateComponent::ngram_history);
    const auto conv_state =
        resolve_dispatch_state(
            context,
            SessionStateComponent::ple_convolution);

    if (ngram_state.storage !=
            SessionStateStorage::host ||
        ngram_state.address == 0 ||
        ngram_state.bytes <
            (config.model.ngram_size - 1ULL) *
                sizeof(std::uint32_t) ||
        conv_state.storage !=
            SessionStateStorage::device ||
        conv_state.address == 0 ||
        conv_state.bytes <
            static_cast<std::uint64_t>(
                expanded) *
                (config.model.ple_conv_kernel_size - 1ULL) *
                config.model.ngram_size *
                config.model.bytes_bf16) {
        throw std::invalid_argument(
            "HIP PLE persistent state binding is invalid");
    }

    const auto hash_contract =
        build_ple_history_hash_contract(
            config.model);

    return {&config, input, output, temporary, workspace_layout, expanded, tensors,
        ngram_state, conv_state, hash_contract};
}
void preflight_ple(const ExecutionDispatchContext& context, void* user_data) {
    const auto prepared = prepare_ple_launch(context, user_data);
    if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
        throw std::invalid_argument("known window PLE preflight is eager only");
    // P0 uses the existing synchronous lookup/upload boundary. Never start or
    // finish the single pending backend lookup during metadata admission.
    if (prepared.config->upload_pool || prepared.config->enable_owned_event_upload)
        throw std::invalid_argument("known window PLE requires synchronous upload without an event pool");
    if (!dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(context.resources->ple_embedding_lookup))
        throw std::invalid_argument("known window PLE currently admits the synchronous file-mapped backend only");
    const auto& table = *prepared.tensors.table.manifest;
    const auto& binding = *prepared.tensors.table.runtime;
    if (table.dimensions.size() != 2 || !table.dimensions[0] ||
        table.dimensions[1] < prepared.hash_contract.minimum_table_rows ||
        table.dimensions[0] > std::numeric_limits<std::uint64_t>::max() / 2U ||
        table.dimensions[0] * 2U != prepared.hash_contract.row_bytes ||
        binding.storage != RuntimeTensorStorage::file_mapped || !binding.address ||
        binding.bytes > std::numeric_limits<std::uintptr_t>::max() - binding.address)
        throw std::invalid_argument("known window PLE table metadata or mapping is incompatible");
    const auto stored_row_bytes = ple_stored_row_bytes(table.ggml_type, table.dimensions[0]);
    if (!stored_row_bytes || table.dimensions[1] > std::numeric_limits<std::uint64_t>::max() / stored_row_bytes ||
        table.byte_size < table.dimensions[1] * stored_row_bytes || binding.bytes < table.byte_size)
        throw std::invalid_argument("known window PLE declared table rows exceed the retained mapping");
    if (context.resources->ple_history_hash_contract) {
        const auto& a = *context.resources->ple_history_hash_contract;
        const auto& b = prepared.hash_contract;
        if (a.ngram_size != b.ngram_size || a.heads_per_ngram != b.heads_per_ngram ||
            a.head_count != b.head_count || a.head_dim != b.head_dim || a.eos_token_id != b.eos_token_id ||
            a.row_bytes != b.row_bytes || a.multipliers != b.multipliers || a.head_offsets != b.head_offsets ||
            a.head_vocab_sizes != b.head_vocab_sizes || a.minimum_table_rows != b.minimum_table_rows)
            throw std::invalid_argument("known window PLE prefetch hash contract differs from the selected launcher");
    }
    const auto bytes = static_cast<std::uint64_t>(prepared.hash_contract.head_count) * prepared.hash_contract.row_bytes;
    if (bytes != prepared.workspace_layout.gathered_bytes || bytes > PleHistoryHashContract::maximum_heads * 512ULL)
        throw std::invalid_argument("PLE gathered upload does not match its exact workspace region");
}

// key/value: the row's key and value projections when a window computed them already for all its rows.
void enqueue_ple_device(const PreparedPleLaunch& prepared, std::uint16_t* gathered, float* key_rows = nullptr,
    float* value_rows = nullptr, bool fuse_value_norm = false) {
    const auto& config = *prepared.config;
    const auto& input = prepared.input;
    const auto& output = prepared.output;
    const auto& temporary = prepared.temporary;
    const auto& workspace_layout = prepared.workspace_layout;
    const auto expanded = prepared.expanded;
    const auto& tensors = prepared.tensors;
    const auto& conv_state = prepared.conv_state;
    auto* workspace =
        reinterpret_cast<std::byte*>(
            temporary.address);
    auto* key =
        reinterpret_cast<float*>(
            workspace +
            workspace_layout.key_offset);
    auto* value =
        reinterpret_cast<float*>(
            workspace +
            workspace_layout.value_offset);
    auto* gated =
        reinterpret_cast<float*>(
            workspace +
            workspace_layout.gated_offset);
    auto* normalized =
        reinterpret_cast<float*>(
            workspace +
            workspace_layout.normalized_offset);
    auto* gates =
        reinterpret_cast<float*>(
            workspace +
            workspace_layout.gate_offset);

    if (key_rows) {
        key = key_rows; value = value_rows;
    } else {
    launch_projection_by_kind(
        tensors.key.manifest->ggml_type,
        gathered,
        *tensors.key.runtime,
        static_cast<std::uint32_t>(
            config.model.ple_embed_dim),
        static_cast<std::uint32_t>(
            expanded),
        key);

    launch_projection_by_kind(
        tensors.value.manifest->ggml_type,
        gathered,
        *tensors.value.runtime,
        static_cast<std::uint32_t>(
            config.model.ple_embed_dim),
        static_cast<std::uint32_t>(
            config.model.hidden_size),
        value);
    }

    const bool fp32_streams = ple_fp32_streams(config);
    if (!fp32_streams) {
        const auto hidden_size = static_cast<std::uint32_t>(config.model.hidden_size);
        const auto channels = static_cast<std::uint32_t>(expanded);
        const PleTailRows tail{key, channels, value, hidden_size,
            reinterpret_cast<const std::uint16_t*>(input.address), channels,
            reinterpret_cast<std::uint16_t*>(output.address), channels,
            reinterpret_cast<std::uint16_t*>(conv_state.address),
            reinterpret_cast<const void*>(tensors.norm_key.runtime->address),
            reinterpret_cast<const void*>(tensors.norm_query.runtime->address),
            reinterpret_cast<const void*>(tensors.norm_conv.runtime->address),
            reinterpret_cast<const void*>(tensors.conv.runtime->address),
            small_weight_kind(tensors.norm_key.manifest->ggml_type),
            small_weight_kind(tensors.norm_query.manifest->ggml_type),
            small_weight_kind(tensors.norm_conv.manifest->ggml_type),
            small_weight_kind(tensors.conv.manifest->ggml_type),
            gates, 1U, hidden_size, static_cast<std::uint32_t>(config.model.hc_count),
            static_cast<std::uint32_t>(config.model.ple_conv_kernel_size),
            static_cast<std::uint32_t>(config.model.ngram_size), config.model.rms_norm_epsilon};
        enqueue_ple_tail_one(tail, gated, normalized, fuse_value_norm, hip_graph_status(), hip_execution_stream());
        return;
    }
    const auto normalize_gate = [&](auto* query) {
        using Stream = std::remove_const_t<std::remove_pointer_t<decltype(query)>>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        HIP_KERNEL_NAME(normalize_key_and_gate_kernel<Stream>),
        dim3(
            static_cast<std::uint32_t>(
                config.model.hc_count)),
        dim3(kThreads),
        0, hip_execution_stream(),
        key,
        query,
        reinterpret_cast<
            const void*>(
                tensors.norm_key.
                    runtime->address),
        small_weight_kind(
            tensors.norm_key.
                manifest->ggml_type),
        reinterpret_cast<
            const void*>(
                tensors.norm_query.
                    runtime->address),
        small_weight_kind(
            tensors.norm_query.
                manifest->ggml_type),
        gates,
        static_cast<std::uint32_t>(
            config.model.hidden_size),
        static_cast<std::uint32_t>(
            config.model.hc_count),
        config.model.rms_norm_epsilon, PleValueNorm{});
    };
    if (fp32_streams)
        normalize_gate(reinterpret_cast<const float*>(input.address));
    else
        normalize_gate(reinterpret_cast<const std::uint16_t*>(input.address));
    check_hip(
        hipGetLastError(),
        "HIP PLE key/query gate launch");

    const auto value_blocks =
        (expanded +
         kThreads - 1ULL) /
        kThreads;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        gated_value_kernel,
        dim3(
            static_cast<std::uint32_t>(
                value_blocks)),
        dim3(kThreads),
        0, hip_execution_stream(),
        value,
        gates,
        gated,
        static_cast<std::uint32_t>(
            config.model.hidden_size),
        static_cast<std::uint32_t>(
            config.model.hc_count));
    check_hip(
        hipGetLastError(),
        "HIP PLE gated value launch");

    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        grouped_norm_kernel,
        dim3(
            static_cast<std::uint32_t>(
                config.model.hc_count)),
        dim3(kThreads),
        0, hip_execution_stream(),
        gated,
        reinterpret_cast<
            const void*>(
                tensors.norm_conv.
                    runtime->address),
        small_weight_kind(
            tensors.norm_conv.
                manifest->ggml_type),
        normalized,
        static_cast<std::uint32_t>(
            config.model.hidden_size),
        static_cast<std::uint32_t>(
            config.model.hc_count),
        config.model.rms_norm_epsilon);
    check_hip(
        hipGetLastError(),
        "HIP PLE conv norm launch");

    const auto history =
        static_cast<std::uint32_t>(
            (config.model.ple_conv_kernel_size -
             1ULL) *
            config.model.ngram_size);
    const auto conv_blocks =
        (expanded +
         kThreads - 1ULL) /
        kThreads;

    const auto conv_residual = [&](auto* stream_in, auto* stream_out) {
        using Stream = std::remove_const_t<std::remove_pointer_t<decltype(stream_in)>>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        HIP_KERNEL_NAME(conv_residual_kernel<Stream>),
        dim3(
            static_cast<std::uint32_t>(
                conv_blocks)),
        dim3(kThreads),
        0, hip_execution_stream(),
        stream_in,
        gated,
        normalized,
        reinterpret_cast<
            std::uint16_t*>(
                conv_state.address),
        reinterpret_cast<
            const void*>(
                tensors.conv.runtime->
                    address),
        small_weight_kind(
            tensors.conv.manifest->
                ggml_type),
        stream_out,
        static_cast<std::uint32_t>(
            expanded),
        history,
        static_cast<std::uint32_t>(
            config.model.ple_conv_kernel_size),
        static_cast<std::uint32_t>(
            config.model.ngram_size), hip_graph_status());
    };
    if (fp32_streams)
        conv_residual(reinterpret_cast<const float*>(input.address), reinterpret_cast<float*>(output.address));
    else
        conv_residual(reinterpret_cast<const std::uint16_t*>(input.address), reinterpret_cast<std::uint16_t*>(output.address));
    check_hip(
        hipGetLastError(),
        "HIP PLE convolution launch");

}

// Record the device hash + gather of one input row on `stream`: through the hot row cache and its fill
// when `hot` is set, otherwise the incumbent captured gather. One launch site for the launcher's capture
// path, the Layer-0 overlap fork and the no-model fixture.
void enqueue_device_ple_kernels(const DevicePleHistoryHash& h, std::uint32_t table_type, const void* table,
    const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous, std::uint16_t* gathered,
    std::uint32_t vocabulary, std::uint64_t context, std::uint32_t* status, const DevicePleHotCache* hot,
    hipStream_t stream) {
    if (table_type != 30U && table_type != 8U && table_type != 7U && table_type != 20U)
        throw std::invalid_argument("device PLE gather admits BF16, Q8_0, Q5_1 and IQ4_NL tables");
    const dim3 grid((h.heads * h.width + kThreads - 1U) / kThreads), threads(kThreads);
    if (hot) {
        auto* const gather = table_type == 8U ? &device_ple_hash_gather_kernel<8U>
                           : table_type == 7U ? &device_ple_hash_gather_kernel<7U>
                           : table_type == 20U ? &device_ple_hash_gather_kernel<20U>
                                              : &device_ple_hash_gather_kernel<30U>;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather, grid, threads, 0, stream, h, table, token, position, previous,
            gathered, vocabulary, context, status, *hot);
        check_hip(hipGetLastError(), "device PLE hash/gather");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, device_ple_cache_fill_kernel, grid, threads, 0, stream, *hot,
            static_cast<const std::uint16_t*>(gathered), h.heads, h.width, status);
        check_hip(hipGetLastError(), "device PLE hot cache fill");
    } else {
        auto* const gather = table_type == 8U ? &graph_ple_gather_kernel<8U>
                           : table_type == 7U ? &graph_ple_gather_kernel<7U>
                           : table_type == 20U ? &graph_ple_gather_kernel<20U>
                                              : &graph_ple_gather_kernel<30U>;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather, grid, threads, 0, stream, h, table, token, position, previous,
            gathered, vocabulary, context, status);
        check_hip(hipGetLastError(), "device PLE hash/gather");
    }
}
std::atomic<std::uint64_t> next_device_gather_generation{1};
// Fixture only (testing::set_device_ple_fork_delay): a spin ahead of the forked gather on the auxiliary
// stream, so a replay whose main stream does not honour the join edge projects before the gather stored.
std::atomic<std::uint32_t> device_ple_fork_delay_iterations{0};
#include "core/lowprec_hip/device_ple_fork_delay.inc"
}  // namespace
void testing::set_device_ple_fork_delay(std::uint32_t iterations) {
    device_ple_fork_delay_iterations.store(iterations, std::memory_order_relaxed);
}

struct HipPleDeviceGather::Impl {
    PleHistoryHashContract contract;
    ple_device::HotCacheLayout layout;
    hipStream_t aux = nullptr;
    hipEvent_t fork_event = nullptr, join_event = nullptr;
    // One device allocation: staging rows | head row ids | counters | cache tags | cache rows.
    std::byte* block = nullptr;
    std::uint64_t block_bytes = 0, staging_bytes = 0, generation = 0;
    std::uint16_t* staging = nullptr;
    DevicePleHotCache cache{};
    // The table binding the cache content belongs to (zero address: none bound).
    RuntimeTensorBinding table{};
    std::uint32_t table_type = 0;
    bool forked = false;
    const HipLaunchContext* fork_scope = nullptr;
    // The one execution stream this owner records on (first fork or inline gather until release_stream).
    hipStream_t main = nullptr;
    // A failed capture left the auxiliary stream inside it: nothing may be recorded until it is out.
    bool quarantined = false;
    HipPleDeviceGatherStats counters;

    std::uint64_t ids_offset = 0, stats_offset = 0, tags_offset = 0, rows_offset = 0;

    // Host geometry only: the catalog may construct this owner without device work.
    Impl(const ModelContract& model, std::uint64_t hot_cache_bytes) : contract(build_ple_history_hash_contract(model)) {
        if (contract.head_count == 0U || contract.head_count > PleHistoryHashContract::maximum_heads ||
            contract.head_dim == 0U || contract.row_bytes != std::uint64_t{contract.head_dim} * 2U)
            throw std::invalid_argument("device PLE gather requires a valid hash contract");
        // The budget is a ceiling; the table's own row count bounds the slots.
        layout = ple_device::hot_cache_layout(hot_cache_bytes, contract.row_bytes, contract.head_count,
            contract.minimum_table_rows);
        const auto align = [](std::uint64_t bytes) { return (bytes + 255U) & ~std::uint64_t{255U}; };
        staging_bytes = std::uint64_t{contract.head_count} * contract.row_bytes;
        ids_offset = align(staging_bytes);
        stats_offset = ids_offset + align(std::uint64_t{PleHistoryHashContract::maximum_heads} * 8U);
        tags_offset = stats_offset + 256U;
        rows_offset = tags_offset + align(layout.tag_bytes);
        block_bytes = rows_offset + align(layout.total_bytes - layout.tag_bytes);
        counters.cache_slots = layout.slots;
        counters.cache_bytes = layout.total_bytes;
    }
    // Device allocation, auxiliary stream and events, on the first prepare().
    void ensure_device() {
        if (block) return;
        generation = next_device_gather_generation.fetch_add(1U, std::memory_order_relaxed);
        try {
            void* memory = nullptr;
            check_hip(hipMalloc(&memory, static_cast<std::size_t>(block_bytes)), "device PLE gather allocation");
            block = static_cast<std::byte*>(memory);
            // Staging, row ids, counters and tags start at zero; cache rows are read only under a tag.
            check_hip(hipMemset(block, 0, static_cast<std::size_t>(rows_offset)), "device PLE gather reset");
            check_hip(hipStreamCreateWithFlags(&aux, hipStreamNonBlocking), "device PLE auxiliary stream");
            check_hip(hipEventCreateWithFlags(&fork_event, hipEventDisableTiming), "device PLE fork event");
            check_hip(hipEventCreateWithFlags(&join_event, hipEventDisableTiming), "device PLE join event");
        } catch (...) { release(); throw; }
        staging = reinterpret_cast<std::uint16_t*>(block);
        cache.row_ids = reinterpret_cast<std::uint64_t*>(block + ids_offset);
        cache.stats = reinterpret_cast<std::uint32_t*>(block + stats_offset);
        cache.tags = reinterpret_cast<std::uint64_t*>(block + tags_offset);
        cache.rows = reinterpret_cast<std::uint16_t*>(block + rows_offset);
        cache.shift = layout.shift;
    }
    // Drain the auxiliary stream first: its queued work may still wait on or record these events.
    void release() noexcept {
        if (aux) (void)hipStreamSynchronize(aux);
        if (join_event) { (void)hipEventDestroy(join_event); join_event = nullptr; }
        if (fork_event) { (void)hipEventDestroy(fork_event); fork_event = nullptr; }
        if (aux) { (void)hipStreamDestroy(aux); aux = nullptr; }
        if (block) { (void)hipFree(block); block = nullptr; }
    }
    ~Impl() { release(); }

    // True when the auxiliary stream is in no capture (or does not exist yet).
    [[nodiscard]] bool aux_outside_capture() const noexcept {
        if (!aux) return true;
        hipStreamCaptureStatus status{};
        return hipStreamIsCapturing(aux, &status) == hipSuccess && status == hipStreamCaptureStatusNone;
    }
    // Refuse a quarantined owner; the quarantine lifts once the auxiliary stream has left the failed capture.
    void require_usable() {
        if (quarantined && aux_outside_capture()) quarantined = false;
        if (quarantined) throw std::logic_error("device PLE gather auxiliary stream is still inside a failed capture");
    }
    // Staging rows, events, the auxiliary stream and the cache are shared by everything recorded through this
    // owner, and the cache's probe / fill order is a stream order: one execution stream only.
    void bind(hipStream_t stream) {
        if (!stream) throw std::invalid_argument("device PLE gather requires an explicit execution stream");
        if (main && main != stream) throw std::invalid_argument("device PLE gather is bound to another execution stream");
        main = stream;
    }

    struct Table { const ManifestTensor* manifest; const RuntimeTensorBinding* runtime; };
    // The model's one n-gram table and its runtime binding.
    [[nodiscard]] static Table find_table(const ExecutionRuntimeResources& resources) {
        if (!resources.model_manifest || !resources.model_weights)
            throw std::invalid_argument("device PLE gather requires the model manifest and weights");
        Table found{nullptr, nullptr};
        const auto& tensors = resources.model_manifest->tensors;
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            if (tensors[index].role != TensorRole::ngram_table) continue;
            if (found.manifest) throw std::invalid_argument("device PLE gather requires one n-gram table");
            found.manifest = &tensors[index];
            for (const auto& binding : resources.model_weights->tensors)
                if (binding.tensor_index == index) found.runtime = &binding;
        }
        if (!found.manifest || !found.runtime) throw std::invalid_argument("device PLE gather found no bound n-gram table");
        return found;
    }
    [[nodiscard]] bool same_table(const RuntimeTensorBinding& runtime, std::uint32_t type) const noexcept {
        return table.address != 0U && table.address == runtime.address && table.bytes == runtime.bytes &&
            table.allocation_generation == runtime.allocation_generation && table.storage == runtime.storage &&
            table_type == type;
    }
    void admit(const Table& candidate) const {
        const auto& m = *candidate.manifest;
        const auto& r = *candidate.runtime;
        const auto row_bytes = m.dimensions.size() == 2U ? ple_resident_row_bytes(m.ggml_type, m.dimensions[0]) : 0U;
        if (!row_bytes || m.dimensions[0] != contract.head_dim || m.dimensions[1] < contract.minimum_table_rows ||
            contract.minimum_table_rows > std::numeric_limits<std::uint64_t>::max() / row_bytes ||
            (r.storage != RuntimeTensorStorage::resident && r.storage != RuntimeTensorStorage::repacked_cache) ||
            !r.address || !r.allocation_generation || r.bytes < contract.minimum_table_rows * row_bytes)
            throw std::invalid_argument("device PLE gather requires a resident BF16, Q8_0, Q5_1 or IQ4_NL n-gram table");
    }
    // The cache serves the bound table unless its rows already are the gathered bytes (BF16).
    [[nodiscard]] const DevicePleHotCache* hot_cache() const noexcept {
        return layout.slots && ple_device::hot_cache_serves(table_type) ? &cache : nullptr;
    }

    // Record hash + gather (+ cache fill) of the scope's token on `stream`, into `gathered`.
    void enqueue(const HipLaunchContext& graph, std::uint16_t* gathered, hipStream_t stream) const {
        enqueue_device_ple_kernels(ple_device::history_hash(contract), table_type, reinterpret_cast<const void*>(table.address),
            reinterpret_cast<const std::uint32_t*>(graph.arguments.memory.arena_base + graph.arguments.token_offset),
            reinterpret_cast<const std::uint64_t*>(graph.arguments.memory.arena_base + graph.arguments.position_offset),
            reinterpret_cast<const std::uint32_t*>(graph.ngram_input.arena_base), gathered, graph.vocabulary_size,
            graph.context_tokens, reinterpret_cast<std::uint32_t*>(graph.status.arena_base), hot_cache(), stream);
    }
    // The staging rows as a graph view, for the shared binding validation.
    [[nodiscard]] ExecutionBufferAddress staging_view() const {
        ExecutionBufferAddress view;
        view.address = reinterpret_cast<std::uintptr_t>(staging);
        view.bytes = staging_bytes;
        view.allocation_generation = generation;
        view.use.generation = 1;
        return view;
    }
    void validate(const HipLaunchContext& graph, const ExecutionBufferAddress& gathered) const {
        validate_graph_ple_bindings(contract, graph.vocabulary_size, graph.context_tokens, table, graph.arguments,
            graph.status, gathered, graph.ngram_input, graph.ngram_output, table_type,
            graph.ngram_input.arena_base == graph.ngram_output.arena_base);
    }
    // The main stream joins a recorded fork; returns the staged gathered rows.
    [[nodiscard]] std::uint16_t* join(const HipLaunchContext& graph) {
        if (!forked || fork_scope != &graph || graph.stream != main)
            throw std::logic_error("device PLE join has no fork of this capture scope");
        check_hip(hipStreamWaitEvent(graph.stream, join_event, 0), "main joins the device PLE gather");
        forked = false; fork_scope = nullptr;
        ++counters.joins;
        return staging;
    }
};

HipPleDeviceGather::HipPleDeviceGather(const ModelContract& model, std::uint64_t hot_cache_bytes)
    : impl_(std::make_unique<Impl>(model, hot_cache_bytes)) {}
HipPleDeviceGather::~HipPleDeviceGather() = default;
// The launcher's access to the owner's state (the class exposes no Impl accessor).
struct HipPleDeviceGatherAccess {
    [[nodiscard]] static HipPleDeviceGather::Impl& impl(HipPleDeviceGather& owner) noexcept { return *owner.impl_; }
};

void HipPleDeviceGather::prepare(const ExecutionRuntimeResources& resources) {
    auto& p = *impl_;
    if (p.forked || current_hip_launch_context()) throw std::logic_error("device PLE gather binds its table outside a launch scope");
    p.require_usable();
    const auto found = Impl::find_table(resources);
    p.admit(found);
    if (p.same_table(*found.runtime, found.manifest->ggml_type)) return;
    p.ensure_device();
    // Another table (or another generation of it): cached rows no longer describe it.
    if (p.table.address != 0U) {
        check_hip(hipStreamSynchronize(p.aux), "device PLE auxiliary stream idle before rebind");
        if (p.layout.slots)
            check_hip(hipMemset(p.cache.tags, 0, static_cast<std::size_t>(p.layout.tag_bytes)), "device PLE hot cache reset");
        ++p.counters.cache_resets;
    }
    p.table = *found.runtime;
    p.table_type = found.manifest->ggml_type;
}

bool HipPleDeviceGather::prepared_for(const ExecutionRuntimeResources& resources) const {
    const auto found = Impl::find_table(resources);
    return impl_->same_table(*found.runtime, found.manifest->ggml_type);
}

void HipPleDeviceGather::fork(const ExecutionRuntimeResources& resources) {
    auto& p = *impl_;
    const auto* graph = current_hip_launch_context();
    if (!graph || !graph->graph_capture || p.forked)
        throw std::logic_error("device PLE fork requires an idle owner inside a capture scope");
    p.require_usable();
    if (!prepared_for(resources)) throw std::invalid_argument("device PLE fork requires the prepared n-gram table");
    p.validate(*graph, p.staging_view());
    // The fork is a pair of graph edges only if the main stream is capturing and the auxiliary stream is in
    // no capture now and inside the main one after its wait. Checked on both sides: nothing is enqueued on
    // the auxiliary stream unless it joined, so a runtime that keeps it out fails here instead of running
    // the gather once, eagerly, against inputs no replay uploaded.
    hipStreamCaptureStatus main_capture{}, aux_capture{};
    check_hip(hipStreamIsCapturing(graph->stream, &main_capture), "query device PLE main capture");
    check_hip(hipStreamIsCapturing(p.aux, &aux_capture), "query device PLE auxiliary capture");
    if (main_capture != hipStreamCaptureStatusActive || aux_capture != hipStreamCaptureStatusNone)
        throw std::logic_error("device PLE fork requires a capturing main stream and an idle auxiliary stream");
    p.bind(graph->stream);
    try {
        check_hip(hipEventRecord(p.fork_event, graph->stream), "record device PLE fork");
        check_hip(hipStreamWaitEvent(p.aux, p.fork_event, 0), "auxiliary stream waits for the device PLE fork");
        aux_capture = hipStreamCaptureStatusNone;
        check_hip(hipStreamIsCapturing(p.aux, &aux_capture), "query device PLE auxiliary capture after fork");
        if (aux_capture != hipStreamCaptureStatusActive)
            throw std::runtime_error("device PLE fork did not join the graph capture");
        if (const auto delay = device_ple_fork_delay_iterations.load(std::memory_order_relaxed)) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, device_ple_fork_delay_kernel, dim3(1), dim3(1), 0, p.aux, delay);
            check_hip(hipGetLastError(), "device PLE fork delay (fixture)");
        }
        p.enqueue(*graph, p.staging, p.aux);
        check_hip(hipEventRecord(p.join_event, p.aux), "record device PLE gather done");
    } catch (...) {
        // Not forked. If the auxiliary stream is inside the capture it stays quarantined until the capture's
        // owner has ended it and called reset(); if it stayed outside, only an event wait was submitted on it.
        p.forked = false; p.fork_scope = nullptr;
        p.quarantined = !p.aux_outside_capture();
        throw;
    }
    p.forked = true; p.fork_scope = graph;
    ++p.counters.forks;
}

bool HipPleDeviceGather::forked() const noexcept { return impl_->forked; }
bool HipPleDeviceGather::usable() const noexcept { return !impl_->quarantined; }
bool HipPleDeviceGather::reset() noexcept {
    auto& p = *impl_;
    p.forked = false; p.fork_scope = nullptr;
    // An unjoined fork leaves the auxiliary stream inside the capture until that capture has ended. If it is
    // still there (the capture was not ended, or the runtime kept it), the owner refuses prepare() and fork().
    p.quarantined = !p.aux_outside_capture();
    return !p.quarantined;
}
bool HipPleDeviceGather::join_failed_capture(void* stream) noexcept {
    auto& p = *impl_;
    if (!stream || !p.aux) return stream != nullptr;
    hipStreamCaptureStatus aux_capture{};
    if (hipStreamIsCapturing(p.aux, &aux_capture) != hipSuccess) return false;
    if (aux_capture == hipStreamCaptureStatusNone) return true;
    return hipEventRecord(p.join_event, p.aux) == hipSuccess &&
           hipStreamWaitEvent(static_cast<hipStream_t>(stream), p.join_event, 0) == hipSuccess;
}
void HipPleDeviceGather::release_stream(void* stream) noexcept {
    auto& p = *impl_;
    if (!p.main || p.main != static_cast<hipStream_t>(stream)) return;
    // The stream's graphs are gone; let queued auxiliary work finish before another stream binds.
    if (p.aux && p.aux_outside_capture()) (void)hipStreamSynchronize(p.aux);
    p.main = nullptr;
}

HipPleDeviceGatherStats HipPleDeviceGather::stats() const {
    auto result = impl_->counters;
    result.cache_active = impl_->hot_cache() != nullptr;
    if (!impl_->block) return result;
    std::array<std::uint32_t, 2> device{};
    check_hip(hipStreamSynchronize(impl_->aux), "device PLE auxiliary stream idle before counters");
    check_hip(hipMemcpy(device.data(), impl_->cache.stats, sizeof(device), hipMemcpyDeviceToHost), "device PLE counters");
    result.cache_hits = device[0];
    result.cache_misses = device[1];
    return result;
}

namespace {
void launch_ple(const ExecutionDispatchContext& context, void* user_data) {
    const auto prepared = prepare_ple_launch(context, user_data);
    const auto& config = *prepared.config;
    const auto& temporary = prepared.temporary;
    const auto& workspace_layout = prepared.workspace_layout;
    const auto& tensors = prepared.tensors;
    const auto& ngram_state = prepared.ngram_state;
    const auto& hash_contract = prepared.hash_contract;

    alignas(64)
    std::array<
        std::byte,
        PleHistoryHashContract::maximum_heads * 512>
        host_staging{};

    PleHistoryHashResult hash;
    const auto* graph = current_hip_launch_context();
    if (graph && graph->graph_capture) {
        if (!config.enable_resident_graph || config.upload_pool || config.enable_owned_event_upload ||
            !ple_resident_row_bytes(tensors.table.manifest->ggml_type, hash_contract.head_dim))
            throw std::invalid_argument("captured PLE requires opt-in resident BF16, Q8_0, Q5_1 or IQ4_NL table without host upload");
        hash.row_count = hash_contract.head_count;
    } else {
    // STRIX_PLE_GAP_WITNESS: bracket this step's host gather on the stream (diagnostic only).
    std::optional<ple_reclaim::DirectActivity> gap_activity;
    std::optional<ple_reclaim::DirectReadScope> gap_scope;
    const auto gap_t0 = std::chrono::steady_clock::now();
    const int gap_pair = ple_gap::eager_site().begin(hip_execution_stream());
    if (gap_pair >= 0) { gap_activity.emplace(); gap_scope.emplace(false, &*gap_activity); }
    auto& backend =
        *context.resources->ple_embedding_lookup;

    if (context.resources->ple_prefetch != nullptr &&
        context.resources->ple_prefetch->active) {
        const auto prefetched_bytes =
            context.resources->ple_prefetch->
                lookup_bytes;
        if (prefetched_bytes >
            host_staging.size()) {
            throw std::overflow_error(
                "PLE prefetched lookup exceeds fixed host staging");
        }
        hash =
            finish_ple_embedding_lookup_prefetch(
                context.input_token_id,
                context.position,
                backend,
                *context.resources->ple_prefetch,
                std::span<std::byte>(
                    host_staging.data(),
                    static_cast<std::size_t>(
                        prefetched_bytes)));
    } else {
        std::array<
            std::uint32_t,
            PleHistoryHashContract::maximum_ngram - 1>
            previous{};
        const auto context_count =
            static_cast<std::size_t>(
                config.model.ngram_size - 1ULL);

        if (context.position == 0) {
            std::fill_n(
                previous.begin(),
                context_count,
                static_cast<std::uint32_t>(
                    config.model.ple_eos_token_id));
        } else {
            std::memcpy(
                previous.data(),
                reinterpret_cast<const void*>(
                    ngram_state.address),
                context_count *
                    sizeof(std::uint32_t));
        }

        hash =
            hash_ple_token(
                hash_contract,
                context.input_token_id,
                std::span<const std::uint32_t>(
                    previous.data(),
                    context_count));

        PleEmbeddingLookupRequest lookup;
        lookup.row_ids =
            std::span<const std::uint64_t>(
                hash.row_ids.data(),
                hash.row_count);
        lookup.row_bytes =
            hash_contract.row_bytes;
        lookup.table_manifest =
            tensors.table.manifest;
        lookup.table_runtime =
            tensors.table.runtime;

        const auto sync_lookup_bytes =
            static_cast<std::uint64_t>(
                hash.row_count) *
            hash_contract.row_bytes;
        if (sync_lookup_bytes >
            host_staging.size()) {
            throw std::overflow_error(
                "PLE lookup exceeds fixed host staging");
        }

        PleEmbeddingLookupHandle handle = 0;
        try {
            handle =
                backend.start(
                    lookup);
            backend.finish(
                handle,
                std::span<std::byte>(
                    host_staging.data(),
                    static_cast<std::size_t>(
                        sync_lookup_bytes)));
            handle = 0;
        } catch (...) {
            if (handle != 0) {
                backend.cancel(handle);
            }
            throw;
        }
    }

    if (gap_pair >= 0) {
        gap_scope.reset();
        ple_gap::eager_site().end(gap_pair, hip_execution_stream(), ple_gap::since_ms(gap_t0), gap_activity->wait_ns, 0.0);
    }
    }

    const auto lookup_bytes =
        static_cast<std::uint64_t>(
            hash.row_count) *
        hash_contract.row_bytes;

    auto* workspace =
        reinterpret_cast<std::byte*>(
            temporary.address);
    auto* gathered =
        reinterpret_cast<std::uint16_t*>(
            workspace +
            workspace_layout.gathered_offset);

    if (lookup_bytes != workspace_layout.gathered_bytes || lookup_bytes > host_staging.size()) {
        throw std::invalid_argument("PLE gathered upload does not match its exact workspace region");
    }
    if (graph && graph->graph_capture) {
        auto gathered_view = temporary;
        gathered_view.address = reinterpret_cast<std::uintptr_t>(gathered);
        gathered_view.bytes = workspace_layout.gathered_bytes;
        // One in-place history binding is the device-resident form; two views are the incumbent one.
        const bool resident_history = graph->ngram_input.arena_base == graph->ngram_output.arena_base;
        validate_graph_ple_bindings(hash_contract, graph->vocabulary_size, graph->context_tokens,
            *tensors.table.runtime, graph->arguments, graph->status, gathered_view,
            graph->ngram_input, graph->ngram_output, tensors.table.manifest->ggml_type, resident_history);
        auto* const device = config.device_gather ? &HipPleDeviceGatherAccess::impl(*config.device_gather) : nullptr;
        if (device && device->same_table(*tensors.table.runtime, tensors.table.manifest->ggml_type)) {
            // Device PLE mode. A recorded fork already gathered on the auxiliary stream: join it and
            // project from its staging rows. Otherwise the same kernels run here on the main stream.
            device->require_usable();
            if (device->forked) {
                gathered = device->join(*graph);
            } else {
                device->bind(graph->stream);
                device->enqueue(*graph, gathered, graph->stream);
                ++device->counters.inline_gathers;
            }
        } else {
        if (device && device->forked) throw std::logic_error("device PLE fork belongs to another table binding");
        DevicePleHistoryHash h{};
        h.ngram = hash_contract.ngram_size; h.heads_per_ngram = hash_contract.heads_per_ngram;
        h.heads = hash_contract.head_count; h.width = hash_contract.head_dim; h.eos = hash_contract.eos_token_id;
        std::copy_n(hash_contract.multipliers.begin(), 8, h.multipliers);
        std::copy_n(hash_contract.head_offsets.begin(), 32, h.offsets);
        std::copy_n(hash_contract.head_vocab_sizes.begin(), 32, h.vocabularies);
        const auto table_type = tensors.table.manifest->ggml_type;
        auto* const gather = table_type == 8U ? &graph_ple_gather_kernel<8U>
                           : table_type == 7U ? &graph_ple_gather_kernel<7U>
                           : table_type == 20U ? &graph_ple_gather_kernel<20U>
                                              : &graph_ple_gather_kernel<30U>;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather, dim3((h.heads * h.width + 255U) / 256U), dim3(256),
            0, graph->stream, h, reinterpret_cast<const void*>(tensors.table.runtime->address),
            reinterpret_cast<const std::uint32_t*>(graph->arguments.memory.arena_base + graph->arguments.token_offset),
            hip_graph_position(), reinterpret_cast<const std::uint32_t*>(graph->ngram_input.arena_base),
            gathered, graph->vocabulary_size, graph->context_tokens, hip_graph_status());
        check_hip(hipGetLastError(), "resident PLE graph hash/gather");
        }
    } else {
    // The synchronous host upload uses the backend/default copy stream. An
    // explicit nonblocking eager stream must first release reused arena views.
    // This also keeps stack staging lifetime independent of async copy errors.
    if (graph) check_hip(hipStreamSynchronize(graph->stream), "PLE eager upload arena fence");
    if (config.upload_pool != nullptr) {
        auto destination = temporary;
        destination.address = reinterpret_cast<std::uintptr_t>(gathered);
        destination.bytes = workspace_layout.gathered_bytes;
        const auto ticket = config.upload_pool->start(
            std::span<const std::byte>(host_staging.data(), static_cast<std::size_t>(lookup_bytes)),
            destination);
        // Preserve the eager synchronous boundary: dependent projections only
        // start after the copy's event proves the retained host input released.
        config.upload_pool->wait(ticket, destination);
    } else {
        check_hip(hipMemcpy(gathered, host_staging.data(), static_cast<std::size_t>(lookup_bytes),
                            hipMemcpyHostToDevice), "copy PLE gathered embedding");
    }
    }

    enqueue_ple_device(prepared, gathered, nullptr, nullptr, ple_fused_decode_tail());

    if (graph && graph->graph_capture) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, graph_ple_history_kernel, dim3(1), dim3(1), 0, graph->stream,
            reinterpret_cast<const std::uint32_t*>(graph->arguments.memory.arena_base + graph->arguments.token_offset),
            hip_graph_position(), reinterpret_cast<const std::uint32_t*>(graph->ngram_input.arena_base),
            reinterpret_cast<std::uint32_t*>(graph->ngram_output.arena_base), hash_contract.ngram_size - 1U,
            hash_contract.eos_token_id, hip_graph_status());
        check_hip(hipGetLastError(), "resident PLE graph next history");
        return; // Host history publishes only after whole-graph completion/status.
    }

    // PLE v1 deliberately synchronizes here: host n-gram history must not
    // advance until the device convolution/state update has succeeded.
    check_hip(
        hipStreamSynchronize(hip_execution_stream()),
        "HIP PLE synchronize");
    ple_gap::eager_site().collect(); // after the existing step synchronization

    std::memcpy(
        reinterpret_cast<void*>(
            ngram_state.address),
        hash.next_context.data(),
        static_cast<std::size_t>(
            hash.context_count) *
            sizeof(std::uint32_t));
    ple_window_warm::register_history(hash);
}

std::string kernel_id(
    const ExecutionBindingRequest& request,
    const HipPleLauncherConfig& config) {
    return
        "hip.ple." +
        std::string(
            config.activation ==
                    HipActivationStorage::bf16
                ? "bf16"
                : "fp32") +
        (ple_fp32_streams(config) && config.activation != HipActivationStorage::fp32 ? ".sfp32" : "") +
        ".h" +
        std::to_string(
            config.model.hidden_size) +
        ".hc" +
        std::to_string(
            config.model.hc_count) +
        ".r" +
        std::to_string(
            request.logical_rows) +
        ".c" +
        std::to_string(
            request.request_concurrency) + (config.enable_resident_graph ? ".resident-graph" : "");
}

std::uint64_t implementation_identity(
    const HipPleLauncherConfig& config) noexcept {
    std::uint64_t hash = fnv_offset;
    hash_u64(hash, kLauncherTag);
    hash_u64(
        hash,
        config.model.hidden_size);
    hash_u64(
        hash,
        config.model.hc_count);
    hash_u64(
        hash,
        config.model.ple_embed_dim);
    hash_u64(
        hash,
        config.model.ple_conv_kernel_size);
    hash_u64(
        hash,
        config.model.ngram_size);
    hash_u64(
        hash,
        static_cast<std::uint64_t>(
            config.activation));
    hash_u64(hash, config.enable_resident_graph ? 1 : 0);
    // Distinct stream storage enters the identity only when set and different from the activation.
    if (config.stream_activation.has_value() && *config.stream_activation != config.activation)
        hash_u64(hash, 0x73747265616d7331ULL ^ static_cast<std::uint64_t>(*config.stream_activation));
    if (config.upload_pool != nullptr || config.enable_owned_event_upload) {
        hash_u64(hash, 0x484f535455504c31ULL);
    }
    // The device PLE mode enters the identity only when bound, so the incumbent identity is unchanged.
    if (config.device_gather != nullptr || config.enable_device_gather) {
        hash_u64(hash, 0x504c454445563031ULL);
    }
    return hash;
}

}  // namespace
void testing::enqueue_ple_q8_weight_projection(bool wave8,const std::uint16_t* input,const void* q8,std::uint32_t input_width,
    std::uint32_t output_width,float* output,void* stream) {
    const auto s=static_cast<hipStream_t>(stream);
    if(wave8) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_wave8_q8_bf16_to_fp32_kernel,dim3((output_width+7U)/8U),dim3(256),0,s,input,q8,input_width,output_width,output);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::q8_0>>),dim3(output_width),dim3(kThreads),0,s,
        input,q8,input_width,output_width,output);
    check_hip(hipGetLastError(),"PLE Q8 projection test launch");
}
void testing::enqueue_ple_tail(bool rows_form,float* keys,const float* values,const std::uint16_t* input,std::uint32_t input_stride,
    std::uint16_t* output,std::uint32_t output_stride,std::uint16_t* conv_state,const void* norm_key,const void* norm_query,
    const void* norm_conv,const void* conv,bool bf16_weights,std::uint32_t rows,std::uint32_t hidden_size,std::uint32_t hc_count,
    std::uint32_t kernel_size,std::uint32_t ngram_size,float epsilon,float* scratch,void* stream,bool fuse_value_norm,
    std::uint16_t* history_snapshot) {
    const auto s=static_cast<hipStream_t>(stream);
    const auto kind=bf16_weights?SmallWeightKind::bf16:SmallWeightKind::f32;
    const auto expanded = hidden_size * hc_count;
    if(rows_form){
        const PleTailRows t{keys,expanded,values,hidden_size,input,input_stride,output,output_stride,conv_state,norm_key,norm_query,
            norm_conv,conv,kind,kind,kind,kind,scratch,rows,hidden_size,hc_count,kernel_size,ngram_size,epsilon};
        enqueue_ple_tail_rows(t,nullptr,s,history_snapshot);
        return;
    }
    float* gated = scratch + hc_count;
    float* normalized = gated + expanded;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const PleTailRows t{keys + static_cast<std::uint64_t>(r) * expanded, expanded,
            values + static_cast<std::uint64_t>(r) * hidden_size, hidden_size,
            input + static_cast<std::uint64_t>(r) * input_stride, input_stride,
            output + static_cast<std::uint64_t>(r) * output_stride, output_stride,
            conv_state, norm_key, norm_query, norm_conv, conv, kind, kind, kind, kind,
            scratch, 1U, hidden_size, hc_count, kernel_size, ngram_size, epsilon};
        enqueue_ple_tail_one(t, gated, normalized, fuse_value_norm, nullptr, s);
    }
}

struct HipPleLauncherBundle::OwnedUploads {
    AllocationGenerationSource generations;
    HipHostUploadBackend backend{1};
    HostUploadPool pool{backend, generations,
        HostUploadPolicy{1, HipPleLauncherConfig::owned_event_upload_maximum_bytes,
                        HipPleLauncherConfig::owned_event_upload_maximum_bytes, 4096}};
};

HipPleLauncherBundle::HipPleLauncherBundle(HipPleLauncherConfig config)
    : config_(std::move(config)) {
    if (config_.enable_owned_event_upload) {
        if (config_.upload_pool != nullptr) {
            throw std::invalid_argument("PLE must select either an owned or injected upload pool");
        }
        uploads_ = std::make_unique<OwnedUploads>();
        config_.upload_pool = &uploads_->pool;
    }
    if (config_.enable_device_gather) {
        if (config_.device_gather != nullptr || !config_.enable_resident_graph) {
            throw std::invalid_argument("PLE device gather is an owned or an injected owner of the resident graph path");
        }
        device_ = std::make_unique<HipPleDeviceGather>(config_.model, config_.device_hot_cache_bytes);
        config_.device_gather = device_.get();
    }
}

HipPleLauncherBundle::~HipPleLauncherBundle() = default;

void testing::enqueue_device_ple_gather(const PleHistoryHashContract& contract, std::uint32_t table_ggml_type,
    const void* table, const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous,
    std::uint16_t* gathered, std::uint32_t vocabulary, std::uint64_t context, std::uint32_t* status,
    const DevicePleGatherCache* cache, void* stream) {
    DevicePleHotCache hot{};
    if (cache) hot = {cache->tags, cache->rows, cache->row_ids, cache->stats, cache->shift};
    enqueue_device_ple_kernels(ple_device::history_hash(contract), table_ggml_type, table, token, position, previous,
        gathered, vocabulary, context, status, cache ? &hot : nullptr, static_cast<hipStream_t>(stream));
}

void register_hip_ple_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipPleLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification) {
    if (const auto error =
            model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    validate_config(config);
    if (config.model.hidden_size !=
            model.hidden_size ||
        config.model.ple_embed_dim !=
            model.ple_embed_dim ||
        config.model.ngram_size !=
            model.ngram_size) {
        throw std::invalid_argument(
            "HIP PLE config does not match model contract");
    }
    if (request.logical_rows != 1 ||
        request.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP PLE v1 registers only C1 one-row variants");
    }
    if (qualification ==
            kernels::QualificationStatus::target_qualified ||
        qualification ==
            kernels::QualificationStatus::production ||
        qualification ==
            kernels::QualificationStatus::rejected) {
        throw std::invalid_argument(
            "unmeasured HIP PLE may only be experimental or oracle-matched");
    }

    kernels::KernelVariant variant;
    variant.id =
        kernel_id(
            request,
            config);
    variant.family =
        kernels::OperatorFamily::
            sparse_lookup;
    variant.phase =
        kernels::ExecutionPhase::decode;
    variant.shape =
        execution_shape_for(
            model,
            SerialOp::ple,
            request);
    variant.wave =
        kernels::WaveSize::wave32;
    variant.resources.workgroup_threads =
        kThreads;
    variant.resources.lds_bytes =
        2U *
        kThreads *
        sizeof(float);
    variant.resources.scratch_bytes =
        build_ple_workspace_layout(
            model).total_bytes;
    variant.numerics.input_precision =
        "bf16";
    variant.numerics.accumulator_precision =
        "fp32";
    variant.numerics.output_precision =
        "bf16";
    variant.numerics.row_invariant = true;
    variant.numerics.deterministic = true;
    variant.qualification =
        qualification;
    // Host hash/lookup and explicit state-commit synchronization make v1
    // unsuitable for graph capture.
    variant.graph_safe = config.enable_resident_graph;
    variant.input_layout =
        "hc-stream-major+file-backed-ngram";
    variant.output_layout =
        "hc-stream-major";
    variant.compiler_identity =
        "hip-gfx1151-ple-v2";
    variant.measured_seconds = 0.0;

    registry.add(
        std::move(variant));
}

ExecutionLauncher
make_hip_ple_launcher(
    std::string kernel_id_value,
    HipPleLauncherConfig* config) {
    if (kernel_id_value.empty() ||
        config == nullptr) {
        throw std::invalid_argument(
            "HIP PLE launcher requires id and config");
    }
    validate_config(*config);
    if (config->enable_owned_event_upload && config->upload_pool == nullptr) {
        throw std::invalid_argument("PLE owned event upload requires a launcher bundle");
    }
    return ExecutionLauncher{
        std::move(kernel_id_value),
        implementation_identity(
            *config),
        &launch_ple,
        config,
        &preflight_ple,
    };
}

void HipPleLauncherBundle::
register_for_compiled_execution(
    const CompiledSerialExecution& compiled,
    ExecutionLauncherRegistry& registry) {
    if (compiled.execution_identity == 0 ||
        compiled.execution.steps.size() !=
            compiled.bindings.bindings.size()) {
        throw std::invalid_argument(
            "HIP PLE bundle requires valid compiled execution");
    }

    for (std::size_t index = 0;
         index < compiled.execution.steps.size();
         ++index) {
        if (compiled.execution.steps[index].op !=
            SerialOp::ple) {
            continue;
        }
        const auto& binding =
            compiled.bindings.bindings[index];
        if (binding.host_or_runtime_step ||
            !binding.kernel_id.has_value() ||
            binding.kernel_id->empty()) {
            throw std::invalid_argument(
                "HIP PLE step has no kernel binding");
        }
        registry.add_kernel_launcher(
            make_hip_ple_launcher(
                *binding.kernel_id,
                &config_));
        return;
    }

    throw std::invalid_argument(
        "compiled execution has no PLE step");
}

#include "hip_ple_rows_site.inc"
void testing::enqueue_ple_bf16_projection_rows(bool rows_form, const std::uint16_t* input, std::uint32_t input_stride,
    const void* bf16, std::uint32_t input_width, std::uint32_t output_width, std::uint32_t rows, float* output, void* stream) {
    const auto s = static_cast<decltype(hip_execution_stream())>(stream);
    std::uint32_t first = 0;
    if (rows_form) {
        if (wave8_rows_admit(ple_projection::ggml_bf16, ple_projection::ggml_bf16, bf16, bf16, input_width, input,
                std::uint64_t{input_stride} * sizeof(std::uint16_t), true) != ple_projection::Rows::bf16)
            throw std::invalid_argument("PLE BF16 rows fixture: operands outside the rows admission");
        for (; rows - first >= kPleWideRows; first += kPleWideRows)
            launch_wave8_rows_wide<WeightKind::bf16>(kPleWideRows, input + std::uint64_t{first} * input_stride, input_stride, bf16,
                input_width, output_width, output + std::uint64_t{first} * output_width, s);
        for (; first < rows; first += 8U)
            static_cast<void>(launch_wave8_rows_count<WeightKind::bf16>(std::min<std::uint32_t>(8U, rows - first),
                input + std::uint64_t{first} * input_stride, input_stride, bf16, input_width, output_width,
                output + std::uint64_t{first} * output_width, s));
    } else {
        // The production per-row path: the launcher's launch_projection_by_kind on the stream s.
        HipLaunchContext context;
        context.stream = s;
        const HipLaunchScope scope(context);
        RuntimeTensorBinding weights;
        weights.address = reinterpret_cast<std::uintptr_t>(bf16);
        for (; first < rows; ++first)
            launch_projection_by_kind(ple_projection::ggml_bf16, input + std::uint64_t{first} * input_stride, weights, input_width,
                output_width, output + std::uint64_t{first} * output_width);
    }
    check_hip(hipGetLastError(), "PLE BF16 rows projection test launch");
}
// FAST ple_rows_f16: the same rows and FP32 stores for q8_rows::tiled (row r at input0 + r * input_stride).
struct PleTiledSite {
    using Input = std::uint16_t;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    float* out;
    std::uint32_t out_stride;
    __device__ void store(std::uint32_t o, std::uint32_t r, float value) const { out[static_cast<std::uint64_t>(r) * out_stride + o] = value; }
};

void testing::invalidate_ple_projection_weights() { q8_rows::invalidate_lane_weights(); }

bool testing::enqueue_ple_projection_pair(int mode, const std::uint16_t* input, const void* key_weights,
    const void* value_weights, std::uint32_t width, std::uint32_t key_outputs, std::uint32_t value_outputs,
    std::uint32_t rows, std::uint32_t input_stride, float* keys, std::uint32_t key_stride,
    float* values, std::uint32_t value_stride, void* raw_stream) {
    const auto stream = static_cast<hipStream_t>(raw_stream);
    PleRowsSite<64> key{}, value{};
    key.segments = q8_rows::segments({{key_weights, key_outputs}});
    value.segments = q8_rows::segments({{value_weights, value_outputs}});
    key.base = value.base = input; key.width = value.width = width;
    key.in_stride = value.in_stride = input_stride;
    key.outputs = key_outputs; key.out_stride = key_stride; key.out = keys;
    value.outputs = value_outputs; value.out_stride = value_stride; value.out = values;
    const auto groups = rows / 64U;
    std::uint32_t first = 0;
    bool reused = false;
    static q8_rows::LaneBuffer scratch;
    if (ple_batch_admits(key, groups) && ple_batch_admits(value, groups) &&
        ple_batch_reserve(scratch, std::uint64_t{groups} * 64U * width * sizeof(float))) {
        auto* packed = static_cast<float*>(scratch.base);
        reused = ple_tile_admits(mode < 0 ? ple_tile_requested() : mode == 1, key, value, groups);
        if (reused) ple_tile_launch(key, value, groups, packed, stream);
        else {
            ple_batch_launch(key, q8_rows::lane_weights(key, stream), groups, packed, stream);
            ple_batch_launch(value, q8_rows::lane_weights(value, stream), groups, packed, stream);
        }
        first = groups * 64U;
    }
    for (; rows - first >= 64U; first += 64U) {
        auto k = key, v = value;
        k.base += std::uint64_t{first} * input_stride; v.base = k.base;
        k.out += std::uint64_t{first} * key_stride; v.out += std::uint64_t{first} * value_stride;
        q8_rows::launch(k, false, stream); q8_rows::launch(v, false, stream);
    }
    // Same per-row arithmetic as the production narrow remainder. Leave it out
    // of the candidate; no speculative row padding or masked arithmetic.
    for (; first < rows; ++first) {
        testing::enqueue_ple_q8_weight_projection(true, input + std::uint64_t{first} * input_stride,
            key_weights, width, key_outputs, keys + std::uint64_t{first} * key_stride, stream);
        testing::enqueue_ple_q8_weight_projection(true, input + std::uint64_t{first} * input_stride,
            value_weights, width, value_outputs, values + std::uint64_t{first} * value_stride, stream);
    }
    check_hip(hipGetLastError(), "PLE pair fixture launch");
    return reused;
}

static bool prefill_ple_timing_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_PREFILL_TIMING", false);
    return enabled;
}

// Keep absolute steady-clock bounds as well as elapsed time for correlation with kernel traces.
static void report_prefill_ple_host_span(const char* phase, std::uint64_t first, std::uint64_t rows,
    std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) noexcept {
    using std::chrono::duration_cast;
    using std::chrono::nanoseconds;
    std::fprintf(stderr, "prefill ple host phase=%s first=%llu rows=%llu begin_ns=%lld end_ns=%lld ms=%.6f\n",
        phase, static_cast<unsigned long long>(first), static_cast<unsigned long long>(rows),
        static_cast<long long>(duration_cast<nanoseconds>(begin.time_since_epoch()).count()),
        static_cast<long long>(duration_cast<nanoseconds>(end.time_since_epoch()).count()),
        std::chrono::duration<double, std::milli>(end - begin).count());
}

// A stage owns one output slot per head. The lookup places each unique raw
// row at its first occurrence. Unpack those anchors in place, then copy from
// anchors to the repeated slots. No GPU write targets an anchor in the scatter.
template <bool Scatter>
__global__ void ple_raw_iq4_stage_kernel(unsigned char* base, std::uint64_t stride, unsigned heads, unsigned width) {
    const unsigned slot = blockIdx.x, row = slot / heads, head = slot % heads;
    auto* staging = base + row * stride;
    const unsigned row_bytes = 2U * width;
    const unsigned anchor = reinterpret_cast<const unsigned*>(staging + heads * row_bytes)[head];
    if ((anchor != slot) != Scatter) return;
    auto* values = reinterpret_cast<std::uint16_t*>(staging + head * row_bytes);
    const unsigned column = threadIdx.x;
    if constexpr (Scatter) {
        const auto* source = reinterpret_cast<const std::uint16_t*>(base + (anchor / heads) * stride +
            (anchor % heads) * row_bytes);
        if (column < width) values[column] = source[column];
    } else {
        const float value = column < width ? hip_ggml::iq4_nl_value(values, width, 0U, column) : 0.0F;
        // Every raw byte in the head is read before a BF16 store may overwrite it.
        __syncthreads();
        if (column < width) values[column] = numeric::bf16_bits::float_to_bf16(value);
    }
}

static bool prefill_ple_raw_gpu() {
    static const bool enabled = strix::envcfg::flag("STRIX_PREFILL_PLE_RAW_GPU", false, strix::EnvFlagMatch::exact);
    return enabled;
}

static bool prefill_ple_dedup_iq4() {
    static const bool enabled = strix::envcfg::flag("STRIX_PREFILL_PLE_DEDUP_IQ4", false, strix::EnvFlagMatch::exact);
    return enabled;
}

// Gathers rows (heads row ids each) from the file-mapped table into staging + r * stride on up to 8 threads, each with
// its own stateless FileMappedPleEmbeddingLookupBackend: the same calls as the launch path's deferred gather.
static bool gather_staged_rows(std::byte* staging, std::uint64_t stride, std::uint64_t first,
    std::span<const std::uint32_t> row_ids, std::uint32_t heads,
    std::uint64_t row_bytes, TensorPair table, std::uint64_t* majflt,
    const ple_reclaim::Prefetcher::PromptSource* source = nullptr,
    const std::shared_ptr<ple_reclaim::ResidencyManager::Turn>& turn = {},
    std::size_t worker_limit = 0, bool allow_raw = false, const std::shared_ptr<PagedPleSource>& paged_source = {}) {
    if (!heads || heads > PleHistoryHashContract::maximum_heads || row_ids.size() % heads || heads * row_bytes > stride)
        throw std::invalid_argument("PLE staged gather geometry is invalid");
    const auto rows = row_ids.size() / heads;
    const bool timing = prefill_ple_timing_enabled();
    const auto gather_begin = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto workers = worker_limit ? worker_limit
        : static_cast<std::size_t>(std::min(8U, std::max(1U, std::thread::hardware_concurrency())));
    std::vector<std::exception_ptr> errors(workers);
    if (((allow_raw && prefill_ple_raw_gpu()) || prefill_ple_dedup_iq4()) && !source && !turn && !paged_source &&
        table.manifest->ggml_type == 20U) {
        const std::vector<std::uint64_t> ids(row_ids.begin(), row_ids.end());
        const PleEmbeddingLookupRequest lookup{ids, row_bytes, table.manifest, table.runtime};
        const std::span<std::byte> destination(staging, static_cast<std::size_t>(rows * stride));
        if (allow_raw && prefill_ple_raw_gpu() &&
            stage_file_mapped_iq4_nl_raw(lookup, heads, static_cast<std::size_t>(stride), destination)) {
            if (timing) report_prefill_ple_host_span("staged-raw-gather", first, rows, gather_begin, std::chrono::steady_clock::now());
            return true;
        }
        if (prefill_ple_dedup_iq4() && gather_file_mapped_iq4_nl_unique(lookup, heads,
            static_cast<std::size_t>(stride), destination, workers, majflt)) {
            if (timing) report_prefill_ple_host_span("staged-unique-gather", first, rows, gather_begin, std::chrono::steady_clock::now());
            return false;
        }
    }
    std::vector<std::uint64_t> faults(workers, 0);
    const auto gather = [&](std::size_t worker) {
        try {
            // Staging is ahead of the consumer. Its direct reads let demand work take priority.
            std::optional<ple_reclaim::DirectReadScope> background;
            if (paged_source) background.emplace(true);
            FileMappedPleEmbeddingLookupBackend local(false, 0U, paged_source);
            local.bind_residency(turn);
            if (source) local.bind_prompt_source(source->view, source->table, source->offset);
            std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> ids{};
            for (std::size_t r = worker; r < rows; r += workers) {
                for (std::uint32_t h = 0; h < heads; ++h) ids[h] = row_ids[r * heads + h];
                PleEmbeddingLookupRequest lookup;
                lookup.row_ids = std::span<const std::uint64_t>(ids.data(), heads);
                lookup.row_bytes = row_bytes;
                lookup.table_manifest = table.manifest;
                lookup.table_runtime = table.runtime;
                const auto handle = local.start(lookup);
                try {
                    local.finish(handle, std::span<std::byte>(staging + r * stride, static_cast<std::size_t>(heads * row_bytes)));
                } catch (...) { local.cancel(handle); throw; }
            }
#if defined(__linux__)
            rusage usage{};
            if (getrusage(RUSAGE_THREAD, &usage) == 0) faults[worker] = static_cast<std::uint64_t>(usage.ru_majflt);
#endif
        } catch (...) { errors[worker] = std::current_exception(); }
    };
    std::vector<std::thread> threads;
    // Joins partial construction if thread creation throws (no std::jthread: node libstdc++ lacks its stop-token waits).
    struct JoinAll { std::vector<std::thread>& t; ~JoinAll() { for (auto& x : t) if (x.joinable()) x.join(); } } join_all{threads};
    threads.reserve(workers - 1U);
    for (std::size_t t = 1; t < workers; ++t) threads.emplace_back(gather, t);
    gather(0);
    for (auto& thread : threads) thread.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    if (majflt) for (const auto f : faults) *majflt += f;   // worker threads are fresh: their totals are this gather's
    if (timing) report_prefill_ple_host_span("staged-gather", first, rows, gather_begin, std::chrono::steady_clock::now());
    return false;
}

struct HipPleKnownWindow::Impl {
    HipPleLauncherConfig config;
    std::vector<PreparedPleLaunch> retained;
    void* retained_device = nullptr;

    void enqueue_rows(std::span<const PreparedPleLaunch> prepared, void* device, bool projected) const {
        const auto expanded = prepared.front().expanded, hidden = config.model.hidden_size;
        for (std::size_t r = 0; r < prepared.size(); ++r) {
            auto* gathered = reinterpret_cast<std::uint16_t*>(static_cast<std::byte*>(device) + r * stride);
            const bool fuse_value_norm = !prefill && ple_fused_decode_tail();
            if (projected)
                enqueue_ple_device(prepared[r], gathered, projections + r * expanded,
                    projections + max_rows * expanded + r * hidden, fuse_value_norm);
            else enqueue_ple_device(prepared[r], gathered, nullptr, nullptr, fuse_value_norm);
            if (prefill) continue;
            check_hip(hipMemcpyAsync(snapshots + r * conv_bytes, reinterpret_cast<const void*>(prepared[r].conv_state.address),
                conv_bytes, hipMemcpyDeviceToDevice, hip_execution_stream()), "known-window PLE convolution snapshot");
        }
    }
    std::uint32_t max_rows = 0, rows = 0, slot = 0;
    bool prefill = false;
    std::uint64_t stride = 0, conv_bytes = 0;
    std::array<std::byte*, 2> staging{};
    std::array<hipEvent_t, 2> released{};
    std::array<bool, 2> recorded{};
    std::byte* snapshots = nullptr;
    float* projections = nullptr;   // every row's key, then every row's value
    q8_rows::LaneBuffer batch_rows; // barrier-ordered scratch owned by this window
    float* gates = nullptr;         // prefill: every row's stream gates (rows-form tail)
    std::uintptr_t conv_address = 0, ngram_address = 0;
    std::vector<PleHistoryHashResult> hashes;
    // STRIX_PLE_RECLAIMABLE c1 (src/ple_reclaim.cpp): a worker gathers the next prompt block's rows into the idle
    // staging slot while the GPU runs the current block; the next launch joins it and uses the slot only if every
    // row id it hashes equals the worker's (same rows, same gather, same staging bytes).
    struct StagePrefetch {
        std::thread thread;
        std::uint64_t first = 0, rows = 0, ns = 0, majflt = 0;
        std::uint32_t slot = 0, heads = 0;
        std::uint64_t row_bytes = 0, copy_ns = 0, turn_id = 0, epoch = 0;
        ple_reclaim::DirectActivity activity;
        const RuntimeTensorBinding* table_runtime = nullptr;   // gather source, compared at the hit
        std::vector<std::uint32_t> row_ids;
        std::exception_ptr error;
        bool active = false;
        bool serve = false;
        bool raw = false;
        unsigned workers = 0;
        ple_detail::StageSource source;
    } stage;
    void join_stage() noexcept { if (stage.thread.joinable()) stage.thread.join(); }
    void start_rolling_stage(ple_reclaim::Prefetcher* reclaim, std::uint64_t next,
        std::uint64_t row_bytes, TensorPair table,
        std::shared_ptr<ple_reclaim::ResidencyManager::Turn> turn = {}) {
        if (turn && !turn->prompt()) return;
        std::vector<std::uint32_t> ids;
        // The next block's size is the plan's (T, or a STRIX_QPF2K_SCHED merged/balanced partial block): stage the
        // window's capacity (clipped to the prompt); the next launch uses its first rows.size() rows.
        if (const auto staged = reclaim->stage_rows(next, max_rows, ids)) {
            auto& st = stage;
            st.serve = false; st.raw = false;
            st.first = next; st.rows = staged; st.slot = slot ^ 1U; st.heads = reclaim->heads();
            st.row_ids = std::move(ids); st.error = nullptr; st.ns = 0; st.majflt = 0; st.copy_ns = 0; st.activity = {}; st.active = true;
            st.row_bytes = row_bytes; st.table_runtime = table.runtime;
            st.turn_id = turn ? turn->id() : 0U; st.epoch = turn ? turn->epoch() : 0U;
            const bool tracked_stage = reclaim->rolling();
            if (turn) turn->stage_begin();
            try { if (tracked_stage) reclaim->stage_begin(); }
            catch (...) { if (turn) turn->stage_end(std::current_exception()); throw; }
            try { st.thread = std::thread([&st, destination = staging[st.slot], released = released[st.slot],
                                     wait = recorded[st.slot], stride = this->stride, row_bytes,
                                     table, reclaim, tracked_stage, turn] {
                const bool stats = reclaim->block_stats();
                const ple_reclaim::DirectReadScope read_scope(tracked_stage, stats ? &st.activity : nullptr);
                try {
                    const auto t0 = std::chrono::steady_clock::now();
                    // The slot was last read by the previous block's PLE launches.
                    if (wait) check_hip(hipEventSynchronize(released), "known-window PLE staged slot reuse");
                    {
                        const auto copy_range = [&](auto first, auto count) {
                            const auto offset = first - st.first;
                            const auto copy0 = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            auto source = turn ? ple_reclaim::Prefetcher::PromptSource{
                                turn->prompt_view(first, count), table.runtime->address, table.manifest->absolute_offset}
                                : reclaim->prompt_source(first, count);
                            gather_staged_rows(destination + offset * stride, stride, first,
                                std::span<const std::uint32_t>(st.row_ids).subspan(offset * st.heads, count * st.heads),
                                st.heads, row_bytes, table, &st.majflt, &source, turn);
                            if (stats) st.copy_ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - copy0).count());
                        };
                        if (turn) turn->gather_prompt(st.first, st.rows, copy_range, st.epoch);
                        else reclaim->gather_range(st.first, st.rows, copy_range);
                    }
                    st.ns = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                } catch (...) { st.error = std::current_exception(); }
                if (tracked_stage) reclaim->stage_end(st.error);
                if (turn) turn->stage_end(st.error);
            }); } catch (...) {
                if (tracked_stage) reclaim->stage_end(std::current_exception());
                if (turn) turn->stage_end(std::current_exception());
                throw;
            }
        }
    }
    ~Impl() {
        join_stage();
        for (auto* p : staging) if (p) (void)hipHostFree(p);
        for (auto e : released) if (e) (void)hipEventDestroy(e);
        if (snapshots) (void)hipFree(snapshots);
        if (projections) (void)hipFree(projections);
        if (gates) (void)hipFree(gates);
        if (batch_rows.base) (void)hipFree(batch_rows.base);
    }
    // Key and value projections for kPleWideRows inputs (prefill). The Q8_0 pair uses the shared rows launcher.
    // BF16 weights: one launch per projection over all kPleWideRows rows in tiles of four rows, each
    // weight row read from memory once per launch (the per-row gemv_tree arithmetic, bitwise).
    bool project_rows_wide(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t first) const {
        const auto width = static_cast<std::uint32_t>(config.model.ple_embed_dim);
        const auto kind = wave8_rows_kind(p, gathered);
        if (kind == ple_projection::Rows::bf16) {
            static_assert(kPleWideRows % kWave8WideTile == 0U);
            project_rows_wave8<WeightKind::bf16>(p, gathered, kPleWideRows, true, first);
            check_hip(hipGetLastError(), "prefill PLE wide BF16 rows projection launch");
            return true;
        }
        if (kind != ple_projection::Rows::q8_0 ||
            (reinterpret_cast<std::uintptr_t>(gathered) | stride) % 16U) return false;
        const auto expanded = static_cast<std::uint32_t>(p.expanded), hidden = static_cast<std::uint32_t>(config.model.hidden_size);
        const auto project = [&](const void* weights, std::uint32_t outputs, float* out) {
            PleRowsSite<kPleWideRows> site{};
            site.segments = q8_rows::segments({{weights, outputs}});
            site.width = width; site.outputs = outputs;
            site.in_stride = static_cast<std::uint32_t>(stride / sizeof(std::uint16_t)); site.out_stride = outputs;
            site.base = gathered; site.out = out;
            q8_rows::launch(site, false, hip_execution_stream());
        };
        project(reinterpret_cast<const void*>(p.tensors.key.runtime->address), expanded, projections + static_cast<std::uint64_t>(first) * expanded);
        project(reinterpret_cast<const void*>(p.tensors.value.runtime->address), hidden,
            projections + static_cast<std::uint64_t>(max_rows) * expanded + static_cast<std::uint64_t>(first) * hidden);
        check_hip(hipGetLastError(), "prefill PLE wide rows projection launch");
        return true;
    }
    bool project_rows_batch(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t groups) {
        const auto width = static_cast<std::uint32_t>(config.model.ple_embed_dim);
        if (!groups || wave8_rows_kind(p, gathered) != ple_projection::Rows::q8_0 ||
            (reinterpret_cast<std::uintptr_t>(gathered) | stride) % 16U || stride / 2U > UINT32_MAX) return false;
        const auto expanded = static_cast<std::uint32_t>(p.expanded), hidden = static_cast<std::uint32_t>(config.model.hidden_size);
        const auto site = [&](const void* weights, std::uint32_t outputs, float* out) {
            PleRowsSite<kPleWideRows> result{};
            result.segments = q8_rows::segments({{weights, outputs}});
            result.width = width; result.outputs = outputs;
            result.in_stride = static_cast<std::uint32_t>(stride / 2U); result.out_stride = outputs;
            result.base = gathered; result.out = out;
            return result;
        };
        const auto key = site(reinterpret_cast<const void*>(p.tensors.key.runtime->address), expanded, projections);
        const auto value = site(reinterpret_cast<const void*>(p.tensors.value.runtime->address), hidden,
            projections + static_cast<std::uint64_t>(max_rows) * expanded);
        // FAST ple_rows_f16 (STRIX_PREFILL_PLE_ROWS_F16=1, default OFF): every row of the call through the shared FP16 dense core
        // (q8_rows::tiled, one launch per projection): BF16 rows rounded to FP16 while staging, fp16(d * q) weights, FP32
        // accumulation over ascending K16 tiles, the same FP32 store as PleRowsSite. Changes logits (identity tag plef16).
        if (prefill_option_enabled(PrefillOption::ple_rows_f16)) {
            const std::uint32_t tiled_rows = groups * kPleWideRows;
            const auto tiled = [&](const PleRowsSite<kPleWideRows>& s) {
                PleTiledSite t{};
                t.input0 = reinterpret_cast<const unsigned char*>(s.base);
                t.input_stride = static_cast<std::uint64_t>(s.in_stride) * sizeof(std::uint16_t);
                t.segments = s.segments; t.width = s.width; t.outputs = s.outputs;
                t.out = s.out; t.out_stride = s.out_stride;
                return t;
            };
            const auto tk = tiled(key), tv = tiled(value);
            if (q8_rows::tiled::supported(tk, tiled_rows) && q8_rows::tiled::supported(tv, tiled_rows)) {
                static const bool witness = [] { std::fprintf(stderr, "qpf2k ple rows f16 tiled active (FAST ple_rows_f16)\n"); return true; }();
                (void)witness;
                static const bool noted_tile = [] {
                    strix::profile::all_on::engaged("STRIX_QPF2K_PLE_TILE", false, "the FAST tiled PLE rows route runs instead", std::cerr);
                    return true;
                }();
                (void)noted_tile;
                q8_rows::tiled::launch(tk, tiled_rows, hip_execution_stream());
                q8_rows::tiled::launch(tv, tiled_rows, hip_execution_stream());
                check_hip(hipGetLastError(), "prefill PLE tiled f16 projection launch");
                return true;
            }
            static const bool declined = [] { std::fprintf(stderr, "qpf2k ple rows f16 declined: shape unsupported by q8_rows::tiled\n"); return true; }();
            (void)declined;
        }
        if (!ple_batch_admits(key, groups) || !ple_batch_admits(value, groups)) return false;
        if (!ple_batch_reserve(batch_rows, static_cast<std::uint64_t>(groups) * kPleWideRows * width * sizeof(float))) return false;
        auto* packed = static_cast<float*>(batch_rows.base);
        if (ple_tile_admits(ple_tile_requested(), key, value, groups)) {
            static const bool witness = [] { std::fprintf(stderr, "qpf2k ple tile active: shared input panel\n"); return true; }();
            (void)witness;
            ple_tile_launch(key, value, groups, packed, hip_execution_stream());
        } else {
            static const bool noted = [] {
                strix::profile::all_on::engaged("STRIX_QPF2K_PLE_TILE", false,
                    "input panel is not shared by key and value or its ranges overlap", std::cerr);
                return true;
            }();
            (void)noted;
            ple_batch_launch(key, q8_rows::lane_weights(key, hip_execution_stream()), groups, packed, hip_execution_stream());
            ple_batch_launch(value, q8_rows::lane_weights(value, hip_execution_stream()), groups, packed, hip_execution_stream());
        }
        check_hip(hipGetLastError(), "prefill PLE batched projection launch");
        return true;
    }
    // FAST ple_rows_f16 with BF16 key and value weights: every row of the call in one launch of the shared FP16 tall
    // GEMM (core/bf16_rows_f16.hpp over [key | value]): BF16 rows and weights rounded to FP16, FP32 accumulation over
    // ascending K16 tiles, the same FP32 projection rows as the wave8 route. Changes logits (identity tag plef16).
    // False when the plan refuses the shapes or operands (the caller keeps its FP32 route).
    bool project_rows_f16(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t count) const {
        namespace plan = ::strix::bf16_rows_f16;
        namespace core16 = ::strix::core::bf16_rows_f16;
        if (!count || count > max_rows || p.tensors.key.manifest->ggml_type != ple_projection::ggml_bf16 ||
            p.tensors.value.manifest->ggml_type != ple_projection::ggml_bf16 || stride % 2U)
            return false;
        const auto width = static_cast<std::uint32_t>(config.model.ple_embed_dim);
        const auto expanded = static_cast<std::uint32_t>(p.expanded), hidden = static_cast<std::uint32_t>(config.model.hidden_size);
        const plan::Segment segments[2] = {
            {p.tensors.key.runtime->address, expanded, reinterpret_cast<std::uintptr_t>(projections), expanded},
            {p.tensors.value.runtime->address, hidden,
                reinterpret_cast<std::uintptr_t>(projections + static_cast<std::uint64_t>(max_rows) * expanded), hidden}};
        const std::uint64_t in_stride = stride / 2U;
        const auto admitted = plan::plan(count, width, reinterpret_cast<std::uintptr_t>(gathered), in_stride, segments, 2U);
        if (!admitted.ok) return false;
        core16::launch(admitted, core16::columns(admitted, width, gathered, in_stride, segments), count, hip_execution_stream());
        check_hip(hipGetLastError(), "prefill PLE rows f16 BF16 projection launch");
        return true;
    }
    // The wave8 rows kind of this launch's key/value pair for input rows at gathered (stride bytes apart).
    ple_projection::Rows wave8_rows_kind(const PreparedPleLaunch& p, const std::uint16_t* gathered) const {
        static const bool bf16_rows = strix::envcfg::flag("STRIX_PLE_BF16_ROWS", true, strix::EnvFlagMatch::exact);
        return wave8_rows_admit(p.tensors.key.manifest->ggml_type, p.tensors.value.manifest->ggml_type,
            reinterpret_cast<const void*>(p.tensors.key.runtime->address), reinterpret_cast<const void*>(p.tensors.value.runtime->address),
            static_cast<std::uint32_t>(config.model.ple_embed_dim), gathered, stride, bf16_rows);
    }
    // Key and value projections of the rows from gathered into the projection rows from first on: count
    // <= 8 rows (launch_wave8_rows_count), or wide (kPleWideRows rows, launch_wave8_rows_wide).
    template <WeightKind Kind>
    bool project_rows_wave8(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t count, bool wide,
        std::uint32_t first) const {
        const auto width = static_cast<std::uint32_t>(config.model.ple_embed_dim);
        const auto expanded = static_cast<std::uint32_t>(p.expanded), hidden = static_cast<std::uint32_t>(config.model.hidden_size);
        const auto in_stride = static_cast<std::uint32_t>(stride / sizeof(std::uint16_t));
        float* keys = projections + static_cast<std::uint64_t>(first) * expanded;
        float* values = projections + static_cast<std::uint64_t>(max_rows) * expanded + static_cast<std::uint64_t>(first) * hidden;
        const auto* key_weights = reinterpret_cast<const void*>(p.tensors.key.runtime->address);
        const auto* value_weights = reinterpret_cast<const void*>(p.tensors.value.runtime->address);
        if (wide) {
            launch_wave8_rows_wide<Kind>(count, gathered, in_stride, key_weights, width, expanded, keys, hip_execution_stream());
            launch_wave8_rows_wide<Kind>(count, gathered, in_stride, value_weights, width, hidden, values, hip_execution_stream());
            return true;
        }
        return launch_wave8_rows_count<Kind>(count, gathered, in_stride, key_weights, width, expanded, keys, hip_execution_stream()) &&
            launch_wave8_rows_count<Kind>(count, gathered, in_stride, value_weights, width, hidden, values, hip_execution_stream());
    }
    // Dense key/value weights the wave8 rows path does not admit (F16, F32, or BF16 operands off its
    // alignment): count <= 8 rows; false for other kinds (rows project one by one).
    bool project_rows_dense(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t count, std::uint32_t first) const {
        const auto width = static_cast<std::uint32_t>(config.model.ple_embed_dim);
        const auto expanded = static_cast<std::uint32_t>(p.expanded), hidden = static_cast<std::uint32_t>(config.model.hidden_size);
        const auto in_stride = static_cast<std::uint32_t>(stride / sizeof(std::uint16_t));
        float* keys = projections + static_cast<std::uint64_t>(first) * expanded;
        float* values = projections + static_cast<std::uint64_t>(max_rows) * expanded + static_cast<std::uint64_t>(first) * hidden;
        const auto key_kind = weight_kind(p.tensors.key.manifest->ggml_type), value_kind = weight_kind(p.tensors.value.manifest->ggml_type);
        if (key_kind == value_kind && (key_kind == WeightKind::bf16 || key_kind == WeightKind::f16 || key_kind == WeightKind::f32)) {
            // Dense key/value weights: the per-row projection's tree GEMV (rows_kernel<ProjectBf16ToFp32<Kind>>) over up
            // to four rows per weight pass (gemv_tree::multi_rows_kernel; each row's leaves and tree unchanged).
            const auto dense = [&]<WeightKind Kind>() {
                for (std::uint32_t done = 0; done < count;) {
                    const auto n = std::min<std::uint32_t>(4U, count - done);
                    const auto* in = gathered + static_cast<std::uint64_t>(done) * in_stride;
                    const auto pass = [&]<unsigned R>() {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::multi_rows_kernel<ProjectBf16ToFp32<Kind>, R>),
                            dim3(expanded), dim3(kThreads), 0, hip_execution_stream(), in, in_stride,
                            reinterpret_cast<const void*>(p.tensors.key.runtime->address), width, expanded,
                            keys + static_cast<std::uint64_t>(done) * expanded, expanded);
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::multi_rows_kernel<ProjectBf16ToFp32<Kind>, R>),
                            dim3(hidden), dim3(kThreads), 0, hip_execution_stream(), in, in_stride,
                            reinterpret_cast<const void*>(p.tensors.value.runtime->address), width, hidden,
                            values + static_cast<std::uint64_t>(done) * hidden, hidden);
                    };
                    switch (n) {
                    case 1: pass.template operator()<1U>(); break;
                    case 2: pass.template operator()<2U>(); break;
                    case 3: pass.template operator()<3U>(); break;
                    default: pass.template operator()<4U>(); break;
                    }
                    done += n;
                }
            };
            if (count == 0U || count > 8U) return false;
            if (key_kind == WeightKind::bf16) dense.template operator()<WeightKind::bf16>();
            else if (key_kind == WeightKind::f16) dense.template operator()<WeightKind::f16>();
            else dense.template operator()<WeightKind::f32>();
            check_hip(hipGetLastError(), "known-window PLE dense rows projection launch");
            return true;
        }
        return false;
    }
    // Key and value projections of count <= 8 rows (Q8_0 or BF16 key/value weights), each weight row
    // read once per launch; false when the weights or operands do not fit (rows project one by one).
    bool project_rows(const PreparedPleLaunch& p, const std::uint16_t* gathered, std::uint32_t count, std::uint32_t first = 0U) const {
        const auto kind = wave8_rows_kind(p, gathered);
        if (count == 0U || count > 8U) return false;
        if (kind == ple_projection::Rows::scalar) return project_rows_dense(p, gathered, count, first);
        if (kind == ple_projection::Rows::bf16) project_rows_wave8<WeightKind::bf16>(p, gathered, count, false, first);
        else project_rows_wave8<WeightKind::q8_0>(p, gathered, count, false, first);
        check_hip(hipGetLastError(), "known-window PLE rows projection launch");
        return true;
    }
    // The rows-form tail of all prefill rows after project_rows: false (rows run one by one) unless
    // every row's input and output sit at one uniform stride, rows do not overlap and the outputs
    // are either the inputs themselves or disjoint from all of them.
    bool tail_rows(const std::vector<PreparedPleLaunch>& p, PleTailRows& t) const {
        const auto count = static_cast<std::uint32_t>(p.size());
        const auto expanded = p[0].expanded, bytes = expanded * config.model.bytes_bf16;
        const auto in0 = p[0].input.address, out0 = p[0].output.address;
        const auto in_step = count > 1U && p[1].input.address > in0 ? p[1].input.address - in0 : bytes;
        const auto out_step = count > 1U && p[1].output.address > out0 ? p[1].output.address - out0 : bytes;
        if (!gates || (in0 | out0 | in_step | out_step) % 2U || in_step < bytes || out_step < bytes ||
            in_step / 2U > std::numeric_limits<std::uint32_t>::max() || out_step / 2U > std::numeric_limits<std::uint32_t>::max())
            return false;
        for (std::uint32_t r = 0; r < count; ++r)
            if (p[r].input.address != in0 + r * in_step || p[r].output.address != out0 + r * out_step) return false;
        const auto in_end = in0 + (count - 1U) * in_step + bytes, out_end = out0 + (count - 1U) * out_step + bytes;
        if (!(in0 == out0 && in_step == out_step) && out0 < in_end && in0 < out_end) return false;
        const auto& s = p[0].tensors;
        t.keys = projections; t.key_stride = static_cast<std::uint32_t>(expanded);
        t.values = projections + static_cast<std::uint64_t>(max_rows) * expanded;
        t.value_stride = static_cast<std::uint32_t>(config.model.hidden_size);
        t.input = reinterpret_cast<const std::uint16_t*>(in0); t.input_stride = static_cast<std::uint32_t>(in_step / 2U);
        t.output = reinterpret_cast<std::uint16_t*>(out0); t.output_stride = static_cast<std::uint32_t>(out_step / 2U);
        t.conv_state = reinterpret_cast<std::uint16_t*>(p[0].conv_state.address);
        t.norm_key = reinterpret_cast<const void*>(s.norm_key.runtime->address);
        t.norm_query = reinterpret_cast<const void*>(s.norm_query.runtime->address);
        t.norm_conv = reinterpret_cast<const void*>(s.norm_conv.runtime->address);
        t.conv = reinterpret_cast<const void*>(s.conv.runtime->address);
        t.norm_key_kind = small_weight_kind(s.norm_key.manifest->ggml_type);
        t.norm_query_kind = small_weight_kind(s.norm_query.manifest->ggml_type);
        t.norm_conv_kind = small_weight_kind(s.norm_conv.manifest->ggml_type);
        t.conv_kind = small_weight_kind(s.conv.manifest->ggml_type);
        t.gates = gates; t.rows = count;
        t.hidden_size = static_cast<std::uint32_t>(config.model.hidden_size);
        t.hc_count = static_cast<std::uint32_t>(config.model.hc_count);
        t.kernel_size = static_cast<std::uint32_t>(config.model.ple_conv_kernel_size);
        t.ngram_size = static_cast<std::uint32_t>(config.model.ngram_size);
        t.epsilon = config.model.rms_norm_epsilon;
        return true;
    }
    std::vector<PreparedPleLaunch> prepare(std::span<const ExecutionDispatchContext> spans) {
        if (spans.empty() || spans.size() > max_rows)
            throw std::invalid_argument("known-window PLE row count exceeds its staging");
        if (!spans[0].resources || !spans[0].resources->ple_embedding_lookup)
            throw std::invalid_argument("known-window PLE requires a host lookup backend");
        std::vector<PreparedPleLaunch> out;
        out.reserve(spans.size());
        // Window rows hold per-row copies of one resource set (only the scratch binding differs, and
        // each row resolves its own arena views below): the same sources resolve the same tensors.
        const auto same_sources = [](const ExecutionRuntimeResources* a, const ExecutionRuntimeResources* b) {
            return a == b || (a && b && a->model_manifest == b->model_manifest && a->model_weights == b->model_weights &&
                a->tensor_access == b->tensor_access && a->session_state_layout == b->session_state_layout &&
                a->session_state_memory == b->session_state_memory && a->ple_embedding_lookup == b->ple_embedding_lookup &&
                a->ple_history_hash_contract == b->ple_history_hash_contract && a->distributed_stage == b->distributed_stage);
        };
        for (std::size_t r = 0; r < spans.size(); ++r) {
            const bool shared = r > 0U && (prefill || (same_sources(spans[r].resources, spans[0].resources) &&
                spans[r].prepared_tensor_views == spans[0].prepared_tensor_views));
            if (shared) {
                // Rows of one step share config, tensors, layout, hash contract and session state with
                // row 0 (checked below); only the row's own arena views differ, resolved and size-checked here.
                const auto& row = spans[r];
                const auto& head = spans[0];
                if (row.op != head.op || row.step_id != head.step_id || row.layer != head.layer ||
                    row.kernel_id != head.kernel_id || row.execution_identity != head.execution_identity ||
                    !same_sources(row.resources, head.resources) || row.logical_rows != 1U || row.request_concurrency != 1U ||
                    row.reads.size() != 1U || row.writes.size() != 1U || row.temporaries.size() != 1U)
                    throw std::invalid_argument("prefill PLE rows differ from their first row");
                auto copy = out.front();
                copy.input = resolve_dispatch_read(row, 0);
                copy.output = resolve_dispatch_write(row, 0);
                copy.temporary = resolve_dispatch_temporary(row, 0);
                copy.ngram_state = resolve_dispatch_state(row, SessionStateComponent::ngram_history);
                copy.conv_state = resolve_dispatch_state(row, SessionStateComponent::ple_convolution);
                if (copy.input.bytes < out.front().input.bytes || copy.output.bytes < out.front().output.bytes ||
                    copy.temporary.bytes < out.front().temporary.bytes)
                    throw std::invalid_argument("prefill PLE row buffers are undersized");
                out.push_back(copy);
            } else out.push_back(prepare_ple_launch(spans[r], &config));
            const auto& a = out.front(); const auto& b = out.back();
            if (spans[r].position != spans[0].position + r || b.conv_state.address != a.conv_state.address ||
                b.conv_state.bytes != a.conv_state.bytes || b.ngram_state.address != a.ngram_state.address ||
                b.tensors.table.runtime != a.tensors.table.runtime ||
                spans[r].resources->ple_embedding_lookup != spans[0].resources->ple_embedding_lookup)
                throw std::invalid_argument("known-window PLE rows do not share one ordered session");
        }
        if (out[0].conv_state.bytes < conv_bytes)
            throw std::invalid_argument("known-window PLE convolution state is undersized");
        return out;
    }
};

HipPleKnownWindow::HipPleKnownWindow(const ModelContract& model, HipActivationStorage activation, std::uint32_t max_rows,
    bool prefill, const ExecutionRuntimeResources* prime_resources)
    : impl_(std::make_unique<Impl>()) {
    auto& w = *impl_;
    if (!max_rows || max_rows > (prefill ? known_prefill_max_rows : 8U))
        throw std::invalid_argument("known-window PLE supports one to eight rows (prefill: up to " +
            std::to_string(known_prefill_max_rows) + ")");
    w.prefill = prefill;
    w.config.model = model; w.config.activation = activation; validate_config(w.config);
    w.max_rows = max_rows;
    w.stride = ple_window_staging_stride(model, ple_paged_enabled());
    w.conv_bytes = static_cast<std::uint64_t>(model.hidden_size * model.hc_count) *
        (model.ple_conv_kernel_size - 1ULL) * model.ngram_size * model.bytes_bf16;
    for (std::size_t i = 0; i < 2; ++i) {
        void* p = nullptr;
        check_hip(hipHostMalloc(&p, w.stride * max_rows, hipHostMallocMapped | hipHostMallocCoherent), "known-window PLE staging");
        w.staging[i] = static_cast<std::byte*>(p);
        check_hip(hipEventCreateWithFlags(&w.released[i], hipEventDisableTiming), "known-window PLE staging event");
    }
    void* snap = nullptr;
    check_hip(hipMalloc(&snap, w.conv_bytes * (prefill ? 1U : max_rows)), "known-window PLE convolution snapshots");
    w.snapshots = static_cast<std::byte*>(snap);
    void* projections = nullptr;
    check_hip(hipMalloc(&projections, sizeof(float) * max_rows * model.hidden_size * (model.hc_count + 1ULL)),
        "known-window PLE row projections");
    w.projections = static_cast<float*>(projections);
    if (prefill) {
        void* gates = nullptr;
        check_hip(hipMalloc(&gates, sizeof(float) * max_rows * model.hc_count), "known-window PLE row gates");
        w.gates = static_cast<float*>(gates);
    }
    w.hashes.resize(max_rows);
    // The primary prefill owner is constructed before tail owners. Claim one
    // setup task only; the prompt ids and capped direct lookahead already exist.
    auto* reclaim = ple_reclaim::active();
    if (prefill && prime_resources && prime_resources->model_manifest && prime_resources->model_weights &&
        prime_resources->ple_history_hash_contract && reclaim && reclaim->claim_stage_prime()) {
        const auto& tensors = prime_resources->model_manifest->tensors;
        for (std::size_t i = 0; i < tensors.size(); ++i) if (tensors[i].role == TensorRole::ngram_table) {
            const auto* runtime = find_runtime_tensor_binding(*prime_resources->model_weights, static_cast<std::uint32_t>(i));
            if (!runtime) throw std::invalid_argument("PLE setup prime lacks its actual table binding");
            w.start_rolling_stage(reclaim, reclaim->prompt_begin(), prime_resources->ple_history_hash_contract->row_bytes, {&tensors[i], runtime});
            break;
        }
    }
}
HipPleKnownWindow::~HipPleKnownWindow() = default;
std::uint32_t HipPleKnownWindow::last_rows() const noexcept { return impl_->rows; }

void HipPleKnownWindow::preflight(std::span<const ExecutionDispatchContext> rows) const {
    const auto prepared = impl_->prepare(rows);
    // First-block source reads have already been primed by Prefetcher setup.
    // Start its copy while the preflight and earlier GPU steps are still ahead.
    auto* reclaim = ple_reclaim::active();
    if (impl_->prefill && reclaim && rows[0].position == reclaim->prompt_begin() && reclaim->rolling() && !impl_->stage.active) {
        const auto* backend = dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(rows[0].resources->ple_embedding_lookup);
        if (backend && !(rows[0].resources->ple_prefetch && rows[0].resources->ple_prefetch->active)) {
            const auto turn = backend->residency();
            impl_->start_rolling_stage(reclaim, reclaim->prompt_begin(), prepared[0].hash_contract.row_bytes, prepared[0].tensors.table, turn);
        }
    }
}

bool HipPleKnownWindow::stage_serve(std::span<const ExecutionDispatchContext> rows, bool current) {
    auto& w=*impl_;
    static const bool enabled=strix::envcfg::flag("STRIX_PLE_PREPARED_ROWS_SERVE", true);
    if(!enabled || !w.prefill || rows.size()<32U || ple_reclaim::active() || w.stage.active) return false;
    const auto workers=ple_detail::serve_stage_workers(std::thread::hardware_concurrency());
    if(!workers) return false;
    const char* copy=::strix::levers::raw("STRIX_MODEL_COPY_ALL");
    if(copy && copy[0] && copy[0]!='0') return false;
    auto* backend=dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(rows[0].resources->ple_embedding_lookup);
    if(!backend || backend->residency() ||
        (rows[0].resources->ple_prefetch && rows[0].resources->ple_prefetch->active)) return false;
    const auto prepared=w.prepare(rows);
    const auto& p=prepared[0];
    if(p.tensors.table.manifest->residency!=ResidencyPolicy::file_backed_candidate ||
        p.tensors.table.runtime->storage!=RuntimeTensorStorage::file_mapped) return false;
    w.join_stage();
    auto& st=w.stage;
    st.serve=true;st.raw=false;st.active=true;st.error=nullptr;
    st.slot=ple_detail::serve_stage_slot(w.slot,current);st.workers=workers;
    st.first=rows[0].position;st.rows=rows.size();st.row_bytes=p.hash_contract.row_bytes;
    st.table_runtime=p.tensors.table.runtime;st.turn_id=0;st.epoch=0;
    st.ns=0;st.majflt=0;st.copy_ns=0;st.activity={};
    st.source={st.first,st.rows,st.row_bytes,st.table_runtime->allocation_generation,
        st.table_runtime,p.tensors.table.manifest,st.table_runtime->address};
    try {
        static const bool async_hash = strix::envcfg::flag("STRIX_PREFILL_PLE_PREPARED_ROWS_HASH_ASYNC", false);
        const auto context_count=static_cast<std::size_t>(w.config.model.ngram_size-1ULL);
        std::array<std::uint32_t,PleHistoryHashContract::maximum_ngram-1> previous{};
        if(!st.first) std::fill_n(previous.begin(),context_count,static_cast<std::uint32_t>(w.config.model.ple_eos_token_id));
        else std::memcpy(previous.data(),reinterpret_cast<const void*>(p.ngram_state.address),context_count*sizeof(std::uint32_t));
        auto hash_rows = [&st, previous, context_count, contract = p.hash_contract](const auto& token_at) mutable {
            const bool timing = prefill_ple_timing_enabled();
            const auto hash_begin = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            st.row_ids.clear();
            st.row_ids.reserve(st.rows * PleHistoryHashContract::maximum_heads);
            for (std::size_t r = 0; r < st.rows; ++r) {
                const auto hash = hash_ple_token(contract, token_at(r), std::span<const std::uint32_t>(previous.data(), context_count));
                st.heads = hash.row_count;
                for (std::uint32_t h = 0; h < hash.row_count; ++h)
                    st.row_ids.push_back(static_cast<std::uint32_t>(hash.row_ids[h]));
                std::copy_n(hash.next_context.begin(), context_count, previous.begin());
            }
            if (timing) report_prefill_ple_host_span("serve-hash", st.first, st.rows, hash_begin, std::chrono::steady_clock::now());
        };
        std::vector<std::uint32_t> tokens;
        if (async_hash) {
            tokens.reserve(rows.size());
            for (const auto& row : rows) tokens.push_back(row.input_token_id);
        } else {
            hash_rows([&](std::size_t r) { return rows[r].input_token_id; });
        }
        st.thread=std::thread([&st,destination=w.staging[st.slot],event=w.released[st.slot],
            wait=w.recorded[st.slot],stride=w.stride,table=p.tensors.table,
            hash_rows=std::move(hash_rows), tokens=std::move(tokens), paged_source=backend->paged_source()]() mutable {
            try {
                if (!tokens.empty()) hash_rows([&](std::size_t r) { return tokens[r]; });
                const auto t0=std::chrono::steady_clock::now();
                if(wait) check_hip(hipEventSynchronize(event),"PLE serve staged slot reuse");
                st.raw = gather_staged_rows(destination, stride, st.first, st.row_ids, st.heads, st.row_bytes,
                    table, &st.majflt, nullptr, {}, st.workers, true, paged_source);
                st.ns=static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-t0).count());
            } catch(...) { st.error=std::current_exception(); }
        });
    } catch(...) { st.error=std::current_exception(); return false; }
    return true;
}

void HipPleKnownWindow::launch(std::span<const ExecutionDispatchContext> rows, std::span<const std::uint32_t> tokens) {
    launch_impl(rows, tokens, false);
}

void HipPleKnownWindow::stage_verify(std::span<const ExecutionDispatchContext> rows, std::span<const std::uint32_t> tokens) {
    if (impl_->prefill || impl_->rows || impl_->stage.active)
        throw std::logic_error("retained PLE stage requires a retired verify owner");
    // All four graph phases bind the same buffer. Completion and commit of
    // the preceding window, including convolution restore, precede reuse.
    impl_->slot = 1U;
    launch_impl(rows, tokens, true);
}

void HipPleKnownWindow::enqueue_staged_verify() const {
    const auto& w = *impl_;
    if (!w.retained_device || !w.rows || w.retained.size() != w.rows || w.prefill)
        throw std::logic_error("retained PLE launch without staged rows");
    const auto projected = w.project_rows(w.retained.front(),
        static_cast<const std::uint16_t*>(w.retained_device), w.rows);
    w.enqueue_rows(w.retained, w.retained_device, projected);
}

void HipPleKnownWindow::launch_impl(std::span<const ExecutionDispatchContext> rows,
    std::span<const std::uint32_t> tokens, bool stage_only) {
    auto& w = *impl_;
    if (!tokens.empty() && (w.prefill || tokens.size() != rows.size()))
        throw std::invalid_argument("known-window PLE token override requires one token per verify row");
    // The row's actual input token: the resident window's collected drafts, else the context's own.
    const auto token_of = [&](std::size_t r) { return tokens.empty() ? rows[r].input_token_id : tokens[r]; };
    const auto launch_start = std::chrono::steady_clock::now();
    const bool timing = prefill_ple_timing_enabled() && w.prefill;
    auto mark = std::chrono::steady_clock::now();
    const auto lap = [&](const char* name) {
        if (!timing) return;
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "prefill ple %-8s %8.2f ms\n", name, std::chrono::duration<double, std::milli>(now - mark).count());
        mark = now;
    };
    auto prepared = w.prepare(rows);
    lap("prepare");
    const auto prepared_at = std::chrono::steady_clock::now();
    const auto& contract = prepared[0].hash_contract;
    auto& backend = *rows[0].resources->ple_embedding_lookup;
    auto* prefetch = rows[0].resources->ple_prefetch;
    const auto context_count = static_cast<std::size_t>(w.config.model.ngram_size - 1ULL);
    std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1> previous{};
    if (rows[0].position == 0)
        std::fill_n(previous.begin(), context_count, static_cast<std::uint32_t>(w.config.model.ple_eos_token_id));
    else
        std::memcpy(previous.data(), reinterpret_cast<const void*>(prepared[0].ngram_state.address),
            context_count * sizeof(std::uint32_t));
    // Serve lookahead may target the other slot. Keep it running, but join any
    // worker owning our selected slot before hashing can write even row 0.
    const auto needed_table=prepared[0].tensors.table;
    const ple_detail::StageSource needed{rows[0].position,rows.size(),contract.row_bytes,
        needed_table.runtime->allocation_generation,needed_table.runtime,needed_table.manifest,needed_table.runtime->address};
    const auto stage_action=ple_detail::serve_stage_action(w.stage.source,needed,w.stage.slot,w.slot^1U);
    const bool join_stage=w.stage.active && (!w.stage.serve || stage_action!=ple_detail::ServeStageAction::keep);
    ple_reclaim::Prefetcher::GatherReceipt reclaim_receipt;
    auto* const stats_reclaim = w.prefill ? ple_reclaim::active() : nullptr;
    const bool block_stats = stats_reclaim && stats_reclaim->block_stats();
    ple_reclaim::DirectActivity activity;
    const bool gap_window = !w.prefill && ple_gap::enabled();
    const ple_reclaim::DirectReadScope block_read_scope(false, block_stats || gap_window ? &activity : nullptr);
    if (join_stage) {
        const auto wait0 = std::chrono::steady_clock::now();
        w.join_stage();
        const auto wait_end = std::chrono::steady_clock::now();
        if (timing) report_prefill_ple_host_span("stage-join", w.stage.first, w.stage.rows, wait0, wait_end);
        reclaim_receipt.stage_attempted = true;
        reclaim_receipt.stage_wait_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait0).count());
        reclaim_receipt.stage_ns = w.stage.ns;
        if (block_stats) {
            reclaim_receipt.bytes_read = w.stage.activity.bytes;
            reclaim_receipt.read_wait_ns = w.stage.activity.wait_ns;
            reclaim_receipt.copy_ns = w.stage.copy_ns;
        }
        reclaim_receipt.stage_majflt = w.stage.majflt;
        reclaim_receipt.stage_error = static_cast<bool>(w.stage.error);
        if (w.stage.error) {
            if (auto* r = ple_reclaim::active(); r && r->rolling()) std::rethrow_exception(w.stage.error);
            try { std::rethrow_exception(w.stage.error); }
            catch (const std::exception& e) { std::fprintf(stderr, "ple-reclaim: staged gather failed (%s); gathering inline\n", e.what()); }
            catch (...) { std::fprintf(stderr, "ple-reclaim: staged gather failed; gathering inline\n"); }
        }
    }
    const auto* staged_backend = dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(&backend);
    const auto staged_turn = staged_backend ? staged_backend->residency() : nullptr;
    const bool same_stage_turn = staged_turn ? w.stage.turn_id == staged_turn->id() && w.stage.epoch == staged_turn->epoch()
        : w.stage.turn_id == 0U;
    const bool stage_candidate = join_stage && same_stage_turn && !w.stage.error && w.stage.slot == (w.slot ^ 1U) &&
        (!w.stage.serve || stage_action==ple_detail::ServeStageAction::consume) &&
        (!w.stage.raw || !(prefetch && prefetch->active)) &&
        w.stage.first == rows[0].position && rows.size() <= w.stage.rows;   // any plan block size that fits
    if (join_stage) w.stage.active = false;
    w.slot ^= 1U;
    // The slot was last read by the window before the previous one.
    const auto gap_fence0 = std::chrono::steady_clock::now();
    if (w.recorded[w.slot]) check_hip(hipEventSynchronize(w.released[w.slot]), "known-window PLE staging reuse");
    // STRIX_PLE_GAP_WITNESS: bracket the verify window's host hash + gather on the stream (diagnostic only).
    const double gap_fence_ms = gap_window ? ple_gap::since_ms(gap_fence0) : 0.0;
    const auto gap_wait0 = activity.wait_ns;
    const auto gap_t0 = std::chrono::steady_clock::now();
    const int gap_pair = gap_window ? ple_gap::window_site().begin(hip_execution_stream()) : -1;
    auto* staging = w.staging[w.slot];
    // Prefill blocks on the file-mapped backend: the n-gram hashes chain row to row, but each row's
    // gather (IQ4_NL decode to BF16) is independent, so the rows are hashed in order on this thread and
    // gathered by up to 8 threads, each with its own stateless file-mapped backend.
    static const std::uint64_t mapped_identity = FileMappedPleEmbeddingLookupBackend{false}.implementation_identity();
    auto* const mapped_backend = dynamic_cast<FileMappedPleEmbeddingLookupBackend*>(&backend);
    const auto paged_source = mapped_backend ? mapped_backend->paged_source() : nullptr;
    const auto source_turn = mapped_backend ? mapped_backend->residency() : nullptr;
    const bool leased_prompt = source_turn && w.prefill && source_turn->prompt();
    const bool leased_verify = source_turn && !w.prefill;
    auto* const reclaim = w.prefill && (!source_turn || leased_prompt) ? ple_reclaim::active() : nullptr;
    const bool rolling = (reclaim && reclaim->rolling()) || leased_prompt;
    const bool parallel = w.prefill && (rows.size() >= 32U || rolling) && backend.implementation_identity() == mapped_identity;
    if (rolling && !parallel) throw std::runtime_error("PLE rolling requires the file-mapped gather staging consumer");
    // STRIX_PLE_RECLAIMABLE=1: receipts around this block's hash + gather (faults are process-wide counters).
    const auto reclaim_t0 = std::chrono::steady_clock::now();
    std::uint64_t reclaim_minflt = 0, reclaim_majflt = 0;
#if defined(__linux__)
    if (reclaim || leased_prompt) {
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            reclaim_minflt = static_cast<std::uint64_t>(usage.ru_minflt);
            reclaim_majflt = static_cast<std::uint64_t>(usage.ru_majflt);
        }
    }
#endif
    const auto hash_begin = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<std::size_t> deferred;
    const bool parallel_hash = reclaim && reclaim->rolling() && parallel && !(prefetch && prefetch->active);
    if (parallel_hash) {
        std::vector<std::uint32_t> row_tokens;
        row_tokens.reserve(rows.size());
        for (std::size_t r = 0; r < rows.size(); ++r) row_tokens.push_back(token_of(r));
        hash_ple_tokens(contract, row_tokens, std::span<const std::uint32_t>(previous.data(), context_count),
            std::span<PleHistoryHashResult>(w.hashes.data(), rows.size()));
    }
    bool first_row_consumed = false;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        auto* destination = staging + r * w.stride;
        PleHistoryHashResult hash;
        if ((parallel || leased_verify) && !(r == 0 && prefetch && prefetch->active)) {
            hash = parallel_hash ? w.hashes[r] : hash_ple_token(contract, token_of(r),
                std::span<const std::uint32_t>(previous.data(), context_count));
            if (static_cast<std::uint64_t>(hash.row_count) * contract.row_bytes > w.stride)
                throw std::overflow_error("PLE lookup exceeds window staging");
            deferred.push_back(r);
        } else if (r == 0 && prefetch && prefetch->active) {
            if (prefetch->lookup_bytes > w.stride) throw std::overflow_error("PLE prefetched lookup exceeds window staging");
            hash = finish_ple_embedding_lookup_prefetch(token_of(0), rows[0].position, backend, *prefetch,
                std::span<std::byte>(destination, static_cast<std::size_t>(prefetch->lookup_bytes)));
            first_row_consumed = true;
        } else {
            hash = hash_ple_token(contract, token_of(r),
                std::span<const std::uint32_t>(previous.data(), context_count));
            const auto bytes = static_cast<std::uint64_t>(hash.row_count) * contract.row_bytes;
            if (bytes > w.stride) throw std::overflow_error("PLE lookup exceeds window staging");
            PleEmbeddingLookupRequest lookup;
            lookup.row_ids = std::span<const std::uint64_t>(hash.row_ids.data(), hash.row_count);
            lookup.row_bytes = contract.row_bytes;
            lookup.table_manifest = prepared[r].tensors.table.manifest;
            lookup.table_runtime = prepared[r].tensors.table.runtime;
            PleEmbeddingLookupHandle handle = 0;
            try {
                handle = backend.start(lookup);
                backend.finish(handle, std::span<std::byte>(destination, static_cast<std::size_t>(bytes)));
                handle = 0;
            } catch (...) { if (handle) backend.cancel(handle); throw; }
        }
        if (static_cast<std::uint64_t>(hash.row_count) * contract.row_bytes != prepared[r].workspace_layout.gathered_bytes)
            throw std::invalid_argument("PLE window lookup does not match its gathered extent");
        std::copy_n(hash.next_context.begin(), context_count, previous.begin());
        w.hashes[r] = hash;
    }
    if (stage_candidate && (reclaim || w.stage.serve) && parallel &&
        w.stage.row_bytes == contract.row_bytes && w.stage.table_runtime == prepared[0].tensors.table.runtime) {
        const auto hashes=std::span<const PleHistoryHashResult>(w.hashes.data(),rows.size());
        if(w.stage.serve) {
            reclaim_receipt.staged_rows=ple_detail::accept_serve_staged_gather(w.stage.source,needed,
                hashes,w.stage.heads,w.stage.row_ids,first_row_consumed,deferred);
        } else reclaim_receipt.staged_rows = ple_detail::accept_staged_gather(
            hashes, w.stage.heads, w.stage.row_ids, first_row_consumed, deferred);
    }
    const auto host_hash_end = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    lap("hash");
    if (!w.prefill) ple_window_warm::window(std::span<const PleHistoryHashResult>(w.hashes.data(), rows.size()), launch_start);
    const auto hash_end = block_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (block_stats) reclaim_receipt.hash_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(hash_end - reclaim_t0).count());
    const auto gather_begin = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto gather_chunk = [&](std::size_t first, std::size_t last) {
        const auto copy0 = block_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ple_reclaim::Prefetcher::PromptSource source;
        if (leased_prompt) source = {source_turn->prompt_view(rows[0].position + first, last - first),
            prepared[0].tensors.table.runtime->address, prepared[0].tensors.table.manifest->absolute_offset};
        else if (reclaim && reclaim->rolling()) source = reclaim->prompt_source(rows[0].position + first, last - first);
        // Keep verify conversion in its historical row order; prompt helpers
        // remain parallel. Both consume immutable owned bytes on leased turns.
        const auto hardware=std::max(1U,std::thread::hardware_concurrency());
        const auto available=w.stage.active && w.stage.serve ? hardware-w.stage.workers : hardware;
        const bool page_ple = ple_paged_enabled();
        const auto* backend = dynamic_cast<const FileMappedPleEmbeddingLookupBackend*>(rows[0].resources->ple_embedding_lookup);
        const auto override_limit = backend ? backend->paged_inflight_ios() : 0U;
        const auto reader_limit = page_ple ? (override_limit ? override_limit : ple_paged_max_readers) : 8U;
        const auto workers = w.prefill ? static_cast<std::size_t>(std::min(reader_limit,available)) : 1U;
        std::vector<std::exception_ptr> errors(workers);
        const auto gather = [&](std::size_t worker) {
            try {
                FileMappedPleEmbeddingLookupBackend local(!w.prefill && page_ple,override_limit,paged_source);
                local.bind_residency(source_turn);
                if (source.view) local.bind_prompt_source(source.view, source.table, source.offset);
                for (std::size_t i = worker; i < deferred.size(); i += workers) {
                    const auto r = deferred[i];
                    if (r < first || r >= last) continue;
                    const auto& hash = w.hashes[r];
                    PleEmbeddingLookupRequest lookup;
                    lookup.row_ids = std::span<const std::uint64_t>(hash.row_ids.data(), hash.row_count);
                    lookup.row_bytes = contract.row_bytes;
                    lookup.table_manifest = prepared[r].tensors.table.manifest;
                    lookup.table_runtime = prepared[r].tensors.table.runtime;
                    const auto handle = local.start(lookup);
                    try {
                        local.finish(handle, std::span<std::byte>(staging + r * w.stride,
                            static_cast<std::size_t>(static_cast<std::uint64_t>(hash.row_count) * contract.row_bytes)));
                    } catch (...) { local.cancel(handle); throw; }
                }
            } catch (...) { errors[worker] = std::current_exception(); }
        };
        std::vector<std::thread> threads;
        struct JoinAll { std::vector<std::thread>& t; ~JoinAll() { for (auto& x : t) if (x.joinable()) x.join(); } } join_all{threads};
        threads.reserve(workers - 1U);
        for (std::size_t t = 1; t < workers; ++t) threads.emplace_back(gather, t);
        gather(0);
        for (auto& thread : threads) thread.join();
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        if (block_stats) reclaim_receipt.copy_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - copy0).count());
    };
    unsigned raw_gpu_heads = stage_candidate && w.stage.raw && reclaim_receipt.staged_rows ? w.stage.heads : 0U;
    if (leased_prompt && !reclaim_receipt.staged_rows) {
        source_turn->gather_prompt(rows[0].position, rows.size(), [&](auto first, auto count) {
            const auto offset = static_cast<std::size_t>(first - rows[0].position);
            gather_chunk(offset, offset + static_cast<std::size_t>(count));
        });
    } else if (leased_verify) {
        std::vector<std::uint64_t> ids;
        for (std::size_t r = 0; r < rows.size(); ++r)
            ids.insert(ids.end(), w.hashes[r].row_ids.begin(), w.hashes[r].row_ids.begin() + w.hashes[r].row_count);
        const auto* table = prepared[0].tensors.table.runtime;
        source_turn->verify_window(table->address, table->allocation_generation, rows.size(), ids,
            [&] { gather_chunk(0, rows.size()); });
    } else if (rolling && !leased_prompt && !reclaim_receipt.staged_rows) {
        // A consumed c1 hit has already advanced the source frontier. An inline
        // single-row prefetch still needs an empty-copy window to advance it.
        reclaim->gather_range(rows[0].position, rows.size(), [&](auto first, auto count) {
            const auto offset = static_cast<std::size_t>(first - rows[0].position);
            gather_chunk(offset, offset + static_cast<std::size_t>(count));
        });
    } else if (!deferred.empty()) {
        bool gathered = false;
        const bool raw_gpu = w.prefill && prefill_ple_raw_gpu();
        if (w.prefill && !paged_source && (raw_gpu || prefill_ple_dedup_iq4()) && deferred.size() == rows.size() &&
            prepared[0].tensors.table.manifest->ggml_type == 20U) {
            const auto table = prepared[0].tensors.table;
            const auto heads = w.hashes[0].row_count;
            std::vector<std::uint64_t> ids;
            ids.reserve(rows.size() * heads);
            for (std::size_t r = 0; r < rows.size(); ++r)
                ids.insert(ids.end(), w.hashes[r].row_ids.begin(), w.hashes[r].row_ids.begin() + heads);
            const auto hardware = std::max(1U, std::thread::hardware_concurrency());
            const auto available = w.stage.active && w.stage.serve ? hardware - w.stage.workers : hardware;
            const PleEmbeddingLookupRequest lookup{ids, contract.row_bytes, table.manifest, table.runtime};
            const std::span<std::byte> destination(staging, static_cast<std::size_t>(rows.size() * w.stride));
            if (raw_gpu && !reclaim_receipt.staged_rows && !source_turn &&
                stage_file_mapped_iq4_nl_raw(lookup, heads, static_cast<std::size_t>(w.stride), destination)) {
                gathered = true;
                raw_gpu_heads = heads;
            } else if (prefill_ple_dedup_iq4()) {
                gathered = gather_file_mapped_iq4_nl_unique(lookup, heads, static_cast<std::size_t>(w.stride),
                    destination, std::min(8U, std::max(1U, available)));
            }
        }
        if (!gathered) gather_chunk(0, rows.size());
    }
    const auto host_gather_end = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    lap("gather");
    if (timing) {
        report_prefill_ple_host_span("inline-hash", rows[0].position, rows.size(), hash_begin, host_hash_end);
        report_prefill_ple_host_span("inline-gather", rows[0].position, rows.size(), gather_begin, host_gather_end);
    }
    if (gap_pair >= 0)
        ple_gap::window_site().end(gap_pair, hip_execution_stream(), ple_gap::since_ms(gap_t0), activity.wait_ns - gap_wait0,
            gap_fence_ms);
    if (reclaim || leased_prompt) {
        std::uint64_t minflt = 0, majflt = 0;
#if defined(__linux__)
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            minflt = static_cast<std::uint64_t>(usage.ru_minflt) - reclaim_minflt;
            majflt = static_cast<std::uint64_t>(usage.ru_majflt) - reclaim_majflt;
        }
#endif
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - reclaim_t0).count();
        reclaim_receipt.gather_ns = static_cast<std::uint64_t>(ns);
        reclaim_receipt.bytes_read += activity.bytes;
        reclaim_receipt.read_wait_ns += activity.wait_ns;
        reclaim_receipt.minflt = minflt;
        reclaim_receipt.majflt = majflt;
        if (source_turn) {
            std::vector<std::uint64_t> ids;
            for (std::size_t r = 0; r < rows.size(); ++r)
                ids.insert(ids.end(), w.hashes[r].row_ids.begin(), w.hashes[r].row_ids.begin() + w.hashes[r].row_count);
            source_turn->observe(rows[0].position, ids, reclaim_receipt.gather_ns, minflt, majflt);
        } else reclaim->on_gather(rows[0].position, std::span<const PleHistoryHashResult>(w.hashes.data(), rows.size()), reclaim_receipt);
    }
    if (!w.prefill) {
        // STRIX_CYCLE_TIMING=1: host time of a window's PLE prepare + hash + gather, printed at exit.
        struct Totals { double ms = 0, prep = 0; unsigned long long n = 0; bool on = ::strix::levers::raw("STRIX_CYCLE_TIMING") != nullptr;
            ~Totals() { if (on && n) std::fprintf(stderr, "window PLE host prepare+gather: %llu x %.4f ms (prepare %.4f ms)\n", n,
                ms / static_cast<double>(n), prep / static_cast<double>(n)); } };
        static Totals totals;
        if (totals.on) {
            totals.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mark).count();
            totals.prep += std::chrono::duration<double, std::milli>(prepared_at - mark).count(); ++totals.n;
        }
    }
    if (reclaim && reclaim->rolling() && parallel)
        w.start_rolling_stage(reclaim, rows[0].position + rows.size(), contract.row_bytes, prepared[0].tensors.table, source_turn);
    void* device = nullptr;
    check_hip(hipHostGetDevicePointer(&device, staging, 0), "known-window PLE staging device view");
    if (stage_only) {
        if (raw_gpu_heads || w.slot != 0U) throw std::logic_error("unsupported retained PLE staging format");
        w.rows = static_cast<std::uint32_t>(rows.size());
        w.conv_address = prepared[0].conv_state.address;
        w.ngram_address = prepared[0].ngram_state.address;
        ple_window_warm::register_source(source_turn, *prepared[0].tensors.table.runtime, contract);
        w.retained = std::move(prepared);
        w.retained_device = device;
        return;
    }
    const auto stream = hip_execution_stream();
    if (raw_gpu_heads) {
        const auto width = static_cast<unsigned>(contract.row_bytes / 2U);
        const dim3 grid(static_cast<unsigned>(rows.size()) * raw_gpu_heads), block(width);
        auto* const image = static_cast<unsigned char*>(device);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, ple_raw_iq4_stage_kernel<false>, grid, block, 0, stream,
            image, w.stride, raw_gpu_heads, width);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, ple_raw_iq4_stage_kernel<true>, grid, block, 0, stream,
            image, w.stride, raw_gpu_heads, width);
        check_hip(hipGetLastError(), "PLE IQ4_NL device unpack and scatter");
        if (timing) std::fprintf(stderr, "prefill ple raw device unpack rows=%zu heads=%u\n", rows.size(), raw_gpu_heads);
    }
    bool projected = true;
    if (w.prefill) {
        // 64-row wide projections, then eight-row groups for the rest (the window path's arithmetic
        // per row). STRIX_PREFILL_PLE_WIDE=0 keeps eight-row groups; STRIX_PREFILL_PLE_WIDE_CHECK=1
        // also runs them over the wide rows and compares every projected value bitwise.
        static const bool wide = strix::envcfg::flag("STRIX_PREFILL_PLE_WIDE", true);
        static const bool check = strix::envcfg::flag("STRIX_PREFILL_PLE_WIDE_CHECK", false);
        const auto at = [&](std::uint32_t first) {
            return reinterpret_cast<const std::uint16_t*>(static_cast<std::byte*>(device) + first * w.stride);
        };
        const auto total = static_cast<std::uint32_t>(rows.size());
        std::uint32_t first = 0;
        static const bool batch = ::strix::qpf2k::flag("STRIX_PREFILL_PLE_BATCH", false, strix::EnvFlagMatch::exact);
        // The draft FP16 arithmetic exists only on the batch route. Refuse controls
        // that would silently execute or restore FP32 projections under plef16.
        if (prefill_option_enabled(PrefillOption::ple_rows_f16)) {
            if (check)
                throw std::invalid_argument("ple_rows_f16 is incompatible with STRIX_PREFILL_PLE_WIDE_CHECK=1");
            // BF16 key/value weights: one shared FP16 tall GEMM launch over every row (no wide / batch form needed).
            const bool bf16_pair = prepared[0].tensors.key.manifest->ggml_type == ple_projection::ggml_bf16 &&
                prepared[0].tensors.value.manifest->ggml_type == ple_projection::ggml_bf16;
            if (bf16_pair && w.project_rows_f16(prepared[0], at(0), total)) {
                static const bool witness = [] {
                    std::fprintf(stderr, "qpf2k ple rows f16 active: BF16 key/value on the shared FP16 tall GEMM (FAST ple_rows_f16)\n");
                    return true;
                }();
                (void)witness;
                first = total;
            } else if (bf16_pair) {
                static const bool declined = [] {
                    return strix::profile::record_decline({"ple_rows_f16", "1", "0", strix::profile::DeclineOrigin::backend, {},
                                                           "qpf2k: BF16 key/value shape or operands outside the tall GEMM plan"},
                                                          std::cerr);
                }();
                (void)declined;
            } else if (!wide || !batch || qpf2k::suppressed(qpf2k::Item::ple_batch))
                throw std::invalid_argument("ple_rows_f16 requires STRIX_PREFILL_PLE_WIDE=1 and "
                    "STRIX_PREFILL_PLE_BATCH=1 with PLE batching unsuppressed");
        }
        if (first == 0U && wide && batch && !qpf2k::suppressed(qpf2k::Item::ple_batch) &&
            total >= kPleWideRows && w.project_rows_batch(prepared[0], at(0), total / kPleWideRows)) {
            static const bool witness = [] { std::fprintf(stderr, "qpf2k ple row batch active\n"); return true; }();
            (void)witness;
            first = total / kPleWideRows * kPleWideRows;
        }
        if (wide)
            while (total - first >= kPleWideRows && w.project_rows_wide(prepared[first], at(first), first)) first += kPleWideRows;
        if (check && first) {
            const auto expanded = static_cast<std::uint64_t>(prepared[0].expanded), hidden = static_cast<std::uint64_t>(w.config.model.hidden_size);
            const auto read = [&]() {
                std::vector<float> keys(first * expanded), values(first * hidden);
                check_hip(hipMemcpyAsync(keys.data(), w.projections, keys.size() * 4U, hipMemcpyDeviceToHost, stream), "PLE check keys");
                check_hip(hipMemcpyAsync(values.data(), w.projections + w.max_rows * expanded, values.size() * 4U, hipMemcpyDeviceToHost, stream),
                    "PLE check values");
                check_hip(hipStreamSynchronize(stream), "PLE check synchronize");
                return std::pair{keys, values};
            };
            const auto wide_values = read();
            for (std::uint32_t r = 0; r < first; r += 8U) static_cast<void>(w.project_rows(prepared[r], at(r), 8U, r));
            const auto rows_values = read();
            std::size_t differ = 0;
            for (std::size_t i = 0; i < wide_values.first.size(); ++i) differ += std::memcmp(&wide_values.first[i], &rows_values.first[i], 4U) != 0;
            for (std::size_t i = 0; i < wide_values.second.size(); ++i) differ += std::memcmp(&wide_values.second[i], &rows_values.second[i], 4U) != 0;
            std::fprintf(stderr, "PLE wide check: rows %u values %zu differ %zu\n", first, wide_values.first.size() + wide_values.second.size(), differ);
        }
        for (; first < total && projected; first += 8U) {
            const auto count = std::min<std::uint32_t>(8U, total - first);
            projected = w.project_rows(prepared[first], at(first), count, first);
        }
    } else projected = w.project_rows(prepared[0], static_cast<const std::uint16_t*>(device), static_cast<std::uint32_t>(rows.size()));
    const auto expanded = prepared[0].expanded, hidden = w.config.model.hidden_size;
    // Prefill rows run the PLE tail (gate, gated value, norm, convolution) as one rows-form launch
    // sequence instead of four launches per row, with the per-row arithmetic.
    // STRIX_PREFILL_PLE_ROWS=0 keeps the per-row launches; STRIX_PREFILL_PLE_ROWS_CHECK=1 runs both
    // from the same inputs and state and compares every output and the final state bitwise.
    static const bool tail_rows = strix::envcfg::flag("STRIX_PREFILL_PLE_ROWS", true);
    static const bool tail_check = strix::envcfg::flag("STRIX_PREFILL_PLE_ROWS_CHECK", false);
    static const bool fuse_history = strix::envcfg::flag("STRIX_PREFILL_PLE_FUSED_HISTORY", false);
    PleTailRows tail{};
    if (w.prefill && projected && tail_rows && w.tail_rows(prepared, tail)) {
        const auto n = static_cast<std::uint32_t>(rows.size());
        auto* snapshot = fuse_history ? reinterpret_cast<std::uint16_t*>(w.snapshots) : nullptr;
        if (!tail_check) enqueue_ple_tail_rows(tail, hip_graph_status(), stream, snapshot);
        else {
            const auto key_bytes = static_cast<std::size_t>(n) * expanded * 4U;
            const auto in_bytes = static_cast<std::size_t>(n - 1U) * tail.input_stride * 2U + expanded * 2U;
            std::vector<std::byte> keys(key_bytes), conv(w.conv_bytes), input(in_bytes);
            const auto copy = [&](void* to, const void* from, std::size_t bytes, hipMemcpyKind kind) {
                check_hip(hipMemcpyAsync(to, from, bytes, kind, stream), "PLE rows check copy");
            };
            copy(keys.data(), tail.keys, key_bytes, hipMemcpyDeviceToHost);
            copy(conv.data(), tail.conv_state, w.conv_bytes, hipMemcpyDeviceToHost);
            copy(input.data(), tail.input, in_bytes, hipMemcpyDeviceToHost);
            check_hip(hipStreamSynchronize(stream), "PLE rows check save");
            const auto read = [&] {
                std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * expanded + w.conv_bytes / 2U);
                for (std::uint32_t r = 0; r < n; ++r)
                    copy(out.data() + static_cast<std::size_t>(r) * expanded, tail.output + static_cast<std::uint64_t>(r) * tail.output_stride,
                        expanded * 2U, hipMemcpyDeviceToHost);
                copy(out.data() + static_cast<std::size_t>(n) * expanded, tail.conv_state, w.conv_bytes, hipMemcpyDeviceToHost);
                check_hip(hipStreamSynchronize(stream), "PLE rows check read");
                return out;
            };
            enqueue_ple_tail_rows(tail, hip_graph_status(), stream, snapshot);
            const auto rows_values = read();
            copy(tail.keys, keys.data(), key_bytes, hipMemcpyHostToDevice);
            copy(tail.conv_state, conv.data(), w.conv_bytes, hipMemcpyHostToDevice);
            copy(const_cast<std::uint16_t*>(tail.input), input.data(), in_bytes, hipMemcpyHostToDevice);
            for (std::size_t r = 0; r < rows.size(); ++r)
                enqueue_ple_device(prepared[r], reinterpret_cast<std::uint16_t*>(static_cast<std::byte*>(device) + r * w.stride),
                    w.projections + r * expanded, w.projections + w.max_rows * expanded + r * hidden);
            const auto row_values = read();
            std::size_t differ = 0;
            for (std::size_t i = 0; i < rows_values.size(); ++i) differ += rows_values[i] != row_values[i];
            std::fprintf(stderr, "PLE rows check: rows %u values %zu differ %zu\n", n, rows_values.size(), differ);
        }
    } else w.enqueue_rows(prepared, device, projected);
    check_hip(hipEventRecord(w.released[w.slot], stream), "known-window PLE staging release");
    w.recorded[w.slot] = true;
    if (reclaim && !reclaim->rolling() && parallel) {
        std::vector<std::uint32_t> ids;
        const auto next = rows[0].position + rows.size();
        // The next block's size is the plan's (T, or a STRIX_QPF2K_SCHED merged/balanced partial block): stage the
        // window's capacity (clipped to the prompt); the next launch uses its first rows.size() rows.
        if (const auto staged = reclaim->stage_rows(next, w.max_rows, ids)) {
            auto& st = w.stage;
            st.raw = false; st.first = next; st.rows = staged; st.slot = w.slot ^ 1U; st.heads = reclaim->heads();
            st.row_ids = std::move(ids); st.error = nullptr; st.ns = 0; st.majflt = 0; st.active = true;
            st.row_bytes = contract.row_bytes; st.table_runtime = prepared[0].tensors.table.runtime;
            const bool tracked_stage = reclaim->rolling();
            if (tracked_stage) reclaim->stage_begin();
            try { st.thread = std::thread([&st, destination = w.staging[st.slot], released = w.released[st.slot],
                                     wait = w.recorded[st.slot], stride = w.stride, row_bytes = contract.row_bytes,
                                     table = prepared[0].tensors.table, reclaim, tracked_stage] {
                const ple_reclaim::DirectReadScope read_scope(tracked_stage);
                try {
                    const auto t0 = std::chrono::steady_clock::now();
                    // The slot was last read by the previous block's PLE launches.
                    if (wait) check_hip(hipEventSynchronize(released), "known-window PLE staged slot reuse");
                    if (reclaim->rolling()) {
                        reclaim->gather_range(st.first, st.rows, [&](auto first, auto count) {
                            const auto offset = first - st.first;
                            gather_staged_rows(destination + offset * stride, stride, first,
                                std::span<const std::uint32_t>(st.row_ids).subspan(offset * st.heads, count * st.heads),
                                st.heads, row_bytes, table, &st.majflt);
                        });
                    } else gather_staged_rows(destination, stride, st.first, st.row_ids, st.heads, row_bytes, table, &st.majflt);
                    st.ns = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                } catch (...) { st.error = std::current_exception(); }
                if (tracked_stage) reclaim->stage_end(st.error);
            }); } catch (...) {
                if (tracked_stage) reclaim->stage_end(std::current_exception());
                throw;
            }
        }
    }
    w.rows = static_cast<std::uint32_t>(rows.size());
    w.conv_address = prepared[0].conv_state.address; w.ngram_address = prepared[0].ngram_state.address;
    if (w.prefill) {
        // Every prefill row is kept: the convolution state already is the last row's; publish its history.
        const auto& hash = w.hashes[rows.size() - 1U];
        std::memcpy(reinterpret_cast<void*>(w.ngram_address), hash.next_context.data(),
            static_cast<std::size_t>(hash.context_count) * sizeof(std::uint32_t));
        ple_window_warm::register_history(hash);
        w.rows = 0;
    } else ple_window_warm::register_source(source_turn, *prepared[0].tensors.table.runtime, contract);
}

void HipPleKnownWindow::commit(std::uint32_t n_keep, void* stream) {
    if (impl_->prefill) throw std::logic_error("prefill PLE rows publish their history in launch()");
    auto& w = *impl_;
    if (!w.rows || !n_keep || n_keep > w.rows) throw std::invalid_argument("known-window PLE commit outside the last window");
    if (n_keep < w.rows)
        check_hip(hipMemcpyAsync(reinterpret_cast<void*>(w.conv_address), w.snapshots + (n_keep - 1U) * w.conv_bytes,
            w.conv_bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream)), "known-window PLE convolution commit");
    const auto& hash = w.hashes[n_keep - 1U];
    std::memcpy(reinterpret_cast<void*>(w.ngram_address), hash.next_context.data(),
        static_cast<std::size_t>(hash.context_count) * sizeof(std::uint32_t));
    ple_window_warm::register_history(hash);
    w.rows = 0;
}

}  // namespace strix
