#pragma once

#include "strix/env_flags.hpp"
#include "strix/execution_binding.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/hip_host_upload_backend.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/model_contract.hpp"
#include "strix/ple_device_gather.hpp"
#include "strix/ple_embedding_lookup.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace strix {

struct ExecutionRuntimeResources;

struct HipPleDeviceGatherStats {
    std::uint64_t forks = 0, joins = 0;      // Layer-0 overlap pairs recorded (at capture)
    std::uint64_t inline_gathers = 0;        // device gathers recorded on the main stream
    std::uint64_t cache_resets = 0;          // table rebinds that emptied the hot row cache
    std::uint64_t cache_slots = 0, cache_bytes = 0;
    // The bound table is gathered through the cache (false without slots and for a BF16 table, whose rows
    // already are the gathered bytes): only then do the device counters advance.
    bool cache_active = false;
    std::uint32_t cache_hits = 0, cache_misses = 0;  // device counters, one per head and replay, modulo 2^32
};

// Device PLE lookup of one execution owner (captured path): the n-gram hash and the row gather run in
// kernels over a resident BF16, Q8_0, Q5_1 or IQ4_NL table, through a direct-mapped hot row cache
// (strix/ple_device_gather.hpp), reading the token, the position and the n-gram history from device memory.
//
// Layer-0 overlap: fork() records an event on the main stream at step entry, lets an auxiliary stream wait
// for it and run hash + gather + cache fill into owner-held staging rows, and records the join event; the
// PLE step later makes the main stream wait for that event and projects from the staging rows. Both
// dependencies are stream events (hipEventRecord / hipStreamWaitEvent), so they are edges of the captured
// graph and no host synchronisation is involved. Without a fork the PLE step records the same kernels on
// the main stream. The gathered bits are those of the incumbent captured gather and of the host lookup.
// fork() fails closed: unless the auxiliary stream entered the main stream's capture, nothing is recorded on
// it and the call throws (a gather outside the capture would run once, at capture time, on stale inputs).
//
// Ownership. One owner serves ONE execution stream: its staging rows, events, auxiliary stream and cache are
// shared by every graph captured through it, and the cache's probe-then-fill order is a stream order. The
// first fork or inline gather binds the stream; another stream is refused until release_stream(), which the
// graph owner calls when it has drained and destroyed that stream's graphs. Captured graphs hold nodes that
// refer to this owner's events and buffers, so graph executables are destroyed before the owner (a graph
// keeps its launcher catalog, which owns the bundle and this owner, alive for that reason).
//
// Failed capture. After a capture that failed with a fork recorded, the capture's owner first ends the
// capture and then calls reset(). If the auxiliary stream is still inside a capture then, the owner is
// quarantined: prepare(), fork() and the captured PLE step refuse it until the stream is out.
//
// The eager (uncaptured) PLE step never uses this owner: it keeps the host lookup and upload.
class HipPleDeviceGather {
public:
    // hot_cache_bytes: budget of the hot row cache; zero, or a budget below one gather's rows, runs without it.
    HipPleDeviceGather(const ModelContract& model, std::uint64_t hot_cache_bytes);
    ~HipPleDeviceGather();
    HipPleDeviceGather(const HipPleDeviceGather&) = delete;
    HipPleDeviceGather& operator=(const HipPleDeviceGather&) = delete;

    // Bind the resident n-gram table of `resources` (admission, and an empty cache when the table changed).
    // Synchronous device work: call before the capture begins, with this owner's streams idle. A capture
    // whose table is not the bound one runs the incumbent gather (no cache, no fork).
    void prepare(const ExecutionRuntimeResources& resources);
    // True when prepare() bound exactly this table binding.
    [[nodiscard]] bool prepared_for(const ExecutionRuntimeResources& resources) const;
    // Fork inside the capture scope (current_hip_launch_context()), before the first step of the token.
    // Throws "device PLE fork did not join the graph capture" when the auxiliary stream stayed outside.
    void fork(const ExecutionRuntimeResources& resources);
    [[nodiscard]] bool forked() const noexcept;
    // Forget an unjoined fork after a failed capture; call after that capture was ended. Returns usable():
    // false when the auxiliary stream is still inside a capture (the owner is then quarantined).
    bool reset() noexcept;
    // A failed capture on `stream` (a hipStream_t) that its end call left open because the auxiliary stream
    // is still an unjoined part of it: record the join edge (auxiliary event, wait on `stream`) so that the
    // next end call is a joined one. The graph is discarded by the caller and nothing executes. No-op (true)
    // when the auxiliary stream is in no capture; false when an edge could not be recorded.
    bool join_failed_capture(void* stream) noexcept;
    [[nodiscard]] bool usable() const noexcept;
    // The graphs recorded on `stream` (a hipStream_t) are destroyed: another stream may bind. No-op for a
    // stream this owner is not bound to.
    void release_stream(void* stream) noexcept;
    // Blocking read of the device counters; call with this owner's streams idle.
    [[nodiscard]] HipPleDeviceGatherStats stats() const;

private:
    struct Impl;
    friend struct HipPleDeviceGatherAccess;  // the launcher (src/hip_ple_launcher.hip)
    std::unique_ptr<Impl> impl_;
};

// Switches of the device PLE mode (EXACT schedule changes, default off; read once per process).
// STRIX_PLE_DEVICE=1: a captured serial graph whose owner carries the host lookup runs its PLE step on the
// device (hot row cache, device-resident n-gram history); the host lookup stays the eager fallback.
[[nodiscard]] inline bool ple_device_mode_enabled() {
    static const bool enabled = envcfg::flag("STRIX_PLE_DEVICE", false, EnvFlagMatch::exact);
    return enabled;
}
// STRIX_PLE_L0_OVERLAP=1 (with STRIX_PLE_DEVICE=1): the device gather is forked at graph entry and joined
// before the PLE step, so it overlaps the layers in between.
[[nodiscard]] inline bool ple_l0_overlap_enabled() {
    static const bool enabled = envcfg::flag("STRIX_PLE_L0_OVERLAP", false, EnvFlagMatch::exact);
    return enabled;
}
// STRIX_PLE_DEVICE_CACHE_MB: budget of the hot row cache in MiB (default 64; 0 = no cache).
[[nodiscard]] inline std::uint64_t ple_device_hot_cache_bytes() {
    static const auto megabytes = envcfg::number<std::uint32_t>("STRIX_PLE_DEVICE_CACHE_MB",
        static_cast<std::uint32_t>(ple_device::kDefaultHotCacheBytes >> 20U), 0U, 65536U);
    return std::uint64_t{megabytes} << 20U;
}

struct HipPleLauncherConfig {
    ModelContract model =
        ModelContract::qwen38_flash_next();
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    // Storage of the HC streams the PLE step reads and updates when it differs from `activation`
    // (HipResidualPrecision::streams). Unset = `activation`.
    std::optional<HipActivationStorage> stream_activation;
    // Default keeps the existing synchronous copy and creates no upload pool.
    // Opt-in bundles require this fixed additional pinned-host admission budget.
    static constexpr std::uint64_t owned_event_upload_maximum_bytes =
        PleHistoryHashContract::maximum_heads * 512;
    bool enable_owned_event_upload = false;
    // Captured path uses a resident BF16, Q8_0, Q5_1 or IQ4_NL table (ple_resident_row_bytes) and stable
    // device n-gram IO.
    // File-backed lookup and event-upload paths remain eager only.
    bool enable_resident_graph = false;
    // An injected pool is an explicit alternative and outlives the launcher.
    HostUploadPool* upload_pool = nullptr;
    // Device PLE mode of the captured path (requires enable_resident_graph): the bundle owns a
    // HipPleDeviceGather with this hot row cache budget. Off keeps the incumbent captured gather.
    bool enable_device_gather = false;
    std::uint64_t device_hot_cache_bytes = ple_device::kDefaultHotCacheBytes;
    // An injected owner is an explicit alternative and outlives the launcher.
    HipPleDeviceGather* device_gather = nullptr;
};

void register_hip_ple_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipPleLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_ple_launcher(
    std::string kernel_id,
    HipPleLauncherConfig* config);

class HipPleLauncherBundle {
public:
    explicit HipPleLauncherBundle(
        HipPleLauncherConfig config);
    ~HipPleLauncherBundle();

    HipPleLauncherBundle(
        const HipPleLauncherBundle&) = delete;
    HipPleLauncherBundle& operator=(
        const HipPleLauncherBundle&) = delete;
    HipPleLauncherBundle(
        HipPleLauncherBundle&&) = delete;
    HipPleLauncherBundle& operator=(
        HipPleLauncherBundle&&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry);

    [[nodiscard]] std::uint64_t owned_upload_admission_bytes() const noexcept {
        return uploads_ ? HipPleLauncherConfig::owned_event_upload_maximum_bytes : 0;
    }

    // The device PLE owner this bundle's launcher uses under capture; null in the incumbent mode.
    [[nodiscard]] HipPleDeviceGather* device_gather() const noexcept { return config_.device_gather; }
    [[nodiscard]] const HipPleLauncherConfig& config() const noexcept { return config_; }

private:
    struct OwnedUploads;
    std::unique_ptr<OwnedUploads> uploads_;
    std::unique_ptr<HipPleDeviceGather> device_;
    HipPleLauncherConfig config_;
};

// Known-window PLE for T consecutive rows. The tokens of a verify window are known before it
// starts, so every row's n-gram lookup is resolved on the host into pinned staging that the GPU
// reads in place (unified memory: no copy and no synchronisation inside the window). The host
// n-gram history is not advanced by launch(); the PLE convolution state after each row is kept,
// and commit(n_keep) restores row n_keep-1's convolution state and publishes its history.
class HipPleKnownWindow {
public:
    // prefill: up to known_prefill_max_rows rows that are always all kept; launch() publishes the last row's
    // history itself and keeps no convolution snapshots (commit() is not used).
    HipPleKnownWindow(const ModelContract& model, HipActivationStorage activation, std::uint32_t max_rows,
        bool prefill = false, const ExecutionRuntimeResources* prime_resources = nullptr);
    ~HipPleKnownWindow();
    HipPleKnownWindow(const HipPleKnownWindow&) = delete;
    HipPleKnownWindow& operator=(const HipPleKnownWindow&) = delete;
    void preflight(std::span<const ExecutionDispatchContext> rows) const;
    // Stage a successor before its predecessor launches; an occupied stage is
    // retained until its slot is selected. Never used for reclaim windows.
    bool stage_serve(std::span<const ExecutionDispatchContext> rows, bool current);
    // tokens (verify windows only): the rows' input tokens when the row contexts carry placeholders, i.e. a
    // resident window whose drafts were produced on the device (one token per row). Empty: the contexts' own.
    void launch(std::span<const ExecutionDispatchContext> rows, std::span<const std::uint32_t> tokens = {});
    // Retained verification: stage the live history and lookup before
    // recording or replay. Every execution retires before the next stage.
    void stage_verify(std::span<const ExecutionDispatchContext>, std::span<const std::uint32_t>);
    void enqueue_staged_verify() const;
    // Enqueues on `stream` (a hipStream_t); the host history is written immediately.
    void commit(std::uint32_t n_keep, void* stream);
    [[nodiscard]] std::uint32_t last_rows() const noexcept;
private:
    void launch_impl(std::span<const ExecutionDispatchContext>, std::span<const std::uint32_t>, bool stage_only);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace testing {
// Device PLE hash + gather of one input row against a resident table of GGML type 30 (BF16), 8 (Q8_0),
// 7 (Q5_1) or 20 (IQ4_NL). These kernels are recorded by the captured PLE step. token, position, previous
// (ngram - 1 ids), gathered
// (head_count x head_dim BF16) and status are device addresses. A null cache runs the incumbent captured
// gather; otherwise the gather probes and then fills the given hot row cache arrays
// (ple_device::hot_cache_layout: tags[slots] zeroed by the caller, rows[slots * head_dim], row_ids[32],
// stats[2] = hits, misses). No-model bit-exactness fixture.
struct DevicePleGatherCache {
    std::uint64_t* tags;
    std::uint16_t* rows;
    std::uint64_t* row_ids;
    std::uint32_t* stats;
    std::uint32_t shift;
};
void enqueue_device_ple_gather(const PleHistoryHashContract& contract, std::uint32_t table_ggml_type,
    const void* table, const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous,
    std::uint16_t* gathered, std::uint32_t vocabulary, std::uint64_t context, std::uint32_t* status,
    const DevicePleGatherCache* cache, void* stream);
// Fixture only: every later HipPleDeviceGather::fork records a spin kernel of `iterations` steps on the
// auxiliary stream ahead of the gather (0 = none, the default). A slow auxiliary branch makes a replay that
// does not wait for the join read staging rows the gather has not stored yet.
void set_device_ple_fork_delay(std::uint32_t iterations);
void invalidate_ple_projection_weights();
// Projection transaction fixture: mode 0 = original, 1 = request panel reuse,
// -1 = actual cached environment switch. Returns whether complete groups reused
// the panel. Original batch/lane admissions and narrow row remainders still apply.
bool enqueue_ple_projection_pair(int mode, const std::uint16_t* input, const void* key_weights,
    const void* value_weights, std::uint32_t width, std::uint32_t key_outputs, std::uint32_t value_outputs,
    std::uint32_t rows, std::uint32_t input_stride, float* keys, std::uint32_t key_stride,
    float* values, std::uint32_t value_stride, void* stream);
// Raw PLE Q8 projection (generic block-per-row or the wave8 kernel with the same
// 256-leaf summation tree); width % 32 == 0 for wave8. Bit-exactness fixture only.
void enqueue_ple_q8_weight_projection(bool wave8,const std::uint16_t* input,const void* q8,std::uint32_t input_width,
    std::uint32_t output_width,float* output,void* stream);
// Raw PLE BF16 projection of rows inputs (input_stride elements apart; 16-byte aligned rows,
// input_width % 8 == 0) to rows x output_width FP32 (row stride output_width). rows_form binds the
// launcher's BF16 rows shapes (wide groups of 64 rows, then groups of up to 8 rows); otherwise one
// launch_projection_by_kind per row (the production per-row path). Bit-exactness fixture only.
void enqueue_ple_bf16_projection_rows(bool rows_form, const std::uint16_t* input, std::uint32_t input_stride,
    const void* bf16, std::uint32_t input_width, std::uint32_t output_width, std::uint32_t rows, float* output, void* stream);
// PLE tail (key/query gate, gated value, grouped norm, causal convolution and residual) of `rows`
// consecutive rows. keys: rows x hidden*hc FP32 (overwritten); values: rows x hidden FP32; input and
// output: rows of hidden*hc BF16 at their element strides; conv_state: hidden*hc x history BF16,
// advanced by all rows; norms and convolution F32, or BF16 when bf16_weights. rows_form selects
// the prefill rows kernels, otherwise the per-row kernels run row by row. scratch: rows*hc +
// 2*hidden*hc floats. A non-null history_snapshot is a separate hidden*hc x
// history BF16 buffer used to test the fused rows-form commit.
void enqueue_ple_tail(bool rows_form,float* keys,const float* values,const std::uint16_t* input,std::uint32_t input_stride,
    std::uint16_t* output,std::uint32_t output_stride,std::uint16_t* conv_state,const void* norm_key,const void* norm_query,
    const void* norm_conv,const void* conv,bool bf16_weights,std::uint32_t rows,std::uint32_t hidden_size,std::uint32_t hc_count,
    std::uint32_t kernel_size,std::uint32_t ngram_size,float epsilon,float* scratch,void* stream, bool fuse_value_norm = false,
    std::uint16_t* history_snapshot = nullptr);
}
}  // namespace strix
