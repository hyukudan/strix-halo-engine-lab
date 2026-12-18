#pragma once
#include <span>

#include "strix/execution_binding.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/graph_inputs.hpp"
#include "strix/core/mtp_draft_launchers.hpp"

#include <cstdint>
#include <string>

namespace strix {

struct HipEmbeddingLauncherConfig {
    std::uint32_t hidden_size = 0;
    HipActivationStorage output =
        HipActivationStorage::bf16;
    bool enable_device_graph_inputs = false;
};

// Experimental C1 device-input gather. All allocations must remain owned and
// unchanged through stream completion. status is overwritten on every launch:
// 0=valid, 1=token out of range, 2=position out of range (flags may combine).
// This separate API does not promote the existing eager whole-model launcher.
void launch_hip_graph_embedding(
    const HipEmbeddingLauncherConfig& config, std::uint32_t ggml_type,
    const RuntimeTensorBinding& weights, std::uint32_t vocabulary_size,
    std::uint64_t context_tokens, const GraphDynamicArguments& arguments,
    const ExecutionBufferAddress& output, const ExecutionMemoryBinding& status,
    void* stream);

void register_hip_embedding_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipEmbeddingLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_embedding_launcher(
    std::string kernel_id,
    HipEmbeddingLauncherConfig* config);

class HipEmbeddingLauncherBundle {
public:
    explicit HipEmbeddingLauncherBundle(
        HipEmbeddingLauncherConfig config)
        : config_(config) {}

    HipEmbeddingLauncherBundle(
        const HipEmbeddingLauncherBundle&) = delete;
    HipEmbeddingLauncherBundle& operator=(
        const HipEmbeddingLauncherBundle&) = delete;

    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry);

private:
    HipEmbeddingLauncherConfig config_;
};

// Native MTP entry points: declared by the speculation layer (strix/core/mtp_launchers.hpp).

// Framework-free row gather over the same kernels (for an engine adapter that owns its pointers): one GGML table on
// the device (F32 / F16 / BF16 / Q8_0 / IQ4_XS / K / GSQ kinds, row_width values per row, vocabulary_size rows).
struct HipEmbeddingTable {
    const void* weights = nullptr;
    std::uint32_t ggml_type = 0, row_width = 0, vocabulary_size = 0;
};
// Output row t (pitch elements after row t-1) = the decoded table row of host id ids[t]; any count (launches of up
// to 256 rows). An id >= vocabulary_size throws before anything is enqueued. FP32 stores the decoded value, BF16
// rounds it to nearest even, exactly as launch_hip_graph_embedding stores it.
void launch_hip_embedding_rows(const HipEmbeddingTable& table, HipActivationStorage output,
    std::span<const std::uint32_t> ids, void* out, std::uint64_t pitch, void* stream);
// One row for a token word on the device (sync-free decode chain); an out-of-vocabulary word reads row 0 (the
// device-token rule of launch_hip_mtp_embedding_device: its producer rejects it).
void launch_hip_embedding_device_row(const HipEmbeddingTable& table, HipActivationStorage output,
    const std::uint32_t* device_id, void* out, void* stream);
// Gather `count` rows indexed by device_ids[0..count) directly on device (no host copy or sync).
// Out-of-vocabulary words follow the single-row rule (clamp to row 0).
void launch_hip_embedding_device_rows(const HipEmbeddingTable& table, HipActivationStorage output,
    const std::uint32_t* device_ids, std::uint32_t count, void* out, std::uint64_t pitch, void* stream);

// Image rows splice of the embedding stage (shared by every family; the CUDA form is strix/cuda/image_rows.hpp): while
// a scope lives on this thread, the token-embedding launches of the compiled execution replace the looked-up row of
// every position p inside a span [first_position, first_position + count) with provided row row + p - first_position
// (device BF16 [rows][width], exact in both output storages). Each replaced position must carry `token` (the family's
// image id). Spans ascend and do not overlap. Eager only: a graph-captured embedding refuses the scope. Text-only runs
// never open one, and their launches are unchanged.
struct HipEmbedRowsSpan {
    std::uint64_t first_position = 0;
    std::uint32_t count = 0;
    std::uint64_t row = 0;
};
struct HipEmbedRowsOverride {
    const std::uint16_t* rows = nullptr;
    const HipEmbedRowsSpan* spans = nullptr;
    std::uint32_t span_count = 0, width = 0, token = 0;
};
class ScopedHipEmbedRows {
public:
    explicit ScopedHipEmbedRows(const HipEmbedRowsOverride& rows);
    ~ScopedHipEmbedRows();
    ScopedHipEmbedRows(const ScopedHipEmbedRows&) = delete;
    ScopedHipEmbedRows& operator=(const ScopedHipEmbedRows&) = delete;
};

}  // namespace strix
