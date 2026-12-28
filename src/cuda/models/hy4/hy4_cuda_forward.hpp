#pragma once
// Hy4 / Hy4.1 42-layer CUDA forward engine (model-owned host/runtime orchestration — zero __global__ kernels).
//
// Wires together:
//   - Hy4CudaForwardScaffold (hy4_cuda_loader.hpp): streaming 42L resident weights (int4_g128 + Q8_0 + BF16 + F32)
//     and out-of-core Windows/Linux Engram RowReader (PR-3 dynamic RAM CLOCK cache).
//   - Shared CUDA core kernels (src/cuda/core/):
//       * int4_g128.{cuh,cu}       (R=1 decode, R=2..8 verify union, R=9..2048 grouped prefill + parallel CSR)
//       * hc_collapse_rms.{cuh,cu} (fused 4-stream HC mix_partial + mix_final + collapse + RMSNorm + expand)
//       * engram_row_prep.{cuh,cu} (BF16/i8/E4M3 head_rms_bf16 + normalized_bf16 4-stream injection)
//       * mla_ops.{cuh,cu}         (absorbed MLA + sinks + sliding/indexed + compressed group indexer + Q8 GEMV + router)
//       * dense/dense.cu, dense_mma.cu (BF16 LM head, BF16 routers, MMA1 Tensor Core Q8_0/BF16 prefill, argmax)

#include "cuda/models/hy4/hy4_cuda_loader.hpp"
#include "strix/exec/prefill_operand.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/vision/image_prompt.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::hy4::cuda_backend {

inline constexpr std::uint32_t kMaxChunkRows = 2048U;

struct ForwardOptions {
    LoaderOptions loader{};
    std::uint32_t context = 4096U;
    std::uint32_t max_chunk_rows = 0U;    // Prefill chunk ceiling: 0 = auto from free physical VRAM (up to 2048), else clamped to 1..2048
    std::uint32_t slots = 1U;             // Concurrent KV/indexer slots (default 1 preserves C1 behavior & CUDA Graphs)
    bool enable_engram = true;
    bool engram_direct_io = true;
    unsigned engram_threads = 16U;
    std::optional<std::uint64_t> engram_cache_bytes;
    bool timing = false;
    bool q8_prefill_mma1 = true;          // Use Tensor Core MMA1 for Q8_0 linears & BF16 router (rows >= 1 for 0-ULP R=1..8 parity; rollback: --no-mma1 / STRIX_HY4_CUDA_MMA1_R2=0)
    bool enable_cuda_graphs = true;       // Whole-span d_pos0 / segmented CUDA Graphs for R=1..8 decode/verify, cohort decode & DFly2 block steps
    bool dfly_lm_head_mma1 = true;        // Use BF16 MMA1 for DFly2 base LM head when k >= 2 (default ON; rollback: --no-dfly-mma1 / --no-mma1)
    ::strix::exec::PrefillTier prefill_tier = ::strix::exec::PrefillTier::exact;  // Prefill operand tier (exact keeps bit-changing IMMA off by default; fast/turbo admits tall-prefill IMMA)
};

using Hy4CudaOptions = ForwardOptions;

struct StepTimingMs {
    double embed = 0.0;
    double engram_io = 0.0;
    double engram_gpu = 0.0;
    double attention = 0.0;
    double attn_proj = 0.0;
    double attn_head_q8 = 0.0;
    double attn_mla = 0.0;
    double ffn = 0.0;
    double ffn_moe = 0.0;
    double ffn_dense = 0.0;
    double head = 0.0;
    double total = 0.0;
};

struct MemoryUsageSnapshot {
    bool nvml_available = false;
    std::uint64_t nvml_used_bytes = 0;
    std::uint64_t nvml_free_bytes = 0;
    std::uint64_t nvml_total_bytes = 0;
    std::uint64_t kv_cache_bytes = 0;
    std::uint64_t workspace_bytes = 0;
    std::uint64_t host_rss_bytes = 0;
    std::uint64_t host_peak_rss_bytes = 0;
};

// Optional DFly2 LC modes. Supply both host outputs [k] for full-vocab top-2,
// or device IDs [k, count] for BF16-head FP32 rescoring (1..64 candidates per slot).
struct DflyLcOptions {
    std::uint32_t* second = nullptr;
    float* gap = nullptr;
    const std::uint32_t* device_ids = nullptr;
    std::uint32_t count = 0;
};

class Hy4CudaForward {
public:
    explicit Hy4CudaForward(const ForwardOptions& options);
    ~Hy4CudaForward();
    Hy4CudaForward(const Hy4CudaForward&) = delete;
    Hy4CudaForward& operator=(const Hy4CudaForward&) = delete;

    // Resets all slots' sequence positions and token histories to 0 (caches are overwritten on next pass).
    void reset() noexcept;

    // Resets a single slot's sequence position, token history, and any bound image plan to 0.
    void reset_slot(std::uint32_t slot);

    // Multimodal image prompt binding for a slot (0..slots()-1):
    // uploads the BF16 image rows and builds KV-aligned M-RoPE cos/sin prefixes for [0, plan.override_until(4))
    // (attention Q/K and indexer Q/group-keys). An empty plan clears any prior binding. Text-only slots stay null
    // and execute the bit-identical native embedding, 1D RoPE, and CUDA Graph paths.
    void bind_slot_image(std::uint32_t slot, const ::strix::vision::ImagePromptPlan& plan,
                         const std::array<std::uint8_t, 32>& axis);
    void clear_slot_image(std::uint32_t slot);
    [[nodiscard]] bool has_slot_image(std::uint32_t slot) const noexcept;

    // Advances slot 0 by one token, returning FP32 logits [vocab].
    const std::vector<float>& step(std::uint32_t token);

    // Advances slot 0 by one token and returns the greedy argmax token ID (no logits D2H copy).
    std::uint32_t step_greedy(std::uint32_t token);

    // Rolls back the most recent single-token step/step_greedy on slot 0 (used by spec::probe_verify_step).
    void rewind();

    // Runs a multi-row verify/batch pass of R tokens (1 <= R <= min(max_chunk_rows, 16)) on slot 0 at [pos .. pos + R - 1].
    // Uses R=1 decode, R=2..8 verify expert union, or R=9..16 grouped prefill automatically.
    // Note: does NOT advance pos_ until commit_rows(k) is called (allowing speculative rollback).
    void forward_rows(std::span<const std::uint32_t> tokens, bool fetch_logits = false);
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const noexcept;
    [[nodiscard]] const std::vector<float>& rows_logits() const noexcept;
    [[nodiscard]] const float* rows_hidden() const noexcept;
    void commit_rows(std::uint32_t accepted);

    // Prefills an arbitrary prompt into slot 0 in chunks of up to `chunk_rows` (0 = options.max_chunk_rows),
    // projecting the final prompt token through the LM head. Returns greedy next token ID
    // (and populates last_logits() if `fetch_last_logits` is true).
    std::uint32_t prefill(std::span<const std::uint32_t> prompt,
                          std::uint32_t chunk_rows = 0U,
                          bool fetch_last_logits = false);

    // Prefills an arbitrary prompt into `slot` (0 <= slot < slots()) in chunks of up to `chunk_rows`.
    std::uint32_t prefill_slot(std::uint32_t slot,
                               std::span<const std::uint32_t> prompt,
                               std::uint32_t chunk_rows = 0U,
                               bool fetch_last_logits = false);

    // Batched multi-slot decode: runs one decode step across all N active slots in a single forward pass
    // (reading trunk weights ONCE across all N slots). `slot_ids` must contain distinct valid slots with no
    // pending uncommitted forward_rows. Advances each active slot's position by 1 and returns greedy next
    // token IDs [N] (populating last_logits() with [N * vocab] floats if `fetch_logits` is true).
    std::span<const std::uint32_t> forward_cohort(std::span<const std::uint32_t> slot_ids,
                                                  std::span<const std::uint32_t> token_ids,
                                                  bool fetch_logits = false);

    // ---- DFly2 v4.1 Parallel Block Drafter interface ----
    [[nodiscard]] bool has_dfly() const noexcept;
    [[nodiscard]] bool dfly_confidence() const noexcept;
    [[nodiscard]] ::strix::spec::BlockPolicy dfly_policy() const;
    [[nodiscard]] bool dfly_room(std::uint64_t p, std::uint32_t R) const noexcept;
    void dfly_hidden(const float* device_row, std::uint32_t position);
    void dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out,
                    float* confidence = nullptr, std::span<const std::uint32_t> prefix = {}, DflyLcOptions lc = {});
    [[nodiscard]] std::uint64_t dfly_blocks() const noexcept;
    [[nodiscard]] double dfly_ms() const noexcept;
    void reset_dfly_stats() noexcept;
    [[nodiscard]] std::string dfly_summary_line() const;

    [[nodiscard]] const std::vector<float>& last_logits() const noexcept;
    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] std::uint32_t active_layers() const noexcept;
    [[nodiscard]] std::uint32_t slots() const noexcept;
    [[nodiscard]] std::uint32_t max_chunk_rows() const noexcept;
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] std::uint32_t position(std::uint32_t slot) const;
    [[nodiscard]] std::uint32_t context() const noexcept;
    [[nodiscard]] const std::vector<std::uint32_t>& token_history() const noexcept;
    [[nodiscard]] const std::vector<std::uint32_t>& token_history(std::uint32_t slot) const;
    [[nodiscard]] const Hy4CudaForwardScaffold& scaffold() const noexcept;
    [[nodiscard]] bool screened_head_active() const noexcept;
    [[nodiscard]] bool r1_dp4a_active() const noexcept;
    [[nodiscard]] bool mma1_r2_active() const noexcept;
    [[nodiscard]] bool fused_hc_expand_active() const noexcept;
    [[nodiscard]] double graph_capture_ms() const noexcept;
    [[nodiscard]] bool whole_graphs_active() const noexcept;
    [[nodiscard]] bool dfly_int4_head_active() const noexcept;
    [[nodiscard]] bool moe_fused_gate_up_active() const noexcept;
    [[nodiscard]] ::strix::exec::PrefillTier prefill_tier() const noexcept;
    [[nodiscard]] const ::strix::exec::PrefillOperandPolicy& prefill_policy() const noexcept;
    [[nodiscard]] bool prefill_imma_active() const noexcept;
    [[nodiscard]] bool prefill_q8_imma_active() const noexcept;
    [[nodiscard]] bool prefill_q8_split_pack_active() const noexcept;
    [[nodiscard]] std::size_t q8_split_pack_tensors() const noexcept;
    void set_prefill_imma(bool on) noexcept;
    [[nodiscard]] bool parallel_csr_active() const noexcept;
    [[nodiscard]] std::uint32_t csr_max_blocks() const noexcept;
    [[nodiscard]] const StepTimingMs& last_timing() const noexcept;
    void set_timing(bool on) noexcept;
    [[nodiscard]] MemoryUsageSnapshot query_memory_usage() const;
    [[nodiscard]] std::optional<engram::ReaderStats> engram_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::hy4::cuda_backend
