#pragma once
// Hy4 / Hy4.1 CUDA backend host, streaming weight loader, VRAM budget, and forward scaffold.
//
// Reuses:
//   - strix::hy4::TensorSource / PackTensorSource (src/hy4/tensor_source.cpp) for streaming native
//     68 B/group INT4 g128 routed experts + Q8_0 dense linears + BF16/F32 embeddings/norms/HC/router.
//   - strix::hy4::load_hf_checkpoint_assets (src/hy4/hf_assets.cpp) for HF config / chat dialect / EOS metadata.
//   - strix::hy4::dfly::build_pack (src/hy4/ref/hy4_dfly_pack.cpp) for DFly2 v4.0 / v4.1 sidecar packing.
//   - strix::engram::RowReader (src/engram/row_reader.cpp) for Windows FILE_FLAG_NO_BUFFERING / Linux O_DIRECT
//     out-of-core BF16 Engram shards with PR-3 dynamic host-RAM CLOCK payload cache sizing.
//
// Layering: model-owned host/runtime orchestration only (no __global__ kernels here; device kernels live in
// src/cuda/core/, including pr/neon-hy4-cuda-kernels' int4_g128.cuh).

#include "hy4/ref/hy4_dfly_pack.hpp"
#include "hy4/ref/hy4_dfly_ref.hpp"
#include "hy4/ref/hy4_host_ref.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix::hy4::cuda_backend {

// 256-byte aligned device slab arena: minimizes cudaMalloc overhead and WDDM/driver fragmentation
// across ~1,100+ Hy4.1 + DFly2 tensors while guaranteeing aligned addresses for TMA / vectorized loads.
class DeviceArena {
public:
    DeviceArena() = default;
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&& other) noexcept;
    DeviceArena& operator=(DeviceArena&& other) noexcept;

    struct Reservation {
        std::size_t slab_index = 0;
        std::uint64_t offset = 0;
        std::uint64_t byte_size = 0;
    };

    // Plans slab layout for a list of tensor sizes without allocating yet.
    // Returns one Reservation per input size; call commit() to allocate device slabs.
    [[nodiscard]] std::vector<Reservation> plan(const std::vector<std::uint64_t>& sizes,
                                                std::uint64_t max_slab_bytes = 2ULL << 30U,
                                                std::uint64_t align_bytes = 256ULL);

    // Allocates all planned slabs via cudaMalloc on the currently active CUDA device.
    void commit();

    // Resolves a Reservation into a device pointer after commit().
    [[nodiscard]] void* resolve(const Reservation& res) const noexcept;

    // Releases all device slabs.
    void release() noexcept;

    [[nodiscard]] std::uint64_t requested_bytes() const noexcept { return requested_bytes_; }
    [[nodiscard]] std::uint64_t allocated_bytes() const noexcept { return allocated_bytes_; }
    [[nodiscard]] std::size_t slab_count() const noexcept { return slabs_.size(); }

private:
    struct Slab {
        void* ptr = nullptr;
        std::uint64_t bytes = 0;
    };
    std::vector<Slab> slabs_;
    std::uint64_t requested_bytes_ = 0;
    std::uint64_t allocated_bytes_ = 0;
};

struct DeviceTensor {
    std::string name;
    void* data = nullptr;
    TensorEncoding encoding = TensorEncoding::ggml_raw;
    std::uint32_t ggml_type = 0;
    std::vector<std::uint64_t> dims;
    std::uint64_t byte_size = 0;
    const void* nvfp4_data = nullptr;
    float nvfp4_scale = 1.0f;
    std::uint32_t nvfp4_splits = 0;  // Fixed at load for workspace sizing and dispatch.
};

// Direct device pointer bindings for global trunk tensors.
struct Hy4CudaGlobalWeights {
    const DeviceTensor* token_embd = nullptr;       // BF16 {hidden, vocab}
    const DeviceTensor* output = nullptr;           // BF16 {hidden, vocab}
    const DeviceTensor* output_norm = nullptr;      // F32  {hidden}
    const DeviceTensor* output_hc_fn = nullptr;     // F32  {4*hidden, 4}
    const DeviceTensor* output_hc_base = nullptr;   // F32  {4}
    const DeviceTensor* output_hc_scale = nullptr;  // F32  {1}
};

// Direct device pointer bindings for one Hy4 / Hy4.1 trunk layer (dense or LatentMoE, sliding or DSA indexed,
// optional Engram layer). Used by the forward loop to dispatch shared CUDA core + int4_g128.cuh kernels.
struct Hy4CudaLayerWeights {
    std::uint32_t layer = 0;
    std::uint32_t heads = 0;
    bool indexed = false;
    bool dense = false;
    bool has_engram = false;

    // Norms & sinks (F32).
    const DeviceTensor* attn_norm = nullptr;
    const DeviceTensor* ffn_norm = nullptr;
    const DeviceTensor* attn_q_a_norm = nullptr;
    const DeviceTensor* attn_kv_a_norm = nullptr;
    const DeviceTensor* post_attention_norm = nullptr;
    const DeviceTensor* post_ffw_norm = nullptr;
    const DeviceTensor* attn_sinks = nullptr;

    // 4-stream Hyper-Connections (F32).
    const DeviceTensor* hc_attn_fn = nullptr;
    const DeviceTensor* hc_attn_base = nullptr;
    const DeviceTensor* hc_attn_scale = nullptr;
    const DeviceTensor* hc_ffn_fn = nullptr;
    const DeviceTensor* hc_ffn_base = nullptr;
    const DeviceTensor* hc_ffn_scale = nullptr;

    // MLA projections (Q8_0).
    const DeviceTensor* attn_q_a = nullptr;
    const DeviceTensor* attn_kv_a_mqa = nullptr;
    const DeviceTensor* attn_q_b = nullptr;
    const DeviceTensor* attn_k_b = nullptr;
    const DeviceTensor* attn_v_b = nullptr;
    const DeviceTensor* attn_gate = nullptr;
    const DeviceTensor* attn_output = nullptr;

    // Compressed indexer (DSA indexed layers only).
    const DeviceTensor* indexer_k_norm = nullptr;           // F32
    const DeviceTensor* indexer_ape = nullptr;              // F32
    const DeviceTensor* indexer_compressor_norm = nullptr;  // F32
    const DeviceTensor* indexer_attn_k = nullptr;           // Q8_0
    const DeviceTensor* indexer_attn_q_b = nullptr;         // Q8_0
    const DeviceTensor* indexer_proj = nullptr;             // Q8_0
    const DeviceTensor* indexer_compressor_gate = nullptr;  // Q8_0
    const DeviceTensor* indexer_compressor_value = nullptr; // Q8_0

    // Dense SwiGLU FFN (layer 0, Q8_0).
    const DeviceTensor* ffn_gate = nullptr;
    const DeviceTensor* ffn_up = nullptr;
    const DeviceTensor* ffn_down = nullptr;

    // LatentMoE (layers 1..41).
    const DeviceTensor* ffn_gate_inp = nullptr;     // BF16 router {hidden, experts}
    const DeviceTensor* exp_probs_b = nullptr;      // F32 router bias {experts}
    const DeviceTensor* ffn_routed_down = nullptr;  // Q8_0 {hidden, latent}
    const DeviceTensor* ffn_routed_up = nullptr;    // Q8_0 {latent, hidden}
    const DeviceTensor* ffn_gate_shexp = nullptr;   // Q8_0 {hidden, shared_ff}
    const DeviceTensor* ffn_up_shexp = nullptr;     // Q8_0 {hidden, shared_ff}
    const DeviceTensor* ffn_down_shexp = nullptr;   // Q8_0 {shared_ff, hidden}
    const DeviceTensor* ffn_gate_exps = nullptr;    // int4_g128 {latent, expert_ff, experts}
    const DeviceTensor* ffn_up_exps = nullptr;      // int4_g128 {latent, expert_ff, experts}
    const DeviceTensor* ffn_gate_up_exps = nullptr; // optional fused int4_g128 {latent, 2*expert_ff, experts}
    const DeviceTensor* ffn_down_exps = nullptr;    // int4_g128 {expert_ff, latent, experts}

    // Engram injection weights (layers in Config::engram_layers; lookup tables stay on NVMe).
    const DeviceTensor* engram_kv = nullptr;          // Q8_0 {eheads*edim, 5*hidden}
    const DeviceTensor* engram_kv_b = nullptr;        // F32  {hidden, 5}
    const DeviceTensor* engram_gate = nullptr;        // F32  {hidden, 4}
    const DeviceTensor* engram_hc_scale = nullptr;    // F32  {hidden, 4}
    const DeviceTensor* engram_lookup_norm = nullptr; // F32  {edim, eheads}
    const DeviceTensor* engram_pre_gamma = nullptr;   // F32  {hidden}

    // Optional separated-scale INT4 g128 MoE companion planes (opt-in via STRIX_HY4_MOE_SPLIT_SCALES=1 or
    // LoaderOptions::moe_split_scales). When enabled, ffn_{gate,up,down}_exps hold 64 B-aligned packed nibble
    // planes [E, rows, groups * 64 B] (0% 32 B sector splits) and these tensors hold contiguous FP32 scales
    // [E, rows, groups] at 0 B net VRAM overhead (in-place load-time repack).
    const DeviceTensor* ffn_gate_exps_scales = nullptr;  // F32 {latent/128, expert_ff, experts}
    const DeviceTensor* ffn_up_exps_scales = nullptr;    // F32 {latent/128, expert_ff, experts}
    const DeviceTensor* ffn_down_exps_scales = nullptr;  // F32 {expert_ff/128, latent, experts}
};

struct Hy4CudaDflyLayerWeights {
    std::uint32_t layer = 0;
    const DeviceTensor* attn_norm = nullptr;
    const DeviceTensor* attn_q_a = nullptr;
    const DeviceTensor* attn_q_a_norm = nullptr;
    const DeviceTensor* attn_q_b = nullptr;
    const DeviceTensor* attn_kv_a_mqa = nullptr;
    const DeviceTensor* attn_kv_a_norm = nullptr;
    const DeviceTensor* attn_k_b = nullptr;
    const DeviceTensor* attn_v_b = nullptr;
    const DeviceTensor* attn_gate = nullptr;
    const DeviceTensor* attn_output = nullptr;
    const DeviceTensor* post_attention_norm = nullptr;
    const DeviceTensor* attn_sinks = nullptr;
    const DeviceTensor* ffn_norm = nullptr;
    const DeviceTensor* ffn_gate = nullptr;
    const DeviceTensor* ffn_up = nullptr;
    const DeviceTensor* ffn_down = nullptr;
};

struct Hy4CudaDflyWeights {
    std::filesystem::path shard_path;
    dfly::Geometry geometry;
    dfly::PackFormat format = dfly::PackFormat::q8_0;
    std::uint32_t first_block = 0;
    bool has_confidence = false;
    bool shared_base_head = false;
    bool full_lc = true;
    float confidence_bias = 0.0F;
    std::vector<float> lc_slot_scale_host;
    std::vector<Hy4CudaDflyLayerWeights> layers;

    // Global DFly2 tensors.
    const DeviceTensor* enorm = nullptr;
    const DeviceTensor* hnorm = nullptr;
    const DeviceTensor* eh_proj = nullptr;
    const DeviceTensor* fusion_gate0 = nullptr;
    const DeviceTensor* fusion_gate1 = nullptr;
    const DeviceTensor* fusion_gate2 = nullptr;
    const DeviceTensor* final_norm = nullptr;

    // v4.0 hidden correction (optional).
    const DeviceTensor* hc_hnorm = nullptr;
    const DeviceTensor* hc_enorm = nullptr;
    const DeviceTensor* hc_gate = nullptr;
    const DeviceTensor* hc_up = nullptr;
    const DeviceTensor* hc_down = nullptr;

    // v4.1 low-rank logit correction (optional).
    // lc_gate and lc_up are split row-by-row at load time into hidden-half (*_h) and embed-half (*_e)
    // so W_h @ lc_hnorm(y) is batched once across all k slots while W_e (~20 MB total) stays L2-resident.
    const DeviceTensor* lc_hnorm = nullptr;
    const DeviceTensor* lc_enorm = nullptr;
    const DeviceTensor* lc_gate_h = nullptr;
    const DeviceTensor* lc_gate_e = nullptr;
    const DeviceTensor* lc_up_h = nullptr;
    const DeviceTensor* lc_up_e = nullptr;
    const DeviceTensor* lc_down = nullptr;
    const DeviceTensor* lc_out = nullptr;
    const DeviceTensor* lc_slot_scale = nullptr;

    // Optional private LM head & confidence head.
    const DeviceTensor* lm_head = nullptr;
    const DeviceTensor* confidence_weight = nullptr;
    const DeviceTensor* confidence_bias_tensor = nullptr;

    // Optional compact int4_g128 (68 B/group) draft head view quantized from the shared base (or private) lm_head
    // (opt-in via STRIX_HY4_DFLY_INT4_HEAD=1 or LoaderOptions::dfly_int4_head; ~197 MB vs 742 MB BF16,
    // saving ~545 MB reads per DFly2 block with 0 B VRAM/host overhead when default-off).
    const DeviceTensor* lm_head_int4 = nullptr;
};

struct EncodingStats {
    std::uint64_t bytes = 0;
    std::uint32_t tensors = 0;
};

struct LoadSummary {
    int device_index = 0;
    std::string device_name;
    int sm_major = 0;
    int sm_minor = 0;
    std::string pci_bus_id;

    // Driver-reported VRAM accounting (cudaMemGetInfo; note Windows WDDM clamps soft budget near ~80% of VRAM).
    std::uint64_t vram_total_bytes = 0;
    std::uint64_t vram_free_before = 0;
    std::uint64_t vram_free_after_trunk = 0;
    std::uint64_t vram_free_after_dfly = 0;

    // Physical GDDR VRAM accounting via runtime NVML (exact hardware free/used, unaffected by WDDM soft-budget clamp).
    bool nvml_available = false;
    std::uint64_t nvml_total_bytes = 0;
    std::uint64_t nvml_used_before = 0;
    std::uint64_t nvml_free_before = 0;
    std::uint64_t nvml_used_after_trunk = 0;
    std::uint64_t nvml_free_after_trunk = 0;
    std::uint64_t nvml_used_after_dfly = 0;
    std::uint64_t nvml_free_after_dfly = 0;

    // Exact resident byte breakdown by tensor encoding.
    EncodingStats int4_g128;
    EncodingStats q8_0;
    EncodingStats bf16;
    EncodingStats f32;
    EncodingStats ggml_raw;
    EncodingStats dfly;

    // Arena accounting.
    std::size_t nvfp4_workspace_bytes = 0;
    std::uint32_t nvfp4_cohort_max_rows = 8U;
    std::uint64_t nvfp4_dense_bytes = 0;
    std::uint64_t trunk_requested_bytes = 0;
    std::uint64_t trunk_allocated_bytes = 0;
    std::size_t trunk_slabs = 0;
    std::uint64_t dfly_requested_bytes = 0;
    std::uint64_t dfly_allocated_bytes = 0;
    std::size_t dfly_slabs = 0;

    // Timing & throughput.
    unsigned loader_threads = 1;
    double open_seconds = 0.0;
    double trunk_load_seconds = 0.0;
    double dfly_pack_seconds = 0.0;
    double dfly_upload_seconds = 0.0;
    double total_seconds = 0.0;
    double trunk_gb_per_s = 0.0;
    double total_gb_per_s = 0.0;

    // Process & system host RAM accounting.
    std::uint64_t host_rss_before = 0;
    std::uint64_t host_rss_after = 0;
    std::uint64_t host_peak_rss = 0;
    std::uint64_t host_avail_after = 0;

    // Optional loader views/layouts.
    bool dfly_int4_head = false;
    std::uint64_t dfly_int4_head_bytes = 0;
    bool moe_split_scales = false;
    bool moe_fused_gate_up = false;

    [[nodiscard]] std::uint64_t total_resident_bytes() const noexcept {
        return trunk_requested_bytes + dfly_requested_bytes;
    }
    [[nodiscard]] std::uint64_t driver_vram_delta_trunk() const noexcept {
        return vram_free_before > vram_free_after_trunk ? (vram_free_before - vram_free_after_trunk) : 0ULL;
    }
    [[nodiscard]] std::uint64_t driver_vram_delta_dfly() const noexcept {
        return vram_free_after_trunk > vram_free_after_dfly ? (vram_free_after_trunk - vram_free_after_dfly) : 0ULL;
    }
    [[nodiscard]] std::uint64_t driver_vram_delta_total() const noexcept {
        return vram_free_before > vram_free_after_dfly ? (vram_free_before - vram_free_after_dfly) : 0ULL;
    }
    [[nodiscard]] std::uint64_t physical_vram_delta_trunk() const noexcept {
        if (nvml_available) {
            return nvml_used_after_trunk > nvml_used_before ? (nvml_used_after_trunk - nvml_used_before) : 0ULL;
        }
        return trunk_allocated_bytes;
    }
    [[nodiscard]] std::uint64_t physical_vram_delta_dfly() const noexcept {
        if (nvml_available) {
            return nvml_used_after_dfly > nvml_used_after_trunk ? (nvml_used_after_dfly - nvml_used_after_trunk) : 0ULL;
        }
        return dfly_allocated_bytes;
    }
    [[nodiscard]] std::uint64_t physical_vram_delta_total() const noexcept {
        if (nvml_available) {
            return nvml_used_after_dfly > nvml_used_before ? (nvml_used_after_dfly - nvml_used_before) : 0ULL;
        }
        return trunk_allocated_bytes + dfly_allocated_bytes;
    }
    [[nodiscard]] std::uint64_t effective_free_vram_bytes() const noexcept {
        return nvml_available ? nvml_free_after_dfly : vram_free_after_dfly;
    }
};

struct KvCacheBudgetRow {
    std::uint32_t context = 0;
    std::uint32_t max_rows = 0;
    std::uint64_t sliding_latent_bytes = 0;
    std::uint64_t indexed_latent_bytes = 0;
    std::uint64_t indexer_token_ring_bytes = 0;
    std::uint64_t indexer_group_key_bytes = 0;
    std::uint64_t total_kv_bytes = 0;
    std::uint64_t free_after_kv_bytes = 0;
    bool fits_in_vram = false;
};

struct EngramSmokeConfig {
    std::uint32_t random_samples = 256;
    std::uint64_t seed = 0x48593431'454E4752ULL;  // "HY41ENGR"
    bool direct_io = true;
    unsigned reader_threads = 16;
    // If unset, uses strix::engram::default_payload_cache_budget() (PR-3 dynamic RAM sizing).
    std::optional<std::uint64_t> payload_cache_bytes;
};

struct EngramSmokeReport {
    std::size_t shard_count = 0;
    std::uint64_t total_table_rows = 0;
    std::uint64_t total_table_bytes = 0;
    std::uint32_t row_bytes = 0;
    bool direct_io_active = false;
    std::uint64_t host_avail_bytes = 0;
    std::uint64_t cache_budget_bytes = 0;
    std::uint64_t cache_capacity_rows = 0;
    std::uint64_t cache_storage_bytes = 0;
    std::uint32_t rows_tested = 0;
    std::uint32_t boundary_rows = 0;
    std::uint32_t page_straddling_rows = 0;
    std::uint32_t cold_memcmp_mismatches = 0;
    std::uint32_t warm_memcmp_mismatches = 0;
    double cold_read_ms = 0.0;
    double warm_read_ms = 0.0;
    engram::ReaderStats cold_stats{};
    engram::ReaderStats warm_stats{};
    std::vector<std::filesystem::path> shard_paths;

    [[nodiscard]] bool passed() const noexcept {
        return shard_count > 0U && rows_tested > 0U && cold_memcmp_mismatches == 0U && warm_memcmp_mismatches == 0U;
    }
};

struct LoaderOptions {
    bool nvfp4_dense = false;
    bool nvfp4_dense_implicit = false;  // Only the TURBO default may yield to memory pressure.
    std::filesystem::path checkpoint_path;
    std::filesystem::path dfly_shard;  // Optional: auto-discovered from model.safetensors.index.json when empty.
    dfly::PackFormat dfly_format = dfly::PackFormat::q8_0;
    bool load_dfly = true;
    bool dfly_confidence = true;
    int device_index = 0;
    unsigned loader_threads = 8;
    std::size_t staging_bytes_per_thread = 8ULL << 20U;  // Double-buffered pinned host staging per worker
    std::uint64_t max_slab_bytes = 2ULL << 30U;          // Max bytes per cudaMalloc slab
    std::uint32_t depth = 0;                             // 0 = all layers; >0 = first N layers (dev smoke)
    bool dfly_int4_head = false;                         // Opt-in compact int4_g128 DFly2 draft head (env STRIX_HY4_DFLY_INT4_HEAD)
    bool moe_split_scales = false;                       // Opt-in 64 B-aligned nibbles + separate FP32 scales (env STRIX_HY4_MOE_SPLIT_SCALES)
    bool moe_fused_gate_up = true;                       // Interleave MoE gate+up per expert [E, 2*I, L] at 0 B VRAM delta (env STRIX_HY4_FUSED_GATE_UP)
};

// Canonical DFly2 logit-correction activation predicate (Carbon P3-3):
// shared by load-time [lc_gate; lc_up] row splitting, lc_slot_scale host copy, and bind_dfly_views().
[[nodiscard]] constexpr bool dfly_uses_logit_correction(const dfly::Geometry& geo) noexcept {
    return !geo.has_hidden_correction && geo.has_logit_correction;
}

// Quantizes row-major FP32 weights (`groups * 128` elements) into native 68 B/group symmetric int4_g128
// row-blocks (4 B LE FP32 scale = max_abs / 7.0F + 64 B packed offset-8 nibbles in [-7, +7]).
// Returns false on size mismatch or any non-finite input weight.
[[nodiscard]] bool quantize_f32_to_int4_g128(std::span<const float> src,
                                             std::span<std::uint8_t> out_blocks) noexcept;

// Quantizes row-major IEEE BF16 weights (`groups * 128` little-endian uint16_t values) into native 68 B/group
// symmetric int4_g128 row-blocks. Preserves exact FP32 group scales (including sub-FP16 BF16).
// Returns false on size mismatch or any non-finite input weight.
[[nodiscard]] bool quantize_bf16_to_int4_g128(std::span<const std::uint8_t> src_bf16_bytes,
                                              std::span<std::uint8_t> out_blocks) noexcept;

// Quantizes row-major GGML Q8_0 weights (`groups * 4` 34-byte blocks = `groups * 128` elements) into native
// 68 B/group symmetric int4_g128 row-blocks. Returns false on size mismatch or any non-finite block scale.
[[nodiscard]] bool quantize_q8_0_to_int4_g128(std::span<const std::uint8_t> src_q8_bytes,
                                              std::span<std::uint8_t> out_blocks) noexcept;

// De-interleaves native 68 B/group int4_g128 row-blocks ([4 B LE FP32 scale | 64 B packed nibbles] x groups)
// into 64 B-aligned nibble planes (`out_nibbles`, 64 B/group) and contiguous FP32 scales (`out_scales`,
// 1 float/group). Bitwise lossless (0 ULP); returns false on size mismatch or non-finite scale.
[[nodiscard]] bool split_int4_g128_blocks(std::span<const std::uint8_t> interleaved_blocks,
                                          std::span<std::uint8_t> out_nibbles,
                                          std::span<float> out_scales) noexcept;

// Computes exact Hy4 / Hy4.1 KV + compressed-indexer cache bytes for (context, max_rows), matching
// strix::hy4::hipbind::layer_caches() (2 B/elem BF16 latent + token-key ring + group-key cache).
[[nodiscard]] KvCacheBudgetRow estimate_kv_cache_budget(const Config& config,
                                                        std::uint32_t context,
                                                        std::uint32_t max_rows,
                                                        std::uint64_t available_vram_bytes);

// Discovers a DFly2 sidecar shard inside an HF checkpoint directory via model.safetensors.index.json.
// Returns std::nullopt when no model.dfly_layers.* tensors are present.
[[nodiscard]] std::optional<std::filesystem::path> discover_dfly_shard(const std::filesystem::path& checkpoint_path);

// Queries current process host RAM usage (working set / RSS and peak RSS) in bytes.
struct ProcessMemoryInfo {
    std::uint64_t current_rss_bytes = 0;
    std::uint64_t peak_rss_bytes = 0;
};
[[nodiscard]] ProcessMemoryInfo query_process_memory_bytes() noexcept;

// Resident Hy4 / Hy4.1 CUDA weights + Engram reader + forward scaffold.
class Hy4CudaForwardScaffold {
public:
    ~Hy4CudaForwardScaffold();
    Hy4CudaForwardScaffold(const Hy4CudaForwardScaffold&) = delete;
    Hy4CudaForwardScaffold& operator=(const Hy4CudaForwardScaffold&) = delete;

    // Streams all resident trunk weights (native 68 B/group int4_g128 experts + Q8_0 dense linears +
    // BF16/F32 tensors) and optional DFly2 v4.1 sidecar onto the selected CUDA GPU.
    [[nodiscard]] static std::unique_ptr<Hy4CudaForwardScaffold> load(const LoaderOptions& options);

    // Opens the out-of-core Engram RowReader (Windows FILE_FLAG_NO_BUFFERING / Linux O_DIRECT + PR-3 dynamic
    // host-RAM CLOCK cache sizing) on all Engram shards without loading the ~127 GB tables into RAM/VRAM.
    void init_engram_reader(bool direct_io = true,
                            unsigned threads = 16,
                            std::optional<std::uint64_t> payload_cache_bytes = std::nullopt);

    // Runs a read-only Windows/Linux Engram RowReader smoke over all shards:
    // reads boundary, page-straddling, and deterministic PRNG 192 B rows (cold direct I/O + warm CLOCK hit)
    // and checks every byte against an independent std::ifstream reference read via std::memcmp.
    [[nodiscard]] EngramSmokeReport verify_engram_reader(const EngramSmokeConfig& cfg = {});

    // Returns a KV + indexer VRAM budget table across standard context lengths using post-load free VRAM.
    [[nodiscard]] std::vector<KvCacheBudgetRow> kv_budget_table(std::uint32_t max_rows = 8U) const;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const std::optional<HfCheckpointAssets>& hf_assets() const noexcept { return hf_assets_; }
    [[nodiscard]] const std::string& source_identity() const noexcept { return source_identity_; }
    [[nodiscard]] const LoadSummary& summary() const noexcept { return summary_; }
    [[nodiscard]] const Hy4CudaGlobalWeights& globals() const noexcept { return globals_; }
    [[nodiscard]] const std::vector<Hy4CudaLayerWeights>& layers() const noexcept { return layers_; }
    [[nodiscard]] const std::optional<Hy4CudaDflyWeights>& dfly() const noexcept { return dfly_; }
    [[nodiscard]] const EngramTablesDesc& engram_tables() const noexcept { return engram_tables_; }
    [[nodiscard]] engram::RowReader* engram_reader() const noexcept { return engram_reader_.get(); }
    [[nodiscard]] const DeviceTensor* find_tensor(std::string_view name) const noexcept;
    [[nodiscard]] bool has_dfly() const noexcept { return dfly_.has_value(); }
    [[nodiscard]] bool has_dfly_int4_head() const noexcept { return dfly_.has_value() && dfly_->lm_head_int4 != nullptr; }
    [[nodiscard]] bool has_engram() const noexcept { return !engram_tables_.empty(); }
    [[nodiscard]] bool moe_split_scales() const noexcept { return summary_.moe_split_scales; }
    [[nodiscard]] bool moe_fused_gate_up() const noexcept { return summary_.moe_fused_gate_up; }

    void release() noexcept;

private:
    Hy4CudaForwardScaffold() = default;
    void bind_trunk_views(std::uint32_t active_layers);
    void bind_dfly_views();

    Config config_;
    std::optional<HfCheckpointAssets> hf_assets_;
    std::string source_identity_;
    DeviceArena trunk_arena_;
    DeviceArena nvfp4_arena_;
    DeviceArena dfly_arena_;
    std::unordered_map<std::string, DeviceTensor> tensors_;
    Hy4CudaGlobalWeights globals_{};
    std::vector<Hy4CudaLayerWeights> layers_;
    std::optional<Hy4CudaDflyWeights> dfly_;
    EngramTablesDesc engram_tables_;
    std::unique_ptr<engram::RowReader> engram_reader_;
    LoadSummary summary_{};
};

}  // namespace strix::hy4::cuda_backend
