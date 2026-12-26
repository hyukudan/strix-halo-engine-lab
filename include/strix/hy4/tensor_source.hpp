#pragma once
// Runtime TensorSource interface for Hy4 / Hy4.1 model loading.
//
// Two implementations behind one clean interface:
//   1. GGUF (single or multi-part split GGUF): loads identical bytes to direct GGUF reads and exposes
//      raw GgufTensorLocation metadata so HIP loaders can keep their async HipRangeWeightLoader path.
//   2. PackCheckpoint (HuggingFace safetensors directory / index JSON / single shard):
//      - Reuses strix::weight::PackCheckpoint, bind_int4_g128_bank, hy4_hf_map.hpp, compressed_tensors.hpp.
//      - Streams INT4 g128 routed expert banks (fused rank-3 or per-expert rank-2) directly into native
//        68 B/group row-blocks (4B LE FP32 scale + 64B packed I32 nibbles) one expert at a time — never
//        materializing a full expert bank in host memory and never converting to Q4_0.
//      - Performs all Hy4 canonical tensor transforms on-the-fly:
//          * split fused gate_up_proj -> ffn_gate_exps + ffn_up_exps
//          * split kv_b_proj -> attn_k_b (transposed [kl][nope] per head, matching hy4_dfly_pack.cpp:101-112)
//            and attn_v_b ([vd][kl] per head)
//          * Engram transforms: concat engram_kv (keys 0..3 then value) and engram_kv_b, fold engram_gate
//            (norm_key * norm_query), stack engram_hc_scale and engram_lookup_norm
//      - Transcodes BF16 and FP8 128x128 linears that need Q8_0 into GGML Q8_0 in bounded row batches
//        (lossy v1 transcode, recorded in identity_tag()).
//      - Exposes 4-table BF16 Engram descriptors (192 B/row, RowScale::bf16) without reading the ~127 GB
//        tables into memory.
#include "hy4/ref/hy4_host_ref.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/engram/spec.hpp"
#include "strix/model_content_hash.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4 {

// Sentinel ggml_type value for native INT4 group-128 68 B/group row-blocks (no GGML type ID exists).
inline constexpr std::uint32_t kTensorTypeInt4G128 = 0xFFFF'0128U;

enum class TensorSourceKind : std::uint8_t {
    gguf = 0,
    pack_checkpoint = 1,
};

enum class TensorEncoding : std::uint8_t {
    ggml_raw = 0,   // Raw GGUF tensor bytes of ggml_type (F32, Q8_0, Q4_K, Q6_K, BF16, ...)
    f32 = 1,        // Little-endian IEEE FP32 (ggml_type == 0)
    bf16 = 2,       // Little-endian BF16 (ggml_type == 30)
    q8_0 = 3,       // GGML Q8_0 blocks (ggml_type == 8, 34 B per 32 values)
    int4_g128 = 4,  // Native 68 B/group INT4 g128 row-blocks (4B LE FP32 scale + 64B packed I32 nibbles)
};

struct TensorDesc {
    std::string name;                  // Canonical Hy4 tensor name (token_embd.weight, output.weight, blk.{L}.*, ...)
    TensorEncoding encoding = TensorEncoding::ggml_raw;
    std::uint32_t ggml_type = 0;       // GGML type id, or kTensorTypeInt4G128 for int4_g128
    std::vector<std::uint64_t> dims;   // Canonical GGUF dimension order (innermost/width first)
    std::uint64_t byte_size = 0;       // Exact byte count emitted by stream_tensor()
    bool lossy_transcode = false;      // True when transcoded from BF16/FP8 to Q8_0
};

struct GgufTensorLocation {
    std::size_t part_index = 0;
    std::filesystem::path part_path;
    std::uint64_t absolute_offset = 0;
    std::uint64_t byte_size = 0;
};

struct EngramTablesDesc {
    std::vector<engram::Table> tables;  // 1 table (flat GGUF) or N per-layer tables (HF checkpoint, each with file)
    engram::RowFormat row_format{};     // {96, RowScale::none} (GGUF 96B E4M3) or {96, RowScale::bf16} (HF 192B BF16)

    [[nodiscard]] bool empty() const noexcept { return tables.empty(); }
    [[nodiscard]] bool multi_table() const noexcept { return tables.size() > 1U; }
};

// Streaming destination callback: receives contiguous chunks [dst_offset, dst_offset + chunk.size())
// covering [0, desc.byte_size) without overlaps.
using TensorChunkSink = std::function<void(std::uint64_t dst_offset, std::span<const std::uint8_t> chunk)>;

class TensorSource {
public:
    virtual ~TensorSource() = default;

    [[nodiscard]] virtual TensorSourceKind kind() const noexcept = 0;
    [[nodiscard]] virtual const Config& config() const noexcept = 0;
    [[nodiscard]] virtual std::span<const TensorDesc> tensors() const noexcept = 0;
    [[nodiscard]] virtual const TensorDesc* find(std::string_view name) const noexcept = 0;
    [[nodiscard]] virtual const EngramTablesDesc& engram_tables() const noexcept = 0;

    // Non-empty identity tag recording any load-time lossy transcoding (empty for lossless GGUF).
    [[nodiscard]] virtual std::string identity_tag() const = 0;

    // Backing part file paths (GGUF parts, or checkpoint root path for PackCheckpoint).
    [[nodiscard]] virtual std::span<const std::filesystem::path> part_paths() const noexcept = 0;

    // Present for GGUF sources so callers may use asynchronous file-range loaders directly.
    [[nodiscard]] virtual std::optional<GgufTensorLocation> gguf_location(std::string_view name) const = 0;

    // Streams the canonical bytes of tensor `name` into `sink` in bounded host chunks.
    // Throws std::out_of_range if `name` is not found, std::runtime_error on I/O or format errors.
    virtual void stream_tensor(std::string_view name, const TensorChunkSink& sink) const = 0;

    // Convenience helper for small tensors and tests: reads a tensor into a contiguous host buffer.
    [[nodiscard]] std::vector<std::uint8_t> read_tensor(std::string_view name) const;
};

// Deterministic Hy4 Engram hash multipliers matching the official reference:
//   np.random.default_rng(engram_seed + 10007 * layer_id_1based)
//     .integers(0, ((2**63 - 1) // compressed_vocab_size) // 2, size=ngram, dtype=int64) * 2 + 1
[[nodiscard]] std::vector<std::int64_t> compute_hy4_engram_multipliers(std::uint64_t engram_seed,
                                                                       std::span<const std::uint32_t> engram_layers_0based,
                                                                       std::uint32_t ngram_size,
                                                                       std::uint64_t compressed_vocab_size);

// Parses a Hy4 Config from a HuggingFace checkpoint directory (config.json + Engram lookup_table tensor).
[[nodiscard]] Config load_hy4_hf_config(const std::filesystem::path& checkpoint_path);

// Auto-dispatches Config loading from either a GGUF file or a HuggingFace PackCheckpoint path.
[[nodiscard]] Config load_hy4_config(const std::filesystem::path& checkpoint_path);

// Opens a GGUF TensorSource from one or more split GGUF part paths.
[[nodiscard]] std::unique_ptr<TensorSource> open_gguf_tensor_source(std::span<const std::filesystem::path> parts);

// Opens a PackCheckpoint TensorSource from a HuggingFace checkpoint directory, safetensors index JSON,
// or single safetensors shard (with sibling config.json).
[[nodiscard]] std::unique_ptr<TensorSource> open_pack_tensor_source(const std::filesystem::path& checkpoint_path);

// Auto-dispatches GGUF parts vs HuggingFace PackCheckpoint path.
[[nodiscard]] std::unique_ptr<TensorSource> open_hy4_tensor_source(std::span<const std::filesystem::path> parts);

// Expands checkpoint part paths into concrete regular files for content hashing and byte-size accounting:
//   - GGUF parts: preserved 1:1 with logical names "0", "1", ... (matching historical pair/serve identity).
//   - HF PackCheckpoint directory or safetensors index JSON: expands to config.json (if present), the resolved
//     manifest JSON, and all unique referenced *.safetensors shard files in sorted lexicographic order.
//   - Single *.safetensors shard: expands to config.json (if present beside it) and the shard file itself.
// Throws std::invalid_argument / std::runtime_error on missing, unreadable, or malformed manifests/shards.
[[nodiscard]] std::vector<ModelContentFile> hy4_model_content_files(std::span<const std::filesystem::path> parts);

// Total byte size across all concrete regular files returned by hy4_model_content_files(parts).
[[nodiscard]] std::uint64_t hy4_model_content_bytes(std::span<const std::filesystem::path> parts);

}  // namespace strix::hy4
