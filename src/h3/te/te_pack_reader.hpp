#pragma once

// Host reader of the H3 text-encoder pack (tools/h3/te/te_pack.py): safetensors files with a
// JSON header. The header is validated on open (known dtype, byte count = product of the shape x
// dtype size, offsets inside the data section, no overlaps, data section = file size); every read
// is checked against the caller's expected dtype and shape before any allocation or upload.

#include "strix/weight/admission.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::h3::te {

struct TensorInfo {
    std::string dtype;                 // "U8", "I8", "BF16", "F16", "F32", ...
    std::vector<std::int64_t> shape;
    std::uint64_t begin = 0, end = 0;  // absolute source byte range
    [[nodiscard]] std::uint64_t bytes() const { return end - begin; }
    [[nodiscard]] std::int64_t elements() const;
};

class PackError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Size in bytes of a safetensors dtype; 0 for unknown dtypes.
std::size_t dtype_size(const std::string& dtype);

class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::string& path);
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    [[nodiscard]] const TensorInfo& info(const std::string& name) const;
    [[nodiscard]] bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    // Checks dtype and shape (an empty `shape` checks the dtype only) and returns the info.
    const TensorInfo& expect(const std::string& name, const std::string& dtype, const std::vector<std::int64_t>& shape) const;
    // Raw bytes of a tensor into dst; `capacity` must equal the tensor byte count.
    void read(const std::string& name, void* dst, std::size_t capacity) const;
    // Typed read after expect(): rejects element-size mismatches.
    template <typename T>
    [[nodiscard]] std::vector<T> read_vector(const std::string& name, const std::string& dtype,
                                             const std::vector<std::int64_t>& shape) const {
        const auto& t = expect(name, dtype, shape);
        if (dtype_size(t.dtype) != sizeof(T) || t.bytes() % sizeof(T) != 0)
            throw PackError("te pack: " + name + ": element size does not match the requested type");
        std::vector<T> v(t.bytes() / sizeof(T));
        read(name, v.data(), v.size() * sizeof(T));
        return v;
    }
    // A scalar FP32 tensor stored as shape [1] (or []).
    [[nodiscard]] float read_f32_scalar(const std::string& name) const;
    [[nodiscard]] const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
    [[nodiscard]] const std::string& path() const { return path_; }

private:
    std::string path_;
    std::shared_ptr<const weight::Source> source_;
    std::map<std::string, TensorInfo> tensors_;
};

// bf16 bits -> float
float bf16_to_float(std::uint16_t bits);

// te-pack.json (tools/h3/te/te_pack.py): format, model geometry and the bytes + sha256 of every pack file.
// Parsed with duplicate-key rejection; the caller checks every field the engine relies on.
struct PackFileEntry {
    std::uint64_t bytes = 0;
    std::string sha256;  // 64 lowercase hex digits
};
struct PackManifest {
    std::string format;
    std::int64_t n_layers = 0, hidden = 0, ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, vocab = 0;
    double rms_eps = 0, rope_theta = 0;
    bool final_norm = true;
    std::vector<std::int64_t> mrope_sections;
    bool mrope_interleaved = false;
    std::map<std::string, PackFileEntry> files;
    std::string json_sha256;  // digest of te-pack.json itself (pack content identity)
};
PackManifest read_pack_manifest(const std::string& dir);

// Checks that every named file is listed in the manifest with its exact byte count and, when `hash`,
// that its SHA-256 matches (files hashed in parallel on up to `threads` threads). Throws PackError.
void verify_pack_files(const std::string& dir, const PackManifest& m, const std::vector<std::string>& names, bool hash,
                       unsigned threads = 8);

// STRIX_H3_TE_VERIFY: unset or anything but "0" = full SHA-256 verification (default); "0" = manifest,
// geometry and byte counts only.
bool pack_hash_verification_enabled();

// Read-only adapter for ComfyUI single-file Qwen3-VL-32B NVFP4 AWQ checkpoints
// (e.g. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors): maps model.layers.* / model.embed_tokens.* /
// visual.* onto the te-pack contract in memory with zero disk writes or re-quantization.
bool is_comfy_single_file(const std::string& path);

// Fast content identity for a single-file safetensors checkpoint: SHA-256 of the 8-byte header
// length, raw JSON header bytes, and total file byte size (avoids hashing 20+ GB on cache lookups).
std::string comfy_header_digest(const std::string& path);

// Inverse of the 128x4 tiled (swizzled) NVFP4 E4M3 block-scale layout produced by tensor-core
// block-scaled GEMMs: tile (rb, cb) of 128 rows x 4 cols stored as [row%32][row/32%4][col%4]
// -> row-major [rows, cols]. Requires rows % 128 == 0 and cols % 4 == 0.
void unswizzle_bscale_128x4(const std::uint8_t* src, std::uint8_t* dst, std::int64_t rows, std::int64_t cols);

// Reads an F8_E4M3 (or F8_E4M3FN / U8) [rows, cols] swizzled block-scale tensor from f and writes
// the row-major unswizzled bytes directly into dst (capacity must equal rows * cols).
void read_bscale_unswizzled(const SafetensorsFile& f, const std::string& name, std::int64_t rows, std::int64_t cols,
                            std::uint8_t* dst, std::size_t capacity);

// Derives and validates a PackManifest from an open ComfyUI single-file Qwen3-VL-32B NVFP4 checkpoint.
// Validates comfy_quant metadata on embed_tokens and layer 0 (and checks required tensor keys exist).
PackManifest read_comfy_manifest(const SafetensorsFile& f);

// Maps te-pack short linear name (q, k, v, o, gate, up, down) to the ComfyUI layer base key
// (e.g. "model.layers.0.self_attn.q_proj").
std::string comfy_linear_base(int layer, const std::string& short_name);

// Maps a te-pack vision key ("v.blocks.0.norm1.weight") to the ComfyUI key ("visual.blocks.0.norm1.weight").
std::string comfy_vision_name(const std::string& pack_name);

}  // namespace strix::h3::te
