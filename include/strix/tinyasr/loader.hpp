#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// Minimal forward-compatible model configuration structs.
// Track 1 (config.hpp) owns the full runtime config; these keep tinyasr-core
// self-contained and trivially integrable.
// ---------------------------------------------------------------------------

struct ZipformerStageConfig {
    int32_t num_layers = 2;
    int32_t downsample_factor = 1;
    int32_t d_model = 192;
    int32_t num_heads = 4;
    int32_t attn_dim = 192;
    int32_t value_dim = 192;
    int32_t ff_dim = 512;
    int32_t conv_kernel = 7;
    int32_t pos_head_dim = 4;
    float bypass_scale = 0.5f;
};

struct TinyAsrModelConfig {
    int32_t num_mel_bins = 80;
    int32_t subsampling_factor = 4;
    int32_t subsampling_channels = 64;
    int32_t encoder_dim = 192;
    int32_t decoder_dim = 192;
    int32_t joiner_dim = 192;
    int32_t context_size = 2;
    int32_t vocab_size = 500;
    int32_t blank_id = 0;
    float frame_shift_ms = 10.0f;
    float norm_eps = 1e-5f;
    std::vector<ZipformerStageConfig> stages;

    float encoder_frame_ms() const noexcept {
        return frame_shift_ms * static_cast<float>(subsampling_factor);
    }
};

// ---------------------------------------------------------------------------
// IEEE 754 FP16 / BF16 conversion helpers
// ---------------------------------------------------------------------------

float f16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_f16(float f) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float f) noexcept;

// ---------------------------------------------------------------------------
// Dependency-free safetensors reader & writer
// ---------------------------------------------------------------------------

enum class TensorDType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    I8,
    U8,
    I4_PACKED,
    Unknown,
};

const char* dtype_name(TensorDType dt) noexcept;
TensorDType parse_dtype(const std::string& s) noexcept;
size_t dtype_element_bytes(TensorDType dt) noexcept;

struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;
    uint64_t data_size = 0;
    const uint8_t* data = nullptr;

    int64_t numel() const noexcept;
};

class SafetensorsFile {
public:
    bool open_file(const std::string& path, std::string& error);
    bool open_buffer(const uint8_t* data, size_t size, std::string& error);
    bool open_owned_buffer(std::vector<uint8_t>&& buf, std::string& error);

    bool contains(const std::string& name) const noexcept;
    const TensorView* find(const std::string& name) const noexcept;
    const std::unordered_map<std::string, TensorView>& tensors() const noexcept { return tensors_; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }
    std::vector<std::string> tensor_names() const;

    bool to_f32(const TensorView& tv, std::vector<float>& out, std::string& error) const;
    bool to_f32(const std::string& name, std::vector<float>& out, std::string& error) const;

private:
    bool parse_header(const uint8_t* data, size_t size, std::string& error);

    std::vector<uint8_t> owned_buf_;
    const uint8_t* buf_ptr_ = nullptr;
    size_t buf_size_ = 0;
    uint64_t payload_offset_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
};

struct SafetensorsWriteEntry {
    std::string name;
    TensorDType dtype = TensorDType::F32;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t data_size = 0;
};

bool write_safetensors_buffer(
    const std::vector<SafetensorsWriteEntry>& entries,
    const std::unordered_map<std::string, std::string>& metadata,
    std::vector<uint8_t>& out,
    std::string& error);

bool write_safetensors_file(
    const std::string& path,
    const std::vector<SafetensorsWriteEntry>& entries,
    const std::unordered_map<std::string, std::string>& metadata,
    std::string& error);

// ---------------------------------------------------------------------------
// TinyASR INT4 pack / dequant helpers (group-wise symmetric & asymmetric)
// Low nibble (bits 0..3) holds even column index; high nibble (bits 4..7)
// holds odd column index.
//   Symmetric:  nibble n in [0, 15] -> signed q = n - 8 in [-8, 7],
//               clamped during quantize to [-7, 7], scale = max_abs / 7.
//               val = float(q) * scale.
//   Asymmetric: nibble n in [0, 15], scale = (max - min) / 15, zero = min.
//               val = zero + float(n) * scale.
// ---------------------------------------------------------------------------

enum class Int4QuantMode {
    Symmetric,
    Asymmetric,
};

struct Int4Tensor {
    std::vector<int64_t> shape; // logical shape; last dim K is packed 2 values/byte
    int32_t group_size = 32;
    Int4QuantMode mode = Int4QuantMode::Symmetric;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    std::vector<float> zeros; // populated for Asymmetric mode
};

bool pack_int4(
    const float* src,
    const std::vector<int64_t>& shape,
    int32_t group_size,
    Int4QuantMode mode,
    Int4Tensor& out,
    std::string& error);

void dequant_int4_row(
    const uint8_t* packed_row,
    const float* scales_row,
    const float* zeros_row,
    int64_t cols,
    int32_t group_size,
    Int4QuantMode mode,
    float* out_row) noexcept;

bool dequant_int4_bytes(
    const uint8_t* packed,
    const float* scales,
    const float* zeros,
    int64_t rows,
    int64_t cols,
    int32_t group_size,
    Int4QuantMode mode,
    std::vector<float>& out,
    std::string& error);

bool dequant_int4(
    const Int4Tensor& q,
    std::vector<float>& out,
    std::string& error);

// ---------------------------------------------------------------------------
// Weight containers for Zipformer2 Transducer
// ---------------------------------------------------------------------------

struct LinearWeights {
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    std::vector<float> weight; // [out_dim, in_dim] row-major
    std::vector<float> bias;   // [out_dim], optional
};

struct Conv2dWeights {
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t kh = 3;
    int32_t kw = 3;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t pad_h = 1;
    int32_t pad_w = 1;
    std::vector<float> weight; // [out_ch, in_ch, kh, kw]
    std::vector<float> bias;   // [out_ch], optional
};

struct Conv1dWeights {
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t kernel = 7;
    int32_t groups = 1;
    std::vector<float> weight; // [out_ch, in_ch / groups, kernel]
    std::vector<float> bias;   // [out_ch], optional
};

struct BiasNormWeights {
    std::vector<float> bias; // [dim]
    float log_scale = 0.0f;
};

struct SubsamplingWeights {
    Conv2dWeights conv0;
    Conv2dWeights conv1;
    Conv2dWeights conv2;
    LinearWeights out_proj;
    BiasNormWeights out_norm;
};

struct ZipformerLayerWeights {
    BiasNormWeights norm;
    LinearWeights ff1_in;
    LinearWeights ff1_out;
    LinearWeights attn_q_proj;
    LinearWeights attn_k_proj;
    LinearWeights attn_v_proj;
    LinearWeights attn_pos_proj;
    LinearWeights attn_out_proj;
    LinearWeights conv_in_proj;
    Conv1dWeights conv_depthwise;
    LinearWeights conv_out_proj;
    LinearWeights ff2_in;
    LinearWeights ff2_out;
    BiasNormWeights final_norm;
    float bypass_scale = 0.5f;
};

struct ZipformerStageWeights {
    int32_t downsample_factor = 1;
    LinearWeights in_proj;  // optional when dim matches previous stage
    LinearWeights out_proj; // optional when dim matches encoder_dim
    std::vector<ZipformerLayerWeights> layers;
};

struct PredictorWeights {
    int32_t vocab_size = 0;
    int32_t decoder_dim = 0;
    int32_t context_size = 2;
    std::vector<float> embedding; // [vocab_size, decoder_dim]
    Conv1dWeights conv;           // depthwise over context_size
    LinearWeights proj;           // optional [decoder_dim -> decoder_dim]
};

struct JoinerWeights {
    LinearWeights encoder_proj;  // [encoder_dim -> joiner_dim]
    LinearWeights decoder_proj;  // [decoder_dim -> joiner_dim]
    LinearWeights output_linear; // [joiner_dim -> vocab_size]
};

// ---------------------------------------------------------------------------
// Tokenizer vocabulary (tokens.txt / BPE pieces)
// ---------------------------------------------------------------------------

class TokenizerVocab {
public:
    bool load_tokens_txt(const std::string& path, std::string& error);
    bool load_tokens_string(const std::string& content, std::string& error);
    void set_vocab(std::vector<std::string> pieces, int32_t blank_id = 0);

    size_t size() const noexcept { return id_to_piece_.size(); }
    int32_t blank_id() const noexcept { return blank_id_; }
    void set_blank_id(int32_t id) noexcept { blank_id_ = id; }

    std::string id_to_string(int32_t id) const;
    int32_t string_to_id(const std::string& piece) const;
    std::string decode_ids(const std::vector<int32_t>& ids) const;

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    int32_t blank_id_ = 0;
};

struct TinyAsrWeights {
    TinyAsrModelConfig config;
    SubsamplingWeights subsampling;
    std::vector<ZipformerStageWeights> stages;
    LinearWeights encoder_out_proj; // optional
    PredictorWeights predictor;
    JoinerWeights joiner;
    TokenizerVocab vocab;

    bool load_from_safetensors(
        const SafetensorsFile& st,
        const TinyAsrModelConfig& cfg,
        std::string& error);

    // Deterministic synthetic weight builder for CPU testing and verification.
    static TinyAsrWeights make_synthetic(
        const TinyAsrModelConfig& cfg,
        uint32_t seed = 42);
};

} // namespace strix::tinyasr
