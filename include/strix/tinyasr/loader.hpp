#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// Model configuration structs (zipformer_v9a compatible)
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
    int32_t query_head_dim = 32;
    int32_t value_head_dim = 12;
    float bypass_scale = 0.5f;
};

struct TinyAsrModelConfig {
    std::string architecture = "zipformer";
    int32_t num_mel_bins = 80;
    int32_t subsampling_factor = 4; // 2 in embed * 2 in downsample_output = 25 Hz
    int32_t subsampling_channels = 64;
    int32_t encoder_dim = 192;
    int32_t decoder_dim = 192;
    int32_t joiner_dim = 192;
    int32_t context_size = 2;
    int32_t vocab_size = 500;
    int32_t shared_vocab_size = 32;
    int32_t lang_vocab_size = 1024;
    int32_t num_langs = 1;
    int32_t num_lang_embeds = 16;
    int32_t blank_id = 0;
    int32_t eou_id = 12;
    int32_t pos_dim = 48;
    int32_t output_downsample_factor = 2;
    int32_t left_context_frames = 128;
    int32_t chunk_size = 16;
    float frame_shift_ms = 10.0f;
    float norm_eps = 0.0f;
    std::vector<std::string> lang_codes;
    std::vector<ZipformerStageConfig> stages;

    float encoder_frame_ms() const noexcept {
        return frame_shift_ms * static_cast<float>(subsampling_factor);
    }

    int32_t lang_index(const std::string& code) const noexcept {
        for (size_t i = 0; i < lang_codes.size(); ++i) {
            if (lang_codes[i] == code) return static_cast<int32_t>(i);
        }
        return -1;
    }

    static TinyAsrModelConfig make_zipformer_v9a_en_es_it_pt();
    bool load_config_json(const std::string& path, std::string& error);
    bool load_config_json_string(const std::string& content, std::string& error);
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
// TinyASR INT4 pack / dequant helpers (symmetric group-64, matching TZF)
// Low nibble (bits 0..3) holds even column index; high nibble (bits 4..7)
// holds odd column index.
//   Symmetric: nibble n in [0, 15] -> signed q = n - 8 in [-8, 7],
//              clamped during quantize to [-7, 7], scale = max_abs / 7.
//              val = float(q) * scale.
// ---------------------------------------------------------------------------

struct Int4Tensor {
    std::vector<int64_t> shape; // logical shape; last dim K is packed 2 values/byte
    int32_t group_size = 64;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
};

bool pack_int4(
    const float* src,
    const std::vector<int64_t>& shape,
    int32_t group_size,
    Int4Tensor& out,
    std::string& error);

void dequant_int4_row(
    const uint8_t* packed_row,
    const float* scales_row,
    int64_t cols,
    int32_t group_size,
    float* out_row) noexcept;

bool dequant_int4_bytes(
    const uint8_t* packed,
    const float* scales,
    int64_t rows,
    int64_t cols,
    int32_t group_size,
    std::vector<float>& out,
    std::string& error);

bool dequant_int4(
    const Int4Tensor& q,
    std::vector<float>& out,
    std::string& error);

// ---------------------------------------------------------------------------
// Weight containers for Zipformer v9a Transducer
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
    int32_t groups = 1;
    std::vector<float> weight; // [out_ch, in_ch / groups, kh, kw]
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

struct ConvNeXtWeights {
    Conv2dWeights depthwise_conv;  // [C, 1, 7, 7], groups=C, pad=(3,3)
    Conv2dWeights pointwise_conv1; // [3C, C, 1, 1]
    Conv2dWeights pointwise_conv2; // [C, 3C, 1, 1]
};

struct SubsamplingWeights {
    Conv2dWeights conv0;           // [8, 1, 3, 3], stride=(1,1), pad=(0,1)
    Conv2dWeights conv1;           // [32, 8, 3, 3], stride=(2,2), pad=(0,0)
    Conv2dWeights conv2;           // [128, 32, 3, 3], stride=(1,2), pad=(0,0)
    ConvNeXtWeights convnext;
    bool has_convnext = false;
    LinearWeights out_proj;        // [encoder_dim0, 128 * 19]
    BiasNormWeights out_norm;      // [encoder_dim0]
};

struct FeedforwardWeights {
    LinearWeights in_proj;
    LinearWeights out_proj;
};

struct AttnWeightsModule {
    LinearWeights in_proj;    // [num_heads * (2 * qk_head_dim + pos_head_dim), d_model]
    LinearWeights linear_pos; // [num_heads * pos_head_dim, pos_dim], no bias
};

struct NonlinAttentionWeights {
    LinearWeights in_proj;  // [3 * hidden_channels, d_model]
    LinearWeights out_proj; // [d_model, hidden_channels]
};

struct SelfAttentionWeights {
    LinearWeights in_proj;  // [num_heads * value_head_dim, d_model]
    LinearWeights out_proj; // [d_model, num_heads * value_head_dim]
};

struct ChunkCausalConvWeights {
    Conv1dWeights causal_conv;              // [D, 1, (K+1)/2]
    Conv1dWeights chunkwise_conv;           // [D, 1, K]
    std::vector<float> chunkwise_conv_scale; // [2, D, K]
    int32_t kernel_size = 0;
};

struct ZipformerConvModuleWeights {
    LinearWeights in_proj;  // [2 * D, D]
    ChunkCausalConvWeights depthwise_conv;
    LinearWeights out_proj; // [D, D]
};

struct ZipformerLayerWeights {
    FeedforwardWeights ff1;                    // hidden = 3/4 * ff_dim
    FeedforwardWeights ff2;                    // hidden = ff_dim
    FeedforwardWeights ff3;                    // hidden = 5/4 * ff_dim
    AttnWeightsModule self_attn_weights;
    NonlinAttentionWeights nonlin_attention;
    SelfAttentionWeights self_attn1;
    SelfAttentionWeights self_attn2;
    ZipformerConvModuleWeights conv_module1;
    ZipformerConvModuleWeights conv_module2;
    BiasNormWeights norm;
    std::vector<float> bypass_scale;     // [D], live bypass.bypass_scale
    std::vector<float> bypass_mid_scale; // [D], live bypass_mid.bypass_scale
};

struct ZipformerStageWeights {
    int32_t downsample_factor = 1;
    std::vector<float> downsample_bias;           // [downsample_factor] for stacks 1..5
    std::vector<float> out_combiner_bypass_scale; // [D] for stacks 1..5
    std::vector<ZipformerLayerWeights> layers;
};

struct PredictorWeights {
    int32_t vocab_size = 0;
    int32_t decoder_dim = 0;
    int32_t context_size = 2;
    std::vector<float> embedding; // [vocab_size, decoder_dim]
    Conv1dWeights conv;           // [decoder_dim, 4, context_size], groups = decoder_dim / 4
    LinearWeights proj;           // optional [decoder_dim -> decoder_dim]
};

struct JoinerWeights {
    LinearWeights encoder_proj;  // [encoder_dim -> joiner_dim]
    LinearWeights decoder_proj;  // [decoder_dim -> joiner_dim]
    LinearWeights output_linear; // [joiner_dim -> vocab_size]
};

// ---------------------------------------------------------------------------
// Tokenizer vocabulary (tokens.txt / tokens.json with per-language keying)
// ---------------------------------------------------------------------------

class TokenizerVocab {
public:
    bool load_tokens_txt(const std::string& path, std::string& error);
    bool load_tokens_string(const std::string& content, std::string& error);
    bool load_tokens_json(
        const std::string& path,
        std::string& error,
        int32_t shared_size = 32,
        int32_t lang_size = 1024,
        const std::vector<std::string>& lang_codes = {"en", "es", "it", "pt"},
        int32_t eou_id = 12);
    bool load_tokens_json_string(
        const std::string& content,
        std::string& error,
        int32_t shared_size = 32,
        int32_t lang_size = 1024,
        const std::vector<std::string>& lang_codes = {"en", "es", "it", "pt"},
        int32_t eou_id = 12);
    void set_vocab(std::vector<std::string> pieces, int32_t blank_id = 0, int32_t eou_id = -1);

    size_t size() const noexcept { return id_to_piece_.size(); }
    int32_t blank_id() const noexcept { return blank_id_; }
    int32_t eou_id() const noexcept { return eou_id_; }
    void set_blank_id(int32_t id) noexcept { blank_id_ = id; }
    void set_eou_id(int32_t id) noexcept { eou_id_ = id; }

    int32_t shared_size() const noexcept { return shared_size_; }
    int32_t lang_size() const noexcept { return lang_size_; }
    int32_t num_langs() const noexcept { return static_cast<int32_t>(lang_codes_.size()); }

    bool is_special_token(int32_t id) const noexcept;
    bool is_token_allowed_for_lang(int32_t id, int32_t lang_idx) const noexcept;
    std::vector<int32_t> allowed_token_ids_for_lang(int32_t lang_idx) const;

    std::string id_to_string(int32_t id) const;
    int32_t string_to_id(const std::string& piece, int32_t lang_idx = -1) const;
    std::string decode_ids(const std::vector<int32_t>& ids) const;

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::unordered_map<std::string, int32_t>> lang_piece_to_id_;
    std::vector<std::string> lang_codes_;
    int32_t shared_size_ = 32;
    int32_t lang_size_ = 1024;
    int32_t blank_id_ = 0;
    int32_t eou_id_ = -1;
};

struct TinyAsrWeights {
    TinyAsrModelConfig config;
    SubsamplingWeights subsampling;
    std::vector<float> lang_embed;             // [num_lang_embeds, encoder_dim0]
    std::vector<ZipformerStageWeights> stages;
    std::vector<float> downsample_output_bias; // [output_downsample_factor]
    PredictorWeights predictor;
    JoinerWeights joiner;
    TokenizerVocab vocab;

    size_t loaded_tensor_count = 0;
    size_t skipped_allowlist_count = 0;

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
