#pragma once
// Image input of the Qwen servers (HIP strix-hip-decode-token --http-serve --vision, CUDA strix-cuda-qwen-serve
// --vision), the host half: the projector file, the Qwen adapter, a tower backend chosen by the caller (device tower,
// or the shared FP32 host reference when none is given), the embed cache and the shared ApiMediaBridge the API front
// doors call (one OpenAI image_url part, base64 / data URL -> its interned rows with (t, h, w) positions). Remote URLs
// follow the shared media fetch policy (off unless the service enables it). The engine side resolves a request's
// virtual ids through vision::plan_image_prompt and runs it under the backend's image prompt hooks.
#include "qwen/vision/qwen_image_binding.hpp"
#include "qwen/vision/qwen_vision.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/media.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::qwen_vision {

inline constexpr const char* kImageText = "<|image_pad|>";
inline constexpr const char* kVisionStartText = "<|vision_start|>";
inline constexpr const char* kVisionEndText = "<|vision_end|>";

struct ServeVisionStack {
    vision::GgufWeights source;
    VisionConfig model;
    std::unique_ptr<VisionAdapter> adapter;
    vision::EncoderWeights weights;
    std::unique_ptr<vision::EncoderBackend> encoder;
    std::unique_ptr<vision::EmbedCache> cache;
    session::EmbedInterner interner;
    std::shared_ptr<vision::ApiMediaBridge> bridge;
    explicit ServeVisionStack(vision::GgufWeights&& s) : source(std::move(s)) {}
};

// make_backend(config, weights): a loaded device tower (HIP Encoder / CudaEncoder); empty: the host reference.
using ServeVisionBackend = std::function<std::unique_ptr<vision::EncoderBackend>(const vision::EncoderConfig&, const vision::EncoderWeights&)>;

// encode(text) -> ids with special tokens parsed (the server's tokenizer). Throws on any refusal (the server then
// does not start).
// prepare_device: a device tower pays first-use costs at start (vision::prepare_backend: projector panels, tower
// workspace up to vision::kPrepareEncoderRows — larger admitted images still grow the workspace on demand — and,
// with STRIX_VISION_WARMUP default 1, one grey image through the encode path, outside the embed cache). The rows
// of a request are the same either way.
[[nodiscard]] inline std::unique_ptr<ServeVisionStack> make_serve_vision_stack_for(
    const std::filesystem::path& file, const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    std::uint32_t lm_hidden, const LanguageBinding& lm, const std::function<void(const VisionConfig&)>& require_tower,
    const VisionConfig& expected_safetensors_tower, const serve::media::Limits& limits,
    const ServeVisionBackend& make_backend = {}, bool prepare_device = false) {
    if (lm_hidden != lm.hidden) throw std::invalid_argument("--vision: the served model width does not match the vision binding");
    const bool is_safetensors = file.extension() == ".safetensors";
    auto st = std::make_unique<ServeVisionStack>(
        is_safetensors ? load_qwen_vision_safetensors(file, expected_safetensors_tower)
                       : vision::GgufWeights{file, vision_gguf_limits()});
    st->model = validate_vision(st->source.info());
    if (require_tower) require_tower(st->model);
    require_vision_matches_language(st->model, lm);
    if (encode(kImageText) != std::vector<std::uint32_t>{lm.image_token} ||
        encode(kVisionStartText) != std::vector<std::uint32_t>{lm.vision_start} ||
        encode(kVisionEndText) != std::vector<std::uint32_t>{lm.vision_end})
        throw std::runtime_error("--vision: the tokenizer does not hold the image tokens of this model");
    const auto sha = sha256_bytes_fast(std::span<const std::byte>(st->source.bytes()));
    st->adapter = std::make_unique<VisionAdapter>(st->model, model_content_identity_hex(sha), lm);
    st->adapter->bind(st->source, st->weights);
    const vision::EncoderConfig cfg = st->adapter->config();
    if (make_backend) st->encoder = make_backend(cfg, st->weights);
    const bool device_tower = st->encoder != nullptr;
    if (!st->encoder) st->encoder = std::make_unique<vision::ReferenceEncoder>(cfg, st->weights);
    if (device_tower && prepare_device) {
        const bool warm_up = envcfg::flag("STRIX_VISION_WARMUP", true);
        const vision::PrepareReport r = vision::prepare_backend(*st->adapter, *st->encoder, st->weights, warm_up);
        const std::string warm = warm_up ? std::to_string(r.warmup_rows) + " rows " + std::to_string(static_cast<long>(r.warmup_ms)) + " ms" : "off";
        std::fprintf(stderr, "vision: tower prepared at start: %zu projector panels, workspace for %u rows (%.0f ms); warm-up %s\n",
                     r.linears, r.reserved_rows, r.prepare_ms, warm.c_str());
    }
    st->cache = std::make_unique<vision::EmbedCache>(vision::EmbedCache::budget_from_env());
    vision::ApiMediaOptions o;
    o.placeholder = kImageText;
    o.part_prefix = kVisionStartText;
    o.part_suffix = kVisionEndText;
    o.max_rows = st->adapter->resize().max_rows;
    o.lm_width = lm.hidden;
    o.axes = 3;  // (t, h, w) per row: the M-RoPE positions of vision::plan_image_prompt
    o.limits.max_bytes = limits.max_image_bytes;
    o.limits.max_pixels = limits.max_pixels;
    st->bridge = std::make_shared<vision::ApiMediaBridge>(*st->adapter, *st->encoder, st->weights, st->cache.get(), st->interner, std::move(o));
    return st;
}

[[nodiscard]] inline std::unique_ptr<ServeVisionStack> make_serve_vision_stack(
    const std::filesystem::path& file, const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    std::uint32_t lm_hidden, const serve::media::Limits& limits, const ServeVisionBackend& make_backend = {},
    bool prepare_device = false) {
    const LanguageBinding lm = qwen4_35b_a3b_binding();
    if (lm_hidden != lm.hidden) throw std::invalid_argument("--vision: the served model is not the bound Qwen4 width");
    if (file.extension() == ".safetensors")
        throw std::invalid_argument("--vision: Qwen4 expects a GGUF projector file");
    return make_serve_vision_stack_for(file, encode, lm_hidden, lm, require_qwen4_35b_a3b_tower, {}, limits, make_backend,
                                       prepare_device);
}

[[nodiscard]] inline std::unique_ptr<ServeVisionStack> make_qwen38_serve_vision_stack(
    const std::filesystem::path& file, const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    std::uint32_t lm_hidden, const serve::media::Limits& limits, const ServeVisionBackend& make_backend = {},
    bool prepare_device = false) {
    return make_serve_vision_stack_for(file, encode, lm_hidden, qwen3_8_27b_binding(), require_qwen3_8_27b_tower,
                                       qwen3_8_27b_tower_config(), limits, make_backend, prepare_device);
}

}  // namespace strix::qwen_vision
