#include "strix/hy4/hf_assets.hpp"

#include "strix/serve/json.hpp"
#include "strix/serve/tokenizer_limits.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::hy4 {
namespace {

constexpr std::uint64_t kMaxMetaFileBytes = 16ULL << 20U;
constexpr std::size_t kMaxMetaJsonValues = 65536U;

std::string read_small_text(const std::filesystem::path& p, const char* what) {
    return serve::read_tokenizer_file(p.string(), what, kMaxMetaFileBytes);
}

bool read_u32_field(const serve::Json& obj, const char* key, std::uint32_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    const auto i = v->as_int();
    if (i < 0 || i > 0x7FFFFFFFLL) return false;
    out = static_cast<std::uint32_t>(i);
    return true;
}

bool read_u64_field(const serve::Json& obj, const char* key, std::uint64_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    const auto i = v->as_int();
    if (i < 0) return false;
    out = static_cast<std::uint64_t>(i);
    return true;
}

std::string extract_token_spelling(const serve::Json* v) {
    if (!v || v->is_null()) return {};
    if (v->is_string()) return v->as_string();
    if (v->is_object()) {
        if (const auto* c = v->find("content"); c && c->is_string()) return c->as_string();
    }
    return {};
}

std::string read_chat_template_text(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const auto jinja_path = dir / "chat_template.jinja";
    std::error_code ec;
    if (fs::is_regular_file(jinja_path, ec)) {
        return read_small_text(jinja_path, "hy4 chat_template");
    }
    const auto tok_cfg = dir / "tokenizer_config.json";
    if (fs::is_regular_file(tok_cfg, ec)) {
        const auto text = read_small_text(tok_cfg, "hy4 tokenizer_config");
        const auto root = serve::parse_json_unique(text, static_cast<std::size_t>(kMaxMetaFileBytes), kMaxMetaJsonValues);
        if (root.is_object()) {
            if (const auto* tmpl = root.find("chat_template"); tmpl && tmpl->is_string() && !tmpl->as_string().empty()) {
                return tmpl->as_string();
            }
        }
    }
    throw std::invalid_argument(dir.string() + ": missing chat_template.jinja (and no chat_template in tokenizer_config.json)");
}

}  // namespace

bool is_hf_checkpoint_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (path.empty()) return false;
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    const auto ext = path.extension().string();
    return ext == ".safetensors" || ext == ".json" || ext == ".jinja";
}

std::filesystem::path resolve_hf_checkpoint_dir(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (path.empty()) throw std::invalid_argument("hy4 hf assets: empty checkpoint path");
    std::error_code ec;
    if (fs::is_directory(path, ec)) return path;
    if (path.has_parent_path() && !path.parent_path().empty()) return path.parent_path();
    return fs::path(".");
}

::strix::serve::Hy4ChatDialect load_hf_chat_dialect(const std::filesystem::path& path) {
    const auto dir = resolve_hf_checkpoint_dir(path);
    const auto tmpl = read_chat_template_text(dir);
    return ::strix::serve::hy4_chat_dialect(tmpl);
}

HfCheckpointAssets load_hf_checkpoint_assets(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    HfCheckpointAssets assets;
    assets.dir = resolve_hf_checkpoint_dir(path);

    const auto config_path = assets.dir / "config.json";
    const auto config_text = read_small_text(config_path, "hy4 config.json");
    if (const auto st = weight::hy4_hf::parse_hy4_hf_config(config_text, assets.model_config); !st) {
        throw std::invalid_argument(config_path.string() + ": " + st.detail);
    }

    const auto cfg_root = serve::parse_json_unique(config_text, static_cast<std::size_t>(kMaxMetaFileBytes), kMaxMetaJsonValues);
    if (!cfg_root.is_object()) {
        throw std::invalid_argument(config_path.string() + ": expected JSON object");
    }
    const auto* tc = cfg_root.find("text_config");
    const serve::Json& text_cfg = (tc && tc->is_object()) ? *tc : cfg_root;
    if (const auto* mt = text_cfg.find("model_type"); mt && mt->is_string() && mt->as_string() != "hy_v4_flash") {
        throw std::invalid_argument(config_path.string() + ": unexpected model_type " + mt->as_string());
    }
    (void)read_u64_field(text_cfg, "max_position_embeddings", assets.context_length);
    (void)read_u32_field(text_cfg, "bos_token_id", assets.bos_token_id);
    (void)read_u32_field(text_cfg, "eos_token_id", assets.eos_token_id);
    if (!read_u32_field(text_cfg, "engram_pad_id", assets.pad_token_id)) {
        (void)read_u32_field(text_cfg, "pad_token_id", assets.pad_token_id);
    }
    // PackTensorSource does not yet catalog HF NextN (blk.{c.layers}.*) weights; clamp to 0 so
    // session_service does not advertise pack.next_token_block = true and crash Forward::Forward().
    std::uint32_t raw_nextn = 0U;
    if (read_u32_field(text_cfg, "num_nextn_predict_layers", raw_nextn) && raw_nextn > 0U) {
        std::fprintf(stderr,
                     "hy4 hf assets: config.json reports num_nextn_predict_layers=%u, "
                     "clamping to 0 until HF NextN layer cataloging is implemented\n",
                     raw_nextn);
    }
    assets.num_nextn_predict_layers = 0U;

    std::error_code ec;
    const auto gen_path = assets.dir / "generation_config.json";
    if (fs::is_regular_file(gen_path, ec)) {
        const auto gen_text = read_small_text(gen_path, "hy4 generation_config.json");
        const auto gen = serve::parse_json_unique(gen_text, static_cast<std::size_t>(kMaxMetaFileBytes), kMaxMetaJsonValues);
        if (!gen.is_object()) {
            throw std::invalid_argument(gen_path.string() + ": expected JSON object");
        }
        assets.has_generation_config = true;
        (void)read_u32_field(gen, "eos_token_id", assets.eos_token_id);
        if (const auto* t = gen.find("temperature"); t && t->is_number()) assets.temperature = t->as_double();
        if (const auto* p = gen.find("top_p"); p && p->is_number()) assets.top_p = p->as_double();
        if (const auto* k = gen.find("top_k"); k && k->is_number()) assets.top_k = k->as_int();
    }

    const auto tok_cfg_path = assets.dir / "tokenizer_config.json";
    if (fs::is_regular_file(tok_cfg_path, ec)) {
        const auto tok_text = read_small_text(tok_cfg_path, "hy4 tokenizer_config.json");
        const auto tok_cfg = serve::parse_json_unique(tok_text, static_cast<std::size_t>(kMaxMetaFileBytes), kMaxMetaJsonValues);
        if (!tok_cfg.is_object()) {
            throw std::invalid_argument(tok_cfg_path.string() + ": expected JSON object");
        }
        assets.eos_token_text = extract_token_spelling(tok_cfg.find("eos_token"));
    }

    assets.chat_template = read_chat_template_text(assets.dir);
    assets.chat_dialect = serve::hy4_chat_dialect(assets.chat_template);
    if (assets.eos_token_text.empty()) {
        assets.eos_token_text = "<\xef\xbd\x9chy_end" + assets.chat_dialect.suffix + "\xef\xbd\x9c>";
    }
    return assets;
}

std::shared_ptr<const ::strix::serve::BpeTokenizer> load_hy4_tokenizer(const std::filesystem::path& path) {
    if (!is_hf_checkpoint_path(path)) {
        return ::strix::serve::BpeTokenizer::load_gguf(path.string());
    }
    namespace fs = std::filesystem;
    const auto dir = resolve_hf_checkpoint_dir(path);
    const auto tok_json = (path.filename() == "tokenizer.json") ? path : (dir / "tokenizer.json");
    std::string eos_text;
    std::error_code ec;
    const auto tok_cfg_path = dir / "tokenizer_config.json";
    if (fs::is_regular_file(tok_cfg_path, ec)) {
        const auto tok_cfg_text = read_small_text(tok_cfg_path, "hy4 tokenizer_config.json");
        const auto tok_cfg = serve::parse_json_unique(tok_cfg_text, static_cast<std::size_t>(kMaxMetaFileBytes), kMaxMetaJsonValues);
        if (tok_cfg.is_object()) eos_text = extract_token_spelling(tok_cfg.find("eos_token"));
    }
    if (eos_text.empty()) {
        eos_text = "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>";
    }
    return serve::BpeTokenizer::load_hf_byte_bpe(tok_json.string(), eos_text);
}

}  // namespace strix::hy4
