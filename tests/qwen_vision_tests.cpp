// Host tests of the Qwen image tower adapter (Qwen4 35B-A3B) on the shared vision stack: strict file validation and
// refusals, the binding to the language model contract, the processor's smart-resize table, patch order, the learned
// position addend against the framework's linspace formula, the merger against a direct computation, the span layout,
// the M-RoPE positions of a prompt against the reference rope-index formula, the interleaved frequency map and the
// placeholder expansion. The tower is a small synthetic one with the real metadata keys and tensor names.
#include "qwen/vision/qwen_vision.hpp"
#include "qwen/vision/qwen_image_binding.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/image_scope.hpp"

#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/image.hpp"
#include "strix/vision/mrope.hpp"
#include "strix/weight/tensor_access.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace strix;

int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// ---- a GGUF v3 file in memory (FP32 tensors) ----------------------------------------------------------------------
using Value = std::variant<std::uint32_t, float, bool, std::string, std::vector<float>, std::vector<bool>>;
struct TensorData {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> data;
};
template <class T>
void put(std::string& b, T v) {
    b.append(reinterpret_cast<const char*>(&v), sizeof v);
}
void put_text(std::string& b, const std::string& s) {
    put<std::uint64_t>(b, s.size());
    b += s;
}
struct File {
    std::vector<std::pair<std::string, Value>> meta;
    std::vector<TensorData> tensors;
    std::uint64_t seed = 7;
    void set(const std::string& key, Value v) {
        for (auto& m : meta)
            if (m.first == key) {
                m.second = std::move(v);
                return;
            }
        meta.emplace_back(key, std::move(v));
    }
    void add(const std::string& name, std::vector<std::uint64_t> dims, float scale, float offset = 0.0F) {
        std::size_t n = 1;
        for (const auto d : dims) n *= static_cast<std::size_t>(d);
        TensorData t{name, std::move(dims), std::vector<float>(n)};
        for (auto& v : t.data) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            v = offset + scale * static_cast<float>(static_cast<double>(seed >> 40U) / 8388608.0 - 1.0);
        }
        tensors.push_back(std::move(t));
    }
    void drop(const std::string& name) {
        std::erase_if(tensors, [&](const auto& t) { return t.name == name; });
    }
    std::string bytes() const {
        std::string b = "GGUF";
        put<std::uint32_t>(b, 3);
        put<std::uint64_t>(b, tensors.size());
        put<std::uint64_t>(b, meta.size());
        for (const auto& [key, v] : meta) {
            put_text(b, key);
            if (const auto* u = std::get_if<std::uint32_t>(&v)) {
                put<std::uint32_t>(b, 4);
                put<std::uint32_t>(b, *u);
            } else if (const auto* f = std::get_if<float>(&v)) {
                put<std::uint32_t>(b, 6);
                put<float>(b, *f);
            } else if (const auto* flag = std::get_if<bool>(&v)) {
                put<std::uint32_t>(b, 7);
                put<std::uint8_t>(b, *flag ? 1 : 0);
            } else if (const auto* list = std::get_if<std::vector<float>>(&v)) {
                put<std::uint32_t>(b, 9);
                put<std::uint32_t>(b, 6);
                put<std::uint64_t>(b, list->size());
                for (const float e : *list) put<float>(b, e);
            } else if (const auto* flags = std::get_if<std::vector<bool>>(&v)) {
                put<std::uint32_t>(b, 9);
                put<std::uint32_t>(b, 7);
                put<std::uint64_t>(b, flags->size());
                for (const bool e : *flags) put<std::uint8_t>(b, e ? 1 : 0);
            } else {
                put<std::uint32_t>(b, 8);
                put_text(b, std::get<std::string>(v));
            }
        }
        std::uint64_t offset = 0;
        for (const auto& t : tensors) {
            put_text(b, t.name);
            put<std::uint32_t>(b, static_cast<std::uint32_t>(t.dims.size()));
            for (const auto d : t.dims) put<std::uint64_t>(b, d);
            put<std::uint32_t>(b, 0);
            put<std::uint64_t>(b, offset);
            offset += (t.data.size() * 4U + 31U) / 32U * 32U;
        }
        while (b.size() % 32 != 0) b.push_back('\0');
        for (const auto& t : tensors) {
            const std::size_t start = b.size();
            b.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * 4U);
            b.append((t.data.size() * 4U + 31U) / 32U * 32U - (b.size() - start), '\0');
        }
        return b;
    }
    gguf::FileInfo info() const {
        const std::string b = bytes();
        std::istringstream in(b, std::ios::in | std::ios::binary);
        return gguf::read(in, b.size(), qwen_vision::vision_gguf_limits());
    }
    vision::GgufWeights weights() const {
        const std::string b = bytes();
        std::vector<std::byte> raw(b.size());
        std::memcpy(raw.data(), b.data(), b.size());
        return vision::GgufWeights(info(), std::move(raw));
    }
};

// 2 blocks, width 16, 2 heads (dim 8), MLP 24, patch 2, 2x2 merge (cell 4), learned 4 x 4 table, projection 12.
constexpr std::uint64_t kW = 16, kM = 24, kP = 12, kPatch = 2, kMerge = 2, kGrid = 4, kLayers = 2;
File small_file() {
    File f;
    f.set("general.architecture", std::string("clip"));
    f.set("clip.projector_type", std::string("qwen3vl_merger"));
    f.set("clip.has_vision_encoder", true);
    f.set("clip.use_gelu", true);
    f.set("clip.vision.block_count", static_cast<std::uint32_t>(kLayers));
    f.set("clip.vision.embedding_length", static_cast<std::uint32_t>(kW));
    f.set("clip.vision.attention.head_count", std::uint32_t{2});
    f.set("clip.vision.feed_forward_length", static_cast<std::uint32_t>(kM));
    f.set("clip.vision.projection_dim", static_cast<std::uint32_t>(kP));
    f.set("clip.vision.patch_size", static_cast<std::uint32_t>(kPatch));
    f.set("clip.vision.spatial_merge_size", static_cast<std::uint32_t>(kMerge));
    f.set("clip.vision.attention.layer_norm_epsilon", 1e-6F);
    f.set("clip.vision.image_mean", std::vector<float>{0.5F, 0.5F, 0.5F});
    f.set("clip.vision.image_std", std::vector<float>{0.5F, 0.5F, 0.5F});
    f.set("clip.vision.is_deepstack_layers", std::vector<bool>(kLayers, false));
    f.add("v.patch_embd.weight", {kPatch, kPatch, 3, kW}, 0.3F);
    f.add("v.patch_embd.weight.1", {kPatch, kPatch, 3, kW}, 0.3F);
    f.add("v.patch_embd.bias", {kW}, 0.1F);
    f.add("v.position_embd.weight", {kW, kGrid * kGrid}, 0.2F);
    for (std::uint64_t l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        f.add(p + "ln1.weight", {kW}, 0.1F, 1.0F);
        f.add(p + "ln1.bias", {kW}, 0.05F);
        f.add(p + "ln2.weight", {kW}, 0.1F, 1.0F);
        f.add(p + "ln2.bias", {kW}, 0.05F);
        f.add(p + "attn_qkv.weight", {kW, 3 * kW}, 0.25F);
        f.add(p + "attn_qkv.bias", {3 * kW}, 0.05F);
        f.add(p + "attn_out.weight", {kW, kW}, 0.25F);
        f.add(p + "attn_out.bias", {kW}, 0.05F);
        f.add(p + "ffn_up.weight", {kW, kM}, 0.25F);
        f.add(p + "ffn_up.bias", {kM}, 0.05F);
        f.add(p + "ffn_down.weight", {kM, kW}, 0.2F);
        f.add(p + "ffn_down.bias", {kW}, 0.05F);
    }
    f.add("v.post_ln.weight", {kW}, 0.1F, 1.0F);
    f.add("v.post_ln.bias", {kW}, 0.05F);
    f.add("mm.0.weight", {4 * kW, 4 * kW}, 0.15F);
    f.add("mm.0.bias", {4 * kW}, 0.05F);
    f.add("mm.2.weight", {4 * kW, kP}, 0.15F);
    f.add("mm.2.bias", {kP}, 0.05F);
    return f;
}

qwen_vision::LanguageBinding small_lm() {
    qwen_vision::LanguageBinding lm;
    lm.hidden = kP;
    lm.vocab = 100;
    lm.image_token = 90;
    lm.vision_start = 88;
    lm.vision_end = 89;
    lm.mrope.sections = {2, 1, 1};
    lm.mrope.interleaved = true;
    return lm;
}
qwen_vision::VisionRecipe small_recipe() {
    qwen_vision::VisionRecipe r;
    r.min_pixels = 64;
    r.max_pixels = 1024;
    r.max_tokens = 64;
    return r;
}
const std::string kSha(64, 'a');

vision::Image synthetic_image(int w, int h) {
    vision::Image im;
    im.width = w;
    im.height = h;
    im.rgb.resize(im.pixels() * 3U);
    std::size_t offset = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                im.rgb[offset++] = static_cast<std::uint8_t>((x * 37 + y * 11 + c * 80) % 256);
    return im;
}

void test_validate() {
    const auto c = qwen_vision::validate_vision(small_file().info());
    CHECK(c.layers == kLayers && c.width == kW && c.heads == 2 && c.mlp_width == kM && c.projection == kP);
    CHECK(c.patch == kPatch && c.merge == kMerge && c.pos_grid == kGrid && c.head_dim() == 8 && c.merged_width() == 4 * kW);
    {
        // The Qwen projector requires exactly three channels.
        File f = small_file();
        f.set("clip.vision.image_mean", std::vector<float>{0.1F, 0.3F, 0.7F, 0.9F});
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    {
        File f = small_file();
        f.set("clip.projector_type", std::string("glm5v"));
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    {
        File f = small_file();
        std::vector<bool> deep(kLayers, false);
        deep[1] = true;
        f.set("clip.vision.is_deepstack_layers", deep);
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    {
        File f = small_file();
        f.add("v.deepstack.0.fc1.weight", {4, 4}, 0.1F);
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    {
        File f = small_file();
        f.drop("mm.2.bias");
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    {
        File f = small_file();
        f.drop("v.position_embd.weight");
        f.add("v.position_embd.weight", {kW, 15}, 0.1F);  // not a square table
        CHECK(throws([&] { (void)qwen_vision::validate_vision(f.info()); }));
    }
    // Projection width must be the language width.
    auto lm = small_lm();
    lm.hidden = kP + 1;
    CHECK(throws([&] { qwen_vision::VisionAdapter a(c, kSha, lm, small_recipe()); }));
}

void test_binding() {
    namespace md = model_data::qwen4_35b_a3b;
    const auto lm = qwen_vision::qwen4_35b_a3b_binding();
    CHECK(lm.hidden == 2048 && lm.vocab == 248320);
    CHECK(lm.image_token == 248056 && lm.vision_start == 248053 && lm.vision_end == 248054);
    CHECK(lm.mrope.sections[0] == 11 && lm.mrope.sections[1] == 11 && lm.mrope.sections[2] == 10 && lm.mrope.interleaved);
    static_assert(md::vision::hidden_size / md::vision::num_heads == 72);  // the head width the shared device towers take
    qwen_vision::VisionConfig v;
    v.layers = 27;
    v.width = 1152;
    v.heads = 16;
    v.mlp_width = 4304;
    v.patch = 16;
    v.merge = 2;
    v.pos_grid = 48;
    v.projection = 2048;
    v.eps = 1e-6F;
    CHECK(!throws([&] { qwen_vision::require_qwen4_35b_a3b_tower(v); }));
    CHECK(!throws([&] { qwen_vision::require_vision_matches_language(v, lm); }));
    v.projection = 2560;  // the tower of a wider language model
    CHECK(throws([&] { qwen_vision::require_qwen4_35b_a3b_tower(v); }));
    CHECK(throws([&] { qwen_vision::require_vision_matches_language(v, lm); }));
    // The shared device towers accept the Qwen4 geometry.
    v.projection = 2048;
    const qwen_vision::VisionAdapter a(v, kSha, lm);
    std::string why;
    CHECK(vision::hip_supported(a.config(), &why));
    CHECK(a.config().head_dim() == 72 && a.config().pos == vision::EncoderConfig::Pos::rope2d_plus_learned);
}

void test_resize_table() {
    // Qwen4 recipe: cell 32, [65536, 16777216] pixels; values of the reference smart-resize rule.
    qwen_vision::VisionConfig v;
    v.layers = 27, v.width = 1152, v.heads = 16, v.mlp_width = 4304, v.patch = 16, v.merge = 2, v.pos_grid = 48;
    v.projection = 2048;
    const qwen_vision::VisionAdapter a(v, kSha, qwen_vision::qwen4_35b_a3b_binding());
    struct Row {
        int w, h, tw, th;
    };
    const Row rows[] = {
        {1000, 500, 992, 512},   // round(31.25) = 31, round(15.625) = 16
        {16, 16, 256, 256},      // round(0.5) = 0 (half to even), then under the minimum: 16 / 32 * 16 -> 8 cells
        {640, 480, 640, 480},
        {5000, 5000, 4096, 4096},  // over the maximum: floor(5000 / beta / 32) = 128 cells
    };
    for (const Row& r : rows) {
        const vision::Size s = a.target(r.w, r.h);
        if (s.width != r.tw || s.height != r.th) std::fprintf(stderr, "  %dx%d -> %dx%d\n", r.w, r.h, s.width, s.height);
        CHECK(s.width == r.tw && s.height == r.th);
        CHECK(a.rows_for_size(r.w, r.h) == static_cast<std::uint64_t>(r.tw / 32) * static_cast<std::uint64_t>(r.th / 32));
    }
    CHECK(throws([&] { (void)a.target(2010, 10); }));  // aspect ratio over 200
}

// The reference rope-index formula, written out: text runs take arange + start on all axes; an image span takes
// (0, h, w) + text length + start; the next start is the maximum so far + 1.
std::vector<std::array<std::int64_t, 3>> reference_rope_index(const std::vector<std::uint32_t>& ids, std::uint32_t image,
                                                              const std::vector<std::pair<unsigned, unsigned>>& grids,
                                                              std::int64_t& delta) {
    std::vector<std::array<std::int64_t, 3>> out;
    std::size_t st = 0, g = 0;
    std::int64_t top = -1;
    while (true) {
        std::size_t ed = st;
        while (ed < ids.size() && ids[ed] != image) ++ed;
        const std::int64_t st_idx = top + 1;
        const auto text_len = static_cast<std::int64_t>(ed - st);
        for (std::int64_t i = 0; i < text_len; ++i) out.push_back({st_idx + i, st_idx + i, st_idx + i});
        if (text_len) top = st_idx + text_len - 1;
        if (ed == ids.size()) break;
        const auto [gh, gw] = grids[g++];
        for (unsigned h = 0; h < gh; ++h)
            for (unsigned w = 0; w < gw; ++w) {
                out.push_back({text_len + st_idx, h + text_len + st_idx, w + text_len + st_idx});
                top = std::max<std::int64_t>(top, std::max<std::int64_t>(h, w) + text_len + st_idx);
            }
        st = ed + std::size_t{gh} * gw;
    }
    delta = top + 1 - static_cast<std::int64_t>(ids.size());
    return out;
}

void test_tower_and_span() {
    const File f = small_file();
    auto weights_src = f.weights();
    const auto cfg = qwen_vision::validate_vision(weights_src.info());
    qwen_vision::VisionAdapter a(cfg, kSha, small_lm(), small_recipe());
    vision::EncoderWeights w;
    a.bind(weights_src, w);
    const vision::EncoderConfig ec = a.config();
    vision::validate(ec, w);

    const vision::Image im = synthetic_image(24, 16);  // 24 x 16: 6 x 4 cells of 4 px, in [64, 1024] pixels
    const vision::Size t = a.target(im.width, im.height);
    CHECK(t.width == 24 && t.height == 16);
    const vision::PatchGrid g = a.patches(im);
    CHECK(g.grid_h == 8 && g.grid_w == 12 && g.rows == 96 && g.patch_dim == 3U * 2U * kPatch * kPatch);
    // 2x2 block order: rows 0..3 are the first cell.
    CHECK(g.y[0] == 0 && g.x[0] == 0 && g.y[1] == 0 && g.x[1] == 1 && g.y[2] == 1 && g.x[2] == 0 && g.y[3] == 1 && g.x[3] == 1);
    CHECK(g.y[4] == 0 && g.x[4] == 2);
    // The two frames of a patch carry the same pixels (one image fills both temporal slots).
    {
        const std::size_t pp = kPatch * kPatch;
        bool same = true;
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t k = 0; k < pp; ++k) same = same && g.data[(c * 2 + 0) * pp + k] == g.data[(c * 2 + 1) * pp + k];
        CHECK(same);
    }

    // Learned addend against the linspace formula, computed independently here.
    const vision::PositionInputs pos = a.positions(ec, w, g);
    CHECK(pos.addend.size() == std::size_t{g.rows} * kW && pos.angles.size() == std::size_t{g.rows} * 4U);
    {
        double worst = 0.0;
        const auto lin = [](unsigned i, unsigned n) {
            const float step = static_cast<float>(kGrid - 1) / static_cast<float>(n - 1);
            return i < n / 2 ? static_cast<float>(i) * step : static_cast<float>(kGrid - 1) - static_cast<float>(n - 1 - i) * step;
        };
        for (unsigned r = 0; r < g.rows; ++r) {
            const float fy = lin(g.y[r], g.grid_h), fx = lin(g.x[r], g.grid_w);
            const unsigned y0 = static_cast<unsigned>(fy), x0 = static_cast<unsigned>(fx);
            const unsigned y1 = std::min<unsigned>(y0 + (fy > static_cast<float>(y0) ? 1U : 0U), kGrid - 1);
            const unsigned x1 = std::min<unsigned>(x0 + (fx > static_cast<float>(x0) ? 1U : 0U), kGrid - 1);
            const double dy = static_cast<double>(fy) - y0, dx = static_cast<double>(fx) - x0;
            for (unsigned k = 0; k < kW; ++k) {
                const double e = w.pos_embed.at((y0 * kGrid + x0) * kW + k) * (1 - dy) * (1 - dx) +
                                 w.pos_embed.at((y0 * kGrid + x1) * kW + k) * (1 - dy) * dx +
                                 w.pos_embed.at((y1 * kGrid + x0) * kW + k) * dy * (1 - dx) +
                                 w.pos_embed.at((y1 * kGrid + x1) * kW + k) * dy * dx;
                worst = std::max(worst, std::abs(e - pos.addend[std::size_t{r} * kW + k]));
            }
        }
        CHECK(worst < 1e-6);
        // Rotary: row angles then column angles, inverse frequencies 1 / 10000^(2 i / 4).
        const unsigned r = 5;
        CHECK(pos.angles[r * 4 + 0] == static_cast<float>(g.y[r]) && pos.angles[r * 4 + 2] == static_cast<float>(g.x[r]));
        CHECK(std::abs(pos.angles[r * 4 + 1] - static_cast<float>(g.y[r]) * 0.01F) < 1e-6F);
        CHECK(std::abs(pos.angles[r * 4 + 3] - static_cast<float>(g.x[r]) * 0.01F) < 1e-6F);
    }

    // Tower on the host reference, then the merger against a direct FP64 computation.
    vision::ReferenceEncoder enc(ec, w);
    vision::EncoderOutput hidden = enc.encode(g, pos);
    CHECK(hidden.rows == g.rows && hidden.width == kW);
    const std::vector<float> hidden_copy = hidden.hidden;
    vision::ProjectedRows rows;
    a.project(hidden, g, enc, rows);
    CHECK(rows.rows == 24 && rows.width == kP && rows.bf16.size() == 24U * kP);
    {
        const auto at = [](const std::vector<TensorData>& ts, const std::string& n) -> const std::vector<float>& {
            for (const auto& td : ts)
                if (td.name == n) return td.data;
            throw std::logic_error(n);
        };
        const auto& w1 = at(f.tensors, "mm.0.weight");
        const auto& b1 = at(f.tensors, "mm.0.bias");
        const auto& w2 = at(f.tensors, "mm.2.weight");
        const auto& b2 = at(f.tensors, "mm.2.bias");
        const std::size_t C = 4 * kW;
        double worst = 0.0;
        for (std::size_t tok = 0; tok < 24; ++tok) {
            const float* x = &hidden_copy[tok * C];  // four consecutive rows, slot-major
            std::vector<double> mid(C);
            for (std::size_t o = 0; o < C; ++o) {
                double s = b1[o];
                for (std::size_t k = 0; k < C; ++k) s += static_cast<double>(w1[o * C + k]) * x[k];
                mid[o] = 0.5 * s * (1.0 + std::erf(s / std::sqrt(2.0)));
            }
            for (std::size_t o = 0; o < kP; ++o) {
                double s = b2[o];
                for (std::size_t k = 0; k < C; ++k) s += static_cast<double>(w2[o * C + k]) * mid[k];
                const double got = vision::from_bf16(rows.bf16[tok * kP + o]);
                worst = std::max(worst, std::abs(got - s) / (std::abs(s) + 1e-3));
            }
        }
        CHECK(worst < 1e-2);  // BF16 storage of the rows
    }

    // Span: image rows only, (0, row, column) of the merged 4 x 6 grid.
    const vision::SpanLayout l = a.layout(g);
    CHECK(l.rows() == 24 && l.grid_h == 4 && l.grid_w == 6 && l.real_token_id == 90);
    CHECK(l.lm_pos[0] == (std::array<std::uint32_t, 3>{0, 0, 0}) && l.lm_pos[7] == (std::array<std::uint32_t, 3>{0, 1, 1}));

    // Prompt: 3 text, start, image placeholder, end, 2 text, start, image, end, 1 text.
    const std::vector<std::uint32_t> prompt = {1, 2, 3, 88, 90, 89, 4, 5, 88, 90, 89, 6};
    const auto expanded = qwen_vision::expand_image_placeholders(prompt, 90, {l.rows(), l.rows()});
    CHECK(expanded.ids.size() == prompt.size() - 2 + 48 && expanded.span_first.size() == 2 && expanded.span_first[0] == 4);
    const vision::MropeSpan spans[] = {{expanded.span_first[0], &l}, {expanded.span_first[1], &l}};
    const vision::MropePositions mp = vision::mrope_positions(expanded.ids.size(), spans);
    std::int64_t delta = 0;
    const auto ref = reference_rope_index(expanded.ids, 90, {{4, 6}, {4, 6}}, delta);
    CHECK(ref.size() == mp.pos.size() && ref == mp.pos);
    CHECK(mp.delta == delta && mp.next == static_cast<std::int64_t>(expanded.ids.size()) + delta && delta < 0);
    // Text-only prompts: plain 1D positions, delta 0.
    const vision::MropePositions text = vision::mrope_positions(5, {});
    CHECK(text.delta == 0 && text.pos[4] == (std::array<std::int64_t, 3>{4, 4, 4}));
    CHECK(throws([&] { (void)qwen_vision::expand_image_placeholders(prompt, 90, {l.rows()}); }));
    const vision::MropeSpan overlap[] = {{4, &l}, {10, &l}};
    CHECK(throws([&] { (void)vision::mrope_positions(expanded.ids.size(), overlap); }));

    // Identity: the recipe and the language width key the cache.
    auto r2 = small_recipe();
    r2.max_pixels = 2048;
    const qwen_vision::VisionAdapter b(cfg, kSha, small_lm(), r2);
    CHECK(a.identity() != b.identity() && a.identity().rfind("qwen-vision/", 0) == 0);
}

void test_mrope_axis() {
    // The reference interleaved map: start from t, then for axis 1 and 2 overwrite slice(offset, 3 * section, 3).
    const vision::MropeSections s{{11, 11, 10}, true};
    std::vector<unsigned> ref(32, 0);
    for (unsigned axis = 1; axis <= 2; ++axis)
        for (unsigned j = axis; j < 3 * s.sections[axis] && j < 32; j += 3) ref[j] = axis;
    for (unsigned j = 0; j < 32; ++j) CHECK(vision::mrope_axis(s, j) == ref[j]);
    unsigned count[3] = {};
    for (unsigned j = 0; j < 32; ++j) ++count[vision::mrope_axis(s, j)];
    CHECK(count[0] == 11 && count[1] == 11 && count[2] == 10);
    const vision::MropeSections chunked{{2, 1, 1}, false};
    CHECK(vision::mrope_axis(chunked, 1) == 0 && vision::mrope_axis(chunked, 2) == 1 && vision::mrope_axis(chunked, 3) == 2);
    CHECK(throws([&] { (void)vision::mrope_axis(s, 32); }));
    // Angles: equal axes give the 1D angles bit for bit.
    std::vector<float> inv(32), a3(32), a1(32);
    for (unsigned j = 0; j < 32; ++j) inv[j] = 1.0F / std::pow(1e7F, static_cast<float>(2 * j) / 64.0F);
    vision::mrope_angles({17, 17, 17}, inv, s, a3.data());
    for (unsigned j = 0; j < 32; ++j) a1[j] = 17.0F * inv[j];
    CHECK(a3 == a1);
    vision::mrope_angles({5, 7, 9}, inv, s, a3.data());
    CHECK(a3[0] == 5.0F * inv[0] && a3[1] == 7.0F * inv[1] && a3[2] == 9.0F * inv[2] && a3[31] == 7.0F * inv[31] &&
          a3[30] == 5.0F * inv[30]);
}


void test_engine_rows() {
    // KV-aligned positions: after the prompt every token rotates at its KV index; differences are preserved.
    vision::SpanLayout l;
    l.role.assign(6, vision::SpanLayout::Role::image);
    for (std::uint32_t i = 0; i < 6; ++i) l.lm_pos.push_back({0U, i / 3U, i % 3U});
    const vision::MropeSpan spans[] = {{2, &l}};
    const vision::MropePositions m = vision::mrope_positions(10, spans);
    const auto k = vision::mrope_kv_aligned(m);
    CHECK(m.delta == -3 && k[9] == (std::array<std::int64_t, 3>{9, 9, 9}) && k[0] == (std::array<std::int64_t, 3>{3, 3, 3}));
    for (std::size_t i = 0; i < k.size(); ++i)
        for (unsigned a = 0; a < 3; ++a) CHECK(k[i][a] - m.pos[i][a] == 3);
    // Gather from a native table: text rows bit-equal to the native rows; image rows mix the axes per frequency.
    const vision::MropeSections s{{11, 11, 10}, true};
    const auto axis = vision::mrope_axis_table<32>(s);
    std::vector<float> native(16U * 64U);
    for (std::size_t i = 0; i < native.size(); ++i) native[i] = static_cast<float>(i) * 0.25F;
    std::vector<float> out(k.size() * 64U);
    vision::mrope_gather_rows<32>(native, k, axis, out);
    for (unsigned c = 0; c < 64U; ++c) CHECK(out[9U * 64U + c] == native[9U * 64U + c] && out[0U * 64U + c] == native[3U * 64U + c]);
    const auto& r = k[6];  // image row (0, 1, 1) + 2 + 3
    for (unsigned j = 0; j < 32U; ++j) CHECK(out[6U * 64U + 2U * j] == native[static_cast<std::size_t>(r[axis[j]]) * 64U + 2U * j]);
    CHECK(r == (std::array<std::int64_t, 3>{5, 6, 6}));
    std::vector<float> small(4U * 64U);
    CHECK([&] { try { vision::mrope_gather_rows<32>(small, k, axis, out); } catch (const std::out_of_range&) { return true; } return false; }());
}

// Shared image prompt plan (strix/vision/image_prompt.hpp) with the Qwen binding: two images, multi-axis positions,
// spans and rows in prompt order; the compressed index-key pool rule.
void test_image_prompt_plan() {
    const auto b = qwen_vision::qwen4_image_prompt_binding();
    CHECK(b.width == 2048 && b.image_token == 248056 && b.multi_axis);
    const std::uint32_t I = b.image_token;
    auto rows_of = [&](std::uint32_t n, std::uint16_t fill) {
        session::EmbedRows r;
        r.rows = n;
        r.width = b.width;
        r.real_token_id = I;
        r.data.assign(std::size_t{n} * b.width, fill);
        return r;
    };
    const session::EmbedRows a = rows_of(6, 1), c = rows_of(4, 2);  // grids 2x3 and 2x2
    // text 0..2, image A at 3..8, text 9..10, image B at 11..14, text 15..16
    std::vector<std::uint32_t> ids{1, 2, 3};
    ids.insert(ids.end(), 6, I);
    ids.insert(ids.end(), {4, 5});
    ids.insert(ids.end(), 4, I);
    ids.insert(ids.end(), {6, 7});
    const vision::ImageRowsInput in[2]{{&a, 2, 3}, {&c, 2, 2}};
    const auto plan = vision::plan_image_prompt(ids, in, b, 32);
    CHECK(plan.spans.size() == 2 && plan.spans[0].first == 3 && plan.spans[0].count == 6 && plan.spans[1].first == 11 &&
          plan.spans[1].row == 6 && plan.image_rows() == 10 && plan.rows[6U * 2048U] == 2);
    CHECK(plan.positions.size() == 32);
    // Raw positions: text 0,1,2; A base 3 rows (3+0,3+r,3+c) next 3+2+1=6? max lm coord 2 -> next = 3 + 2 + 1 = 6;
    // text 6,7; B base 8, max 1 -> next 10; text 10,11. delta = 12 - 17 = -5, every row shifted by +5.
    CHECK(plan.delta == -5);
    CHECK(plan.positions[0] == (std::array<std::int64_t, 3>{5, 5, 5}));
    CHECK(plan.positions[3 + 5] == (std::array<std::int64_t, 3>{8, 9, 10}));   // A row 5 = (0, 1, 2)
    CHECK(plan.positions[11 + 3] == (std::array<std::int64_t, 3>{13, 14, 14})); // B row 3 = (0, 1, 1)
    CHECK(plan.positions[16] == (std::array<std::int64_t, 3>{16, 16, 16}));     // last text row at its KV index
    CHECK(plan.positions[20] == (std::array<std::int64_t, 3>{20, 20, 20}));     // decode: native
    // Refusals: a run of another length, an extra run.
    const vision::ImageRowsInput one[1]{{&a, 2, 3}};
    CHECK(throws([&] { (void)vision::plan_image_prompt(ids, one, b, 32); }));
    const vision::ImageRowsInput bad[2]{{&a, 3, 3}, {&c, 2, 2}};
    CHECK(throws([&] { (void)vision::plan_image_prompt(ids, bad, b, 32); }));
    // Text only: nothing to open.
    const std::vector<std::uint32_t> text{1, 2, 3};
    CHECK(vision::plan_image_prompt(text, std::span<const vision::ImageRowsInput>{}, b, 8).empty());

    // Compressed index-key pool (model reference: the indexer pools each group of compress_ratio KV rows by mean,
    // norms it, then rotates it with the cos / sin of the group's FIRST row, its full (t, h, w) M-RoPE position).
    // The engines' pool kernels rotate a group at the table row token_start = group * ratio
    // (hip_qsa_prefill_stages.inc block_pool_kernel, cuda attn_index_prepare_body.inc block_pool_kernel_body); with the
    // per-row table that row holds exactly the first row's multi-axis coefficients. Check on the plan: the group of
    // KV rows 4..7 (inside image A) reads row 4 = A row 1 = (0, 0, 1).
    const auto axis = qwen_vision::qwen4_rotary_axis();
    std::vector<float> native(64U * 64U);
    for (std::size_t i = 0; i < native.size(); ++i) native[i] = static_cast<float>(i);
    std::vector<float> table(plan.positions.size() * 64U);
    vision::mrope_gather_rows<32>(native, plan.positions, axis, table);
    const std::uint64_t ratio = 4, group = 1, first = group * ratio;
    CHECK(plan.positions[first] == (std::array<std::int64_t, 3>{8, 8, 9}));
    for (unsigned j = 0; j < 32U; ++j)
        CHECK(table[first * 64U + 2U * j] == native[static_cast<std::size_t>(plan.positions[first][axis[j]]) * 64U + 2U * j]);

    // Override boundary (graph mode): KV rows 15, 16 (text after image B) and every decode row are native, so the
    // overrides cover rows [0, 15), rounded up to the pooled group of 4 -> 16.
    CHECK(plan.native_from() == 15 && plan.override_until(4) == 16 && plan.override_until(1) == 15);
    for (std::uint64_t p = plan.native_from(); p < plan.positions.size(); ++p) {
        const auto v = static_cast<std::int64_t>(p);
        CHECK(plan.positions[p] == (std::array<std::int64_t, 3>{v, v, v}));
    }
    CHECK(vision::ImagePromptPlan{}.native_from() == 0 && vision::ImagePromptPlan{}.override_until(4) == 0);

    // Prefix cache key: rows before native_from() leave the vocabulary (bit 31) and depend on the images; later rows
    // are the tokens. Same plan -> same key; other rows or positions -> another key; text only -> the tokens.
    const auto key = vision::image_cache_key(plan);
    CHECK(key.size() == plan.tokens.size());
    for (std::size_t p = 0; p < key.size(); ++p) CHECK(p < 15 ? (key[p] & 0x80000000U) != 0 : key[p] == plan.tokens[p]);
    CHECK(vision::image_cache_key(plan) == key);
    auto other = plan;
    other.rows[7] ^= 1U;
    const auto key2 = vision::image_cache_key(other);
    for (std::size_t p = 0; p < 15; ++p) CHECK(key2[p] != key[p]);
    auto moved = plan;
    moved.positions[4][2] += 1;
    CHECK(vision::image_cache_key(moved)[0] != key[0]);
    CHECK(vision::image_cache_key(vision::plan_image_prompt(text, std::span<const vision::ImageRowsInput>{}, b, 8)) == text);
}

// Several concurrent image requests (batch route, prefix cache, sessions): content keys, the run-sharing and decode
// predicates of vision/image_scope.hpp and the per-thread scope entry (fake hooks standing for the device scopes).
void test_image_requests_keys() {
    const auto b = qwen_vision::qwen4_image_prompt_binding();
    const std::uint32_t I = b.image_token;
    auto rows_of = [&](std::uint32_t n, std::uint16_t fill) {
        session::EmbedRows r;
        r.rows = n;
        r.width = b.width;
        r.real_token_id = I;
        r.data.assign(std::size_t{n} * b.width, fill);
        return r;
    };
    const session::EmbedRows img = rows_of(4, 3), other_img = rows_of(4, 4);
    // text 0..1, image at 2..5, then a tail that differs between turns / requests.
    auto prompt = [&](std::initializer_list<std::uint32_t> tail, std::uint64_t lead = 2) {
        std::vector<std::uint32_t> ids;
        for (std::uint64_t i = 0; i < lead; ++i) ids.push_back(static_cast<std::uint32_t>(10 + i));
        ids.insert(ids.end(), 4, I);
        ids.insert(ids.end(), tail);
        return ids;
    };
    const vision::ImageRowsInput one[1]{{&img, 2, 2}}, two[1]{{&other_img, 2, 2}};
    const auto a = vision::plan_image_prompt(prompt({7, 8, 9}), one, b, 64);
    const auto a_same = vision::plan_image_prompt(prompt({7, 8, 9}), one, b, 64);
    const auto a_next = vision::plan_image_prompt(prompt({7, 8, 9, 20, 21}), one, b, 64);  // a later turn, same image
    const auto other = vision::plan_image_prompt(prompt({7, 8, 9}), two, b, 64);           // same ids, other image
    const auto shifted = vision::plan_image_prompt(prompt({7, 8}, 3), one, b, 64);         // same image, one row later
    const auto ka = vision::image_cache_key(a), ka_same = vision::image_cache_key(a_same), ka_next = vision::image_cache_key(a_next);
    const auto ko = vision::image_cache_key(other), ks = vision::image_cache_key(shifted);
    // Same images at the same positions: equal keys; a later turn extends the key (session frontier, prefix restore).
    CHECK(ka == ka_same);
    CHECK(ka_next.size() == ka.size() + 2 && std::equal(ka.begin(), ka.end(), ka_next.begin()));
    // Another image under the same ids, or the same image at other positions: no common keyed row.
    for (std::size_t p = 0; p < a.native_from(); ++p) CHECK(ko[p] != ka[p]);
    CHECK(ks[0] != ka[0] && ks.size() == ka.size());
    // A text prompt with the very same ids never meets an image key (keyed rows are outside the vocabulary).
    const auto text = a.tokens;
    CHECK(text != ka);
    for (std::size_t p = 0; p < a.native_from(); ++p) CHECK(vision::image_key_row(ka[p]) && !vision::image_key_row(text[p]));
    for (std::size_t p = a.native_from(); p < ka.size(); ++p) CHECK(ka[p] == text[p] && !vision::image_key_row(ka[p]));
    // A resumed image session's draft vocabulary observes only the vocabulary rows of its key.
    const auto vocab = vision::key_vocabulary_rows(ka);
    CHECK(vocab.size() == ka.size() - a.native_from() && vocab.front() == 7U);
}

void test_image_requests_predicates() {
    // Prompt of 17 rows, native_from 15, pooled group 4 -> override_until 16 (the plan test above).
    const std::uint64_t until = 16, prompt = 17;
    // Prefill: a unit starting below the boundary runs alone; at or past it, it may join any shared run.
    CHECK(!vision::image_prefill_may_share(until, 0) && !vision::image_prefill_may_share(until, 15));
    CHECK(vision::image_prefill_may_share(until, 16) && vision::image_prefill_may_share(until, prompt));
    // Text (or a released prompt): override_until 0 shares everywhere and never decodes solo.
    CHECK(vision::image_prefill_may_share(0, 0) && !vision::image_decode_solo(0, 0) && vision::image_release_due(0, 0, 0));
    // Decode past the prompt but below a rounded boundary (override_until > prompt length): solo and eager.
    CHECK(vision::image_decode_solo(20, 17) && vision::image_decode_solo(20, 19) && !vision::image_decode_solo(20, 20));
    CHECK(!vision::image_decode_solo(until, prompt));  // boundary inside the prompt: joins cohorts from its first row
    // Release: only past the boundary and with no thread holding the scope open.
    CHECK(!vision::image_release_due(20, 19, 0) && !vision::image_release_due(20, 20, 1) && vision::image_release_due(20, 20, 0));
    CHECK(vision::image_rows_below(until, 15) && !vision::image_rows_below(until, 16));
}

struct FakePrompt {
    int opens = 0, closes = 0;
};
struct FakeHooks {
    explicit FakeHooks(FakePrompt& p) : p_(p) { ++p_.opens; }
    ~FakeHooks() { ++p_.closes; }
    FakeHooks(const FakeHooks&) = delete;
    FakeHooks& operator=(const FakeHooks&) = delete;
    FakePrompt& p_;
};
using FakeScope = vision::ImageScopeThread<FakePrompt, FakeHooks>;
using FakeUse = vision::ImageScopeUse<FakePrompt, FakeHooks>;
using FakeSuspend = vision::ImageScopeSuspend<FakePrompt, FakeHooks>;
bool logic_throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

void test_image_scope_entry() {
    FakePrompt a, c;
    CHECK(FakeScope::current() == nullptr);
    {
        const FakeUse none(nullptr);  // text: nothing opens
        CHECK(!none.entered() && FakeScope::current() == nullptr);
    }
    {
        const FakeUse use(&a);
        CHECK(use.entered() && FakeScope::current() == &a && a.opens == 1);
        {
            const FakeUse again(&a);  // the same request inside its own guard: no-op
            CHECK(!again.entered() && a.opens == 1);
        }
        CHECK(FakeScope::current() == &a && a.closes == 0);
        // Another request while one is open on this thread: refused, nothing opened.
        CHECK(logic_throws([&] { const FakeUse nested(&c); }));
        CHECK(c.opens == 0 && FakeScope::current() == &a);
        // Service turn: the parked request closes, another one runs, the parked one reopens.
        {
            const FakeSuspend parked;
            CHECK(parked.suspended() == &a && FakeScope::current() == nullptr && a.closes == 1);
            {
                const FakeUse turn(&c);
                CHECK(turn.entered() && FakeScope::current() == &c);
            }
            CHECK(c.opens == 1 && c.closes == 1 && FakeScope::current() == nullptr);
        }
        CHECK(FakeScope::current() == &a && a.opens == 2);
        // Another thread (the prefill worker) enters the same request independently of this thread's state.
        bool worker_ok = false;
        std::thread worker([&] {
            const bool fresh = FakeScope::current() == nullptr;
            const FakeUse w(&a);
            worker_ok = fresh && w.entered() && FakeScope::current() == &a;
        });
        worker.join();
        CHECK(worker_ok && a.opens == 3 && a.closes == 2 && FakeScope::current() == &a);
    }
    CHECK(FakeScope::current() == nullptr && a.opens == a.closes);
    {
        const FakeSuspend idle;  // nothing open: nothing to reopen
        CHECK(idle.suspended() == nullptr);
    }
    CHECK(FakeScope::current() == nullptr);
}

void test_qwen38_27b_binding_and_safetensors() {
    const auto lm = qwen_vision::qwen3_8_27b_binding();
    CHECK(lm.hidden == 5120 && lm.vocab == 248320);
    CHECK(lm.image_token == 248056 && lm.vision_start == 248053 && lm.vision_end == 248054);
    CHECK(lm.mrope.sections[0] == 11 && lm.mrope.sections[1] == 11 && lm.mrope.sections[2] == 10 && lm.mrope.interleaved);

    qwen_vision::VisionConfig v = qwen_vision::qwen3_8_27b_tower_config();
    CHECK(v.layers == 27 && v.width == 1152 && v.heads == 16 && v.mlp_width == 4304);
    CHECK(v.patch == 16 && v.merge == 2 && v.pos_grid == 48 && v.projection == 5120);
    CHECK(!throws([&] { qwen_vision::require_qwen3_8_27b_tower(v); }));
    CHECK(!throws([&] { qwen_vision::require_vision_matches_language(v, lm); }));
    v.projection = 2048;  // Qwen4 tower refused for Qwen3.8-27B
    CHECK(throws([&] { qwen_vision::require_qwen3_8_27b_tower(v); }));
    CHECK(throws([&] { qwen_vision::require_vision_matches_language(v, lm); }));

    // Image prompt binding and rotary axis table match Qwen3.8-27B config.json.
    const auto pb = qwen_vision::qwen38_27b_image_prompt_binding();
    CHECK(pb.width == 5120 && pb.image_token == 248056 && pb.multi_axis);
    const auto axis = qwen_vision::qwen38_27b_rotary_axis();
    CHECK(axis == qwen_vision::qwen4_rotary_axis());
    // Quick plan check at hidden width 5120.
    session::EmbedRows img;
    img.rows = 4;
    img.width = 5120;
    img.real_token_id = 248056;
    img.data.assign(4U * 5120U, 0x3c00U);
    const std::vector<std::uint32_t> prompt{1, 2, 248053, 248056, 248056, 248056, 248056, 248054, 9};
    const vision::ImageRowsInput in[1]{{&img, 2, 2}};
    const auto plan = vision::plan_image_prompt(prompt, in, pb, 32);
    CHECK(plan.spans.size() == 1 && plan.spans[0].first == 3 && plan.spans[0].count == 4);
    CHECK(plan.image_rows() == 4 && plan.override_until(1) == 7);
    CHECK(plan.positions[7] == (std::array<std::int64_t, 3>{7, 7, 7}));
    CHECK(plan.positions[8] == (std::array<std::int64_t, 3>{8, 8, 8}));

    // Build a synthetic BF16 safetensors matching small_file() and compare encoder + projector output bit-for-bit.
    const auto bf16 = [](float x) -> std::uint16_t { return vision::to_bf16(x); };
    const auto make_st = [&](const std::string& patch_dtype, bool drop_fc2_bias, bool bad_shape) {
        const File f = small_file();
        const auto get_t = [&](const std::string& name) -> const TensorData& {
            for (const auto& t : f.tensors)
                if (t.name == name) return t;
            throw std::logic_error("missing " + name);
        };
        struct Entry {
            std::string name;
            std::string dtype;
            std::vector<std::uint64_t> shape;
            std::vector<std::byte> bytes;
        };
        std::vector<Entry> entries;
        const auto push_bf16 = [&](std::string name, std::vector<std::uint64_t> shape, const std::vector<float>& vals) {
            std::vector<std::byte> raw(vals.size() * 2U);
            for (std::size_t i = 0; i < vals.size(); ++i) {
                const std::uint16_t h = bf16(vals[i]);
                std::memcpy(raw.data() + i * 2U, &h, 2U);
            }
            entries.push_back({std::move(name), "BF16", std::move(shape), std::move(raw)});
        };
        // Interleave k0 and k1 into [W, 3, 2, patch, patch].
        {
            const auto& k0 = get_t("v.patch_embd.weight").data;
            const auto& k1 = get_t("v.patch_embd.weight.1").data;
            const std::size_t pp = static_cast<std::size_t>(kPatch * kPatch);
            std::vector<float> merged(kW * 3U * 2U * pp);
            for (std::size_t o = 0; o < kW; ++o)
                for (std::size_t c = 0; c < 3U; ++c)
                    for (std::size_t k = 0; k < pp; ++k) {
                        merged[((o * 3U + c) * 2U + 0U) * pp + k] = k0[(o * 3U + c) * pp + k];
                        merged[((o * 3U + c) * 2U + 1U) * pp + k] = k1[(o * 3U + c) * pp + k];
                    }
            if (patch_dtype == "F32") {
                std::vector<std::byte> raw(merged.size() * 4U);
                std::memcpy(raw.data(), merged.data(), raw.size());
                entries.push_back({"model.visual.patch_embed.proj.weight", "F32", {kW, 3, 2, kPatch, kPatch}, std::move(raw)});
            } else {
                push_bf16("model.visual.patch_embed.proj.weight", {kW, 3, 2, kPatch, kPatch}, merged);
            }
        }
        push_bf16("model.visual.patch_embed.proj.bias", {kW}, get_t("v.patch_embd.bias").data);
        push_bf16("model.visual.pos_embed.weight", {kGrid * kGrid, kW}, get_t("v.position_embd.weight").data);
        push_bf16("model.visual.merger.norm.weight", {kW}, get_t("v.post_ln.weight").data);
        push_bf16("model.visual.merger.norm.bias", {kW}, get_t("v.post_ln.bias").data);
        for (std::uint64_t l = 0; l < kLayers; ++l) {
            const std::string sp = "model.visual.blocks." + std::to_string(l) + ".";
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            push_bf16(sp + "norm1.weight", {kW}, get_t(gp + "ln1.weight").data);
            push_bf16(sp + "norm1.bias", {kW}, get_t(gp + "ln1.bias").data);
            push_bf16(sp + "norm2.weight", {kW}, get_t(gp + "ln2.weight").data);
            push_bf16(sp + "norm2.bias", {kW}, get_t(gp + "ln2.bias").data);
            push_bf16(sp + "attn.qkv.weight", {3 * kW, kW}, get_t(gp + "attn_qkv.weight").data);
            push_bf16(sp + "attn.qkv.bias", {3 * kW}, get_t(gp + "attn_qkv.bias").data);
            push_bf16(sp + "attn.proj.weight", {kW, kW}, get_t(gp + "attn_out.weight").data);
            push_bf16(sp + "attn.proj.bias", {kW}, get_t(gp + "attn_out.bias").data);
            push_bf16(sp + "mlp.linear_fc1.weight", {kM, kW}, get_t(gp + "ffn_up.weight").data);
            push_bf16(sp + "mlp.linear_fc1.bias", {kM}, get_t(gp + "ffn_up.bias").data);
            push_bf16(sp + "mlp.linear_fc2.weight", {kW, kM}, get_t(gp + "ffn_down.weight").data);
            push_bf16(sp + "mlp.linear_fc2.bias", {kW}, get_t(gp + "ffn_down.bias").data);
        }
        push_bf16("model.visual.merger.linear_fc1.weight", {4 * kW, 4 * kW}, get_t("mm.0.weight").data);
        push_bf16("model.visual.merger.linear_fc1.bias", {4 * kW}, get_t("mm.0.bias").data);
        push_bf16("model.visual.merger.linear_fc2.weight", {bad_shape ? kP + 1 : kP, 4 * kW},
                  bad_shape ? std::vector<float>((kP + 1) * 4 * kW, 0.0F) : get_t("mm.2.weight").data);
        if (!drop_fc2_bias) push_bf16("model.visual.merger.linear_fc2.bias", {kP}, get_t("mm.2.bias").data);

        std::string header = "{";
        std::size_t off = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (i) header += ",";
            const auto& e = entries[i];
            header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (std::size_t d = 0; d < e.shape.size(); ++d) {
                if (d) header += ",";
                header += std::to_string(e.shape[d]);
            }
            const std::size_t end = off + e.bytes.size();
            header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
        }
        header += "}";
        auto buf = std::make_shared<std::vector<std::byte>>(8U + header.size() + off);
        const std::uint64_t hlen = header.size();
        std::memcpy(buf->data(), &hlen, 8U);
        std::memcpy(buf->data() + 8U, header.data(), header.size());
        std::size_t pos = 8U + header.size();
        for (const auto& e : entries) {
            std::memcpy(buf->data() + pos, e.bytes.data(), e.bytes.size());
            pos += e.bytes.size();
        }
        return weight::view_source(*buf, buf);
    };

    qwen_vision::VisionConfig small_cfg;
    small_cfg.layers = static_cast<std::uint32_t>(kLayers);
    small_cfg.width = static_cast<std::uint32_t>(kW);
    small_cfg.heads = 2;
    small_cfg.mlp_width = static_cast<std::uint32_t>(kM);
    small_cfg.patch = static_cast<std::uint32_t>(kPatch);
    small_cfg.merge = static_cast<std::uint32_t>(kMerge);
    small_cfg.pos_grid = static_cast<std::uint32_t>(kGrid);
    small_cfg.projection = static_cast<std::uint32_t>(kP);
    small_cfg.eps = 1e-6F;
    small_cfg.mean = {0.5F, 0.5F, 0.5F};
    small_cfg.stddev = {0.5F, 0.5F, 0.5F};

    auto st_weights = qwen_vision::load_qwen_vision_safetensors(make_st("BF16", false, false), small_cfg);
    const auto vc = qwen_vision::validate_vision(st_weights.info());
    CHECK(vc.layers == kLayers && vc.width == kW && vc.projection == kP && vc.pos_grid == kGrid);
    qwen_vision::VisionAdapter sa(vc, kSha, small_lm(), small_recipe());
    vision::EncoderWeights sw;
    sa.bind(st_weights, sw);
    const auto ec = sa.config();
    vision::validate(ec, sw);
    const vision::Image im = synthetic_image(24, 16);
    const vision::PatchGrid g = sa.patches(im);
    const vision::PositionInputs pos = sa.positions(ec, sw, g);
    vision::ReferenceEncoder s_enc(ec, sw);
    vision::EncoderOutput s_hidden = s_enc.encode(g, pos);
    const std::vector<float> s_rows = sa.project_f32(s_hidden, g, s_enc);
    CHECK(s_rows.size() == 24U * kP);
    for (const float x : s_rows) CHECK(std::isfinite(x));

    // Compare against the GGUF path with identical BF16-rounded weights: must match bit-for-bit.
    File gf = small_file();
    for (auto& t : gf.tensors)
        for (float& x : t.data) x = vision::from_bf16(vision::to_bf16(x));
    auto g_weights = gf.weights();
    qwen_vision::VisionAdapter ga(qwen_vision::validate_vision(g_weights.info()), kSha, small_lm(), small_recipe());
    vision::EncoderWeights gw;
    ga.bind(g_weights, gw);
    vision::ReferenceEncoder g_enc(ga.config(), gw);
    vision::EncoderOutput g_hidden = g_enc.encode(g, ga.positions(ga.config(), gw, g));
    const std::vector<float> g_rows = ga.project_f32(g_hidden, g, g_enc);
    CHECK(s_rows == g_rows);

    // Refusals: wrong dtype, missing tensor, wrong shape.
    CHECK(throws([&] { (void)qwen_vision::load_qwen_vision_safetensors(make_st("F32", false, false), small_cfg); }));
    CHECK(throws([&] { (void)qwen_vision::load_qwen_vision_safetensors(make_st("BF16", true, false), small_cfg); }));
    CHECK(throws([&] { (void)qwen_vision::load_qwen_vision_safetensors(make_st("BF16", false, true), small_cfg); }));
}

}  // namespace

int main() {
    try {
        test_validate();
        test_binding();
        test_resize_table();
        test_tower_and_span();
        test_mrope_axis();
        test_engine_rows();
        test_image_prompt_plan();
        test_image_requests_keys();
        test_image_requests_predicates();
        test_image_scope_entry();
        test_qwen38_27b_binding_and_safetensors();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    if (failures) {
        std::fprintf(stderr, "qwen-vision: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qwen-vision: ok\n");
    return 0;
}
