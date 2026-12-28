// Cross-adapter high-resolution and extreme-aspect-ratio size-table host test.
// Verifies for every vision adapter that implements rows_for_size():
//   - resize().max_rows is within the 14-bit span limit (session::kEmbedMaxRows == 16,384)
//   - for every image size in the table, either:
//       rows_for_size(w, h) == layout(grid).rows() <= resize().max_rows <= kEmbedMaxRows
//     or the adapter cleanly refuses with std::invalid_argument (zero silent overflow or mismatch).
#include "glm/vision/glm_vision.hpp"
#include "hy4/vision/hy4_vision.hpp"
#include "inkling2/inkling2_vision.hpp"
#include "minimax/vision/minimax_vision.hpp"
#include "qwen/vision/qwen_vision.hpp"
#include "strix/session/embed_rows.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;
#define CHECK_MSG(cond, msg)                                                                           \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " [" << (msg) << "]: " #cond "\n"; \
            ++failures;                                                                                \
        }                                                                                              \
    } while (0)

struct SizeCase {
    int w;
    int h;
    const char* label;
};

constexpr std::array<SizeCase, 16> kSizeTable = {{
    {1024, 1024, "1024x1024"},
    {2048, 2048, "2048x2048"},
    {3840, 2160, "3840x2160"},
    {2160, 3840, "2160x3840"},
    {4096, 4096, "4096x4096"},
    {1024, 4096, "1024x4096"},
    {4096, 1024, "4096x1024"},
    {512, 2048, "1:4 portrait"},
    {2048, 512, "4:1 landscape"},
    {2048, 8192, "1:4 highres portrait"},
    {1, 200, "1:200 tiny portrait"},
    {200, 1, "200:1 tiny landscape"},
    {32, 6400, "1:200 mid portrait"},
    {6400, 32, "200:1 mid landscape"},
    {200, 40000, "1:200 huge portrait"},
    {40000, 200, "200:1 huge landscape"},
}};

using GridBuilder = std::function<strix::vision::PatchGrid(int, int)>;

void verify_adapter(const char* name, const strix::vision::VisionAdapter& adapter, const GridBuilder& build_grid) {
    const auto rule = adapter.resize();
    CHECK_MSG(rule.max_rows > 0U && rule.max_rows <= strix::session::kEmbedMaxRows, name);

    for (const auto& sc : kSizeTable) {
        const std::string tag = std::string(name) + " " + sc.label;
        bool rows_threw = false;
        std::uint64_t rows = 0;
        try {
            rows = adapter.rows_for_size(sc.w, sc.h);
        } catch (const std::invalid_argument&) {
            rows_threw = true;
        }

        bool grid_threw = false;
        strix::vision::PatchGrid grid;
        try {
            grid = build_grid(sc.w, sc.h);
        } catch (const std::invalid_argument&) {
            grid_threw = true;
        }

        if (rows_threw || grid_threw) {
            CHECK_MSG(rows_threw && grid_threw, tag + " refusal agreement");
            continue;
        }

        const auto lay = adapter.layout(grid);
        CHECK_MSG(rows > 0U, tag);
        CHECK_MSG(rows == lay.rows(), tag + " rows_for_size == layout().rows()");
        CHECK_MSG(lay.rows() <= rule.max_rows, tag + " layout().rows() <= max_rows");
        CHECK_MSG(lay.rows() <= strix::session::kEmbedMaxRows, tag + " layout().rows() <= kEmbedMaxRows");
    }
}

void test_hy4() {
    const strix::hy4::VisionConfig cfg;
    const strix::hy4::VisionAdapter adapter(cfg, std::string(64, 'a'));
    verify_adapter("hy4", adapter, [&](int w, int h) {
        const auto sz = adapter.target(w, h);
        strix::vision::PatchGrid g;
        g.grid_h = static_cast<unsigned>(sz.height / static_cast<int>(cfg.patch));
        g.grid_w = static_cast<unsigned>(sz.width / static_cast<int>(cfg.patch));
        g.rows = g.grid_h * g.grid_w;
        return g;
    });
}

void test_qwen() {
    const auto cfg = strix::qwen_vision::qwen3_8_27b_tower_config();
    const auto lm = strix::qwen_vision::qwen3_8_27b_binding();
    const strix::qwen_vision::VisionAdapter adapter(cfg, std::string(64, 'b'), lm);
    verify_adapter("qwen", adapter, [&](int w, int h) {
        const auto sz = adapter.target(w, h);
        strix::vision::PatchGrid g;
        g.grid_h = static_cast<unsigned>(sz.height / static_cast<int>(cfg.patch));
        g.grid_w = static_cast<unsigned>(sz.width / static_cast<int>(cfg.patch));
        g.rows = g.grid_h * g.grid_w;
        return g;
    });
}

void test_glm() {
    strix::glm::VisionConfig cfg;
    cfg.layers = 24;
    cfg.width = 1536;
    cfg.heads = 12;
    cfg.mlp_width = 4096;
    cfg.patch = 14;
    cfg.merge = 2;
    cfg.merged_width = 1536;
    cfg.projection = strix::glm::kLanguageHidden;
    cfg.projector_mlp = 4096;
    cfg.min_pixels = 3136;
    cfg.max_pixels = std::uint64_t{4096} * 28U * 28U;
    cfg.eps = 1e-5F;
    cfg.mean = {0.48145466F, 0.4578275F, 0.40821073F};
    cfg.stddev = {0.26862954F, 0.26130258F, 0.27577711F};
    const strix::glm::VisionAdapter adapter(cfg, std::string(64, 'c'), strix::glm::kImageToken);
    verify_adapter("glm", adapter, [&](int w, int h) {
        const auto cv = adapter.target(w, h);
        strix::vision::PatchGrid g;
        g.grid_h = static_cast<unsigned>(cv.canvas.height / static_cast<int>(cfg.patch));
        g.grid_w = static_cast<unsigned>(cv.canvas.width / static_cast<int>(cfg.patch));
        g.rows = g.grid_h * g.grid_w;
        return g;
    });
}

void test_minimax() {
    const strix::minimax::VisionConfig cfg;
    const strix::minimax::VisionAdapter adapter(cfg, std::string(64, 'd'));
    verify_adapter("minimax", adapter, [&](int w, int h) {
        const auto sz = adapter.target(w, h);
        strix::vision::PatchGrid g;
        g.grid_h = static_cast<unsigned>(sz.height / static_cast<int>(cfg.patch));
        g.grid_w = static_cast<unsigned>(sz.width / static_cast<int>(cfg.patch));
        g.rows = g.grid_h * g.grid_w;
        return g;
    });
}

void test_inkling2() {
    const strix::inkling2::VisionSpec spec;
    const strix::inkling2::VisionAdapter adapter(spec, std::string(64, 'e'), strix::inkling2::VisionIdentity::axial_v1);
    verify_adapter("inkling2", adapter, [&](int w, int h) {
        const unsigned cell = spec.patch * spec.merge;
        const auto fit = strix::inkling2::vision_fit(static_cast<unsigned>(w), static_cast<unsigned>(h),
                                                     strix::inkling2::kVisionDefaultMaxTokens, cell);
        const unsigned ch = (fit.height + cell - 1U) / cell;
        const unsigned cw = (fit.width + cell - 1U) / cell;
        strix::vision::PatchGrid g;
        g.grid_h = ch * spec.merge;
        g.grid_w = cw * spec.merge;
        g.rows = g.grid_h * g.grid_w + 1U;  // +1 for class token row
        return g;
    });
}

}  // namespace

int main() {
    test_hy4();
    test_qwen();
    test_glm();
    test_minimax();
    test_inkling2();
    if (failures == 0) {
        std::cout << "vision-size-table tests PASS\n";
        return 0;
    }
    std::cerr << "vision-size-table tests FAILED (" << failures << ")\n";
    return 1;
}
