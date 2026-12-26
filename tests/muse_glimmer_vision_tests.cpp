#include "strix/models/muse_glimmer/vision.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix;
using namespace strix::models::muse_glimmer;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

bool near(float a, float b, float tol = 1e-3F) {
    return std::fabs(a - b) <= tol;
}

void test_dequant() {
    using numeric::f16_bits::f32_to_f16_bits;
    // INT4 affine gs=32: q_even = low nibble, q_odd = high nibble; val = q * scale + min
    std::vector<std::uint8_t> packed(16);
    for (std::size_t i = 0; i < 16; ++i) packed[i] = static_cast<std::uint8_t>((i % 16) | (((15 - i) % 16) << 4));
    const std::uint16_t scale = f32_to_f16_bits(0.25F);
    const std::uint16_t minv = f32_to_f16_bits(-1.5F);
    std::vector<std::uint16_t> out(32);
    dequant_int4_affine_bf16(packed.data(), &scale, &minv, 1, 32, 32, out.data());
    for (std::size_t i = 0; i < 16; ++i) {
        const float e0 = static_cast<float>(i) * 0.25F - 1.5F;
        const float e1 = static_cast<float>(15 - i) * 0.25F - 1.5F;
        require(near(vision::from_bf16(out[2 * i]), e0, 0.02F), "int4 even nibble");
        require(near(vision::from_bf16(out[2 * i + 1]), e1, 0.02F), "int4 odd nibble");
    }

    // INT8 sym gs=32: val = q * scale
    std::vector<std::int8_t> i8(32);
    for (std::size_t i = 0; i < 32; ++i) i8[i] = static_cast<std::int8_t>(static_cast<int>(i) - 16);
    const std::uint16_t s8 = f32_to_f16_bits(0.125F);
    dequant_int8_sym_bf16(i8.data(), &s8, 1, 32, 32, out.data());
    for (std::size_t i = 0; i < 32; ++i) {
        require(near(vision::from_bf16(out[i]), static_cast<float>(i8[i]) * 0.125F, 0.02F), "int8 sym");
    }

    // FP8 E4M3 + UE8M0: 0x38 is 1.0 in E4M3, 127 is 2^0 = 1.0 in UE8M0
    std::vector<std::uint8_t> fp8(32, 0x38);
    fp8[0] = 0x40;  // 2.0
    fp8[1] = 0xB8;  // -1.0
    const std::uint8_t ue = 128;  // 2^1 = 2.0
    dequant_fp8_e4m3_ue8m0_bf16(fp8.data(), &ue, 1, 32, 32, out.data());
    require(near(vision::from_bf16(out[0]), 4.0F, 0.01F), "fp8 2*2");
    require(near(vision::from_bf16(out[1]), -2.0F, 0.01F), "fp8 -1*2");
    require(near(vision::from_bf16(out[2]), 2.0F, 0.01F), "fp8 1*2");
}

void test_unshuffle_and_window() {
    // 4x4 patch grid, width=2, merge=2 -> 2x2 merged tokens, each length 2*4=8
    // feature c*4 + dy*2 + dx
    const unsigned gh = 4, gw = 4, W = 2, M = 2;
    std::vector<float> raster(gh * gw * W);
    for (unsigned y = 0; y < gh; ++y)
        for (unsigned x = 0; x < gw; ++x)
            for (unsigned c = 0; c < W; ++c)
                raster[(y * gw + x) * W + c] = static_cast<float>(y * 100 + x * 10 + c);
    std::vector<float> merged(4 * W * 4);
    muse_unshuffle_cells(raster.data(), gh, gw, W, M, merged.data());
    // Token (my=1, mx=0) -> index 2: covers y in {2,3}, x in {0,1}
    const float* t2 = merged.data() + 2 * 8;
    // c=0: (2,0)=200, (2,1)=210, (3,0)=300, (3,1)=310
    require(near(t2[0], 200.0F) && near(t2[1], 210.0F) && near(t2[2], 300.0F) && near(t2[3], 310.0F), "unshuffle c0");
    // c=1: (2,0)=201, (2,1)=211, (3,0)=301, (3,1)=311
    require(near(t2[4], 201.0F) && near(t2[5], 211.0F) && near(t2[6], 301.0F) && near(t2[7], 311.0F), "unshuffle c1");

    // Window->raster scatter check
    std::vector<std::uint16_t> ys{0, 1, 0, 1}, xs{0, 0, 1, 1};
    std::vector<float> src{10, 11, 20, 21, 30, 31, 40, 41};
    std::vector<float> dst(8, -1.0F);
    muse_window_to_raster(src.data(), 4, 2, ys, xs, 2, 2, dst.data());
    require(near(dst[0], 10.0F) && near(dst[2], 30.0F) && near(dst[4], 20.0F) && near(dst[6], 40.0F), "window->raster");
}

void test_adapter_patch_and_window_layers() {
    MuseVisionConfig cfg;
    cfg.layers = 4;
    cfg.width = 16;
    cfg.heads = 2;
    cfg.mlp_width = 32;
    cfg.patch_size = 14;
    cfg.patch_temporal = 2;
    cfg.merge_size = 2;
    cfg.pos_emb_height = 2;  // tiny window (2x2 patches) to test tiling!
    cfg.pos_emb_width = 2;
    cfg.full_attention_layers = {false, false, false, true};
    cfg.projector_hidden_size = 8;
    cfg.text_hidden_size = 12;
    cfg.max_image_tokens = 16;

    MuseVisionAdapter adapter(cfg, "test-id");
    auto ec = adapter.config();
    vision::validate(ec);
    require(ec.head_dim() == 8 && ec.full_attention_layers.size() == 4 && ec.full_attention_layers[3] && !ec.full_attention_layers[0], "encoder config");
    require(ec.embed_norm && ec.final_norm && !ec.patch_bias, "muse norm/bias flags");

    // Image 56x56 -> 4x4 patches (16 rows), 4 windows of 2x2 patches
    vision::Image img;
    img.width = 56;
    img.height = 56;
    img.rgb.assign(56 * 56 * 3, 255);  // all white -> normalized +1.0
    // Mark top-left pixel red (255, 0, 0) -> (+1, -1, -1)
    img.rgb[0] = 255; img.rgb[1] = 0; img.rgb[2] = 0;
    const auto grid = adapter.patches(img);
    require(grid.rows == 16 && grid.grid_h == 4 && grid.grid_w == 4, "4x4 grid");
    require(grid.tile_end.size() == 4 && grid.tile_end[0] == 4 && grid.tile_end[3] == 16, "4 tiles of 4 patches");
    // Patch layout [T, C, ph, pw]: t=0, c=0,1,2 at (0,0) and t=1, c=0,1,2 at (0,0)
    const unsigned p2 = 14 * 14, frame = 3 * p2;
    require(near(grid.data[0], 1.0F, 1e-3F) && near(grid.data[p2], -1.0F, 1e-3F) && near(grid.data[2 * p2], -1.0F, 1e-3F), "t=0 RGB");
    require(near(grid.data[frame + 0], 1.0F, 1e-3F) && near(grid.data[frame + p2], -1.0F, 1e-3F) && near(grid.data[frame + 2 * p2], -1.0F, 1e-3F), "t=1 RGB");

    const auto lay = adapter.layout(grid);
    require(lay.rows() == 4 && lay.grid_h == 2 && lay.grid_w == 2 && lay.real_token_id == 200092, "span layout");

    // Verify full_attention_layers executes cleanly on ReferenceEncoder!
    vision::EncoderWeights w;
    const auto mk = [&](std::size_t r, std::size_t c, float val) {
        w.owned.emplace_back(r * c, val);
        return vision::Tensor{w.owned.back().data(), vision::Tensor::Type::f32, r, c};
    };
    w.patch_w = mk(ec.width, ec.patch_dim(), 0.01F);
    w.pos_embed = mk(cfg.pos_emb_height * cfg.pos_emb_width, ec.width, 0.02F);
    w.embed_norm_w = mk(ec.width, 1, 1.0F);
    w.embed_norm_b = mk(ec.width, 1, 0.0F);
    w.final_norm_w = mk(ec.width, 1, 1.0F);
    w.final_norm_b = mk(ec.width, 1, 0.0F);
    w.blocks.resize(ec.layers);
    for (unsigned l = 0; l < ec.layers; ++l) {
        auto& b = w.blocks[l];
        b.norm1_w = mk(ec.width, 1, 1.0F); b.norm1_b = mk(ec.width, 1, 0.0F);
        b.qkv_w = mk(3 * ec.width, ec.width, 0.01F); b.qkv_b = mk(3 * ec.width, 1, 0.0F);
        b.out_w = mk(ec.width, ec.width, 0.01F); b.out_b = mk(ec.width, 1, 0.0F);
        b.norm2_w = mk(ec.width, 1, 1.0F); b.norm2_b = mk(ec.width, 1, 0.0F);
        b.mlp1_w = mk(ec.mlp_width, ec.width, 0.01F); b.mlp1_b = mk(ec.mlp_width, 1, 0.0F);
        b.mlp2_w = mk(ec.width, ec.mlp_width, 0.01F); b.mlp2_b = mk(ec.width, 1, 0.0F);
    }
    adapter.fc1_w_ = mk(cfg.projector_hidden_size, ec.width * 4, 0.02F);
    adapter.fc2_w_ = mk(cfg.projector_hidden_size, cfg.projector_hidden_size, 0.02F);
    adapter.proj_w_ = mk(cfg.text_hidden_size, cfg.projector_hidden_size, 0.02F);

    vision::ReferenceEncoder ref(ec, w);
    const auto pos = adapter.positions(ec, w, grid);
    // Verify 2D RoPE [W, H] order: for a row with y != x, first half encodes x, second half encodes y.
    const unsigned half = ec.head_dim() / 2U, nf = half / 2U;
    bool checked_axis = false;
    for (unsigned r = 0; r < grid.rows; ++r) {
        if (grid.x[r] != grid.y[r] && grid.x[r] > 0 && grid.y[r] == 0) {
            require(pos.angles[std::size_t{r} * half + 0] > 0.0F, "rope first axis is x (W)");
            require(pos.angles[std::size_t{r} * half + nf] == 0.0F, "rope second axis is y (H)");
            checked_axis = true;
            break;
        }
    }
    require(checked_axis, "found (y=0, x>0) row for rope axis check");
    auto hidden = ref.encode(grid, pos);
    require(hidden.rows == 16 && hidden.width == 16, "ref encode output");
    vision::ProjectedRows proj;
    adapter.project(hidden, grid, ref, proj);
    require(proj.rows == 4 && proj.width == 12 && proj.bf16.size() == 48, "projected output");
    for (auto b : proj.bf16) require(std::isfinite(vision::from_bf16(b)), "finite projected values");
}

void test_real_checkpoint(const std::filesystem::path& root) {
    for (const char* variant : {"Muse-Glimmer-1.5-30B-INT4", "Muse-Glimmer-1.5-30B-NVFP4"}) {
        const auto dir = root / variant;
        if (!std::filesystem::is_directory(dir)) continue;
        auto cfg = load_vision_config(dir);
        require(cfg.has_value(), "load_vision_config");
        require(cfg->layers == 50 && cfg->width == 1536 && cfg->heads == 16 && cfg->mlp_width == 8960, "tower dims");
        require(cfg->patch_size == 14 && cfg->patch_temporal == 2 && cfg->merge_size == 2, "patch geom");
        require(cfg->pos_emb_height == 32 && cfg->pos_emb_width == 32 && cfg->use_ij_pos_encoding, "pos emb");
        require(cfg->full_attention_layers.size() == 50 && !cfg->full_attention_layers[0] && cfg->full_attention_layers[3] && cfg->full_attention_layers[49], "layer types");
        require(cfg->projector_hidden_size == 4096 && cfg->text_hidden_size == 6656 && cfg->image_token_id == 200092, "projector/lm dims");
        require(has_vision_weights(dir), "has_vision_weights");
        MuseVisionAdapter adapter(*cfg, "check");
        vision::validate(adapter.config());
        require(adapter.rows_for_size(448, 448) == 256, "448x448 -> 256 tokens");
        require(adapter.rows_for_size(224, 224) == 64, "224x224 -> 64 tokens");
        std::cout << "Verified vision metadata: " << variant << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) try {
    test_dequant();
    test_unshuffle_and_window();
    test_adapter_patch_and_window_layers();
    if (argc >= 2) test_real_checkpoint(argv[1]);
    std::cout << "muse_glimmer_vision_tests PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
