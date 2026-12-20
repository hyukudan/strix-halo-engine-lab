// MiniMax-H3-Image native CUDA sm_120a runner & benchmark CLI.
// Reuses shared ImageConfig, SafeTensors, TorchCpuGenerator, sample_image, ImageVae, and PNG writer.

#include "h3/block/image_policy.hpp"
#include "h3/block/torch_rng.hpp"
#include "h3/common/png.hpp"
#include "h3/cuda/h3_cuda_backend.hpp"
#include "h3/gemm/ref.hpp"
#include "h3/vae/image.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace b = strix::h3::block;
namespace v = strix::h3::vae;
namespace c = strix::h3::cuda;

namespace {

struct Args {
    std::string dit;
    std::string vae;
    std::string output = "h3_cuda_out.png";
    std::uint32_t width = 1024;
    std::uint32_t height = 1024;
    std::uint32_t text_len = 256;
    std::uint32_t seed = 42;
    std::uint32_t warmup = 1;
    bool no_vae = false;
    bool no_png = false;
};

std::uint32_t parse_u32(const std::string& s) {
    return static_cast<std::uint32_t>(std::stoul(s));
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
            return std::string(argv[++i]);
        };
        if (k == "--dit") a.dit = val();
        else if (k == "--vae") a.vae = val();
        else if (k == "--output") a.output = val();
        else if (k == "--width") a.width = parse_u32(val());
        else if (k == "--height") a.height = parse_u32(val());
        else if (k == "--text-len") a.text_len = parse_u32(val());
        else if (k == "--seed") a.seed = parse_u32(val());
        else if (k == "--warmup") a.warmup = parse_u32(val());
        else if (k == "--no-vae") a.no_vae = true;
        else if (k == "--no-png") a.no_png = true;
        else if (k == "--help") {
            std::cout << "strix-h3-image-cuda --dit DIT.safetensors [--vae VAE.safetensors] "
                         "[--width W] [--height H] [--text-len L] [--seed N] [--warmup K] "
                         "[--output PNG] [--no-vae] [--no-png]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }
    if (a.dit.empty()) throw std::invalid_argument("--dit is required");
    return a;
}

std::vector<std::uint16_t> narrow(const std::vector<float>& x) {
    std::vector<std::uint16_t> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = b::tob(x[i]);
    return y;
}

std::vector<float> widen(const std::vector<std::uint16_t>& x) {
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = b::bf(x[i]);
    return y;
}

void print_vram(const char* tag) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const double used_gb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
        const double total_gb = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        std::cout << "{\"vram\":\"" << tag << "\",\"used_gb\":" << used_gb
                  << ",\"total_gb\":" << total_gb << "}\n";
    }
}

std::uint64_t fnv1a_f32(const std::vector<float>& x) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(x.data());
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < x.size() * 4; ++i) h = (h ^ bytes[i]) * 1099511628211ULL;
    return h;
}

bool all_finite(const std::vector<float>& x) {
    for (float v : x) if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    const Args a = parse_args(argc, argv);

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        throw std::runtime_error("failed to query CUDA device 0");
    }
    std::cout << "{\"device\":\"" << prop.name << "\",\"sm\":" << prop.major << prop.minor
              << ",\"sms\":" << prop.multiProcessorCount
              << ",\"vram_gb\":" << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0))
              << "}\n";

    // Use standard released PDD 6-step sigmas (same as ImageConfig::load fallback)
    const b::ImageConfig cfg = b::ImageConfig::load("");
    const auto L = b::ImageConfig::layout(a.text_len, a.width, a.height);
    std::cout << "{\"width\":" << a.width << ",\"height\":" << a.height
              << ",\"text_len\":" << a.text_len << ",\"packed_tokens\":" << L.seq_len
              << ",\"steps\":6,\"cfg\":false}\n";
    std::cout << "{\"te_note\":\"ComfyUI qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors uses single-file format; "
                 "using deterministic synthetic conditioning for DiT+VAE GPU benchmark\"}\n";

    // 1. Load DiT weights onto GPU 0
    const auto t_load0 = std::chrono::steady_clock::now();
    b::SafeTensors st(a.dit, b::CheckpointNames::image_dit);
    auto g = b::load_global(st, b::ImageConfig::weights_policy(st));
    if (g.pdd_steps != 6) throw std::runtime_error("expected 6 PDD heads in DiT checkpoint");
    g.pdd_fused = true;
    b::ImageBlockSource source(st, g, cfg);

    c::CudaDitEngine dit(g);
    dit.load_blocks(source, L.seq_len);
    const double dit_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::cout << "{\"stage\":\"dit_load\",\"seconds\":" << dit_load_s
              << ",\"dit_resident_gb\":" << (static_cast<double>(dit.resident_bytes()) / (1024.0 * 1024.0 * 1024.0))
              << "}\n";
    print_vram("after_dit_load");

    // 2. Deterministic synthetic text conditioning [text_len][5120] -> Token Refiner (2L BF16 Tensor Core)
    b::TorchCpuGenerator te_rng(a.seed + 1000U);
    const auto raw_text_f32 = te_rng.randn(static_cast<std::size_t>(a.text_len) * b::kTextDim);
    const auto raw_text_bf16 = narrow(raw_text_f32);
    std::vector<std::int64_t> tags(a.text_len, 0);

    double refine_ms = 0.0;
    const auto refined_text = dit.refine_text(raw_text_bf16.data(), a.text_len, &refine_ms);
    std::cout << "{\"stage\":\"refine_text\",\"ms\":" << refine_ms << "}\n";

    // 3. Initial Gaussian noise [24][H/16][W/16]
    b::TorchCpuGenerator noise_rng(a.seed);
    const std::uint32_t lat_h = a.height / 16U;
    const std::uint32_t lat_w = a.width / 16U;
    const auto noise = noise_rng.randn(static_cast<std::size_t>(24) * lat_h * lat_w);

    b::StreamInputs in;
    in.T = 1;
    in.H = lat_h;
    in.W = lat_w;
    in.text = refined_text;

    // Optional warmup forward step (compile/cache/clock ramp)
    if (a.warmup > 0) {
        for (std::uint32_t w = 0; w < a.warmup; ++w) {
            in.video_x = narrow(noise);
            const auto plan = b::ForwardPlan::build(L, cfg.sigmas[0], tags, b::ImageConfig::plan_policy());
            const b::PddContext pc{cfg.sigmas, cfg.sigmas[0], 1, 1};
            c::DitTimings tm{};
            (void)dit.forward_step(L, plan, in, &pc, &tm);
            std::cout << "{\"stage\":\"warmup\",\"iter\":" << w << ",\"step_ms\":" << tm.step_ms
                      << ",\"flushed_groups\":" << tm.flushed_groups << "}\n";
        }
    }

    // 4. Timed 6-step PDD Euler sampling loop
    std::vector<double> step_times_ms;
    int step = 0;
    const auto t_sample0 = std::chrono::steady_clock::now();
    const auto result = b::sample_image(cfg, noise, [&](const b::AvState& x, float sigma) {
        in.video_x = narrow(x.video);
        const auto plan = b::ForwardPlan::build(L, sigma, tags, b::ImageConfig::plan_policy());
        const b::PddContext pc{cfg.sigmas, sigma, 1, 1};
        c::DitTimings tm{};
        const auto out = dit.forward_step(L, plan, in, &pc, &tm);
        const auto vel = widen(out.video_neg_v);
        step_times_ms.push_back(tm.step_ms);
        std::cout << "{\"image_step\":" << step << ",\"sigma\":" << sigma
                  << ",\"step_ms\":" << tm.step_ms
                  << ",\"flushed_groups\":" << tm.flushed_groups
                  << ",\"finite\":" << (all_finite(vel) ? "true" : "false")
                  << ",\"velocity_hash\":" << fnv1a_f32(vel) << "}\n";
        ++step;
        return b::AvState{vel, {}};
    });
    const double sample_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sample0).count();
    double sum_ms = 0.0;
    for (double t : step_times_ms) sum_ms += t;
    std::cout << "{\"stage\":\"dit_6step_total\",\"total_ms\":" << sample_ms
              << ",\"mean_step_ms\":" << (sum_ms / 6.0)
              << ",\"latent_finite\":" << (all_finite(result.video) ? "true" : "false")
              << ",\"latent_hash\":" << fnv1a_f32(result.video) << "}\n";

    // 5. Image VAE FP16 GPU Decode (25 overlapping 256x256 tiles)
    if (!a.no_vae && !a.vae.empty()) {
        const auto t_vload0 = std::chrono::steady_clock::now();
        v::ImageVae vae(a.vae);
        c::CudaVaeDecoder gpu_vae(a.vae);
        const double vae_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vload0).count();
        std::cout << "{\"stage\":\"vae_load\",\"seconds\":" << vae_load_s
                  << ",\"vae_resident_gb\":" << (static_cast<double>(gpu_vae.resident_bytes()) / (1024.0 * 1024.0 * 1024.0))
                  << "}\n";
        print_vram("after_dit_and_vae_load");

        auto tile_fn = [&](const std::vector<float>& pq, int h, int w) {
            return gpu_vae.decode_tile(pq, h * 16, w * 16);
        };

        // Warmup 1 decode
        if (a.warmup > 0) {
            (void)vae.decode(result.video, static_cast<int>(a.height), static_cast<int>(a.width), tile_fn);
        }

        const auto t_vdec0 = std::chrono::steady_clock::now();
        const auto pixels = vae.decode(result.video, static_cast<int>(a.height), static_cast<int>(a.width), tile_fn);
        const double vae_decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vdec0).count();
        std::cout << "{\"stage\":\"vae_decode_warm\",\"ms\":" << vae_decode_ms
                  << ",\"pixels_finite\":" << (all_finite(pixels) ? "true" : "false")
                  << ",\"pixels_hash\":" << fnv1a_f32(pixels) << "}\n";

        if (!a.no_png) {
            std::vector<std::uint8_t> rgb(pixels.size());
            const std::size_t plane = static_cast<std::size_t>(a.height) * a.width;
            for (std::size_t i = 0; i < rgb.size(); ++i) {
                rgb[i] = static_cast<std::uint8_t>(std::clamp(std::nearbyint(pixels[(i % 3) * plane + i / 3] * 255.0F), 0.0F, 255.0F));
            }
            strix::h3::io::write_png(a.output, rgb.data(), static_cast<int>(a.width), static_cast<int>(a.height));
            std::cout << "{\"stage\":\"png_written\",\"path\":\"" << a.output << "\"}\n";
        }
    }

    std::cout << "{\"h3_cuda_complete\":true}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "h3-cuda error: " << e.what() << '\n';
    return 1;
}
