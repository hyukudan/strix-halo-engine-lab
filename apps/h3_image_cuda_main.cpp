// MiniMax-H3-Image native CUDA sm_120a runner & benchmark CLI.
// Reuses shared ImageConfig, SafeTensors, TorchCpuGenerator, sample_image, ImageVae, and PNG writer.

#include "h3/block/image_policy.hpp"
#include "h3/block/torch_rng.hpp"
#include "h3/common/png.hpp"
#include "h3/cuda/h3_cuda_backend.hpp"
#include "h3/cuda/image_route.hpp"
#include "h3/gemm/ref.hpp"
#include "h3/vae/image.hpp"
#include "strix/env_flags.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace b = strix::h3::block;
namespace v = strix::h3::vae;
namespace c = strix::h3::cuda;

namespace {

struct Args {
    b::ImagePdd pdd;
    std::string te_cache;
    bool synthetic = false;
    bool explicit_length = false;
    std::string dit, model;
    std::string vae;
    std::string output = "h3_cuda_out.png";
    std::string save_latent;
    std::uint32_t width = 1024;
    std::uint32_t height = 1024;
    std::uint32_t text_len = 256;
    std::uint32_t seed = 42;
    std::optional<std::uint32_t> warmup;
    bool no_vae = false;
    bool no_png = false;
    bool fast_sparse = false;
    float sparse_tau = strix::h3::cuda::default_sparse_tau();
    std::uint32_t sparse_dense_calls = 1U;
};

std::uint32_t parse_u32(const std::string& s) {
    return static_cast<std::uint32_t>(std::stoul(s));
}

Args parse_args(int argc, char** argv) {
    Args a;
    bool sparse_tuning = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
            return std::string(argv[++i]);
        };
        if (k == "--dit") a.dit = val();
        else if (k == "--model") a.model = val();
        else if (k == "--pdd-bank" || k == "--pdd-fused-heads") a.pdd.select(k, val());
        else if (k == "--vae") a.vae = val();
        else if (k == "--output") a.output = val();
        else if (k == "--width") a.width = parse_u32(val());
        else if (k == "--height") a.height = parse_u32(val());
        else if (k == "--te-cache") a.te_cache = val();
        else if (k == "--synthetic-benchmark") a.synthetic = true;
        else if (k == "--text-len") { a.explicit_length = true; a.text_len = parse_u32(val()); }
        else if (k == "--prompt" || k == "--te-pack")
            throw std::invalid_argument("run strix-h3-image --te-pack PACK --prompt TEXT without references, then pass its automatically cached .h3te file here with --te-cache FILE.h3te");
        else if (k == "--seed") a.seed = parse_u32(val());
        else if (k == "--warmup") a.warmup = parse_u32(val());
        else if (k == "--no-vae") a.no_vae = true;
        else if (k == "--no-png") a.no_png = true;
        else if (k == "--fast-sparse") a.fast_sparse = true;
        else if (k == "--sparse-tau") { a.sparse_tau = c::parse_sparse_tau(val()); sparse_tuning = true; }
        else if (k == "--sparse-dense-calls") { a.sparse_dense_calls = parse_u32(val()); sparse_tuning = true; }
        else if (k == "--save-latent") a.save_latent = val();
        else if (k == "--help") {
            std::cout << "strix-h3-image-cuda --dit DIT.safetensors [--model DIR] [--pdd-bank raw|fused | --pdd-fused-heads FILE] [--vae VAE.safetensors] "
                         "[--width W] [--height H] (--te-cache FILE.h3te | --synthetic-benchmark [--text-len L]) [--seed N] [--warmup K] (step-zero repeats, default generation 0 / synthetic benchmark 1, positive also warms VAE once) "
                         "[--output PNG] [--save-latent PATH] [--no-vae] [--no-png] "
                         "[--fast-sparse [--sparse-tau F] [--sparse-dense-calls N]]\n"
                         "HIP strix-h3-image automatically writes .h3te files when caching is available.\n"
                         "Set STRIX_H3_TE_CACHE_DIR to choose the directory. Replay a text-only file here with --te-cache.\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }
    if (a.dit.empty()) throw std::invalid_argument("--dit is required");
    if (a.model.empty()) a.model = b::image_model_root(a.dit);
    a.pdd.resolve(a.model);
    const char* tau_env = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_SPARSE_TAU");
    if (!a.fast_sparse && (sparse_tuning || (tau_env && *tau_env)))
        std::cerr << "warning: ignoring sparse tuning without --fast-sparse\n";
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

bool all_finite(const std::vector<float>& x) {
    for (float v : x) if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) try {
    const auto wall_start = std::chrono::steady_clock::now();
    std::cout << std::unitbuf;
    Args a = parse_args(argc, argv);
    const auto warmup = b::image_warmup_count(a.synthetic, a.warmup);
    if (a.explicit_length && !a.synthetic)
        throw std::invalid_argument("--text-len is only for --synthetic-benchmark");
    if (!a.no_vae && a.vae.empty() && !a.no_png)
        throw std::invalid_argument("--vae is required when an output image is requested (pass --no-vae or --no-png to skip PNG output)");
    const bool decode = !a.no_vae && !a.vae.empty();
    auto route = c::image_route(a.te_cache, a.synthetic, a.text_len, decode);
    a.text_len = static_cast<std::uint32_t>(route.tags.size());
    const auto& tags = route.tags;

    const auto cfg = b::ImageConfig::load(a.model);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        throw std::runtime_error("failed to query CUDA device 0");
    }
    std::cout << "{\"device\":\"" << prop.name << "\",\"sm\":" << prop.major << prop.minor
              << ",\"sms\":" << prop.multiProcessorCount
              << ",\"vram_gb\":" << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0))
              << "}\n";

    const auto L = b::ImageConfig::layout(a.text_len, a.width, a.height);
    const char* env_prof = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_PROF");
    const char* env_rm = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_RASTER_M");
    const char* env_tile = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_GEMM_TILE");
    const long parsed_rm = (env_rm && env_rm[0] != '\0') ? std::strtol(env_rm, nullptr, 10) : 8L;
    const std::uint32_t resolved_rm = (parsed_rm > 0L) ? static_cast<std::uint32_t>(parsed_rm) : 8U;
    const long parsed_tile = (env_tile && env_tile[0] != '\0') ? std::strtol(env_tile, nullptr, 10) : 0L;
    const int resolved_tile = (parsed_tile == 1L || parsed_tile == 2L) ? static_cast<int>(parsed_tile) : 0;
    const bool prof = (env_prof && env_prof[0] == '1' && env_prof[1] == '\0');
    std::cout << "{\"width\":" << a.width << ",\"height\":" << a.height
              << ",\"text_len\":" << a.text_len << ",\"packed_tokens\":" << L.seq_len
              << ",\"steps\":6,\"cfg\":false"
              << ",\"prof\":" << (prof ? "true" : "false")
              << ",\"raster_m\":" << resolved_rm
              << ",\"gemm_tile\":" << resolved_tile
              << "}\n";
    const bool fuse_residual_requested = strix::envcfg::h3_fuse_residual();
    const bool fuse_residual = fuse_residual_requested && !prof && resolved_tile == 0;
    const char* fuse_residual_reason =
        !fuse_residual_requested ? nullptr
        : resolved_tile != 0     ? "gemm_tile_mode"
        : prof                   ? "prof"
                                 : nullptr;
    std::cout << "{\"conditioning\":\"" << (a.synthetic ? "synthetic-benchmark" : "h3te-v1-bf16")
              << "\",\"device_euler\":" << (route.device_euler ? "true" : "false")
              << ",\"vae_residual_rms\":" << (route.residual_rms ? "true" : "false")
              << ",\"fuse_residual\":" << (fuse_residual ? "true" : "false");
    if (fuse_residual_reason)
        std::cout << ",\"fuse_residual_reason\":\"" << fuse_residual_reason << "\"";
    std::cout << "}\n";

    // 1. Load DiT weights onto GPU 0
    const auto t_load0 = std::chrono::steady_clock::now();
    b::SafeTensors st(a.dit, b::CheckpointNames::image_dit);
    auto g = b::load_global(st, b::ImageConfig::weights_policy(st));
    a.pdd.apply(g, cfg, std::cout);
    b::ImageBlockSource source(st, g, cfg);

    c::CudaDitEngine dit(g, fuse_residual);
    dit.load_blocks(source, L.seq_len);
    c::SparseOptions sp_opts;
    sp_opts.enabled = a.fast_sparse;
    sp_opts.tau = a.sparse_tau;
    sp_opts.dense_calls = a.sparse_dense_calls;
    dit.set_sparse_options(sp_opts);
    const double dit_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::cout << "{\"stage\":\"dit_load\",\"seconds\":" << dit_load_s
              << ",\"dit_resident_gb\":" << (static_cast<double>(dit.resident_bytes()) / (1024.0 * 1024.0 * 1024.0))
              << ",\"attention\":\"" << (a.fast_sparse ? "FAST-h3-attn-sparse-thr-v1" : "h3-flash-dense")
              << "\",\"sparse_tau\":" << a.sparse_tau
              << ",\"sparse_dense_calls\":" << a.sparse_dense_calls
              << "}\n";
    print_vram("after_dit_load");

    if (a.synthetic) {
        b::TorchCpuGenerator te_rng(a.seed + 1000U);
        route.text = narrow(te_rng.randn(static_cast<std::size_t>(a.text_len) * b::kTextDim));
    }

    double refine_ms = 0.0;
    const auto refined_text = dit.refine_text(route.text.data(), a.text_len, &refine_ms);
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

    auto forward = [&](const b::AvState& x, float sigma, b::ImageEulerStep* euler,
                       std::uint32_t step_index, c::DitTimings& tm) {
        if (!euler) in.video_x = narrow(x.video);
        const auto plan = b::ForwardPlan::build(L, sigma, tags, b::ImageConfig::plan_policy());
        const b::PddContext pc{cfg.sigmas, sigma, 1, 1, euler};
        return dit.forward_step(L, plan, in, &pc, &tm, step_index);
    };
    for (std::uint32_t w = 0; w < warmup; ++w) {
        c::DitTimings tm{};
        b::warmup_image_step(cfg, noise, in, route.device_euler,
            [&](const b::AvState& x, float sigma, b::ImageEulerStep* euler) {
                (void)forward(x, sigma, euler, 0U, tm);
            });
        std::cout << "{\"stage\":\"warmup\",\"iter\":" << w << ",\"step_ms\":" << tm.step_ms
                  << ",\"flushed_groups\":" << tm.flushed_groups << "}\n";
    }

    // 4. Timed 6-step PDD Euler sampling loop
    std::vector<double> step_times_ms;
    int step = 0;
    const auto t_sample0 = std::chrono::steady_clock::now();
    const auto result = b::sample_image_steps(cfg, noise, in, route.device_euler,
        [&](const b::AvState& x, float sigma, b::ImageEulerStep* euler) {
        c::DitTimings tm{};
        const auto out = forward(x, sigma, euler, static_cast<std::uint32_t>(step), tm);
        const auto vel = widen(out.video_neg_v);
        step_times_ms.push_back(tm.step_ms);
        std::cout << "{\"image_step\":" << step << ",\"sigma\":" << sigma
                  << ",\"step_ms\":" << tm.step_ms
                  << ",\"flushed_groups\":" << tm.flushed_groups;
        if (euler) std::cout << ",\"device_euler\":true}\n";
        else std::cout
                  << ",\"finite\":" << (all_finite(vel) ? "true" : "false")
                  << ",\"velocity_hash\":" << b::image_float_digest(vel) << "}\n";
        ++step;
        return b::AvState{vel, {}};
    });
    const double sample_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sample0).count();
    double sum_ms = 0.0;
    for (double t : step_times_ms) sum_ms += t;
    std::cout << "{\"stage\":\"dit_6step_total\",\"total_ms\":" << sample_ms
              << ",\"mean_step_ms\":" << (sum_ms / 6.0)
              << ",\"latent_finite\":" << (all_finite(result.video) ? "true" : "false")
              << ",\"latent_hash\":" << b::image_float_digest(result.video) << "}\n";

    if (!a.save_latent.empty()) {
        std::ofstream ofs(a.save_latent, std::ios::binary);
        if (!ofs) throw std::runtime_error("failed to open --save-latent: " + a.save_latent);
        ofs.write(reinterpret_cast<const char*>(result.video.data()),
                  static_cast<std::streamsize>(result.video.size() * sizeof(float)));
        std::cout << "{\"stage\":\"latent_saved\",\"path\":\"" << a.save_latent
                  << "\",\"floats\":" << result.video.size() << "}\n";
    }

    // 5. Image VAE FP16 GPU Decode (25 overlapping 256x256 tiles)
    if (decode) {
        const auto t_vload0 = std::chrono::steady_clock::now();
        v::ImageVae vae(a.vae);
        c::CudaVaeDecoder gpu_vae(a.vae);
        const double vae_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_vload0).count();
        std::cout << "{\"stage\":\"vae_load\",\"seconds\":" << vae_load_s
                  << ",\"vae_resident_gb\":" << (static_cast<double>(gpu_vae.resident_bytes()) / (1024.0 * 1024.0 * 1024.0))
                  << "}\n";
        print_vram("after_dit_and_vae_load");

        // Batched GPU Image VAE decode (B=25 equal-sized tiles per pass)
        const auto& vhead = vae.head();
        auto decode_batched = [&](const std::vector<float>& z, int H, int W) {
            constexpr std::size_t kMaxBatch = 25;
            std::vector<float> den = z;
            const auto plane = static_cast<std::size_t>(H / 16) * (W / 16);
            for (std::size_t i = 0; i < den.size(); ++i) {
                den[i] = den[i] * vhead.latents_std[i / plane] + vhead.latents_mean[i / plane];
            }
            const auto ty = v::split_tiles(H), tx = v::split_tiles(W);
            const std::size_t ny_tiles = ty.start.size(), nx_tiles = tx.start.size();
            const std::size_t count = ny_tiles * nx_tiles;
            std::vector<std::vector<float>> raw_tiles(count);
            std::vector<std::vector<float>> pq_buf;
            std::vector<const float*> pq_ptrs;
            std::vector<std::size_t> idxs;
            pq_buf.reserve(kMaxBatch);
            pq_ptrs.reserve(kMaxBatch);
            idxs.reserve(kMaxBatch);

            int cur_h = -1, cur_w = -1;
            auto flush = [&]() {
                if (idxs.empty()) return;
                auto res = gpu_vae.decode_tiles_batch(pq_ptrs, cur_h, cur_w);
                for (std::size_t k = 0; k < idxs.size(); ++k) raw_tiles[idxs[k]] = std::move(res[k]);
                pq_buf.clear();
                pq_ptrs.clear();
                idxs.clear();
            };

            for (std::size_t index = 0; index < count; ++index) {
                const auto iy = index / nx_tiles, ix = index % nx_tiles;
                const int h_px = ty.len[iy], w_px = tx.len[ix];
                const int ny = h_px / 16, nx = w_px / 16;
                if (!idxs.empty() && (h_px != cur_h || w_px != cur_w || idxs.size() == kMaxBatch)) {
                    flush();
                }
                cur_h = h_px;
                cur_w = w_px;
                std::vector<float> box(static_cast<std::size_t>(24) * ny * nx);
                for (int ch = 0; ch < 24; ++ch) {
                    for (int y = 0; y < ny; ++y) {
                        std::copy_n(den.data() + (static_cast<std::size_t>(ch) * (H / 16) + ty.start[iy] / 16 + y) * (W / 16) + tx.start[ix] / 16,
                                    nx, box.data() + (static_cast<std::size_t>(ch) * ny + y) * nx);
                    }
                }
                pq_buf.push_back(v::precision::post_quant<float>(vhead, box, ny * nx));
                pq_ptrs.push_back(pq_buf.back().data());
                idxs.push_back(index);
            }
            flush();

            auto out = v::assemble_image_tiles(H, W, [&](std::size_t index, int, int) {
                return std::move(raw_tiles[index]);
            });
            constexpr float mu[] = {0.485F, 0.456F, 0.406F}, sd[] = {0.229F, 0.224F, 0.225F};
            const std::size_t oplane = static_cast<std::size_t>(H) * W;
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i] = std::clamp(out[i] * sd[i / oplane] + mu[i / oplane], 0.0F, 1.0F);
            }
            return out;
        };

        // Warmup 1 decode
        if (warmup > 0) {
            (void)decode_batched(result.video, static_cast<int>(a.height), static_cast<int>(a.width));
        }

        const auto t_vdec0 = std::chrono::steady_clock::now();
        const auto pixels = decode_batched(result.video, static_cast<int>(a.height), static_cast<int>(a.width));
        const double vae_decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vdec0).count();
        std::cout << "{\"stage\":\"vae_decode_" << (warmup ? "warm" : "cold") << "\",\"ms\":" << vae_decode_ms
                  << ",\"pixels_finite\":" << (all_finite(pixels) ? "true" : "false")
                  << ",\"pixels_hash\":" << b::image_float_digest(pixels) << "}\n";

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

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    std::cout << "{\"h3_cuda_complete\":true,\"warmup_steps\":" << warmup
              << (warmup ? ",\"wall_including_warmup_ms\":" : ",\"cold_wall_ms\":") << wall_ms << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "h3-cuda error: " << e.what() << '\n';
    return 1;
}
