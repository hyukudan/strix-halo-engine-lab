#pragma once
#include "magi2_safetensors_loader.hpp"
#include "magi2_sequence_builder.hpp"
#include "magi2_sweep_scheduler.hpp"
#include "magi2_dit_ops.hpp"
#include "magi2_turbovaed.hpp"

namespace strix::magi2::t2v {
namespace fs = std::filesystem;
using Shape = std::vector<Bytes>;
inline std::string prefix(Bytes b) { return "block.layers." + std::to_string(b) + "."; }
inline bool dense_layer(Bytes b) { return b < dit::first_moe || b >= dit::first_moe + moe_layers; }

// SandAI MAGI-2 role map. Packed shapes count bytes along the input axis.
// Flattened modality banks are contiguous in video, audio, text order.
template <class Emit> void schema(Emit emit) {
    auto fp = [&](std::string key, Shape dims) { emit(key, "F32", dims); };
    for (auto [name, n] : {std::pair{"video", 48u}, {"audio", 64u}, {"text", 5120u}}) {
        auto p = std::string("pre_adapter.") + name + "_embedder.";
        fp(p + "weight", {24576, n});
        fp(p + "bias", {24576});
        if (n != 5120)
            fp(std::string("post_adapter.final_linear_") + name + ".weight", {n, 24576});
    }
    for (Bytes b = 0; b < dit::layers; ++b) {
        auto p = prefix(b);
        Bytes m = dense_layer(b) ? 3 : 1;
        auto proj = [&](std::string name, Shape dims) {
            auto k = p + name + ".";
            emit(k + "weight", "U8", dims);
            dims.back() /= 8;
            emit(k + "weight_scale", "F8_E4M3", dims);
            dims.resize(dims.size() - 2);
            fp(k + "weight_scale_2", dims);
            emit(k + "comfy_quant", "U8", Shape{dims.empty() ? 19u : 40u});
        };
        for (std::string h : {"mhc_attn.", "mhc_mlp."}) {
            fp(p + h + "bias", {24});
            fp(p + h + "proj.weight", {24 * m, 24576});
        }
        fp(p + "attention.pre_norm.weight", {6144 * m});
        fp(p + "attention.linear_g.weight", {64 * m, 6144});
        fp(p + "attention.q_norm.weight", {128 * m});
        fp(p + "attention.k_norm.weight", {128 * m});
        fp(p + "attention.sinks", {64});
        proj("attention.linear_qkv", {10240 * m, 3072});
        proj("attention.linear_proj", {6144 * m, 4096});
        fp(p + "mlp.pre_norm.weight", {18432});
        if (dense_layer(b)) {
            proj("mlp.gate_up_proj", {98304, 3072});
            proj("mlp.down_proj", {18432, 8192});
        } else {
            proj("mlp.split_linear", {8192, 3072});
            proj("mlp.merge_linear", {6144, 4096});
            proj("mlp.shared_gate_up_proj", {4096, 3072});
            proj("mlp.shared_down_proj", {6144, 1024});
            proj("mlp.modality_gate_up_proj", {12288, 3072});
            proj("mlp.modality_down_proj", {18432, 1024});
            proj("mlp.moe_mlp.W_gate_up", {4096, 4096, 256});
            proj("mlp.moe_mlp.W_down", {4096, 512, 1024});
            fp(p + "mlp.moe_mlp.router.weight", {4096, 512});
            fp(p + "mlp.moe_mlp.router.expert_bias", {4096});
        }
    }
}

inline void admit(const safetensors::Checkpoint &cp) {
    schema([&](const std::string &k, const char *type, const Shape &dims) {
        auto it = cp.tensors.find(k);
        if (it == cp.tensors.end() || it->second.dtype != type || it->second.shape != dims)
            throw std::runtime_error("missing or incompatible MAGI-2 role " + k);
    });
    if (cp.payload != tensor_bytes)
        throw std::runtime_error("unexpected MAGI-2 payload size");
}

// Generated grids have identical reference and actual sizes. Time and
// modality positions are absolute, spatial positions are grid-centred.
inline std::array<float, 128> rope(sequence::Row row) {
    auto &c = row.coords;
    c[2] -= (c[5] - 1) * .5f;
    c[3] -= (c[6] - 1) * .5f;
    // SandAI magi2.py:406,377,392-393: 96 rotary channels (12 bands per axis, 48 pairs).
    // Stored in 128-wide stride: sin[0..47] at j, cos[0..47] at j + 64.
    std::array<float, 128> result{};
    for (size_t j = 0; j < 48; ++j) {
        float a = c[j / 12] * std::pow(10000.f, -float(j % 12) / 12);
        result[j] = std::sin(a);
        result[j + 64] = std::cos(a);
    }
    return result;
}

struct Job {
    fs::path model, prompt, vae, out, ffmpeg;
    int width = 512, height = 512, frames = 17, device = 0;
    fs::path rank_pack_dir;
    int cache_vram_gib = -1, cache_ram_gib = -1, io_threads = 8;
    bool io_unbuffered = true, stats = false;
    ModelConfig config;
    std::vector<float> text;
    sequence::Builder sequence() const {
        return sequence::Builder({dit::Mode::t2v, width, height, frames, 25, text.size() / 5120}, config);
    }
};
void generate(const Job &, const safetensors::Checkpoint &, const SweepScheduler &);
} // namespace strix::magi2::t2v
