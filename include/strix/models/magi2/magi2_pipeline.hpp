#pragma once

#include "strix/models/magi2/magi2_dit_step.hpp"
#include <optional>
#include "strix/models/magi2/magi2_safetensors_loader.hpp"
#include "strix/models/magi2/magi2_text_stage.hpp"
#include "strix/models/magi2/magi2_vae_stage.hpp"

namespace strix::magi2 {

inline dit::Mode dit_mode(GenerationMode mode) {
    switch (mode) {
    case GenerationMode::T2I: return dit::Mode::t2i;
    case GenerationMode::I2I: return dit::Mode::i2i;
    case GenerationMode::T2V: return dit::Mode::t2v;
    case GenerationMode::I2V: return dit::Mode::i2v;
    case GenerationMode::R2V: return dit::Mode::r2v;
    }
    throw std::invalid_argument("Unknown MAGI-2 generation mode");
}

struct SamplingOptions {
    bool visual_reference = true, audio_reference = false;
    std::optional<ModelConfig> config{};
    std::optional<int> steps{};
};

// One request and a complete Euler trajectory. The per-request binding owns
// reference inputs, aligned image latents and decoded outputs across VAE releases.
// load_text and load_dit return synchronous RAII owners. stage_bytes reports
// (retained, additional) including workspace and outputs for each transition.
template<class Binding>
StagedLifecycle run_pipeline(const ModelPaths& paths, const TextRequest& request,
                             dit::Noise noise, float strength,
                             Bytes budget, TextStageBytes text_bytes, Binding& binding,
                             SamplingOptions options = {}) try {
    request.validate();
    const auto mode = request.mode;
    dit::validate_noise(dit_mode(mode), noise);
    auto cfg = options.config ? *options.config : model_config(paths.magi2_dir);
    if (options.steps) cfg.steps = *options.steps;
    cfg.validate();
    const bool refs = mode == GenerationMode::R2V;
    if ((refs && !options.visual_reference && !options.audio_reference) ||
        (!refs && options.audio_reference))
        throw std::invalid_argument("invalid MAGI-2 reference modalities");
    if (!(strength >= 0 && strength <= 1) || (mode != GenerationMode::I2I && strength != 1))
        throw std::invalid_argument("Invalid MAGI-2 noise strength");
    bool worker = false;
    if constexpr (requires { binding.worker(); }) worker = binding.worker();
    const auto assets = worker ? vae_detail::Assets{} :
        vae_detail::preflight(mode, paths, video_output(mode), options.visual_reference);
    const auto checkpoint = safetensors::load(paths.magi2_dir);
    StagedLifecycle life(budget);
    auto enter = [&](Stage stage) {
        const auto [retained, additional] = binding.stage_bytes(stage);
        life.transition(stage, retained, additional);
    };
    {
        std::vector<dit::ReferenceRow> rows;
        auto conditioning = [&] {
            if constexpr (requires { binding.receive_conditions(rows, budget); }) {
                if (worker) {
                    life.transition(Stage::TextEncode, 0, 0);
                    life.transition(Stage::FreeTextEncoder, 0, 0);
                    enter(Stage::OptionalRefEncode);
                    return binding.receive_conditions(rows, budget);
                }
            }
            auto result = run_text_stage(life, paths, request, text_bytes,
                [&](const auto& path, const auto& header) { return binding.load_text(path, header); });
            enter(Stage::OptionalRefEncode);
            return result;
        }();
        if (!worker && refs) {
            dit::References encoded;
            auto append = [&](const VaeAsset& asset) {
                vae_detail::with_codec(binding, asset, [&] { binding.encode_references(encoded); });
            };
            if (options.audio_reference) append(*assets.ear);
            if (assets.wan) append(*assets.wan);
            if (options.audio_reference != !encoded.audio.empty() ||
                options.visual_reference != (!encoded.images.empty() || !encoded.videos.empty()))
                throw std::invalid_argument("missing or unexpected MAGI-2 references");
            rows = dit::reference_rows(encoded, noise, binding.text_rows(conditioning), cfg);
        } else if (assets.wan) {
            vae_detail::execute(binding, *assets.wan);
        }
        if constexpr (requires { binding.conditions(*conditioning, rows, budget); }) {
            if (!worker) binding.conditions(*conditioning, rows, budget);
        }
        enter(Stage::FreeRefEncoders);
        std::span<const float> image;
        if (mode == GenerationMode::I2I || mode == GenerationMode::I2V) image = binding.image_latents();
        enter(Stage::LoadDiT);
        auto adapter = binding.load_dit(checkpoint, conditioning, cfg);
        enter(Stage::Denoise);
        binding.set_latents(dit::denoise({dit_mode(mode), noise, image, strength, rows}, adapter, cfg));
    }
    enter(Stage::ReleaseDiTForDecode);
    if (worker) {
        for (auto stage : {Stage::DecodeVideo, Stage::DecodeAudio, Stage::Complete})
            life.transition(stage, life.committed_bytes(), 0);
        return life;
    }
    enter(Stage::DecodeVideo);
    vae_detail::execute(binding, assets.turbo);
    enter(Stage::DecodeAudio);
    if (assets.ear) vae_detail::execute(binding, *assets.ear);
    enter(Stage::Complete);
    return life;
} catch (...) {
    if constexpr (requires { binding.abort_peer(); }) binding.abort_peer();
    throw;
}

} // namespace strix::magi2
