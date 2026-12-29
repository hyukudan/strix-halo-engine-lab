#pragma once

#include "strix/models/magi2/magi2_dit_step.hpp"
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

// One request and one full denoising evaluation. The per-request binding owns
// reference inputs, aligned image latents and decoded outputs across VAE releases.
// load_text and load_dit return synchronous RAII owners. stage_bytes reports
// (retained, additional) including workspace and outputs for each transition.
template<class Binding>
StagedLifecycle run_pipeline(const ModelPaths& paths, const TextRequest& request,
                             std::span<const float> noise, float strength,
                             Bytes budget, TextStageBytes text_bytes, Binding& binding) {
    request.validate();
    const auto mode = request.mode;
    dit::check_values(noise);
    if (!(strength >= 0 && strength <= 1) || (!needs_reference(mode) && strength != 1))
        throw std::invalid_argument("Invalid MAGI-2 noise strength");
    const auto assets = vae_detail::preflight(mode, paths, video_output(mode));
    const auto checkpoint = safetensors::load(paths.magi2_dir);
    StagedLifecycle life(budget);
    auto enter = [&](Stage stage) {
        const auto [retained, additional] = binding.stage_bytes(stage);
        life.transition(stage, retained, additional);
    };
    {
        auto conditioning = run_text_stage(life, paths, request, text_bytes,
            [&](const auto& path, const auto& header) { return binding.load_text(path, header); });
        enter(Stage::OptionalRefEncode);
        if (assets.wan) vae_detail::execute(binding, *assets.wan);
        enter(Stage::FreeRefEncoders);
        const std::span<const float> image = assets.wan ? binding.image_latents()
                                                       : std::span<const float>{};
        enter(Stage::LoadDiT);
        auto adapter = binding.load_dit(checkpoint, conditioning);
        enter(Stage::Denoise);
        binding.set_latents(dit::step({dit_mode(mode), noise, image, strength}, adapter));
    }
    enter(Stage::ReleaseDiTForDecode);
    enter(Stage::DecodeVideo);
    vae_detail::execute(binding, assets.turbo);
    enter(Stage::DecodeAudio);
    if (assets.ear) vae_detail::execute(binding, *assets.ear);
    enter(Stage::Complete);
    return life;
}

} // namespace strix::magi2
