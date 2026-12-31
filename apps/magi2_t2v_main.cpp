#include "strix/models/magi2/magi2_t2v.hpp"
#include "strix/models/magi2/magi2_staged_lifecycle.hpp"
#include <charconv>
#include <iostream>

using namespace strix::magi2;
using namespace strix::magi2::t2v;

int main(int argc, char **argv) try {
    Job job;
    fs::path config_path;
    bool dry = false;
    int steps = 0;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--help") {
            std::cout << "strix-magi2-t2v --model-dir DIR --prompt-features F32 --out DIR|FILE.rgb|FILE.mp4\n"
                         "  [--width 512 --height 512 --frames 17 --steps N] [--dry-run] [--device N]\n"
                         "  [--cache-vram-gib auto|N] [--cache-ram-gib auto|N] [--rank-pack-dir DIR]\n"
                         "  [--io-threads 8] [--io-unbuffered on|off] [--stats]\n"
                         "  Prompt is raw finite float32 [rows,5120]. Video is 25 fps, seed 0.\n"
                         "  [--config FILE] defaults to DIR/magi2.json (or built-in defaults if absent).\n"
                         "  [--turbo-vaed|--vae FILE] defaults to DIR/turbovaed.safetensors. MP4 requires --ffmpeg "
                         "ABSOLUTE_PATH.\n";
            return 0;
        }
        if (flag == "--stats") {
            job.stats = true;
            continue;
        }
        if (flag == "--dry-run") {
            dry = true;
            continue;
        }
        if (++i == argc || std::string_view(argv[i]).starts_with("--"))
            throw std::invalid_argument("missing value for " + flag);
        std::string_view v = argv[i];
        auto number = [&] {
            int n = 0;
            auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
            if (ec != std::errc{} || end != v.data() + v.size() || n < (flag == "--device" || flag.starts_with("--cache-") ? 0 : 1))
                throw std::invalid_argument("invalid " + flag);
            return n;
        };
        if (flag == "--cache-vram-gib")
            job.cache_vram_gib = v == "auto" ? -1 : number();
        else if (flag == "--cache-ram-gib")
            job.cache_ram_gib = v == "auto" ? -1 : number();
        else if (flag == "--rank-pack-dir")
            job.rank_pack_dir = v;
        else if (flag == "--io-threads")
            job.io_threads = number();
        else if (flag == "--io-unbuffered") {
            if (v != "on" && v != "off" && v != "1" && v != "0")
                throw std::invalid_argument("invalid " + flag);
            job.io_unbuffered = v == "on" || v == "1";
        } else if (flag == "--model-dir")
            job.model = v;
        else if (flag == "--prompt-features")
            job.prompt = v;
        else if (flag == "--out")
            job.out = v;
        else if (flag == "--config")
            config_path = v;
        else if (flag == "--turbo-vaed" || flag == "--vae")
            job.vae = v;
        else if (flag == "--ffmpeg")
            job.ffmpeg = v;
        else if (flag == "--device")
            job.device = number();
        else if (flag == "--width")
            job.width = number();
        else if (flag == "--height")
            job.height = number();
        else if (flag == "--frames")
            job.frames = number();
        else if (flag == "--steps")
            steps = number();
        else
            throw std::invalid_argument("unknown option " + flag);
    }
    if (job.model.empty() || job.prompt.empty() || job.out.empty())
        throw std::invalid_argument("required --model-dir, --prompt-features and --out");
    if (job.vae.empty()) {
        job.vae = job.model / "turbovaed.safetensors";
        if (!fs::exists(job.vae))
            throw std::invalid_argument("missing default TurboVAED at " + job.vae.string() +
                                        "; pass --vae FILE (or --turbo-vaed FILE)");
    } else if (!fs::exists(job.vae)) {
        throw std::invalid_argument("missing TurboVAED file: " + job.vae.string());
    }
    if (fs::exists(job.out))
        throw std::invalid_argument("output already exists");
    if (job.out.has_parent_path() && !fs::is_directory(job.out.parent_path()))
        throw std::invalid_argument("missing output parent");
    auto ext = job.out.extension();
    if (ext == ".mp4") {
#ifndef __linux__
        throw std::invalid_argument("MP4 requires Linux");
#endif
        if (!job.ffmpeg.is_absolute() || !fs::is_regular_file(job.ffmpeg))
            throw std::invalid_argument("MP4 requires absolute --ffmpeg executable");
    } else if (!ext.empty() && ext != ".ppm" && ext != ".rgb" && ext != ".raw")
        throw std::invalid_argument("use a PPM directory, .rgb, .raw or .mp4");
    job.config = config_path.empty() ? model_config(job.model) : load_magi2_config(config_path);
    if (steps)
        job.config.steps = steps;
    if (job.config.route_scale != default_route_scale)
        throw std::invalid_argument("unsupported route scale");
    // Dry-run tracks logical payload lifetimes only. Device workspace and
    // available memory are deliberately outside CPU admission.
    StagedLifecycle life(UINT64_MAX);
    auto bytes = fs::file_size(job.prompt);
    if (!bytes || bytes % (5120 * sizeof(float)) || bytes > size_t(INT32_MAX))
        throw std::invalid_argument("expected F32 prompt rows of width 5120");
    life.transition(Stage::TextEncode, 0, bytes);
    job.text.resize(bytes / sizeof(float));
    if (!std::ifstream(job.prompt, std::ios::binary)
             .read(reinterpret_cast<char *>(job.text.data()), std::streamsize(bytes)))
        throw std::runtime_error("short prompt read");
    dit::check_values(job.text);
    life.transition(Stage::FreeTextEncoder, bytes, 0);
    life.transition(Stage::OptionalRefEncode, bytes, 0);
    life.transition(Stage::FreeRefEncoders, bytes, 0);
    auto seq = job.sequence();
    if (seq.size() > INT32_MAX / 8)
        throw std::invalid_argument("too many grouped assignments");
    auto cp = safetensors::load(job.model);
    admit(cp);
    life.transition(Stage::LoadDiT, bytes, cp.payload);
    const auto vae = turbo_detail::admit(job.vae);
    SweepScheduler sweep(uma::Plan{1, fixed_bytes, fixed_bytes, 0}, 0);
    if (!job.rank_pack_dir.empty())
        admit_shard(uma::Plan{1, fixed_bytes, fixed_bytes, 0}, 0, 0, router_heads,
                    fs::file_size(job.rank_pack_dir / "experts.bin"),
                    fs::file_size(job.rank_pack_dir / "fixed.bin"), UINT64_MAX);
    if (dry) {
        const Bytes video = seq.video_rows() * 48;
        life.transition(Stage::Denoise, bytes + cp.payload, (video + seq.audio_len() * 64) * sizeof(float));
        for (size_t i = 0; i < seq.size(); ++i)
            dit::check_values(rope(seq.row(i)));
        for (int i = 0; i < job.config.steps; ++i) {
            auto step = seq.step(i);
            dit::check_values(step.video_features);
            dit::check_values(step.audio_features);
        }
        auto end = seq.step(job.config.steps);
        const Bytes latent = video * sizeof(turbo_detail::B);
        life.transition(Stage::ReleaseDiTForDecode, bytes + latent, 0);
        life.transition(Stage::DecodeVideo, bytes + latent, vae.size - vae.base);
        int decoded = 0;
        for (int i = 0; i < int(seq.frames()); i += 7)
            decoded += turbo_detail::plan(i, int(seq.frames())).keep;
        if (decoded != job.frames || end.audio != 0 || end.video != 0)
            throw std::runtime_error("invalid T2V lifecycle");
        life.transition(Stage::DecodeAudio, bytes, 0); // silent video sink
        life.transition(Stage::Complete, bytes, 0);
        std::cout << "dry-run headers admitted tensors=" << cp.tensors.size() << " rows=" << seq.size()
                  << " steps=" << job.config.steps << " shifts=" << job.config.shift << "/"
                  << job.config.audio_shift << " blocks=" << dit::layers
                  << " sweep_slots=" << sweep.bank_bytes_required() / slot_bytes
                  << " windows=" << (seq.frames() + 6) / 7 << " frames=" << decoded << "\n";
        return 0;
    }
#ifdef STRIX_MAGI2_T2V_CUDA
    generate(job, cp, sweep);
#else
    throw std::runtime_error("generation requires CUDA build");
#endif
    return 0;
} catch (const std::exception &e) {
    std::cerr << "MAGI-2 T2V: " << e.what() << '\n';
    return 1;
}
