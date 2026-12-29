#include "strix/models/magi2/magi2_config.hpp"
#include "strix/models/magi2/magi2_model_paths.hpp"
#include "strix/models/magi2/magi2_staged_lifecycle.hpp"
#include "strix/models/magi2/magi2_strix_sharding.hpp"
#include "strix/models/magi2/magi2_uma_residency.hpp"

#include "strix/models/magi2/magi2_pipeline.hpp"
#include "strix/models/magi2/magi2_sequence_builder.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>

namespace {
using namespace strix::magi2;
using std::string_view;

constexpr auto usage = R"(MAGI-2 CPU planner (no inference)
  --print-plan | --dry-run (or both, never writes files)
  CPU sequence export: --out FILE.json --text-rows N (--prompt TEXT | --prompt-features PATH)
  Prompt sources are metadata only. Supply the encoded row count. No media rendering.
  [--mode t2i|i2i|t2v|i2v|r2v] [--topology 1x|pp2|ep2-rep|ep2-hybrid]
  [--reserve-gib N] [--gtt-bytes N] [--replicated-bytes N] [--tokens N] [--config FILE] [--model-config magi2.json]
  [--magi2-dir DIR] [--text-encoder PATH] [--turbo-vaed PATH]
  [--ear-vae PATH] [--wan22-vae PATH]
  [--steps N] [--seed N] [--width N] [--height N] [--frames N] [--fps F] [--audio-len N]
  Sequence defaults: 848x480, 65 frames (images 1), 12.5 fps. Use multiples of 16 and 4n+1 frames.
  i2i requires --input-image PATH --strength S (0 < S <= 1).
  Steps and dimensions must be positive. Seed is an unsigned 64-bit integer.
Defaults: t2v, 1x, 7 GiB reserved per 117.2 GiB rank, 8192 padded rows.
Paths: CLI overrides flat JSON, then STRIX_MAGI2_* environment values.
t2i omits wan22_vae, t2v makes it optional. Model and image files are not opened.
)";

struct Options {
    ModelPaths paths;
    string_view mode = "t2v", topology = "1x";
    Bytes reserve = 7;
    Bytes gtt = uma::default_gtt;
    Bytes replicated = uma::replicated_estimate;
    std::uint32_t tokens = 8192;
    std::filesystem::path input_image, model_config_path;
    std::optional<double> strength;
    std::optional<int> steps, width, height, frames;
    std::optional<std::size_t> audio_len, text_rows;
    std::optional<float> fps;
    string_view prompt;
    std::filesystem::path prompt_features, out;
    std::optional<std::uint64_t> seed;
    bool plan_requested = false;
};

template<class T>
T number(string_view flag, string_view value) {
    T result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Invalid number for " + std::string(flag));
    return result;
}

int positive(string_view flag, string_view value) {
    const int n = number<int>(flag, value);
    if (n <= 0) throw std::invalid_argument(std::string(flag) + " must be positive");
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const string_view flag = argv[i];
        if (flag == "--print-plan" || flag == "--dry-run") {
            o.plan_requested = true;
            continue;
        }
        if (++i == argc || !*argv[i] || string_view(argv[i]).starts_with("--"))
            throw std::invalid_argument("Expected option and value: " + std::string(flag));
        const string_view value = argv[i];
        if (flag == "--mode") o.mode = value;
        else if (flag == "--input-image") o.input_image = value;
        else if (flag == "--strength") {
            const double strength = number<double>(flag, value);
            if (!(strength > 0 && strength <= 1))
                throw std::invalid_argument("--strength must be in (0, 1]");
            o.strength = strength;
        }
        else if (flag == "--steps") o.steps = positive(flag, value);
        else if (flag == "--width") o.width = positive(flag, value);
        else if (flag == "--height") o.height = positive(flag, value);
        else if (flag == "--frames") o.frames = positive(flag, value);
        else if (flag == "--fps") o.fps = number<float>(flag, value);
        else if (flag == "--audio-len") o.audio_len = number<std::size_t>(flag, value);
        else if (flag == "--text-rows") o.text_rows = std::size_t(positive(flag, value));
        else if (flag == "--prompt") o.prompt = value;
        else if (flag == "--prompt-features") o.prompt_features = value;
        else if (flag == "--out") o.out = value;
        else if (flag == "--seed") o.seed = number<std::uint64_t>(flag, value);
        else if (flag == "--topology") o.topology = value;
        else if (flag == "--replicated-bytes") o.replicated = number<Bytes>(flag, value);
        else if (flag == "--gtt-bytes") o.gtt = number<Bytes>(flag, value);
        else if (flag == "--reserve-gib") o.reserve = number<Bytes>(flag, value);
        else if (flag == "--tokens") o.tokens = number<std::uint32_t>(flag, value);
        else if (flag == "--model-config") o.model_config_path = value;
        else if (flag == "--config") o.paths.config_json = value;
        else if (flag == "--magi2-dir") o.paths.magi2_dir = value;
        else if (flag == "--text-encoder") o.paths.text_encoder = value;
        else if (flag == "--turbo-vaed") o.paths.turbo_vaed = value;
        else if (flag == "--ear-vae") o.paths.ear_vae = value;
        else if (flag == "--wan22-vae") o.paths.wan22_vae = value;
        else throw std::invalid_argument("Unknown option: " + std::string(flag));
    }
    if (!o.tokens) throw std::invalid_argument("--tokens must be positive");
    if (!o.prompt.empty() && !o.prompt_features.empty())
        throw std::invalid_argument("choose --prompt or --prompt-features");
    if (!o.prompt.empty() && o.prompt.find_first_not_of(" \t\r\n") == string_view::npos)
        throw std::invalid_argument("empty --prompt");
    if (!o.plan_requested) {
        if (o.out.empty()) throw std::invalid_argument("Specify --print-plan, --dry-run or --out");
        if (o.out.extension() != ".json")
            throw std::invalid_argument("no media backend linked; CPU sequence export requires --out FILE.json");
        if (!o.text_rows || (o.prompt.empty() && o.prompt_features.empty()))
            throw std::invalid_argument("sequence export requires --text-rows and --prompt or --prompt-features");
    }
    return o;
}

GenerationMode generation_mode(string_view mode) {
    if (mode == "t2i") return GenerationMode::T2I;
    if (mode == "i2i") return GenerationMode::I2I;
    if (mode == "t2v") return GenerationMode::T2V;
    if (mode == "i2v") return GenerationMode::I2V;
    if (mode == "r2v") return GenerationMode::R2V;
    throw std::invalid_argument("Invalid --mode");
}

struct Placement {
    uma::Layout layout;
    Bytes payload;
};

Placement placement(const Options& o) {
    using enum uma::Layout;
    if (o.topology == "1x") return {single, 0};
    if (o.topology == "pp2") return {pipeline, sharding::pp2_bytes(o.tokens)};
    if (o.topology == "ep2-rep") return {replicated, sharding::replicated_ep2_bytes(o.tokens)};
    if (o.topology == "ep2-hybrid") return {split, sharding::hybrid_ep2_bytes(o.tokens)};
    throw std::invalid_argument("Invalid --topology");
}

template<class String>
std::string quoted_json(const String& value) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out = "\"";
    for (const unsigned char c : value) {
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += static_cast<char>(c);
        }
    }
    return out + '"';
}

std::string json_path(const std::filesystem::path& path) {
    return path.empty() ? "null" : quoted_json(path.u8string());
}

sequence::Builder build(const Options& o, GenerationMode mode, const ModelConfig& cfg) {
    return sequence::Builder({dit_mode(mode), o.width.value_or(848), o.height.value_or(480),
        o.frames.value_or(video_output(mode) ? 65 : 1), o.fps.value_or(12.5f),
        o.text_rows.value_or(0), o.audio_len}, cfg);
}

void describe(std::ostream& out, const Options& o, const sequence::Builder& seq) {
    out << "\"latent_grid\":[" << seq.frames() << ',' << seq.height() << ',' << seq.width()
        << "],\"frames\":" << (seq.frames() - 1) * 4 + 1 << ",\"fps\":" << o.fps.value_or(12.5f)
        << ",\"video_rows\":" << seq.video_rows() << ",\"audio_len\":" << seq.audio_len()
        << ",\"text_rows\":";
    if (o.text_rows) out << *o.text_rows;
    else out << "null";
    out << ",\"prompt_features\":" << json_path(o.prompt_features) << ",\"out\":" << json_path(o.out)
        << ",\"has_prompt\":" << std::boolalpha << !o.prompt.empty();
}

void export_sequence(const Options& o, const ModelConfig& cfg, const sequence::Builder& seq) {
    if (std::filesystem::exists(o.out)) throw std::invalid_argument("--out already exists");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(o.out);
    out << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "{\"mode\":\"" << o.mode << "\",\"prompt\":" << quoted_json(o.prompt) << ',';
    describe(out, o, seq);
    out << ",\"width\":" << seq.width() * 16 << ",\"height\":" << seq.height() * 16
        << ",\"shift\":" << cfg.shift << ",\"audio_shift\":" << cfg.audio_shift
        << ",\"clean_video_rows\":" << (o.mode == "i2v" ? seq.width() * seq.height() : 0);
    if (!o.input_image.empty()) out << ",\"input_image\":" << json_path(o.input_image);
    if (o.strength) out << ",\"strength\":" << *o.strength;
    auto array = [&](const auto& values) {
        out << '[';
        for (std::size_t j = 0; j < values.size(); ++j) out << (j ? "," : "") << values[j];
        out << ']';
    };
    out << ",\"order\":[\"video\",\"audio\",\"text\"],\"coords\":[";
    for (std::size_t i = 0; i < seq.size(); ++i) {
        if (i) out << ',';
        array(seq.row(i).coords);
    }
    out << "],\"steps\":" << cfg.steps << ",\"schedule\":[";
    for (int i = 0; ; ++i) {
        const auto step = seq.step(i);
        if (i) out << ',';
        out << "{\"video\":" << step.video << ",\"audio\":" << step.audio << ",\"video_features\":";
        array(step.video_features);
        out << ",\"audio_features\":";
        array(step.audio_features);
        out << '}';
        if (i == cfg.steps) break;
    }
    out << "]}\n";
    out.close();
}

void run_request(const Options& o) {
    const auto mode = generation_mode(o.mode);
    if (mode == GenerationMode::I2I) {
        if (o.input_image.empty()) throw std::invalid_argument("i2i requires --input-image");
        if (!o.strength) throw std::invalid_argument("i2i requires --strength");
    } else if ((!o.input_image.empty() && mode != GenerationMode::I2V) || o.strength) {
        throw std::invalid_argument("--input-image requires i2i or i2v, --strength requires i2i");
    }
    const auto p = o.plan_requested || !o.paths.config_json.empty()
        ? resolve_model_paths(mode, o.paths) : o.paths;
    ModelConfig cfg;
    if (!o.model_config_path.empty()) cfg = load_magi2_config(o.model_config_path);
    else if (!p.magi2_dir.empty()) cfg = model_config(p.magi2_dir);
    if (o.steps) cfg.steps = *o.steps;
    const auto seq = build(o, mode, cfg);
    if (!o.plan_requested) return export_sequence(o, cfg, seq);
    const auto [layout, payload] = placement(o);
    if (o.reserve > o.gtt / uma::gib) throw std::invalid_argument("reserve exceeds GTT");
    const auto budget = uma::plan_bytes(layout, o.reserve * uma::gib, o.gtt, o.replicated);
    const Bytes local_payload = expert_instances / budget.ranks * slot_bytes;
    const Bytes dit = budget.fixed_per_rank + budget.slots_per_rank * slot_bytes;

    // Only DiT weights have known sizes. Check the full order without
    // pretending to measure encoder, conditioning or workspace allocations.
    using enum Stage;
    StagedLifecycle run(budget.usable_per_rank);
    std::string stages;
    auto visit = [&](Stage stage, string_view name, Bytes retained = 0, Bytes added = 0) {
        run.transition(stage, retained, added);
        if (!stages.empty()) stages += ", ";
        stages += '"';
        stages += name;
        stages += '"';
    };
    visit(TextEncode, "TextEncode");
    visit(FreeTextEncoder, "FreeTextEncoder");
    visit(OptionalRefEncode, "OptionalRefEncode");
    visit(FreeRefEncoders, "FreeRefEncoders");
    visit(LoadDiT, "LoadDiT", 0, dit);
    visit(Denoise, "Denoise", dit);
    visit(ReleaseDiTForDecode, "ReleaseDiTForDecode");
    visit(DecodeVideo, "DecodeVideo");
    visit(DecodeAudio, "DecodeAudio");
    visit(Complete, "Complete");

    std::cout << std::boolalpha
        << "{\n  \"dry_run\": true, \"mode\": \"" << o.mode
        << "\", \"topology\": \"" << o.topology << "\", \"tokens\": " << o.tokens;
    std::cout << ",\n  \"steps\": " << cfg.steps << ", \"shift\": " << cfg.shift
              << ", \"audio_shift\": " << cfg.audio_shift << ", \"route_scale\": " << cfg.route_scale;
    if (o.width || o.height || o.frames || o.fps || o.audio_len || o.text_rows ||
        !o.prompt.empty() || !o.prompt_features.empty() || !o.out.empty()) {
        std::cout << ",\n  ";
        describe(std::cout, o, seq);
    }
    if (o.seed) std::cout << ",\n  \"seed\": " << *o.seed;
    if (o.width) std::cout << ",\n  \"width\": " << *o.width;
    if (o.height) std::cout << ",\n  \"height\": " << *o.height;
    if (!o.input_image.empty()) std::cout << ",\n  \"input_image\": " << json_path(o.input_image);
    if (o.strength)
        std::cout << ",\n  \"strength\": " << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << *o.strength;
    std::cout << ",\n  \"paths\": {\n    \"config_json\": " << json_path(p.config_json)
        << ",\n    \"magi2_dir\": " << json_path(p.magi2_dir)
        << ",\n    \"text_encoder\": " << json_path(p.text_encoder)
        << ",\n    \"turbo_vaed\": " << json_path(p.turbo_vaed)
        << ",\n    \"ear_vae\": " << json_path(p.ear_vae)
        << ",\n    \"wan22_vae\": " << json_path(p.wan22_vae)
        << "\n  },\n  \"residency\": {\n    \"ranks\": " << budget.ranks
        << ", \"gtt_bytes_per_rank\": " << o.gtt
        << ", \"expert_bytes_per_rank\": " << local_payload
        << ", \"storage_bytes_per_rank\": " << local_payload + budget.fixed_per_rank
        << ", \"reserve_gib_per_rank\": " << o.reserve
        << ",\n    \"usable_bytes_per_rank\": " << budget.usable_per_rank
        << ", \"fixed_bytes_per_rank\": " << budget.fixed_per_rank
        << ",\n    \"slots_per_rank\": " << budget.slots_per_rank
        << ", \"resident_slots\": " << budget.slots() << ", \"total_slots\": " << expert_instances
        << ",\n    \"overflow_bytes\": " << budget.overflow_bytes()
        << "\n  },\n  \"usb4_payload_bytes_per_step\": " << payload;
    if (o.topology == "pp2")
        std::cout << ",\n  \"additional_return_bytes_per_video_row\": " << sharding::pp2_return_bytes(1, 0)
                  << ", \"additional_return_bytes_per_audio_row\": " << sharding::pp2_return_bytes(0, 1);
    std::cout << ",\n  \"lifecycle\": {\n    \"order_and_dit_budget_ok\": " << (run.stage() == Complete)
        << ", \"reference_enabled\": " << requires_reference(mode)
        << ",\n    \"peak_dit_bytes_per_rank\": " << run.peak_committed_bytes()
        << ",\n    \"stages\": [" << stages << "]\n  }\n}\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && string_view(argv[1]) == "--help")) {
        std::cout << usage;
        return 0;
    }
    try {
        run_request(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "magi2: " << e.what() << '\n';
        return 1;
    }
}
