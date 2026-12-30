#include "strix/models/magi2/magi2_qwen_prompt.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#ifdef __CUDACC__
#include "strix/qwen35/cuda_engine.hpp"
#endif

#include <bit>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace magi2 = strix::magi2;

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
                  std::numeric_limits<float>::is_iec559);
    std::string model, prompt, out;
    bool dry = false, supplied = false;
    int device = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--dry-run") { dry = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value = argv[i];
        if (key == "--model") model = value;
        else if (key == "--prompt") { prompt = value; supplied = true; }
        else if (key == "--out") out = value;
        else if (key == "--device") {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, device);
            if (parsed.ec != std::errc{} || parsed.ptr != end || device < 0)
                throw std::invalid_argument("expected a non-negative CUDA device ordinal");
        } else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (model.empty() || !supplied || (!dry && (out.empty() || device < 0)))
        throw std::invalid_argument("usage: --model MODEL.gguf --prompt TEXT (--dry-run | --device N --out prompt_features.bin)");

    const auto tokenizer = strix::serve::BpeTokenizer::load_gguf(model);
    const auto close = tokenizer->encode("<|im_end|>");
    if (close.size() != 1 || tokenizer->encode("<|im_start|>").size() != 1)
        throw std::runtime_error("missing Qwen chat tokens");
    auto render_user = [&](const std::string& content) {
        return tokenizer->encode("<|im_start|>user\n" + content + "<|im_end|>\n");
    };
    auto encode = [&](std::string_view text) { return tokenizer->encode_ordinary(text); };
    const auto p = magi2::format_qwen_prompt(prompt, render_user, encode, close.front());
    constexpr std::size_t width = 5120;
    if (!p.prompt_start || p.prompt_start >= p.ids.size() || p.ids.size() > UINT32_MAX ||
        p.ids.size() > SIZE_MAX / (width * sizeof(float)))
        throw std::runtime_error("invalid prompt extent");
    const auto rows = p.ids.size() - p.prompt_start;
    const auto bytes = rows * width * sizeof(float);
    std::cout << "tokens=" << p.ids.size() << " prompt_start=" << p.prompt_start
              << " rows=" << rows << " width=" << width << " bytes=" << bytes << '\n';
    if (dry) return 0;
#ifdef __CUDACC__
    namespace q = strix::qwen35;
    if (std::filesystem::exists(out) && std::filesystem::equivalent(model, out))
        throw std::invalid_argument("output aliases model");
    auto check = [](cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    check(cudaSetDevice(device));
    q::EngineOptions opt;
    opt.max_positions = static_cast<std::uint32_t>(p.ids.size());
    opt.load_mtp = false;
    opt.capture_layer_index = magi2::qwen_capture_layer_index;
    auto engine = q::CudaEngine::from_gguf(model, opt);
    if (engine->config().hidden != width || engine->config().layers != 64)
        throw std::runtime_error("expected Qwen 27B dimensions");
    (void)engine->prefill(p.ids.data(), opt.max_positions, q::LogitRows::none);
    const auto* hidden = engine->captured_hidden();
    if (!hidden) throw std::runtime_error("missing layer capture");
    std::vector<float> values(rows * width);
    check(cudaMemcpy(values.data(), hidden + p.prompt_start * width, bytes, cudaMemcpyDeviceToHost));
    for (float v : values)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite prompt feature");
    std::ofstream file(out, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(bytes));
    file.close();
    if (!file || std::filesystem::file_size(out) != bytes) throw std::runtime_error("feature write failed");
#else
    throw std::runtime_error("CPU build supports only --dry-run");
#endif
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
