// strix-tokenize: the server's tokenizer from a GGUF file, for prompts and checks.
//   MODEL may also be a Hugging Face tokenizer.json, or a model directory that holds one (EXL3 models such as GLM-5.3).
//   A tokenizer.json outside the generic byte-level layouts is read with the ERNIE loader (the layout the server uses).
//   strix-tokenize MODEL.gguf encode FILE [--sep comma|space | --space]
//                                           token IDs of FILE's bytes (special tokens parsed), comma- or space-separated
//   strix-tokenize MODEL.gguf plain FILE [--sep comma|space | --space]
//                                           same without special-token parsing
//   strix-tokenize MODEL.gguf decode FILE   text of the comma/space-separated token IDs in FILE
//   strix-tokenize MODEL.gguf time FILE [K] the tokenizer's load time and the encode time of FILE (special tokens parsed),
//                                           K runs (default 5): first, min and median, and the token count
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/ernie_chat.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::shared_ptr<const strix::serve::BpeTokenizer> load_tokenizer(const std::string& model) {
    namespace fs = std::filesystem;
    const auto json = fs::is_directory(model) ? (fs::path(model) / "tokenizer.json").string()
                      : fs::path(model).extension() == ".json" ? model : std::string();
    if (!json.empty()) {
        try {
            return strix::serve::BpeTokenizer::load_hf_json(json);
        } catch (const std::invalid_argument&) {
            return strix::serve::load_ernie_tokenizer(json);  // throws its own error when the layout is not ERNIE's either
        }
    }
    return strix::serve::BpeTokenizer::load_gguf(model);
}

}  // namespace

int main(int argc, char** argv) try {
    constexpr const char* kUsage =
        "usage: strix-tokenize MODEL.gguf|tokenizer.json|MODEL_DIR encode|plain FILE [--sep comma|space | --space]\n"
        "       strix-tokenize MODEL.gguf|tokenizer.json|MODEL_DIR decode FILE\n"
        "       strix-tokenize MODEL.gguf|tokenizer.json|MODEL_DIR time FILE [K]\n";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            std::cout << kUsage;
            return 0;
        }
    }
    const std::string mode = argc > 2 ? argv[2] : "";
    char sep = ',';
    if (mode == "encode" || mode == "plain") {
        if (argc < 4) {
            std::cerr << kUsage;
            return 2;
        }
        for (int i = 4; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--space") {
                sep = ' ';
            } else if (arg == "--sep") {
                if (i + 1 >= argc) {
                    std::cerr << "strix-tokenize: --sep expects comma or space\n";
                    return 2;
                }
                const std::string_view val(argv[++i]);
                if (val == "space") sep = ' ';
                else if (val == "comma") sep = ',';
                else {
                    std::cerr << "strix-tokenize: --sep expects comma or space\n";
                    return 2;
                }
            } else if (arg.starts_with("--sep=")) {
                const std::string_view val = arg.substr(6);
                if (val == "space") sep = ' ';
                else if (val == "comma") sep = ',';
                else {
                    std::cerr << "strix-tokenize: --sep expects comma or space\n";
                    return 2;
                }
            } else {
                std::cerr << kUsage;
                return 2;
            }
        }
    } else if (argc != 4 && !(argc == 5 && mode == "time")) {
        std::cerr << kUsage;
        return 2;
    }
    std::ifstream file(argv[3], std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot read ") + argv[3]);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto t_load = std::chrono::steady_clock::now();
    const auto tokenizer = load_tokenizer(argv[1]);
    if (mode == "time") {
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        const double load_ms = ms(std::chrono::steady_clock::now() - t_load);
        const int runs = argc == 5 ? std::max(1, std::stoi(argv[4])) : 5;
        std::vector<double> t;
        std::size_t count = 0;
        for (int k = 0; k < runs; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            count = tokenizer->encode(text, true).size();
            t.push_back(ms(std::chrono::steady_clock::now() - t0));
        }
        const double first = t.front();
        std::sort(t.begin(), t.end());
        std::printf("tokenize: %zu bytes -> %zu tokens; load %.3f ms; encode first %.3f ms, min %.3f ms, median %.3f ms (%d runs)\n", text.size(),
                    count, load_ms, first, t.front(), t[t.size() / 2U], runs);
        return 0;
    }
    if (mode == "encode" || mode == "plain") {
        const auto ids = tokenizer->encode(text, mode == "encode");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i != 0U) std::cout << sep;
            std::cout << ids[i];
        }
        std::cout << '\n';
        return 0;
    }
    if (mode == "decode") {
        std::string spaced = text;
        for (auto& c : spaced) if (c == ',') c = ' ';
        std::istringstream words(spaced);
        std::vector<std::uint32_t> ids;
        for (std::uint64_t id = 0; words >> id;) ids.push_back(static_cast<std::uint32_t>(id));
        std::cout << tokenizer->decode(ids);
        return 0;
    }
    std::cerr << "unknown mode " << mode << '\n';
    return 2;
} catch (const std::exception& error) {
    std::cerr << "strix-tokenize: " << error.what() << '\n';
    return 1;
}
