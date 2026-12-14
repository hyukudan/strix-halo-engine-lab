#include "strix/cli/binary_io.hpp"
#include "strix/cli/generation_args.hpp"
#include "strix/cli/token_input.hpp"
#include "strix/serve/cli_options.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace cli = strix::cli;
namespace sv = strix::serve;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class Read>
void invalid(Read read, std::string_view expected) {
    try { read(); }
    catch (const std::invalid_argument& e) {
        if (e.what() == expected) return;
        throw;
    }
    throw std::runtime_error("accepted option expecting " + std::string(expected));
}

void prompt_inputs() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() /
        ("strix-cli-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(root), "test directory");
    struct Scratch {
        fs::path path;
        ~Scratch() { std::error_code ec; fs::remove_all(path, ec); }
    } scratch{root};
    const auto path = (root / "prompt").string();
    const std::string text = " 1, ,\t0002,4294967295\r\n,";
    cli::write_values(path, std::vector<char>(text.begin(), text.end()));
    const auto bytes = cli::read_bytes(path, text.size());
    check(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()) == text, "bounded binary I/O");
    invalid([&] { (void)cli::read_bytes(path, text.size() - 1U); },
            path + " is larger than " + std::to_string(text.size() - 1U) + " bytes");
    const std::vector<std::uint32_t> ids{1, 2, UINT32_MAX};
    check(cli::pair_ids("@" + path, strix::core::parse_u32) == ids &&
          cli::pair_ids(text, strix::core::parse_u32) == ids && cli::read_digit_run_ids(path) == ids,
          "pair and annotated prompt IDs");
    check(cli::digit_run_ids("[1 234]\n56") == std::vector<std::uint32_t>{1, 234, 56},
          "legacy decimal-run boundaries");
    invalid([&] { (void)cli::pair_ids("@" + path + ".missing", strix::core::parse_u32); },
            "cannot read " + path + ".missing");
    for (auto bad : {"-1", "4294967296", "1,23x", "1 2"})
        invalid([&] { (void)cli::pair_ids(bad, strix::core::parse_u32); },
                "expected an unsigned 32-bit decimal integer");
    check(cli::logits_fnv(std::vector<float>{0.0F, -0.0F, 1.0F, -2.5F}) == 0xe77612f3f2f5f8faULL,
          "logit byte order and historical seed");
}

void generation_options(std::string_view flag, std::string_view unsupported) {
    std::string model, ids;
    std::uint32_t count = 32, rows = 16, context = 4096;
    bool inspect = false;
    const cli::GenerationArgs generation{model, ids, count, rows, context, inspect, flag};
    const std::vector<std::string> args{
        "--model", "file", "--prompt-ids", "1,2", std::string(flag), "0", "--rows", "8",
        "--max-pos", "4294967295", "--print-effective-config", std::string(unsupported)};
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& name = args[i];
        const bool consumed = generation.read(name, cli::value_after(args, i));
        check(consumed == (name != unsupported), "generation flag escaped its route");
    }
    check(model == "file" && ids == "1,2" && count == 0 && rows == 8 && context == UINT32_MAX && inspect,
          "generation projection");
    for (auto bad : {"", "-1", "+1", " 1", "1 ", "3.0", "0x1", "4294967296"}) {
        invalid([&] { generation.read(flag, [=] { return bad; }); }, "expected an unsigned 32-bit decimal integer");
        check(count == 0, "invalid count changed the route");
    }
    const std::vector<std::string> missing{"--model"};
    std::size_t index = 0;
    invalid([&] { generation.read("--model", cli::value_after(missing, index, cli::MissingValue::missing)); },
            "missing value for --model");
}

void pair_options() {
    cli::PairArgs pair(1234);
    check(pair.port == 1234 && pair.placement == "auto" && pair.transport == "usb4auto" &&
          pair.repeat == 1 && pair.legacy_rank == -1, "pair defaults");
    std::vector<std::string> args{"--prompt-ids", "@prompt", "--repeat", "0", "--rank", "1",
        "--transport", "tcp", "--peer", "localhost", "--port", "0", "--placement", "pair",
        "--self-cut", "1,2", "--generate"};
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    const int count = static_cast<int>(args.size());
    for (int i = 0; i < count; ++i) {
        const auto next = cli::value_after<std::string>(count, argv.data(), i, cli::MissingValue::missing);
        const auto& flag = args[static_cast<std::size_t>(i)];
        check(pair.read_pair(flag, next, strix::core::parse_u32) == (flag != "--generate"),
              "pair parser consumed a family flag");
    }
    check(pair.ids == "@prompt" && pair.repeat == 1 && pair.legacy_rank == 1 && pair.placement == "pair" &&
          pair.transport == "tcp" && pair.peer == "localhost" && pair.port == 0 && pair.self_cut == "1,2",
          "pair arguments");
    int last = count - 1;
    args.back() = "--port";
    argv.back() = args.back().data();
    invalid([&] { pair.read_pair("--port", cli::value_after<std::string>(count, argv.data(), last,
        cli::MissingValue::missing), strix::core::parse_u32); }, "missing value for --port");
    invalid([&] { pair.read_pair("--rank", [] { return "-1"; }, strix::core::parse_u32); },
            "expected an unsigned 32-bit decimal integer");
    pair.read_pair("--rank", [] { return "+1"; }, [](const std::string& value) {
        return static_cast<unsigned>(std::stoul(value));
    });
    check(pair.legacy_rank == 1, "pair parser overrode the rank converter");
}

void serve_options() {
    invalid([] { (void)cli::positive_option<int>("--slots", "-1"); }, "invalid --slots");
    sv::PackedServeOptions serve;
    std::uint32_t context = 0;
    check(serve.draft && serve.mixed && !serve.trace && !serve.explicit_slots && serve.slots == 8, "packed defaults");
    std::vector<std::string> words{"serve", "--model", "m", "--context", "42", "--slots", "1",
        "--bind", "localhost", "--port", "0", "--separate-prefill", "--no-draft", "--trace-steps", "--no-mtp"};
    std::vector<char*> argv;
    for (auto& word : words) argv.push_back(word.data());
    const int argc = static_cast<int>(argv.size());
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[static_cast<std::size_t>(i)];
        check(serve.read(flag, cli::value_after(argc, argv.data(), i), context) == (flag != "--no-mtp"),
              "MTP options belong to the backend");
    }
    check(serve.model == "m" && context == 42 && serve.explicit_slots && serve.slots == 1 &&
          !serve.draft && !serve.mixed && serve.trace && serve.http.bind_address == "localhost" && !serve.http.port,
          "packed switches");
    const auto port = [&](std::string_view text) { serve.read("--port", [&] { return text; }, context); };
    port("65535");
    invalid([&] { port("65536"); }, "--port exceeds 65535");
    invalid([&] { port("-1"); }, "--port expects an unsigned integer");
    check(serve.http.port == 65535, "invalid port narrowed");
    int i = 3;
    invalid([&] { serve.read("--context", cli::value_after(i + 1, argv.data(), i), context); }, "--context needs a value");
}
} // namespace

int main() try {
    prompt_inputs();
    generation_options("--gen", "--n-gen");
    generation_options("--n-gen", "--gen");
    pair_options();
    serve_options();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
