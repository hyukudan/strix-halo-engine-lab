#include "strix/models/magi2/magi2_text_stage.hpp"
#include "wfmt/gguf_test_builder.hpp"

#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>

using namespace strix::magi2;
namespace fs = std::filesystem;

template<class Error, class F>
static void rejects(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected rejection");
}

struct Encoder {
    StagedLifecycle& life;
    bool& live;
    bool fail;
    ~Encoder() {
        assert(live && life.stage() == Stage::TextEncode);
        live = false;
    }
    TextRequest encode(const TextRequest& input) const {
        assert(live && life.committed_bytes() == 100);
        rejects<std::logic_error>([&] { life.transition(Stage::LoadDiT, 0, 0); });
        if (fail)
            throw std::runtime_error("encode failed");
        return input;
    }
};

int main(int argc, char** argv) {
    using enum GenerationMode;
    ModelPaths paths;
    paths.text_encoder = fs::temp_directory_path() /
        ("magi2-text-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    auto write = [&](const std::string& data) {
        std::ofstream out(paths.text_encoder, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << data;
        out.close();
    };
    Builder builder;
    builder.str("general.architecture", "qwen35");
    builder.u32("qwen35.block_count", 64);
    builder.u32("qwen35.embedding_length", 5120);
    builder.tensor("test.weight", {1}, 0, 4);
    const auto good = builder.build();
    check(parse(good).metadata_count == 3, "fixture KV count");
    for (auto bad : {good.substr(0, 30), std::string(good).replace(0, 4, "FAIL"),
                     std::string(good).replace(4, 1, 1, char{2}), std::string(good).replace(16, 8, 8, '\xff'),
                     std::string(good).replace(good.find("qwen35"), 6, "wrong!")}) {
        write(bad);
        rejects<std::runtime_error>([&] { inspect_text_encoder(paths.text_encoder); });
    }
    write(good);
    const TextStageBytes bytes{10, 70, 20};
    for (auto mode : {T2I, T2V, I2I, I2V, R2V}) {
        const bool edit = mode != T2I && mode != T2V;
        const TextRequest input = edit ? TextRequest{mode, {}, {}, "change sky", {"image", "mask"}}
                                       : TextRequest{mode, "sky", "fog", {}, {}};
        StagedLifecycle life(100);
        bool live = false;
        int loads = 0;
        bool fail = false;
        auto load = [&](const fs::path& path, const strix::gguf::FileInfo& header) {
            assert(path == paths.text_encoder && header.version == 3 && header.metadata_count == 3);
            assert(!live && life.stage() == Stage::TextEncode);
            live = true;
            ++loads;
            return Encoder{life, live, fail};
        };
        auto run = [&](TextStageBytes sizes) { return run_text_stage(life, paths, input, sizes, load); };
        rejects<std::runtime_error>([&] { run({11, 70, 20}); });
        rejects<std::overflow_error>([&] { run({0, UINT64_MAX, 1}); });
        assert(loads == 0 && life.stage() == Stage::Uninitialized);
        auto output = run(bytes);
        assert(output.mode == mode && output.prompt == input.prompt &&
               output.negative_prompt == input.negative_prompt &&
               output.edit_instruction == input.edit_instruction &&
               output.conditioning_tags == input.conditioning_tags);
        assert(!live && loads == 1 && life.stage() == Stage::FreeTextEncoder);
        assert(life.committed_bytes() == 30 && life.peak_committed_bytes() == 100);
        rejects<std::logic_error>([&] { run(bytes); });
        life.transition(Stage::OptionalRefEncode, 30, 0);
        life.transition(Stage::FreeRefEncoders, 30, 0);
        life.transition(Stage::LoadDiT, 30, 70);
        life = StagedLifecycle(100);
        fail = true;
        rejects<std::runtime_error>([&] { run(bytes); });
        assert(!live && loads == 2 && life.stage() == Stage::TextEncode);
    }
    fs::remove(paths.text_encoder);
    for (const TextRequest& bad : {TextRequest{T2I, " ", {}, {}, {}},
                                   TextRequest{T2V, "a", {}, {}, {"tag"}},
                                   TextRequest{I2I, {}, {}, "edit", {}},
                                   TextRequest{I2V, {}, {}, "edit", {" "}},
                                   TextRequest{R2V, {}, "neg", "edit", {"tag"}}})
        rejects<std::invalid_argument>([&] { bad.validate(); });

    if (argc > 1 && *argv[1]) {
        const auto header = inspect_text_encoder(argv[1]);
        assert(header.version == 3 && header.metadata_count >= 3 && header.data_offset < header.file_size);
        std::cout << "GGUF v3 KV=" << header.metadata_count << " tensors=" << header.tensors.size()
                  << " data_offset=" << header.data_offset << " file_size=" << header.file_size << '\n';
    }
    return failures;
}
