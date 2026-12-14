#include "moe_core/grouped_strixpack.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/pack_source.hpp"
#include "core/iu4_onfly.hpp"
#include "weight/readers/pack_integrity.hpp"
#include "weight/readers/pack_safetensors.hpp"

#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace wei = strix::weight;
namespace calib = wei::calib;
namespace sp = wei::sp;
namespace grouped = strix::moe_core::grouped_strixpack;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
void refused(F&& invoke) {
    try {
        invoke();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("memory limit should have rejected request");
}

void shard_integrity_contract() {
    const std::string digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const auto manifest = [&](const std::string& name, const std::string& size, const std::string& hash) {
        std::istringstream text(R"({"weight_map":{"tensor":"../shard.safetensors"},"shard_integrity":{")" + name +
            R"(":{"bytes":)" + size + R"(,"sha256":")" + hash + R"("}}})");
        return wei::read_safetensors_manifest(text, "fixture");
    };
    const std::string name = "../shard.safetensors";
    const auto entry = manifest(name, "3", digest).shard("pack", name);
    require(entry.name == name && entry.integrity && entry.integrity->bytes == 3, "declared shard identity");
    auto payload = std::array<std::uint8_t, 3>{'a', 'b', 'c'};
    std::array<std::uint8_t, 2> buffer{};
    unsigned reads = 0;
    const auto reader = [&](std::uint64_t offset, std::span<std::uint8_t> bytes) {
        ++reads;
        std::copy_n(payload.data() + static_cast<std::size_t>(offset), bytes.size(), bytes.data());
    };
    wei::verify_shard_content(*entry.integrity, name, payload.size(), buffer, reader);
    require(reads == 2, "shard verification covers the final partial block");
    refused([&] { wei::verify_shard_content(*entry.integrity, name, payload.size() - 1, buffer, reader); });
    require(reads == 2, "size rejection must precede content reads");
    payload.back() = 'd';
    refused([&] { wei::verify_shard_content(*entry.integrity, name, payload.size(), buffer, reader); });
    require(manifest(name, "9007199254740993", digest).integrity.at(name).bytes == 9007199254740993ULL,
            "manifest retains integer precision");
    for (const char* size : {"0", "-1", "1.0", "1e2", "9223372036854775808"})
        refused([&] { (void)manifest(name, size, digest); });
    refused([&] { (void)manifest(name, "3", "invalid"); });
    refused([&] { (void)manifest("unlisted.safetensors", "3", digest); });
}

void moment_layers() {
    using calib::MomentLayout;
    constexpr std::size_t limit = 3U * 4U * sizeof(double);
    calib::MomentSet moments(1, MomentLayout::diagonal, limit);
    const std::array<std::string, 1> tensors{"weights"};
    const std::array<std::uint32_t, 1> ids{72};
    const std::array<float, 8> x{1, 2, 3, 4, -2, 3, 0, 1};
    const auto window = moments.add_window(ids);
    for (const auto* path : {"first.moments", "second.moments"}) {
        auto* lhs = &moments.declare("lhs", 4, tensors);
        auto* rhs = &moments.declare("rhs", 4, tensors);
        const std::array targets{lhs, rhs};
        moments.add(window, targets, x.data(), 2);
        require(moments.moment_bytes() == 64U && lhs->h == std::vector<double>{5, 13, 9, 17} &&
                lhs->h == rhs->h && lhs->rows == 2, "diagonal sums or scratch bound");
        moments.flush_layer(path);
        require(moments.moment_bytes() == 0 && moments.inputs().empty(), "flush retained old buffers");
        const auto reopened = calib::MomentSet::read(path, 64);
        require(reopened.layout() == MomentLayout::diagonal && reopened.find("lhs")->diagonal(1) == 13 &&
                reopened.find("rhs")->rows == 2 && reopened.provenance().windows().size() == 1,
                "diagonal serialization lost moments or provenance");
        refused([&] { (void)calib::MomentSet::read(path, 63); });
        std::filesystem::remove(path);
    }
    calib::MomentSet too_small(1, MomentLayout::diagonal, 63);
    too_small.add_window(ids);
    auto* input = &too_small.declare("lhs", 4, tensors);
    const std::array targets{input};
    refused([&] { too_small.add(0, targets, x.data(), 2); });
    require(input->rows == 0 && input->h == std::vector<double>(4), "failed update changed moments");
    refused([&] { (void)too_small.declare("rhs", 4, tensors); });
    calib::MomentSet full(1, MomentLayout::full, 2U * 16U * sizeof(double));
    full.add_window(ids);
    auto* dense = &full.declare("lhs", 4, tensors);
    const std::array full_target{dense};
    full.add(0, full_target, x.data(), 2);
    require(dense->h[4] == -4 && dense->diagonal(1) == 13, "full and diagonal accumulation disagree");
    full.flush_layer("full.moments");
    require(calib::MomentSet::read("full.moments", 128).find("lhs")->h[4] == -4, "legacy full round trip");
    std::filesystem::remove("full.moments");
}

struct Fixture {
    sp::Header header;
    std::vector<std::uint8_t> packed;
    std::array<float, 256> decoded{};
};

template <class Storage>
Fixture make_operand() {
    Fixture fixture;
    fixture.header.bits = Storage::bits;
    fixture.header.base = -2;
    fixture.header.table = sp::linear_table<Storage::bits>();
    fixture.header.flags = sp::kFlagLinear;
    fixture.packed.resize(2U * Storage::bytes);
    for (unsigned row = 0; row < 2; ++row) {
        std::array<unsigned, 128> codes{};
        const std::array<std::uint8_t, 4> scales{2, 8, 17, 26};
        for (unsigned k = 0; k < codes.size(); ++k) {
            codes[k] = (k + row) % (2U * Storage::levels);
            const auto scale = scales[k / 32U];
            const float reference = std::ldexp(static_cast<float>(2U * (codes[k] % Storage::levels) + 1U) *
                                                (1.0F + static_cast<float>(scale % 8U) / 8.0F),
                                                static_cast<int>(scale / 8U) - 2);
            fixture.decoded[row * 128U + k] = codes[k] < Storage::levels ? reference : -reference;
        }
        auto* block = fixture.packed.data() + row * Storage::bytes;
        sp::pack_block<Storage>(codes.data(), scales.data(), block);
        for (unsigned k = 0; k < 128; ++k)
            require(std::bit_cast<std::uint32_t>(sp::decode<Storage>(block, k, fixture.header)) ==
                    std::bit_cast<std::uint32_t>(fixture.decoded[row * 128U + k]), "packed decode vs arithmetic");
    }
    return fixture;
}

void mixed_group() {
    const std::array images{make_operand<sp::SP2Storage>(), make_operand<sp::SP3Storage>(),
                            make_operand<sp::SP4Storage>()};
    const std::array formats{wei::kSP2WeightStorage, wei::kSP3WeightStorage, wei::kSP4WeightStorage};
    const std::array<std::string_view, 3> names{"cold", "hot", "wide"};
    std::vector<wei::Byte> source_bytes(2U * 256U, wei::Byte{7});
    const wei::Slice codes{wei::memory_source(source_bytes), {0, source_bytes.size()}};
    const wei::PackMatrixSource source{wei::PackMatrixSource::Encoding::bf16, 2, 128, codes, {}};
    wei::Digest256 digest{};
    require(bool(source.digest(digest)), "source digest");
    const auto file = "grouped.lp";
    const auto publish = [&] {
        wei::LowbitPackWriter writer(digest, file, names);
        for (std::size_t e = 0; e < names.size(); ++e)
            writer.add(std::string(names[e]), formats[e], 2, 128, digest, images[e].packed, images[e].header);
        require(bool(writer.finish()), "stream pack publish");
    };
    publish();

    wei::LowbitPack pack;
    require(wei::LowbitPack::open(file, digest, pack).code == wei::Error::unsupported_arithmetic,
            "native reader accepted host-only storages");
    require(bool(wei::LowbitPack::open_host(file, digest, pack)) && bool(pack.verify_identity()), "pack admission");
    std::array<grouped::Matrix, 3> staged;
    std::array<grouped::MatrixView, 3> views;
    for (std::size_t e = 0; e < names.size(); ++e) {
        const auto& entry = pack.entries()[e];
        require(entry.tensor == names[e] && bool(staged[e].load(pack, entry, source)), "stage packed expert");
        views[e] = staged[e].view();
        std::array<std::uint8_t, sp::kHeaderBytes> expected{}, actual{};
        images[e].header.write(expected.data());
        views[e].header.write(actual.data());
        require(std::ranges::equal(views[e].bytes, images[e].packed) && expected == actual, "container byte round trip");
    }
    std::array<std::uint32_t, 6> ids{2, 0, 1, 2, 0, 1};
    const std::array<float, 6> route_weights{1, 1, 1, 1, 1, 1};
    const auto plan = strix::moe_core::build_expert_major_plan({3, 2, 3, 0, ids}, route_weights, 1);
    std::vector<float> x(3U * 128U), y(ids.size() * 2U), gather(ids.size() * 128U);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i % 67U) + 1U) / 128.0F;
    require(bool(grouped::project(plan, views, grouped::InputRows::token, 128, 2, x, y)), "grouped projection");
    for (const auto& tile : plan.tiles) {
        const auto a = tile.first_assignment;
        const auto* token = x.data() + 128U * plan.grouping.assignment_rows[a];
        std::copy_n(token, 128, gather.data() + 128U * a);
        for (unsigned out = 0; out < 2; ++out) {
            float sum = 0;
            for (unsigned col = 0; col < 128; ++col)
                sum = std::fma(token[col], images[tile.expert].decoded[out * 128U + col], sum);
            require(std::bit_cast<std::uint32_t>(sum) == std::bit_cast<std::uint32_t>(y[a * 2U + out]),
                    "mixed grouped projection vs independent arithmetic");
        }
    }
    const auto reference = y;
    require(bool(grouped::project(plan, views, grouped::InputRows::assignment, 128, 2, gather, y)) &&
            y == reference, "assignment-major input differs");
    views.back().header.bits = 2;
    require(!grouped::project(plan, views, grouped::InputRows::token, 128, 2, x, y) && y == reference,
            "bad mixed format modified output");
    pack = wei::LowbitPack{};
    staged = {};
    std::filesystem::remove(file);

    const auto checked = "grouped-checked.lp";
    {
        wei::LowbitPackWriter writer(digest, checked, names, wei::PackVersion::checked);
        for (std::size_t e = 0; e < names.size(); ++e)
            writer.add(std::string(names[e]), formats[e], 2, 128, digest, images[e].packed, images[e].header,
                       {e == 0 ? "unused" : "projection", "fixture@1", {}});
        require(bool(writer.finish()), "publish checked mixed pack");
    }
    {
        // The inactive role is damaged before opening. Loading the hot set and projecting
        // repeated routed experts from a different role still succeed.
        require(bool(wei::LowbitPack::open_host(checked, digest, pack)), "checked pack admission");
        const auto cold = pack.entries()[0].offset;
        pack = {};
        {
            std::fstream out(checked, std::ios::in | std::ios::out | std::ios::binary);
            out.seekp(static_cast<std::streamoff>(cold));
            out.put(static_cast<char>(images[0].packed[0] ^ 1U));
            require(bool(out), "damage inactive role");
        }
        require(bool(wei::LowbitPack::open_host(checked, digest, pack)), "lazy pack ignores untouched payload at open");
        require(pack.role_entries("projection").size() == 2U && pack.role_entries("unused").size() == 1U,
                "role index misses entries");
        grouped::ExpertBank bank(pack, "projection", {"cold", "hot", "wide"});
        const std::array<std::uint64_t, 3> hot_counts{0, 15, 10};
        require(bool(bank.warm(hot_counts, 1)), "warm hottest expert");
        grouped::MatrixView one, two;
        require(bool(bank.load(1, one)) && bool(bank.load(1, two)) &&
                one.bytes.data() == two.bytes.data() && reinterpret_cast<std::uintptr_t>(one.bytes.data()) % 4096U == 0,
                "expert views reuse the same page-aligned address");
        const std::array<std::uint32_t, 6> active{1, 2, 2, 1, 2, 1};
        const auto routed = strix::moe_core::build_expert_major_plan({3, 2, 3, 0, active}, route_weights, 1);
        std::array<grouped::MatrixView, 3> direct{};
        direct[1] = one;
        require(bool(bank.load(2, direct[2])), "load second routed expert");
        require(bool(grouped::project(routed, direct, grouped::InputRows::token, 128, 2, x, y)),
                "direct packed projection");
        const auto expected = y;
        require(bool(grouped::project(routed, bank, grouped::InputRows::token, 128, 2, x, y)) && y == expected,
                "lazy packed projection differs from direct projection");
        wei::MappedBytes bad;
        require(!pack.map_tensor("cold", bad) && bad.bytes.empty() && !pack.verify_identity(),
                "payload integrity did not reject the damaged inactive role on demand");
    }
    pack = {};
    std::filesystem::remove(checked);
}
}  // namespace

// A GGUF Q8_0 matrix is a pack source: the checkpoint opens by its .gguf name, the matrix binds as q8_0 and decodes to
// float(d) * q per 32-weight block, the dequantisation every Q8_0 engine runs.
void gguf_q8_0_source() {
    const auto u32 = [](std::string& b, std::uint32_t v) { for (unsigned i = 0; i < 4U; ++i) b += static_cast<char>((v >> (8U * i)) & 0xFFU); };
    const auto u64 = [](std::string& b, std::uint64_t v) { for (unsigned i = 0; i < 8U; ++i) b += static_cast<char>((v >> (8U * i)) & 0xFFU); };
    std::string file = "GGUF";
    u32(file, 3U); u64(file, 1U); u64(file, 1U);
    const std::string key = "general.architecture", arch = "fixture", name = "blk.0.attn_qkv.weight";
    u64(file, key.size()); file += key; u32(file, 8U); u64(file, arch.size()); file += arch;
    u64(file, name.size()); file += name; u32(file, 2U); u64(file, 64U); u64(file, 2U); u32(file, 8U); u64(file, 0U);
    while (file.size() % 32U) file += static_cast<char>(0);
    const std::array<std::uint16_t, 4> d{0x3800U, 0x3C00U, 0xB400U, 0x4100U};  // 0.5, 1, -0.25, 2.5
    std::vector<float> expect;
    for (unsigned b = 0; b < 4U; ++b) {
        file += static_cast<char>(d[b] & 0xFFU); file += static_cast<char>(d[b] >> 8U);
        for (int j = 0; j < 32; ++j) {
            const auto q = static_cast<std::int8_t>(j * 7 - 100 + static_cast<int>(b));
            file += static_cast<char>(q);
            expect.push_back(strix::core::onfly::f16_bits_to_f32(d[b]) * static_cast<float>(q));
        }
    }
    { std::ofstream out("q8_source.gguf", std::ios::binary); out.write(file.data(), static_cast<std::streamsize>(file.size())); }
    {
        wei::PackCheckpoint checkpoint;
        require(bool(wei::PackCheckpoint::open("q8_source.gguf", checkpoint)), "GGUF checkpoint opens");
        const auto* tensor = checkpoint.find(name);
        require(tensor != nullptr, "GGUF tensor indexed");
        wei::PackMatrixSource source;
        require(bool(wei::PackMatrixSource::bind(checkpoint, *tensor, source)) && source.encoding == wei::PackMatrixSource::Encoding::q8_0 &&
                source.rows == 2U && source.columns == 64U, "Q8_0 binds as a 2 x 64 q8_0 matrix");
        std::vector<float> values;
        wei::Digest256 digest{}, again{};
        require(bool(source.decode(values, &digest)) && values.size() == expect.size(), "Q8_0 decodes");
        for (std::size_t i = 0; i < values.size(); ++i)
            require(std::bit_cast<std::uint32_t>(values[i]) == std::bit_cast<std::uint32_t>(expect[i]), "Q8_0 value = float(d) * q");
        require(bool(source.digest(again)) && again.bytes == digest.bytes, "decode and digest name the same source bytes");
    }
    std::filesystem::remove("q8_source.gguf");
}

// The released DeepSeek-V4.1-Flash-1214 layout (config.json quantization_config: fp8, weight_block_size [32, 32],
// scale_fmt ue8m0, expert_dtype fp4), as a sharded checkpoint directory with its index:
//   layers.L.ffn.experts.E.wN.weight  I8      [rows, columns / 2]        two E2M1 codes per byte, low nibble first
//   layers.L.ffn.experts.E.wN.scale   F8_E8M0 [rows, columns / 32]       one scale per 32 columns of a row
//   layers.L.attn.wq_a.weight         F8_E4M3 [rows, columns]
//   layers.L.attn.wq_a.scale          F8_E8M0 [rows / 32, columns / 32]  one scale per 32 x 32 block
// The expected values are computed here from the format statement (the reference converter's FP4 table and
// 2^(e - 127)), not through the reader's decoders.
void deepseek_v41_flash_1214_sources() {
    namespace fs = std::filesystem;
    const fs::path dir = "ds41-1214-fixture";
    fs::remove_all(dir);
    fs::create_directory(dir);
    struct Tensor {
        std::string name, dtype;
        std::array<std::size_t, 2> shape;
        std::vector<std::uint8_t> bytes;
    };
    const auto pattern = [](std::size_t n, std::uint32_t seed, unsigned modulus, unsigned offset) {
        std::vector<std::uint8_t> out(n);
        std::uint32_t state = seed;
        for (auto& b : out) {
            state = state * 1664525U + 1013904223U;
            b = static_cast<std::uint8_t>(offset + (state >> 16U) % modulus);
        }
        return out;
    };
    constexpr std::size_t kExpertRows = 64, kExpertColumns = 128, kWideRows = 128, kWideColumns = 64;
    constexpr std::size_t kFp8Rows = 64, kFp8Columns = 96;
    std::vector<Tensor> tensors;
    // gate (w1) and up (w3) are [inter, dim], down (w2) is [dim, inter]. Every nibble occurs, both zeros included.
    tensors.push_back({"layers.0.ffn.experts.0.w1.weight", "I8", {kExpertRows, kExpertColumns / 2U},
                       pattern(kExpertRows * kExpertColumns / 2U, 1U, 256U, 0U)});
    tensors.push_back({"layers.0.ffn.experts.0.w1.scale", "F8_E8M0", {kExpertRows, kExpertColumns / 32U},
                       pattern(kExpertRows * kExpertColumns / 32U, 2U, 12U, 115U)});
    tensors.push_back({"layers.0.ffn.experts.0.w2.weight", "I8", {kWideRows, kWideColumns / 2U},
                       pattern(kWideRows * kWideColumns / 2U, 3U, 256U, 0U)});
    tensors.push_back({"layers.0.ffn.experts.0.w2.scale", "F8_E8M0", {kWideRows, kWideColumns / 32U},
                       pattern(kWideRows * kWideColumns / 32U, 4U, 12U, 115U)});
    auto fp8_codes = pattern(kFp8Rows * kFp8Columns, 5U, 256U, 0U);
    for (auto& code : fp8_codes)
        if ((code & 0x7fU) == 0x7fU) code = static_cast<std::uint8_t>(code & 0x80U);  // a weight holds no NaN code
    tensors.push_back({"layers.0.attn.wq_a.weight", "F8_E4M3", {kFp8Rows, kFp8Columns}, fp8_codes});
    tensors.push_back({"layers.0.attn.wq_a.scale", "F8_E8M0", {kFp8Rows / 32U, kFp8Columns / 32U},
                       pattern(kFp8Rows / 32U * (kFp8Columns / 32U), 6U, 12U, 113U)});
    // An FP8 linear without a scale plane, and one whose block scale is the E8M0 NaN.
    tensors.push_back({"layers.0.attn.wkv.weight", "F8_E4M3", {32U, 32U}, std::vector<std::uint8_t>(32U * 32U, 0x38U)});
    tensors.push_back({"layers.0.attn.wo_a.weight", "F8_E4M3", {32U, 32U}, std::vector<std::uint8_t>(32U * 32U, 0x38U)});
    tensors.push_back({"layers.0.attn.wo_a.scale", "F8_E8M0", {1U, 1U}, {0xffU}});

    const std::string shard = "model-00001-of-00001.safetensors";
    const std::string quote = "\"";
    std::string header = "{", index;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const std::string comma = i ? "," : "";
        header += comma + quote + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + std::to_string(t.shape[0]) + "," +
                  std::to_string(t.shape[1]) + "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + t.bytes.size()) + "]}";
        index += comma + quote + t.name + "\":\"" + shard + quote;
        offset += t.bytes.size();
    }
    header += "}";
    index = "{\"metadata\":{\"total_size\":" + std::to_string(offset) + "},\"weight_map\":{" + index + "}}";
    while (header.size() % 8U) header += ' ';
    {
        std::ofstream out(dir / shard, std::ios::binary);
        const std::uint64_t length = header.size();
        for (unsigned i = 0; i < 8U; ++i) out.put(static_cast<char>((length >> (8U * i)) & 0xffU));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const auto& t : tensors)
            out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        std::ofstream manifest(dir / "model.safetensors.index.json", std::ios::binary);
        manifest << index;
        require(bool(out) && bool(manifest), "write the 1214 fixture");
    }
    {
        wei::PackCheckpoint checkpoint;
        const auto opened = wei::PackCheckpoint::open(dir.string(), checkpoint);
        if (!opened) throw std::runtime_error("1214 fixture directory does not open: " + opened.detail);
        constexpr std::array<float, 16> fp4{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                            -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};  // convert.py FP4_TABLE
        const auto same = [](float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); };
        for (const std::size_t t : {std::size_t{0}, std::size_t{2}}) {
            const auto& codes = tensors[t];
            const auto& scales = tensors[t + 1U];
            const std::size_t rows = codes.shape[0], columns = codes.shape[1] * 2U;
            wei::PackMatrixSource source;
            require(bool(wei::resolve_pack_matrix(checkpoint, codes.name, source)) &&
                    source.encoding == wei::PackMatrixSource::Encoding::mxfp4 && source.rows == rows && source.columns == columns,
                    "1214 FP4 expert binds with its .scale plane");
            std::vector<float> values;
            wei::Digest256 digest{}, again{};
            require(bool(source.decode(values, &digest)) && values.size() == rows * columns, "1214 FP4 expert decodes");
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t c = 0; c < columns; ++c) {
                    const unsigned byte = codes.bytes[r * (columns / 2U) + c / 2U];
                    const float scale = std::ldexp(1.0F, static_cast<int>(scales.bytes[r * (columns / 32U) + c / 32U]) - 127);
                    require(same(values[r * columns + c], fp4[c % 2U ? byte >> 4U : byte & 15U] * scale),
                            "1214 FP4 value = table[nibble] * 2^(scale - 127), low nibble first");
                }
            require(bool(source.digest(again)) && again.bytes == digest.bytes, "1214 FP4 decode and digest agree");
        }
        {
            const auto& codes = tensors[4];
            const auto& scales = tensors[5];
            wei::PackMatrixSource source;
            require(bool(wei::resolve_pack_matrix(checkpoint, codes.name, source)) &&
                    source.encoding == wei::PackMatrixSource::Encoding::fp8_block32 && source.rows == kFp8Rows &&
                    source.columns == kFp8Columns, "1214 FP8 linear binds with its 32 x 32 E8M0 .scale plane");
            std::vector<float> values;
            wei::Digest256 digest{}, again{};
            require(bool(source.decode(values, &digest)) && values.size() == kFp8Rows * kFp8Columns, "1214 FP8 linear decodes");
            for (std::size_t r = 0; r < kFp8Rows; ++r)
                for (std::size_t c = 0; c < kFp8Columns; ++c) {
                    const unsigned code = codes.bytes[r * kFp8Columns + c], e = (code >> 3U) & 15U, m = code & 7U;
                    // E4M3: bias 7, subnormals m * 2^-9.
                    const float magnitude = e == 0U ? std::ldexp(static_cast<float>(m), -9)
                                                    : std::ldexp(1.0F + static_cast<float>(m) / 8.0F, static_cast<int>(e) - 7);
                    const float scale = std::ldexp(1.0F, static_cast<int>(scales.bytes[r / 32U * (kFp8Columns / 32U) + c / 32U]) - 127);
                    require(same(values[r * kFp8Columns + c], (code & 0x80U ? -magnitude : magnitude) * scale),
                            "1214 FP8 value = e4m3(code) * 2^(scale - 127) per 32 x 32 block");
                }
            require(bool(source.digest(again)) && again.bytes == digest.bytes, "1214 FP8 decode and digest agree");
        }
        wei::PackMatrixSource source;
        require(wei::resolve_pack_matrix(checkpoint, "layers.0.attn.wkv.weight", source).code == wei::Error::malformed,
                "an FP8 linear without a scale plane is refused");
        std::vector<float> values;
        require(bool(wei::resolve_pack_matrix(checkpoint, "layers.0.attn.wo_a.weight", source)) &&
                source.decode(values).code == wei::Error::malformed, "a NaN E8M0 block scale is refused");
    }
    fs::remove_all(dir);
}

int main() {
    try {
        shard_integrity_contract();
        moment_layers();
        mixed_group();
        gguf_q8_0_source();
        deepseek_v41_flash_1214_sources();
        std::cout << "weight pack CPU reference tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
