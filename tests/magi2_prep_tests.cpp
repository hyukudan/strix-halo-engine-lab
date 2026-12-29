#include "strix/models/magi2/magi2_geometry.hpp"
#include "strix/models/magi2/magi2_st_index.hpp"
#include "strix/lowprec/nvfp4_high_even_view.hpp"

#include <bit>
#include <chrono>
#include <iostream>

namespace {
namespace m = strix::magi2;
namespace fs = std::filesystem;
using namespace strix::lowprec;

void check(bool ok) {
    if (!ok) throw std::runtime_error("MAGI-2 check failed");
}

template<class Error, class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

void geometry() {
    using namespace strix::magi2;
    static_assert(moe_layers == 36 && experts_per_layer == 4096 && expert_instances == 147456);
    static_assert(dense_projections == 304 && tensor_bytes == 272247008400ULL);
    static_assert(slot_offsets == std::array<Bytes, 5>{0, 1048576, 1179648, 1703936, 1769472});
    static_assert(expert_bytes == 1769480 && bank_bytes == 260920442880ULL);
    static_assert(resident_scales == 1179648 && fixed_bytes + slot_bytes * expert_instances == tensor_bytes);
    check(device_slots(0, UINT64_MAX) == 0 && device_slots(fixed_bytes - 1, 0) == 0);
    check(device_slots(fixed_bytes + slot_bytes, 1) == 0);
    check(device_slots(fixed_bytes + slot_bytes + 1, 1) == 1);
    check(device_slots(UINT64_MAX, 0) == expert_instances);
    const auto host = host_budget(9 * slot_bytes - 1, slot_bytes, 3 * slot_bytes - 1);
    check(host.ring_slots == 2 && host.cache_slots == 5);
    check(host_budget(1, 2, UINT64_MAX).ring_slots == 0);
    check(host_budget(slot_bytes, 0, 0).cache_slots == 1);
    check(host_budget(UINT64_MAX, 0, 0).cache_slots == expert_instances);
}

void shards() {
    const auto dir = fs::temp_directory_path() /
        ("magi2-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir));
    const auto file = dir / "part.safetensors";
    const auto manifest = dir / "index.json";
    std::ofstream(manifest) << R"({"metadata":{"total_size":5000000000},"weight_map":{"w":"part.safetensors"}})";
    const auto idx = m::index(manifest);
    check(idx.total_size == 5000000000ULL && idx.weight_map.at("w") == file.filename());
    std::string reason;
    check(!m::try_header(file, reason) && !reason.empty());
    const std::string json = R"({"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})";
    auto fixture = [](std::string data) {
        std::string prefix(8, 0);
        prefix[0] = static_cast<char>(data.size());
        return prefix + data + "ab";
    };
    const auto bytes = fixture(json);
    for (std::size_t n = 0; n < bytes.size(); ++n) {
        std::ofstream(file, std::ios::binary) << bytes.substr(0, n);
        check(!m::try_header(file, reason) && !reason.empty());
    }
    for (const auto& bad : {bytes + "x", fixture("{}"), fixture("{"),
             fixture(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}})"),
             fixture(R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})")}) {
        std::ofstream(file, std::ios::binary) << bad;
        check(!m::try_header(file, reason));
    }
    std::ofstream(file, std::ios::binary) << bytes;
    const auto h = m::try_header(file, reason);
    check(h && reason.empty() && h->base == json.size() + 8 && h->size == bytes.size());
    const auto& w = h->tensors.at("w");
    check(w.begin == 0 && w.end == 2 && w.shape.at(0) == 2 && w.dtype == "U8");
    fs::remove(file);
    fs::remove(manifest);
    fs::remove(dir);
}

void decode() {
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned b = 0; b < 256; ++b) {
        for (unsigned k : {0U, 1U}) {
            const unsigned c = k ? b % 16 : b / 16;
            const float x = c >= 8 ? -mag[c % 8] : mag[c];
            for (unsigned s = 0; s <= 126; ++s) {
                const int exp = static_cast<int>(s / 8);
                const float scale = std::ldexp(static_cast<float>((exp ? 8 : 0) + s % 8),
                                               exp ? exp - 10 : -9);
                const float actual = decode_high_even(static_cast<std::uint8_t>(b), k,
                                                       static_cast<std::uint8_t>(s), 0.37f);
                check(std::bit_cast<unsigned>(actual) == std::bit_cast<unsigned>(x * scale * 0.37f));
            }
        }
    }
    for (unsigned s = 127; s < 256; ++s)
        rejects<std::invalid_argument>([&] { decode_high_even(0, 0, static_cast<std::uint8_t>(s), 1); });
    for (float f : {0.f, -1.f, INFINITY, NAN})
        rejects<std::invalid_argument>([&] { decode_high_even(0, 0, 0, f); });

    alignas(16) std::array<std::uint8_t, 32768> codes{};
    alignas(16) std::array<std::uint8_t, 4096> scales{};
    const float globals[] = {2, 3};
    Nvfp4HighEvenView v{2, 256, 128, codes, scales, globals};
    // Physical scale bytes chosen independently across row and group boundaries.
    auto probe = [&](unsigned e, unsigned n, unsigned k, unsigned offset) {
        codes[(256 * e + n) * 64 + k / 2] = 0x2f;
        scales[offset] = 0x40;
        check(v.at(e, n, k) == globals[e] * 2 && v.at(e, n, k + 1) == globals[e] * -12);
        scales[offset] = 0;
    };
    probe(0, 0, 0, 0);
    probe(0, 31, 62, 499);
    probe(0, 32, 64, 516);
    probe(0, 127, 126, 1023);
    probe(0, 128, 0, 1024);
    probe(1, 0, 0, 2048);
    probe(1, 255, 126, 4095);
    rejects<std::out_of_range>([&] { v.at(2, 0, 0); });
    rejects<std::out_of_range>([&] { v.at(0, 256, 0); });
    rejects<std::out_of_range>([&] { v.at(0, 0, 128); });
    v.experts = UINT64_MAX;
    check(!v.valid_layout());
    v.experts = 1;
    v.codes = v.codes.first(16384);
    v.scales = v.scales.first(2048);
    check(!v.valid_layout());
    v.secondary = v.secondary.first(1);
    check(v.valid_layout());
    v.codes = std::span(codes).subspan(1, 16384);
    check(!v.valid_layout());
    v.scales = v.scales.first(2047);
    rejects<std::invalid_argument>([&] { v.at(0, 0, 0); });
}
} // namespace

int main() {
    geometry();
    std::cout << "PASS geometry and VRAM/RAM budgets\n";
    shards();
    std::cout << "PASS safetensors index and partial shards\n";
    decode();
    std::cout << "PASS high-even NVFP4 decode and tiled scales\n";
}
