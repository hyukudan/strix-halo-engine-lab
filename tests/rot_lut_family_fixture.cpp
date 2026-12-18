#include "rot_lut_family_fixture.hpp"

#include "strix/weight/rot_lut_pack_build.hpp"

#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::test::rot_lut_family {
namespace {

FixtureMatrix make_matrix(std::string name, std::string role, std::size_t rows, std::size_t columns, std::uint32_t seed) {
    FixtureMatrix m;
    m.name = std::move(name);
    m.role = std::move(role);
    m.rows = rows;
    m.columns = columns;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    m.bf16.resize(rows * columns * 2U);
    for (std::size_t i = 0; i < rows * columns; ++i) {
        const float v = dist(rng) * (1.0F + static_cast<float>(i % 7U));
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        const auto top = static_cast<std::uint16_t>(bits >> 16U);
        m.bf16[2U * i] = static_cast<std::uint8_t>(top & 0xffU);
        m.bf16[2U * i + 1U] = static_cast<std::uint8_t>(top >> 8U);
    }
    return m;
}

}  // namespace

Fixture write_fixture_pack(const std::string& path) {
    namespace rl = weight::rot_lut;
    Fixture fixture;
    const std::string_view seed = "family-device";
    fixture.checkpoint = weight::digest_bytes(std::as_bytes(std::span(seed.data(), seed.size())));
    fixture.matrices.push_back(make_matrix("head.weight", "head", 32U, 256U, 41U));
    fixture.matrices.push_back(make_matrix("layer.0.up.weight", "dense", 16U, 512U, 42U));
    fixture.matrices.push_back(make_matrix("layer.0.bank.weight#0", "moe", 16U, 256U, 43U));
    fixture.matrices.push_back(make_matrix("layer.0.bank.weight#1", "moe", 16U, 256U, 44U));
    std::vector<std::string_view> names;
    for (const auto& matrix : fixture.matrices) names.push_back(matrix.name);
    weight::LowbitPackWriter writer(fixture.checkpoint, path, names, weight::PackVersion::checked);
    for (const auto& matrix : fixture.matrices) {
        std::vector<float> values;
        weight::Digest256 digest{};
        if (const auto status = matrix.source().decode(values, &digest); !status) throw std::runtime_error(status.detail);
        rl::build::Recipe recipe;
        recipe.bits = 6U;
        recipe.threads = 2U;
        auto coded = rl::build::code_matrix(values, matrix.rows, matrix.columns, {}, recipe);
        rl::build::add_matrix(writer, matrix.name, matrix.role, digest, {}, std::move(coded));
    }
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    return fixture;
}

weight::Digest256 write_single_pack(const std::string& path, const std::string& tensor, const std::string& role, unsigned bits,
                                    std::size_t rows, std::size_t columns) {
    namespace rl = weight::rot_lut;
    const std::string_view seed = "single-matrix";
    const weight::Digest256 checkpoint = weight::digest_bytes(std::as_bytes(std::span(seed.data(), seed.size())));
    const FixtureMatrix matrix = make_matrix(tensor, role, rows, columns, 51U);
    const std::vector<std::string_view> names{matrix.name};
    weight::LowbitPackWriter writer(checkpoint, path, names, weight::PackVersion::checked);
    std::vector<float> values;
    weight::Digest256 digest{};
    if (const auto status = matrix.source().decode(values, &digest); !status) throw std::runtime_error(status.detail);
    rl::build::Recipe recipe;
    recipe.bits = bits;
    recipe.threads = 2U;
    rl::build::add_matrix(writer, matrix.name, matrix.role, digest, {}, rl::build::code_matrix(values, matrix.rows, matrix.columns, {}, recipe));
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    return checkpoint;
}

}  // namespace strix::test::rot_lut_family
