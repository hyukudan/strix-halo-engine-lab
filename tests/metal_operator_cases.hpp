#pragma once

#include "gemma4/contracts/g4_identity.hpp"
#include "strix/core/dense_reference.hpp"
#include "strix/metal/batch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The same cases exercise the portable evaluator and the real Mac driver.
namespace metal_test {

namespace m = strix::metal;
namespace s = strix::session;
namespace oracle = strix::gemma4;
using Words = std::vector<float>;

inline void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class E, class F>
void expect(F call, std::string_view text) {
    try {
        call();
    } catch (const E& e) {
        if (std::string_view(e.what()).find(text) == std::string_view::npos) throw;
        return;
    }
    throw std::runtime_error("missing rejection: " + std::string(text));
}
inline void equal_words(std::span<const float> a, std::span<const float> b, const char* what) {
    check(a.size() == b.size(), "word count");
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]))
            throw std::runtime_error(std::string(what) + " at word " + std::to_string(i));
}

inline Words serial(std::span<const float> x, std::span<const float> w, std::uint32_t width, float eps) {
    Words y(x.size());
    for (std::size_t r = 0; r < x.size(); r += width) {
        float sum = 0.0F;
        for (std::size_t i = 0; i < width; ++i) sum += x[r + i] * x[r + i];
        const float mean = sum / static_cast<float>(width) + eps;
        const float inv = std::isfinite(mean) ? 1.0F / std::sqrt(mean) : std::bit_cast<float>(0x7fc00000U);
        for (std::size_t i = 0; i < width; ++i) y[r + i] = (x[r + i] * inv) * (w.empty() ? 1.0F : w[i]);
    }
    return y;
}

inline Words wave(std::span<const float> x, std::span<const float> w, std::uint32_t width, float eps) {
    Words y(x.size());
    for (std::size_t r = 0; r < x.size(); r += width)
        oracle::rms_norm(x.data() + r, w.empty() ? nullptr : w.data(), y.data() + r, width, eps);
    return y;
}

// Borrows can overlap on the host. Both input and scale have to be staged
// before publishing even the first word of the output.
inline void check_overlapping_spans(strix::core::DenseReference& reference) {
    std::array<float, 7> data{1.0F, -2.0F, 3.0F, -4.0F, 5.0F, 6.0F, -99.0F};
    auto storage = std::span(data);
    auto x = storage.first(6), scale = storage.subspan(2, 3), result = storage.last(6);
    const auto expected = serial(x, scale, 3, 0.125F);
    reference.rms_norm(x, scale, result, 3, 0.125F);
    check(data.front() == 1.0F, "partial alias clobbered the input prefix");
    equal_words(result, expected, "borrowed input, scale and output overlap");
}

struct Plane {
    s::Backend& backend;
    s::Queue& queue;
    std::size_t words;
    s::Buffer buffer;
    s::BufferSlice data;
    static constexpr std::size_t pad = 16;
    static constexpr float guard = -12345.25F;

    Plane(s::Backend& device, s::Queue& q, std::size_t n)
        : backend(device), queue(q), words(n), buffer(device.allocate((n + 2 * pad) * sizeof(float))),
          data(buffer, pad * sizeof(float), n * sizeof(float)) {
        const Words fill(n + 2 * pad, guard);
        const auto bytes = std::as_bytes(std::span(fill));
        backend.upload(queue, {buffer, 0, bytes.size()}, bytes);
    }
    void write(std::span<const float> x) { backend.upload(queue, data, std::as_bytes(x)); }
    Words read() {
        Words result(words + 2 * pad);
        const auto bytes = std::as_writable_bytes(std::span(result));
        backend.download(queue, {buffer, 0, bytes.size()}, bytes);
        for (std::size_t i = 0; i < pad; ++i)
            check(result[i] == guard && result[pad + words + i] == guard, "stray Metal store");
        return {result.begin() + pad, result.end() - pad};
    }
};

inline void check_numerics(s::Backend& backend) {
    constexpr float eps = std::bit_cast<float>(0x358637bdU);
    auto q = backend.create_queue();
    {
        // Same mean of six. Only the rounding of the inverse differs.
        Plane x(backend, q, 1), base(backend, q, 1), tree(backend, q, 1);
        x.write(std::array{1.0F});
        const std::array<m::Command, 2> commands{
            m::RmsNorm{x.data, {}, base.data, 1, 5.0F, m::RmsMode::scalar},
            m::RmsNorm{x.data, {}, tree.data, 1, 5.0F, m::RmsMode::wave32}};
        m::Batch batch(backend, q, commands);
        backend.execute(batch);
        check(std::bit_cast<std::uint32_t>(base.read()[0]) == 0x3ed105ebU, "rounded sqrt then division");
        check(std::bit_cast<std::uint32_t>(tree.read()[0]) == 0x3ed105ecU, "correctly rounded rsqrt");
    }
    for (const auto width : {1U, 3U, 4U, 7U, 31U, 32U, 33U, 127U, 128U, 129U, 256U, 512U, 2560U, 4093U}) {
        for (const auto rows : {1U, 2U, 8U, 31U, 32U, 33U, 257U}) {
            if (rows == 257 && width != 129) continue;
            Words x(width * rows), scale(width);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(int(i % 23) - 11) * 0.125F;
            for (std::size_t i = 0; i < width; ++i) scale[i] = static_cast<float>(int(i % 7) - 3) * 0.25F;
            x.back() = -0.0F;
            if (rows == 1 && (width == 32 || width == 2560)) {
                std::fill(x.begin(), x.end(), 1.0F);
                x.front() = 4096.0F;
            }
            Plane input(backend, q, x.size()), weights(backend, q, width), control(backend, q, x.size()),
                packed(backend, q, x.size()), columns(backend, q, x.size()), tree(backend, q, x.size());
            input.write(x);
            weights.write(scale);
            for (bool scaled : {false, true}) {
                const auto w = scaled ? std::optional(weights.data) : std::nullopt;
                const auto values = scaled ? std::span<const float>(scale) : std::span<const float>{};
                auto op = [&](const Plane& dst, m::RmsMode mode) {
                    return m::RmsNorm{input.data, w, dst.data, width, eps, mode};
                };
                const std::array<m::Command, 4> commands{op(control, m::RmsMode::scalar),
                    op(packed, m::RmsMode::packed_rows), op(columns, m::RmsMode::ordered_columns),
                    op(tree, m::RmsMode::wave32)};
                m::Batch batch(backend, q, commands);
                backend.execute(batch);
                const auto base = control.read(), reduced = tree.read();
                equal_words(base, serial(x, values, width, eps), "standalone control");
                equal_words(base, packed.read(), "packed rows");
                equal_words(base, columns.read(), "ordered columns");
                equal_words(reduced, wave(x, values, width, eps), "wave32");
                if (!scaled && rows == 1 && width == 32) {
                    check(std::bit_cast<std::uint32_t>(base[0]) == 0x40b504f3U, "serial witness");
                    check(std::bit_cast<std::uint32_t>(reduced[0]) == 0x40b504e9U, "wave32 witness");
                }
                if (!scaled && rows == 1 && width == 2560) {
                    check(std::bit_cast<std::uint32_t>(base[0]) == 0x424a62c2U, "wide serial witness");
                    check(std::bit_cast<std::uint32_t>(reduced[0]) == 0x424a5eeeU, "wide wave32 witness");
                }
            }
            equal_words(input.read(), x, "input changed");
            equal_words(weights.read(), scale, "scale changed");
        }
    }
}

inline float coefficient(m::MatrixFormat format, const std::uint8_t* row, std::uint32_t i) {
    using namespace strix::weight::ggml_exact;
    switch (format) {
    case m::MatrixFormat::q8_0: return q8_0_value(row + i / 32U * 34U, i % 32U);
    case m::MatrixFormat::q4_k: return q4_k_value(row + i / 256U * 144U, i % 256U);
    case m::MatrixFormat::q6_k: return q6_k_value(row + i / 256U * 210U, i % 256U);
    case m::MatrixFormat::f32: {
        float value;
        std::memcpy(&value, row + i * sizeof(float), sizeof(value));
        return value;
    }
    }
    throw std::invalid_argument("format");
}

inline void check_chain(s::Backend& backend) {
    auto q = backend.create_queue();
    struct Shape { m::MatrixFormat format; std::uint32_t width, blocks, bytes; };
    for (auto [format, width, blocks, bytes] : {Shape{m::MatrixFormat::f32, 529, 529, 4},
            Shape{m::MatrixFormat::q8_0, 544, 17, 34}, Shape{m::MatrixFormat::q4_k, 768, 3, 144},
            Shape{m::MatrixFormat::q6_k, 768, 3, 210}}) {
        constexpr std::uint32_t outputs = 7;
        const std::size_t pitch = bytes * blocks + 3;
        std::vector<std::uint8_t> data(pitch * outputs - 3);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i * 73 + 19);
        for (std::uint32_t o = 0; o < outputs; ++o) {
            for (std::uint32_t k = 0; k < blocks; ++k) {
                auto* b = data.data() + pitch * o + k * bytes;
                if (format == m::MatrixFormat::f32) {
                    const float value = static_cast<float>(int((k + 7 * o) % 29) - 14) / 17.0F;
                    std::memcpy(b, &value, sizeof(value));
                } else {
                    if (format == m::MatrixFormat::q6_k) b += 208;
                    b[0] = 1;
                    b[1] = k ? 0x32 : 0;  // include a subnormal binary16 scale
                    if (format == m::MatrixFormat::q4_k) { b[2] = 0; b[3] = 0x2c; }
                    if (format == m::MatrixFormat::q8_0) b[2] = 128;
                }
            }
        }
        auto storage = backend.allocate(data.size() + 64);
        const m::Matrix matrix{{storage, 64, data.size()}, format, outputs, width, pitch};
        const auto image = std::as_bytes(std::span(data));
        matrix.upload(backend, q, image);
        expect<std::invalid_argument>([&] { matrix.upload(backend, q, image.first(image.size() - 1)); }, "upload");
        auto corrupt = data;
        const auto last = data.size() - bytes;
        const auto field = last + (format == m::MatrixFormat::q6_k ? 208U :
                                   format == m::MatrixFormat::q4_k || format == m::MatrixFormat::f32 ? 2U : 0U);
        corrupt[field] = 0xff;
        corrupt[field + 1] = 0x7f;
        expect<std::invalid_argument>([&] { matrix.upload(backend, q, std::as_bytes(std::span(corrupt))); },
                                      "nonfinite");
        backend.download(q, matrix.data, std::as_writable_bytes(std::span(corrupt)));
        check(corrupt == data, "rejected matrix upload changed resident bytes");
        auto w = [&](std::uint32_t o, std::uint32_t col) { return coefficient(format, data.data() + o * pitch, col); };

        for (const auto rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 11U, 15U, 16U, 17U}) {
            Words input(width * rows), expected(outputs * rows), decoded(width);
            for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(int(i % 17) - 8) / 11.0F;
            for (std::uint32_t i = 0; i < width; ++i) decoded[i] = w(outputs - 1, i);
            for (std::uint32_t r = 0; r < rows; ++r)
                for (std::uint32_t o = 0; o < outputs; ++o)
                    expected[r * outputs + o] = oracle::chunk16_dot(
                        [&](std::uint32_t i) { return w(o, i); }, input.data() + r * width, width);
            Plane x(backend, q, input.size()), gathered(backend, q, width), projected(backend, q, expected.size()),
                normalized(backend, q, expected.size());
            x.write(input);
            constexpr float eps = 0.000001F;
            const std::array<m::Command, 3> commands{
                m::Gather{matrix, outputs - 1, gathered.data}, m::Linear{matrix, x.data, projected.data},
                m::RmsNorm{projected.data, {}, normalized.data, outputs, eps, m::RmsMode::wave32}};
            m::Batch plan(backend, q, commands);
            backend.execute(plan);
            equal_words(gathered.read(), decoded, "packed decoder");
            equal_words(projected.read(), expected, "chunk16 linear");
            equal_words(normalized.read(), wave(expected, {}, outputs, eps), "resident projection to norm");
        }
        backend.download(q, matrix.data, std::as_writable_bytes(std::span(corrupt)));
        check(corrupt == data, "matrix changed during repeated dispatch");
    }

    constexpr std::array angles{0.25F, 0.5F, -0.75F, -0.125F};
    constexpr std::array cs{angles[0], angles[2]}, sn{angles[1], angles[3]};
    Words heads(3 * 10);
    for (std::size_t i = 0; i < heads.size(); ++i) heads[i] = static_cast<float>(i + 1);
    Plane in(backend, q, heads.size()), table(backend, q, angles.size()), out(backend, q, heads.size());
    in.write(heads);
    table.write(angles);
    const m::Command rope = m::Rope{in.data, table.data, out.data, 10};
    m::Batch batch(backend, q, {&rope, 1});
    backend.execute(batch);
    for (std::size_t i = 0; i < heads.size(); i += 10)
        oracle::apply_rope(heads.data() + i, 10, static_cast<std::uint32_t>(cs.size()), cs.data(), sn.data());
    equal_words(out.read(), heads, "rotary pairs and inactive tail");
}

} // namespace metal_test
