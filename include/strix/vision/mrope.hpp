#pragma once
// Multi-axis rotary positions (M-RoPE) of a language-model prompt that carries image spans. Shared by every family
// whose language model rotates with (t, h, w) positions; a family states only its frequency sections and whether
// they are interleaved. Names no family.
//
// Prompt positions: a text token takes the next position on all three axes. An image span that starts at position
// `base` gives its row i the position base + SpanLayout::lm_pos[i] per axis; the next text token then takes
// base + max(lm_pos) + 1 (the largest coordinate over the span and the three axes). A prompt without spans gets the
// plain 1D positions 0, 1, 2, ... on every axis, so a text-only run is unchanged. After the prompt, generated token k
// (0-based) sits at tokens + k + delta on every axis, delta = next - tokens (zero or negative).
//
// Frequencies: rotary frequency j (0 <= j < t + h + w sections) reads the position of axis mrope_axis(j).
// Interleaved: j % 3 == 1 and j < 3 * h is the h axis, j % 3 == 2 and j < 3 * w is the w axis, every other j is t.
// Chunked: the first t frequencies are t, the next h are h, the last w are w. The angle is FP32 position x FP32
// inverse frequency, one rounding, as the source framework's outer product forms it.
#include "strix/vision/adapter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::vision {

struct MropeSections {
    std::array<unsigned, 3> sections{};  // frequencies per axis (t, h, w)
    bool interleaved = false;
    unsigned frequencies() const { return sections[0] + sections[1] + sections[2]; }
};

inline unsigned mrope_axis(const MropeSections& s, unsigned j) {
    if (j >= s.frequencies()) throw std::invalid_argument("mrope: frequency index outside the sections");
    if (s.interleaved) {
        if (j % 3U == 1U && j < 3U * s.sections[1]) return 1U;
        if (j % 3U == 2U && j < 3U * s.sections[2]) return 2U;
        return 0U;
    }
    if (j < s.sections[0]) return 0U;
    return j < s.sections[0] + s.sections[1] ? 1U : 2U;
}

// One image span of a prompt: the token index of its first row and its layout (rows in prompt order).
struct MropeSpan {
    std::size_t first = 0;
    const SpanLayout* layout = nullptr;
};

struct MropePositions {
    std::vector<std::array<std::int64_t, 3>> pos;  // [tokens] (t, h, w)
    std::int64_t next = 0;                         // position of the first generated token on every axis
    std::int64_t delta = 0;                        // next - tokens
};

// Spans in prompt order, not overlapping, inside the prompt. Throws std::invalid_argument.
inline MropePositions mrope_positions(std::size_t tokens, std::span<const MropeSpan> spans) {
    MropePositions out;
    out.pos.resize(tokens);
    std::size_t i = 0;
    std::int64_t next = 0;
    for (const MropeSpan& span : spans) {
        if (span.layout == nullptr) throw std::invalid_argument("mrope: span without layout");
        const SpanLayout& l = *span.layout;
        if (l.lm_pos.size() != l.role.size() || l.lm_pos.empty()) throw std::invalid_argument("mrope: span layout rows");
        if (span.first < i || span.first > tokens || l.lm_pos.size() > tokens - span.first)
            throw std::invalid_argument("mrope: spans overlap, are out of order or leave the prompt");
        for (; i < span.first; ++i, ++next) out.pos[i] = {next, next, next};
        const std::int64_t base = next;
        std::int64_t top = 0;
        for (const auto& p : l.lm_pos) {
            out.pos[i++] = {base + p[0], base + p[1], base + p[2]};
            for (const auto v : p) top = std::max<std::int64_t>(top, v);
        }
        next = base + top + 1;
    }
    for (; i < tokens; ++i, ++next) out.pos[i] = {next, next, next};
    out.next = next;
    out.delta = next - static_cast<std::int64_t>(tokens);
    return out;
}

// Rotary angles of one position: angles[j] = float(pos[mrope_axis(j)]) * inv_freq[j], j < sections.frequencies().
inline void mrope_angles(const std::array<std::int64_t, 3>& pos, std::span<const float> inv_freq, const MropeSections& s,
                         float* angles) {
    if (inv_freq.size() != s.frequencies()) throw std::invalid_argument("mrope: inverse frequencies differ from the sections");
    for (unsigned j = 0; j < s.frequencies(); ++j) angles[j] = static_cast<float>(pos[mrope_axis(s, j)]) * inv_freq[j];
}


// The same prompt positions shifted on every axis by -delta, so that every token after the prompt (and the last text
// run of it) rotates at its KV index: a decoder then keeps its native 1D angles after the prompt. Rotary attention
// depends only on per-axis position differences, so a uniform shift of all rows leaves every score's rotation
// unchanged (up to the FP32 rounding of the angles). Only rows of the prompt need a table.
inline std::vector<std::array<std::int64_t, 3>> mrope_kv_aligned(const MropePositions& m) {
    std::vector<std::array<std::int64_t, 3>> out(m.pos.size());
    for (std::size_t i = 0; i < m.pos.size(); ++i)
        for (unsigned a = 0; a < 3U; ++a) out[i][a] = m.pos[i][a] - m.delta;
    return out;
}

// Axis of every frequency, as a table a device kernel takes by value.
template <unsigned N>
std::array<std::uint8_t, N> mrope_axis_table(const MropeSections& s) {
    if (s.frequencies() != N) throw std::invalid_argument("mrope: sections differ from the rotary frequencies");
    std::array<std::uint8_t, N> out{};
    for (unsigned j = 0; j < N; ++j) out[j] = static_cast<std::uint8_t>(mrope_axis(s, j));
    return out;
}


// A backend that already holds the native coefficient table cs[position][pairs][2] (cosine, sine) composes the rows of
// an image prompt by gathering: out[p][j] = native[positions[p][axis[j]]][j]. A row whose three axes are equal is the
// native row bit for bit. positions are KV-aligned (mrope_kv_aligned); every position must be inside the native table.
template <unsigned Pairs>
void mrope_gather_rows(std::span<const float> native, std::span<const std::array<std::int64_t, 3>> positions,
                       const std::array<std::uint8_t, Pairs>& axis, std::span<float> out) {
    const std::size_t stride = std::size_t{Pairs} * 2U;
    if (native.size() % stride != 0 || out.size() != positions.size() * stride)
        throw std::invalid_argument("mrope: table extents");
    const std::size_t extent = native.size() / stride;
    for (std::size_t p = 0; p < positions.size(); ++p)
        for (unsigned j = 0; j < Pairs; ++j) {
            const std::int64_t q = positions[p][axis[j]];
            if (q < 0 || static_cast<std::uint64_t>(q) >= extent) throw std::out_of_range("mrope: position outside the native table");
            out[p * stride + 2U * j] = native[static_cast<std::size_t>(q) * stride + 2U * j];
            out[p * stride + 2U * j + 1U] = native[static_cast<std::size_t>(q) * stride + 2U * j + 1U];
        }
}

// Split-table form of mrope_gather_rows for backends that hold separate native cos[position][Pairs] and
// sin[position][Pairs] tables (e.g. strix::ops::rope::build_native_table):
//   cos_out[p][j] = native_cos[positions[p][axis[j]]][j], sin_out[p][j] = native_sin[positions[p][axis[j]]][j].
// A row whose three axes are equal is the native row bit for bit.
template <unsigned Pairs>
void mrope_gather_split_rows(std::span<const float> native_cos, std::span<const float> native_sin,
                             std::span<const std::array<std::int64_t, 3>> positions,
                             const std::array<std::uint8_t, Pairs>& axis, std::span<float> cos_out,
                             std::span<float> sin_out) {
    const std::size_t stride = std::size_t{Pairs};
    if (native_cos.size() != native_sin.size() || native_cos.size() % stride != 0 ||
        cos_out.size() != positions.size() * stride || sin_out.size() != positions.size() * stride)
        throw std::invalid_argument("mrope: split table extents");
    const std::size_t extent = native_cos.size() / stride;
    for (std::size_t p = 0; p < positions.size(); ++p)
        for (unsigned j = 0; j < Pairs; ++j) {
            const unsigned a = axis[j];
            if (a >= 3U) throw std::invalid_argument("mrope: axis out of range");
            const std::int64_t q = positions[p][a];
            if (q < 0 || static_cast<std::uint64_t>(q) >= extent)
                throw std::out_of_range("mrope: position outside the native table");
            cos_out[p * stride + j] = native_cos[static_cast<std::size_t>(q) * stride + j];
            sin_out[p * stride + j] = native_sin[static_cast<std::size_t>(q) * stride + j];
        }
}

}  // namespace strix::vision
