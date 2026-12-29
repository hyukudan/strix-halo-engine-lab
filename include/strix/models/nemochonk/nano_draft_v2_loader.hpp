#pragma once

// CPU reader for export_nano_draft_v2.py. Link src/core/sha256.cpp.
#include "core/sha256.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::models::nemochonk::nano_draft_v2 {

inline constexpr std::size_t header_bytes = 8192;
enum class Format { fp16, fp8, mxfp4 };

struct Tensor {
    std::uint64_t rows, columns; // columns == 0 denotes an FP32 vector
    std::uint64_t offset, nbytes, scale_offset, scale_nbytes;
};

struct Header {
    static constexpr std::string_view arch_id = "Gru1536L2Factorized512";
    static constexpr unsigned width = 1536, rank = 512, layers = 2;
    Format format;
    std::uint32_t vocab, teacher_dim;
    std::uint64_t file_bytes;
    std::array<double, 3> tap_mix;
    std::map<std::string, Tensor> tensors;
    std::string sha256, header_sha256;
};

namespace detail {
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// The wire grammar is compact, sorted JSON. Match fixed keys and literals
// exactly, so duplicates, escapes, unknown keys and nested input cannot hide fields.
struct Cursor {
    std::string_view rest;

    bool take(std::string_view s) {
        if (!rest.starts_with(s)) return false;
        rest.remove_prefix(s.size());
        return true;
    }
    void expect(std::string_view s) {
        require(take(s), "invalid V2 manifest or tensor layout");
    }
    std::uint32_t dimension() {
        std::uint32_t n{};
        auto result = std::from_chars(rest.data(), rest.data() + rest.size(), n);
        require(result.ec == std::errc{} && n && rest.front() != '0', "invalid V2 dimension");
        rest.remove_prefix(static_cast<std::size_t>(result.ptr - rest.data()));
        return n;
    }
    std::string digest() {
        const auto hex = rest.substr(0, 64);
        require(hex.size() == 64 && hex.find_first_not_of("0123456789abcdef") == hex.npos,
                "invalid V2 SHA-256");
        rest.remove_prefix(64);
        expect("\"");
        return std::string(hex);
    }
    double gain() {
        const auto token = rest.substr(0, rest.find_first_of(",]"));
        double value{};
        const auto end = token.data() + token.size();
        auto result = std::from_chars(token.data(), end, value);
        require(result.ec == std::errc{} && result.ptr == end && value >= 0 && value <= 3 &&
                token.front() >= '0' && token.front() <= '9' &&
                !(token.starts_with("0") && token.size() > 1 && token[1] != '.' && token[1] != 'e') &&
                !token.ends_with('.') && token.find(".e") == token.npos && token.find('E') == token.npos,
                "invalid V2 tap gain");
        rest.remove_prefix(token.size());
        return value;
    }
};

inline void layout(Header& h) {
    // Dimensions are bounded by uint32, with at most one variable axis
    // per matrix. Even the combined aligned payload fits comfortably in uint64.
    std::uint64_t next = header_bytes;
    auto reserve = [&](std::uint64_t size) {
        const auto start = next;
        next += (size + 255) / 256 * 256;
        return start;
    };
    auto add = [&](std::string name, std::uint64_t rows, std::uint64_t cols = 0) {
        Tensor t{rows, cols, 0, rows * 4, 0, 0};
        if (cols) {
            switch (h.format) {
            case Format::fp16: t.nbytes = rows * cols * 2; break;
            case Format::fp8:
                t.scale_nbytes = rows * 4;
                t.scale_offset = reserve(t.scale_nbytes);
                t.nbytes = rows * cols;
                break;
            case Format::mxfp4: t.nbytes = rows * ((cols + 31) / 32) * 17; break;
            }
        }
        t.offset = reserve(t.nbytes);
        h.tensors.emplace(name, t);
    };
    add("tap_logits", 3);
    add("fuse.0.weight", 3ull * h.teacher_dim);
    add("fuse.1.weight", h.width, 3ull * h.teacher_dim);
    add("fuse.2.weight", h.width);
    add("embedding.weight", h.vocab, h.rank);
    for (unsigned i = 0; i < h.layers; ++i) {
        auto suffix = std::to_string(i);
        add("decoder.weight_ih_l" + suffix, 3 * h.width, i ? h.width : h.rank);
        add("decoder.weight_hh_l" + suffix, 3 * h.width, h.width);
        add("decoder.bias_ih_l" + suffix, 3 * h.width);
        add("decoder.bias_hh_l" + suffix, 3 * h.width);
    }
    add("norm.weight", h.width);
    add("project.weight", h.rank, h.width);
    require(next == h.file_bytes, "invalid V2 payload length");
}

inline void table(Cursor& c, const Header& h) {
    using std::to_string;
    bool first = true;
    for (const auto& [name, t] : h.tensors) {
        if (!first) c.expect(",");
        first = false;
        c.expect("\"" + name + "\":{");
        if (!t.columns) c.expect(R"("dtype":"float32")");
        else if (h.format == Format::fp16) c.expect(R"("dtype":"float16")");
        else if (h.format == Format::fp8) c.expect(R"("dtype":"float8_e4m3fn")");
        else c.expect(R"("block":"E8M0 then 16 E2M1 bytes, low i high i+16","block_elements":32,"dtype":"mxfp4")");
        c.expect(",\"nbytes\":" + to_string(t.nbytes) + ",\"offset\":" + to_string(t.offset));
        if (t.scale_nbytes) {
            c.expect(",\"scale_dtype\":\"float32\",\"scale_nbytes\":" + to_string(t.scale_nbytes) +
                     ",\"scale_offset\":" + to_string(t.scale_offset) + ",\"scale_rule\":\"multiply_per_row\"");
        }
        if (t.columns && h.format == Format::mxfp4) c.expect(R"(,"row_padding":"zero")");
        c.expect(",\"shape\":[" + to_string(t.rows));
        if (t.columns) c.expect("," + to_string(t.columns));
        c.expect("]}");
    }
}
} // namespace detail

// Supply the actual total file length. Header-only admission checks the header
// digest when sealed. Use load() for payload integrity before consuming weights.
inline Header parse_header(std::span<const char> bytes, std::uint64_t file_bytes) {
    using detail::require;
    require(bytes.size() >= header_bytes && file_bytes >= header_bytes, "short V2 header");
    std::string_view raw(bytes.data(), header_bytes);
    require(raw.starts_with(std::string_view("NANODRFT\x02\0\0\0", 12)), "invalid V2 prefix");
    std::uint32_t length = 0;
    for (unsigned i = 0; i < 4; ++i)
        length |= std::uint32_t(static_cast<unsigned char>(raw[12 + i])) << (8 * i);
    require(length <= header_bytes - 16 && raw.find_first_not_of('\0', 16 + length) == raw.npos,
            "invalid V2 manifest length or padding");
    detail::Cursor c{raw.substr(16, length)};
    Header h{};
    h.file_bytes = file_bytes;
    c.expect(R"({"alignment":256,"arch_id":"Gru1536L2Factorized512","byte_order":"little","file_bytes":)");
    c.expect(std::to_string(file_bytes));
    c.expect(R"(,"format":")");
    if (c.take("fp16")) h.format = Format::fp16;
    else if (c.take("fp8")) h.format = Format::fp8;
    else { c.expect("mxfp4"); h.format = Format::mxfp4; }
    c.expect(R"(","gru_gates":["reset","update","new"],)");
    if (c.take(R"("header_sha256":")")) {
        const auto pos = static_cast<std::size_t>(c.rest.data() - raw.data());
        h.header_sha256 = c.digest();
        std::string copy(raw);
        copy.replace(pos, 64, 64, '0');
        require(core::sha256_hex(copy.data(), copy.size()) == h.header_sha256, "V2 header SHA-256 mismatch");
        c.expect(",");
    }
    c.expect(R"("layers":2,"magic":"NANODRFT","order":"C","output_weight":"embedding.weight","residual":true,)");
    if (c.take(R"("sha256":")")) {
        h.sha256 = c.digest();
        c.expect(",");
    }
    require(h.sha256.empty() == h.header_sha256.empty(), "incomplete V2 seal");
    c.expect(R"("tap_mix":[)");
    for (unsigned i = 0; i < 3; ++i) {
        if (i) c.expect(",");
        h.tap_mix[i] = c.gain();
    }
    require(std::abs(h.tap_mix[0] + h.tap_mix[1] + h.tap_mix[2] - 3) < 1e-5, "invalid V2 tap mix");
    c.expect(R"(],"taps":[2,20,39],"teacher_dim":)");
    h.teacher_dim = c.dimension();
    c.expect(R"(,"tensors":{)");
    // Vocabulary follows the table in sorted JSON. Read it backwards from
    // the fixed trailer and require the table parser to meet it exactly.
    const auto tail = c.rest.rfind(R"(},"version":2,"vocab":)");
    require(tail != c.rest.npos, "missing V2 trailer");
    detail::Cursor trailer{c.rest.substr(tail)};
    trailer.expect(R"(},"version":2,"vocab":)");
    h.vocab = trailer.dimension();
    trailer.expect(R"(,"vocab_rank":512,"width":1536})");
    require(trailer.rest.empty(), "trailing V2 data");
    c.rest = c.rest.substr(0, tail);
    detail::layout(h);
    detail::table(c, h);
    require(c.rest.empty(), "unexpected V2 tensor");
    return h;
}

inline Header load(std::span<const char> file) {
    auto h = parse_header(file, file.size());
    if (!h.sha256.empty())
        detail::require(core::sha256_hex(file.data() + header_bytes, file.size() - header_bytes) == h.sha256,
                        "V2 payload SHA-256 mismatch");
    return h;
}
} // namespace strix::models::nemochonk::nano_draft_v2
