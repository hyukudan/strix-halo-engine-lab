#pragma once

// CPU reference for tools/train_draft_dflash.py. Link src/core/sha256.cpp.
#include "strix/models/nemochonk/nano_draft_v2_loader.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <bit>
#include <limits>
#include <numeric>
#include <vector>

namespace strix::models::nemochonk::nano_dflash {
using nano_draft_v2::header_bytes;
using nano_draft_v2::Format;
using nano_draft_v2::Tensor;

struct Header {
    // Identical tensor layouts. Only the sealed architecture ID selects alignment.
    static constexpr std::string_view live_arch_id = "DFlashBlockDrafterLA";
    bool live_align = false;
    static constexpr std::string_view arch_id = "DFlashBlockDrafter";
    static constexpr unsigned heads = 8;
    Format format;
    std::uint32_t block_size, teacher_dim, hidden, n_layers, vocab, rank;
    std::uint64_t file_bytes;
    std::string sha256, header_sha256;
    std::map<std::string, Tensor> tensors;
};

namespace detail {
using nano_draft_v2::detail::require;
using nano_draft_v2::detail::Cursor;

// Reconstruct state_dict order independently of the sorted manifest.
inline void layout(Header& h, Cursor& table) {
    nano_draft_v2::Header wire{};
    wire.format = h.format;
    std::uint64_t next = header_bytes;
    auto add = [&](std::string name, std::uint64_t rows, std::uint64_t cols = 0) {
        const auto stride = !cols ? 4 : h.format == Format::fp16 ? cols * 2 : (cols + 31) / 32 * 17;
        require(rows <= (h.file_bytes - next) / stride, "DFlash tensor exceeds file");
        const auto bytes = rows * stride;
        wire.tensors.emplace(name, Tensor{rows, cols, next, bytes, 0, 0});
        next += bytes;
        const auto pad = (256 - next % 256) % 256;
        require(pad <= h.file_bytes - next, "short DFlash padding");
        next += pad;
    };
    const std::uint64_t d = h.hidden;
    add("slots", h.block_size, d);
    add("fuse.0.weight", 3ull * h.teacher_dim);
    add("fuse.1.weight", d, 3ull * h.teacher_dim);
    add("fuse.2.weight", d);
    add("embedding.weight", h.vocab, h.rank ? h.rank : d);
    if (h.rank) add("up.weight", d, h.rank);
    add("anchor_norm.weight", d);
    // Each layer needs at least six tensor entries even before counting keys.
    require(h.n_layers <= table.rest.size() / 6, "too many DFlash layers");
    for (unsigned i = 0; i < h.n_layers; ++i) {
        auto p = "layers." + std::to_string(i) + ".";
        add(p + "norm.weight", d);
        add(p + "attn.in_proj_weight", 3 * d, d);
        add(p + "attn.out_proj.weight", d, d);
        add(p + "ff.0.weight", d);
        add(p + "ff.1.weight", 4 * d, d);
        add(p + "ff.3.weight", d, 4 * d);
    }
    add("norm.weight", d);
    require(next == h.file_bytes, "invalid DFlash payload size");
    nano_draft_v2::detail::table(table, wire);
    require(table.rest.empty(), "unexpected DFlash tensor");
    h.tensors = std::move(wire.tensors);
}
} // namespace detail

inline Header parse_header(std::span<const char> bytes, std::uint64_t file_bytes) {
    using detail::require;
    require(bytes.size() >= header_bytes && file_bytes >= header_bytes, "short DFlash header");
    std::string_view raw(bytes.data(), header_bytes);
    require(raw.starts_with(std::string_view("NANODRFT\x02\0\0\0", 12)), "invalid DFlash prefix");
    std::uint32_t length = 0;
    for (unsigned i = 0; i < 4; ++i)
        length |= std::uint32_t(static_cast<unsigned char>(raw[12 + i])) << (8 * i);
    require(length <= header_bytes - 16 && raw.find_first_not_of('\0', 16 + length) == raw.npos,
            "invalid DFlash manifest length or padding");
    detail::Cursor c{raw.substr(16, length)};
    Header h{};
    h.file_bytes = file_bytes;
    c.expect(R"({"alignment":256,"arch_id":")");
    h.live_align = c.take(Header::live_arch_id);
    if (!h.live_align) c.expect(Header::arch_id);
    c.expect(R"(","block_size":)");
    h.block_size = c.dimension();
    require(h.block_size == 4 || h.block_size == 8, "invalid DFlash block size");
    c.expect(R"(,"byte_order":"little","file_bytes":)");
    c.expect(std::to_string(file_bytes));
    c.expect(R"(,"format":")");
    if (c.take("fp16")) h.format = Format::fp16;
    else { c.expect("mxfp4"); h.format = Format::mxfp4; }
    c.expect(R"(","header_sha256":")");
    const auto pos = static_cast<std::size_t>(c.rest.data() - raw.data());
    h.header_sha256 = c.digest();
    std::string copy(raw);
    copy.replace(pos, 64, 64, '0');
    require(core::sha256_hex(copy.data(), copy.size()) == h.header_sha256, "DFlash header SHA-256 mismatch");
    c.expect(R"(,"heads":8,"layers":)");
    h.n_layers = c.dimension();
    c.expect(R"(,"magic":"NANODRFT","order":"C","output_weight":"embedding.weight","sha256":")");
    h.sha256 = c.digest();
    c.expect(R"(,"taps":[2,20,39],"teacher_dim":)");
    h.teacher_dim = c.dimension();
    c.expect(R"(,"tensors":{)");
    const auto tail = c.rest.rfind(R"(},"version":2,"vocab":)");
    require(tail != c.rest.npos, "missing DFlash trailer");
    detail::Cursor trailer{c.rest.substr(tail)};
    trailer.expect(R"(},"version":2,"vocab":)");
    h.vocab = trailer.dimension();
    trailer.expect(R"(,"vocab_rank":)");
    h.rank = trailer.take("0") ? 0 : trailer.dimension();
    trailer.expect(R"(,"width":)");
    h.hidden = trailer.dimension();
    trailer.expect("}");
    require(trailer.rest.empty() && h.hidden % Header::heads == 0, "invalid DFlash width or trailer");
    c.rest = c.rest.substr(0, tail);
    detail::layout(h, c);
    return h;
}

namespace detail {
using Vec = std::vector<float>;
using Row = std::span<const float>;

inline Vec decode(std::span<const char> file, const Tensor& t, Format fmt) {
    const auto* p = reinterpret_cast<const unsigned char*>(file.data() + t.offset);
    Vec out(t.rows * (t.columns ? t.columns : 1));
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (!t.columns) {
            const auto* b = p + 4 * i;
            out[i] = std::bit_cast<float>(std::uint32_t(b[0]) | (std::uint32_t(b[1]) << 8) |
                                          (std::uint32_t(b[2]) << 16) | (std::uint32_t(b[3]) << 24));
        } else if (fmt == Format::fp16) {
            out[i] = weight::ieee_half::decode(static_cast<std::uint16_t>(p[2*i] | (p[2*i+1] << 8)));
        } else {
            const auto col = i % t.columns;
            const auto* group = p + 17 * ((i / t.columns) * ((t.columns + 31) / 32) + col / 32);
            const auto code = static_cast<std::uint8_t>(group[1 + col % 16] >> (col % 32 < 16 ? 0 : 4));
            out[i] = weight::scalar_float::e8m0(group[0]) * weight::scalar_float::e2m1(code);
        }
        require(std::isfinite(out[i]), "nonfinite DFlash weight");
    }
    return out;
}

inline float dot(Row a, Row b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

inline Vec linear(Row x, Row w) {
    Vec y(w.size() / x.size());
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = dot(x, w.subspan(i * x.size(), x.size()));
    return y;
}

inline Vec norm(Row x, Row w) {
    const float inv = 1.f / std::sqrt(dot(x, x) / static_cast<float>(x.size()) +
                                     std::numeric_limits<float>::epsilon());
    Vec y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    return y;
}

inline void residual(Vec& x, Row delta) {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += delta[i];
}

inline Vec attention(Row query, const std::vector<Vec>& keys, const std::vector<Vec>& values) {
    const auto width = query.size() / Header::heads;
    Vec result(query.size()), scores(keys.size());
    for (std::size_t start = 0; start < query.size(); start += width) {
        const auto q = query.subspan(start, width);
        for (std::size_t j = 0; j < keys.size(); ++j)
            scores[j] = dot(q, Row(keys[j]).subspan(start, width)) / std::sqrt(static_cast<float>(width));
        const float peak = *std::max_element(scores.begin(), scores.end());
        float sum = 0;
        for (auto& s : scores) {
            s = std::exp(s - peak);
            sum += s;
        }
        for (std::size_t j = 0; j < keys.size(); ++j)
            for (std::size_t k = start; k < start + width; ++k)
                result[k] += scores[j] / sum * values[j][k];
    }
    return result;
}
} // namespace detail

// Own decoded FP32 weights so the input file may be released after load().
class Model {
    Header h;
    std::map<std::string, detail::Vec> weights;
    detail::Row w(const std::string& name) const { return weights.at(name); }
    Model() = default;
    friend Model load(std::span<const char>);
public:
    const Header& header() const { return h; }

    // One aligned anchor, flattened taps [2,20,39] -> row-major [block_size,vocab].
    std::vector<float> forward(std::span<const float> taps, std::uint32_t anchor) const {
        using namespace detail;
        require(taps.size() == 3ull * h.teacher_dim && anchor < h.vocab, "invalid DFlash inputs");
        const std::size_t d = h.hidden, r = h.rank ? h.rank : d;
        const auto target = norm(linear(norm(taps, w("fuse.0.weight")), w("fuse.1.weight")), w("fuse.2.weight"));
        const auto embedding = w("embedding.weight");
        const auto token = embedding.subspan(anchor * r, r);
        const auto context = norm(h.rank ? linear(token, w("up.weight")) : Vec(token.begin(), token.end()),
                                  w("anchor_norm.weight"));
        std::vector<Vec> slots;
        for (unsigned i = 0; i < h.block_size; ++i) {
            auto row = w("slots").subspan(i * d, d);
            slots.emplace_back(row.begin(), row.end());
        }
        for (unsigned l = 0; l < h.n_layers; ++l) {
            const auto p = "layers." + std::to_string(l) + ".";
            const auto proj = w(p + "attn.in_proj_weight");
            std::vector<Vec> keys, values, queries;
            auto append = [&](Row x) {
                keys.push_back(linear(x, proj.subspan(d*d, d*d)));
                values.push_back(linear(x, proj.subspan(2*d*d)));
            };
            append(target);
            append(context);
            // Snapshot every slot before applying any bidirectional updates.
            for (const auto& slot : slots) {
                auto q = norm(slot, w(p + "norm.weight"));
                queries.push_back(linear(q, proj.first(d*d)));
                append(q);
            }
            for (std::size_t i = 0; i < slots.size(); ++i) {
                auto& x = slots[i];
                residual(x, linear(attention(queries[i], keys, values), w(p + "attn.out_proj.weight")));
                auto ff = linear(norm(x, w(p + "ff.0.weight")), w(p + "ff.1.weight"));
                for (auto& v : ff) v /= 1.f + std::exp(-v);
                residual(x, linear(ff, w(p + "ff.3.weight")));
            }
        }
        Vec logits;
        for (const auto& slot : slots) {
            auto x = norm(slot, w("norm.weight"));
            if (h.rank) {
                const auto up = w("up.weight");
                Vec reduced(r);
                for (std::size_t i = 0; i < d; ++i)
                    for (std::size_t j = 0; j < r; ++j) reduced[j] += x[i] * up[i*r+j];
                x = std::move(reduced);
            }
            auto row = linear(x, embedding);
            logits.insert(logits.end(), row.begin(), row.end());
        }
        return logits;
    }
};

inline Model load(std::span<const char> file) {
    Model model;
    auto& h = model.h;
    h = parse_header(file, file.size());
    detail::require(core::sha256_hex(file.data() + header_bytes, file.size() - header_bytes) == h.sha256,
                    "DFlash payload SHA-256 mismatch");
    for (const auto& [name, t] : h.tensors)
        model.weights.emplace(name, detail::decode(file, t, h.format));
    return model;
}
} // namespace strix::models::nemochonk::nano_dflash
