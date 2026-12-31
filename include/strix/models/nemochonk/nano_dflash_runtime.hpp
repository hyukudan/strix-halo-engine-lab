#pragma once

// Host setup decodes once. Link src/core/sha256.cpp as for nano_dflash_loader.
#include "strix/models/nemochonk/nano_dflash_loader.hpp"

#include <filesystem>
#include <fstream>

namespace strix::models::nemochonk::nano_dflash {

// All offsets are in floats from the decoded weight base. Copy the arena and
// layer table separately to a backend and rebind the two base pointers.
struct DFlashLayer {
    std::size_t norm, qkv, out, ff_norm, expand, contract;
};

struct DFlashView {
    const float* weights;
    const DFlashLayer* layers;
    std::size_t k, taps, d, rank, depth, vocab;
    std::size_t slots, fuse_norm, fuse, target_norm, embedding, up, anchor_norm, final_norm;

    bool live_align = false;

    bool needs_anchor() const noexcept { return !live_align; }
    const float* proposal_taps(const float* seed, const float* rows) const noexcept {
        return live_align ? seed : rows;
    }

    std::size_t scratch_floats() const noexcept {
        // target, anchor, slots, queries, K/V for two context rows + slots,
        // normalized row, attention output, FF expansion and shared temporary.
        return (12 + 4 * k) * d + std::max(taps, rank);
    }
};

class DFlashRuntime {
    Header h_;
    std::vector<float> arena_;
    std::vector<DFlashLayer> layers_;
    DFlashView layout_{};

    explicit DFlashRuntime(std::span<const char> file) : h_(parse_header(file, file.size())) {
        detail::require(core::sha256_hex(file.data() + header_bytes, file.size() - header_bytes)
                        == h_.sha256, "DFlash payload SHA-256 mismatch");
        std::uint64_t count = 0;
        for (const auto& [name, t] : h_.tensors) {
            const auto cols = t.columns ? t.columns : 1;
            detail::require(t.rows <= (arena_.max_size() - count) / cols, "DFlash weights too large");
            count += t.rows * cols;
        }
        arena_.reserve(static_cast<std::size_t>(count));
        auto bind = [&](const std::string& name) {
            const auto offset = arena_.size();
            const auto data = detail::decode(file, h_.tensors.at(name), h_.format);
            arena_.insert(arena_.end(), data.begin(), data.end());
            return offset;
        };
        layout_ = {nullptr, nullptr, h_.block_size, std::size_t{3} * h_.teacher_dim,
                   h_.hidden, h_.rank, h_.n_layers, h_.vocab,
                   bind("slots"), bind("fuse.0.weight"), bind("fuse.1.weight"),
                   bind("fuse.2.weight"), bind("embedding.weight"),
                   h_.rank ? bind("up.weight") : 0, bind("anchor_norm.weight"), bind("norm.weight"),
                   h_.live_align};
        for (unsigned i = 0; i < h_.n_layers; ++i) {
            const auto p = "layers." + std::to_string(i) + ".";
            layers_.push_back({bind(p + "norm.weight"), bind(p + "attn.in_proj_weight"),
                               bind(p + "attn.out_proj.weight"), bind(p + "ff.0.weight"),
                               bind(p + "ff.1.weight"), bind(p + "ff.3.weight")});
        }
    }

public:
    static DFlashRuntime open(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        const std::streamoff size = in.tellg();
        detail::require(size >= static_cast<std::streamoff>(header_bytes) &&
                        std::uint64_t(size) <= std::vector<char>().max_size() &&
                        size <= (std::numeric_limits<std::streamsize>::max)(), "invalid DFlash file size");
        std::vector<char> bytes(static_cast<std::size_t>(size));
        in.seekg(0);
        in.read(bytes.data(), static_cast<std::streamsize>(size));
        return DFlashRuntime(bytes);
    }

    const Header& header() const noexcept { return h_; }
    std::span<const float> weights() const noexcept { return arena_; }
    DFlashView view() const noexcept {
        auto v = layout_;
        v.weights = arena_.data();
        v.layers = layers_.data();
        return v;
    }
};

// One caller-owned, non-overlapping workspace per concurrent step.
struct DFlashScratch {
    std::span<float> storage;
};

class DFlashRunner {
    DFlashView v;
    DFlashScratch scratch;

    void project(const float* x, std::size_t cols, std::size_t offset,
                 float* y, std::size_t rows, bool add = false) const noexcept {
        for (std::size_t i = 0; i < rows; ++i) {
            const float value = detail::dot({x, cols}, {v.weights + offset + i * cols, cols});
            if (add) y[i] += value;
            else y[i] = value;
        }
    }

    void normalize(const float* x, std::size_t n, std::size_t offset, float* y) const noexcept {
        const float inv = 1.f / std::sqrt(detail::dot({x, n}, {x, n}) / static_cast<float>(n)
                                         + std::numeric_limits<float>::epsilon());
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * inv * v.weights[offset + i];
    }

    void attend(const float* q, const float* keys, const float* values, float* y) const noexcept {
        const auto width = v.d / Header::heads;
        const auto rows = v.k + 2;
        std::fill_n(y, v.d, 0.f);
        for (std::size_t start = 0; start < v.d; start += width) {
            float scores[8 + 2]; // parse_header admits K=4 or K=8
            for (std::size_t j = 0; j < rows; ++j)
                scores[j] = detail::dot({q + start, width}, {keys + j * v.d + start, width})
                            / std::sqrt(static_cast<float>(width));
            const float peak = *std::max_element(scores, scores + rows);
            float sum = 0;
            for (std::size_t j = 0; j < rows; ++j) {
                scores[j] = std::exp(scores[j] - peak);
                sum += scores[j];
            }
            for (std::size_t j = 0; j < rows; ++j)
                for (auto i = start; i < start + width; ++i)
                    y[i] += scores[j] / sum * values[j * v.d + i];
        }
    }

public:
    // The runtime and scratch storage must outlive the runner.
    DFlashRunner(const DFlashRuntime& runtime, DFlashScratch workspace)
        : v(runtime.view()), scratch(workspace) {
        detail::require(scratch.storage.size() >= v.scratch_floats(), "short DFlash scratch");
    }

    // Flattened taps [2,20,39]. False on invalid input or nonfinite logits.
    bool draft_block(std::span<const float> taps, std::uint32_t anchor_token,
                     std::span<std::uint32_t> out_tokens) const noexcept {
        if (taps.size() != v.taps || anchor_token >= v.vocab || out_tokens.size() != v.k)
            return false;
        const auto d = v.d, r = v.rank ? v.rank : d;
        auto* target = scratch.storage.data();
        auto* anchor = target + d;
        auto* slots = anchor + d;
        auto* queries = slots + v.k * d;
        auto* keys = queries + v.k * d;
        auto* values = keys + (v.k + 2) * d;
        auto* row = values + (v.k + 2) * d;
        auto* attn = row + d;
        auto* ff = attn + d;
        auto* tmp = ff + 4 * d;

        normalize(taps.data(), v.taps, v.fuse_norm, tmp);
        project(tmp, v.taps, v.fuse, target, d);
        normalize(target, d, v.target_norm, target);
        const auto* embedding = v.weights + v.embedding;
        const auto* token = embedding + anchor_token * r;
        if (v.rank) project(token, r, v.up, anchor, d);
        else std::copy_n(token, d, anchor);
        normalize(anchor, d, v.anchor_norm, anchor);
        std::copy_n(v.weights + v.slots, v.k * d, slots);

        for (std::size_t l = 0; l < v.depth; ++l) {
            const auto& layer = v.layers[l];
            // Complete the bidirectional snapshot before writing any residual.
            for (std::size_t j = 0; j < v.k + 2; ++j) {
                const float* x = j == 0 ? target : anchor;
                if (j >= 2) {
                    normalize(slots + (j - 2) * d, d, layer.norm, row);
                    x = row;
                    project(x, d, layer.qkv, queries + (j - 2) * d, d);
                }
                project(x, d, layer.qkv + d*d, keys + j*d, d);
                project(x, d, layer.qkv + 2*d*d, values + j*d, d);
            }
            for (std::size_t i = 0; i < v.k; ++i) {
                auto* x = slots + i*d;
                attend(queries + i*d, keys, values, attn);
                project(attn, d, layer.out, x, d, true);
                normalize(x, d, layer.ff_norm, row);
                project(row, d, layer.expand, ff, 4*d);
                for (std::size_t j = 0; j < 4*d; ++j) ff[j] /= 1.f + std::exp(-ff[j]);
                project(ff, 4*d, layer.contract, x, d, true);
            }
        }

        // Tied output projection, streaming first-index argmax without K*vocab logits.
        std::uint32_t ids[8]{};
        for (std::size_t i = 0; i < v.k; ++i) {
            normalize(slots + i*d, d, v.final_norm, row);
            if (v.rank) {
                std::fill_n(tmp, r, 0.f);
                for (std::size_t a = 0; a < d; ++a)
                    for (std::size_t b = 0; b < r; ++b)
                        tmp[b] += row[a] * v.weights[v.up + a*r + b];
            }
            float best = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j < v.vocab; ++j) {
                const float score = detail::dot({v.rank ? tmp : row, r}, {embedding + j*r, r});
                if (!std::isfinite(score)) return false;
                if (score > best) {
                    best = score;
                    ids[i] = static_cast<std::uint32_t>(j);
                }
            }
        }
        std::copy_n(ids, v.k, out_tokens.data());
        return true;
    }
};
} // namespace strix::models::nemochonk::nano_dflash
