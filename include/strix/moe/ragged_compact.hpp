#pragma once
// Lossless ragged per-expert dead-neuron (+0.0 / -0.0) compactor for planar MXFP4+E8M0 MoE layers.
//
// Portable across host C++17, HIP (ROCm), and CUDA. Zero model-specific hardcoding:
// parameterized by (hidden H, latent L, n_experts E, group_size G, align_pad).
//
// Expected planar expert byte layout (two-matrix MoE, no w3):
//   [w1_weight: H x (L/2) B] [w1_scale: H x (L/G) B]
//   [w2_weight: L x (H/2) B] [w2_scale: L x (H/G) B]
//
// Dead-neuron definition (exact sign-bit-masked MXFP4 E2M1 zero):
//   Neuron j in [0, H) is dead iff for every row r in [0, L),
//   (w2_nibble(r, j) & 0x7) == 0  (i.e. +0.0 or -0.0).
//
// Exact bit-identity preservation:
//   - w1 rows (weight + E8M0 scale) drop cleanly with zero scale-group interference
//     because w1 E8M0 groups run along L.
//   - w2 nibbles are packed row-major as [L, padded_count/2] along surviving columns.
//   - w2 E8M0 scales stay verbatim as [L, H/G] (only ~2.9% of original expert bytes
//     for H=7168, L=1536, G=32) so every surviving w2 element looks up its exact
//     original E8M0 scale via (alive_idx[k] / G) with ZERO re-quantization error.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_RC_HD __host__ __device__
#else
#define STRIX_MOE_RC_HD
#endif

namespace strix::moe::ragged {

struct Geometry {
    std::uint32_t hidden = 0;      // H (intermediate neuron dim)
    std::uint32_t latent = 0;      // L (model hidden / latent dim)
    std::uint32_t n_experts = 0;   // E (experts per layer)
    std::uint32_t group_size = 32; // MXFP4 E8M0 group size (typically 32)
    std::uint32_t align_pad = 32;  // pad surviving count up to multiple of this (1 = no pad)

    STRIX_MOE_RC_HD constexpr std::uint32_t pad_count(std::uint32_t n) const {
        if (align_pad <= 1) return n;
        const std::uint32_t rem = n % align_pad;
        return rem == 0 ? n : (n + (align_pad - rem));
    }

    STRIX_MOE_RC_HD constexpr std::size_t w1_w_row_bytes() const { return latent / 2; }
    STRIX_MOE_RC_HD constexpr std::size_t w1_s_row_bytes() const { return latent / group_size; }
    STRIX_MOE_RC_HD constexpr std::size_t w2_w_row_bytes_orig() const { return hidden / 2; }
    STRIX_MOE_RC_HD constexpr std::size_t w2_s_row_bytes() const { return hidden / group_size; }

    STRIX_MOE_RC_HD constexpr std::size_t w1_w_bytes_orig() const { return std::size_t(hidden) * w1_w_row_bytes(); }
    STRIX_MOE_RC_HD constexpr std::size_t w1_s_bytes_orig() const { return std::size_t(hidden) * w1_s_row_bytes(); }
    STRIX_MOE_RC_HD constexpr std::size_t w2_w_bytes_orig() const { return std::size_t(latent) * w2_w_row_bytes_orig(); }
    STRIX_MOE_RC_HD constexpr std::size_t w2_s_bytes_orig() const { return std::size_t(latent) * w2_s_row_bytes(); }

    STRIX_MOE_RC_HD constexpr std::size_t w1_w_off_orig() const { return 0; }
    STRIX_MOE_RC_HD constexpr std::size_t w1_s_off_orig() const { return w1_w_bytes_orig(); }
    STRIX_MOE_RC_HD constexpr std::size_t w2_w_off_orig() const { return w1_s_off_orig() + w1_s_bytes_orig(); }
    STRIX_MOE_RC_HD constexpr std::size_t w2_s_off_orig() const { return w2_w_off_orig() + w2_w_bytes_orig(); }

    STRIX_MOE_RC_HD constexpr std::size_t expert_stride_orig() const {
        return w1_w_bytes_orig() + w1_s_bytes_orig() + w2_w_bytes_orig() + w2_s_bytes_orig();
    }

    STRIX_MOE_RC_HD constexpr std::size_t layer_bytes_orig() const {
        return std::size_t(n_experts) * expert_stride_orig();
    }

    bool valid() const {
        return hidden > 0 && latent > 0 && n_experts > 0 && group_size > 0 &&
               (hidden % 2 == 0) && (latent % 2 == 0) &&
               (hidden % group_size == 0) && (latent % group_size == 0) &&
               (hidden <= 65535u) && (align_pad >= 1);
    }
};

// OCP MXFP4 E2M1 nibble decode (sign bit in bit 3, magnitude index in bits 2:0).
STRIX_MOE_RC_HD inline float mxfp4_e2m1_decode(std::uint8_t nibble) {
    constexpr float kMag[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float v = kMag[nibble & 0x7U];
    return (nibble & 0x8U) ? -v : v;
}

// OCP E8M0 scale byte decode: 2^(e - 127) for 1 <= e <= 254, 0 for e == 0, NaN for e == 255.
STRIX_MOE_RC_HD inline float e8m0_to_float(std::uint8_t e) {
    if (e == 0U) return 0.0F; // treated as zero when unused; exact E8M0 subnormal is 2^-127
    const std::uint32_t bits = (e == 255U) ? 0x7FC00000U : (std::uint32_t(e) << 23);
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct ExpertMeta {
    std::uint32_t alive_count = 0;   // exact surviving neurons A_e in [0, H]
    std::uint32_t padded_count = 0;  // pad_count(A_e)
    std::uint32_t alive_offset = 0;  // element offset into alive_idx[]
    std::uint64_t w1_w_offset = 0;   // byte offset into w1_w[]
    std::uint64_t w1_s_offset = 0;   // byte offset into w1_s[]
    std::uint64_t w2_w_offset = 0;   // byte offset into w2_w[]
    std::uint64_t w2_s_offset = 0;   // byte offset into w2_s[]
};

// Lightweight POD view passed by value into CUDA/HIP kernels.
struct CompactLayerView {
    Geometry geom;
    const ExpertMeta* meta = nullptr;     // [E]
    const std::uint16_t* alive_idx = nullptr; // [total_padded] original neuron index j in [0, H)
    const std::uint8_t* alive_grp = nullptr;  // [total_padded] precomputed alive_idx[k] / group_size
    const std::uint8_t* w1_w = nullptr;   // per expert: [padded_count, L/2]
    const std::uint8_t* w1_s = nullptr;   // per expert: [padded_count, L/G]
    const std::uint8_t* w2_w = nullptr;   // per expert: [L, padded_count/2]
    const std::uint8_t* w2_s = nullptr;   // per expert: [L, H/G] (exact original E8M0 scales)
};

// Host-side owning container for one compacted MoE layer.
struct CompactLayer {
    Geometry geom;
    std::vector<ExpertMeta> meta;
    std::vector<std::uint16_t> alive_idx;
    std::vector<std::uint8_t> w1_w;
    std::vector<std::uint8_t> w1_s;
    std::vector<std::uint8_t> w2_w;
    std::vector<std::uint8_t> w2_s;

    std::uint64_t total_alive_neurons() const {
        std::uint64_t s = 0;
        for (const auto& m : meta) s += m.alive_count;
        return s;
    }

    std::uint64_t total_padded_neurons() const {
        std::uint64_t s = 0;
        for (const auto& m : meta) s += m.padded_count;
        return s;
    }

    std::uint64_t total_payload_bytes() const {
        return std::uint64_t(w1_w.size()) + std::uint64_t(w1_s.size()) +
               std::uint64_t(w2_w.size()) + std::uint64_t(w2_s.size());
    }

    std::uint64_t total_metadata_bytes() const {
        return std::uint64_t(meta.size()) * sizeof(ExpertMeta) +
               std::uint64_t(alive_idx.size()) * sizeof(std::uint16_t);
    }

    std::uint64_t total_bytes() const { return total_payload_bytes() + total_metadata_bytes(); }

    CompactLayerView view() const {
        CompactLayerView v;
        v.geom = geom;
        v.meta = meta.data();
        v.alive_idx = alive_idx.data();
        v.w1_w = w1_w.data();
        v.w1_s = w1_s.data();
        v.w2_w = w2_w.data();
        v.w2_s = w2_s.data();
        return v;
    }
};

// Scan one planar expert's w2_weight ([L, H/2] B) for exact +/-0.0 dead columns.
// Writes sorted surviving neuron indices j in [0, H) into out_alive.
inline void scan_expert_alive(const Geometry& g, const std::uint8_t* expert_bytes,
                              std::vector<std::uint16_t>& out_alive,
                              std::vector<std::uint8_t>* scratch_alive_mask = nullptr) {
    std::vector<std::uint8_t> local_mask;
    std::vector<std::uint8_t>& mask = scratch_alive_mask ? *scratch_alive_mask : local_mask;
    mask.assign(g.hidden, 0);

    const std::uint8_t* w2_w = expert_bytes + g.w2_w_off_orig();
    const std::size_t row_bytes = g.w2_w_row_bytes_orig();

    for (std::uint32_t r = 0; r < g.latent; ++r) {
        const std::uint8_t* row = w2_w + std::size_t(r) * row_bytes;
        std::size_t b = 0;
        for (; b + 8 <= row_bytes; b += 8) {
            std::uint64_t word;
            std::memcpy(&word, row + b, 8);
            word &= 0x7777777777777777ULL;
            if (word == 0) continue;
            for (std::size_t k = 0; k < 8; ++k) {
                const std::uint8_t byte = static_cast<std::uint8_t>((word >> (k * 8)) & 0xFFU);
                if (byte & 0x07U) mask[2 * (b + k)] = 1;
                if (byte & 0x70U) mask[2 * (b + k) + 1] = 1;
            }
        }
        for (; b < row_bytes; ++b) {
            const std::uint8_t byte = row[b];
            if (byte & 0x07U) mask[2 * b] = 1;
            if (byte & 0x70U) mask[2 * b + 1] = 1;
        }
    }

    out_alive.clear();
    out_alive.reserve(g.hidden);
    for (std::uint32_t j = 0; j < g.hidden; ++j) {
        if (mask[j]) out_alive.push_back(static_cast<std::uint16_t>(j));
    }
}

// Compact one planar expert into preallocated slices described by meta.
inline void compact_expert(const Geometry& g, const std::uint8_t* expert_bytes,
                           const ExpertMeta& m, const std::uint16_t* alive,
                           std::uint8_t* dst_w1_w, std::uint8_t* dst_w1_s,
                           std::uint8_t* dst_w2_w, std::uint8_t* dst_w2_s) {
    const std::size_t w1_w_row = g.w1_w_row_bytes();
    const std::size_t w1_s_row = g.w1_s_row_bytes();
    const std::size_t w2_w_row_orig = g.w2_w_row_bytes_orig();
    const std::size_t w2_s_bytes = g.w2_s_bytes_orig();

    const std::uint8_t* src_w1_w = expert_bytes + g.w1_w_off_orig();
    const std::uint8_t* src_w1_s = expert_bytes + g.w1_s_off_orig();
    const std::uint8_t* src_w2_w = expert_bytes + g.w2_w_off_orig();
    const std::uint8_t* src_w2_s = expert_bytes + g.w2_s_off_orig();

    std::uint8_t* out_w1_w = dst_w1_w + m.w1_w_offset;
    std::uint8_t* out_w1_s = dst_w1_s + m.w1_s_offset;
    std::uint8_t* out_w2_w = dst_w2_w + m.w2_w_offset;
    std::uint8_t* out_w2_s = dst_w2_s + m.w2_s_offset;

    // 1. Compact w1 rows (exact: zero E8M0 scale-group interference).
    for (std::uint32_t k = 0; k < m.alive_count; ++k) {
        const std::size_t j = alive[k];
        std::memcpy(out_w1_w + std::size_t(k) * w1_w_row, src_w1_w + j * w1_w_row, w1_w_row);
        std::memcpy(out_w1_s + std::size_t(k) * w1_s_row, src_w1_s + j * w1_s_row, w1_s_row);
    }
    if (m.padded_count > m.alive_count) {
        const std::size_t pad_rows = m.padded_count - m.alive_count;
        std::memset(out_w1_w + std::size_t(m.alive_count) * w1_w_row, 0, pad_rows * w1_w_row);
        std::memset(out_w1_s + std::size_t(m.alive_count) * w1_s_row, 0, pad_rows * w1_s_row);
    }

    // 2. Compact w2 nibbles row-major into [L, padded_count/2].
    const std::size_t out_w2_row = (m.padded_count + 1) / 2;
    const std::uint32_t pairs = m.alive_count / 2;
    const bool has_odd = (m.alive_count & 1U) != 0;
    const std::uint32_t last_j = has_odd ? alive[m.alive_count - 1] : 0;

    for (std::uint32_t r = 0; r < g.latent; ++r) {
        const std::uint8_t* src_row = src_w2_w + std::size_t(r) * w2_w_row_orig;
        std::uint8_t* dst_row = out_w2_w + std::size_t(r) * out_w2_row;
        for (std::uint32_t p = 0; p < pairs; ++p) {
            const std::uint32_t j0 = alive[2 * p];
            const std::uint32_t j1 = alive[2 * p + 1];
            const std::uint8_t n0 = (src_row[j0 >> 1] >> ((j0 & 1U) * 4)) & 0xFU;
            const std::uint8_t n1 = (src_row[j1 >> 1] >> ((j1 & 1U) * 4)) & 0xFU;
            dst_row[p] = static_cast<std::uint8_t>(n0 | (n1 << 4));
        }
        std::size_t written = pairs;
        if (has_odd) {
            const std::uint8_t n0 = (src_row[last_j >> 1] >> ((last_j & 1U) * 4)) & 0xFU;
            dst_row[written++] = n0;
        }
        if (written < out_w2_row) {
            std::memset(dst_row + written, 0, out_w2_row - written);
        }
    }

    // 3. Copy w2 E8M0 scales verbatim (zero re-quantization error).
    std::memcpy(out_w2_s, src_w2_s, w2_s_bytes);
}

// Compact an entire planar layer in memory.
// Parallelizes across CPU threads using std::thread (n_threads == 0 uses hardware_concurrency).
inline CompactLayer compact_layer(const Geometry& g, const std::uint8_t* layer_bytes,
                                  std::uint32_t n_threads = 0) {
    if (!g.valid()) throw std::invalid_argument("ragged::compact_layer: invalid geometry");

    if (n_threads == 0) {
        n_threads = std::thread::hardware_concurrency();
        if (n_threads == 0) n_threads = 1;
    }
    if (n_threads > g.n_experts) n_threads = g.n_experts;

    auto parallel_for_experts = [&](auto&& fn) {
        if (n_threads <= 1) {
            for (std::uint32_t e = 0; e < g.n_experts; ++e) fn(e);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        const std::uint32_t chunk = (g.n_experts + n_threads - 1) / n_threads;
        for (std::uint32_t t = 0; t < n_threads; ++t) {
            const std::uint32_t begin = t * chunk;
            const std::uint32_t end = std::min(begin + chunk, g.n_experts);
            if (begin >= end) break;
            workers.emplace_back([&, begin, end]() {
                for (std::uint32_t e = begin; e < end; ++e) fn(e);
            });
        }
        for (auto& w : workers) w.join();
    };

    CompactLayer out;
    out.geom = g;
    out.meta.resize(g.n_experts);

    const std::size_t stride = g.expert_stride_orig();
    std::vector<std::vector<std::uint16_t>> alive_lists(g.n_experts);

    parallel_for_experts([&](std::uint32_t e) {
        std::vector<std::uint8_t> mask;
        scan_expert_alive(g, layer_bytes + std::size_t(e) * stride, alive_lists[e], &mask);
    });

    std::uint32_t alive_off = 0;
    std::uint64_t w1_w_off = 0, w1_s_off = 0, w2_w_off = 0, w2_s_off = 0;
    const std::size_t w1_w_row = g.w1_w_row_bytes();
    const std::size_t w1_s_row = g.w1_s_row_bytes();
    const std::size_t w2_s_bytes = g.w2_s_bytes_orig();

    for (std::uint32_t e = 0; e < g.n_experts; ++e) {
        const std::uint32_t a = static_cast<std::uint32_t>(alive_lists[e].size());
        const std::uint32_t p = g.pad_count(a);
        const std::size_t w2_row_out = (p + 1) / 2;

        ExpertMeta m;
        m.alive_count = a;
        m.padded_count = p;
        m.alive_offset = alive_off;
        m.w1_w_offset = w1_w_off;
        m.w1_s_offset = w1_s_off;
        m.w2_w_offset = w2_w_off;
        m.w2_s_offset = w2_s_off;
        out.meta[e] = m;

        alive_off += p;
        w1_w_off += std::uint64_t(p) * w1_w_row;
        w1_s_off += std::uint64_t(p) * w1_s_row;
        w2_w_off += std::uint64_t(g.latent) * w2_row_out;
        w2_s_off += w2_s_bytes;
    }

    out.alive_idx.assign(alive_off, 0);
    out.w1_w.resize(w1_w_off);
    out.w1_s.resize(w1_s_off);
    out.w2_w.resize(w2_w_off);
    out.w2_s.resize(w2_s_off);

    parallel_for_experts([&](std::uint32_t e) {
        const ExpertMeta& m = out.meta[e];
        const auto& al = alive_lists[e];
        if (!al.empty()) {
            std::memcpy(out.alive_idx.data() + m.alive_offset, al.data(),
                        al.size() * sizeof(std::uint16_t));
        }
        compact_expert(g, layer_bytes + std::size_t(e) * stride, m, al.data(),
                       out.w1_w.data(), out.w1_s.data(), out.w2_w.data(), out.w2_s.data());
    });

    return out;
}

} // namespace strix::moe::ragged
