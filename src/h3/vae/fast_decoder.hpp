#pragma once
// FAST-class lever (identity "h3-vae-fast24-v1", OFF by default): the distilled 24-layer non-causal ViT decoder that
// decodes a whole clip at once with local attention. Not the reference decoder; quality is gated as a delta against the
// 36-layer decoder (PSNR reported) and it is only used when explicitly requested.
//
// Clip rows are block-major: per 5-latent block b, its tokens in (t, y, x) order, then 5 global rows (4 register
// tokens + 1 zero row). Every layer is the 36-layer block math on all rows, with these differences:
//   - attention: queries of a window = its tokens (16 x 16 spatial x the latents of one 5-latent temporal window,
//     clipped); keys = those tokens + the global rows of the one or two blocks the temporal window touches;
//     odd layers shift the windows by (2 latents, 8, 8); the global rows of block b attend to all rows of block b;
//   - rope ids are window-local: per axis ((i + shift) % window + 0.5) / window * 2 - 1 (FP32, then FP16), global rows 0;
//   - x_embedder runs on a contiguous row view: one rounding (fp16(x W^T + b));
//   - output: per block, norm_out + proj_out + unpatchify of its tokens, the first 3 frames of every block dropped
//     (4 T - 3 ceil(T / 5) frames); no tiling, no temporal blending.
// Image --fast-vae-fp16 uses vae::GpuDecoder(image=true) and the shared kernels;
// this class retains the distilled video's windowed and temporal policy.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "h3/vae/vae_ref.hpp"

namespace strix::h3::vae::fast {

inline constexpr const char* kIdentity = "h3-vae-fast24-v1";

// One attention problem: queries rows q[0..nq), keys rows k[0..nk) (row indices into the clip rows).
struct Problem { unsigned qoff = 0, nq = 0, koff = 0, nk = 0; };
struct Geometry {
    int T = 0, H = 0, W = 0, nb = 0;
    std::vector<int> block_row0;     // first row of block b (nb + 1 entries: last = total rows)
    std::vector<int> token_row;      // clip row of latent token (t, y, x)
    struct Shift {
        std::vector<unsigned> qidx, kidx;
        std::vector<Problem> problems;
        std::vector<float> ids;      // [rows][3] FP16 values (window-local rope ids)
    } shift[2];
    int rows() const { return block_row0.back(); }
};
// Reject launch indices that cannot be represented, before multiplying a
// user-supplied shape or allocating the attention lists. Each full temporal
// block yields 17 frames. The last y grid index is a frame, not a row.
constexpr bool admitted_shape(int t, int h, int w) {
    constexpr auto max_index = std::numeric_limits<unsigned>::max();
    constexpr auto max_frames = std::numeric_limits<std::uint16_t>::max();
    if (t <= 0 || h <= 0 || w <= 0 || t > max_frames / 17 * 5) return false;
    const auto hw = std::uint64_t(h) * std::uint64_t(w);
    if (hw > max_index / (16U * 16U)) return false;  // 4 pixels/lane, 32-bit offset
    const auto rows = std::uint64_t(t) * hw + std::uint64_t((t + 4) / 5) * kSuffix;
    const auto padded = (rows + 63) / 64 * 64;
    return padded * kHeads * 3 + 255 <= max_index;  // rms_rope grid numerator
}
Geometry build_geometry(int T, int H, int W);
// rope table rows from ids: c, s FP16 values [rows][24]
void rope_from_ids(const std::vector<float>& ids, int rows, std::vector<float>& c, std::vector<float>& s);

// Indices in units of one 64-row-padded hidden plane. All launches use
// one stream. Packed QKV (3 planes) must coexist with its RoPE outputs.
// Attention retires Q/K/V before the next norm and gated FFN (4 planes).
// At finalization the projection uses 1.5 planes and planar pixels at most 3.
struct ScratchLayout {
    unsigned x, a, qkv, o, gb, q, k, v, planes;
    static constexpr ScratchLayout make(bool reuse) {
        return reuse ? ScratchLayout{0, 6, 1, 1, 1, 4, 5, 6, 7}
                     : ScratchLayout{0, 1, 2, 5, 6, 10, 11, 12, 13};
    }
    static constexpr std::size_t pitch(unsigned rows) {
        return ((std::size_t(rows) + 63U) / 64U * 64U) * kDim;
    }
};

// Each rank owns complete 5-latent blocks, including the block's five
// suffix rows. Rank 1 computes the whole crossing spatial window on odd
// layers. Rank 0 keeps the suffix queries, which need their complete block.
struct TemporalPlan {
    int total_t, h, w, rank;
    int cut, first, count;
    unsigned row0, rows, boundary, tokens;
    std::size_t state_bytes() const { return std::size_t{tokens + kSuffix} * kDim * sizeof(half_bits); }
    std::size_t attention_bytes() const { return std::size_t{tokens} * kDim * sizeof(half_bits); }
    int frames() const { return 4 * count - 3 * ((count + 4) / 5); }
    std::size_t latent_size() const;
    bool operator==(const TemporalPlan&) const = default;
};

TemporalPlan temporal_plan(int T, int H, int W, int rank);
Geometry local_geometry(const TemporalPlan& plan);
H16 local_latents(const TemporalPlan& plan, const H16& z);

enum class Boundary { state, attention };
struct TemporalShard {
    TemporalPlan plan;
    // layer, direction, device payload, idle device scratch for a symmetric
    // fallback, bytes and stream. Enqueue before the next consumer returns.
    std::function<void(unsigned, Boundary, void*, void*, std::size_t, void*)> transfer;
};

// Restore each complete block's frames in channel-major order. The
// three-frame drop happens once per block even when the last is short.
std::vector<float> finish_frames(const Geometry& g, const H16& projected);

class GpuDecoder {
public:
    explicit GpuDecoder(const std::string& weights);  // the fast decoder safetensors (FP32, unprefixed keys)
    ~GpuDecoder();
    GpuDecoder(const GpuDecoder&) = delete;
    GpuDecoder& operator=(const GpuDecoder&) = delete;
    // normalized FP16 latents [24][T][H][W] -> FP32 frames [3][4 T - 3 nb][16 H][16 W] in [0, 1]
    // When sharded, T counts this rank's latents and the caller supplies
    // the global temporal plan and the two boundary transfers.
    std::vector<float> decode(const H16& z_norm, int T, int H, int W, double* seconds = nullptr,
                              const TemporalShard* shard = nullptr);
    // Explicit device path for clip writers (one node). Same clamp and truncation
    // as conversion of the planar result, but only RGB24 crosses back to host.
    std::vector<std::uint8_t> decode_rgb(const H16& z_norm, int T, int H, int W, double* seconds = nullptr);
    bool device_finalize() const { return device_finalize_; }
    int frames(int T) const { return 4 * T - 3 * ((T + 4) / 5); }

private:
    std::vector<float> decode_impl(const H16&, int, int, int, double*, const TemporalShard*, std::vector<std::uint8_t>*);
    bool device_finalize_ = false, reuse_ = false;
    struct Dev;
    Dev* d_ = nullptr;
    HeadH head_;
};

}  // namespace strix::h3::vae::fast
