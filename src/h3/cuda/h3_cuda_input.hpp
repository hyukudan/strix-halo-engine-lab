#pragma once

#include "h3/block/host_ref.hpp"

#include <limits>
#include <stdexcept>

namespace strix::h3::cuda {

// The image forward only initializes [text | video]. PackedLayout::build
// retains a zero-length audio marker between them.
inline void validate_image_input(const block::PackedLayout& layout, const block::ForwardPlan& plan,
                                 const block::StreamInputs& in, const block::ImageEulerStep* euler) {
    using block::SegKind;
    if (layout.audio_t || in.audio_t || !in.audio_x.empty() || !layout.audio_pos.empty() ||
        !layout.audio_update.empty() || !in.cond_video.empty() || !in.cond_audio.empty())
        throw std::invalid_argument("H3 CUDA image: audio and conditioning are unsupported");
    if (in.T != 1 || layout.latent_t != 1 || !in.H || !in.W || in.H % 2 || in.W % 2 ||
        in.H != layout.latent_h || in.W != layout.latent_w)
        throw std::invalid_argument("H3 CUDA image: expected one matching even-sized latent frame");
    const auto text = layout.text_len;
    const auto rows = std::uint64_t(in.H / 2) * (in.W / 2);
    if (!text || in.text.size() != std::uint64_t(text) * block::kHidden)
        throw std::invalid_argument("H3 CUDA image: missing or inconsistent refined text");
    const auto& segments = layout.segments;
    if (rows + text != layout.seq_len || layout.seq_len > (std::numeric_limits<std::int32_t>::max)() ||
        layout.position_ids.size() != 3ULL * layout.seq_len || layout.img_pos.size() != rows ||
        layout.img_update.size() != rows || segments.size() != 3 ||
        segments[0].kind != SegKind::text || segments[0].start || segments[0].stop != text ||
        segments[1].kind != SegKind::audio || segments[1].start != text || segments[1].stop != text ||
        segments[2].kind != SegKind::video || segments[2].start != text || segments[2].stop != layout.seq_len)
        throw std::invalid_argument("H3 CUDA image: inconsistent packed layout or unsupported segments");
    for (std::uint32_t i = 0; i < rows; ++i) {
        if (layout.img_pos[i] != text + i || layout.img_update[i] != 1)
            throw std::invalid_argument("H3 CUDA image: expected contiguous target video rows");
    }
    if ((!euler || !in.video_x.empty()) && in.video_x.size() != rows * block::kVideoPatch)
        throw std::invalid_argument("H3 CUDA image: inconsistent latent length");
    if (euler) euler->validate(layout, in);
    if (plan.unique_t.empty() || plan.unique_t.size() != plan.t_vals.size() ||
        plan.unique_t.size() > (std::numeric_limits<std::uint32_t>::max)() / 3 ||
        plan.video_t_row >= plan.n_t())
        throw std::invalid_argument("H3 CUDA image: inconsistent timestep plan");
    std::uint32_t next = 0;
    for (const auto& segment : plan.mod_segments) {
        if (segment.start != next || segment.stop < next || segment.stop > layout.seq_len ||
            segment.row >= plan.n_mod_rows())
            throw std::invalid_argument("H3 CUDA image: invalid modulation range");
        next = segment.stop;
    }
    if (next != layout.seq_len)
        throw std::invalid_argument("H3 CUDA image: incomplete modulation coverage");
}

}  // namespace strix::h3::cuda
