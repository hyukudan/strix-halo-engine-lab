#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::spec::eagle3_gru {

inline constexpr int width = 1024, taps = 9216, vocab = 262144;
inline constexpr std::size_t bundle_bytes = 568401920;

// Non-owning view of the entire resident NANODRFT v1 FP16 file (including header).
template<class Half>
struct WeightView {
    const float *pre, *post, *bi, *bh, *norm;
    const Half *projection, *embedding, *wi, *wh;
};

// Check the exact exported layout once before capture. CRC covers the 4096-byte
// header (including JSON and padding), not the payload or its integrity.
template<class Half>
inline bool bind_view(WeightView<Half>& out, const void* host_header, const void* device_file,
                 std::size_t bytes) {
    if (!host_header || !device_file || bytes != bundle_bytes ||
        reinterpret_cast<std::uintptr_t>(device_file) % 256) return false;
    unsigned crc = ~0u;
    for (int i = 0; i < 4096; ++i) {
        crc ^= static_cast<const unsigned char*>(host_header)[i];
        for (int j = 0; j < 8; ++j)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    if (~crc != 0x38b678d3u) return false;
    auto base = static_cast<const unsigned char*>(device_file);
    auto fp = [base](int offset) { return reinterpret_cast<const float*>(base + offset); };
    auto hp = [base](int offset) { return reinterpret_cast<const Half*>(base + offset); };
    out = {fp(4096), fp(18915328), fp(568373248), fp(568385536), fp(568397824),
           hp(40960), hp(18919424), hp(555790336), hp(562081792)};
    return true;
}

struct Candidate { float score; int id; };

// One device allocation per independent stream. Hidden state persists across steps.
struct alignas(16) Workspace {
    float hidden[width], x[taps], gates[6 * width];
    float logits[vocab];
    Candidate partial[vocab / 256];
};

// Seed hidden[t], consume token[t] without emitting a prediction, then
// consume the pending token and each preceding prediction in stream order.
namespace detail {
template<class Fuse, class Step, class Draft>
inline void enqueue_round(const int* previous, const int* pending, int* ids, unsigned count,
                          Fuse fuse, Step step, Draft draft) {
    fuse();
    step(previous);
    for (unsigned k = 0; k < count; ++k) {
        draft(pending, ids + k);
        pending = ids + k;
    }
}
} // namespace detail
} // namespace strix::spec::eagle3_gru
