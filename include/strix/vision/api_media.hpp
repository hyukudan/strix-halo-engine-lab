#pragma once

// The shared bridge from a family's vision::VisionAdapter to the API layer's serve::ApiMediaAdapter: decode ->
// adapter.patches -> encode_cached (EmbedCache) -> adapter.layout -> span_embed_rows -> EmbedInterner. One class
// for every family (wave4 vision spec 2a/2d; V7 open gap (a)); a family supplies its adapter, the encoder backend,
// the bound weights and the placeholder text of its chat template.
//
// A repeated image (same SHA-256 of its bytes) costs no decode, resize or patchify (V7 gap (b)): a live lease in the
// interner, or a cached encode whose span layout this bridge already holds, is used directly.
//
// encode() may be called from several request threads. Two locks keep hits off the device queue:
// - state_mutex_ guards known_, clock_, in_flight_ and stats_ for brief in-memory operations only (never held across
//   host preprocessing, cache/interner lookups, or device encodes; assigning flight->lease may retain/release an
//   EmbedLease under state_mutex_, which is safe because EmbedInterner never calls back into the bridge).
// - device_mutex_ guards lazy initialization (started_) and the encoder backend call on a miss; cache and lease hits
//   never acquire it.
// The two mutexes are never held at the same time (deadlock-free). Per-digest single-flight ensures concurrent misses
// for the same image digest run preprocessing and encoding only once; waiters block on the in-flight entry's
// condition variable (releasing state_mutex_) and receive the resulting lease or propagated error via RAII.

#include "strix/serve/api.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image.hpp"

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace strix::vision {

struct ApiMediaOptions {
    std::string placeholder;      // text that tokenizes to exactly one id (the family's image token)
    // Template text around the placeholder of one item (a family whose image is framed by vocabulary tokens, e.g. a
    // begin and an end marker). The renderer receives part_prefix + placeholder + part_suffix; both empty by default.
    std::string part_prefix, part_suffix;
    std::uint32_t max_rows = 0;   // largest span of one image (the adapter's limit)
    std::uint32_t lm_width = 0;   // LM hidden width; rows of another width are refused at construction time of a span
    unsigned axes = 0;            // position axes the family reads (span_embed_rows)
    DecodeLimits limits;          // encoded bytes / decoded pixels per image
    // Called before the first encode (lazy weight upload, e.g. Encoder::load); retried after failure.
    std::function<void()> on_first_encode;
    // Roll back partial initialization if on_first_encode throws. Must not throw; may be empty.
    std::function<void()> on_first_encode_failure;
};

class ApiMediaBridge final : public serve::ApiMediaAdapter {
public:
    // All references must outlive the bridge. cache may be null (no cross-request reuse besides live leases).
    ApiMediaBridge(VisionAdapter& adapter, EncoderBackend& backend, const EncoderWeights& weights, EmbedCache* cache,
                   session::EmbedInterner& interner, ApiMediaOptions options);

    [[nodiscard]] std::string identity() const override { return identity_; }
    [[nodiscard]] std::string placeholder() const override { return options_.placeholder; }
    [[nodiscard]] std::string part_text(std::size_t) const override {
        return options_.part_prefix + options_.placeholder + options_.part_suffix;
    }
    [[nodiscard]] std::uint32_t max_rows() const override { return options_.max_rows; }
    [[nodiscard]] serve::ApiMediaSpan encode(const serve::media::MediaItem& item, std::uint32_t row_budget) override;
    [[nodiscard]] std::uint64_t epoch() const override { return interner_.epoch(); }

    struct Stats {
        std::uint64_t encodes = 0, lease_hits = 0, cache_hits = 0, refused = 0;
    };
    [[nodiscard]] Stats stats() const;

private:
    struct Known {  // what a later hit needs without decoding the bytes again
        unsigned grid_h = 0, grid_w = 0;
        SpanLayout layout;
        std::uint64_t last_use = 0;
    };
    struct InFlight {
        std::condition_variable cv;
        bool done = false;
        std::exception_ptr error;
        session::EmbedLease lease;
        unsigned grid_h = 0, grid_w = 0;
    };
    VisionAdapter& adapter_;
    EncoderBackend& backend_;
    const EncoderWeights& weights_;
    EmbedCache* cache_;
    session::EmbedInterner& interner_;
    ApiMediaOptions options_;
    ColorPolicy color_;
    std::string identity_;
    // Lock ordering: state_mutex_ and device_mutex_ are never held simultaneously.
    mutable std::mutex state_mutex_;   // known_, clock_, in_flight_, stats_
    mutable std::mutex device_mutex_;  // started_, on_first_encode*, encode_cached() on a miss
    bool started_ = false;
    std::map<session::EmbedDigest, Known> known_;
    std::map<session::EmbedDigest, std::shared_ptr<InFlight>> in_flight_;
    std::uint64_t clock_ = 0;
    Stats stats_;
    static constexpr std::size_t kKnownCap = 4096;
};

}  // namespace strix::vision
