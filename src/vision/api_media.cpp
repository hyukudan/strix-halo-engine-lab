#include "strix/vision/api_media.hpp"

#include "strix/vision/embed_span.hpp"

#include <algorithm>
#include <chrono>
#include <span>
#include <stdexcept>
#include <utility>

namespace strix::vision {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The client's error for an image this server cannot take (400; 413 for bytes, as serve::media).
[[noreturn]] void refuse_image(const ImageError& e) {
    switch (e.code()) {
    case ImageErrorCode::unsupported_format:
        throw serve::media::MediaError(400, "this image format is not supported by the server's decoder (send PNG or JPEG; WebP and GIF are refused)", "image");
    case ImageErrorCode::too_many_bytes:
        throw serve::media::MediaError(413, std::string("image too large: ") + e.what(), "image");
    case ImageErrorCode::too_many_pixels:
        throw serve::media::MediaError(400, std::string("image has too many pixels: ") + e.what(), "image");
    default:
        throw serve::media::MediaError(400, std::string("image could not be decoded: ") + e.what(), "image");
    }
}

}  // namespace

ApiMediaBridge::ApiMediaBridge(VisionAdapter& adapter, EncoderBackend& backend, const EncoderWeights& weights, EmbedCache* cache,
                               session::EmbedInterner& interner, ApiMediaOptions options)
    : adapter_(adapter), backend_(backend), weights_(weights), cache_(cache), interner_(interner),
      options_(std::move(options)), color_(adapter.color_policy()) {
    if (options_.placeholder.empty() || options_.max_rows == 0U || options_.max_rows > session::kEmbedMaxRows || options_.lm_width == 0U)
        throw std::invalid_argument("vision media bridge: placeholder, max_rows and lm_width are required");
    // the cache key and the capability hash: the adapter's identity (weights digest + recipe) and the arithmetic
    identity_ = adapter_.identity() + "|" + backend_.arithmetic();  // the EmbedCache key of encode_cached
}

ApiMediaBridge::Stats ApiMediaBridge::stats() const {
    const std::lock_guard lock(state_mutex_);
    return stats_;
}

serve::ApiMediaSpan ApiMediaBridge::encode(const serve::media::MediaItem& item, std::uint32_t row_budget) {
    // Two-lock design (state_mutex_ and device_mutex_ are never held at the same time):
    // - Fast path (lease / cache hit): reads known_ briefly under state_mutex_, calls thread-safe interner_/cache_
    //   outside any bridge lock, and never touches device_mutex_.
    // - Single-flight miss path: one leader per digest runs host preprocessing (unlocked) and device encode
    //   (under device_mutex_). Concurrent waiters sleep on InFlight::cv (releasing state_mutex_) and receive the
    //   leader's lease or propagated exception cleanly via RAII.
    session::EmbedDigest digest{};
    static_assert(sizeof(item.digest) == sizeof(digest), "media digest is a SHA-256");
    std::copy(std::begin(item.digest), std::end(item.digest), digest.begin());
    const auto t0 = Clock::now();
    const auto budget = std::min(row_budget, options_.max_rows);
    const auto bump = [&](std::uint64_t Stats::* field) {
        const std::lock_guard lock(state_mutex_);
        ++(stats_.*field);
    };
    const auto over_budget = [&](std::size_t rows) {
        bump(&Stats::refused);
        throw serve::media::MediaError(400, "image needs " + std::to_string(rows) + " rows; the request has room for " + std::to_string(budget), "image");
    };

    serve::ApiMediaSpan span;
    session::EmbedLease lease;

    std::shared_ptr<InFlight> flight;
    bool leader_have_known = false;
    Known leader_known;
    for (;;) {
        bool have_known = false;
        Known known_copy;
        {
            const std::lock_guard lock(state_mutex_);
            const auto it = known_.find(digest);
            if (it != known_.end()) {
                if (it->second.layout.role.size() > budget) {
                    ++stats_.refused;
                    throw serve::media::MediaError(400, "image needs " + std::to_string(it->second.layout.role.size()) + " rows; the request has room for " + std::to_string(budget), "image");
                }
                it->second.last_use = ++clock_;
                known_copy = it->second;
                have_known = true;
            }
        }
        if (have_known) {
            lease = interner_.find(digest);
            if (lease) {
                bump(&Stats::lease_hits);
            } else if (cache_) {
                if (const auto rows = cache_->find(identity_, digest)) {
                    lease = interner_.intern(span_embed_rows(known_copy.layout, *rows, digest, options_.axes));
                    bump(&Stats::cache_hits);
                }
            }
            if (lease) {
                span.grid_h = known_copy.grid_h;
                span.grid_w = known_copy.grid_w;
                span.cache_hit = true;
                span.preprocess_ms = ms_since(t0);
                span.layout = lease.ids();
                span.lease = std::move(lease);
                return span;
            }
        }

        // Miss: coordinate per-digest single-flight under state_mutex_.
        std::shared_ptr<InFlight> existing;
        {
            std::unique_lock lock(state_mutex_);
            const auto fi = in_flight_.find(digest);
            if (fi != in_flight_.end()) {
                existing = fi->second;
                existing->cv.wait(lock, [&] { return existing->done; });
            } else {
                // Re-check known_ atomically with inserting the flight entry to close the check-then-act gap.
                if (const auto ki = known_.find(digest); ki != known_.end()) {
                    if (ki->second.layout.role.size() > budget) {
                        ++stats_.refused;
                        throw serve::media::MediaError(400, "image needs " + std::to_string(ki->second.layout.role.size()) + " rows; the request has room for " + std::to_string(budget), "image");
                    }
                    ki->second.last_use = ++clock_;
                    leader_known = ki->second;
                    leader_have_known = true;
                }
                flight = std::make_shared<InFlight>();
                in_flight_.emplace(digest, flight);
                break;  // this caller is the leader for `digest`
            }
        }
        if (existing->error) std::rethrow_exception(existing->error);
        if (existing->lease) {
            if (existing->lease.rows().rows > budget) over_budget(existing->lease.rows().rows);
            bump(&Stats::lease_hits);
            span.grid_h = existing->grid_h;
            span.grid_w = existing->grid_w;
            span.cache_hit = true;
            span.preprocess_ms = ms_since(t0);
            span.layout = existing->lease.ids();
            span.lease = existing->lease;
            return span;
        }
        // Leader finished without a lease or error (e.g. leader's own row budget refused it): retry.
    }

    // RAII guard ensures waiters are always woken and never deadlock if any step throws.
    struct FlightGuard {
        std::mutex& state_mutex;
        std::map<session::EmbedDigest, std::shared_ptr<InFlight>>& in_flight;
        const session::EmbedDigest& digest;
        std::shared_ptr<InFlight> flight;
        bool active = true;

        void complete(std::exception_ptr err) noexcept {
            if (!active) return;
            active = false;
            {
                const std::lock_guard lock(state_mutex);
                flight->error = std::move(err);
                flight->done = true;
                in_flight.erase(digest);
            }
            flight->cv.notify_all();
        }
        ~FlightGuard() noexcept {
            if (active) complete(nullptr);
        }
    } guard{state_mutex_, in_flight_, digest, flight};

    try {
        // If another thread published this digest between our initial fast-path lookup and acquiring leadership,
        // serve directly from the interner or EmbedCache without decoding or acquiring device_mutex_.
        if (leader_have_known) {
            bool lease_hit = false;
            lease = interner_.find(digest);
            if (lease) {
                lease_hit = true;
            } else if (cache_) {
                if (const auto rows = cache_->find(identity_, digest)) {
                    lease = interner_.intern(span_embed_rows(leader_known.layout, *rows, digest, options_.axes));
                }
            }
            if (lease) {
                span.grid_h = leader_known.grid_h;
                span.grid_w = leader_known.grid_w;
                span.cache_hit = true;
                span.preprocess_ms = ms_since(t0);
                {
                    const std::lock_guard lock(state_mutex_);
                    ++(stats_.*(lease_hit ? &Stats::lease_hits : &Stats::cache_hits));
                    flight->lease = lease;
                    flight->grid_h = span.grid_h;
                    flight->grid_w = span.grid_w;
                    flight->done = true;
                    in_flight_.erase(digest);
                    guard.active = false;
                }
                flight->cv.notify_all();
                span.layout = lease.ids();
                span.lease = std::move(lease);
                return span;
            }
        }

        // Host stage (completely unlocked): geometry check, decode, patchify, layout.
        if (item.bytes.size() <= options_.limits.max_bytes) {
            std::uint64_t rows = 0;
            try {
                const ImageInfo info = probe(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(item.bytes.data()), item.bytes.size()));
                if (info.width > 0 && info.height > 0 &&
                    std::uint64_t(info.width) * std::uint64_t(info.height) <= options_.limits.max_pixels) {
                    const bool turned = options_.limits.apply_exif_orientation && info.orientation >= 5 && info.orientation <= 8;
                    rows = adapter_.rows_for_size(turned ? info.height : info.width, turned ? info.width : info.height);
                }
            } catch (const ImageError& e) {
                bump(&Stats::refused);
                refuse_image(e);
            }
            if (rows > budget) {
                guard.complete(nullptr);  // do not poison waiters with a different budget
                over_budget(static_cast<std::size_t>(rows));
            }
        }
        Image image;
        try {
            image = decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(item.bytes.data()),
                                                       item.bytes.size()), options_.limits, color_);
        } catch (const ImageError& e) {
            bump(&Stats::refused);
            refuse_image(e);
        }
        const PatchGrid grid = adapter_.patches(image);
        Known k;
        k.grid_h = grid.grid_h;
        k.grid_w = grid.grid_w;
        k.layout = adapter_.layout(grid);
        if (k.layout.role.size() > budget) {
            guard.complete(nullptr);  // do not poison waiters with a different budget
            over_budget(k.layout.role.size());
        }
        span.preprocess_ms = ms_since(t0);

        // Device stage: hold device_mutex_ only around lazy init and the actual encode.
        // state_mutex_ is NOT held here, so cache/lease hits proceed without blocking.
        CachedEncode encoded;
        {
            const std::lock_guard dev_lock(device_mutex_);
            if (!started_) {
                try {
                    if (options_.on_first_encode) options_.on_first_encode();
                } catch (...) {
                    if (options_.on_first_encode_failure) options_.on_first_encode_failure();
                    throw;
                }
                started_ = true;
            }
            const auto t1 = Clock::now();
            encoded = encode_cached(adapter_, backend_, weights_, cache_, digest, grid);
            span.encode_ms = ms_since(t1);
        }
        if (!encoded.rows || encoded.rows->width != options_.lm_width)
            throw std::runtime_error("vision media bridge: the adapter's rows do not have the LM width");
        lease = interner_.intern(span_embed_rows(k.layout, *encoded.rows, digest, options_.axes));
        span.cache_hit = encoded.hit;
        span.grid_h = k.grid_h;
        span.grid_w = k.grid_w;

        // Publish known_, stats and in-flight completion under state_mutex_ (device_mutex_ already released).
        {
            const std::lock_guard lock(state_mutex_);
            ++(stats_.*(encoded.hit ? &Stats::cache_hits : &Stats::encodes));
            if (known_.size() >= kKnownCap && !known_.contains(digest)) {
                known_.erase(std::min_element(known_.begin(), known_.end(), [](const auto& a, const auto& b) {
                    return a.second.last_use < b.second.last_use;
                }));
            }
            k.last_use = ++clock_;
            known_[digest] = std::move(k);
            flight->lease = lease;
            flight->grid_h = span.grid_h;
            flight->grid_w = span.grid_w;
            flight->done = true;
            in_flight_.erase(digest);
            guard.active = false;
        }
        flight->cv.notify_all();
    } catch (...) {
        guard.complete(std::current_exception());
        throw;
    }

    span.layout = lease.ids();
    span.lease = std::move(lease);
    return span;
}

}  // namespace strix::vision
