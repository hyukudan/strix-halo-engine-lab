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
    const std::lock_guard lock(stats_mutex_);
    return stats_;
}

serve::ApiMediaSpan ApiMediaBridge::encode(const serve::media::MediaItem& item, std::uint32_t row_budget) {
    // The mutex guards the bridge state (known_, stats_, started_) and the encoder backend. It is released for the
    // host stage of a miss (probe, decode, resize, patchify, layout), which reads only the request's bytes and the
    // adapter's const recipe: concurrent requests with new images preprocess in parallel and queue only for the device.
    std::unique_lock lock(mutex_);
    session::EmbedDigest digest{};
    static_assert(sizeof(item.digest) == sizeof(digest), "media digest is a SHA-256");
    std::copy(std::begin(item.digest), std::end(item.digest), digest.begin());
    const auto t0 = Clock::now();
    const auto budget = std::min(row_budget, options_.max_rows);
    const auto refused = [&] {
        const std::lock_guard count(stats_mutex_);
        ++stats_.refused;
    };
    const auto over_budget = [&](std::size_t rows) {
        refused();
        throw serve::media::MediaError(400, "image needs " + std::to_string(rows) + " rows; the request has room for " + std::to_string(budget), "image");
    };
    const auto bump = [&](std::uint64_t Stats::* field) {
        const std::lock_guard count(stats_mutex_);
        ++(stats_.*field);
    };
    serve::ApiMediaSpan span;
    session::EmbedLease lease;
    const auto known = known_.find(digest);
    if (known != known_.end()) {
        if (known->second.layout.role.size() > budget) over_budget(known->second.layout.role.size());
        known->second.last_use = ++clock_;
        lease = interner_.find(digest);
        if (lease) {
            bump(&Stats::lease_hits);
        } else if (cache_) {
            if (const auto rows = cache_->find(identity_, digest)) {
                lease = interner_.intern(span_embed_rows(known->second.layout, *rows, digest, options_.axes));
                bump(&Stats::cache_hits);
            }
        }
        if (lease) {
            span.grid_h = known->second.grid_h;
            span.grid_w = known->second.grid_w;
            span.cache_hit = true;
            span.preprocess_ms = ms_since(t0);
        }
    }
    if (!lease) {
        // Geometry first: a request whose row budget cannot hold the image is refused from the encoded header, before the
        // image is decoded or any canvas or patch grid is built. Only inside the decode limits (an image over them is
        // refused by decode() as before) and only for an adapter that states its rows.
        lock.unlock();  // host stage: no bridge state and no device from here to the re-lock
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
                refused();
                refuse_image(e);
            }
            if (rows > budget) over_budget(static_cast<std::size_t>(rows));
        }
        Image image;
        try {
            image = decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(item.bytes.data()),
                                                       item.bytes.size()), options_.limits, color_);
        } catch (const ImageError& e) {
            refused();
            refuse_image(e);
        }
        const PatchGrid grid = adapter_.patches(image);
        Known k;
        k.grid_h = grid.grid_h;
        k.grid_w = grid.grid_w;
        k.layout = adapter_.layout(grid);
        if (k.layout.role.size() > budget) over_budget(k.layout.role.size());
        span.preprocess_ms = ms_since(t0);
        lock.lock();  // the device stage and the bridge state: one request at a time
        // Another request with the same image may have encoded it while this one was in the unlocked host stage: its
        // lease serves this request too (encode_cached() asks the cache, but a bridge without a cache has only this).
        lease = interner_.find(digest);
        if (lease) {
            span.cache_hit = true;
            bump(&Stats::lease_hits);
        } else {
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
            auto encoded = encode_cached(adapter_, backend_, weights_, cache_, digest, grid);
            span.encode_ms = ms_since(t1);
            if (!encoded.rows || encoded.rows->width != options_.lm_width)
                throw std::runtime_error("vision media bridge: the adapter's rows do not have the LM width");
            lease = interner_.intern(span_embed_rows(k.layout, *encoded.rows, digest, options_.axes));
            span.cache_hit = encoded.hit;
            bump(encoded.hit ? &Stats::cache_hits : &Stats::encodes);
        }
        span.grid_h = k.grid_h;
        span.grid_w = k.grid_w;
        // Another thread may have published this digest during host preprocessing.
        if (known_.size() >= kKnownCap && !known_.contains(digest)) {
            known_.erase(std::min_element(known_.begin(), known_.end(), [](const auto& a, const auto& b) {
                return a.second.last_use < b.second.last_use;
            }));
        }
        k.last_use = ++clock_;
        known_[digest] = std::move(k);
    }
    span.layout = lease.ids();
    span.lease = std::move(lease);
    return span;
}

}  // namespace strix::vision
