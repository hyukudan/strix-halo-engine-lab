#pragma once
// Device state image: backend-neutral host codec for the cross-position state of a forward (its caches, position and
// token history), so a long teacher-forced run can stop at a ticket boundary and continue in a new process with the
// same bits. The adapter owns what the regions are and copies them to / from its device; this file owns the framing,
// the layout key check and the checksums once (host test: tests/session_state_image_tests.cpp). Files are published
// with session/checkpoint_io.hpp (atomic_write / read).
//
// Format strix-state-image/v1 (little-endian): "STXSTIM1", u32 version 1, u32 0,
//   u64 layout bytes, layout (the adapter's key: model, rank range, context, ring rows ... ; decode refuses another key),
//   u64 position, u64 token count, u32 tokens[count],
//   u64 region count, per region: u64 name bytes, name, u64 bytes, u64 fnv64(bytes), bytes,
//   u64 fnv64 of every byte before it (the trailer).
// A decode that does not match in every field throws std::runtime_error naming the first defect; there is no partial
// image.
#include "strix/session/checkpoint_io.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::session::state_image {

inline constexpr char kMagic[8] = {'S', 'T', 'X', 'S', 'T', 'I', 'M', '1'};
inline constexpr std::uint32_t kVersion = 1;
inline constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
inline constexpr std::uint64_t kFnvPrime = 0x100000001b3ULL;

struct Region {
    std::string name;
    std::vector<std::byte> bytes;
};

struct Image {
    std::string layout;                  // adapter key; decode() refuses an image of another layout
    std::uint64_t position = 0;          // next position the forward computes
    std::vector<std::uint32_t> tokens;   // token history (an adapter may require tokens.size() == position)
    std::vector<Region> regions;         // device buffers in the adapter's order
};

inline std::uint64_t fnv64(std::span<const std::byte> bytes, std::uint64_t h = kFnvOffset) noexcept {
    for (const std::byte b : bytes) {
        h ^= static_cast<std::uint64_t>(std::to_integer<unsigned>(b));
        h *= kFnvPrime;
    }
    return h;
}

namespace detail {
inline void put_raw(std::vector<std::byte>& out, const void* p, std::size_t n) {
    if (!n) return;
    const auto* b = static_cast<const std::byte*>(p);
    out.insert(out.end(), b, b + n);
}
inline void put_u64(std::vector<std::byte>& out, std::uint64_t v) {
    std::byte b[8];
    for (unsigned i = 0; i < 8U; ++i) b[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    put_raw(out, b, 8);
}
inline void put_u32(std::vector<std::byte>& out, std::uint32_t v) {
    std::byte b[4];
    for (unsigned i = 0; i < 4U; ++i) b[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    put_raw(out, b, 4);
}

class Reader {
public:
    explicit Reader(std::span<const std::byte> s) : s_(s) {}
    std::span<const std::byte> take(std::uint64_t n, const char* what) {
        if (n > s_.size() - at_) throw std::runtime_error(std::string("state image: truncated at ") + what);
        const auto out = s_.subspan(at_, static_cast<std::size_t>(n));
        at_ += static_cast<std::size_t>(n);
        return out;
    }
    std::uint64_t u64(const char* what) {
        const auto b = take(8, what);
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 8U; ++i) v |= static_cast<std::uint64_t>(std::to_integer<unsigned>(b[i])) << (8U * i);
        return v;
    }
    std::uint32_t u32(const char* what) {
        const auto b = take(4, what);
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 4U; ++i) v |= static_cast<std::uint32_t>(std::to_integer<unsigned>(b[i])) << (8U * i);
        return v;
    }
    [[nodiscard]] std::size_t at() const noexcept { return at_; }
    [[nodiscard]] std::size_t left() const noexcept { return s_.size() - at_; }

private:
    std::span<const std::byte> s_;
    std::size_t at_ = 0;
};
}  // namespace detail

inline std::vector<std::byte> encode(const Image& image, std::uint64_t* out_whole_fnv = nullptr) {
    std::size_t total = 8 + 8 + 8 + image.layout.size() + 16 + 4 * image.tokens.size() + 8 + 8;
    for (const auto& r : image.regions) total += 24 + r.name.size() + r.bytes.size();
    std::vector<std::byte> out;
    out.reserve(total);
    detail::put_raw(out, kMagic, 8);
    detail::put_u32(out, kVersion);
    detail::put_u32(out, 0);
    detail::put_u64(out, image.layout.size());
    detail::put_raw(out, image.layout.data(), image.layout.size());
    detail::put_u64(out, image.position);
    detail::put_u64(out, image.tokens.size());
    for (const std::uint32_t t : image.tokens) detail::put_u32(out, t);
    detail::put_u64(out, image.regions.size());
    // Extend the root as each section is written, in canonical file order.
    // Avoid a second cold scan of a large image after the last copy.
    auto root = fnv64(out);
    for (const auto& r : image.regions) {
        const auto header = out.size();
        detail::put_u64(out, r.name.size());
        detail::put_raw(out, r.name.data(), r.name.size());
        detail::put_u64(out, r.bytes.size());
        detail::put_u64(out, fnv64(r.bytes));
        root = fnv64(std::span(out).subspan(header), root);
        std::span<const std::byte> bytes(r.bytes);
        while (!bytes.empty()) {
            const auto part = bytes.first(std::min<std::size_t>(bytes.size(), 64U * 1024U));
            detail::put_raw(out, part.data(), part.size());
            root = fnv64(part, root);
            bytes = bytes.subspan(part.size());
        }
    }
    const auto trailer_pos = out.size();
    detail::put_u64(out, root);
    if (out_whole_fnv) *out_whole_fnv = fnv64(std::span(out).subspan(trailer_pos), root);
    return out;
}

// Bit-identical to encode() for a single-region image with position=0 and no tokens,
// without an intermediate copy into Region::bytes.
inline std::vector<std::byte> encode_single_region(std::string_view layout, std::string_view region_name,
                                                   std::span<const std::byte> region_bytes,
                                                   std::uint64_t* out_whole_fnv = nullptr) {
    const std::size_t total =
        8U + 8U + 8U + layout.size() + 16U + 8U + 24U + region_name.size() + region_bytes.size() + 8U;
    std::vector<std::byte> out;
    out.reserve(total);
    detail::put_raw(out, kMagic, 8);
    detail::put_u32(out, kVersion);
    detail::put_u32(out, 0);
    detail::put_u64(out, layout.size());
    detail::put_raw(out, layout.data(), layout.size());
    detail::put_u64(out, 0U);
    detail::put_u64(out, 0U);
    detail::put_u64(out, 1U);
    auto root = fnv64(out);
    const auto header = out.size();
    detail::put_u64(out, region_name.size());
    detail::put_raw(out, region_name.data(), region_name.size());
    detail::put_u64(out, region_bytes.size());
    detail::put_u64(out, fnv64(region_bytes));
    root = fnv64(std::span(out).subspan(header), root);
    std::span<const std::byte> bytes = region_bytes;
    while (!bytes.empty()) {
        const auto part = bytes.first(std::min<std::size_t>(bytes.size(), 64U * 1024U));
        detail::put_raw(out, part.data(), part.size());
        root = fnv64(part, root);
        bytes = bytes.subspan(part.size());
    }
    const auto trailer_pos = out.size();
    detail::put_u64(out, root);
    if (out_whole_fnv) *out_whole_fnv = fnv64(std::span(out).subspan(trailer_pos), root);
    return out;
}

// expected_layout: the live forward's key; an image of any other layout is refused (rings sized for other rows, another
// context or rank range would be read at the wrong offsets).
inline Image decode(std::span<const std::byte> data, std::string_view expected_layout,
                    std::uint64_t* out_whole_fnv = nullptr) {
    if (data.size() < 8 + 8 + 8) throw std::runtime_error("state image: shorter than its header");
    const auto body = data.first(data.size() - 8);
    const auto tail_bytes = data.subspan(data.size() - 8);
    detail::Reader tail(tail_bytes);
    const auto expected_trailer = tail.u64("trailer");
    const auto rethrow_with_trailer_check = [&](const std::runtime_error& ex) -> void {
        if (fnv64(body) != expected_trailer)
            throw std::runtime_error("state image: checksum mismatch (corrupt or truncated file)");
        throw ex;
    };
    detail::Reader r(body);
    std::uint64_t root = kFnvOffset;
    std::size_t hashed_up_to = 0;
    const auto hash_parsed = [&] {
        if (r.at() > hashed_up_to) {
            root = fnv64(body.subspan(hashed_up_to, r.at() - hashed_up_to), root);
            hashed_up_to = r.at();
        }
    };
    Image image;
    try {
        if (std::memcmp(r.take(8, "magic").data(), kMagic, 8) != 0)
            throw std::runtime_error("state image: not a strix-state-image");
        if (const auto v = r.u32("version"); v != kVersion)
            throw std::runtime_error("state image: version " + std::to_string(v) + ", this build reads " + std::to_string(kVersion));
        (void)r.u32("reserved");
        const auto lb = r.take(r.u64("layout size"), "layout");
        image.layout.assign(reinterpret_cast<const char*>(lb.data()), lb.size());
        if (image.layout != expected_layout)
            throw std::runtime_error("state image: layout '" + image.layout + "' is not this forward's '" + std::string(expected_layout) + "'");
        image.position = r.u64("position");
        const auto count = r.u64("token count");
        if (count > r.left() / 4U) throw std::runtime_error("state image: token count past the end");
        image.tokens.resize(static_cast<std::size_t>(count));
        for (auto& t : image.tokens) t = r.u32("token");
        const auto regions = r.u64("region count");
        if (regions > r.left() / 24U) throw std::runtime_error("state image: region count past the end");
        image.regions.resize(static_cast<std::size_t>(regions));
        for (auto& reg : image.regions) {
            const auto nb = r.take(r.u64("region name size"), "region name");
            reg.name.assign(reinterpret_cast<const char*>(nb.data()), nb.size());
            const auto n = r.u64("region size");
            const auto sum = r.u64("region checksum");
            hash_parsed();
            const auto bytes = r.take(n, "region bytes");
            reg.bytes.resize(bytes.size());
            std::uint64_t reg_h = kFnvOffset;
            auto* dst = reg.bytes.data();
            const auto* src = bytes.data();
            for (std::size_t i = 0; i < bytes.size(); ++i) {
                const auto b = src[i];
                const auto v = static_cast<std::uint64_t>(std::to_integer<unsigned>(b));
                root = (root ^ v) * kFnvPrime;
                reg_h = (reg_h ^ v) * kFnvPrime;
                dst[i] = b;
            }
            hashed_up_to = r.at();
            if (reg_h != sum) throw std::runtime_error("state image: region " + reg.name + " checksum mismatch");
        }
        if (r.left() != 0) throw std::runtime_error("state image: trailing bytes after the last region");
    } catch (const std::runtime_error& ex) {
        rethrow_with_trailer_check(ex);
    }
    hash_parsed();
    if (root != expected_trailer)
        throw std::runtime_error("state image: checksum mismatch (corrupt or truncated file)");
    if (out_whole_fnv) *out_whole_fnv = fnv64(tail_bytes, root);
    return image;
}

// Single-pass fused decode + body/region checksum verification directly into std::vector<std::uint8_t>
// for a single-region state image (eliminates redundant FNV passes and intermediate Region::bytes copy).
inline std::vector<std::uint8_t> decode_single_region_u8(std::span<const std::byte> data,
                                                         std::string_view expected_layout,
                                                         std::string_view expected_region_name,
                                                         std::uint64_t* out_whole_fnv = nullptr) {
    if (data.size() < 8 + 8 + 8) throw std::runtime_error("state image: shorter than its header");
    const auto body = data.first(data.size() - 8);
    const auto tail_bytes = data.subspan(data.size() - 8);
    detail::Reader tail(tail_bytes);
    const auto expected_trailer = tail.u64("trailer");
    const auto rethrow_with_trailer_check = [&](const std::runtime_error& ex) -> void {
        if (fnv64(body) != expected_trailer)
            throw std::runtime_error("state image: checksum mismatch (corrupt or truncated file)");
        throw ex;
    };
    detail::Reader r(body);
    std::uint64_t root = kFnvOffset;
    std::size_t hashed_up_to = 0;
    const auto hash_parsed = [&] {
        if (r.at() > hashed_up_to) {
            root = fnv64(body.subspan(hashed_up_to, r.at() - hashed_up_to), root);
            hashed_up_to = r.at();
        }
    };
    std::vector<std::uint8_t> out;
    try {
        if (std::memcmp(r.take(8, "magic").data(), kMagic, 8) != 0)
            throw std::runtime_error("state image: not a strix-state-image");
        if (const auto v = r.u32("version"); v != kVersion)
            throw std::runtime_error("state image: version " + std::to_string(v) + ", this build reads " + std::to_string(kVersion));
        (void)r.u32("reserved");
        const auto lb = r.take(r.u64("layout size"), "layout");
        const std::string_view layout(reinterpret_cast<const char*>(lb.data()), lb.size());
        if (layout != expected_layout)
            throw std::runtime_error("state image: layout '" + std::string(layout) + "' is not this forward's '" + std::string(expected_layout) + "'");
        (void)r.u64("position");
        const auto count = r.u64("token count");
        if (count > r.left() / 4U) throw std::runtime_error("state image: token count past the end");
        (void)r.take(count * 4U, "token");
        const auto regions = r.u64("region count");
        if (regions > r.left() / 24U) throw std::runtime_error("state image: region count past the end");
        if (regions != 1U) throw std::runtime_error("lane state file: not one lane region");
        const auto nb = r.take(r.u64("region name size"), "region name");
        const std::string_view reg_name(reinterpret_cast<const char*>(nb.data()), nb.size());
        if (reg_name != expected_region_name) throw std::runtime_error("lane state file: not one lane region");
        const auto n = r.u64("region size");
        const auto sum = r.u64("region checksum");
        hash_parsed();
        const auto bytes = r.take(n, "region bytes");
        out.resize(bytes.size());
        std::uint64_t reg_h = kFnvOffset;
        auto* dst = out.data();
        const auto* src = bytes.data();
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            const auto v = static_cast<std::uint8_t>(std::to_integer<unsigned>(src[i]));
            const auto w = static_cast<std::uint64_t>(v);
            root = (root ^ w) * kFnvPrime;
            reg_h = (reg_h ^ w) * kFnvPrime;
            dst[i] = v;
        }
        hashed_up_to = r.at();
        if (reg_h != sum) throw std::runtime_error("state image: region " + std::string(reg_name) + " checksum mismatch");
        if (r.left() != 0) throw std::runtime_error("state image: trailing bytes after the last region");
    } catch (const std::runtime_error& ex) {
        rethrow_with_trailer_check(ex);
    }
    hash_parsed();
    if (root != expected_trailer)
        throw std::runtime_error("state image: checksum mismatch (corrupt or truncated file)");
    if (out_whole_fnv) *out_whole_fnv = fnv64(tail_bytes, root);
    return out;
}

inline Image load(const std::filesystem::path& file, std::string_view expected_layout) {
    std::vector<std::uint8_t> raw;
    checkpoint_io::read(file, raw, checkpoint_io::DirectIo::buffered, false);
    return decode(std::as_bytes(std::span(raw)), expected_layout);
}

inline void save(const std::filesystem::path& file, const Image& image) {
    checkpoint_io::atomic_write(file, encode(image));
}

}  // namespace strix::session::state_image
