#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace strix::h3::io {
// Minimal PNG writer (RGB8, zlib stream of stored deflate blocks: no compression library needed).
inline std::uint32_t crc32_png(const unsigned char* p, std::size_t n, std::uint32_t c = 0xffffffffU) {
    static std::uint32_t tab[256];
    static bool init = false;
    if (!init) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t v = i;
            for (int k = 0; k < 8; ++k) v = (v & 1U) ? 0xedb88320U ^ (v >> 1U) : v >> 1U;
            tab[i] = v;
        }
        init = true;
    }
    for (std::size_t i = 0; i < n; ++i) c = tab[(c ^ p[i]) & 0xffU] ^ (c >> 8U);
    return c;
}
inline void adler32_update(std::uint32_t& a1, std::uint32_t& a2, const unsigned char* p, std::size_t n) {
    // 5552 is the largest block size guaranteed not to overflow uint32_t before modulo 65521.
    constexpr std::size_t kNMax = 5552;
    while (n > 0) {
        const std::size_t chunk = std::min(n, kNMax);
        for (std::size_t i = 0; i < chunk; ++i) {
            a1 += p[i];
            a2 += a1;
        }
        a1 %= 65521U;
        a2 %= 65521U;
        p += chunk;
        n -= chunk;
    }
}
inline void write_png(const std::filesystem::path& path, const std::uint8_t* rgb, int w, int h) {
    const auto stride = static_cast<std::size_t>(w) * 3;
    const auto row_bytes = stride + 1;
    const auto raw_size = static_cast<std::size_t>(h) * row_bytes;
    constexpr std::size_t kDeflateMax = 65535;
    const std::size_t num_blocks = raw_size == 0 ? 1 : (raw_size + kDeflateMax - 1) / kDeflateMax;
    const std::size_t idat_len = 2 + num_blocks * 5 + raw_size + 4;

    std::ofstream f(path, std::ios::binary);
    auto be32 = [&](std::uint32_t v) {
        const unsigned char b[4] = {static_cast<unsigned char>(v >> 24U), static_cast<unsigned char>(v >> 16U),
            static_cast<unsigned char>(v >> 8U), static_cast<unsigned char>(v)};
        f.write(reinterpret_cast<const char*>(b), 4);
    };
    auto write_chunk = [&](const char* type, const unsigned char* d, std::size_t len) {
        be32(static_cast<std::uint32_t>(len));
        const auto* t = reinterpret_cast<const unsigned char*>(type);
        std::uint32_t crc = crc32_png(t, 4);
        f.write(type, 4);
        if (len > 0) {
            f.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(len));
            crc = crc32_png(d, len, crc);
        }
        be32(crc ^ 0xffffffffU);
    };

    f.write("\x89PNG\r\n\x1a\n", 8);
    unsigned char ihdr[13] = {};
    for (int k = 0; k < 4; ++k) {
        ihdr[static_cast<std::size_t>(k)] = static_cast<unsigned char>(static_cast<std::uint32_t>(w) >> (8 * (3 - k)));
        ihdr[static_cast<std::size_t>(4 + k)] = static_cast<unsigned char>(static_cast<std::uint32_t>(h) >> (8 * (3 - k)));
    }
    ihdr[8] = 8;
    ihdr[9] = 2;
    write_chunk("IHDR", ihdr, sizeof(ihdr));

    // Stream IDAT directly with bounded 64 KiB batch buffer (byte-identical to buffered writer).
    be32(static_cast<std::uint32_t>(idat_len));
    std::uint32_t crc = crc32_png(reinterpret_cast<const unsigned char*>("IDAT"), 4);
    f.write("IDAT", 4);

    constexpr std::size_t kBufCap = 65536;
    std::vector<unsigned char> buf;
    buf.reserve(kBufCap);
    auto flush_buf = [&]() {
        if (buf.empty()) return;
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        crc = crc32_png(buf.data(), buf.size(), crc);
        buf.clear();
    };
    auto emit_bytes = [&](const unsigned char* p, std::size_t n) {
        while (n > 0) {
            if (buf.size() == kBufCap) flush_buf();
            const std::size_t take = std::min(n, kBufCap - buf.size());
            buf.insert(buf.end(), p, p + take);
            p += take;
            n -= take;
        }
    };

    const unsigned char zhdr[2] = {0x78, 0x01};
    emit_bytes(zhdr, 2);

    std::uint32_t a1 = 1, a2 = 0;
    const unsigned char filter0 = 0;
    if (raw_size == 0) {
        const unsigned char empty_blk[5] = {1, 0, 0, 0xff, 0xff};
        emit_bytes(empty_blk, 5);
    } else {
        std::size_t off = 0;
        std::size_t blk_rem = 0;
        auto start_block = [&]() {
            const std::size_t n = std::min(kDeflateMax, raw_size - off);
            const unsigned char hdr[5] = {
                static_cast<unsigned char>(off + n >= raw_size ? 1 : 0),
                static_cast<unsigned char>(n & 0xffU),
                static_cast<unsigned char>(n >> 8U),
                static_cast<unsigned char>(~n & 0xffU),
                static_cast<unsigned char>((~n >> 8U) & 0xffU),
            };
            emit_bytes(hdr, 5);
            blk_rem = n;
        };
        auto emit_raw = [&](const unsigned char* p, std::size_t n) {
            adler32_update(a1, a2, p, n);
            while (n > 0) {
                if (blk_rem == 0) start_block();
                const std::size_t take = std::min(n, blk_rem);
                emit_bytes(p, take);
                p += take;
                n -= take;
                off += take;
                blk_rem -= take;
            }
        };
        for (int y = 0; y < h; ++y) {
            emit_raw(&filter0, 1);
            emit_raw(rgb + static_cast<std::size_t>(y) * stride, stride);
        }
    }

    const std::uint32_t ad = (a2 << 16U) | a1;
    const unsigned char ad_bytes[4] = {
        static_cast<unsigned char>(ad >> 24U),
        static_cast<unsigned char>(ad >> 16U),
        static_cast<unsigned char>(ad >> 8U),
        static_cast<unsigned char>(ad),
    };
    emit_bytes(ad_bytes, 4);
    flush_buf();
    be32(crc ^ 0xffffffffU);

    write_chunk("IEND", nullptr, 0);
    f.flush();
    if (!f) throw std::runtime_error("write " + path.string());
}

}
