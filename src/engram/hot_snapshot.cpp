#include "strix/engram/hot_snapshot.hpp"

#include "strix/crc32c.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strix::engram {
namespace {

static_assert(offsetof(SnapshotHeader, magic) == 0x00U);
static_assert(offsetof(SnapshotHeader, version) == 0x08U);
static_assert(offsetof(SnapshotHeader, flags) == 0x0CU);
static_assert(offsetof(SnapshotHeader, table_count) == 0x10U);
static_assert(offsetof(SnapshotHeader, disk_row_bytes) == 0x14U);
static_assert(offsetof(SnapshotHeader, payload_row_bytes) == 0x18U);
static_assert(offsetof(SnapshotHeader, row_scale) == 0x1CU);
static_assert(offsetof(SnapshotHeader, crc_block_shift) == 0x1DU);
static_assert(offsetof(SnapshotHeader, header_bytes) == 0x1EU);
static_assert(offsetof(SnapshotHeader, entry_count) == 0x20U);
static_assert(offsetof(SnapshotHeader, directory_crc32c) == 0x28U);
static_assert(offsetof(SnapshotHeader, reserved0) == 0x2CU);
static_assert(offsetof(SnapshotHeader, model_digest) == 0x30U);

static_assert(offsetof(SnapshotTableDesc, rows) == 0x00U);
static_assert(offsetof(SnapshotTableDesc, layer_ordinal) == 0x08U);
static_assert(offsetof(SnapshotTableDesc, reserved) == 0x0CU);

static_assert(offsetof(SnapshotTrailer, total_file_bytes) == 0x00U);
static_assert(offsetof(SnapshotTrailer, file_crc32c) == 0x08U);
static_assert(offsetof(SnapshotTrailer, end_magic) == 0x0CU);

constexpr std::size_t kIoChunkLimit = std::size_t{64U} << 20U;  // 64 MiB per OS read/write call
constexpr std::size_t kStreamBufBytes = std::size_t{4U} << 20U; // 4 MiB streaming write buffer
constexpr std::size_t kCrcScratchBytes = std::size_t{64U} << 10U;

bool ascii_ieq(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        unsigned char ca = static_cast<unsigned char>(*a);
        unsigned char cb = static_cast<unsigned char>(*b);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

bool is_none_token(const char* value) noexcept {
    return ascii_ieq(value, "none");
}

std::uint64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

std::span<const std::byte> as_const_bytes(const void* p, std::size_t n) noexcept {
    return {static_cast<const std::byte*>(p), n};
}

bool valid_geometry(const SnapshotGeometry& g, std::string& err) {
    if (g.tables.empty() || g.tables.size() > kSnapshotMaxTables) {
        err = "invalid snapshot table_count";
        return false;
    }
    if (g.disk_row_bytes == 0U || g.disk_row_bytes > kSnapshotMaxRowBytes) {
        err = "invalid snapshot disk_row_bytes";
        return false;
    }
    if (g.payload_row_bytes == 0U || g.payload_row_bytes > kSnapshotMaxRowBytes) {
        err = "invalid snapshot payload_row_bytes";
        return false;
    }
    for (const auto& t : g.tables) {
        if (t.rows == 0U) {
            err = "snapshot table has zero rows";
            return false;
        }
    }
    return true;
}

#if defined(_WIN32)
std::string win32_error_text(DWORD code) {
    return "Win32 error " + std::to_string(code);
}

struct WriteFileHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::filesystem::path tmp_path;
    bool committed = false;

    ~WriteFileHandle() { cleanup(); }

    void cleanup() noexcept {
        if (h != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
        if (!committed && !tmp_path.empty()) {
            (void)::DeleteFileW(tmp_path.c_str());
        }
    }

    bool open_new(const std::filesystem::path& path, std::string& err) {
        tmp_path = path;
        h = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0U, nullptr, CREATE_NEW,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileW failed: " + win32_error_text(::GetLastError());
            return false;
        }
        return true;
    }

    bool write_all(const std::uint8_t* data, std::size_t bytes, std::string& err) {
        std::size_t done = 0U;
        while (done < bytes) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - done, kIoChunkLimit));
            DWORD written = 0U;
            if (!::WriteFile(h, data + done, chunk, &written, nullptr) || written == 0U) {
                err = "WriteFile failed: " + win32_error_text(::GetLastError());
                return false;
            }
            done += static_cast<std::size_t>(written);
        }
        return true;
    }

    bool sync_close_and_rename(const std::filesystem::path& dst, std::string& err) {
        if (!::FlushFileBuffers(h)) {
            err = "FlushFileBuffers failed: " + win32_error_text(::GetLastError());
            return false;
        }
        const HANDLE closing = h;
        h = INVALID_HANDLE_VALUE;
        if (!::CloseHandle(closing)) {
            err = "CloseHandle failed: " + win32_error_text(::GetLastError());
            return false;
        }
        if (!::MoveFileExW(tmp_path.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            err = "MoveFileExW failed: " + win32_error_text(::GetLastError());
            return false;
        }
        committed = true;
        return true;
    }
};

struct ReadFileHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::uint64_t size = 0U;

    ~ReadFileHandle() {
        if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
    }

    bool open_existing(const std::filesystem::path& path, bool& missing, std::string& err) {
        missing = false;
        h = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD code = ::GetLastError();
            if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) {
                missing = true;
                return false;
            }
            err = "CreateFileW failed: " + win32_error_text(code);
            return false;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            err = "GetFileSizeEx failed: " + win32_error_text(::GetLastError());
            return false;
        }
        size = static_cast<std::uint64_t>(li.QuadPart);
        return true;
    }

    bool seek_abs(std::uint64_t offset, std::string& err) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(offset);
        if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
            err = "SetFilePointerEx failed: " + win32_error_text(::GetLastError());
            return false;
        }
        return true;
    }

    bool read_exact(std::uint8_t* dst, std::size_t bytes, std::uint64_t& total_read, std::string& err) {
        std::size_t done = 0U;
        while (done < bytes) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - done, kIoChunkLimit));
            DWORD got = 0U;
            if (!::ReadFile(h, dst + done, chunk, &got, nullptr)) {
                err = "ReadFile failed: " + win32_error_text(::GetLastError());
                return false;
            }
            if (got == 0U) {
                err = "unexpected EOF reading snapshot";
                return false;
            }
            done += static_cast<std::size_t>(got);
            total_read += static_cast<std::uint64_t>(got);
        }
        return true;
    }
};
#else
std::string posix_error_text(int code) {
    return std::string(std::strerror(code));
}

struct WriteFileHandle {
    int fd = -1;
    std::filesystem::path tmp_path;
    bool committed = false;

    ~WriteFileHandle() { cleanup(); }

    void cleanup() noexcept {
        if (fd >= 0) {
            (void)::close(fd);
            fd = -1;
        }
        if (!committed && !tmp_path.empty()) {
            (void)::unlink(tmp_path.c_str());
        }
    }

    bool open_new(const std::filesystem::path& path, std::string& err) {
        tmp_path = path;
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) {
            err = "open failed: " + posix_error_text(errno);
            return false;
        }
        return true;
    }

    bool write_all(const std::uint8_t* data, std::size_t bytes, std::string& err) {
        std::size_t done = 0U;
        while (done < bytes) {
            const std::size_t chunk = std::min<std::size_t>(bytes - done, kIoChunkLimit);
            const ssize_t n = ::write(fd, data + done, chunk);
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "write failed: " + posix_error_text(errno);
                return false;
            }
            if (n == 0) {
                err = "write returned 0 bytes";
                return false;
            }
            done += static_cast<std::size_t>(n);
        }
        return true;
    }

    bool sync_close_and_rename(const std::filesystem::path& dst, std::string& err) {
        while (::fsync(fd) != 0) {
            if (errno == EINTR) continue;
            err = "fsync failed: " + posix_error_text(errno);
            return false;
        }
        const int closing = fd;
        fd = -1;
        if (::close(closing) != 0) {
            err = "close failed: " + posix_error_text(errno);
            return false;
        }
        if (::rename(tmp_path.c_str(), dst.c_str()) != 0) {
            err = "rename failed: " + posix_error_text(errno);
            return false;
        }
        committed = true;
        // Best-effort parent directory fsync for crash-safe publish on ext4/XFS/btrfs.
        std::filesystem::path parent = dst.parent_path();
        if (parent.empty()) parent = ".";
        const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            (void)::close(dfd);
        }
        return true;
    }
};

struct ReadFileHandle {
    int fd = -1;
    std::uint64_t size = 0U;

    ~ReadFileHandle() {
        if (fd >= 0) (void)::close(fd);
    }

    bool open_existing(const std::filesystem::path& path, bool& missing, std::string& err) {
        missing = false;
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (errno == ENOENT) {
                missing = true;
                return false;
            }
            err = "open failed: " + posix_error_text(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            err = "fstat failed: " + posix_error_text(errno);
            return false;
        }
        size = static_cast<std::uint64_t>(st.st_size);
        return true;
    }

    bool seek_abs(std::uint64_t offset, std::string& err) {
        if (::lseek(fd, static_cast<off_t>(offset), SEEK_SET) == static_cast<off_t>(-1)) {
            err = "lseek failed: " + posix_error_text(errno);
            return false;
        }
        return true;
    }

    bool read_exact(std::uint8_t* dst, std::size_t bytes, std::uint64_t& total_read, std::string& err) {
        std::size_t done = 0U;
        while (done < bytes) {
            const std::size_t chunk = std::min<std::size_t>(bytes - done, kIoChunkLimit);
            const ssize_t n = ::read(fd, dst + done, chunk);
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "read failed: " + posix_error_text(errno);
                return false;
            }
            if (n == 0) {
                err = "unexpected EOF reading snapshot";
                return false;
            }
            done += static_cast<std::size_t>(n);
            total_read += static_cast<std::uint64_t>(n);
        }
        return true;
    }
};
#endif

struct BufferedCrcWriter {
    WriteFileHandle& file;
    std::vector<std::uint8_t> buf;
    std::size_t pos = 0U;
    std::uint32_t raw_crc = 0xFFFFFFFFU;
    std::uint64_t bytes_written = 0U;

    explicit BufferedCrcWriter(WriteFileHandle& f) : file(f), buf(kStreamBufBytes) {}

    bool flush(std::string& err) {
        if (pos == 0U) return true;
        if (!file.write_all(buf.data(), pos, err)) return false;
        bytes_written += static_cast<std::uint64_t>(pos);
        pos = 0U;
        return true;
    }

    bool append(const void* src, std::size_t n, bool update_crc, std::string& err) {
        if (n == 0U) return true;
        const auto* p = static_cast<const std::uint8_t*>(src);
        if (update_crc) {
            raw_crc = ::strix::crc32c::update(raw_crc, as_const_bytes(p, n));
        }
        std::size_t rem = n;
        while (rem > 0U) {
            const std::size_t space = buf.size() - pos;
            if (space == 0U) {
                if (!flush(err)) return false;
                continue;
            }
            if (pos == 0U && rem >= buf.size()) {
                if (!file.write_all(p, rem, err)) return false;
                bytes_written += static_cast<std::uint64_t>(rem);
                return true;
            }
            const std::size_t take = std::min<std::size_t>(rem, space);
            std::memcpy(buf.data() + pos, p, take);
            pos += take;
            p += take;
            rem -= take;
        }
        return true;
    }
};

}  // namespace

SnapshotLayout compute_snapshot_layout(std::uint32_t table_count, std::uint64_t entry_count,
                                       std::uint32_t payload_row_bytes, std::uint8_t crc_block_shift) noexcept {
    SnapshotLayout l{};
    const std::uint64_t block_rows = std::uint64_t{1} << crc_block_shift;
    l.tables_offset = 64ULL;
    l.keys_offset = l.tables_offset + static_cast<std::uint64_t>(table_count) * sizeof(SnapshotTableDesc);
    l.block_crcs_offset = l.keys_offset + entry_count * sizeof(std::uint64_t);
    l.block_count = entry_count == 0ULL ? 0ULL : ((entry_count + block_rows - 1ULL) >> crc_block_shift);
    l.directory_end = l.block_crcs_offset + l.block_count * sizeof(std::uint32_t);
    l.payload_offset = (l.directory_end + 63ULL) & ~63ULL;
    l.payload_bytes = entry_count * static_cast<std::uint64_t>(payload_row_bytes);
    l.payload_end = l.payload_offset + l.payload_bytes;
    l.trailer_offset = (l.payload_end + 7ULL) & ~7ULL;
    l.total_file_bytes = l.trailer_offset + sizeof(SnapshotTrailer);
    return l;
}

std::uint64_t snapshot_max_entries_for_budget(std::uint64_t max_bytes, std::uint32_t table_count,
                                              std::uint32_t payload_row_bytes,
                                              std::uint8_t crc_block_shift) noexcept {
    if (max_bytes == 0ULL || table_count == 0U || table_count > kSnapshotMaxTables ||
        payload_row_bytes == 0U || payload_row_bytes > kSnapshotMaxRowBytes ||
        crc_block_shift != kSnapshotCrcBlockShift) {
        return 0ULL;
    }
    const std::uint64_t min_empty =
        compute_snapshot_layout(table_count, 0ULL, payload_row_bytes, crc_block_shift).total_file_bytes;
    if (max_bytes < min_empty) return 0ULL;

    const std::uint64_t per_row_min = 8ULL + static_cast<std::uint64_t>(payload_row_bytes);
    std::uint64_t hi = std::min<std::uint64_t>(kSnapshotMaxEntries, max_bytes / per_row_min);
    std::uint64_t lo = 0ULL;
    while (lo < hi) {
        const std::uint64_t mid = lo + (hi - lo + 1ULL) / 2ULL;
        const auto layout = compute_snapshot_layout(table_count, mid, payload_row_bytes, crc_block_shift);
        if (layout.total_file_bytes <= max_bytes) lo = mid;
        else hi = mid - 1ULL;
    }
    return lo;
}

SnapshotOptions resolve_snapshot_options(std::uint64_t cache_budget_bytes, const SnapshotOptions* base) {
    SnapshotOptions out{};
    if (base != nullptr) out = *base;

    const char* unified = ::strix::envcfg::text("STRIX_ENGRAM_SNAPSHOT");
    const char* load_ov = ::strix::envcfg::text("STRIX_ENGRAM_SNAPSHOT_LOAD");
    const char* save_ov = ::strix::envcfg::text("STRIX_ENGRAM_SNAPSHOT_SAVE");

    const std::uint64_t fallback_mib =
        (base != nullptr) ? std::min<std::uint64_t>(base->max_bytes >> 20U, kSnapshotMaxAllowedMiB)
                          : kSnapshotDefaultMaxMiB;
    const char* max_raw = ::strix::envcfg::lookup_unrecorded("STRIX_ENGRAM_SNAPSHOT_MAX_MIB");
    const bool has_max_env = max_raw != nullptr && max_raw[0] != '\0';
    const std::uint64_t env_mib = ::strix::envcfg::number<std::uint64_t>(
        "STRIX_ENGRAM_SNAPSHOT_MAX_MIB", fallback_mib, 0ULL, kSnapshotMaxAllowedMiB);
    if (has_max_env || base == nullptr) {
        out.max_bytes = env_mib << 20U;
    }

    if (unified != nullptr && unified[0] != '\0') {
        if (is_none_token(unified)) {
            out.load_path.clear();
            out.save_path.clear();
        } else {
            out.load_path = std::filesystem::path(unified);
            out.save_path = std::filesystem::path(unified);
        }
    }
    if (load_ov != nullptr && load_ov[0] != '\0') {
        if (is_none_token(load_ov)) out.load_path.clear();
        else out.load_path = std::filesystem::path(load_ov);
    }
    if (save_ov != nullptr && save_ov[0] != '\0') {
        if (is_none_token(save_ov)) out.save_path.clear();
        else out.save_path = std::filesystem::path(save_ov);
    }

    if (out.max_bytes == 0ULL) {
        out.load_path.clear();
        out.save_path.clear();
    } else if (cache_budget_bytes != 0ULL) {
        out.max_bytes = std::min<std::uint64_t>(out.max_bytes, cache_budget_bytes);
    }
    return out;
}

SnapshotSaveResult write_hot_snapshot(const std::filesystem::path& dst,
                                      const SnapshotGeometry& geometry,
                                      std::span<const SnapshotWinner> sorted_winners,
                                      const std::uint8_t* payload_slab,
                                      std::size_t payload_slab_slots) noexcept {
    SnapshotSaveResult res{};
    try {
        if (dst.empty()) {
            res.error = "empty snapshot destination path";
            return res;
        }
        if (!valid_geometry(geometry, res.error)) return res;
        const std::uint64_t entry_count = static_cast<std::uint64_t>(sorted_winners.size());
        if (entry_count > kSnapshotMaxEntries) {
            res.error = "snapshot entry_count exceeds maximum";
            return res;
        }
        if (entry_count != 0ULL && payload_slab == nullptr) {
            res.error = "null payload slab for non-empty snapshot";
            return res;
        }
        const std::uint32_t table_count = static_cast<std::uint32_t>(geometry.tables.size());
        for (const auto& w : sorted_winners) {
            const std::uint8_t tbl = unpack_snapshot_table(w.packed_key);
            const std::uint64_t row = unpack_snapshot_row(w.packed_key);
            if (tbl >= table_count || row >= geometry.tables[tbl].rows || w.slot >= payload_slab_slots) {
                res.error = "snapshot winner key or slot out of range";
                return res;
            }
        }

        const auto layout = compute_snapshot_layout(table_count, entry_count, geometry.payload_row_bytes);

        // Build directory buffer [0, payload_offset) (zero-initialized so trailing 0..63 B pad is zero).
        std::vector<std::uint8_t> dir(static_cast<std::size_t>(layout.payload_offset), 0U);
        SnapshotHeader hdr{};
        std::memcpy(hdr.magic, kSnapshotMagic.data(), sizeof(hdr.magic));
        hdr.version = kSnapshotVersion;
        hdr.flags = geometry.model_digest.has_value() ? kSnapshotFlagHasModelDigest : 0U;
        hdr.table_count = table_count;
        hdr.disk_row_bytes = geometry.disk_row_bytes;
        hdr.payload_row_bytes = geometry.payload_row_bytes;
        hdr.row_scale = static_cast<std::uint8_t>(geometry.row_scale);
        hdr.crc_block_shift = kSnapshotCrcBlockShift;
        hdr.header_bytes = static_cast<std::uint16_t>(sizeof(SnapshotHeader));
        hdr.entry_count = entry_count;
        hdr.directory_crc32c = 0U;
        hdr.reserved0 = 0U;
        if (geometry.model_digest.has_value()) {
            std::memcpy(hdr.model_digest, geometry.model_digest->data(), sizeof(hdr.model_digest));
        }

        std::memcpy(dir.data(), &hdr, sizeof(hdr));
        for (std::uint32_t t = 0U; t < table_count; ++t) {
            SnapshotTableDesc td{};
            td.rows = geometry.tables[t].rows;
            td.layer_ordinal = geometry.tables[t].layer_ordinal;
            td.reserved = 0U;
            std::memcpy(dir.data() + static_cast<std::size_t>(layout.tables_offset) +
                            static_cast<std::size_t>(t) * sizeof(SnapshotTableDesc),
                        &td, sizeof(td));
        }
        for (std::size_t i = 0U; i < sorted_winners.size(); ++i) {
            const std::uint64_t pk = sorted_winners[i].packed_key;
            std::memcpy(dir.data() + static_cast<std::size_t>(layout.keys_offset) + i * sizeof(std::uint64_t),
                        &pk, sizeof(pk));
        }

        // Compute per-16K-row block_crc32c[B] directly from payload_slab using a 64 KiB gather buffer
        // so strix::crc32c::update hits its AVX-512 / parallel fast path.
        const std::size_t row_bytes = static_cast<std::size_t>(geometry.payload_row_bytes);
        if (layout.block_count != 0ULL) {
            std::vector<std::uint8_t> scratch;
            scratch.reserve(kCrcScratchBytes);
            for (std::uint64_t b = 0ULL; b < layout.block_count; ++b) {
                const std::size_t r0 = static_cast<std::size_t>(b << kSnapshotCrcBlockShift);
                const std::size_t r1 =
                    static_cast<std::size_t>(std::min<std::uint64_t>(entry_count, (b + 1ULL) << kSnapshotCrcBlockShift));
                std::uint32_t raw_blk_crc = 0xFFFFFFFFU;
                scratch.clear();
                for (std::size_t r = r0; r < r1; ++r) {
                    const std::uint8_t* src = payload_slab + static_cast<std::size_t>(sorted_winners[r].slot) * row_bytes;
                    if (scratch.size() + row_bytes > kCrcScratchBytes) {
                        raw_blk_crc = ::strix::crc32c::update(raw_blk_crc, as_const_bytes(scratch.data(), scratch.size()));
                        scratch.clear();
                    }
                    scratch.insert(scratch.end(), src, src + row_bytes);
                }
                if (!scratch.empty()) {
                    raw_blk_crc = ::strix::crc32c::update(raw_blk_crc, as_const_bytes(scratch.data(), scratch.size()));
                }
                const std::uint32_t blk_crc = ~raw_blk_crc;
                std::memcpy(dir.data() + static_cast<std::size_t>(layout.block_crcs_offset) +
                                static_cast<std::size_t>(b) * sizeof(std::uint32_t),
                            &blk_crc, sizeof(blk_crc));
            }
        }

        // Directory CRC32C covers [0, payload_offset) with bytes [0x28..0x2B] zeroed.
        hdr.directory_crc32c = ::strix::crc32c::compute(as_const_bytes(dir.data(), dir.size()));
        std::memcpy(dir.data() + offsetof(SnapshotHeader, directory_crc32c),
                    &hdr.directory_crc32c, sizeof(hdr.directory_crc32c));

        static std::atomic<std::uint64_t> tmp_seq{0U};
        const std::uint64_t seq_id = tmp_seq.fetch_add(1U, std::memory_order_relaxed);
        std::filesystem::path tmp_path = dst;
        tmp_path += ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq_id);

        WriteFileHandle fh;
        if (!fh.open_new(tmp_path, res.error)) return res;

        BufferedCrcWriter writer(fh);
        if (!writer.append(dir.data(), dir.size(), true, res.error)) return res;

        // Release directory vector before streaming payloads to keep peak RAM low.
        dir.clear();
        dir.shrink_to_fit();

        for (const auto& w : sorted_winners) {
            const std::uint8_t* src = payload_slab + static_cast<std::size_t>(w.slot) * row_bytes;
            if (!writer.append(src, row_bytes, true, res.error)) return res;
        }

        const std::size_t pad_bytes = static_cast<std::size_t>(layout.trailer_offset - layout.payload_end);
        if (pad_bytes != 0U) {
            const std::array<std::uint8_t, 8> zeros{};
            if (!writer.append(zeros.data(), pad_bytes, true, res.error)) return res;
        }

        SnapshotTrailer trailer{};
        trailer.total_file_bytes = layout.total_file_bytes;
        if (!writer.append(&trailer.total_file_bytes, sizeof(trailer.total_file_bytes), true, res.error)) return res;
        trailer.file_crc32c = ~writer.raw_crc;
        trailer.end_magic = kSnapshotEndMagic;
        if (!writer.append(&trailer.file_crc32c, sizeof(trailer.file_crc32c), false, res.error)) return res;
        if (!writer.append(&trailer.end_magic, sizeof(trailer.end_magic), false, res.error)) return res;
        if (!writer.flush(res.error)) return res;

        if (!fh.sync_close_and_rename(dst, res.error)) return res;

        res.ok = true;
        res.saved_entries = entry_count;
        res.bytes_written = writer.bytes_written;
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        return res;
    } catch (...) {
        res.ok = false;
        res.error = "unknown exception writing hot snapshot";
        return res;
    }
}

SnapshotLoadResult read_hot_snapshot(const std::filesystem::path& src,
                                     const SnapshotGeometry& geometry,
                                     std::uint64_t cache_capacity,
                                     std::uint64_t max_bytes,
                                     SnapshotPrepareFn prepare,
                                     void* prepare_ctx) noexcept {
    SnapshotLoadResult res{};
    try {
        if (src.empty() || cache_capacity == 0ULL || max_bytes == 0ULL) {
            res.error = "snapshot load disabled";
            return res;
        }
        if (!valid_geometry(geometry, res.error)) return res;

        ReadFileHandle fh;
        if (!fh.open_existing(src, res.missing, res.error)) return res;

        if (fh.size < sizeof(SnapshotHeader) + sizeof(SnapshotTrailer) || (fh.size % 8ULL) != 0ULL) {
            res.error = "snapshot file size invalid or unaligned";
            return res;
        }

        SnapshotHeader hdr{};
        if (!fh.read_exact(reinterpret_cast<std::uint8_t*>(&hdr), sizeof(hdr), res.bytes_read, res.error)) return res;

        SnapshotTrailer trailer{};
        if (!fh.seek_abs(fh.size - sizeof(trailer), res.error)) return res;
        if (!fh.read_exact(reinterpret_cast<std::uint8_t*>(&trailer), sizeof(trailer), res.bytes_read, res.error)) {
            return res;
        }

        if (std::memcmp(hdr.magic, kSnapshotMagic.data(), sizeof(hdr.magic)) != 0) {
            res.error = "snapshot header magic mismatch";
            return res;
        }
        if (hdr.version != kSnapshotVersion) {
            res.error = "unsupported snapshot version";
            return res;
        }
        if ((hdr.flags & ~kSnapshotFlagHasModelDigest) != 0U) {
            res.error = "unknown snapshot flags";
            return res;
        }
        if (hdr.header_bytes != sizeof(SnapshotHeader)) {
            res.error = "unexpected snapshot header_bytes";
            return res;
        }
        if (hdr.crc_block_shift != kSnapshotCrcBlockShift) {
            res.error = "unsupported snapshot crc_block_shift";
            return res;
        }
        if (hdr.reserved0 != 0U) {
            res.error = "non-zero snapshot reserved0";
            return res;
        }
        if ((hdr.flags & kSnapshotFlagHasModelDigest) == 0U) {
            for (const auto b : hdr.model_digest) {
                if (b != 0U) {
                    res.error = "non-zero model_digest without flag";
                    return res;
                }
            }
        } else if (geometry.model_digest.has_value()) {
            if (std::memcmp(hdr.model_digest, geometry.model_digest->data(), sizeof(hdr.model_digest)) != 0) {
                res.error = "snapshot model_digest mismatch";
                return res;
            }
        }
        if (trailer.end_magic != kSnapshotEndMagic) {
            res.error = "snapshot trailer end_magic mismatch";
            return res;
        }
        if (trailer.total_file_bytes != fh.size) {
            res.error = "snapshot trailer total_file_bytes mismatch";
            return res;
        }
        if (hdr.table_count == 0U || hdr.table_count > kSnapshotMaxTables ||
            hdr.table_count != static_cast<std::uint32_t>(geometry.tables.size())) {
            res.error = "snapshot table_count mismatch";
            return res;
        }
        if (hdr.disk_row_bytes != geometry.disk_row_bytes ||
            hdr.payload_row_bytes != geometry.payload_row_bytes ||
            hdr.row_scale != static_cast<std::uint8_t>(geometry.row_scale)) {
            res.error = "snapshot row format mismatch";
            return res;
        }
        if (hdr.entry_count > kSnapshotMaxEntries) {
            res.error = "snapshot entry_count exceeds limit";
            return res;
        }

        const auto layout = compute_snapshot_layout(hdr.table_count, hdr.entry_count, hdr.payload_row_bytes,
                                                    hdr.crc_block_shift);
        if (layout.total_file_bytes != fh.size) {
            res.error = "snapshot section layout does not match file size";
            return res;
        }

        // Read full directory [0, payload_offset) and authenticate directory_crc32c.
        std::vector<std::uint8_t> dir(static_cast<std::size_t>(layout.payload_offset));
        std::memcpy(dir.data(), &hdr, sizeof(hdr));
        if (layout.payload_offset > sizeof(hdr)) {
            if (!fh.seek_abs(sizeof(hdr), res.error)) return res;
            if (!fh.read_exact(dir.data() + sizeof(hdr),
                               static_cast<std::size_t>(layout.payload_offset - sizeof(hdr)),
                               res.bytes_read, res.error)) {
                return res;
            }
        }

        const std::uint32_t expected_dir_crc = hdr.directory_crc32c;
        std::memset(dir.data() + offsetof(SnapshotHeader, directory_crc32c), 0, sizeof(hdr.directory_crc32c));
        const std::uint32_t actual_dir_crc = ::strix::crc32c::compute(as_const_bytes(dir.data(), dir.size()));
        if (actual_dir_crc != expected_dir_crc) {
            res.error = "snapshot directory_crc32c mismatch";
            return res;
        }
        // Restore original header bytes for full-file CRC when M == entry_count.
        std::memcpy(dir.data() + offsetof(SnapshotHeader, directory_crc32c),
                    &expected_dir_crc, sizeof(expected_dir_crc));

        // Verify per-table geometry descriptors.
        for (std::uint32_t t = 0U; t < hdr.table_count; ++t) {
            SnapshotTableDesc td{};
            std::memcpy(&td,
                        dir.data() + static_cast<std::size_t>(layout.tables_offset) +
                            static_cast<std::size_t>(t) * sizeof(SnapshotTableDesc),
                        sizeof(td));
            if (td.reserved != 0U) {
                res.error = "non-zero snapshot table reserved field";
                return res;
            }
            if (td.rows != geometry.tables[t].rows) {
                res.error = "snapshot table row count mismatch";
                return res;
            }
            if (td.layer_ordinal != kSnapshotWildcardLayer &&
                geometry.tables[t].layer_ordinal != kSnapshotWildcardLayer &&
                td.layer_ordinal != geometry.tables[t].layer_ordinal) {
                res.error = "snapshot table layer_ordinal mismatch";
                return res;
            }
        }

        res.file_entries = hdr.entry_count;
        const std::uint64_t max_from_budget =
            snapshot_max_entries_for_budget(max_bytes, hdr.table_count, hdr.payload_row_bytes, hdr.crc_block_shift);
        const std::uint64_t load_count =
            std::min<std::uint64_t>({hdr.entry_count, cache_capacity, max_from_budget});

        const bool verify_full_file_crc = (load_count == hdr.entry_count);
        std::uint32_t raw_file_crc = 0xFFFFFFFFU;
        if (verify_full_file_crc) {
            raw_file_crc = ::strix::crc32c::update(raw_file_crc, as_const_bytes(dir.data(), dir.size()));
        }

        if (load_count == 0ULL) {
            if (verify_full_file_crc) {
                const std::size_t pad_bytes = static_cast<std::size_t>(layout.trailer_offset - layout.payload_end);
                if (pad_bytes != 0U) {
                    std::array<std::uint8_t, 8> pad{};
                    if (!fh.seek_abs(layout.payload_end, res.error)) return res;
                    if (!fh.read_exact(pad.data(), pad_bytes, res.bytes_read, res.error)) return res;
                    raw_file_crc = ::strix::crc32c::update(raw_file_crc, as_const_bytes(pad.data(), pad_bytes));
                }
                raw_file_crc = ::strix::crc32c::update(
                    raw_file_crc, as_const_bytes(&trailer.total_file_bytes, sizeof(trailer.total_file_bytes)));
                if (~raw_file_crc != trailer.file_crc32c) {
                    res.error = "snapshot trailer file_crc32c mismatch";
                    return res;
                }
            }
            res.ok = true;
            res.loaded_entries = 0ULL;
            return res;
        }

        if (prepare == nullptr) {
            res.error = "null snapshot prepare callback";
            return res;
        }

        // Extract and validate all M keys before touching the caller's payload slab.
        std::vector<std::uint64_t> keys(static_cast<std::size_t>(load_count));
        std::memcpy(keys.data(),
                    dir.data() + static_cast<std::size_t>(layout.keys_offset),
                    keys.size() * sizeof(std::uint64_t));
        for (const std::uint64_t pk : keys) {
            const std::uint8_t tbl = unpack_snapshot_table(pk);
            const std::uint64_t row = unpack_snapshot_row(pk);
            if (tbl >= hdr.table_count || row >= geometry.tables[tbl].rows) {
                res.error = "snapshot key (table, row) out of range";
                return res;
            }
        }

        // Copy only the block CRCs covering [0, load_count) and release the directory buffer.
        const std::uint64_t loaded_blocks =
            (load_count + kSnapshotCrcBlockRows - 1ULL) >> kSnapshotCrcBlockShift;
        std::vector<std::uint32_t> block_crcs(static_cast<std::size_t>(loaded_blocks));
        std::memcpy(block_crcs.data(),
                    dir.data() + static_cast<std::size_t>(layout.block_crcs_offset),
                    block_crcs.size() * sizeof(std::uint32_t));
        dir.clear();
        dir.shrink_to_fit();

        std::uint8_t* const slab = prepare(prepare_ctx, keys);
        if (slab == nullptr) {
            res.error = "snapshot keys rejected by cache (duplicate or invalid key)";
            return res;
        }

        // Zero-copy stream payload blocks [0, load_count) directly into `slab` with per-block CRC32C checks.
        if (!fh.seek_abs(layout.payload_offset, res.error)) return res;
        const std::size_t row_bytes = static_cast<std::size_t>(hdr.payload_row_bytes);
        std::vector<std::uint8_t> partial_tail;
        for (std::uint64_t b = 0ULL; b < loaded_blocks; ++b) {
            const std::uint64_t r0 = b << kSnapshotCrcBlockShift;
            const std::uint64_t r_load_end =
                std::min<std::uint64_t>(load_count, (b + 1ULL) << kSnapshotCrcBlockShift);
            const std::uint64_t r_block_end =
                std::min<std::uint64_t>(hdr.entry_count, (b + 1ULL) << kSnapshotCrcBlockShift);

            std::uint8_t* const dst = slab + static_cast<std::size_t>(r0) * row_bytes;
            const std::size_t load_bytes = static_cast<std::size_t>(r_load_end - r0) * row_bytes;
            if (!fh.read_exact(dst, load_bytes, res.bytes_read, res.error)) return res;

            std::uint32_t raw_blk_crc = ::strix::crc32c::update(0xFFFFFFFFU, as_const_bytes(dst, load_bytes));
            if (r_load_end < r_block_end) {
                const std::size_t tail_bytes = static_cast<std::size_t>(r_block_end - r_load_end) * row_bytes;
                partial_tail.resize(tail_bytes);
                if (!fh.read_exact(partial_tail.data(), tail_bytes, res.bytes_read, res.error)) return res;
                raw_blk_crc =
                    ::strix::crc32c::update(raw_blk_crc, as_const_bytes(partial_tail.data(), partial_tail.size()));
            }
            if (~raw_blk_crc != block_crcs[static_cast<std::size_t>(b)]) {
                res.error = "snapshot payload block CRC32C mismatch";
                return res;
            }
            if (verify_full_file_crc) {
                raw_file_crc = ::strix::crc32c::update(raw_file_crc, as_const_bytes(dst, load_bytes));
            }
        }

        if (verify_full_file_crc) {
            const std::size_t pad_bytes = static_cast<std::size_t>(layout.trailer_offset - layout.payload_end);
            if (pad_bytes != 0U) {
                std::array<std::uint8_t, 8> pad{};
                if (!fh.read_exact(pad.data(), pad_bytes, res.bytes_read, res.error)) return res;
                raw_file_crc = ::strix::crc32c::update(raw_file_crc, as_const_bytes(pad.data(), pad_bytes));
            }
            raw_file_crc = ::strix::crc32c::update(
                raw_file_crc, as_const_bytes(&trailer.total_file_bytes, sizeof(trailer.total_file_bytes)));
            if (~raw_file_crc != trailer.file_crc32c) {
                res.error = "snapshot trailer file_crc32c mismatch";
                return res;
            }
        }

        res.ok = true;
        res.loaded_entries = load_count;
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        return res;
    } catch (...) {
        res.ok = false;
        res.error = "unknown exception reading hot snapshot";
        return res;
    }
}

}  // namespace strix::engram
