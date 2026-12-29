#pragma once

#ifdef _WIN32
#include "strix/models/magi2/magi2_geometry.hpp"

#include <cstddef>
#include <span>
#include <system_error>

#ifndef NOMINMAX
#define NOMINMAX
#define STRIX_MAGI2_RESTORE_MINMAX
#endif
#include <windows.h>
#ifdef STRIX_MAGI2_RESTORE_MINMAX
#undef NOMINMAX
#undef STRIX_MAGI2_RESTORE_MINMAX
#endif

namespace strix::magi2 {

class WinAsyncFile {
public:
    explicit WinAsyncFile(const wchar_t* path)
        : handle_(CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr)) {
        if (handle_ == INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category());
    }
    ~WinAsyncFile() { CloseHandle(handle_); }
    WinAsyncFile(const WinAsyncFile&) = delete;
    WinAsyncFile& operator=(const WinAsyncFile&) = delete;
    HANDLE handle() const { return handle_; }

private:
    HANDLE handle_;
};

// One stable request per staging slot. Source files and destination must
// outlive the operation. Only publish bytes after wait() returns ERROR_SUCCESS.
class WinAsyncReader {
public:
    struct Source {
        const WinAsyncFile& file;
        Bytes offset; // absolute file position, including shard header
    };
    using Sources = std::array<Source, span_bytes.size()>;

    WinAsyncReader() = default;
    WinAsyncReader(const WinAsyncReader&) = delete;
    WinAsyncReader& operator=(const WinAsyncReader&) = delete;
    ~WinAsyncReader() {
        cancel();
        for (auto& op : ops_)
            if (op.hEvent) CloseHandle(op.hEvent);
    }

    // All four reads are issued before waiting. A submission failure drains
    // earlier reads before returning the original Windows error.
    DWORD start(const Sources& sources, std::span<std::byte> dst) {
        if (issued_) return ERROR_BUSY;
        if (dst.size() != slot_bytes) return ERROR_INVALID_PARAMETER;
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            if (sources[i].offset > static_cast<Bytes>(INT64_MAX) - span_bytes[i])
                return ERROR_INVALID_PARAMETER;
            auto& op = ops_[i];
            HANDLE event = op.hEvent;
            if (!event) {
                event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!event) return GetLastError();
            }
            op = {};
            op.hEvent = event;
            op.Offset = static_cast<DWORD>(sources[i].offset);
            op.OffsetHigh = static_cast<DWORD>(sources[i].offset >> 32);
            files_[i] = sources[i].file.handle();
        }
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            if (!ReadFile(files_[i], dst.data() + slot_offsets[i],
                          static_cast<DWORD>(span_bytes[i]), nullptr, &ops_[i])) {
                const DWORD error = GetLastError();
                if (error != ERROR_IO_PENDING) {
                    cancel();
                    return error;
                }
            }
            ++issued_;
        }
        return ERROR_SUCCESS;
    }

    DWORD wait() {
        if (!issued_) return ERROR_INVALID_STATE;
        DWORD error = ERROR_SUCCESS;
        for (std::size_t i = 0; i < issued_; ++i) {
            DWORD count{};
            if (!GetOverlappedResult(files_[i], &ops_[i], &count, TRUE)) {
                if (!error) error = GetLastError();
            } else if (count != span_bytes[i] && !error) {
                error = ERROR_HANDLE_EOF;
            }
        }
        issued_ = 0;
        return error;
    }

    // Cancellation can race successful completion. Always reap every read.
    void cancel() {
        for (std::size_t i = 0; i < issued_; ++i)
            CancelIoEx(files_[i], &ops_[i]);
        if (issued_) wait();
    }

private:
    std::array<OVERLAPPED, span_bytes.size()> ops_{};
    std::array<HANDLE, span_bytes.size()> files_{};
    std::size_t issued_{};
};
} // namespace strix::magi2
#endif
