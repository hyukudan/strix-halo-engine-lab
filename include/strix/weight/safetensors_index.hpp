#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strix::weight::st_index
{
namespace fs = std::filesystem;
// Metadata inspection only. File size cannot establish payload integrity.
using U = std::uint64_t;
inline void require(bool ok, const std::string &msg = "invalid JSON")
{
    if (!ok)
        throw std::runtime_error(msg);
}
struct Json
{
    char kind{};
    std::string value;
    std::map<std::string, Json> fields;
    std::vector<Json> items;
    const Json &at(const std::string &key) const
    {
        require(fields.contains(key), "missing " + key);
        return fields.at(key);
    }
    std::string str() const
    {
        require(kind == '"', "expected string");
        return value;
    }
    U number() const
    {
        U n{};
        auto end = value.data() + value.size();
        auto r = std::from_chars(value.data(), end, n);
        require(kind == 'n' && r.ec == std::errc{} && r.ptr == end, "expected unsigned integer");
        return n;
    }
};
class Parser
{
    std::string_view s;
    char pop()
    {
        require(!s.empty(), "truncated JSON");
        char c = s.front();
        s.remove_prefix(1);
        return c;
    }
    bool take(char c)
    {
        while (!s.empty() && std::string_view(" \t\r\n").find(s.front()) != s.npos)
            pop();
        if (s.empty() || s.front() != c)
            return false;
        pop();
        return true;
    }
    unsigned hex()
    {
        unsigned n = 0;
        for (int i = 0; i < 4; i++)
        {
            char c = pop();
            auto d = std::string_view("0123456789abcdefABCDEF").find(c);
            require(d != s.npos);
            n = n * 16 + unsigned(d >= 16 ? d - 6 : d);
        }
        return n;
    }
    std::string string()
    {
        require(take('"'));
        std::string out;
        for (;;)
        {
            char c = pop();
            if (c == '"')
                return out;
            require(static_cast<unsigned char>(c) >= 32);
            if (c != '\\')
            {
                out += c;
                continue;
            }
            c = pop();
            if (c != 'u')
            {
                auto i = std::string_view("\"\\/bfnrt").find(c);
                require(i != s.npos);
                out += "\"\\/\b\f\n\r\t"[i];
                continue;
            }
            unsigned u = hex();
            if (u >= 0xd800 && u <= 0xdbff)
            {
                require(pop() == '\\' && pop() == 'u');
                unsigned v = hex();
                require(v >= 0xdc00 && v <= 0xdfff);
                u = 65536 + 1024 * (u - 0xd800) + v - 0xdc00;
            }
            require(u < 0xd800 || u > 0xdfff);
            if (u < 128)
                out += char(u);
            else
            {
                if (u >= 65536)
                {
                    out += char(240 | (u >> 18));
                    out += char(128 | ((u >> 12) & 63));
                }
                else if (u >= 2048)
                    out += char(224 | (u >> 12));
                if (u >= 2048)
                    out += char(128 | ((u >> 6) & 63));
                else
                    out += char(192 | (u >> 6));
                out += char(128 | (u & 63));
            }
        }
    }
    void digits()
    {
        auto n = s.size();
        while (!s.empty() && s.front() >= '0' && s.front() <= '9')
            pop();
        require(n != s.size());
    }
    Json parse(int depth)
    {
        require(depth < 64, "JSON too deep");
        Json j;
        if (take('{'))
        {
            j.kind = '{';
            if (!take('}'))
            {
                do
                {
                    auto k = string();
                    require(take(':'));
                    require(j.fields.emplace(k, parse(depth + 1)).second, "duplicate key");
                } while (take(','));
                require(take('}'));
            }
        }
        else if (take('['))
        {
            j.kind = '[';
            if (!take(']'))
            {
                do
                {
                    j.items.push_back(parse(depth + 1));
                } while (take(','));
                require(take(']'));
            }
        }
        else if (s.starts_with('"'))
        {
            j.kind = '"';
            j.value = string();
        }
        else
        {
            for (std::string_view lit : {"null", "true", "false"})
                if (s.starts_with(lit))
                {
                    s.remove_prefix(lit.size());
                    return j;
                }
            auto orig = s;
            if (s.starts_with('-'))
                pop();
            if (s.starts_with('0'))
                pop();
            else
                digits();
            if (s.starts_with('.'))
            {
                pop();
                digits();
            }
            if (s.starts_with('e') || s.starts_with('E'))
            {
                pop();
                if (s.starts_with('+') || s.starts_with('-'))
                    pop();
                digits();
            }
            j.kind = 'n';
            j.value = orig.substr(0, orig.size() - s.size());
        }
        return j;
    }

  public:
    explicit Parser(std::string_view input) : s(input)
    {
    }
    Json read()
    {
        auto j = parse(0);
        require(!take('\0') && s.empty(), "trailing data");
        return j;
    }
};
inline std::string read_bytes(std::istream &f, U n)
{
    require(n && n <= 100000000, "invalid metadata length");
    std::string b(size_t(n), 0);
    require(bool(f.read(b.data(), std::streamsize(n))), "incomplete metadata");
    return b;
}
struct Index
{
    U total_size{};
    std::map<std::string, std::string> weight_map;
};
inline Index index(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
    require(bool(f), "index unavailable");
    auto j = Parser(read_bytes(f, fs::file_size(p))).read();
    Index x;
    if (j.fields.contains("metadata") && j.at("metadata").fields.contains("total_size"))
        x.total_size = j.at("metadata").at("total_size").number();
    for (auto &[key, v] : j.at("weight_map").fields)
        x.weight_map.emplace(key, v.str());
    require(!x.weight_map.empty(), "empty weight map");
    return x;
}
struct Tensor
{
    std::string dtype;
    std::vector<U> shape;
    U begin{}, end{};
};
struct Header
{
    // Tensor offsets are relative to base, with exclusive ends.
    U size{}, base{};
    std::map<std::string, Tensor> tensors;
    std::map<std::string, std::string> metadata;
};
#ifdef _WIN32
// Read safetensors header via FILE_FLAG_NO_BUFFERING on Windows so loading metadata
// does not populate the NTFS file cache and collapse subsequent direct expert reads.
inline bool read_header_direct_win32(const fs::path &p, U file_size, U &out_n, std::string &out_json)
{
    constexpr U kSector = 4096U;
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return false;
    struct HandleGuard
    {
        HANDLE h;
        ~HandleGuard() { CloseHandle(h); }
    } hguard{h};
    struct PageGuard
    {
        void *ptr = nullptr;
        ~PageGuard()
        {
            if (ptr)
                VirtualFree(ptr, 0, MEM_RELEASE);
        }
    };
    auto read_aligned = [&](U offset, U bytes, void *buf) -> bool
    {
        U done = 0;
        while (done < bytes)
        {
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(offset + done);
            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN))
                return false;
            const U rem = bytes - done;
            const DWORD want = static_cast<DWORD>(std::min<U>(rem, 16U * 1024U * 1024U));
            DWORD got = 0;
            if (!ReadFile(h, static_cast<unsigned char *>(buf) + done, want, &got, nullptr))
                return false;
            if (got == 0)
                return false;
            done += got;
            if (offset + done >= file_size)
                return true;
        }
        return true;
    };
    PageGuard prefix_pg{VirtualAlloc(nullptr, static_cast<SIZE_T>(kSector), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)};
    if (!prefix_pg.ptr)
        return false;
    const U first_read = std::min<U>(kSector, ((file_size + kSector - 1U) / kSector) * kSector);
    if (!read_aligned(0, first_read, prefix_pg.ptr))
        return false;
    const unsigned char *pb = static_cast<const unsigned char *>(prefix_pg.ptr);
    U n = 0;
    for (int i = 7; i >= 0; --i)
        n = n * 256 + static_cast<unsigned char>(pb[size_t(i)]);
    if (n > file_size - 8U)
        throw std::runtime_error("incomplete header");
    require(n && n <= 100000000U, "invalid metadata length");
    out_n = n;
    out_json.resize(static_cast<size_t>(n));
    const U total = 8U + n;
    if (total <= kSector)
    {
        std::memcpy(out_json.data(), pb + 8U, static_cast<size_t>(n));
        return true;
    }
    const U padded = ((total + kSector - 1U) / kSector) * kSector;
    if (padded <= 128U * 1024U * 1024U)
    {
        PageGuard body_pg{VirtualAlloc(nullptr, static_cast<SIZE_T>(padded), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)};
        if (!body_pg.ptr)
            return false;
        if (!read_aligned(0, padded, body_pg.ptr))
            return false;
        std::memcpy(out_json.data(), static_cast<const unsigned char *>(body_pg.ptr) + 8U, static_cast<size_t>(n));
        return true;
    }
    return false;
}
#endif
inline Header header(const fs::path &p)
{
    Header h;
    require(fs::exists(p), "missing or busy");
    h.size = fs::file_size(p);
    require(h.size >= 8, "incomplete prefix");
    U n = 0;
    std::string header_bytes;
    bool got_direct = false;
#ifdef _WIN32
    got_direct = read_header_direct_win32(p, h.size, n, header_bytes);
#endif
    if (!got_direct)
    {
        std::ifstream f(p, std::ios::binary);
        require(bool(f), "missing or busy");
        auto prefix = read_bytes(f, 8);
        n = 0;
        for (int i = 7; i >= 0; --i)
            n = n * 256 + static_cast<unsigned char>(prefix[size_t(i)]);
        require(n <= h.size - 8, "incomplete header");
        header_bytes = read_bytes(f, n);
    }
    h.base = 8 + n;
    auto j = Parser(header_bytes).read();
    require(j.kind == '{');
    std::vector<std::pair<U, U>> spans;
    for (auto &[key, v] : j.fields)
    {
        if (key == "__metadata__")
        {
            require(v.kind == '{', "invalid metadata");
            for (auto &[k, m] : v.fields)
                h.metadata[k] = m.str();
            continue;
        }
        Tensor t;
        t.dtype = v.at("dtype").str();
        auto &a = v.at("shape");
        require(a.kind == '[');
        for (auto &dim : a.items)
            t.shape.push_back(dim.number());
        auto &o = v.at("data_offsets").items;
        require(o.size() == 2);
        t.begin = o[0].number();
        t.end = o[1].number();
        require(t.begin <= t.end && t.end <= h.size - h.base, "incomplete payload or invalid offsets");
        static const std::map<std::string, U> widths = {{"F32", 4}, {"U8", 1}, {"F8_E4M3", 1}, {"BF16", 2}, {"F16", 2}};
        if (widths.contains(t.dtype))
        {
            U bytes = widths.at(t.dtype);
            for (auto d : t.shape)
            {
                require(!d || bytes <= UINT64_MAX / d, "shape overflow");
                bytes *= d;
            }
            require(bytes == t.end - t.begin, "shape/size mismatch");
        }
        spans.emplace_back(t.begin, t.end);
        h.tensors.emplace(key, t);
    }
    std::sort(spans.begin(), spans.end());
    U cursor = 0;
    for (auto [b, e] : spans)
    {
        require(b == cursor, "gap or overlap");
        cursor = e;
    }
    require(cursor == h.size - h.base && fs::file_size(p) == h.size, "size changed or trailing bytes");
    return h;
}
} // namespace strix::weight::st_index
