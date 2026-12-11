// Device element decode (strix::hip_ggml::element and the 8-feature run8, used by every launcher's generic load_weight for the
// GSQ-RCO formats) == host strix::ggml_dequant (bitwise llama.cpp dequantize_row_*), every element.
// Random blocks with finite fp16 scales for each type; with GGUF paths as arguments, also the first,
// middle and last row of every tensor of a supported type. Q2_K and IQ2_XXS (host ggml_dequant has neither) against the
// independent host reference below (the format's arithmetic, operation by operation); their run8 against the element
// decoder bit for bit also on edge scales (zero, subnormal, infinite and NaN fp16 d / dmin, every sign pattern).
#include "strix/ggml_dequant.hpp"
#include "strix/hip_ggml_weight_formats.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dq = strix::ggml_dequant;
namespace hg = strix::hip_ggml;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

template <std::uint32_t Type>
__global__ void decode_kernel(const void* weights, std::uint32_t row_width, std::uint32_t rows, float* out) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(row_width) * rows) return;
    out[i] = hg::element<Type>(weights, row_width, i / row_width, static_cast<std::uint32_t>(i % row_width));
}

// hip_ggml::run8: features 8 t .. 8 t + 7 of a row per thread (the per-run decoder of the W4A4 stream encoder).
template <std::uint32_t Type>
__global__ void run8_kernel(const void* weights, std::uint32_t row_width, std::uint32_t rows, float* out) {
    const std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8U;
    if (i >= static_cast<std::uint64_t>(row_width) * rows) return;
    float v[8];
    hg::run8<Type>(weights, row_width, i / row_width, static_cast<std::uint32_t>(i % row_width), v);
    for (unsigned j = 0; j < 8U; ++j) out[i + j] = v[j];
}

void launch(std::uint32_t type, const void* w, std::uint32_t width, std::uint32_t rows, float* out, bool runs) {
    const std::uint64_t n = static_cast<std::uint64_t>(width) * rows / (runs ? 8U : 1U);
    const dim3 grid(static_cast<std::uint32_t>((n + 255) / 256)), block(256);
    switch (type) {
#define CASE(T) case T: if (runs) hipLaunchKernelGGL(run8_kernel<T>, grid, block, 0, nullptr, w, width, rows, out); \
                        else hipLaunchKernelGGL(decode_kernel<T>, grid, block, 0, nullptr, w, width, rows, out); break;
    CASE(42) CASE(2) CASE(6) CASE(8) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(16) CASE(18) CASE(20) CASE(21) CASE(22) CASE(23)
#undef CASE
    default: throw std::invalid_argument("type");
    }
    check(hipGetLastError(), "launch");
}

// Device decode of `rows` rows of `width` elements == host decode, bit for bit. Returns mismatches.
long long compare(std::uint32_t type, const std::vector<std::byte>& bytes, std::uint32_t width, std::uint32_t rows, bool runs = false) {
    const std::size_t n = static_cast<std::size_t>(width) * rows;
    std::vector<float> host(n), device(n);
    const std::size_t rb = dq::row_bytes(type, width);
    for (std::uint32_t r = 0; r < rows; ++r)
        dq::dequantize_row(type, std::span<const std::byte>(bytes.data() + r * rb, rb), std::span<float>(host.data() + static_cast<std::size_t>(r) * width, width));
    void* dw = nullptr; float* dout = nullptr;
    check(hipMalloc(&dw, bytes.size()), "malloc w");
    check(hipMalloc(reinterpret_cast<void**>(&dout), n * 4), "malloc out");
    check(hipMemcpy(dw, bytes.data(), bytes.size(), hipMemcpyHostToDevice), "copy");
    launch(type, dw, width, rows, dout, runs);
    check(hipMemcpy(device.data(), dout, n * 4, hipMemcpyDeviceToHost), "copy back");
    check(hipFree(dw), "free"); check(hipFree(dout), "free");
    long long bad = 0;
    for (std::size_t i = 0; i < n; ++i) bad += std::memcmp(&host[i], &device[i], 4) != 0;
    return bad;
}

// Device decode of `rows` x `width` elements (element or run8 decoder).
std::vector<float> device_decode(std::uint32_t type, const std::vector<std::byte>& bytes, std::uint32_t width, std::uint32_t rows, bool runs) {
    const std::size_t n = static_cast<std::size_t>(width) * rows;
    std::vector<float> out(n);
    void* dw = nullptr; float* dout = nullptr;
    check(hipMalloc(&dw, bytes.size()), "malloc w");
    check(hipMalloc(reinterpret_cast<void**>(&dout), n * 4), "malloc out");
    check(hipMemcpy(dw, bytes.data(), bytes.size(), hipMemcpyHostToDevice), "copy");
    launch(type, dw, width, rows, dout, runs);
    check(hipMemcpy(out.data(), dout, n * 4, hipMemcpyDeviceToHost), "copy back");
    check(hipFree(dw), "free"); check(hipFree(dout), "free");
    return out;
}
long long bit_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    long long bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
    return bad;
}
// Host fp16 -> FP32 (exact for every half, NaN payload kept in the top mantissa bits).
float host_half(const std::uint8_t* p) {
    const std::uint32_t h = static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U);
    const std::uint32_t sign = (h & 0x8000U) << 16U, exp = (h >> 10U) & 31U, man = h & 1023U;
    std::uint32_t bits = 0;
    if (exp == 31U) {
        bits = sign | 0x7F800000U | (man << 13U) | (man != 0U ? 0x00400000U : 0U);
    } else if (exp != 0U) {
        bits = sign | ((exp + 112U) << 23U) | (man << 13U);
    } else if (man != 0U) {
        unsigned e = 113U, m = man;
        while ((m & 1024U) == 0U) { m <<= 1U; --e; }
        bits = sign | (e << 23U) | ((m & 1023U) << 13U);
    } else {
        bits = sign;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
const std::uint64_t host_iq2xxs_grid[256] = {
#include "strix/ggml_iq2_xxs_grid.inc"
};
// Independent host reference of Q2_K (10) / IQ2_XXS (16) blocks of 256 elements: Q2_K (d * (sc & 15)) * q - dmin * (sc >> 4);
// IQ2_XXS (d * (0.5 + s) * 0.25) * grid, negated by its sign bit (parity bit 7). The device and host agree on every
// non-NaN value; a NaN's sign is the platform's (the caller excludes NaN references).
std::vector<float> ds_host(std::uint32_t type, const std::vector<std::byte>& bytes) {
#pragma clang fp contract(off)
    const std::size_t bb = type == 10U ? 84U : 66U, blocks = bytes.size() / bb;
    std::vector<float> out(blocks * 256U);
    for (std::size_t blk = 0; blk < blocks; ++blk) {
        const auto* x = reinterpret_cast<const std::uint8_t*>(bytes.data()) + blk * bb;
        float* o = out.data() + blk * 256U;
        for (unsigned e = 0; e < 256U; ++e) {
            const unsigned g = e / 32U, l = e % 32U;
            if (type == 10U) {
                const unsigned sc = x[8U * (g / 4U) + 2U * (g % 4U) + l / 16U];
                const unsigned q = (x[16U + 32U * (g / 4U) + l] >> (2U * (g % 4U))) & 3U;
                const float dl = host_half(x + 80) * static_cast<float>(sc & 15U), ml = host_half(x + 82) * static_cast<float>(sc >> 4U);
                o[e] = dl * static_cast<float>(q) - ml;
            } else {
                std::uint32_t aux1 = 0;
                std::memcpy(&aux1, x + 6U + 8U * g, 4);
                const float scale = host_half(x) * (0.5F + static_cast<float>(aux1 >> 28U)) * 0.25F;
                const unsigned s7 = (aux1 >> (7U * (l / 8U))) & 127U;
                const unsigned signs = s7 | ((static_cast<unsigned>(__builtin_popcount(s7)) & 1U) << 7U);
                const float m = scale * static_cast<float>((host_iq2xxs_grid[x[2U + 8U * g + l / 8U]] >> (8U * (l % 8U))) & 255U);
                o[e] = (signs >> (l % 8U)) & 1U ? -m : m;
            }
        }
    }
    return out;
}
// Random Q2_K / IQ2_XXS rows: element and run8 == host (finite scales), then run8 == element on edge scales. Returns mismatches.
long long stored_type(std::uint32_t type, std::mt19937& rng) {
    const std::uint32_t bb = type == 10U ? 84U : 66U, width = 256U * 10U, rows = 400U;
    const std::size_t blocks = std::size_t{width / 256U} * rows;
    std::vector<std::byte> bytes(blocks * bb);
    for (auto& x : bytes) x = static_cast<std::byte>(rng() & 0xff);
    const std::vector<std::size_t> scale_offs = type == 10U ? std::vector<std::size_t>{80, 82} : std::vector<std::size_t>{0};
    std::uniform_int_distribution<int> e(1, 29), m(0, 1023), sg(0, 1);
    for (std::size_t b = 0; b < blocks; ++b)
        for (std::size_t o : scale_offs) {
            const auto h = static_cast<std::uint16_t>((sg(rng) << 15) | (e(rng) << 10) | m(rng));
            std::memcpy(bytes.data() + b * bb + o, &h, 2);
        }
    const auto host = ds_host(type, bytes);
    const auto elem = device_decode(type, bytes, width, rows, false), run = device_decode(type, bytes, width, rows, true);
    const long long bad_e = bit_mismatches(host, elem), bad_r = bit_mismatches(host, run), bad_er = bit_mismatches(elem, run);
    // Edge scales: every block takes fp16 bits from the list (d and, for Q2_K, dmin independently).
    static constexpr std::uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x83FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF,
                                             0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7DFF, 0xFD55};
    constexpr std::size_t ne = sizeof(edge) / sizeof(edge[0]);
    for (std::size_t b = 0; b < blocks; ++b) {
        std::memcpy(bytes.data() + b * bb + scale_offs[0], &edge[b % ne], 2);
        if (type == 10U) std::memcpy(bytes.data() + b * bb + 82U, &edge[(b / ne) % ne], 2);
    }
    const auto elem2 = device_decode(type, bytes, width, rows, false), run2 = device_decode(type, bytes, width, rows, true);
    const long long bad_edge = bit_mismatches(elem2, run2);
    // Finite edge rows against the host as well (zero / subnormal / max / infinite scales; NaN rows excluded).
    const auto host2 = ds_host(type, bytes);
    long long bad_edge_host = 0, nan_values = 0;
    for (std::size_t i = 0; i < host2.size(); ++i) {
        if (host2[i] != host2[i]) { nan_values += run2[i] != run2[i] ? 1 : 0; bad_edge_host += run2[i] == run2[i]; continue; }
        bad_edge_host += std::memcmp(&host2[i], &run2[i], 4) != 0;
    }
    std::printf("stored %-8s width %u rows %u host/element %lld host/run8 %lld element/run8 %lld edge element/run8 %lld edge host/run8 %lld"
                " (NaN values %lld)\n",
                type == 10U ? "Q2_K" : "IQ2_XXS", width, rows, bad_e, bad_r, bad_er, bad_edge, bad_edge_host, nan_values);
    return bad_e + bad_r + bad_er + bad_edge + bad_edge_host;
}

void sanitize(std::uint32_t t, std::byte* blk, std::mt19937& rng) {
    std::vector<std::size_t> offs;
    switch (t) {
    case 11: offs = {108}; break;
    case 14: offs = {208}; break;
    case 12: case 13: offs = {0, 2}; break;
    default: offs = {0};
    }
    std::uniform_int_distribution<int> e(1, 29), m(0, 1023), s(0, 1);
    for (std::size_t o : offs) {
        const auto h = static_cast<std::uint16_t>((s(rng) << 15) | (e(rng) << 10) | m(rng));
        std::memcpy(blk + o, &h, 2);
    }
}

long long file_rows(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot open ") + path);
    auto rd = [&](void* p, std::size_t n) { in.read(static_cast<char*>(p), static_cast<std::streamsize>(n)); };
    auto u32 = [&] { std::uint32_t v; rd(&v, 4); return v; };
    auto u64 = [&] { std::uint64_t v; rd(&v, 8); return v; };
    auto str = [&] { std::string s(u64(), '\0'); rd(s.data(), s.size()); return s; };
    char magic[4]; rd(magic, 4); (void)u32();
    const std::uint64_t nt = u64(), nkv = u64();
    std::uint64_t align = 32;
    std::function<void(std::uint32_t)> skip = [&](std::uint32_t ty) {
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (ty == 8) { (void)str(); return; }
        if (ty == 9) { const std::uint32_t et = u32(); const std::uint64_t n = u64(); for (std::uint64_t i = 0; i < n; ++i) skip(et); return; }
        in.seekg(sz[ty], std::ios::cur);
    };
    for (std::uint64_t i = 0; i < nkv; ++i) {
        const std::string k = str(); const std::uint32_t ty = u32();
        if (k == "general.alignment" && ty == 4) align = u32(); else skip(ty);
    }
    struct T { std::string name; std::vector<std::uint64_t> dims; std::uint32_t type; std::uint64_t off; };
    std::vector<T> ts;
    for (std::uint64_t i = 0; i < nt; ++i) {
        T t; t.name = str(); const std::uint32_t nd = u32();
        for (std::uint32_t d = 0; d < nd; ++d) t.dims.push_back(u64());
        t.type = u32(); t.off = u64(); ts.push_back(t);
    }
    const std::uint64_t data = (static_cast<std::uint64_t>(in.tellg()) + align - 1) / align * align;
    long long bad = 0, rows = 0, tensors = 0;
    for (const auto& t : ts) {
        const auto g = dq::geometry(t.type);
        if (!g || g->block_elements == 1) continue;
        const auto width = static_cast<std::uint32_t>(t.dims[0]);
        std::uint64_t nrows = 1;
        for (std::size_t d = 1; d < t.dims.size(); ++d) nrows *= t.dims[d];
        const std::size_t rb = dq::row_bytes(t.type, width);
        for (std::uint64_t r : {std::uint64_t{0}, nrows / 2, nrows - 1}) {
            std::vector<std::byte> bytes(rb);
            in.seekg(static_cast<std::streamoff>(data + t.off + r * rb)); rd(bytes.data(), rb);
            bad += compare(t.type, bytes, width, 1) + (width % 8U == 0U ? compare(t.type, bytes, width, 1, true) : 0); ++rows;
        }
        ++tensors;
    }
    std::printf("file %s tensors %lld rows %lld mismatches %lld\n", path, tensors, rows, bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) try {
    long long total = 0;
    std::mt19937 rng(20261024);
    for (std::uint32_t t : {42U, 2U, 6U, 8U, 11U, 12U, 13U, 14U, 18U, 20U, 21U, 22U, 23U}) {
        const auto g = *dq::geometry(t);
        const std::uint32_t width = static_cast<std::uint32_t>(g.block_elements * 10), rows = 400;  // 640 for Q2_0 (down width)
        std::vector<std::byte> bytes(dq::row_bytes(t, width) * rows);
        for (auto& x : bytes) x = static_cast<std::byte>(rng() & 0xff);
        for (std::size_t b = 0; b < bytes.size() / g.block_bytes; ++b) sanitize(t, bytes.data() + b * g.block_bytes, rng);
        const long long bad = compare(t, bytes, width, rows), bad8 = compare(t, bytes, width, rows, true);
        std::printf("random %-8s width %u rows %u mismatches %lld run8 %lld\n", std::string(dq::name(t)).c_str(), width, rows, bad, bad8);
        total += bad + bad8;
    }
    for (std::uint32_t t : {10U, 16U}) total += stored_type(t, rng);
    for (int i = 1; i < argc; ++i) total += file_rows(argv[i]);
    std::printf("%s\n", total == 0 ? "PASS" : "FAIL");
    return total == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
