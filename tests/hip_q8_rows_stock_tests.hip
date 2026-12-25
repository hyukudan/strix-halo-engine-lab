// Stock Q8_0 sites (src/hip_q8_rows_sites.hpp) of the shared q8_rows core: LinearRowsF32<R> (R = 2..8, one launch)
// against LinearF32 launched once per row, bitwise, at verify-window shapes and edge shapes, with smooth, edge-scale and
// NaN/Inf inputs and the BF16 store epilogue. Run once with the default launch (R = 4 / 8 on the VOPD coefficient
// kernels for FP32 widths >= 1024, R = 6 / 7 padded to the 8-row one from 1536, R = 3 stepped at 6144 -> 2560) and
// once with STRIX_Q8_ROWS_VOPD=0 (project_rows_kernel, stepped at 6144 -> 2560 R = 3 / 6 / 7).
// STRIX_Q8_ROWS_BENCH=1 adds warm / cold median timings of R = 1..8 at the projection shapes (us and weight GB/s).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>
#include "hip_q8_rows_sites.hpp"
#include "core/iu4_onfly.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace strix;

void require(bool value, const std::string& message) { if (!value) throw std::runtime_error(message); }
void check(hipError_t error, const char* operation) {
    if (error != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
}
struct Buffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit Buffer(std::size_t size) : bytes(size) { check(hipMalloc(&p, size), "allocate"); }
    ~Buffer() { if (hipFree(p) != hipSuccess) std::_Exit(3); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
    void upload(const void* data) const { check(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice), "upload"); }
    std::vector<std::uint32_t> words() const {
        std::vector<std::uint32_t> v(bytes / 4U);
        check(hipMemcpy(v.data(), p, bytes, hipMemcpyDeviceToHost), "download");
        return v;
    }
};

// Flavor 0: smooth scales / codes; 1: edge scales (zero, signed zero, subnormal, large) and extreme codes.
std::vector<std::uint8_t> weights_bytes(std::uint32_t width, std::uint32_t outputs, unsigned flavor) {
    const auto blocks = static_cast<std::size_t>(width / 32U) * outputs;
    std::vector<std::uint8_t> result(blocks * 34U);
    constexpr std::array<std::uint16_t, 8> scales{0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x8400, 0x2000, 0xa000};
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto scale = flavor == 1U ? scales[block % scales.size()] : static_cast<std::uint16_t>(0x2400U + (block % 3U) * 0x400U);
        result[block * 34U] = static_cast<std::uint8_t>(scale & 0xffU);
        result[block * 34U + 1U] = static_cast<std::uint8_t>(scale >> 8U);
        for (std::size_t lane = 0; lane < 32U; ++lane) {
            const int code = flavor == 1U ? (lane % 2U ? -128 : 127) : static_cast<int>((block * 7U + lane * 3U) % 29U) - 14;
            result[block * 34U + 2U + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
        }
    }
    return result;
}
// Flavor 0: FP32 values using the low mantissa; 1: BF16-edge bit patterns; 2: sparse NaN / +-Inf.
std::vector<float> input_values(std::uint32_t width, unsigned row, unsigned flavor) {
    std::vector<float> result(width);
    constexpr std::array<std::uint16_t, 8> edges{0, 0x8000, 1, 0x8001, 0x0080, 0x8080, 0x3e80, 0xbe80};
    for (std::uint32_t i = 0; i < width; ++i) {
        const float value = static_cast<float>(static_cast<int>((i * 5U + row * 11U) % 31U) - 15) * 0.015625F * static_cast<float>(row + 1U);
        std::uint32_t bits = std::bit_cast<std::uint32_t>(value) ^ ((i * 2654435761U + row) & 0x7fffU);
        if (flavor == 1U) bits = static_cast<std::uint32_t>(edges[(i + row) % edges.size()]) << 16U;
        if (flavor == 2U && i % 97U == row) bits = (i / 97U) % 3U == 0U ? 0x7f800000U : (i / 97U) % 3U == 1U ? 0xff800000U : 0x7fc01234U + row;
        result[i] = std::bit_cast<float>(bits);
    }
    return result;
}

struct Case {
    std::uint32_t width, outputs;
    std::unique_ptr<Buffer> weights, x, bias, y;
    Case(std::uint32_t w, std::uint32_t o, unsigned flavor, unsigned rows, unsigned input_flavor)
        : width(w), outputs(o) {
        const auto bytes = weights_bytes(w, o, flavor);
        weights = std::make_unique<Buffer>(bytes.size());
        weights->upload(bytes.data());
        std::vector<float> host;
        for (unsigned r = 0; r < rows; ++r) {
            const auto values = input_values(w, r, input_flavor);
            host.insert(host.end(), values.begin(), values.end());
        }
        x = std::make_unique<Buffer>(host.size() * 4U);
        x->upload(host.data());
        std::vector<float> b(o);
        for (std::uint32_t i = 0; i < o; ++i) b[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.0078125F;
        bias = std::make_unique<Buffer>(b.size() * 4U);
        bias->upload(b.data());
        y = std::make_unique<Buffer>(static_cast<std::size_t>(rows) * o * 4U);
    }
    const float* row(unsigned r) const { return x->as<float>() + static_cast<std::size_t>(r) * width; }
};

void launch_r1(const Case& c, unsigned r, float* out, bool round, hipStream_t s) {
    q8_rows::LinearF32 site{};
    site.input[0] = c.row(r);
    site.segments = q8_rows::segments({{c.weights->p, c.outputs}});
    site.width = c.width;
    site.outputs = c.outputs;
    site.out = out;
    site.bias = round ? c.bias->as<float>() : nullptr;
    site.round = round;
    q8_rows::launch(site, false, s);
}
template <unsigned R> void launch_rows(const Case& c, float* out, bool round, hipStream_t s) {
    q8_rows::LinearRowsF32<R> site{};
    for (unsigned r = 0; r < R; ++r) site.input[r] = c.row(r);
    site.segments = q8_rows::segments({{c.weights->p, c.outputs}});
    site.width = c.width;
    site.outputs = c.outputs;
    site.out = out;
    site.bias = round ? c.bias->as<float>() : nullptr;
    site.round = round;
    q8_rows::launch(site, false, s);
}
template <unsigned... Rs> void dispatch(unsigned rows, const Case& c, float* out, bool round, hipStream_t s,
                                         std::integer_sequence<unsigned, Rs...>) {
    const bool hit = ((rows == Rs + 1U ? (launch_rows<Rs + 1U>(c, out, round, s), true) : false) || ...);
    require(hit, "rows out of range");
}
void launch_any(unsigned rows, const Case& c, float* out, bool round, hipStream_t s) {
    if (rows == 1U) launch_r1(c, 0U, out, round, s);
    else if (rows == 16U) launch_rows<16U>(c, out, round, s);
    else if (rows == 32U) launch_rows<32U>(c, out, round, s);
    else dispatch(rows, c, out, round, s, std::make_integer_sequence<unsigned, 8U>{});
}

// One window against R single-row launches; returns the number of compared words.
std::size_t compare(hipStream_t s, unsigned rows, std::uint32_t w, std::uint32_t o, unsigned flavor, unsigned input_flavor,
                    bool round) {
    Case c(w, o, flavor, rows, input_flavor);
    Buffer reference(static_cast<std::size_t>(rows) * o * 4U);
    check(hipMemsetAsync(c.y->p, 0xa5, c.y->bytes, s), "poison");
    check(hipMemsetAsync(reference.p, 0x5a, reference.bytes, s), "poison");
    for (unsigned r = 0; r < rows; ++r) launch_r1(c, r, reference.as<float>() + static_cast<std::size_t>(r) * o, round, s);
    launch_any(rows, c, c.y->as<float>(), round, s);
    check(hipGetLastError(), "launch");
    check(hipStreamSynchronize(s), "sync");
    const auto a = c.y->words(), b = reference.words();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            throw std::runtime_error("R=" + std::to_string(rows) + " " + std::to_string(w) + "->" + std::to_string(o) + " flavor " +
                std::to_string(flavor) + "/" + std::to_string(input_flavor) + (round ? " round" : "") + ": row " +
                std::to_string(i / o) + " out " + std::to_string(i % o) + " differs from LinearF32");
        }
    return a.size();
}

// launch_linear_rows_f32 and launch_linear_group_rows_f32 over arbitrary row counts (including 16 / 32 / 17 / 24 / 33)
// against single-row LinearF32 launches: verifies 0-ULP bitwise parity across window boundaries.
std::size_t compare_windowed_linear(hipStream_t s, unsigned rows, std::uint32_t w, std::uint32_t o, unsigned flavor,
                                    unsigned input_flavor, bool round) {
    Case c(w, o, flavor, rows, input_flavor);
    Buffer reference(static_cast<std::size_t>(rows) * o * 4U);
    check(hipMemsetAsync(c.y->p, 0xa5, c.y->bytes, s), "poison");
    check(hipMemsetAsync(reference.p, 0x5a, reference.bytes, s), "poison");
    for (unsigned r = 0; r < rows; ++r) launch_r1(c, r, reference.as<float>() + static_cast<std::size_t>(r) * o, round, s);
    q8_rows::launch_linear_rows_f32(c.weights->as<const std::uint8_t>(), c.width, c.outputs, c.x->as<const float>(),
                                    c.y->as<float>(), rows, round, round ? c.bias->as<const float>() : nullptr, s);
    check(hipGetLastError(), "windowed linear launch");
    check(hipStreamSynchronize(s), "sync");
    const auto a = c.y->words(), b = reference.words();
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            throw std::runtime_error("windowed linear R=" + std::to_string(rows) + " " + std::to_string(w) + "->" +
                std::to_string(o) + " flavor " + std::to_string(flavor) + "/" + std::to_string(input_flavor) +
                (round ? " round" : "") + ": row " + std::to_string(i / o) + " out " + std::to_string(i % o) +
                " differs from LinearF32");
        }
    return a.size();
}

std::size_t compare_windowed_group(hipStream_t s, unsigned rows, std::uint32_t w, std::uint32_t o0, std::uint32_t o1,
                                   unsigned flavor, unsigned input_flavor) {
    Case c0(w, o0, flavor, rows, input_flavor);
    Case c1(w, o1, flavor ^ 1U, rows, input_flavor);
    Buffer ref0(static_cast<std::size_t>(rows) * o0 * 4U);
    Buffer ref1(static_cast<std::size_t>(rows) * o1 * 4U);
    check(hipMemsetAsync(c0.y->p, 0xa5, c0.y->bytes, s), "poison");
    check(hipMemsetAsync(c1.y->p, 0xa5, c1.y->bytes, s), "poison");
    check(hipMemsetAsync(ref0.p, 0x5a, ref0.bytes, s), "poison");
    check(hipMemsetAsync(ref1.p, 0x5a, ref1.bytes, s), "poison");
    for (unsigned r = 0; r < rows; ++r) {
        launch_r1(c0, r, ref0.as<float>() + static_cast<std::size_t>(r) * o0, true, s);
        q8_rows::LinearF32 s1{};
        s1.input[0] = c0.row(r);
        s1.segments = q8_rows::segments({{c1.weights->p, o1}});
        s1.width = w;
        s1.outputs = o1;
        s1.out = ref1.as<float>() + static_cast<std::size_t>(r) * o1;
        s1.bias = nullptr;
        s1.round = false;
        q8_rows::launch(s1, false, s);
    }
    const std::array<q8_rows::LinearGroupSegment, 2> segs{{
        {c0.weights->as<const std::uint8_t>(), o0, c0.y->as<float>(), o0, c0.bias->as<const float>(), true},
        {c1.weights->as<const std::uint8_t>(), o1, c1.y->as<float>(), o1, nullptr, false},
    }};
    q8_rows::launch_linear_group_rows_f32(segs, w, c0.x->as<const float>(), rows, s);
    check(hipGetLastError(), "windowed group launch");
    check(hipStreamSynchronize(s), "sync");
    const auto a0 = c0.y->words(), b0 = ref0.words();
    const auto a1 = c1.y->words(), b1 = ref1.words();
    for (std::size_t i = 0; i < a0.size(); ++i)
        if (a0[i] != b0[i])
            throw std::runtime_error("windowed group seg0 R=" + std::to_string(rows) + " " + std::to_string(w) + "->" +
                                     std::to_string(o0) + " differs from LinearF32");
    for (std::size_t i = 0; i < a1.size(); ++i)
        if (a1[i] != b1[i])
            throw std::runtime_error("windowed group seg1 R=" + std::to_string(rows) + " " + std::to_string(w) + "->" +
                                     std::to_string(o1) + " differs from LinearF32");
    return a0.size() + a1.size();
}

__global__ void flush_cache(const uint4* data, std::size_t count, unsigned* sink) {
    uint4 acc{};
    for (std::size_t i = blockIdx.x * 256U + threadIdx.x; i < count; i += static_cast<std::size_t>(gridDim.x) * 256U) {
        const auto v = data[i];
        acc.x ^= v.x;
        acc.y ^= v.w;
    }
    if (acc.x == 0x9e3779b9U && acc.y == 1U) *sink = acc.x;
}
float median_us(const Case& c, unsigned rows, bool cold, const Buffer& flush, hipStream_t s, bool windowed = false) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start), "event");
    check(hipEventCreate(&stop), "event");
    std::vector<float> samples;
    for (unsigned it = 0; it < 28U; ++it) {
        if (cold) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flush_cache, dim3(1024), dim3(256), 0, s, flush.as<const uint4>(), flush.bytes / 16U, flush.as<unsigned>());
            check(hipStreamSynchronize(s), "flush");
        }
        check(hipEventRecord(start, s), "record");
        if (windowed)
            q8_rows::launch_linear_rows_f32(c.weights->as<const std::uint8_t>(), c.width, c.outputs, c.x->as<const float>(),
                                            c.y->as<float>(), rows, true, c.bias->as<const float>(), s);
        else
            launch_any(rows, c, c.y->as<float>(), true, s);
        check(hipEventRecord(stop, s), "record");
        check(hipEventSynchronize(stop), "sync");
        float ms = 0.0F;
        check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        if (it >= 4U) samples.push_back(ms * 1000.0F);
    }
    check(hipEventDestroy(start), "event");
    check(hipEventDestroy(stop), "event");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2U];
}

// IU4 g64 copies on the stock sites (hip_q8_rows_iu4.hpp): with a registered copy of the weights LinearF32 and
// LinearRowsF32<R> read the copy; G16 / G48 (K 1024 / 3072, two 24-group passes) and a G32 control. Invariants: the copy
// is dispatched; every window row is bitwise the one-row launch (one plan for every row count); the values are the
// copy's within FP32 accumulation (double reference over the decoded nibbles x FP16 scales and the FP16-staged inputs);
// suspended or unregistered, the Q8_0 bits come back.
struct Iu4Copy {
    const void* original = nullptr;
    std::unique_ptr<Buffer> device;
    core::onfly::HostCopy host;
    explicit Iu4Copy(const Case& c) : original(c.weights->p) {
        const auto q8 = weights_bytes(c.width, c.outputs, 0U);
        host = core::onfly::convert_q8_0_host(q8.data(), c.outputs, c.width, core::iu4_scale_rule_fast_full);
        std::vector<std::uint8_t> copy(core::onfly::copy_bytes(c.outputs, c.width));
        require(host.packed.size() + host.scales.size() * 2U == copy.size(), "IU4 copy layout: packed tiles then FP16 scales");
        std::memcpy(copy.data(), host.packed.data(), host.packed.size());
        std::memcpy(copy.data() + host.packed.size(), host.scales.data(), host.scales.size() * 2U);
        device = std::make_unique<Buffer>(copy.size());
        device->upload(copy.data());
        q6p::iu4::register_tensor(original, {device->as<const unsigned char>(), c.outputs, c.width,
                                             std::shared_ptr<const void>(device->p, [](const void*) {})});
    }
    ~Iu4Copy() { q6p::iu4::unregister_tensor(original, device->as<const unsigned char>()); }
    Iu4Copy(const Iu4Copy&) = delete;
    Iu4Copy& operator=(const Iu4Copy&) = delete;
};
std::vector<std::uint32_t> rows_r1(const Case& c, unsigned rows, bool round, hipStream_t s) {
    Buffer out(static_cast<std::size_t>(rows) * c.outputs * 4U);
    check(hipMemsetAsync(out.p, 0x5a, out.bytes, s), "poison");
    for (unsigned r = 0; r < rows; ++r) launch_r1(c, r, out.as<float>() + static_cast<std::size_t>(r) * c.outputs, round, s);
    check(hipGetLastError(), "launch");
    check(hipStreamSynchronize(s), "sync");
    return out.words();
}
std::size_t iu4_case(hipStream_t s, std::uint32_t w, std::uint32_t o) {
    constexpr unsigned R = 8U;
    const Case c(w, o, 0U, R, 0U);
    const auto q8_bits = rows_r1(c, R, false, s);
    std::size_t words = 0;
    {
        const Iu4Copy copy(c);
        auto before = q6p::iu4::launches.load();
        const auto one = rows_r1(c, R, false, s);
        require(q6p::iu4::launches.load() - before == R, "stock LinearF32 did not dispatch its IU4 copy");
        // Values: double reference over the copy.
        const std::size_t padded = core::onfly::padded_outputs(o), groups = w / 64U;
        for (unsigned r = 0; r < R; ++r) {
            const auto x = input_values(w, r, 0U);
            for (std::uint32_t n = 0; n < o; ++n) {
                double ref = 0.0, mag = 0.0;
                for (std::uint32_t k = 0; k < w; ++k) {
                    const auto byte = copy.host.packed[core::iu4_weight_byte(static_cast<int>(k & ~1U), static_cast<int>(n),
                                                                                    static_cast<int>(padded))];
                    const int nibble = static_cast<int>(((k & 1U) ? byte >> 4U : byte) & 15U);
                    const double scale = static_cast<double>(std::bit_cast<_Float16>(copy.host.scales[n * groups + k / 64U]));
                    const double xv = static_cast<double>(static_cast<_Float16>(std::fmin(65504.0F, std::fmax(-65504.0F, x[k]))));
                    const double term = static_cast<double>((nibble ^ 8) - 8) * scale * xv;
                    ref += term;
                    mag += std::fabs(term);
                }
                const double got = static_cast<double>(std::bit_cast<float>(one[static_cast<std::size_t>(r) * o + n]));
                if (!(std::fabs(got - ref) <= 2e-5 * mag + 1e-30))
                    throw std::runtime_error("IU4 " + std::to_string(w) + "->" + std::to_string(o) + " row " + std::to_string(r) +
                                             " out " + std::to_string(n) + ": " + std::to_string(got) + " vs " + std::to_string(ref));
            }
        }
        // Windows: each row bitwise the one-row launch, with and without the BF16 store epilogue.
        for (const bool round : {false, true}) {
            const auto single = round ? rows_r1(c, R, true, s) : one;
            for (unsigned rows = 2U; rows <= R; ++rows) {
                check(hipMemsetAsync(c.y->p, 0xa5, c.y->bytes, s), "poison");
                before = q6p::iu4::launches.load();
                launch_any(rows, c, c.y->as<float>(), round, s);
                check(hipStreamSynchronize(s), "sync");
                require(q6p::iu4::launches.load() - before == 1U, "stock LinearRowsF32 did not dispatch its IU4 copy");
                const auto got = c.y->words();
                for (std::size_t i = 0; i < std::size_t{rows} * o; ++i)
                    if (got[i] != single[i])
                        throw std::runtime_error("IU4 R=" + std::to_string(rows) + " " + std::to_string(w) + "->" + std::to_string(o) +
                                                 (round ? " round" : "") + ": row " + std::to_string(i / o) + " out " +
                                                 std::to_string(i % o) + " differs from the one-row launch");
                words += std::size_t{rows} * o;
            }
        }
        const q6p::iu4::SuspendScope suspended;
        require(rows_r1(c, R, false, s) == q8_bits, "suspended IU4: the Q8_0 bits must come back");
    }
    require(rows_r1(c, R, false, s) == q8_bits, "unregistered IU4: the Q8_0 bits must come back");
    return words;
}

}  // namespace

int main() try {
    hipStream_t s = nullptr;
    check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream");
    const char* vopd = ::strix::levers::raw("STRIX_Q8_ROWS_VOPD");
    // Verify-window projection shapes (FP32 inputs 3072 / 1024 / 1536 / 8192 wide) and edge shapes: narrow outputs, a
    // partial last 256-column chunk, widths under the VOPD threshold.
    constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 12> shapes{{{3072U, 1024U}, {1024U, 2048U}, {3072U, 1536U},
        {1536U, 3072U}, {8192U, 3072U}, {3072U, 576U}, {3072U, 128U}, {1056U, 33U}, {1568U, 33U}, {1024U, 7U}, {512U, 5U}, {6144U, 2560U}}};
    std::size_t words = 0, cases = 0;
    for (unsigned rows = 2U; rows <= 8U; ++rows)
        for (const auto& [w, o] : shapes)
            for (unsigned flavor = 0; flavor < 2U; ++flavor)
                for (unsigned input_flavor = 0; input_flavor < 3U; ++input_flavor) {
                    words += compare(s, rows, w, o, flavor, input_flavor, input_flavor == 0U);
                    ++cases;
                }
    std::cout << "q8_rows stock sites: LinearRowsF32<2..8> equal LinearF32 per row bitwise: " << cases << " cases, " << words
              << " words (STRIX_Q8_ROWS_VOPD=" << (vopd ? vopd : "default") << ")\n";
    // Wide windows (R = 16, 32) and mixed-tail windowed entry points (launch_linear_rows_f32 / launch_linear_group_rows_f32):
    // 0-ULP bitwise parity against single-row LinearF32 across model and edge shapes.
    std::size_t wide_words = 0, wide_cases = 0;
    for (const unsigned rows : {16U, 32U}) {
        for (const auto& [w, o] : shapes) {
            for (unsigned flavor = 0; flavor < 2U; ++flavor) {
                for (unsigned input_flavor = 0; input_flavor < 3U; ++input_flavor) {
                    wide_words += compare(s, rows, w, o, flavor, input_flavor, input_flavor == 0U);
                    ++wide_cases;
                }
            }
        }
    }
    for (const unsigned rows : {16U, 17U, 24U, 32U, 33U}) {
        for (const auto& [w, o] : std::array<std::pair<std::uint32_t, std::uint32_t>, 5>{
                 {{3072U, 1024U}, {1024U, 2048U}, {1568U, 33U}, {512U, 5U}, {256U, 64U}}}) {
            wide_words += compare_windowed_linear(s, rows, w, o, 0U, 0U, true);
            wide_words += compare_windowed_linear(s, rows, w, o, 1U, 2U, false);
            wide_cases += 2U;
        }
        wide_words += compare_windowed_group(s, rows, 3072U, 1024U, 576U, 0U, 0U);
        wide_words += compare_windowed_group(s, rows, 1568U, 64U, 32U, 1U, 2U);
        wide_cases += 2U;
    }
    std::cout << "q8_rows stock sites wide (R=16/32 + windowed linear/group): " << wide_cases << " cases, " << wide_words
              << " words bitwise == LinearF32 (STRIX_Q8_ROWS_WINDOW_MAX=" << q8_rows::q8_window_max_rows() << ")\n";
    // Verify launch_linear_rows_f32 keeps IU4 copy dispatch active for R=16/32 (falls back to <= 8-row IU4 windows).
    {
        const Case c(3072U, 1024U, 0U, 16U, 0U);
        const Iu4Copy copy(c);
        const auto ref = rows_r1(c, 16U, true, s);
        const auto before = q6p::iu4::launches.load();
        check(hipMemsetAsync(c.y->p, 0xa5, c.y->bytes, s), "poison");
        q8_rows::launch_linear_rows_f32(c.weights->as<const std::uint8_t>(), c.width, c.outputs, c.x->as<const float>(),
                                        c.y->as<float>(), 16U, true, c.bias->as<const float>(), s);
        check(hipStreamSynchronize(s), "sync");
        require(q6p::iu4::launches.load() - before == 2U, "windowed R=16 with IU4 copy must dispatch <= 8-row IU4 windows");
        require(c.y->words() == ref, "windowed R=16 IU4 copy differs from 1-row IU4");
    }
    std::size_t iu4_words = 0;
    constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 5> iu4_shapes{{{3072U, 1024U}, {1024U, 2048U}, {3072U, 1088U},
        {1024U, 72U}, {2048U, 512U}}};
    for (const auto& [w, o] : iu4_shapes) iu4_words += iu4_case(s, w, o);
    std::cout << "q8_rows stock sites IU4 copies (G16/G48/G32): dispatched, double reference, LinearRowsF32<2..8> equal "
                 "LinearF32 per row bitwise, Q8_0 bits back when suspended/unregistered: "
              << iu4_shapes.size() << " shapes, " << iu4_words << " words\n";
    if (::strix::levers::raw("STRIX_Q8_ROWS_BENCH")) {
        Buffer flush(256ULL << 20U);
        check(hipMemset(flush.p, 1, flush.bytes), "flush init");
        constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 10> bench{{{3072U, 16384U}, {3072U, 8192U},
            {1024U, 16384U}, {1024U, 8192U}, {8192U, 3072U}, {3072U, 1024U}, {3072U, 1536U}, {1536U, 3072U}, {3072U, 576U},
            {6144U, 2560U}}};
        for (const bool cold : {false, true})
            for (const auto& [w, o] : bench) {
                Case c(w, o, 0U, 32U, 0U);
                const double bytes = static_cast<double>(w / 32U) * o * 34.0;
                std::cout << "BENCH " << (cold ? "cold" : "warm") << " " << w << "->" << o << " vopd=" << (vopd ? vopd : "default")
                          << " win_max=" << q8_rows::q8_window_max_rows();
                for (const unsigned rows : {1U, 2U, 4U, 8U, 16U, 32U}) {
                    const float us = median_us(c, rows, cold, flush, s, true);
                    std::cout << " R" << rows << "=" << std::fixed << std::setprecision(1) << us << "us/" << std::setprecision(0)
                              << bytes / (static_cast<double>(us) * 1e3) << "GBs";
                }
                std::cout << '\n';
            }
        // IU4 copies at the MLA shapes of a 3072-wide model (gate 3072->16384 / 8192, query up 1024->16384 / 8192 / 2048):
        // the same sites, Q8_0 then the registered copy (GB/s over the bytes each form reads).
        constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 5> iu4_bench{{{3072U, 16384U}, {3072U, 8192U}, {1024U, 16384U},
            {1024U, 8192U}, {1024U, 2048U}}};
        for (const bool cold : {false, true})
            for (const auto& [w, o] : iu4_bench) {
                Case c(w, o, 0U, 8U, 0U);
                const double q8_bytes = static_cast<double>(w / 32U) * o * 34.0, iu4_bytes = static_cast<double>(w) * o * 0.53125;
                std::cout << "BENCH-IU4 " << (cold ? "cold" : "warm") << " " << w << "->" << o;
                for (const unsigned rows : {1U, 2U, 4U, 8U}) {
                    const float q8 = median_us(c, rows, cold, flush, s);
                    float iu4 = 0.0F;
                    {
                        const Iu4Copy copy(c);
                        iu4 = median_us(c, rows, cold, flush, s);
                    }
                    std::cout << " R" << rows << " q8=" << std::fixed << std::setprecision(1) << q8 << "us/" << std::setprecision(0)
                              << q8_bytes / (static_cast<double>(q8) * 1e3) << "GBs iu4=" << std::setprecision(1) << iu4 << "us/"
                              << std::setprecision(0) << iu4_bytes / (static_cast<double>(iu4) * 1e3) << "GBs";
                }
                std::cout << '\n';
            }
    }
    check(hipStreamDestroy(s), "stream");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "q8_rows stock fixture failed: " << error.what() << '\n';
    return 1;
}
