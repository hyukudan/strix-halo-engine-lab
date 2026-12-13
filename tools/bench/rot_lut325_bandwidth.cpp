// One synthetic projection, including the input transform and optional
// ordered combine. All routed slots visit distinct experts. The numerator
// is the unique image size, not a hardware counter of DRAM transactions.
#if defined(STRIX_ROT325_BENCH_CUDA)
#include "strix/cuda/core/rot_lut325.hpp"
#define GPU(name) cuda##name
using strix::cuda::core::rot_lut325::launch;
#else
#include "strix/hip_rot_lut325_launcher.hpp"
#define GPU(name) hip##name
using strix::hip_rot_lut325::launch;
#endif

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
namespace rl = strix::core::rot_lut325;

void check(GPU(Error_t) status) {
    if (status != GPU(Success)) throw std::runtime_error(GPU(GetErrorString)(status));
}

unsigned number(std::string_view text) {
    unsigned n = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("expected an unsigned integer");
    return n;
}

template <class T>
struct Buffer {
    std::span<T> data;
    explicit Buffer(std::size_t n) {
        if (!n) return;
        void* p = nullptr;
        check(GPU(Malloc)(&p, n * sizeof(T)));
        data = {static_cast<T*>(p), n};
    }
    explicit Buffer(std::span<const T> source) : Buffer(source.size()) {
        if (!data.empty()) check(GPU(Memcpy)(data.data(), source.data(), data.size_bytes(), GPU(MemcpyHostToDevice)));
    }
    ~Buffer() { if (data.data()) (void)GPU(Free)(data.data()); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Event {
    GPU(Event_t) value{};
    Event() { check(GPU(EventCreate)(&value)); }
    ~Event() { (void)GPU(EventDestroy)(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void tag(rl::Tile& tile, rl::Shape shape) {
    const unsigned words[]{rl::kMagic, shape.rows, shape.columns, shape.experts};
    for (unsigned l = 0; l < rl::kLanes; ++l) {
        const auto nibble = (words[l / 8] >> (4 * (l % 8))) & 15U;
        tile.bytes[rl::kScaleOffset + 2*l] = static_cast<std::uint8_t>(nibble);
        tile.bytes[rl::kScaleOffset + 2*l + 1] = 0x50;  // scale = 2^-5
    }
}

// Use all pair codes. Keep one panel per expert as a small CPU oracle.
rl::Image generate(rl::Shape shape, rl::Shape panel, std::mt19937& rng, rl::Image& sample) {
    rl::Image image(shape.bytes() / rl::kTileBytes);
    for (auto& tile : image) {
        for (unsigned i = 0; i < rl::kScaleOffset; i += 4) {
            const auto code = rng();
            for (unsigned b = 0; b < 4; ++b) tile.bytes[i+b] = static_cast<std::uint8_t>(code >> (8*b));
        }
        tag(tile, shape);
    }
    sample.resize(panel.bytes() / rl::kTileBytes);
    for (unsigned e = 0; e < shape.experts; ++e)
        for (std::size_t j = 0; j < panel.tiles_per_expert(); ++j) {
            auto& tile = sample[e * panel.tiles_per_expert() + j];
            tile = image[e * shape.tiles_per_expert() + j];
            tag(tile, panel);
        }
    return image;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 6) throw std::invalid_argument("usage: rot-lut325-bench N K R TOP_K SAMPLES (0 = dense TOP_K)");
    const unsigned r = number(argv[3]), top = number(argv[4]), samples = number(argv[5]);
    if (!r || r > rl::kMaxInputs || top > 65535U / r || !samples) throw std::invalid_argument("invalid workload");
    const rl::Shape shape{number(argv[1]), number(argv[2]), top ? r * top : 1U};
    const auto p = rl::plan(shape, r, top, false, top != 0);
    if (!p) throw std::invalid_argument("incomplete tile or unsupported shape");
    int count = 0;
    check(GPU(GetDeviceCount)(&count));
    if (count != 1) throw std::runtime_error("select exactly one visible device");
#if defined(STRIX_ROT325_BENCH_CUDA)
    cudaDeviceProp properties{};
#else
    hipDeviceProp_t properties{};
#endif
    check(GPU(GetDeviceProperties)(&properties, 0));
    if (properties.warpSize != 32) throw std::runtime_error("requires Wave32 or warp32");
    std::size_t available = 0, total = 0;
    check(GPU(MemGetInfo)(&available, &total));
    for (auto n : {shape.bytes(), p.x_floats * sizeof(float), p.output_floats * sizeof(float),
                   p.scratch_floats * sizeof(float), r * top * (sizeof(float) + sizeof(std::uint32_t))}) {
        if (n > available) throw std::runtime_error("insufficient free device memory");
        available -= n;
    }

    std::mt19937 rng(325);
    const rl::Shape panel{rl::kLanes / shape.lanes(), shape.columns, shape.experts};
    rl::Image sample;
    const auto image = generate(shape, panel, rng, sample);
    const Buffer<std::uint8_t> db(rl::View::open(rl::bytes(image)).bytes());
    std::vector<std::uint32_t> ids(r * top);
    std::iota(ids.begin(), ids.end(), 0U);
    std::vector<float> coefficients(ids.size(), top ? 1.F / static_cast<float>(top) : 0.F), x(p.x_floats);
    for (auto& v : x) v = static_cast<float>(rng() % 1024U) / 512.F - 1.F;
    const Buffer<std::uint32_t> di(ids);
    const Buffer<float> dc(coefficients), dx(x), dy(p.output_floats), scratch(p.scratch_floats);
    const rl::Launch args{shape, r, db.data, dx.data, dy.data, scratch.data, {di.data, dc.data, false}};
    check(launch(args, nullptr));
    const auto small = rl::View::open(rl::bytes(sample));
    std::vector<float> expected(r * panel.rows), first(panel.rows);
    if (top) rl::moe(small, x, r, {ids, coefficients, false}, expected);
    else rl::gemv(small, x, r, expected);
    for (unsigned i = 0; i < r; ++i) {
        check(GPU(Memcpy)(first.data(), dy.data.data() + std::size_t{i} * shape.rows,
                          first.size() * sizeof(float), GPU(MemcpyDeviceToHost)));
        for (unsigned j = 0; j < panel.rows; ++j)
            if (std::bit_cast<unsigned>(first[j]) != std::bit_cast<unsigned>(expected[i*panel.rows+j]))
                throw std::runtime_error("FP32 panel comparison failed");
    }

    Event begin, end;
    std::vector<float> ms(samples);
    check(launch(args, nullptr));  // discarded warmup after the host check
    for (auto& dt : ms) {
        check(GPU(EventRecord)(begin.value, nullptr));
        check(launch(args, nullptr));
        check(GPU(EventRecord)(end.value, nullptr));
        check(GPU(EventSynchronize)(end.value));
        check(GPU(EventElapsedTime)(&dt, begin.value, end.value));
        if (!(dt > 0)) throw std::runtime_error("unresolved timer interval");
    }
    std::sort(ms.begin(), ms.end());
    const double median = 0.5 * (ms[(samples-1)/2] + ms[samples/2]);
    std::printf("rot-lut325 device=\"%s\" N=%u K=%u R=%u top_k=%u bytes=%zu samples=%u "
                "panel=EXACT median_ms=%.6f unique_weight_GB_s=%.3f\n",
                properties.name, shape.rows, shape.columns, r, top, shape.bytes(), samples,
                median, static_cast<double>(shape.bytes()) / (median * 1.0e6));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "rot-lut325: %s\n", e.what());
    return 1;
}
