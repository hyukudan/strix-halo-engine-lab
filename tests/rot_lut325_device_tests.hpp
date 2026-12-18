#pragma once

// Same checks and data on both backends and for every H64 pair format. Run with one visible device. The including
// file names the backend (namespace test_gpu) and may select the format: STRIX_PAIR_TEST_FORMAT is its namespace under
// strix::core and STRIX_PAIR_TEST_NAME its printed name; the default is rot-lut325.
#ifndef STRIX_PAIR_TEST_FORMAT
#define STRIX_PAIR_TEST_FORMAT rot_lut325
#define STRIX_PAIR_TEST_NAME "rot-lut325"
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace test_gpu {
namespace rl = strix::core::STRIX_PAIR_TEST_FORMAT;

inline void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline void gpu(decltype(success) e) {
    if (e != success) throw std::runtime_error(message(e));
}

template <class T>
class Buffer {
    T* data_ = nullptr;
    std::size_t size_{};
public:
    explicit Buffer(std::span<const T> host) : size_(host.size()) {
        if (!size_) return;
        void* ptr = nullptr;
        gpu(allocate(&ptr, host.size_bytes()));
        data_ = static_cast<T*>(ptr);
        const auto status = copy(data_, host.data(), host.size_bytes(), h2d);
        if (status != success) release(ptr);
        gpu(status);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data_) release(data_); }
    std::span<T> span() const { return {data_, size_}; }
    std::vector<T> read() const {
        std::vector<T> result(size_);
        gpu(copy(result.data(), data_, span().size_bytes(), d2h));
        return result;
    }
};

inline std::vector<float> random_values(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> x(n);
    for (auto& f : x) f = static_cast<float>(static_cast<int>(rng() % 8191) - 4095) * 0.000071F;
    return x;
}

inline void exercise(rl::Shape s, unsigned inputs, unsigned top, bool combine, bool slot_inputs) {
    const auto p = rl::plan(s, inputs, top, slot_inputs, combine);
    check(bool(p), "plan");
    auto weights = random_values(s.weights(), s.columns);
    std::fill_n(weights.begin(), 64, 0.F);
    for (unsigned i = 64; i < 128; ++i) weights[i] *= 0x1p-16F;  // subnormal binary16 scale
    const auto image = rl::pack(s, weights);
    const auto matrix = rl::View::open(rl::bytes(image));
    const auto x = random_values(p.x_floats, inputs);
    std::vector<std::uint32_t> ids(inputs * top);
    std::vector<float> coefficients(combine ? ids.size() : 0U);
    for (unsigned i = 0; i < ids.size(); ++i) {
        ids[i] = (5 * i + i / top) % s.experts;
        if (combine) coefficients[i] = 0.031F * static_cast<float>(i % 7);
    }
    std::vector<float> reference(p.output_floats);
    if (top) rl::moe(matrix, x, inputs, {ids, coefficients, slot_inputs}, reference);
    else rl::gemv(matrix, x, inputs, reference);
    constexpr float guard = -1234.5F;
    const Buffer<std::uint8_t> db(matrix.bytes());
    const Buffer<float> dx(x), dc(coefficients);
    const Buffer<std::uint32_t> di(ids);
    const Buffer<float> dy(std::vector<float>(reference.size() + 2, guard));
    const Buffer<float> scratch(std::vector<float>(p.scratch_floats + 8, guard));
    auto output = dy.span().subspan(1, reference.size());
    const auto workspace = scratch.span().subspan(4, p.scratch_floats);
    rl::Launch args{s, inputs, db.span(), dx.span(), output, workspace, {di.span(), dc.span(), slot_inputs}};
    auto short_args = args;
    short_args.scratch = workspace.first(workspace.size() - 1);
    check(launch(short_args, nullptr) == invalid, "short scratch accepted");
    gpu(launch(args, nullptr));
    const auto y = dy.read();
    const auto tmp = scratch.read();
    check(y.front() == guard && y.back() == guard && tmp[3] == guard && tmp[tmp.size()-4] == guard,
          "device write outside destination");
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (std::bit_cast<unsigned>(y[i+1]) != std::bit_cast<unsigned>(reference[i])) {
            std::fprintf(stderr, "R=%u N=%u K=%u top=%u slot=%d combine=%d i=%zu actual=%a expected=%a\n",
                         inputs, s.rows, s.columns, top, int(slot_inputs), int(combine), i,
                         static_cast<double>(y[i+1]), static_cast<double>(reference[i]));
            throw std::runtime_error("FP32 mismatch");
        }
    }
    if (top) {
        ids[0] = s.experts;
        gpu(copy(di.span().data(), ids.data(), sizeof(ids[0]), h2d));
        gpu(launch(args, nullptr));
        check(std::isnan(dy.read()[1]), "invalid expert did not poison output");
    }
}
}  // namespace test_gpu

int main() try {
    using namespace test_gpu;
    int devices = 0;
    const auto status = count(&devices);
    if (status == no_device || status == no_driver || (status == success && devices == 0)) return 77;
    gpu(status);
    if (devices != 1) {
        std::puts("Select one visible device for " STRIX_PAIR_TEST_NAME " parity");
        return 77;
    }
    Properties prop{};
    gpu(properties(&prop));
    if (prop.warpSize != 32) return 77;
    std::printf(STRIX_PAIR_TEST_NAME " device=%s wave=%d\n", prop.name, prop.warpSize);
    for (unsigned r = 1; r <= 16; ++r) exercise({5, 2048}, r, 0, false, false);
    for (unsigned l : {1U, 2U, 4U, 8U, 16U, 32U})
        exercise({96 / l, 64 * l * 3}, 4, 0, false, false);
    for (unsigned r : {1U, 2U, 7U, 16U}) {
        // Three K steps, an incomplete wave group and partial verify tiles.
        exercise({5, 6144}, r, 0, false, false);
        exercise({6, 3072, 5}, r, 2, true, true);
    }
    for (unsigned r : {1U, 4U, 8U, 16U}) {
        exercise({12, 512, 7}, r, 3, false, false);
        exercise({12, 512, 7}, r, 3, true, false);
        exercise({5, 2048, 7}, r, 3, true, true);
    }
    std::puts(STRIX_PAIR_TEST_NAME " PASS dense=26 routed=16 exact-fp32 guard/refusal checks");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, STRIX_PAIR_TEST_NAME " device test: %s\n", e.what());
    return 1;
}
