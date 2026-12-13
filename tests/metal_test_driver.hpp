#pragma once

#include "metal/core/runtime.hpp"
#include "strix/numeric/rsqrt_exact.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

// Test-only CPU evaluation of the embedded kernel expressions. This exercises
// indexing, tails, operand order and host binding. It cannot certify native
// floating point, MSL address spaces, barriers or hardware SIMD behavior.
namespace metal_test {
namespace lanes {

using uint = std::uint32_t;
using ulong = std::uint64_t;
using ushort = std::uint16_t;
using uchar = std::uint8_t;
using std::isfinite;
using std::min;
using std::sqrt;
struct uint2 { uint x, y; };
template<class T, class U> T as_type(U value) { return std::bit_cast<T>(value); }
namespace precise {
inline float rsqrt(float x) { return strix::numeric::rsqrt_correctly_rounded(x); }
}
enum class mem_flags { mem_threadgroup };
inline uint barriers = 0;
inline void threadgroup_barrier(mem_flags) { ++barriers; }

// Evaluate lanes from 31 down to 0. Only the lower half of each stage
// contributes to lane zero. Save its upper partners before they are needed.
inline uint current = 0, step = 0;
inline float broadcast = 0.0F;
inline std::array<std::array<float, 32>, 8> partners{};
inline float simd_shuffle_xor(float value, ushort d) {
    const auto index = step++;
    if (d != (16U >> (index % 5))) throw std::runtime_error("shuffle order");
    auto& bank = partners.at(index / 5);
    if (current >= d && current < 2U * d) bank.at(current) = value;
    return current < d ? bank.at(current + d) : 0.0F;
}
inline float simd_broadcast(float value, ushort from) {
    if (from != 0) throw std::runtime_error("broadcast source");
    if (current == 0) broadcast = value;
    return broadcast;
}

#include "strix_metal_test_kernels.inc"

} // namespace lanes

class TestDriver final : public strix::metal::detail::Driver {
    struct Memory final : strix::metal::detail::Storage {
        explicit Memory(std::size_t n) {
            bytes = n;
            data = static_cast<std::byte*>(::operator new(n, std::align_val_t{64}));
            std::memset(data, 0, n);
            identity = data;
        }
        ~Memory() override { ::operator delete(data, std::align_val_t{64}); }
    };
    static std::vector<float> read(const strix::metal::detail::View& view) {
        std::vector<float> values(view.bytes / sizeof(float));
        std::memcpy(values.data(), view.storage->data + view.offset, view.bytes);
        return values;
    }
    void evaluate(const strix::metal::detail::Dispatch& op) const {
        namespace d = strix::metal::detail;
        const auto& [source, scale, result] = op.buffers;
        const auto x = source.storage ? read(source) : std::vector<float>{};
        std::vector<float> y(result.bytes / sizeof(float), std::numeric_limits<float>::quiet_NaN());
        const auto grid = static_cast<std::uint32_t>(op.groups_x * op.threads);
        if (const auto* p = std::get_if<d::RmsNormParameters>(&op.parameters)) {
            const lanes::RmsNormParameters params{p->width, p->rows, p->use_scale, p->epsilon};
            const auto w = read(scale);
            if (op.kernel == d::Kernel::rms) {
                for (std::uint32_t i = 0; i < grid; ++i) lanes::rms_norm(x.data(), w.data(), y.data(), params, i);
            } else {
                const auto n = static_cast<std::uint32_t>(op.threads);
                for (std::uint32_t row = 0; row < op.groups_x; ++row) {
                    if (op.kernel == d::Kernel::columns) {
                        for (lanes::current = 0; lanes::current < n; ++lanes::current)
                            lanes::rms_norm_columns(x.data(), w.data(), y.data(), params, row, lanes::current, n);
                    } else {
                        // Descending lanes also model the shared-memory tree.
                        // Each upper partner has finished writing by the time
                        // a lower lane reads it. Replay stores after lane zero.
                        const auto width = static_cast<std::uint32_t>(reported.simd_width);
                        if (!width) throw std::logic_error("missing simulated SIMD width");
                        for (std::uint32_t i = 0; i < 2U * n - 1; ++i) {
                            lanes::current = i < n ? n - 1 - i : i - n + 1;
                            lanes::step = 0;
                            lanes::barriers = 0;
                            lanes::rms_norm_wave32(x.data(), w.data(), y.data(), params, row,
                                                   lanes::current, lanes::current % width, width);
                            if (lanes::barriers != (width == 32 ? 0U : 6U))
                                throw std::logic_error("divergent RMSNorm barrier count");
                        }
                    }
                }
            }
        } else if (const auto* matrix = std::get_if<d::MatrixParameters>(&op.parameters)) {
            const lanes::MatrixParameters params{matrix->width, matrix->rows, matrix->index_or_count,
                                                 static_cast<lanes::uint>(matrix->format), matrix->row_bytes};
            const auto* weights = reinterpret_cast<const unsigned char*>(scale.storage->data + scale.offset);
            if (op.kernel == d::Kernel::gather) {
                for (std::uint32_t col = 0; col < grid; ++col) lanes::gather_row(weights, y.data(), params, col);
            } else {
                for (std::uint32_t r = 0; r < op.groups_y; ++r)
                    for (std::uint32_t col = 0; col < op.groups_x; ++col)
                        for (std::uint32_t lane = 32; lane != 0; --lane) {
                            lanes::current = lane - 1;
                            lanes::step = 0;
                            lanes::dense_linear(x.data(), weights, y.data(), params, {col, r}, lanes::current);
                        }
            }
        } else {
            const auto rope = std::get<d::RopeParameters>(op.parameters);
            const auto angles = read(scale);
            for (std::uint32_t r = 0; r < op.groups_y; ++r)
                for (std::uint32_t i = 0; i < grid; ++i)
                    lanes::rope_pairs(x.data(), angles.data(), y.data(), {rope.width, rope.heads, rope.pairs}, {i, r});
        }
        std::memcpy(result.storage->data + result.offset, y.data(), result.bytes);
    }

public:
    TestDriver() {
        info.max_buffer_bytes = 16U << 20;
        info.recommended_working_set = 64U << 20;
        info.max_threads = 128;
    }
    strix::metal::detail::Limits reported{32, 128};
    strix::metal::detail::Kernel kernel{};
    std::size_t allocations = 0, submissions = 0, last_count = 0, threads = 0, groups = 0;
    bool fail = false;

    std::shared_ptr<strix::metal::detail::Storage> allocate(std::size_t bytes) override {
        ++allocations;
        return std::make_shared<Memory>(bytes);
    }
    strix::metal::detail::Limits limits(strix::metal::detail::Kernel) override { return reported; }
    void submit(std::span<const strix::metal::detail::Dispatch> ops) override {
        ++submissions;
        last_count = ops.size();
        for (const auto& op : ops) {
            validate_bindings(op);
            kernel = op.kernel;
            threads = op.threads;
            groups = op.groups_x;
            evaluate(op);
        }
        if (fail) throw std::runtime_error("test completion failure");
    }
};

} // namespace metal_test
