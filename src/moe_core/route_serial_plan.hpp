#pragma once
// Plan of the serial-lane route projection (include/strix/moe/route_project.hpp, RouteLaneDot<Acc, 1>): router logit
// z[r][e] = the one-lane chain over x[r] and weight row e, elements 0 .. hidden - 1 folded in ascending order from +0 by
// Acc::step, no butterfly. Backend-neutral: the tile geometry and the form choice live here, a backend holds only the
// bodies (CUDA: src/cuda/core/route_project_serial.cuh). The order of work across threads is free; each logit's chain is
// the contract, so every form gives the same bits for any number of rows.
//
// Forms:
//   staged (rows <= RouteSerialStaged::max_rows, 16-bit weights): grid (experts / 32, rows) x 128 threads; a block
//     stages 256-column chunks of 32 weight rows and of x through shared memory (the next chunk in registers) and
//     thread t < 32 runs the chain of expert e0 + t. One block row per token: the decode / verify router step. A
//     block waits once per chunk for its loads (measured: 128-column chunks, 32 waits at 4096 inputs, 20.5 us).
//   tiled (any other admitted geometry): grid (ceil(rows / 64), ceil(experts / 64)) x 256 threads; a block stages
//     32-column chunks of 64 x rows and 64 weight rows (widened to float) in shared memory, the next chunk in
//     registers; each thread owns 4 rows x 4 experts and runs their 16 chains interleaved. The prefill router.
// Work per logit is the same chain in both forms; the tiled form reads each staged operand once per 4 chains instead
// of once per chain, so a block does 16 chain steps per two shared loads.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ROUTE_SERIAL_HD __host__ __device__
#else
#define STRIX_ROUTE_SERIAL_HD
#endif

namespace strix::moe_core {

struct RouteSerialStaged {
    static constexpr unsigned experts = 32, k = 256, threads = 128, max_rows = 4;
};

struct RouteSerialTiled {
    static constexpr unsigned rows = 64, experts = 64, k = 32, threads = 256;
    static constexpr unsigned row_regs = 4, expert_regs = 4;  // accumulators per thread: row_regs x expert_regs
    // A warp is 8 expert groups x 4 row groups (its shared loads: 4 distinct x vectors, 8 distinct weight vectors).
    static constexpr unsigned lane_x = 8, lane_y = 4;
    static constexpr unsigned groups_x = experts / expert_regs, groups_y = rows / row_regs;
    static constexpr unsigned warps_x = groups_x / lane_x, warps_y = groups_y / lane_y;
    static_assert(lane_x * lane_y == 32 && warps_x * warps_y * 32 == threads);
    static_assert(k * rows % threads == 0 && k * experts % threads == 0);
    static constexpr unsigned x_per_thread = k * rows / threads, w_per_thread = k * experts / threads;
    static constexpr unsigned x_stride = rows + 4, w_stride = experts + 4;  // shared row pitch (16-byte vectors)
};

// Index maps shared by the bodies and the host replay (tests/route_serial_plan_tests.cpp).
struct RouteSerialSlot {
    unsigned major = 0, column = 0;  // tile-local row / expert, chunk-local column (staged weights: column pair)
};
// Staged form: element q of thread t's weight pairs (Q = experts * k / 2 / threads per thread).
STRIX_ROUTE_SERIAL_HD constexpr RouteSerialSlot staged_pair(unsigned t, unsigned q) {
    const unsigned j = t + RouteSerialStaged::threads * q;
    return {j / (RouteSerialStaged::k / 2), j % (RouteSerialStaged::k / 2)};
}
// Tiled form: element q of thread t's x (or weight) chunk.
STRIX_ROUTE_SERIAL_HD constexpr RouteSerialSlot tiled_slot(unsigned t, unsigned q) {
    const unsigned j = t + RouteSerialTiled::threads * q;
    return {j / RouteSerialTiled::k, j % RouteSerialTiled::k};
}
// Tiled form: thread t owns rows 4 gy .. 4 gy + 3 and experts 4 gx .. 4 gx + 3 of its tile.
struct RouteSerialGroup {
    unsigned gx = 0, gy = 0;
};
STRIX_ROUTE_SERIAL_HD constexpr RouteSerialGroup tiled_group(unsigned t) {
    using T = RouteSerialTiled;
    const unsigned lane = t % 32U, warp = t / 32U;
    return {(warp % T::warps_x) * T::lane_x + lane % T::lane_x, (warp / T::warps_x) * T::lane_y + lane / T::lane_x};
}

enum class RouteSerialForm : std::uint8_t { none, staged, tiled };

struct RouteSerialPlan {
    RouteSerialForm form = RouteSerialForm::none;
    unsigned grid_x = 0, grid_y = 0, threads = 0;
    [[nodiscard]] constexpr bool valid() const noexcept { return form != RouteSerialForm::none; }
};

// rows: tokens; weight_bytes: bytes per weight element (2 = FP16 / BF16, 4 = FP32). none = not admitted (no rows,
// hidden not a whole number of chunks, or a grid over the backend limits max_grid_x / max_grid_y).
[[nodiscard]] constexpr RouteSerialPlan plan_route_serial(std::size_t rows, unsigned experts, unsigned hidden,
                                                          unsigned weight_bytes, unsigned max_grid_x = 0x7fffffffU,
                                                          unsigned max_grid_y = 65535U) noexcept {
    using S = RouteSerialStaged;
    using T = RouteSerialTiled;
    if (rows == 0 || experts == 0 || hidden == 0 || (weight_bytes != 2 && weight_bytes != 4)) return {};
    if (rows <= S::max_rows && weight_bytes == 2 && experts % S::experts == 0 && hidden % S::k == 0)
        return {RouteSerialForm::staged, experts / S::experts, static_cast<unsigned>(rows), S::threads};
    if (hidden % T::k != 0) return {};
    const std::size_t gx = (rows - 1) / T::rows + 1, gy = (experts - 1) / T::experts + 1;
    if (gx > max_grid_x || gy > max_grid_y) return {};
    return {RouteSerialForm::tiled, static_cast<unsigned>(gx), static_cast<unsigned>(gy), T::threads};
}

}  // namespace strix::moe_core
