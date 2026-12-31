#pragma once
// Backend-neutral plan of the EXACT screened greedy LM head: the device-state records, the plane view, the scratch layout,
// the launch-argument contract and the resident-screen build logic (shape admission, host plane, bound, scratch size).
// No HIP or CUDA type appears here: a backend contributes only kernel bodies and its allocator / copy calls
// (core/hip_screened_head.hpp, cuda/core/head_screened.cuh). The math and the invariant are in core/screened_head.hpp.
// The rescore trait (end of this file) is the FAST form: exact rows for the largest scores of an approximate head.
#include "strix/device/decode_geometry.hpp"
#include "core/byte_range.hpp"
#include "core/screened_head.hpp"
#include "core/screened_head_candidates.hpp"
#include "strix/env_flags.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strix::core::screened_head_plan {

inline constexpr unsigned kCompactThreads = 256U;
inline constexpr unsigned kPass1Waves = 8U;      // waves / warps (rows in flight) per pass-1 block
inline constexpr unsigned kAllRows = 0xffffffffU;
inline constexpr unsigned kMaxWidth = 8192U;     // x is staged in shared memory (width * 4 bytes <= 32 KiB)
inline constexpr unsigned kCapacity = 16384U;    // candidate capacity of a resident screen

struct State {
    float nx;
    unsigned flag, count, lkey;
};

// Device view of a built plane (screened_head::Plane uploaded as three buffers).
struct PlaneView {
    const std::uint8_t* data;
    const float* residual;
    const float* amplitude;
    std::size_t row_bytes, scales_offset;
    float max_amplitude;
    unsigned rows, width, bits;
};

struct HeadSpec {
    const std::uint16_t* weights;  // incumbent BF16 rows [>= rows][width], 16-byte aligned (null for Q8_0)
    unsigned rows, width;
    float softcap;                 // 0 = identity transform (no softcap, argmax of raw FP32 logits)
    screened_head_candidates::View candidates{};
    // Q8_0 incumbent binding: when non-null, pass-2 uses mapped_rows<q8_0> with this data.
    const std::uint8_t* q8_data = nullptr;
    std::size_t q8_row_bytes = 0;
    const std::uint8_t* q6k_data = nullptr; // tight GGUF rows, HIP single-row greedy only
};

struct Grids {
    unsigned pass1 = 640U, compact = 256U, pass2 = 1024U;
};

// Scratch: State | ids[capacity] | upper[rows] | y[max(capacity, rows)], each part 256-byte aligned.
struct ScratchLayout {
    std::size_t ids, upper, y, bytes;
};
constexpr ScratchLayout scratch_layout(unsigned rows, unsigned capacity) noexcept {
    const auto up = [](std::size_t v) { return (v + 255U) / 256U * 256U; };
    ScratchLayout l{};
    l.ids = 256U;
    l.upper = l.ids + up(std::size_t{capacity} * 4U);
    l.y = l.upper + up(std::size_t{rows} * 4U);
    l.bytes = l.y + up(std::size_t{rows > capacity ? rows : capacity} * 4U);
    return l;
}

// True when a screen may be built for this head shape (softcap must be finite and > 0: the transform the screen proves
// monotone).
// The rows / width / plane part of the shape, whatever the post-transform (the unimodal hinge screen checks its own
// transform with screened_head::prove_unimodal; HeadSpec.softcap is unused there). HIP only: no CUDA body takes it.
inline bool head_shape_supported(const void* device_weights, unsigned rows, unsigned width,
                                 unsigned bits) noexcept {
    return device_weights && rows != 0U && width <= kMaxWidth && width % 16U == 0U &&
           screened_head::layout_supported(width, bits) && rows < (1U << 30U);
}
inline bool shape_supported(const void* device_weights, unsigned rows, unsigned width, float softcap,
                            unsigned bits) noexcept {
    return head_shape_supported(device_weights, rows, width, bits) && softcap > 0.0F && std::isfinite(softcap);
}

// First failing condition of a launch (diagnostics: an owner or a harness names it instead of a bare invalid-value
// status). Host only, no device query; none == the launch contract holds.
enum class LaunchFault : std::uint8_t {
    none,
    missing_x,
    missing_scratch,
    missing_weights,
    candidates,
    capacity,
    plane_rows,
    plane_width,
    bound_width,
    width,
    plane_layout,
    x_alignment,
    weights_alignment,
    plane_alignment,
    scratch_alignment,
    grids,
    rows,
    lanes,
    pass1_lanes,
    x_stride,
};
inline constexpr std::array<std::string_view, 20> kLaunchFaultNames{
    "none", "missing x", "missing scratch", "missing weights", "invalid packed candidates", "capacity 0",
    "plane rows != head rows", "plane width != head width", "bound width != head width", "width over kMaxWidth or not 16-aligned",
    "plane layout unsupported or row bytes not 16-aligned", "x not 16-byte aligned", "weights not 16-byte aligned",
    "plane not 16-byte aligned", "scratch not 256-byte aligned", "a zero grid", "rows >= 2^30",
    "lanes 0 or over kMaxLanes", "pass-1 lanes not a power of two covering the lanes", "x stride below width or not 4-aligned"};
static_assert(kLaunchFaultNames.size() == static_cast<std::size_t>(LaunchFault::x_stride) + 1U, "one name per fault");
constexpr std::string_view launch_fault_name(LaunchFault fault) noexcept {
    const auto i = static_cast<std::size_t>(fault);
    return i < kLaunchFaultNames.size() ? kLaunchFaultNames[i] : std::string_view{"unknown"};
}

// Launch-argument contract shared by every backend (all pointers are device pointers; alignment is checked on the value).
inline LaunchFault launch_args_fault(const PlaneView& plane, const screened_head::Bound& bound, const HeadSpec& head,
                                     const float* x, const std::uint8_t* scratch, unsigned capacity,
                                     const Grids& grids) noexcept {
    const bool packed = head.candidates.format != screened_head_candidates::Format::none;
    const void* weights = head.q8_data ? static_cast<const void*>(head.q8_data)
                                       : static_cast<const void*>(head.weights);
    if (head.q6k_data) {
        if (packed || weights || head.width % 256U || head.softcap != 0.0F) return LaunchFault::candidates;
        weights = head.q6k_data;
    }
    if (packed) {
        if (!screened_head_candidates::valid(head.candidates, head.width)) return LaunchFault::candidates;
        weights = head.candidates.data;
    }
    const auto misaligned = [](const void* p, std::uintptr_t to) { return reinterpret_cast<std::uintptr_t>(p) % to != 0U; };
    if (!x) return LaunchFault::missing_x;
    if (!scratch) return LaunchFault::missing_scratch;
    if (!weights) return LaunchFault::missing_weights;
    if (capacity == 0U) return LaunchFault::capacity;
    if (plane.rows != head.rows) return LaunchFault::plane_rows;
    if (plane.width != head.width) return LaunchFault::plane_width;
    if (bound.width != head.width) return LaunchFault::bound_width;
    if (head.width > kMaxWidth || head.width % 16U != 0U) return LaunchFault::width;
    if (!screened_head::layout_supported(head.width, plane.bits) || plane.row_bytes % 16U != 0U)
        return LaunchFault::plane_layout;
    if (misaligned(x, 16U)) return LaunchFault::x_alignment;
    if (misaligned(weights, 16U)) return LaunchFault::weights_alignment;
    if (misaligned(plane.data, 16U)) return LaunchFault::plane_alignment;
    if (misaligned(scratch, 256U)) return LaunchFault::scratch_alignment;
    if (grids.pass1 == 0U || grids.compact == 0U || grids.pass2 == 0U) return LaunchFault::grids;
    if (head.rows >= (1U << 30U)) return LaunchFault::rows;
    return LaunchFault::none;
}
inline bool launch_args_valid(const PlaneView& plane, const screened_head::Bound& bound, const HeadSpec& head,
                              const float* x, const std::uint8_t* scratch, unsigned capacity, const Grids& grids) noexcept {
    return launch_args_fault(plane, bound, head, x, scratch, capacity, grids) == LaunchFault::none;
}

// Host result of the resident-screen build: the plane (to upload as three buffers), the bound, the scratch size.
struct ResidentPlan {
    screened_head::Plane plane;
    screened_head::Bound bound{};
    ScratchLayout layout{};
    bool usable = false;
    [[nodiscard]] std::size_t device_bytes() const noexcept { return plane.bytes() + layout.bytes; }
};

// host_weights: the live rows [rows][width] BF16 bits (copied from the resident head once at load).
inline ResidentPlan plan_resident(std::span<const std::uint16_t> host_weights, unsigned rows, unsigned width,
                                  unsigned bits) {
    ResidentPlan plan;
    // Rows are independent: built on up to 16 host threads (same bytes as one thread).
    const unsigned threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    plan.plane = screened_head::build_plane(host_weights, width, rows, bits, threads);
    if (!plan.plane.usable) return plan;
    plan.layout = scratch_layout(rows, kCapacity);
    plan.bound = screened_head::make_bound(width);
    plan.usable = true;
    return plan;
}

// Q8_0 incumbent: plane built from Q8_0 host weights (each row: (width/32) blocks of {FP16 scale, 32 int8 codes}).
// Default 4-bit plane (8-bit is the same bandwidth as Q8_0 itself, so pass-1 would save nothing).
inline constexpr unsigned kQ8PlaneBits = 4U;

inline unsigned qwen_cli_q8_plane_bits() {
    const char* raw = envcfg::text("STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS");
    if (!raw || !*raw) return kQ8PlaneBits;
    const std::string_view value{raw};
    if (value == "4") return 4U;
    if (value == "6") return 6U;
    throw std::invalid_argument("STRIX_QWEN_CLI_SCREENED_LM_HEAD_BITS must be 4 or 6");
}

inline ResidentPlan plan_resident_q8(const std::uint8_t* host_q8, std::size_t q8_row_bytes,
                                     unsigned rows, unsigned width, unsigned bits) {
    ResidentPlan plan;
    const unsigned threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    plan.plane = screened_head::build_plane_rows(width, rows, bits, threads,
        [host_q8, q8_row_bytes, width](unsigned row, std::span<float> output) {
            const auto* base = host_q8 + std::size_t{row} * q8_row_bytes;
            for (unsigned g = 0; g < width / 32U; ++g) {
                std::uint16_t scale_bits;
                std::memcpy(&scale_bits, base + g * 34U, 2U);
                const unsigned se = (scale_bits >> 10U) & 0x1fU;
                const unsigned sm = scale_bits & 0x3ffU;
                const unsigned ss = (scale_bits >> 15U) & 1U;
                float scale = 0.0F;
                if (se == 0U) {
                    if (sm != 0U) scale = std::ldexp(static_cast<float>(sm), -24);
                } else if (se < 31U) {
                    scale = std::ldexp(static_cast<float>(sm | 0x400U), static_cast<int>(se) - 25);
                } else {
                    scale = sm == 0U ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
                }
                if (ss) scale = -scale;
                const auto* codes = reinterpret_cast<const std::int8_t*>(base + g * 34U + 2U);
                for (unsigned k = 0; k < 32U; ++k)
                    output[g * 32U + k] = scale * static_cast<float>(codes[k]);
            }
        });
    if (!plan.plane.usable) return plan;
    plan.layout = scratch_layout(rows, kCapacity);
    plan.bound = screened_head::make_bound(width);
    plan.usable = true;
    return plan;
}

inline ResidentPlan plan_resident_q6k(const std::uint8_t* host, std::size_t stride,
                                      unsigned rows, unsigned width, unsigned bits) {
    ResidentPlan plan;
    if (!head_shape_supported(host, rows, width, bits) || !width || width % 256U ||
        stride < width / 256U * 210U || stride > std::numeric_limits<std::size_t>::max() / rows) return plan;
    const unsigned threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    plan.plane = screened_head::build_plane_rows(width, rows, bits, threads,
        [host, stride, width](unsigned row, std::span<float> output) {
            const auto* base = host + std::size_t{row} * stride;
            for (unsigned g = 0; g < width / 256U; ++g)
                for (unsigned i = 0; i < 256U; ++i)
                    output[g * 256U + i] = weight::ggml_exact::q6_k_value(base + g * 210U, i);
        });
    if (!plan.plane.usable) return plan;
    plan.layout = scratch_layout(rows, kCapacity);
    plan.bound = screened_head::make_bound(width);
    plan.usable = true;
    return plan;
}

// The four-bit estimate is cheap enough to precede either packed image.
inline constexpr unsigned kPackedPlaneBits = 4U;
inline constexpr std::string_view kPackedCandidateIdentity = "packed-candidate-screen@1";

inline ResidentPlan plan_packed_resident(screened_head_candidates::View candidate_rows, unsigned rows, unsigned width) {
    namespace packed = screened_head_candidates;
    ResidentPlan plan;
    if (!packed::valid(candidate_rows, width) || !head_shape_supported(candidate_rows.data, rows, width, kPackedPlaneBits))
        return plan;
    const auto threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    const auto stride = packed::row_bytes(candidate_rows.format, width);
    plan.plane = screened_head::build_plane_rows(width, rows, kPackedPlaneBits, threads,
        [&](unsigned row, std::span<float> values) {
            const auto* source = candidate_rows.data + std::size_t{row} * stride;
            if (candidate_rows.format == packed::Format::int8_row) {
                for (unsigned i = 0; i < width; ++i)
                    values[i] = static_cast<float>(packed::int8_code(source[i])) * candidate_rows.scales[row];
            } else if (candidate_rows.tiled) {
                for (unsigned i = 0; i < width; ++i)
                    values[i] = lowprec::w6::tiled_scalar_value(candidate_rows.data, width, row, i);
            } else {
                for (unsigned i = 0; i < width; ++i) values[i] = lowprec::w6::scalar_value(source, width, i);
            }
        });
    if (!plan.plane.usable) return plan;
    // Use an eight-standard-deviation radius for the projection of an
    // isotropic residual. Alignment with real activations is measured
    // by the held-out quality gate for this packed-screen identity.
    const float radius = std::min(1.0F, 8.0F / std::sqrt(static_cast<float>(width)));
    for (unsigned row = 0; row < rows; ++row) {
        // The narrow projection uses BF16 activations, while pass 1
        // reads FP32. Allow one BF16 rounding radius in the shortlist.
        plan.plane.residual[row] = plan.plane.residual[row] * radius + plan.plane.amplitude[row] * 0x1p-8F;
    }
    plan.layout = scratch_layout(rows, kCapacity);
    plan.bound = screened_head::make_bound(width);
    plan.usable = true;
    return plan;
}

// read completes the device-to-host copy before returning.
template <class Read>
inline ResidentPlan read_packed_resident(screened_head_candidates::View source, unsigned rows, unsigned width,
                                        Read read) {
    namespace packed = screened_head_candidates;
    const unsigned stored_rows = source.tiled ? lowprec::w6::tiled_outputs(rows) : rows;
    std::vector<std::uint8_t> codes(std::size_t{stored_rows} * packed::row_bytes(source.format, width));
    std::vector<float> scales(source.scales ? rows : 0U);
    read(codes.data(), source.data, codes.size());
    if (!scales.empty()) read(scales.data(), source.scales, scales.size() * sizeof(float));
    return plan_packed_resident({codes.data(), scales.empty() ? nullptr : scales.data(), source.format, source.tiled},
                                rows, width);
}

// The device view of an uploaded plan.
inline PlaneView make_view(const ResidentPlan& plan, const void* data, const void* residual, const void* amplitude,
                           unsigned rows, unsigned width, unsigned bits) noexcept {
    return {static_cast<const std::uint8_t*>(data), static_cast<const float*>(residual),
            static_cast<const float*>(amplitude), plan.plane.layout.row_bytes, plan.plane.layout.scales_offset,
            plan.plane.max_amplitude, rows, width, bits};
}

// Off switch of every binding (EXACT: same token and status either way). STRIX_SCREENED_HEAD=0 restores the full head.
inline bool enabled() { return env_flag_default_on("STRIX_SCREENED_HEAD"); }

// Plane code width of the BF16 binding (EXACT at every width: the bound is rigorous, so a narrower plane only changes how
// many rows the BF16 rescore keeps). STRIX_SCREENED_HEAD_BITS=8 (default) | 4 | 2. Measured on gfx1151 (inkling2 C1 EXACT,
// K 2304, 201024 rows): 4 bits reads 1296 instead of 2448 B per row, pass 1 2181 -> 1801 us, pass 2 5.7 -> 7.3 us, same
// ids; the served route screens verify lanes (4-8) on this plane, which is not yet measured at 4 bits, so 8 stays default.
inline unsigned plane_bits() {
    static const unsigned bits = [] {
        constexpr unsigned table[] = {8U, 4U, 2U};
        return table[env_choice("STRIX_SCREENED_HEAD_BITS", 0U, {"8", "4", "2"})];
    }();
    return bits;
}

// ---- Lanes: several independent activation rows against the same head (cohort lanes, verify rows). ----
// Lane l has its own x (x + l * x_stride), its own State, candidate list, bounds and stored G(y), and its own pick
// (emitted as row l). Pass 1 reads each plane row once for a group of up to kMaxPass1Lanes lanes (the bytes that make the
// multi-row head worth screening); everything after pass 1 is per lane. One lane is the R=1 form, with the same
// scratch addresses as scratch_layout(rows, capacity).
inline constexpr unsigned kMaxLanes = 64U;
inline constexpr unsigned kMaxPass1Lanes = 8U;

// Scratch: State[lanes] | ids[lanes][capacity] | upper[lanes][rows] | y[lanes][max(capacity, rows)] | key2[lanes]; every
// lane's part starts on 256 bytes. Strides are in elements. key2 is the runner-up trait's second-largest lower bound.
struct LanesLayout {
    std::size_t ids, upper, y, key2, bytes;
    std::size_t ids_stride, upper_stride, y_stride;
};
constexpr LanesLayout lanes_layout(unsigned rows, unsigned capacity, unsigned lanes) noexcept {
    const auto up = [](std::size_t v) { return (v + 255U) / 256U * 256U; };
    LanesLayout l{};
    l.ids_stride = up(std::size_t{capacity} * 4U) / 4U;
    l.upper_stride = up(std::size_t{rows} * 4U) / 4U;
    l.y_stride = up(std::size_t{rows > capacity ? rows : capacity} * 4U) / 4U;
    l.ids = up(std::size_t{lanes} * sizeof(State));
    l.upper = l.ids + std::size_t{lanes} * l.ids_stride * 4U;
    l.y = l.upper + std::size_t{lanes} * l.upper_stride * 4U;
    l.key2 = l.y + std::size_t{lanes} * l.y_stride * 4U;
    l.bytes = l.key2 + up(std::size_t{lanes} * 4U);
    return l;
}
static_assert(sizeof(State) == 16U, "State is four 32-bit words (lane states are packed)");
static_assert(lanes_layout(200058U, kCapacity, 1U).ids == scratch_layout(200058U, kCapacity).ids &&
                  lanes_layout(200058U, kCapacity, 1U).upper == scratch_layout(200058U, kCapacity).upper &&
                  lanes_layout(200058U, kCapacity, 1U).y == scratch_layout(200058U, kCapacity).y &&
                  lanes_layout(200058U, kCapacity, 1U).key2 == scratch_layout(200058U, kCapacity).bytes,
              "one lane is the R=1 scratch layout (the runner-up key follows it)");

// Lanes per pass-1 launch row: the largest power of two <= min(lanes, kMaxPass1Lanes) (rounded up for an odd tail)
// whose staged activations (pass1_lanes * width * 4 bytes) fit the backend's shared-memory limit per block. 0: none fits.
constexpr unsigned pass1_lanes(unsigned width, unsigned lanes, std::size_t shared_limit) noexcept {
    if (lanes == 0U || width == 0U) return 0U;
    unsigned n = 1U;
    while (n < lanes && n < kMaxPass1Lanes) n *= 2U;
    while (n != 0U && std::size_t{n} * width * sizeof(float) > shared_limit) n /= 2U;
    return n;
}
constexpr unsigned pass1_groups(unsigned lanes, unsigned per_group) noexcept {
    return per_group == 0U ? 0U : (lanes + per_group - 1U) / per_group;
}

// ---- Pass-1 schedule (backend-neutral; the CUDA and HIP bodies call these from device code). ----
// The schedule only decides which warp computes which (row, lane) bound; every bound is computed by the same per-row
// arithmetic (thread t of the warp folds units t, t + 32, ... in order, then the warp sum), so y_hat, U, Lstar and the
// runner-up key are bitwise independent of it.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SHP_HD __host__ __device__
#else
#define STRIX_SHP_HD
#endif

// Row tile: plane rows one warp carries at once. The activations a thread reads from shared memory for one unit serve
// all of them, so shared-memory traffic per weight is per_group / tile_rows activations instead of per_group (the
// limit of a group of 8 lanes with one row per warp: 32 B of LDS per lane per 8 weights).
// An explicit backend cap can reduce the live accumulator set. Zero leaves the default intact.
STRIX_SHP_HD constexpr unsigned pass1_tile_rows(unsigned per_group, unsigned max_tile = 0U) noexcept {
    const unsigned rows = per_group >= 2U ? per_group / 2U : 1U;
    return max_tile && rows > max_tile ? max_tile : rows;
}

// Pass-1 blocks: one wave of the instantiation (resident = blocks the device holds at once, 0 when unknown) capped by
// the owner's grid, rounded down to whole lane groups (at least one block per group). Lane groups are folded into the
// block index (block % groups), so the sibling groups of one row block run at the same time over the same plane rows:
// the plane is read from memory once and the other groups find it in the last-level cache.
constexpr unsigned pass1_blocks(unsigned cap, unsigned resident, unsigned groups) noexcept {
    if (groups == 0U) return 0U;
    unsigned blocks = resident != 0U && resident < cap ? resident : cap;
    blocks = blocks / groups * groups;
    return blocks < groups ? groups : blocks;
}

struct Pass1Map {
    unsigned group, row_block, row_blocks;  // lane group, this block's row block, row blocks per group
};
STRIX_SHP_HD constexpr Pass1Map pass1_map(unsigned block, unsigned blocks, unsigned groups) noexcept {
    return {block % groups, block / groups, blocks / groups};
}
// Warp `warp` of a block visits row tiles first_tile, first_tile + tile_step, ... (tile t = rows [t * tile_rows,
// (t + 1) * tile_rows) of the plane, the tail clipped at rows).
STRIX_SHP_HD constexpr unsigned pass1_first_tile(const Pass1Map& m, unsigned warp) noexcept {
    return m.row_block * kPass1Waves + warp;
}
STRIX_SHP_HD constexpr unsigned pass1_tile_step(const Pass1Map& m) noexcept { return m.row_blocks * kPass1Waves; }

// One enqueue of the screened head over `lanes` activation rows (all pointers are device pointers). pass1_lanes is the
// owner's plan (pass1_lanes() against its device's shared-memory limit, set up once at load), so binding a launch never
// queries a device.
struct Launch {
    PlaneView plane;
    screened_head::Bound bound;
    HeadSpec head;
    const float* x;
    std::uint8_t* scratch;
    unsigned capacity, lanes, x_stride;  // x_stride in floats (ignored for one lane)
    Grids grids;
    unsigned pass1_lanes = 1U;
    // Runner-up trait: candidates are every row that can be the first OR the second (threshold = the second-largest
    // lower bound L(2): two distinct rows reach it, so the true runner-up does, and a row with G(U) < G(L(2)) is
    // strictly below it). The pick may then fold the shared top-2 (head_argmax::Pick2) bit for bit.
    bool runner_up = false;
    // Pass-1 blocks the device holds at once for this launch's instantiation (SMs x blocks per SM, measured by the
    // owner at load); 0: unknown, grids.pass1 alone sizes the grid. See pass1_blocks().
    unsigned pass1_resident = 0U;
};

// The pass-1 launch of `a`: a 1-D grid (lane groups folded into the block index, pass1_blocks) of kPass1Waves warps,
// each block staging pass1_lanes rows of x. The one source of that geometry: the CUDA launcher enqueues it and the exec
// catalog binds it (a strict graph capture compares the two node by node).
struct Pass1Grid {
    unsigned blocks, threads;
    std::size_t shared_bytes;
};
inline Pass1Grid pass1_grid(const Launch& a) noexcept {
    return {pass1_blocks(a.grids.pass1, a.pass1_resident, pass1_groups(a.lanes, a.pass1_lanes)), kPass1Waves * 32U,
            std::size_t{a.pass1_lanes} * a.head.width * sizeof(float)};
}

inline device::LaunchGeometry lane_grid(const Launch& launch) {
    return device::decode_geometry::row_groups(launch.lanes);
}
inline device::LaunchGeometry compact_grid(const Launch& launch) {
    return device::decode_geometry::row_groups(launch.grids.compact, launch.lanes, kCompactThreads);
}
// Packed candidate rows: one rescore warp per candidate row, kRescoreWaves warps per block (the packed pass-2 kernels'
// launch bound on both backends). BF16 rows: the incumbent mapped R=1 body's own block.
inline constexpr unsigned kPackedPass2Threads = screened_head_candidates::kRescoreWaves * 32U;
inline device::LaunchGeometry pass2_grid(const Launch& launch) {
    if (launch.head.candidates.format != screened_head_candidates::Format::none)
        return device::decode_geometry::row_groups(launch.grids.pass2, launch.lanes, kPackedPass2Threads);
    return device::decode_geometry::mapped_dense(launch.grids.pass2, launch.lanes);
}

constexpr bool pass1_lanes_valid(unsigned per_group, unsigned lanes) noexcept {
    unsigned cover = 1U;
    while (cover < lanes && cover < kMaxPass1Lanes) cover *= 2U;
    return per_group != 0U && per_group <= cover && (per_group & (per_group - 1U)) == 0U;
}

inline LaunchFault launch_fault(const Launch& a) noexcept {
    // Q6_K is bound only by the direct HIP greedy enqueue, never the portable lanes API.
    if (a.head.q6k_data) return LaunchFault::candidates;
    if (a.lanes == 0U || a.lanes > kMaxLanes) return LaunchFault::lanes;
    if (!pass1_lanes_valid(a.pass1_lanes, a.lanes)) return LaunchFault::pass1_lanes;
    if (a.lanes > 1U && (a.x_stride < a.head.width || a.x_stride % 4U != 0U)) return LaunchFault::x_stride;
    return launch_args_fault(a.plane, a.bound, a.head, a.x, a.scratch, a.capacity, a.grids);
}
inline bool launch_valid(const Launch& a) noexcept { return launch_fault(a) == LaunchFault::none; }

// Diagnostics of a finished enqueue (host copy of one lane's State): the candidate count pass 2 ran, or kAllRows-like
// fallback (count > capacity: every row ran).
struct LaneOutcome {
    unsigned candidates;
    bool fallback;
};
inline LaneOutcome outcome(const State& s, unsigned rows, unsigned capacity) noexcept {
    const bool fallback = s.flag != 0U || s.count > capacity;
    return {fallback ? rows : s.count, fallback};
}

// Unlike OutcomeLog, retain real overflow counts. A guard forces kAllRows
// without producing a candidate count, so it contributes only to steps and fallbacks.
struct CandidateStats {
    std::uint64_t steps = 0, fallbacks = 0, overflows = 0, samples = 0, sum = 0;
    std::uint64_t in_cap_samples = 0, in_cap_sum = 0;
    unsigned minimum = 0, maximum = 0;

    void add(const State& state, unsigned capacity) noexcept {
        ++steps;
        if (state.flag || state.count == kAllRows) {
            ++fallbacks;
            return;
        }
        if (state.count > capacity) {
            ++overflows;
            ++fallbacks;
        } else {
            ++in_cap_samples;
            in_cap_sum += state.count;
        }
        if (!samples || state.count < minimum) minimum = state.count;
        maximum = std::max(maximum, state.count);
        ++samples;
        sum += state.count;
    }

    [[nodiscard]] double average() const noexcept {
        return samples ? static_cast<double>(sum) / static_cast<double>(samples) : 0.0;
    }

    [[nodiscard]] double in_cap_average() const noexcept {
        return in_cap_samples ? static_cast<double>(in_cap_sum) / static_cast<double>(in_cap_samples) : 0.0;
    }
};

// Host log of outcomes (diagnostics of a run: how many rows pass 2 recomputed per pick).
class OutcomeLog {
public:
    void add(const State& s, unsigned rows, unsigned capacity) {
        const auto o = outcome(s, rows, capacity);
        if (o.fallback) ++fallbacks_;
        else candidates_.push_back(o.candidates);
    }
    [[nodiscard]] bool empty() const noexcept { return fallbacks_ == 0U && candidates_.empty(); }
    // "picks N screened S fallback F candidates p50 A p90 B p99 C max D"
    [[nodiscard]] std::string summary() const {
        auto sorted = candidates_;
        std::sort(sorted.begin(), sorted.end());
        const auto at = [&](double q) {
            return sorted.empty() ? 0U : sorted[static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1U))];
        };
        return "picks " + std::to_string(sorted.size() + fallbacks_) + " screened " + std::to_string(sorted.size()) +
               " fallback " + std::to_string(fallbacks_) + " candidates p50 " + std::to_string(at(0.5)) + " p90 " +
               std::to_string(at(0.9)) + " p99 " + std::to_string(at(0.99)) + " max " +
               std::to_string(sorted.empty() ? 0U : sorted.back());
    }

private:
    std::vector<unsigned> candidates_;
    std::size_t fallbacks_ = 0;
};

// ---- Rescore trait: exact rows for the largest scores of an approximate head (a screen, not a bound). ----
// Input: scores [lanes][pitch] already written by an approximate head (e.g. a low-bit image of the same rows) with the
// head's post-transform applied. Per lane the trait selects S = { i : key(s_i) >> 8 >= key(s_(k)) >> 8 }, where key is
// the order-preserving key below and s_(k) the k-th largest score: every row of the exact top-k plus the rows sharing
// the k-th one's 24-bit key prefix (so S never depends on the visit order). Each row of S is recomputed from the
// incumbent BF16 rows with the incumbent tight-row body and the incumbent post-transform, and written back in place:
// a selected row holds the bits of the full incumbent head; every other row keeps its approximate score. |S| > capacity
// (degenerate scores: many equal keys) recomputes every row, i.e. the incumbent head. Not EXACT: the order of the
// approximate scores decides S. The selection is two passes of 12-bit digits (key >> 20, then (key >> 8) & 0xfff).
// All NaNs share the highest key, so every NaN is selected. Signed zeros are a numeric tie.
inline constexpr unsigned kRescoreBins = 4096U;
inline constexpr unsigned kRescoreMaxK = 4096U;
inline constexpr unsigned kRescorePass2Threads = 128U;
inline constexpr unsigned kMaxRescoreLanes = 32U;

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t rescore_order_key_bits(std::uint32_t b) noexcept {
    const auto magnitude = b & 0x7fffffffU;
    if (magnitude > 0x7f800000U) return 0xffffffffU;
    if (magnitude == 0U) return 0x80000000U;
    return (b & 0x80000000U) != 0U ? ~b : (b | 0x80000000U);
}

constexpr std::uint32_t order_key(float v) noexcept {
    return rescore_order_key_bits(std::bit_cast<std::uint32_t>(v));
}

// The selection threshold of one lane (host reference of the device digits): the k-th largest key with its low 8 bits
// cleared; 0 (every row) when the lane has fewer than k rows.
inline std::uint32_t rescore_threshold(std::span<const float> scores, unsigned k) {
    if (k == 0U || scores.size() < k) return 0U;
    std::vector<std::uint32_t> keys(scores.size());
    std::transform(scores.begin(), scores.end(), keys.begin(), [](float v) { return order_key(v) >> 8U; });
    const auto nth = keys.begin() + static_cast<std::ptrdiff_t>(k - 1U);
    std::nth_element(keys.begin(), nth, keys.end(), std::greater<>{});
    return *nth << 8U;
}

// Per lane state: the first digit, the rank still needed inside it, the threshold key, the selected count.
struct RescoreState {
    unsigned digit, need, key, count;
};
static_assert(sizeof(RescoreState) == 16U, "rescore state is four 32-bit words");

// Scratch: RescoreState[lanes] | done[lanes][kRescoreDoneWords] | hist[lanes][2][kRescoreBins] | ids[lanes][capacity] |
// y[lanes][max(capacity, rows)]. The state, block-counter and histogram parts (`cleared` bytes from the start) are zeroed
// by every enqueue before its first launch. done[lane][digit - 1] counts the finished histogram blocks of that digit (the
// last one runs the digit's select, hip_screened_head.hpp rescore_hist_kernel); done[lane][2] counts the finished pass-2
// blocks of the lane (the last one runs the lane's scatter, rescore_pass2_scatter_kernel).
inline constexpr unsigned kRescoreDoneWords = 3U;
struct RescoreLayout {
    std::size_t hist, ids, y, cleared, bytes;
    std::size_t hist_stride, ids_stride, y_stride;
    std::size_t done = 0U;
};
constexpr RescoreLayout rescore_layout(unsigned rows, unsigned capacity, unsigned lanes) noexcept {
    if (lanes == 0U || lanes > kMaxRescoreLanes) return {};
    const auto up = [](std::uint64_t v) { return (v + 255U) / 256U * 256U; };
    constexpr std::size_t hist_stride = 2U * kRescoreBins;
    const auto ids_bytes = up(std::uint64_t{capacity} * 4U);
    const auto y_bytes = up(std::uint64_t{std::max(rows, capacity)} * 4U);
    const auto done = std::uint64_t{lanes} * sizeof(RescoreState);
    const auto hist = up(done + std::uint64_t{lanes} * kRescoreDoneWords * sizeof(unsigned));
    const auto ids = hist + std::uint64_t{lanes} * hist_stride * 4U;
    const auto y = ids + lanes * ids_bytes;
    const auto bytes = y + lanes * y_bytes;
    if (bytes > std::numeric_limits<std::size_t>::max()) return {};
    return {static_cast<std::size_t>(hist), static_cast<std::size_t>(ids), static_cast<std::size_t>(y),
            static_cast<std::size_t>(ids), static_cast<std::size_t>(bytes), hist_stride,
            static_cast<std::size_t>(ids_bytes / 4U), static_cast<std::size_t>(y_bytes / 4U),
            static_cast<std::size_t>(done)};
}

// Sampling is a separate launch contract. Greedy scratch and graph geometry stay unchanged.
enum class Mode { Argmax, TopK, TopP };
inline Mode mode(const TokenSamplingPolicy& policy) noexcept {
    if (policy.temperature == 0.0F) return Mode::Argmax;
    return policy.top_p < 1.0F ? Mode::TopP : Mode::TopK;
}

inline bool sampled_enabled() {
    return envcfg::flag("STRIX_HEAD_SCREENED_SAMPLED", false, EnvFlagMatch::exact);
}

// A BF16-rounded endpoint has sixteen trailing zero bits. The two radix digits
// retain every significant bit, including for negative keys (complemented).
STRIX_SHP_HD constexpr unsigned sampled_lower_bits(unsigned prefix) noexcept {
    return (prefix & 0x80000000U ? prefix ^ 0x80000000U : ~prefix) & 0xffff0000U;
}

// Same opposite-endpoint normalization as sampled_candidates. Top-p after
// top-k needs the whole eligible top-k support, regardless of p.
struct SampleFloor {
    float max_lower;
    double temperature, floor;
    STRIX_SHP_HD bool keeps(float upper) const noexcept {
        return upper >= max_lower || (static_cast<double>(upper) - max_lower) / temperature >= floor;
    }
};
STRIX_SHP_HD inline SampleFloor sample_floor(float max_lower, float max_upper, float kth_lower,
                                            double temperature, double cutoff, bool ranked) noexcept {
    const double rank = (static_cast<double>(kth_lower) - max_upper) / temperature;
    return {max_lower, temperature, ranked && rank > cutoff ? rank : cutoff};
}

struct SampleLayout {
    RescoreLayout radix;
    std::size_t state, upper, bytes;
};
// ids and y must also hold the full fallback. y doubles as lower until pass 2.
constexpr SampleLayout sample_layout(unsigned rows) noexcept {
    const auto r = rescore_layout(rows, rows, 1U);
    return {r, r.bytes, r.bytes + 256U, r.bytes + 256U + r.y_stride * sizeof(float)};
}
struct SampleCandidates {
    const std::uint32_t* ids;
    const float* logits;
    const unsigned* count;
};

// Blocks per lane of the histogram and compaction passes (each thread visits 8 rows of a 256-thread block).
constexpr unsigned rescore_blocks(unsigned rows) noexcept {
    return rows == 0U ? 1U : std::min(128U, 1U + (rows - 1U) / 2048U);
}

// One enqueue of the rescore trait over `lanes` rows of scores (all pointers are device pointers).
// The required prefix of scratch must be disjoint from weights, activations and the score image (including pitch
// tails). The enqueue owns this prefix exclusively until stream completion. The score image (including pitch tails) is
// rewritten in place, so it must be disjoint from the weights and the activations too.
struct RescoreLaunch {
    HeadSpec head;          // incumbent BF16 rows and the post-transform cap (> 0)
    const float* x;         // activations [lanes][x_stride], 16-byte aligned
    float* scores;          // [lanes][pitch]: approximate scores in, selected rows replaced in place
    std::uint8_t* scratch;  // rescore_layout(head.rows, capacity, lanes).bytes
    unsigned lanes, x_stride, pitch, k, capacity;
    unsigned pass2_blocks = 1024U;
    std::size_t scratch_bytes = 0U;  // available bytes at scratch
};

inline bool rescore_launch_valid(const RescoreLaunch& a) noexcept {
    const auto aligned = [](const void* p, std::uintptr_t n) {
        return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % n == 0U;
    };
    if (a.lanes == 0U || a.lanes > kMaxRescoreLanes || a.k == 0U || a.k > kRescoreMaxK || a.capacity < a.k ||
        a.capacity > kCapacity || a.pass2_blocks == 0U ||
        a.pass2_blocks > std::numeric_limits<unsigned>::max() / kRescorePass2Threads)
        return false;
    // The mapped BF16 body consumes 16 columns at a time. The incumbent row bound leaves room for
    // grid-stride increments, histogram totals and rounding the all-row mapped launch.
    if (a.head.rows == 0U || a.head.rows >= (1U << 30U) ||
        a.head.width == 0U || a.head.width > kMaxWidth || a.head.width % 16U != 0U ||
        !(a.head.softcap > 0.0F) || !std::isfinite(a.head.softcap))
        return false;
    if (a.pitch < a.head.rows || (a.lanes > 1U && (a.x_stride < a.head.width || a.x_stride % 4U != 0U))) return false;
    if (!aligned(a.head.weights, 16U) || !aligned(a.x, 16U) || !aligned(a.scores, 4U) || !aligned(a.scratch, 256U))
        return false;
    const auto bytes = rescore_layout(a.head.rows, a.capacity, a.lanes).bytes;
    if (bytes > a.scratch_bytes) return false;
    const auto weight_bytes = std::uint64_t{a.head.rows} * a.head.width * sizeof(std::uint16_t);
    const auto activation_bytes = (std::uint64_t{a.lanes - 1U} * a.x_stride + a.head.width) * sizeof(float);
    const auto score_bytes = std::uint64_t{a.lanes} * a.pitch * sizeof(float);
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    if (weight_bytes > max_size || activation_bytes > max_size || score_bytes > max_size) return false;
    const ByteRange weights{a.head.weights, static_cast<std::size_t>(weight_bytes)};
    const ByteRange activations{a.x, static_cast<std::size_t>(activation_bytes)};
    const ByteRange scores{a.scores, static_cast<std::size_t>(score_bytes)};
    const ByteRange scratch{a.scratch, bytes};
    return byte_range_valid(weights) && byte_range_valid(activations) && byte_range_valid(scores) &&
           byte_range_valid(scratch) && reads_disjoint_from_writes({weights, activations}, {scores, scratch}) &&
           !byte_ranges_overlap(scores, scratch);
}

// Resident binding defaults (a decode-only low-bit head beside its resident BF16 rows). k 256: on Inkling 2 Mini's
// 200,064-score SP4 head (gate v2 replay, 6 held-out windows, CPU emulation from the arm's own BF16-head capture) the
// rescored rows remove 92 % of the head's KL share (k 64: 81 %, k 16: 65 %); pass 2 reads ~1.2 MB of BF16 rows per
// lane. Capacity 1024 leaves room for key-prefix ties at the k-th score; beyond it the lane recomputes every row.
inline constexpr unsigned kRescoreResidentK = 256U;
inline constexpr unsigned kRescoreResidentCapacity = 1024U;
// Off switch of every resident rescore binding (STRIX_HEAD_RESCORE=0: the approximate scores stay as computed).
inline bool rescore_enabled() { return env_flag_default_on("STRIX_HEAD_RESCORE"); }

}  // namespace strix::core::screened_head_plan

// Q8_0 x A8 trait. Keep the high six bits of each signed byte and
// reconstruct at the bin midpoint (q & ~3) + 1.5. Both dots use the SAME
// rounded FP32 group multiplier m = half_scale * delta. For
// B = sum_g |m_g| sum_k |x_gk|, the real dots differ by <= 1.5 B.
// Group dots (including half-integer midpoints) are exactly representable.
// At width <= 8192 each path has <= 1 product + 32 local + 8 cross-warp
// adds. gamma(41) < 2.45e-6. Both reductions together cost <= 256 gamma B,
// and B itself can be low by gamma B. 1.501 covers both and final rounding.
// Slack exceeds 3 * 512 * FLT_MIN. Reject nonfinite or large B before
// pruning so even partial sums (<=128 B) cannot overflow on accepted rows.
namespace strix::core::screened_head_plan {
struct Q8Window {
    static constexpr unsigned lanes = 8;
    static constexpr float radius = 1.501F, slack = 1.e-32F, limit = 1.e35F;
    static constexpr bool admits(unsigned rows, unsigned width, unsigned n) {
        return rows && rows <= (1U << 20) && rows % 16 == 0 && width <= kMaxWidth &&
               screened_head::layout_supported(width, 6) && n && n <= lanes;
    }
    static constexpr std::size_t groups(unsigned rows, unsigned width) {
        return std::size_t(rows) * (width / 32);
    }
};
}  // namespace strix::core::screened_head_plan
