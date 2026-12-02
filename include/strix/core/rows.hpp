#pragma once

#include "strix/decode_projection_group.hpp"
#include "strix/device/profiles.hpp"
#include "strix/split_k_policy.hpp"
#include "strix/weight/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::weight {

// Bound, borrowed weight image. The format name and image must outlive uses
// of the descriptor (including any plan that copies it).
struct ViewRef {
    const void* data = nullptr;
    FormatId format{};
    const void* scales = nullptr;  // MXFP8 E8M0 plane
    float outer_scale = 1.0f;     // NVFP4 tensor scale

    [[nodiscard]] bool has_format(FormatId other) const {
        return format.revision == other.revision && format.name == other.name;
    }
};

}  // namespace strix::weight

namespace strix::core::rows {

using ChainId = std::uint16_t;  // 0 is the empty chain

struct BufferRef {
    const void* data = nullptr;
};

struct Job {
    weight::ViewRef w;
    std::uint32_t out = 0, in = 0;
    BufferRef x, y;  // y must refer to writable storage
    ChainId epilogue = 0;
    BufferRef aux[2];
};

enum class Packing : std::uint8_t { wave_batches, fewest_launches };
enum class RowDomain : std::uint8_t { incumbent, verify };

// All inputs are ready together. Outputs are disjoint and no job consumes
// another job's output. A job can use its own output as its residual.
struct Group {
    std::span<const Job> jobs;
    std::uint32_t rows = 0;
    ChainId prologue = 0;
    Packing packing = Packing::wave_batches;
    RowDomain domain = RowDomain::incumbent;
};

// NVFP4 is the 1152-byte tile record image. MXFP8 has contiguous row-major
// E4M3 codes and a separate row-major E8M0 scale plane.
inline constexpr weight::FormatId kNvfp4Records{"cuda.nvfp4.records", 1};
inline constexpr weight::FormatId kMxfp8Rows{"mxfp8.e4m3.e8m0.rows", 1};
inline constexpr std::string_view kMxfp8SplitIdentity = "mxfp8-f32-block-dot-splitk-v1";

inline constexpr unsigned kMaxJobs = 8;
inline constexpr std::uint32_t kMaxRows = 32;
inline constexpr std::uint32_t kTileOut = 16;
inline constexpr std::uint32_t kBlockIn = 32;
inline constexpr std::uint32_t kTargetWaves = 2;
inline constexpr std::uint32_t kRowsPlanWaves = 4;
inline constexpr std::uint32_t kWideVerifyRows = 64;

[[nodiscard]] constexpr std::uint64_t wave_target(std::uint32_t units) {
    return std::uint64_t{units} * kRowsPlanWaves;
}

[[nodiscard]] constexpr std::uint64_t ceil_div(std::uint64_t value, std::uint32_t divisor) {
    return value / divisor + (value % divisor != 0U);
}

// Return zero for an invalid grid. The caller supplies the legal split limit of
// its kernel; a legal split must have at least one K chunk.
[[nodiscard]] constexpr std::uint32_t occupancy_splits(
    std::uint32_t column_blocks, std::uint32_t max_splits, std::uint64_t target_blocks) {
    if (column_blocks == 0U || max_splits == 0U) return 0U;
    const auto needed = target_blocks == 0U ? 1U : ceil_div(target_blocks, column_blocks);
    return needed > max_splits ? max_splits : static_cast<std::uint32_t>(needed);
}

struct ChunkRange {
    std::uint32_t begin, end;
};

// Floor division fixes the chunk boundaries for the device and host trees.
[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr ChunkRange split_range(std::uint32_t chunks, std::uint32_t splits, std::uint32_t split) {
    return {static_cast<std::uint32_t>(std::uint64_t{split} * chunks / splits),
            static_cast<std::uint32_t>((std::uint64_t{split} + 1U) * chunks / splits)};
}

struct RowGrid {
    std::uint32_t rows_per_block = 0;
    std::uint32_t row_blocks = 0;
    std::uint64_t blocks = 0;
    std::uint64_t target_blocks = 0;

    [[nodiscard]] constexpr bool reaches_wave_target() const { return blocks != 0U && blocks >= target_blocks; }
};

// Partition independent activation rows without changing their K or store
// order. Buckets are multiples of the body's row quantum. Occupancy is limited
// by the minimum bucket and the row extent; a shortfall is represented as such.
[[nodiscard]] constexpr RowGrid row_grid(std::uint32_t rows, std::uint32_t column_blocks,
                                         std::uint32_t quantum, std::uint32_t max_bucket,
                                         std::uint64_t target_blocks = 0U) {
    if (rows == 0U || column_blocks == 0U || quantum == 0U || max_bucket < quantum) return {};
    const auto units = static_cast<std::uint32_t>(ceil_div(rows, quantum));
    const auto max_bucket_units = max_bucket / quantum;
    const auto wanted = occupancy_splits(column_blocks, units, target_blocks);
    // For a uniform bucket, ceil(units / bucket) >= wanted exactly
    // when bucket <= floor((units - 1) / (wanted - 1)).
    const auto bucket_units = wanted == 1U ? units : (units - 1U) / (wanted - 1U);
    const auto bucket = (bucket_units < max_bucket_units ? bucket_units : max_bucket_units) * quantum;
    const auto row_blocks = static_cast<std::uint32_t>(ceil_div(rows, bucket));
    return {bucket, row_blocks, std::uint64_t{column_blocks} * row_blocks, target_blocks};
}

struct RowGridShape {
    std::uint32_t column_blocks;
    std::uint32_t bucket;
};

// Fixed kernel buckets, listed from preferred to least preferred. Fall back
// to the largest legal grid when no bucket reaches the occupancy target.
[[nodiscard]] constexpr RowGrid row_grid(std::uint32_t rows, std::span<const RowGridShape> shapes,
                                         std::uint64_t target_blocks) {
    RowGrid best{};
    for (const auto& shape : shapes) {
        const auto grid = row_grid(rows, shape.column_blocks, shape.bucket, shape.bucket, target_blocks);
        if (grid.reaches_wave_target()) return grid;
        if (grid.blocks > best.blocks) best = grid;
    }
    return best;
}

enum class Form : std::uint8_t { row_tile, nvfp4_split_k, mxfp8_split_k };

[[nodiscard]] constexpr std::uint32_t output_blocks(std::uint32_t tiles, std::uint32_t tiles_per_block) {
    return static_cast<std::uint32_t>(ceil_div(tiles, tiles_per_block));
}

struct Launch {
    Job jobs[kMaxJobs];
    decode::GroupIndex<kMaxJobs> tiles;
    Form form = Form::row_tile;
    std::uint32_t tiles_per_block = 1;
    std::uint32_t chunk_in = kBlockIn;
    std::uint32_t splits[kMaxJobs] = {};
    std::uint64_t useful_blocks = 0;

    [[nodiscard]] std::string_view split_identity() const {
        if (form == Form::nvfp4_split_k) return split_k::kExactName;
        if (form == Form::mxfp8_split_k) return kMxfp8SplitIdentity;
        return {};
    }
};

class Plan {
public:
    [[nodiscard]] std::span<const Launch> launches() const { return launches_; }
    [[nodiscard]] std::uint32_t rows() const { return rows_; }
    [[nodiscard]] std::uint32_t compute_units() const { return compute_units_; }
    [[nodiscard]] ChainId prologue() const { return prologue_; }
    [[nodiscard]] std::uint64_t target_tiles() const { return target_tiles_; }
    // CTA work per row slice across the group's launches. Empty split-grid cells do not
    // count, and a format boundary can keep an individual launch below target.
    [[nodiscard]] std::uint64_t useful_blocks() const {
        std::uint64_t count = 0;
        for (const auto& launch : launches_) count += launch.useful_blocks;
        return count;
    }
    [[nodiscard]] bool reaches_wave_target() const { return useful_blocks() >= target_tiles_; }
    // Retain the original plan metadata when handing a homogeneous launch to
    // a backend entry that consumes a Plan.
    [[nodiscard]] Plan select_launch(std::size_t index) const {
        Plan selected;
        selected.rows_ = rows_;
        selected.compute_units_ = compute_units_;
        selected.prologue_ = prologue_;
        selected.target_tiles_ = target_tiles_;
        selected.launches_.push_back(launches_.at(index));
        return selected;
    }

private:
    Plan() = default;
    friend Plan plan(const Group&, const device::Profile&);

    std::vector<Launch> launches_;
    std::uint64_t target_tiles_ = 0;
    std::uint32_t rows_ = 0;
    std::uint32_t compute_units_ = 0;
    ChainId prologue_ = 0;
};

// Keep input order. Wave batches close after reaching the device target.
// Fewest launches keeps appending compatible jobs up to the job-table limit,
// so reaching the target does not strand independent jobs in a short tail.
// A decoder change still starts a new launch. Split counts are independent of
// group membership and row count.
[[nodiscard]] inline Plan plan(const Group& group, const device::Profile& device) {
    const bool verify = group.domain == RowDomain::verify;
    if (group.jobs.empty() || group.rows == 0 || group.rows > (verify ? kWideVerifyRows : kMaxRows) ||
        device.units == 0)
        throw std::invalid_argument("rows: expected jobs, live rows and a nonzero device unit count");

    Plan result;
    result.rows_ = group.rows;
    result.compute_units_ = device.units;
    result.prologue_ = group.prologue;
    result.target_tiles_ = verify ? wave_target(device.units) : std::uint64_t{device.units} * kTargetWaves;
    for (const auto& job : group.jobs) {
        const bool nvfp4 = job.w.has_format(kNvfp4Records);
        const bool mxfp8 = job.w.has_format(kMxfp8Rows);
        const auto chunk_in = nvfp4 ? split_k::Geometry{}.chunk_in : kBlockIn;
        if (group.rows > kMaxRows && (nvfp4 || mxfp8))
            throw std::invalid_argument("rows: split-K formats require at most 32 rows");
        if (!job.w.data || job.w.format.name.empty() || !job.x.data || !job.y.data ||
            job.out == 0 || job.out % kTileOut != 0 || job.in == 0 || job.in % chunk_in != 0 ||
            (mxfp8 && !job.w.scales))
            throw std::invalid_argument("rows: invalid row-tile operands or dimensions");

        if (result.launches_.empty() ||
            result.launches_.back().tiles.count == kMaxJobs ||
            (group.packing == Packing::wave_batches && result.launches_.back().useful_blocks >= result.target_tiles_) ||
            !result.launches_.back().jobs[0].w.has_format(job.w.format)) {
            result.launches_.emplace_back();
            auto& launch = result.launches_.back();
            launch.form = nvfp4 ? Form::nvfp4_split_k : mxfp8 ? Form::mxfp8_split_k : Form::row_tile;
            launch.tiles_per_block = nvfp4 ? (group.rows <= 16 ? 16U : 8U) : mxfp8 ? 4U : 1U;
            launch.chunk_in = chunk_in;
        }

        auto& launch = result.launches_.back();
        const auto member = launch.tiles.count;
        const auto tiles = job.out / kTileOut;
        const auto blocks = output_blocks(tiles, launch.tiles_per_block);
        const auto splits = nvfp4 ? split_k::factor(split_k::kExactTarget, job.out, job.in) :
                            mxfp8 ? split_k::factor(split_k::kExactTarget, job.out, job.in,
                                                   {kTileOut, launch.tiles_per_block, chunk_in}) : 1U;
        if (tiles > std::numeric_limits<std::uint32_t>::max() - launch.tiles.total())
            throw std::invalid_argument("rows: launch exceeds grid limits");
        launch.tiles.add(tiles);
        launch.splits[member] = splits;
        launch.useful_blocks += static_cast<std::uint64_t>(blocks) * splits;
        launch.jobs[member] = job;
    }
    return result;
}

// BF16 MMA3 splits whole incumbent K chains. The number of chains per dot and
// their fold order are fixed even when scheduling a different number of CTAs.
inline constexpr unsigned kBf16RowsSplitChains = 8U, kMaxBf16RowsSplitK = 16U;

struct Bf16KChains {
    unsigned ctas_per_tile = 0;
    std::size_t scratch_floats = 0;
};

enum class Bf16KChainPolicy : std::uint8_t { automatic, force_multirow };

[[nodiscard]] constexpr bool bf16_k_chain_width(unsigned live, Bf16KChainPolicy policy) {
    // The widened schedule added launch and fold costs at the measured widths.
    // Retain the singleton policy and reserve multirow split-K for qualification.
    return live == 1U || (policy == Bf16KChainPolicy::force_multirow && live >= 2U && live <= kMaxBf16RowsSplitK);
}

// For a BF16 MMA3 launch. In the qualification arm, spread K for several
// rows only if even independent row stripes fall short of one wave.
[[nodiscard]] inline Bf16KChains bf16_k_chains(const Plan& plan, const Launch& launch, bool fill_waves,
                                              Bf16KChainPolicy policy = Bf16KChainPolicy::automatic) {
    const auto live = plan.rows();
    if (!fill_waves || !bf16_k_chain_width(live, policy)) return {};
    const auto target = plan.target_tiles();
    const auto tiles = launch.tiles.total();
    const auto tile_cells = live * kTileOut;
    const auto chain_cells = std::size_t{kBf16RowsSplitChains} * tile_cells;
    if (tiles > std::numeric_limits<unsigned>::max() / tile_cells ||
        tiles > std::numeric_limits<std::size_t>::max() / sizeof(float) / chain_cells) return {};
    const auto grid = row_grid(live, tiles, 8U, kMaxBf16RowsSplitK, target);
    if (live > 1U && grid.blocks >= plan.compute_units()) return {};
    const auto splits = occupancy_splits(tiles, kBf16RowsSplitChains, target);
    if (splits <= 1U) return {};
    constexpr unsigned min_k = kBf16RowsSplitChains * 4U * kBlockIn;
    for (const auto& job : std::span(launch.jobs).first(launch.tiles.count))
        if (job.in < min_k) return {};
    return {splits, tiles * chain_cells};
}

}  // namespace strix::core::rows
