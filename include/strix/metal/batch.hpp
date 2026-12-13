#pragma once

#include "strix/session/backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>

namespace strix::metal {

// The first three schedules have the same left-to-right FP32 sum and sqrt/divide.
// wave32 is a separate arithmetic contract (32 strided lanes, butterfly, RNE rsqrt).
// It must only be requested by a caller that specifies that order.
enum class RmsMode { scalar, packed_rows, ordered_columns, wave32 };

struct RmsNorm {
    session::BufferSlice input;
    std::optional<session::BufferSlice> scale;
    session::BufferSlice output;
    std::uint32_t width;
    float epsilon;
    RmsMode mode = RmsMode::ordered_columns;
};

// Original packed bytes. The view covers exactly the live extent through the
// last row. Pitch includes any padding between rows. No implicit conversions.
enum class MatrixFormat : std::uint32_t { f32 = 0, q8_0 = 1, q4_k = 2, q6_k = 3 };
struct Matrix {
    session::BufferSlice data;
    MatrixFormat format;
    std::uint32_t rows, width;
    std::size_t row_bytes;

    // Validate the entire original image before copying into resident storage.
    // Keep the owner alive and the bytes unchanged while reusing this view.
    void upload(session::Backend&, session::Queue&, std::span<const std::byte>) const;
};

struct Gather {
    Matrix weights;
    std::uint32_t row;
    session::BufferSlice output;
};

struct Linear {
    Matrix weights;
    session::BufferSlice input, output;  // contiguous FP32 rows, chunk16 order
};

struct Rope {
    session::BufferSlice input, interleaved, output;
    std::uint32_t width;  // half-split heads, one cos/sin pair per active column
};

using Command = std::variant<RmsNorm, Gather, Linear, Rope>;

// A caller owns the buffers, queue and descriptors through execute(). Reuse a
// slice across dispatches for a dependency. Separate arguments of one dispatch
// must be disjoint, including read/read pairs. Upload before and download after
// the batch, using the same queue. A failed batch invalidates tentative writes.
struct Batch final : session::ExecutionPlan {
    Batch(session::Backend& backend, session::Queue& q, std::span<const Command> ops)
        : ExecutionPlan(backend), queue(q), commands(ops) {}
    session::Queue& queue;
    std::span<const Command> commands;
};

struct Options {
    RmsMode reference_rms = RmsMode::scalar;
    bool reuse_staging = true;
    std::size_t buffer_budget = 0;  // zero uses the observed working-set ceiling
    std::optional<std::uint64_t> registry_id;  // scoped to the current system
    bool require_apple_gpu = false;
    bool use_metallib = false;  // strict, no fallback on missing or invalid bytes
};

struct DeviceInfo {
    std::string name;
    std::string program;  // source SHA-256 pair or loaded metallib SHA-256
    std::uint64_t registry_id = 0;
    unsigned apple_family = 0;  // highest family recognized here, zero if unknown
    bool unified_memory = false;
    std::size_t max_threads = 0;
    std::size_t max_buffer_bytes = 0;
    std::size_t recommended_working_set = 0;
    std::size_t allocated_bytes = 0;
};

[[nodiscard]] std::unique_ptr<session::Backend> open_backend(const Options& = {}, DeviceInfo* = nullptr);

} // namespace strix::metal
