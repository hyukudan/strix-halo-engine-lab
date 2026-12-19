#pragma once
// Two-rank exact row-split join on HIP: each rank produced `per_row` values of every one of `rows` rows (its half of an
// output split by columns: heads, groups, output rows of a projection, slots); the swap (tp_join_exec::swap over the
// shared gather callback) leaves the rank-major halves [2][rows][per_row] in one wire buffer, and the join hands back the
// one-rank layout [rows][2 * per_row] (rank 0's columns first). One row: the wire buffer already is that layout (no
// copy). More rows: one strided device copy per rank into `spread`. Values are moved, never combined: bit-exact.
// Wire buffers: pair::WireRing (two [2][slot] buffers used alternately). The producer writes this rank's half at
// mine(per_row * rows) of the CURRENT buffer (begin() picks it), then join() swaps.
// Home: shared (backend core, HIP). Bound by: ERNIE pair tensor-parallel decode (src/ernie/hip/tp_share.hpp).
#include "strix/pair/gather_fn.hpp"
#include "xport/bf16_wire_hip.hpp"
#include "xport/int8_g256_wire_hip.hpp"
#include "xport/tp_join_exec_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::xport::tp_rows_join {

class RowsJoin {
public:
    RowsJoin() = default;
    RowsJoin(unsigned rank, pair::GatherFn gather, float* wire, std::size_t slot_floats) : rank_(rank), gather_(gather) {
        if (rank > 1U) throw std::invalid_argument("tp rows join: two ranks");
        ring_.bind(wire, slot_floats);
    }
    // Separate wire ring for a phase where the producers declare BF16 stores. The caller owns the sticky device error
    // word and checks it after the phase, before it publishes results.
    void bind_bf16(std::uint16_t* wire, std::size_t slot_values, unsigned* error) {
        if (error == nullptr) throw std::invalid_argument("tp rows join: BF16 wire needs a precision flag");
        bf16_ring_.bind(wire, slot_values);
        bf16_error_ = error;
    }
    void use_bf16(bool enabled) {
        if (enabled && bf16_error_ == nullptr) throw std::logic_error("tp rows join: no BF16 wire");
        bf16_ = enabled;
    }
    // Separate wire ring for lossy INT8_G256 joins (opt-in via STRIX_TP2_WIRE_INT8 / turbo).
    // `slot_words` is measured in uint32_t wire words (pair::int8_g256_wire::wire_words(slot_values)).
    void bind_int8_g256(std::uint32_t* wire, std::size_t slot_words) {
        i8_ring_.bind(wire, slot_words);
    }
    void use_int8_g256(bool enabled) {
        if (enabled && i8_ring_.base() == nullptr) throw std::logic_error("tp rows join: no INT8_G256 wire");
        int8_g256_ = enabled;
    }
    [[nodiscard]] bool uses_bf16() const noexcept { return bf16_ && !int8_g256_; }
    [[nodiscard]] bool uses_int8_g256() const noexcept { return int8_g256_; }
    // One-shot hint of the following join's element count (converted to the active wire format's bytes for expect_next).
    void expect_next(std::size_t next_values) noexcept {
        if (next_values == 0U) {
            next_bytes_ = 0U;
            return;
        }
        next_bytes_ = int8_g256_ ? pair::int8_g256_wire::wire_bytes(next_values)
                    : bf16_      ? pair::bf16_wire::wire_bytes(next_values)
                                 : next_values * sizeof(float);
    }
    [[nodiscard]] bool on() const noexcept { return gather_.fn != nullptr; }
    [[nodiscard]] unsigned rank() const noexcept { return rank_; }
    [[nodiscard]] std::uint64_t calls() const noexcept { return calls_; }
    [[nodiscard]] std::uint64_t sent_bytes() const noexcept { return sent_bytes_; }
    // Starts a join of `count` floats per rank: returns where this rank writes its half (rank-major, contiguous).
    float* begin(std::size_t count) {
        buffer_ = ring_.next(count);
        count_ = count;
        return buffer_ + std::size_t{rank_} * count;
    }
    // Swaps the halves; returns the one-rank layout [rows][2 * per_row] (rows * per_row == the begin() count).
    const float* join(unsigned rows, std::size_t per_row, float* spread, hipStream_t s) {
        if (std::size_t{rows} * per_row != count_) throw std::logic_error("tp rows join: rows x per_row is not the begun count");
        if (int8_g256_) {
            float* dst = rows == 1U ? buffer_ : spread;
            place_int8_g256(swap_int8_g256(s), rows, per_row, dst, s);
            return dst;
        }
        if (bf16_) {
            float* dst = rows == 1U ? buffer_ : spread;
            place_bf16(swap_bf16(s), rows, per_row, dst, s);
            return dst;
        }
        swap_fp32(s);
        if (rows == 1U) return buffer_;
        const std::size_t pitch = per_row * sizeof(float);
        for (unsigned k = 0; k < 2U; ++k)
            if (hipMemcpy2DAsync(spread + std::size_t{k} * per_row, 2U * pitch, buffer_ + std::size_t{k} * count_, pitch, pitch,
                                 rows, hipMemcpyDeviceToDevice, s) != hipSuccess)
                throw std::runtime_error("tp rows join: spread copy");
        return spread;
    }
    // join() into `dst` always (one row: one device copy of the wire buffer).
    void join_into(unsigned rows, std::size_t per_row, float* dst, hipStream_t s) {
        const float* at = join(rows, per_row, dst, s);
        if (at != dst && hipMemcpyAsync(dst, at, 2U * count_ * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess)
            throw std::runtime_error("tp rows join: copy");
    }
    // Swap only: the rank-major halves [2][count] (callers that select per element, e.g. slot rows by owner).
    const float* swap(hipStream_t s) {
        if (int8_g256_) throw std::logic_error("tp rows join: use swap_int8_g256 for packed slots");
        if (bf16_) throw std::logic_error("tp rows join: use swap_bf16 for packed slots");
        swap_fp32(s);
        return buffer_;
    }

    // Swap only, retaining the packed rank-major shares so a caller can read just its selected fields.
    const std::uint16_t* swap_bf16(hipStream_t s) {
        if (!bf16_) throw std::logic_error("tp rows join: BF16 phase is off");
        auto* wire = bf16_ring_.next(count_);
        const auto off = std::size_t{rank_} * count_;
        if (bf16_wire::enqueue_pack(buffer_ + off, wire + off, count_, bf16_error_, s) != hipSuccess)
            throw std::runtime_error("tp rows join: BF16 pack");
        const auto bytes = pair::bf16_wire::wire_bytes(count_);
        tp_join_exec::swap(gather_, s, wire, bytes, bytes, calls_, take_next_bytes());
        sent_bytes_ += bytes;
        return wire;
    }

    // Swap only, retaining the INT8_G256 packed rank-major shares (`wire_words(count)` words per rank).
    const std::uint32_t* swap_int8_g256(hipStream_t s) {
        if (!int8_g256_) throw std::logic_error("tp rows join: INT8_G256 phase is off");
        const auto w_words = pair::int8_g256_wire::wire_words(count_);
        auto* wire = i8_ring_.next(w_words);
        const auto off_src = std::size_t{rank_} * count_;
        const auto off_dst = std::size_t{rank_} * w_words;
        if (int8_g256_wire::enqueue_pack(buffer_ + off_src, wire + off_dst, count_, s) != hipSuccess)
            throw std::runtime_error("tp rows join: INT8_G256 pack");
        const auto bytes = pair::int8_g256_wire::wire_bytes(count_);
        tp_join_exec::swap(gather_, s, wire, bytes, bytes, calls_, take_next_bytes());
        sent_bytes_ += bytes;
        return wire;
    }

private:
    std::size_t take_next_bytes() noexcept {
        const std::size_t b = next_bytes_;
        next_bytes_ = 0U;
        return b;
    }
    void swap_fp32(hipStream_t s) {
        const auto bytes = count_ * sizeof(float);
        tp_join_exec::swap(gather_, s, buffer_, bytes, bytes, calls_, take_next_bytes());
        sent_bytes_ += bytes;
    }
    void place_bf16(const std::uint16_t* wire, unsigned rows, std::size_t width, float* dst, hipStream_t s) const {
        if (bf16_wire::enqueue_place({wire, count_, 0U, width, width, rows, dst, 2U * width}, s) != hipSuccess)
            throw std::runtime_error("tp rows join: BF16 place");
    }
    void place_int8_g256(const std::uint32_t* wire, unsigned rows, std::size_t width, float* dst, hipStream_t s) const {
        const auto w_words = pair::int8_g256_wire::wire_words(count_);
        const auto groups = pair::int8_g256_wire::groups(count_);
        if (int8_g256_wire::enqueue_place({wire, w_words, groups, 0U, width, width, rows, dst, 2U * width}, s) != hipSuccess)
            throw std::runtime_error("tp rows join: INT8_G256 place");
    }

    unsigned rank_ = 0;
    pair::GatherFn gather_{};
    pair::WireRing<float> ring_{};
    float* buffer_ = nullptr;
    std::size_t count_ = 0;
    std::size_t next_bytes_ = 0;
    std::uint64_t calls_ = 0, sent_bytes_ = 0;
    pair::WireRing<std::uint16_t> bf16_ring_{};
    unsigned* bf16_error_ = nullptr;
    bool bf16_ = false;
    pair::WireRing<std::uint32_t> i8_ring_{};
    bool int8_g256_ = false;
};

}  // namespace strix::xport::tp_rows_join
