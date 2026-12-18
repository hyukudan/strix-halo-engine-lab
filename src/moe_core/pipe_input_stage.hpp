#pragma once

// LDS-shared input (A) stage of the grouped PIPE core (GroupedCore::item_pipe_run, Tiles 2, policy kLdsInput).
//
// The PIPE core's A operand is tile-major: row tile m, K tile k is 16 rows x 16 FP16 = 512 contiguous bytes, row r at
// byte 32 r, and row tile m + 1 starts tiles_k * 512 bytes after row tile m. Without the stage every wave of a CTA loads
// the same MT row tiles of every K step from global memory (lane l: row l % 16; lanes 16-31 repeat lanes 0-15), so a
// four-wave CTA issues four times the distinct A bytes. The stage loads them once per CTA:
//
//   copy    thread t of the 16 MT threads: row t % 16 of row tile t / 16, its 32 global bytes in one load;
//   layout  byte half * kHalfBytes + (16 m + r) * 16 of a buffer holds bytes [16 half, 16 half + 16) of row (m, r).
//           The two 16-byte halves of a row live in two planes, so every 16-byte LDS access of a wave (the copy's two
//           stores, a fragment's two loads) touches consecutive 16-byte slots: no bank conflict, and lanes 16-31 read
//           the slots of lanes 0-15 (broadcast);
//   buffers two, kBufferBytes apart: K step s reads buffer s & 1 while the copy of step s + 1 fills the other one, one
//           workgroup barrier per K step.
//
// Pure data movement: each fragment register receives the bytes the global load would have returned, and the WMMA
// operands, the K order and the stores are untouched, so the stage is bitwise the unstaged core. Host-testable
// (tests/moe_pipe_input_stage_tests.cpp checks coverage, the fragment bytes and the bank model).

#include <cstdint>

#if defined(__HIPCC__)
#define STRIX_PIPE_STAGE_HD __host__ __device__
#else
#define STRIX_PIPE_STAGE_HD
#endif

namespace strix::moe_core {

template <unsigned MT> struct PipeInputStage {
    static_assert(MT >= 1U && MT <= 8U, "PIPE row tiles are 1..8");
    static constexpr unsigned kRows = 16U * MT;          // rows per K step (one per copying thread)
    static constexpr unsigned kThreads = kRows;          // the copy needs one thread per row
    static constexpr unsigned kRowBytes = 32U;           // 16 FP16
    static constexpr unsigned kTileBytes = 16U * kRowBytes;
    static constexpr unsigned kChunk = 16U;              // one 16-byte LDS access
    static constexpr unsigned kHalfBytes = kRows * kChunk;
    static constexpr unsigned kBufferBytes = 2U * kHalfBytes;
    static constexpr unsigned kBytes = 2U * kBufferBytes;  // double buffer

    STRIX_PIPE_STAGE_HD static constexpr unsigned copy_tile(unsigned t) { return t / 16U; }
    STRIX_PIPE_STAGE_HD static constexpr unsigned copy_row(unsigned t) { return t % 16U; }
    // Byte offset of thread t's row from the K step's base (row tile 0 of the CTA, K tile k).
    STRIX_PIPE_STAGE_HD static constexpr std::uint32_t global_offset(unsigned t, unsigned tiles_k) {
        return copy_tile(t) * tiles_k * kTileBytes + copy_row(t) * kRowBytes;
    }
    // LDS byte of half `half` (bytes [16 half, 16 half + 16)) of row r of row tile m in buffer `buffer`.
    STRIX_PIPE_STAGE_HD static constexpr std::uint32_t slot(unsigned buffer, unsigned half, unsigned m, unsigned r) {
        return buffer * kBufferBytes + half * kHalfBytes + (16U * m + r) * kChunk;
    }
    // Copy store of thread t (half 0; half 1 is kHalfBytes later).
    STRIX_PIPE_STAGE_HD static constexpr std::uint32_t copy_slot(unsigned buffer, unsigned t) {
        return slot(buffer, 0U, copy_tile(t), copy_row(t));
    }
    // Fragment load of lane `lane` for row tile m (half 0; half 1 is kHalfBytes later): the row the global load reads.
    STRIX_PIPE_STAGE_HD static constexpr std::uint32_t fragment_slot(unsigned buffer, unsigned m, unsigned lane) {
        return slot(buffer, 0U, m, lane % 16U);
    }
};

}  // namespace strix::moe_core
