#pragma once
// DS41 prefill, FAST lever ds41-attn-bf16flash-v1: the flash attention of a chunk in runs instead of one call per window.
//
// The prefill walks a chunk's windows (PrefillOptions::window_rows rows each, 8 by default) and used to launch the flash
// core once per window: rows x heads / 32 work-groups (16 for a window of 8 rows and 64 heads) per launch, about 950
// launches per layer and rank at 32.5K rows (gfx1151 rocprofv3: 38,001 flash_rows_kernel<FlashAttentionQ16Policy>
// launches, 5.0 s). A flash work-group reads only its own row: q / q16 / o (local row stride QL from the chunk's first
// row), pos and RoPE (local row), the index list and count (member row from the member's first local row), the member's
// ring / BF16 mirrors (per member), and the call's partial row. Every address is linear in the local row inside one
// member, so the windows of a chunk that follow each other in local rows and belong to one member form a RUN: one call
// whose view is the run's first window's view with rows = the run's rows reads and writes, for every row, the bytes
// the window's own call did (the partial row is call-relative scratch, written and read by the same row's work-group
// and combine). Same kernels, same per-row work: the bits are the per-window launches' bits.
// The launches move from the window's lane to the main stream after the chunk's lanes join (the index lists of every
// window are complete there), one per run.
#include <cstdint>
#include <vector>

namespace strix::ds41::flash_runs {

struct Run {
    std::uint32_t seg = 0;     // the member (solo: 0)
    std::uint32_t row0 = 0;    // local row of the run's first window (the view of that window is the run's view)
    std::uint32_t rows = 0;    // local rows row0 .. row0 + rows - 1
    std::uint32_t first = 0;   // index of the run's first window in the caller's window order
};

// Append window `index` (member seg, local rows w0 .. w0 + rows - 1) to the chunk's runs: it extends the last run when
// it continues that run's local rows in the same member, else it starts a run. Returns true if it started a run.
inline bool append(std::vector<Run>& runs, std::uint32_t seg, std::uint32_t w0, std::uint32_t rows, std::uint32_t index) {
    if (!runs.empty()) {
        Run& last = runs.back();
        if (last.seg == seg && last.row0 + last.rows == w0) {
            last.rows += rows;
            return false;
        }
    }
    runs.push_back(Run{seg, w0, rows, index});
    return true;
}

}  // namespace strix::ds41::flash_runs
