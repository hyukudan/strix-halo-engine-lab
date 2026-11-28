#pragma once
// ERNIE MLA selection geometry shared by the device indexer (index_device.hpp) and its CPU test: which rows the scored
// part covers for a row at `position`, how many of them are taken, and the length of the selected list (top-k rows in
// ascending order, then the recent window). Host statement: attn_core::SparseWindowReference + select_indexed_rows_reference.
#include <cstdint>

namespace strix::ernie::device::idx {

inline constexpr unsigned kTopK = 2048U, kWindow = 128U, kListMax = kTopK + kWindow;

// Rows below the window: the part the indexer scores (window_lo of the host).
constexpr unsigned history(unsigned position) { return position >= kWindow ? position - kWindow + 1U : 0U; }
// Rows of the scored part that are taken (everything while the scored part fits the budget).
constexpr unsigned taken(unsigned position) { return history(position) < kTopK ? history(position) : kTopK; }
// Length of the row's selected list.
constexpr unsigned list_length(unsigned position) { return taken(position) + (position + 1U - history(position)); }
// Rows at positions below this have the dense list 0 .. position (the indexer selects everything).
inline constexpr unsigned kDenseRows = kListMax;

} // namespace strix::ernie::device::idx
