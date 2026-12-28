#pragma once
// The exact bfloat16-wire join of a TP step share on HIP (wire contract strix/pair/bf16_wire.hpp, bodies in
// bf16_wire_hip.hpp): pack own share -> swap -> place. Launch order is the engine's own.
// Home: shared (backend core, HIP). Bound by: Hy4 HIP TP step joins (src/hy4/hip/hy4_hip_forward.hip tp_join). Body moved unchanged.
#include "strix/pair/gather_fn.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

#include "bf16_wire_hip.hpp"
#include "int8_g256_wire_hip.hpp"
#include "tp_join_exec_hip.hpp"

namespace strix::xport::tp_join_exec {

// `base` = [2][per_rank] FP32 (slot q = rank q's BF16-rounded share); wbuf = the wire buffer ([2][per_rank] halves). This
// rank's slot packed (flag raised on a word that is not a bfloat16), the halves swapped, both slots widened back into `base`.
// check(hipError_t, const char*) raises on an error (the caller's own).
template <class Check>
inline void join_bf16_wire(const strix::pair::GatherFn& g, hipStream_t s, float* base, std::uint16_t* wbuf, std::size_t per_rank, unsigned rank,
                           unsigned* flag, std::uint64_t& calls, Check&& check, std::size_t next_bytes = 0U) {
    namespace xbw = strix::xport::bf16_wire;
    check(xbw::enqueue_pack(base + rank * per_rank, wbuf + rank * per_rank, per_rank, flag, s), "tp join pack");
    swap(g, s, wbuf, xbw::contract::wire_bytes(per_rank), xbw::contract::wire_bytes(per_rank), calls, next_bytes);
    check(xbw::enqueue_place({wbuf, per_rank, 0U, per_rank, per_rank, 1U, base, 2U * per_rank}, s), "tp join widen");
}

// Lossy INT8_G256 wire join (opt-in via STRIX_TP2_WIRE_INT8 / turbo): packs this rank's `per_rank` FP32 share into
// `wbuf` ([2][wire_words(per_rank)] uint32_t words), swaps, and widens both slots back into `base` = [2][per_rank] FP32.
template <class Check>
inline void join_int8_g256_wire(const strix::pair::GatherFn& g, hipStream_t s, float* base, std::uint32_t* wbuf, std::size_t per_rank, unsigned rank,
                                std::uint64_t& calls, Check&& check, std::size_t next_bytes = 0U) {
    namespace xiw = strix::xport::int8_g256_wire;
    const std::size_t w_words = xiw::contract::wire_words(per_rank);
    const std::size_t w_bytes = xiw::contract::wire_bytes(per_rank);
    const std::size_t groups = xiw::contract::groups(per_rank);
    check(xiw::enqueue_pack(base + rank * per_rank, wbuf + rank * w_words, per_rank, s), "tp join int8 pack");
    swap(g, s, wbuf, w_bytes, w_bytes, calls, next_bytes);
    check(xiw::enqueue_place({wbuf, w_words, groups, 0U, per_rank, per_rank, 1U, base, 2U * per_rank}, s), "tp join int8 widen");
}

// Lossy INT8_G256 AllReduce over [rows, hidden] (R=1..8): packs this rank's partial `[rows * hidden]` FP32 buffer into
// its 16B-aligned slot of `wbuf` (`[2][aligned_slot_words(elems)]`), swaps exact `wire_bytes(elems)` bytes over the link,
// and sums rank 0 + rank 1 in canonical order into `dst` (may alias `partial` for in-place reduction).
template <class Check>
inline void allreduce_int8_g256_wire(const strix::pair::GatherFn& g, hipStream_t s, const float* partial, float* dst,
                                     std::uint32_t* wbuf, std::uint32_t rows, std::size_t hidden, unsigned rank,
                                     std::uint64_t& calls, Check&& check, std::size_t next_bytes = 0U) {
    namespace xiw = strix::xport::int8_g256_wire;
    const std::size_t elems = xiw::contract::rows_elems(rows, hidden);
    if (elems == 0U) return;
    const std::size_t slot_words = xiw::contract::aligned_slot_words(elems);
    const std::size_t slot_bytes = xiw::contract::aligned_slot_bytes(elems);
    const std::size_t xfer_bytes = xiw::contract::wire_bytes(elems);
    check(xiw::enqueue_pack_rows(partial, wbuf + std::size_t{rank} * slot_words, rows, hidden, s),
          "tp allreduce int8 pack");
    swap(g, s, wbuf, slot_bytes, xfer_bytes, calls, next_bytes);
    check(xiw::enqueue_sum_rows(wbuf, wbuf + slot_words, dst, rows, hidden, s), "tp allreduce int8 sum");
}

}  // namespace strix::xport::tp_join_exec
