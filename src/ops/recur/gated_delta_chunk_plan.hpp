#pragma once

#include <cstdint>

namespace strix::ops::recur::gdn_chunk {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_CHUNK_HD __host__ __device__
#else
#define STRIX_GDN_CHUNK_HD
#endif

// C32 retains the dense T/P image. C64 transfers only causal 16x16 panels,
// in row-panel order, keeping the diagonal panels dense for WMMA.
template <unsigned Rows> struct Geometry {
    static_assert(Rows == 32U || Rows == 64U);
    static constexpr unsigned panels = Rows / 16U;
    static constexpr unsigned causal_panels = panels * (panels + 1U) / 2U;
    static constexpr unsigned matrix_elements = Rows == 32U ? Rows * Rows : causal_panels * 256U;

    STRIX_GDN_CHUNK_HD static constexpr unsigned panel(unsigned row, unsigned col) {
        return row * (row + 1U) / 2U + col;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned index(unsigned row, unsigned col) {
        if constexpr (Rows == 32U) return row * Rows + col;
        else return panel(row / 16U, col / 16U) * 256U + (row % 16U) * 16U + col % 16U;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned chunks(std::uint32_t count) {
        return count / Rows + (count % Rows != 0U);
    }

    // The scan's FP32 output scratch starts at the first chunk of this span,
    // even when the input rows and the state belong to a much longer call.
    STRIX_GDN_CHUNK_HD static constexpr std::uint64_t span_offset(
        std::uint32_t first_row, std::uint32_t first_chunk, std::uint64_t stride) {
        return std::uint64_t{first_row - first_chunk * Rows} * stride;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned output_row(unsigned panel_row, unsigned element, unsigned half_wave) {
        return 16U * panel_row + 2U * element + half_wave;
    }
};

STRIX_GDN_CHUNK_HD constexpr std::uint64_t padded_rows(std::uint32_t count, unsigned rows) {
    return (static_cast<std::uint64_t>(count) + rows - 1U) / rows * rows;
}

// Scan grid of the HIP chunk route (src/core/gdn_chunk_scan.hpp): one 256-thread CTA (8 waves) per value head; wave w
// owns value columns 16 w .. 16 w + 15 and its 64-register FP32 state tile. Every CTA stages the head's whole Q / K / K^T
// (and on C32 T / P / V) per chunk, so a CTA's LDS does not shrink when its columns do.
inline constexpr unsigned scan_threads = 256U, scan_waves = scan_threads / 32U, scan_head_dim = 128U, scan_q_stride = 136U;
// Static LDS of scan_kernel<C>, array by array (qk_raw, KTs, Ts32, Ps32, Vs, Gs); C64 keeps one-element Ts32 / Ps32 / Vs.
template <unsigned Rows> constexpr unsigned scan_lds_bytes() {
    static_assert(Rows == 32U || Rows == 64U);
    constexpr bool wide = Rows == 64U;
    constexpr unsigned st = Rows + 8U, half = 2U;
    return 2U * Rows * scan_q_stride * half + scan_head_dim * st * half + 2U * (wide ? 1U : Rows * st) * half +
        (wide ? 1U : Rows * scan_q_stride) * half + Rows * 8U;
}
// gfx11 in WGP mode (the HIP default; no -mcumode in this build): a CTA's waves share one WGP of 4 SIMD32 and 128 KiB
// LDS. LDS is the binding residency limit of the scan.
inline constexpr unsigned wgp_lds_bytes = 128U * 1024U, wgp_simds = 4U;
constexpr unsigned scan_ctas_per_wgp(unsigned lds_bytes) { return lds_bytes ? wgp_lds_bytes / lds_bytes : 0U; }
// The kernel's amdgpu_waves_per_eu target: the waves per SIMD of a WGP filled to its LDS limit (C32: 6, C64: 4).
template <unsigned Rows> constexpr unsigned scan_waves_per_simd_target() {
    return scan_ctas_per_wgp(scan_lds_bytes<Rows>()) * scan_waves / wgp_simds;
}
// Residency of a grid that would split each head's 128 columns over `split` CTAs (8 / split waves each), spread evenly
// over `wgps` WGPs: CTAs resident in the first round, dispatch rounds, and the waves on the busiest SIMD per round.
// Work per wave (16 columns of one head through the chunk loop) is the same in every split, so rounds * peak bounds
// the scan's makespan in wave-loop units on a SIMD-throughput-bound device; staging repeats once per CTA on top.
struct ScanGrid {
    unsigned ctas = 0, waves_per_cta = 0, resident = 0, rounds = 0, peak_waves_per_simd = 0;
    [[nodiscard]] constexpr unsigned makespan_units() const { return rounds * peak_waves_per_simd; }
};
constexpr ScanGrid scan_grid(unsigned heads, unsigned split, unsigned wgps, unsigned lds_bytes) {
    ScanGrid g;
    const unsigned cap = scan_ctas_per_wgp(lds_bytes);
    if (!heads || !split || scan_waves % split != 0U || !wgps || !cap) return g;
    g.ctas = heads * split;
    g.waves_per_cta = scan_waves / split;
    g.resident = g.ctas < wgps * cap ? g.ctas : wgps * cap;
    g.rounds = (g.ctas + g.resident - 1U) / g.resident;
    const unsigned per_wgp = (g.resident + wgps - 1U) / wgps;
    g.peak_waves_per_simd = (per_wgp * g.waves_per_cta + wgp_simds - 1U) / wgp_simds;
    return g;
}
// Lower bound of any grid: every value head's 8 column waves spread over every SIMD of the device.
constexpr unsigned scan_waves_per_simd_floor(unsigned heads, unsigned wgps) {
    return wgps ? (heads * scan_waves + wgps * wgp_simds - 1U) / (wgps * wgp_simds) : 0U;
}
// A row epilogue (Epilogue::kRows: the fused gated RMS norm over the head's 128 channels) needs every column of a row
// in one CTA, so only split 1 admits it; the raw-row epilogues (RawCore, RawCoreSpan) admit any split.
constexpr bool scan_split_admitted(unsigned split, bool row_epilogue) {
    return split != 0U && scan_waves % split == 0U && (split == 1U || !row_epilogue);
}

#undef STRIX_GDN_CHUNK_HD

}  // namespace strix::ops::recur::gdn_chunk
