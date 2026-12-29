#pragma once

#include "h3/block/device_forward.hpp"
#include "h3/levers/sparse/lut_report.hpp"

namespace strix::h3::block::detail {

struct BlockTelemetry {
    unsigned flushed, bound, errors;
    float maxima[kNumBlocks * 2U * kHeads];
    levers::sparse::LutReport reports[kNumBlocks];
};

// The producer stream owns every destination until wait returns. Drain a
// partially submitted batch before the driver can reuse its pinned storage.
template<class Copy, class QueueSparse, class Wait, class FinishSparse>
void collect_telemetry(BlockTelemetry& record, std::uint32_t nblk, const unsigned* flush,
                       const float* maxima, const unsigned* bound, Copy copy, QueueSparse queue_sparse,
                       Wait wait, FinishSparse finish_sparse) {
    if (nblk > kNumBlocks) throw std::length_error("device forward: too many blocks for telemetry");
    try {
        if (flush) copy(&record.flushed, flush, sizeof(unsigned));
        if (nblk) copy(record.maxima, maxima, sizeof(float) * nblk * 2U * kHeads);
        if (bound) copy(&record.bound, bound, sizeof(unsigned));
        queue_sparse(record);
    } catch (...) {
        wait();
        throw;
    }
    wait();
    finish_sparse(record);
}

inline void validate_telemetry(const BlockTelemetry& record, std::uint32_t nblk, std::uint64_t fl,
                               std::uint64_t br, bool strict_flush, double limit, DeviceForwardTaps* taps) {
    if (taps) taps->flushed_groups = fl;
    if (fl && strict_flush) throw std::runtime_error("device forward: " + std::to_string(fl) + " flushed rotation groups");
    {
        const float* nm = record.maxima;
        double worst = 0.0;
        std::uint32_t wb = 0;
        for (std::uint32_t i = 0; i < nblk; ++i)
            for (std::uint32_t hd = 0; hd < kHeads; ++hd) {
                const double v = attn_score_from_sumsq(nm[(static_cast<std::size_t>(i) * 2U) * kHeads + hd],
                    nm[(static_cast<std::size_t>(i) * 2U + 1U) * kHeads + hd]);
                if (!(v <= worst)) {
                    worst = v;
                    wb = i;
                }
            }
        if (taps) {
            taps->attn_score_max = worst;
            taps->attn_score_block = wb;
        }
        if (!(worst <= limit))
            throw std::runtime_error("device forward: attention input contract violated in block " + std::to_string(wb) +
                                     ": max||q|| max||k|| log2(e)/sqrt(128) = " + std::to_string(worst) + " > limit " + std::to_string(limit));

        if (taps) taps->attn_bound_rows = br;
        if (br != 0) throw std::runtime_error("device forward: attention bound_rows telemetry " + std::to_string(br) + " (must be 0)");
    }
}
}  // namespace strix::h3::block::detail
