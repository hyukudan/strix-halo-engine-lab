#pragma once

#include "h3/levers/fbc/fbc_ref.hpp"

namespace strix::h3::block::detail {

// Even a reuse decision depends on block 0. Reject a bad LUT before publishing a new anchor.
template<class Sparse, class Cache, class Stream>
void finish_accel_forward(Sparse* sparse, Cache* cache, levers::fbc::Action action,
                          const std::uint16_t* x, std::uint32_t rows, Stream stream) {
    using levers::fbc::Action;
    try {
        if (sparse) sparse->end_forward(stream, action == Action::kReuse);
        if (cache && action == Action::kFullCommit) cache->commit(x, rows, stream);
    } catch (...) {
        if (cache) cache->reset();
        throw;
    }
}

// A resident driver can retain both accelerators across sampling requests.
template<class Driver>
void reset_accel_run(Driver& driver) {
    if (driver.fbc) driver.fbc->reset();
    if (driver.acc.sparse) driver.acc.sparse->begin_run();
}

}  // namespace strix::h3::block::detail
