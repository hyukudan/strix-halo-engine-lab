#pragma once

namespace strix::h3::block::detail {

// A resident driver can retain both accelerators across sampling requests.
template<class Driver>
void reset_accel_run(Driver& driver) {
    if (driver.fbc) driver.fbc->reset();
    if (driver.acc.sparse) driver.acc.sparse->begin_run();
}

}  // namespace strix::h3::block::detail
