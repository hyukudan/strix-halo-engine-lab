#include "strix/exec/verify_program.hpp"

namespace strix::exec {

std::uint32_t verify_bucket(std::uint32_t active_rows, VerifyFamily family) {
    if (family == VerifyFamily::moe && active_rows > 0 && active_rows <= session::exact_verify_max_rows)
        return active_rows;
    const auto width = session::padded_step_replay_width(active_rows);
    if (width == 0U) throw std::invalid_argument("invalid verify row count");
    return width;
}

}  // namespace strix::exec
