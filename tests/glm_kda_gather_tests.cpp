// Admission of the gathered KDA launch for distinct gapped slots (glm_kda_gather.hpp, STRIX_GLM_KDA_GATHER).
#include "glm/attn/glm_kda_gather.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
unsigned checks = 0;
void require(bool good, const char* message) {
    ++checks;
    if (!good) throw std::runtime_error(message);
}
bool admits(std::vector<std::uint32_t> slots, unsigned min_rows) {
    return strix::glm::fast::kda_gather_admits(slots, min_rows);
}
}  // namespace

int main() {
    try {
        require(!admits({0, 2}, 0), "0 is off");
        require(admits({0, 2}, 2), "two gapped distinct rows at threshold 2");
        require(!admits({0, 2}, 3), "below the threshold");
        require(!admits({5}, 2), "one row never gathers");
        require(!admits({7}, 1), "threshold 1 still needs two rows");
        require(admits({0, 2}, 1), "threshold 1 acts as 2");
        require(!admits({3, 4, 5, 6}, 2), "consecutive slots keep the single-base launch");
        require(admits({3, 4, 6, 7}, 2), "one gap");
        require(admits({6, 4, 5}, 2), "descending order is not consecutive");
        require(!admits({1, 3, 1}, 2), "a repeated slot is a sequential recurrence");
        require(!admits({0, 2, 4, 6, 8, 10, 12, 14, 16}, 2), "more rows than one launch carries");
        require(admits({0, 2, 4, 6, 8, 10, 12, 14}, 8), "eight gapped rows at threshold 8");
        require(!admits({0, 2, 4, 6, 8, 10, 12}, 8), "seven rows below threshold 8");
        require(!strix::glm::fast::kda_gather_admits(std::vector<std::uint32_t>{0, 2, 4}, 2, 2),
                "caller row bound");
        require(admits({0xFFFFFFFEU, 0U}, 2), "slot arithmetic does not wrap into consecutive");
        require(admits({0xFFFFFFFFU, 0U}, 2), "no 32-bit wrap: the last slot then slot 0 is gapped");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glm kda gather tests: %u checks passed\n", checks);
    return 0;
}
