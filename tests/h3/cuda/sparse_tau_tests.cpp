#include "h3/cuda/sparse_tau.hpp"

#include <iostream>
#include <limits>

int main() {
    using namespace strix::h3::cuda;
    for (const char* text : {"nan", "inf", "-inf", "-0.1", "1.01", "1.00000001",
                             "0.5abc", "0.5 ", "", "1e999"}) {
        try {
            parse_sparse_tau(text);
            std::cerr << "accepted invalid tau '" << text << "'\n";
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    for (float tau : {std::numeric_limits<float>::quiet_NaN(), inf, -inf, -0.1F, 1.01F}) {
        try {
            validate_sparse_tau(tau);
            std::cerr << "accepted invalid API tau " << tau << '\n';
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    if (parse_sparse_tau("0") != 0.0F || parse_sparse_tau("1") != 1.0F ||
        parse_sparse_tau("0.5") != 0.5F)
        return 1;
    return 0;
}
