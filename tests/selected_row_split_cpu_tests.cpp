#include "strix/pair/selected_row_split.hpp"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value) { if (!value) throw std::runtime_error("selected row wire test failed"); }
void compact_selected_lists() {
    using namespace strix::pair;
    require(selected_row_unpack(selected_row_pack<std::uint32_t>(70000U)) == 70000U);
    static_assert(!selected_row_split_admitted(true, true, 1));
    static_assert(!selected_row_split_admitted(true, false, 2));
    static_assert(!selected_row_split_admitted(true, false, 3));
    static_assert(!selected_row_split_admitted(false, false, 1));
    static_assert(selected_row_split_admitted(true, false, 1));
    static_assert(selected_row_wire_width(2051, 128) == 128);
    static_assert(selected_row_wire_width(2051, 65536) == 2051);
    static_assert(selected_row_wire_u16(65536) && !selected_row_wire_u16(65537));
    for (std::uint32_t value = 0; value < 65536; ++value)
        require(selected_row_unpack(selected_row_pack<std::uint16_t>(value)) == value);
    for (unsigned rows : {1U, 2U, 7U, 8U}) {
        constexpr unsigned stride = 2051, width = 13;
        std::vector<std::uint32_t> tokens(std::size_t{rows} * stride, 0xDEADBEEFU), counts(rows);
        for (unsigned r = 0; r < rows; ++r) {
            counts[r] = r % width + 1U;
            for (unsigned c = 0; c < counts[r]; ++c) tokens[std::size_t{r} * stride + c] = 65535U - c;
        }
        for (unsigned rank = 0; rank < 2; ++rank) {
            const auto plan = selected_row_split(rows, rank, width);
            std::vector<std::uint16_t> wire(plan.wire_elements(), 0xFFFFU);
            for (std::size_t i = 0; i < wire.size(); ++i)
                wire[i] = selected_row_wire_element<std::uint16_t>(i, tokens.data(), counts.data(),
                    plan.first, plan.count, plan.wire_rows, width, stride);
            require(wire.size() * sizeof(wire[0]) * 2 == plan.wire_elements() * sizeof(std::uint32_t));
            for (unsigned r = 0; r < plan.wire_rows; ++r) {
                const unsigned n = r < plan.count ? counts[plan.first + r] : 0U;
                require(selected_row_unpack(wire[plan.count_offset() + r]) == n);
                for (unsigned c = 0; c < width; ++c)
                    require(selected_row_unpack(wire[std::size_t{r} * width + c]) ==
                        (c < n ? tokens[std::size_t{plan.first + r} * stride + c] : 0U));
            }
        }
    }
}

}
int main() {
    compact_selected_lists();
    std::puts("selected row wire: PASS");
}
