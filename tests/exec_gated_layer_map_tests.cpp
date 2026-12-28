// Unit tests for shared gated-to-layer mapping (include/strix/exec/gated_layer_map.hpp).
#include "strix/exec/gated_layer_map.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

struct FakeUnitKey {
    int32_t gated;
    uint32_t unit;
};

void test_non_gated_first_layer() {
    // Layers 0 and 2 are dense (non-gated -> -1); layers 1, 3, 4 are gated (0, 1, 2).
    const std::array<int, 5> gated_idx = {-1, 0, -1, 1, 2};
    const auto layer_of = strix::exec::build_gated_to_layer_map(
        gated_idx.size(), [&](unsigned layer) { return gated_idx[layer]; });

    CHECK(layer_of.size() == 5U);
    CHECK(layer_of[0] == 1);
    CHECK(layer_of[1] == 3);
    CHECK(layer_of[2] == 4);
    CHECK(layer_of[3] == -1);
    CHECK(layer_of[4] == -1);

    const unsigned units = 16U;
    const std::vector<FakeUnitKey> keys = {
        {0, 5},   // gated 0 -> descriptor layer 1 -> 1 * 16 + 5 = 21
        {1, 0},   // gated 1 -> descriptor layer 3 -> 3 * 16 + 0 = 48
        {2, 15},  // gated 2 -> descriptor layer 4 -> 4 * 16 + 15 = 79
        {-1, 1},  // invalid negative gated index -> skipped
        {3, 2},   // unmapped gated index -> skipped
        {5, 2},   // out-of-range gated index -> skipped
        {0, 16},  // out-of-range unit -> skipped
    };

    const auto residents = strix::exec::map_gated_units_to_layers<size_t>(
        std::span<const FakeUnitKey>(keys), layer_of, units);
    const auto seed_hot = strix::exec::map_gated_units_to_layers<uint32_t>(
        std::span<const FakeUnitKey>(keys), layer_of, units);

    const std::vector<size_t> expected_res = {21U, 48U, 79U};
    const std::vector<uint32_t> expected_hot = {21U, 48U, 79U};
    CHECK(residents == expected_res);
    CHECK(seed_hot == expected_hot);
}

void test_all_gated_layers() {
    const auto layer_of = strix::exec::build_gated_to_layer_map(
        3U, [](unsigned layer) { return static_cast<int>(layer); });
    const std::vector<FakeUnitKey> keys = {{0, 3}, {2, 1}};
    const auto mapped = strix::exec::map_gated_units_to_layers<size_t>(
        std::span<const FakeUnitKey>(keys), layer_of, 8U);
    const std::vector<size_t> expected = {3U, 17U};
    CHECK(mapped == expected);
}

}  // namespace

int main() {
    test_non_gated_first_layer();
    test_all_gated_layers();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS exec_gated_layer_map_tests\n");
    return 0;
}
