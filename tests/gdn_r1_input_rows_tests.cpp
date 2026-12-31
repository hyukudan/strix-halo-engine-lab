// Admission of the one-launch decode R1 GDN input projections (include/strix/gdn_r1_input_rows.hpp): the rows launch
// is taken only where every per-tensor launch would be the Q8_0 row form whose bits it keeps.
#include "strix/gdn_r1_input_rows.hpp"

#include <cstdlib>
#include <iostream>

namespace {

int failures = 0;

void expect(bool value, const char* what) {
    if (!value) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr strix::gdn::R1InputRowsQuery admitted() {
    strix::gdn::R1InputRowsQuery query{};
    query.enabled = true;
    query.row_form = true;
    query.hidden = 2048U;
    query.q8_0 = {true, true, true, true};
    return query;
}

}  // namespace

int main() {
    using strix::gdn::r1_input_rows;
    using strix::gdn::r1_stage_input;
    static_assert(r1_stage_input(2048, 16, 4096, false));
    static_assert(!r1_stage_input(2048, 16, 4095, false));
    static_assert(!r1_stage_input(2048, 18, 4096, false));
    static_assert(!r1_stage_input(2048, 0, 4096, false));
    static_assert(!r1_stage_input(2016, 16, 4096, false));
    static_assert(!r1_stage_input(0, 16, 4096, false));
    static_assert(!r1_stage_input(2048, 16, 4096, true));
    static_assert(r1_input_rows(admitted()), "all-Q8_0 row form admits the rows launch");
    expect(r1_input_rows(admitted()), "all-Q8_0 row form");
    for (const unsigned hidden : {256U, 2048U, 3072U, 4096U, 5120U}) {
        auto query = admitted();
        query.hidden = hidden;
        expect(r1_input_rows(query), "hidden multiple of 256");
    }
    for (const unsigned hidden : {0U, 32U, 2016U, 2080U}) {
        auto query = admitted();
        query.hidden = hidden;
        expect(!r1_input_rows(query), "hidden not a multiple of 256 refuses");
    }
    {
        auto query = admitted();
        query.enabled = false;
        expect(!r1_input_rows(query), "switch off refuses");
    }
    {
        auto query = admitted();
        query.island_ledger = true;
        expect(!r1_input_rows(query), "island ledger keeps the recorded per-tensor kernels");
    }
    {
        auto query = admitted();
        query.dense_trellis = true;
        expect(!r1_input_rows(query), "dense trellis keeps its per-tensor admission");
    }
    {
        auto query = admitted();
        query.row_form = false;
        expect(!r1_input_rows(query), "other projection modes keep their kernels");
    }
    {
        auto query = admitted();
        query.lossy_registration = true;
        expect(!r1_input_rows(query), "Q6P32 / IU4 registrations keep their per-tensor admission");
    }
    for (unsigned tensor = 0; tensor < 4U; ++tensor) {
        auto query = admitted();
        query.q8_0[tensor] = false;
        expect(!r1_input_rows(query), "a non-Q8_0 matrix keeps the per-tensor launches");
        query.allow_qkv_z = true;
        expect(r1_input_rows(query) == (tensor >= 2U), "partial mode still requires Q8_0 QKV and Z");
    }
    {
        auto query = admitted();
        query.allow_qkv_z = true;
        query.q8_0 = {true, true, false, false};
        expect(r1_input_rows(query), "partial mode admits exactly the two Q8_0 input matrices");
        query.island_ledger = true;
        expect(!r1_input_rows(query), "partial mode preserves the island ledger guard");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::cout << "gdn R1 input rows admission: PASS\n";
    return EXIT_SUCCESS;
}
