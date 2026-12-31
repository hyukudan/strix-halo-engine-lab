// Host test of the output-major head raster plan (decode_geometry::head_raster) and its switch/receipt
// (serve::head_raster). The device bitwise check is tests/cuda_core/screened_head_cuda.cu raster_head_rows.
#include "strix/device/decode_geometry.hpp"
#include "strix/serve/head_raster.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace geo = strix::device::decode_geometry;

namespace {

int failures = 0;

void require(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

// Every (output block, row tile) is visited exactly once by the linear ids, every live row lands in exactly one
// tile, every output in exactly one warp group, and no group or row lies past the shape.
void coverage(unsigned outputs, unsigned rows) {
    const auto plan = geo::head_raster(outputs, rows);
    if (!plan.active()) {
        require(rows < geo::head_raster_min_rows || outputs == 0U, "inactive only below the threshold");
        return;
    }
    require(plan.row_tile == geo::head_raster_rows, "row tile");
    require(plan.outputs_per_warp == (outputs % 2U == 0U ? 2U : 1U), "outputs per warp by parity");
    require(plan.warp_groups(outputs) * plan.outputs_per_warp == outputs, "warp groups cover outputs exactly");
    require(plan.groups * geo::dense_warps >= plan.warp_groups(outputs) &&
                (plan.groups - 1U) * geo::dense_warps < plan.warp_groups(outputs), "output blocks minimal");
    require(plan.tiles * plan.row_tile >= rows && (plan.tiles - 1U) * plan.row_tile < rows, "row tiles minimal");
    std::vector<unsigned char> seen(std::size_t{plan.groups} * plan.tiles, 0U);
    for (unsigned id = 0; id < plan.blocks(); ++id) {
        const auto b = geo::raster_block(id, plan.tiles);
        require(b.group < plan.groups && b.tile < plan.tiles, "block in range");
        ++seen[std::size_t{b.group} * plan.tiles + b.tile];
        // Output-major: consecutive ids keep the output block until all its row tiles are issued.
        if (id + 1U < plan.blocks() && b.tile + 1U < plan.tiles)
            require(geo::raster_block(id + 1U, plan.tiles).group == b.group, "row tile fastest");
    }
    bool once = true;
    for (const auto s : seen) once = once && s == 1U;
    require(once, "each (group, tile) exactly once");
    const auto launch = geo::dense_fma_raster(plan);
    require(launch.blocks[0] == plan.blocks() && launch.blocks[1] == 1U && launch.threads[0] == geo::dense_warps * 32U,
            "launch geometry");
}

}  // namespace

int main() {
    for (const unsigned outputs : {1U, 2U, 15U, 16U, 17U, 1061U, 1062U, 151936U, 200057U, 200058U})
        for (const unsigned rows : {1U, 8U, 31U, 32U, 33U, 47U, 64U, 100U, 128U, 256U, 512U, 1024U})
            if (std::size_t{outputs} * rows <= 20'000'000U) coverage(outputs, rows);

    // The Inkling 2 Mini verify head: 512 rows read the head once instead of 128 times (tile 4).
    const auto ink = geo::head_raster(200058U, 512U);
    require(ink.tiles == 32U && ink.groups == 12504U && ink.blocks() == 400128U, "Inkling 512-row plan");
    require(!geo::head_raster(200058U, 31U).active() && geo::head_raster(200058U, 32U).active(), "threshold 32");
    require(!geo::head_raster(0U, 512U).active(), "empty shape");

    // Both switches accept complete boolean spellings, with opposite defaults.
    for (const char* value : {"1", "true", "on", "yes", "ON"}) {
        require(strix::serve::head_raster_parse(value), "raster enabled");
        require(strix::serve::router_rows_split_parse(value), "router split enabled");
    }
    for (const char* value : {"0", "false", "off", "no", "OFF"}) {
        require(!strix::serve::head_raster_parse(value), "raster disabled");
        require(!strix::serve::router_rows_split_parse(value), "router split disabled");
    }
    require(!strix::serve::head_raster_parse(nullptr), "unset is off");
    require(strix::serve::router_rows_split_parse(nullptr), "router split: unset is on");
    for (const char* value : {"", "1 ", "11", "00", "0 ", "on "}) {
        require(!strix::serve::head_raster_parse(value), "invalid raster flag defaults off");
        require(strix::serve::router_rows_split_parse(value), "invalid router flag defaults on");
    }
    require(strix::serve::router_rows_split_enabled() ==
                strix::serve::router_rows_split_parse(
                    strix::envcfg::lookup_unrecorded(strix::serve::kRouterRowsSplitControl)),
            "router split: the process value is the parsed environment");
    require(std::string_view(strix::serve::kRouterRowsSplitControl) == "STRIX_CUDA_ROUTER_ROWS_SPLIT", "router control");

    const auto on = strix::serve::head_raster_receipt(true, 16U, 32U);
    require(on == "strix-head-raster/v1 state=on identity=dense-bf16-fp32-softcap-raster@1 rows_per_tile=16 min_rows=32 "
                  "pitched=on outputs_per_warp=2|1 order=output-major cache=default bits=identical", "receipt on");
    require(strix::serve::head_raster_receipt(false, 16U, 32U).find("state=off") != std::string::npos, "receipt off");

    if (failures != 0) {
        std::fprintf(stderr, "head_raster_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("head_raster_tests: PASS\n");
    return 0;
}
