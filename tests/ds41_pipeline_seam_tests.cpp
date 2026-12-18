// CPU test: the layer-cut seam the shared partition planner prices for deepseek41 (models/deepseek-v4.1-flash.toml,
// [multi_device.partition] seam_* rows) is the strix/ds41-pipeline-v1 step the engine sends (plan_boundary /
// step_bytes of the released attention organisation), for every cut, several rows and contexts; cut 20 and cut 23
// with their numbers; a cost without seam state prices rows x hop_bytes_per_row as before.
#include "strix/deepseek41_model.hpp"
#include "strix/ds41_pipeline_wire.hpp"
#include "strix/model_description.hpp"
#include "strix/pair/partition_spec.hpp"
#include "strix/pair/split_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
#include "deepseek41_real_config.inc"

namespace pipe = strix::ds41::pipe;
namespace split = strix::pair::split;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

split::Costs seam_costs(const strix::pair::partition::Spec& spec, double context_rows) {
    split::Costs c;
    c.rates = {1.0e6, 1.0e6};
    c.link = {0.05, 2.0e6};
    c.hop_bytes_per_row = spec.seam_bytes_per_row;
    c.hop_fixed_bytes = spec.seam_fixed_bytes;
    c.seam_state = spec.seam_state;
    c.context_rows = context_rows;
    return c;
}
}  // namespace

int main() {
    const auto config = strix::deepseek41::parse_config_json(real_config_json);
    const auto attrs = strix::deepseek41::layer_attributes(config);
    const auto geo = pipe::boundary_geometry(config);
    const auto description = strix::model_description::load(std::string(STRIX_SOURCE_DIR) + "/models/deepseek-v4.1-flash.toml");
    const auto declared = strix::pair::partition::declared_spec(description);
    expect(declared.has_value(), "the model declares a partition specification");
    if (!declared) return 1;
    const auto& spec = *declared;
    // The 1214 description carries the same partition seam specification as 1017.
    const auto desc1214 = strix::model_description::load(std::string(STRIX_SOURCE_DIR) + "/models/deepseek-v4.1-flash-1214.toml");
    const auto decl1214 = strix::pair::partition::declared_spec(desc1214);
    expect(decl1214.has_value(), "1214 declares a partition specification");
    if (decl1214) {
        expect(decl1214->seam_bytes_per_row == spec.seam_bytes_per_row, "1214 seam_bytes_per_row matches 1017");
        expect(decl1214->seam_fixed_bytes == spec.seam_fixed_bytes, "1214 seam_fixed_bytes matches 1017");
        expect(decl1214->seam_state.size() == spec.seam_state.size(), "1214 seam_state count matches 1017");
        for (std::size_t i = 0; i < std::min(decl1214->seam_state.size(), spec.seam_state.size()); ++i) {
            const auto& a = decl1214->seam_state[i];
            const auto& b = spec.seam_state[i];
            expect(a.producer == b.producer && a.last_reader == b.last_reader &&
                       a.bytes_per_row == b.bytes_per_row && a.bytes_per_context_row == b.bytes_per_context_row &&
                       a.fixed_bytes == b.fixed_bytes,
                   "1214 seam_state[" + std::to_string(i) + "] matches 1017");
        }
    }
    expect(spec.layers == geo.layers, "layers");
    // the per-row and per-step base: residual streams + token id + FFN mix; header + step fields + the mix section
    expect(spec.seam_bytes_per_row == static_cast<double>(geo.stream_bytes_per_row() + 4U + geo.mix_floats() * 4U), "seam row = streams + token + mix");
    expect(spec.seam_fixed_bytes == static_cast<double>(pipe::kHeaderBytes + 24U + 16U), "seam framing");
    expect(spec.seam_state.size() == 13U, "4 KV sources, 8 index sources, the candidate source");

    // every cut: the declared rows give the wire's bytes
    for (std::uint32_t cut = 1; cut < geo.layers; ++cut) {
        const auto plan = pipe::plan_boundary(attrs, cut);
        std::size_t sections = 0;
        for (const auto& s : spec.seam_state) sections += s.crosses(cut) ? 1U : 0U;
        expect(sections == plan.kv_sources.size() + plan.topk_sources.size() + (plan.candidate_source >= 0 ? 1U : 0U),
               "cut " + std::to_string(cut) + ": the sections that cross");
        for (const std::uint32_t rows : {2U, 8U, 16U, 64U, 256U})
            for (const std::uint32_t context : {1024U, 8192U, 65536U, 131072U, 262144U, 1048576U}) {
                // a step that ends at the context: rows even (whole ratio-2 entries), the end a multiple of the block
                const auto wire = pipe::step_bytes(plan, geo, context - rows, rows);
                const double priced = seam_costs(spec, context).hop_bytes(cut, rows);
                expect(priced == static_cast<double>(wire.total()),
                       "cut " + std::to_string(cut) + " rows " + std::to_string(rows) + " context " + std::to_string(context) + ": " +
                           std::to_string(priced) + " vs wire " + std::to_string(wire.total()));
            }
        // any position and row count: within half a ratio-2 entry and the candidate rows' rounding
        for (const std::uint32_t rows : {1U, 3U, 5U, 8U})
            for (const std::uint32_t position : {0U, 1U, 7U, 100U, 4095U, 65533U, 500001U}) {
                const auto wire = pipe::step_bytes(plan, geo, position, rows);
                const double priced = seam_costs(spec, static_cast<double>(position + rows)).hop_bytes(cut, rows);
                expect(std::fabs(priced - static_cast<double>(wire.total())) <= 178.0 + static_cast<double>(rows),
                       "cut " + std::to_string(cut) + ": any position within the rounding");
            }
    }

    // cut 20: layer 20 owns its KV, its selection and the candidate pool, so the cut carries rows only.
    // cut 23: layers 23.. read layer 20's KV (to the end), its selection (layer 23) and its candidates (to layer 36).
    const auto c8k = seam_costs(spec, 8192.0);
    expect(c8k.hop_bytes(20U, 1U) == 82092.0, "cut 20, one row: 82,020 + 72 bytes");
    expect(c8k.hop_bytes(23U, 1U) == 85572.0, "cut 23, one row at 8,192 positions: the wire's 85,572 bytes");
    const auto c1m = seam_costs(spec, 1048576.0);
    expect(c1m.hop_bytes(20U, 1U) == 82092.0, "cut 20 does not grow with the context");
    expect(c1m.hop_bytes(23U, 1U) == 82092.0 + 356.0 + 2052.0 + 131072.0 + 48.0, "cut 23 at 1M positions: 131,072 candidate bytes per row");
    expect(c1m.hop_bytes(37U, 1U) == 82092.0 + 356.0 + 2052.0 + 32.0, "cut 37: KV of 20 and the selection of 36, no candidates");
    std::printf("seam bytes per decode row: cut 20 %.0f; cut 23 %.0f (8K) / %.0f (128K) / %.0f (1M); the scalar before: 10240\n",
                c8k.hop_bytes(20U, 1U), c8k.hop_bytes(23U, 1U), seam_costs(spec, 131072.0).hop_bytes(23U, 1U), c1m.hop_bytes(23U, 1U));

    // the planner's layer forms price the cut they place: pinned cuts 20 and 23, one and several windows
    std::vector<split::Stage> stages(geo.layers);
    for (std::uint32_t l = 0; l < geo.layers; ++l) {
        stages[l].layer = l;
        stages[l].bytes = 1.0e6;
    }
    for (const std::uint32_t cut : {20U, 23U})
        for (const std::uint32_t windows : {1U, 4U}) {
            split::Pass pass;
            pass.rows = 16U;
            pass.windows = windows;
            const auto e = split::layers(stages, pass, c1m, cut);
            expect(e.cut == cut && e.link_ms == double(windows) * c1m.link.ms(c1m.hop_bytes(cut, 16U)), "layers: the pinned cut's hop, per window");
            const std::vector<split::Group> groups = {{cut, {0U}}, {geo.layers, {1U}}};
            const auto g = split::grouped(stages, pass, c1m, groups);
            expect(std::fabs(g.link_ms - e.link_ms) <= 1e-9 * e.link_ms, "grouped: the same seam as the two-stage line");
        }
    {   // a chain of three stages prices each of its cuts
        split::Pass pass;
        pass.rows = 16U;
        auto c3 = c1m;
        c3.rates = {1.0e6, 1.0e6, 1.0e6};
        const auto e = split::layers_chain(stages, pass, c3, 3U);
        double want = 0.0;
        for (const auto cut : e.cuts) want += c3.link.ms(c3.hop_bytes(cut, 16U));
        expect(e.cuts.size() == 2U && std::fabs(e.link_ms - want) <= 1e-9 * want, "chain: the sum of its cuts' hops");
    }
    {   // no seam state: rows x hop_bytes_per_row, the estimate every other model keeps
        split::Costs plain;
        plain.rates = {1.0e6, 1.0e6};
        plain.link = {0.05, 2.0e6};
        plain.hop_bytes_per_row = 10240.0;
        plain.context_rows = 1048576.0;  // unused without seam state
        expect(!plain.cut_aware(), "plain cost");
        for (std::uint32_t cut = 1; cut < geo.layers; ++cut) expect(plain.hop_bytes(cut, 7U) == 10240.0 * 7.0, "plain cost: the product");
    }
    if (failures != 0) {
        std::fprintf(stderr, "ds41 pipeline seam tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("ds41 pipeline seam tests pass");
    return 0;
}
