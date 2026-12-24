// CPU test of the per-layer attention state a deepseek41 decode stage holds (strix/ds41_stage_state.hpp): a pipeline
// TAIL [first, end) leaves the state of layers [0, first) unallocated except the live-in state of its cut. Against a
// stand-in for the device table (a state that is not held is null), every access of the forward lands on held state
// for every cut: the plan's operations, the boundary import of a step, the state hashes, export / import of the
// attention state, the window rollback and reset. Cut 20 holds nothing before layer 20; cut 23 holds the caches and
// the selection of source 20 and nothing else; a whole forward and a FRONT hold what they held before.
#include "strix/deepseek41_attention_host.hpp"
#include "strix/deepseek41_batch_forward.hpp"
#include "strix/deepseek41_model.hpp"
#include "strix/deepseek41_plan.hpp"
#include "strix/ds41_attention.hpp"
#include "strix/ds41_pipeline_wire.hpp"
#include "strix/ds41_stage_state.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
#include "deepseek41_real_config.inc"

namespace pipe = strix::ds41::pipe;
namespace attn = strix::ds41::attn;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr std::uint32_t kRing = strix::deepseek41::AttentionHost::ring_capacity, kRows = 8;  // DeviceForward::max_window_rows
constexpr double kMiB = 1024.0 * 1024.0;

// The accesses DeviceForward makes to its per-layer table for a stage [first, end) with the cut `cut` (first > 0),
// written from the forward's code paths and independent of layer_state_uses.
struct Access {
    std::uint32_t layer;
    bool pipe::LayerStateUse::* field;
    const char* by;
};
std::vector<Access> accesses(const std::vector<attn::LayerAttention>& roles, std::uint32_t first, std::uint32_t end, const pipe::BoundaryPlan& cut) {
    std::vector<Access> out;
    const auto ring = &pipe::LayerStateUse::ring;
    const auto kv = &pipe::LayerStateUse::kv;
    const auto compressor = &pipe::LayerStateUse::compressor;
    const auto topk = &pipe::LayerStateUse::topk;
    for (std::uint32_t l = first; l < end; ++l) {
        const auto& r = roles[l];
        // the step's operations: window write / attention (ring), compress (own caches and carries), index (the KV
        // source's index keys, own selection), attention of a compressed layer (the KV source's KV, the index source's ids)
        out.push_back({l, ring, "attention ring"});
        if (r.owns_kv) {
            out.push_back({l, kv, "compress caches"});
            out.push_back({l, compressor, "compress carries"});
        }
        if (r.owns_index) {
            out.push_back({static_cast<std::uint32_t>(r.kv_source), kv, "index keys"});
            out.push_back({l, topk, "index selection"});
        }
        if (r.ratio != 0U) {
            out.push_back({static_cast<std::uint32_t>(r.kv_source), kv, "attention KV"});
            out.push_back({static_cast<std::uint32_t>(r.index_source), topk, "attention selection"});
        }
        // state_hashes, export_state, import_state: the stage's layers
        out.push_back({l, ring, "state ring"});
        if (r.owns_kv) out.push_back({l, kv, "state caches"});
        if (r.owns_kv && r.ratio == 2U) out.push_back({l, compressor, "state carry / rollback carry"});
        if (r.owns_index) out.push_back({l, topk, "state selection"});
    }
    if (first != 0U) {
        // step_boundary's sections and the mirrors of export_state / import_state
        for (const auto& s : cut.kv_sources) out.push_back({s.layer, kv, "boundary kv / mirror"});
        for (const auto& s : cut.topk_sources) out.push_back({s.layer, topk, "boundary top-k"});
    }
    return out;
}

void stage(const std::vector<attn::LayerAttention>& roles, const std::vector<strix::deepseek41::LayerAttributes>& attrs, std::uint32_t first,
           std::uint32_t end) {
    const std::string at = "[" + std::to_string(first) + ", " + std::to_string(end) + ")";
    const auto cut = first != 0U ? pipe::plan_boundary(attrs, first) : pipe::BoundaryPlan{};
    const auto uses = pipe::layer_state_uses(roles, first, end, cut);
    expect(uses.size() == end, at + ": one entry per layer, absolute index");
    for (const auto& a : accesses(roles, first, end, cut))
        expect(a.layer < end && uses[a.layer].*a.field, at + ": " + a.by + " of layer " + std::to_string(a.layer) + " is held");
    // nothing held that no access reads
    std::vector<pipe::LayerStateUse> read(end);
    for (const auto& a : accesses(roles, first, end, cut)) read[a.layer].*a.field = true;
    expect(read == uses, at + ": only state an access reads is held");
    for (std::uint32_t l = 0; l < first; ++l)
        expect(!uses[l].ring && !uses[l].compressor, at + ": no ring or compressor state of layer " + std::to_string(l) + " before first");
}
}  // namespace

int main() {
    const auto config = strix::deepseek41::parse_config_json(real_config_json);
    const auto attrs = strix::deepseek41::layer_attributes(config);
    const auto roles = attn::plan_from_contract(attrs);
    const auto n = static_cast<std::uint32_t>(roles.size());
    expect(n == 40U, "40 layers");
    const pipe::BoundaryPlan none;

    // a whole forward and every FRONT: every layer's state, as before
    for (std::uint32_t end = 1; end <= n; ++end) {
        const auto uses = pipe::layer_state_uses(roles, 0U, end, end < n ? pipe::plan_boundary(attrs, end) : none);
        for (std::uint32_t l = 0; l < end; ++l)
            expect(uses[l] == pipe::LayerStateUse{true, roles[l].owns_kv, roles[l].owns_kv, roles[l].owns_index},
                   "first 0, end " + std::to_string(end) + ": layer " + std::to_string(l) + " holds its whole state");
        stage(roles, attrs, 0U, end);
    }
    // every TAIL, whole and truncated
    for (std::uint32_t first = 1; first < n; ++first)
        for (const std::uint32_t end : {n, first + 1U, (first + n + 1U) / 2U})
            if (end > first && end <= n) stage(roles, attrs, first, end);

    const auto all = pipe::layer_state_uses(roles, 0U, n, none);
    const auto bytes = [&](const std::vector<pipe::LayerStateUse>& uses, std::uint32_t max_positions) {
        return pipe::layer_state_bytes(uses, roles, max_positions, kRing, kRows);
    };
    {   // cut 20: layer 20 owns its KV, its index and the candidates, so nothing of layers 0..19 is held
        const auto uses = pipe::layer_state_uses(roles, 20U, n, pipe::plan_boundary(attrs, 20U));
        for (std::uint32_t l = 0; l < 20U; ++l) expect(!uses[l].any(), "cut 20: layer " + std::to_string(l) + " holds nothing");
        for (std::uint32_t l = 20U; l < n; ++l) expect(uses[l] == all[l], "cut 20: layer " + std::to_string(l) + " as the whole forward");
        // the audit's numbers: 20 rings and the caches of sources 2 / 8 / 14 (ratio 2)
        for (const auto& [positions, mib] : {std::pair{131072U, 68.12}, std::pair{1048576U, 535.37}}) {
            const auto whole = bytes(all, positions), tail = bytes(uses, positions);
            const std::uint64_t rings = 20U * std::uint64_t{kRing} * attn::kWindowEntryBytes;
            const std::uint64_t caches = 3U * std::uint64_t{positions / 2U + 1U} * (attn::kKvEntryBytes + attn::kIdxEntryBytes);
            expect(whole.rings - tail.rings == rings && whole.caches - tail.caches == caches, "cut 20: rings 0..19 and caches 2 / 8 / 14 are not allocated");
            const double saved = static_cast<double>(rings + caches) / kMiB;
            expect(saved > mib - 0.005 && saved < mib + 0.005, "cut 20 at " + std::to_string(positions) + ": " + std::to_string(saved) + " MiB of rings and caches");
            expect(whole.compressor - tail.compressor == 3U * ((2U * 8U * 512U + 4U * 512U) * 4U + 8U) && whole.topk - tail.topk == 3U * 8U * 513U * 4U,
                   "cut 20: and the compressor inputs, carries and selections of sources 2 / 8 / 14");
            std::printf("cut 20 at %u positions: %.2f MiB of per-layer state, %.2f MiB less than layers [0, 40)\n", positions,
                        static_cast<double>(tail.total()) / kMiB, static_cast<double>(whole.total() - tail.total()) / kMiB);
        }
    }
    {   // cut 23: layers 23.. read source 20's KV and index keys (to the end) and layer 23 its selection
        const auto cut = pipe::plan_boundary(attrs, 23U);
        expect(cut.kv_sources.size() == 1U && cut.kv_sources[0].layer == 20U && cut.topk_sources.size() == 1U && cut.topk_sources[0].layer == 20U,
               "cut 23 carries source 20");
        const auto uses = pipe::layer_state_uses(roles, 23U, n, cut);
        for (std::uint32_t l = 0; l < 23U; ++l)
            expect(uses[l] == (l == 20U ? pipe::LayerStateUse{false, true, false, true} : pipe::LayerStateUse{}),
                   "cut 23: layer " + std::to_string(l) + (l == 20U ? " holds the caches and the selection (live-in), no ring, no carry" : " holds nothing"));
        for (std::uint32_t l = 23U; l < n; ++l) expect(uses[l] == all[l], "cut 23: layer " + std::to_string(l) + " as the whole forward");
        const auto whole = bytes(all, 131072U), tail = bytes(uses, 131072U);
        expect(whole.caches - tail.caches == 3U * std::uint64_t{65537U} * 356U, "cut 23: the caches of source 20 stay (131,073 entries)");
        expect(whole.rings - tail.rings == 23U * std::uint64_t{kRing} * attn::kWindowEntryBytes, "cut 23: rings 0..22 are not allocated");
        // a truncated TAIL [23, 24): the sections of the cut still arrive, so their state is held
        const auto narrow = pipe::layer_state_uses(roles, 23U, 24U, cut);
        expect(narrow[20] == pipe::LayerStateUse{false, true, false, true}, "cut 23, layers [23, 24): source 20's live-in state");
    }
    {   // cut 37: KV of 20 and the selection of 36 (layers 37..39), no state of 24 / 28 / 32
        const auto uses = pipe::layer_state_uses(roles, 37U, n, pipe::plan_boundary(attrs, 37U));
        for (std::uint32_t l = 0; l < 37U; ++l)
            expect(uses[l] == (l == 20U ? pipe::LayerStateUse{false, true, false, false} : l == 36U ? pipe::LayerStateUse{false, false, false, true} : pipe::LayerStateUse{}),
                   "cut 37: layer " + std::to_string(l));
    }
    // refusals: a range outside the plan, a boundary plan of another cut
    const auto throws = [&](std::uint32_t first, std::uint32_t end, const pipe::BoundaryPlan& cut) {
        try {
            (void)pipe::layer_state_uses(roles, first, end, cut);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    expect(throws(20U, 41U, pipe::plan_boundary(attrs, 20U)) && throws(20U, 20U, pipe::plan_boundary(attrs, 20U)), "a range outside the plan is refused");
    expect(throws(20U, n, pipe::plan_boundary(attrs, 23U)) && throws(23U, n, none), "the boundary plan of another cut is refused");

    // BatchForward TAIL live-layer pool sizing and decode plan: cuts 20 and 22 hold only KV source 20 (ratio 1),
    // dropping the three ratio-2 sources (2, 8, 14) -> 1.0x vs 2.5x entries per position, and omit [0, first_layer) weights.
    {
        const std::uint64_t entry = attn::kKvEntryBytes + attn::kIdxEntryBytes;
        const std::uint64_t units = 65536U;
        const auto whole_pool = strix::deepseek41::batch_pool_storage_bytes(units, roles, all, entry);
        expect(whole_pool == strix::deepseek41::batch_pool_storage_bytes(units, roles, n, entry),
               "BatchForward pool bytes with whole uses matches legacy overload");
        const auto uses20 = pipe::layer_state_uses(roles, 20U, n, pipe::plan_boundary(attrs, 20U));
        const auto uses22 = pipe::layer_state_uses(roles, 22U, n, pipe::plan_boundary(attrs, 22U));
        const auto pool20 = strix::deepseek41::batch_pool_storage_bytes(units, roles, uses20, entry);
        const auto pool22 = strix::deepseek41::batch_pool_storage_bytes(units, roles, uses22, entry);
        expect(pool20 == units * entry && pool22 == units * entry,
               "BatchForward TAIL pool at cut 20 and cut 22 allocates only KV source 20 (ratio 1)");
        expect(whole_pool - pool20 == 3U * (units / 2U) * entry,
               "BatchForward TAIL pool drops ratio-2 KV sources 2/8/14");
        const std::map<std::uint64_t, std::uint64_t> free_ranges{{0U, units / 2U}};
        expect(strix::deepseek41::batch_pool_free_bytes(free_ranges, roles, uses20, entry) == (units / 2U) * entry,
               "BatchForward TAIL pool_free_bytes respects live-in state_uses");

        strix::deepseek41::TargetModel tm;
        tm.config = config;
        tm.layers = attrs;
        for (const auto& t : strix::deepseek41::expected_target_tensors(config)) {
            strix::ManifestTensor mt;
            mt.name = t.name;
            mt.dimensions = t.dimensions;
            mt.ggml_type = strix::deepseek41::canonical_type(t.type_mask);
            mt.role = t.role;
            mt.residency = t.residency;
            mt.layer = t.layer;
            tm.manifest.tensors.push_back(std::move(mt));
        }
        const auto tail_plan = strix::deepseek41::build_decode_plan(tm, 22U, n, false, true);
        bool any_below = false, saw_embed = false, saw_head = false;
        for (const auto& step : tail_plan.steps) {
            if (step.op == strix::deepseek41::Op::embed) saw_embed = true;
            if (step.op == strix::deepseek41::Op::head) saw_head = true;
            if (step.layer >= 0 && static_cast<std::uint32_t>(step.layer) < 22U) any_below = true;
        }
        expect(!any_below && !saw_embed && saw_head, "BatchForward TAIL plan [22, 40) omits embed and layers 0..21");
    }
    if (failures != 0) {
        std::fprintf(stderr, "ds41 stage state tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("ds41 stage state tests pass");
    return 0;
}
