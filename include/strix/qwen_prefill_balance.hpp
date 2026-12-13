#pragma once
#include "strix/serve/json.hpp"
#include "strix/pair/balance.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/prefill_frame_plan.hpp"
#include "strix/pair/regime.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/qwen_prefill_pipeline.hpp"
#include "strix/lever.hpp"
#include "strix/env_flags.hpp"
#include <array>
#include <algorithm>
#include <vector>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strix::qwen_pp {
// Interior cut layers of the model; a cut at or past the model's last layer is never legal (legal_cuts scans only
// the model's own layers).
using LegalCuts = std::array<bool, max_pair_layers + 1U>;
inline std::uint32_t validate_cut(std::uint32_t cut, const LegalCuts& legal,
                                  std::uint32_t layers = PairGeometry::flash_next().layers) {
    if (cut == 0U || cut >= layers || cut >= max_pair_layers || !legal[cut])
        throw std::invalid_argument("pair prefill cut requires an interior folded attention-HC boundary of the reference kind");
    return cut;
}
// Unset STRIX_QWEN_PF_PIPE_CUT: stage A ends after layer 22 (cut 23), measured fastest with 4,096-row chunks
// (32K 12.08 s vs 12.44-12.51 s at 24; 128K 47.53-47.55 s vs 49.36-50.15 s; 20-22 slower), because stage A also
// runs the embedding/PLE prelude and the seam pack. Falls back to 24 when 23 is not a legal boundary.
// STRIX_QWEN_PF_PIPE_CUT=24 restores the even split. With stage B timed honestly (it drains the device before
// waiting for a frame) the stages at 23 are 10.0-10.1 s and 10.2 s at 32K; half-layer cuts 22.5 and 23.5 measured
// 11.82-11.85 s against 11.61-11.69 s at 23, so 23 stays. Since then (length chunk policy, faster QSA) the
// half cut 23.5 wins below 64K context and loses at 128K: qwen.pair_half_cut (below) picks it per prompt.
inline constexpr std::uint32_t measured_default_cut = 23U;
// Default cut of a geometry. Flash Next (48 x 2560 x 4): the measured cut 23 (24 when 23 is not legal), unchanged.
// 40 layers: the measured cut 20 (below). Any other depth: the legal cut nearest round(23 L / 48) (ties to the lower
// layer), the measured balance point
// scaled to the depth (same layer pattern; a prediction until that model's pair receipt; the cost model overrides).
inline bool default_cut_is_measured(const PairGeometry& geometry) { return geometry == PairGeometry::flash_next(); }
// The 40-layer contract (Qwen4): the two-node device receipt measured the even whole cut 20 faster than the scaled 19
// at 32K and 128K with identical tokens, so 20 is its default (nearest legal cut when 20 is not one);
// STRIX_QWEN_PF_PIPE_CUT=19 restores the scaled cut. It stays a whole cut: the half cut is a Flash Next measurement.
inline constexpr std::uint32_t measured_default_cut_layers40 = 20U;
inline bool default_whole_cut_is_measured(const PairGeometry& geometry) {
    return default_cut_is_measured(geometry) || geometry.layers == 40U;
}
inline std::uint32_t default_cut(const LegalCuts& legal, const PairGeometry& geometry = PairGeometry::flash_next()) {
    if (default_cut_is_measured(geometry)) return legal[measured_default_cut] ? measured_default_cut : 24U;
    const auto target = geometry.layers == 40U ? measured_default_cut_layers40
        : (2U * measured_default_cut * geometry.layers + 48U) / 96U;
    for (std::uint32_t distance = 0; distance < geometry.layers; ++distance) {
        if (distance < target && legal[target - distance]) return target - distance;
        if (target + distance < geometry.layers && legal[target + distance]) return target + distance;
    }
    throw std::invalid_argument("pair prefill model has no legal folded attention-HC cut");
}
inline std::uint32_t parse_cut(const char* value, const LegalCuts& legal,
                               const PairGeometry& geometry = PairGeometry::flash_next()) {
    std::uint32_t cut = value ? 0U : default_cut(legal, geometry);
    if (value) {
        const std::string_view text(value);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), cut);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
            throw std::invalid_argument("STRIX_QWEN_PF_PIPE_CUT requires a layer number");
    }
    return validate_cut(cut, legal, geometry.layers);
}
// STRIX_QWEN_PF_PIPE_CUT=N.5 cuts inside layer N, after its attention sub-block (stage A runs the attention of
// layer N, stage B its expert half). `legal_half[N]` marks layers whose feed-forward mix can carry the seam.
inline pair::StageCut parse_stage_cut(const char* value, const LegalCuts& legal, const LegalCuts& legal_half,
                                      const PairGeometry& geometry = PairGeometry::flash_next()) {
    if (!value || std::string_view(value).find('.') == std::string_view::npos) return parse_cut(value, legal, geometry);
    pair::StageCut cut;
    try { cut = pair::StageCut::parse(value); }
    catch (const std::invalid_argument&) {
        throw std::invalid_argument("STRIX_QWEN_PF_PIPE_CUT requires a layer number or a half layer (N.5)");
    }
    if (cut.layer == 0U || cut.layer >= geometry.layers || !legal_half[cut.layer])
        throw std::invalid_argument("pair prefill half-layer cut requires an interior feed-forward HC boundary");
    return cut;
}
// Whole cuts (first = true): the layer opens with `mix` and has `inject`. Half cuts: it has both, in that order.
template<class Steps, class Op> LegalCuts legal_cuts(const Steps& steps, Op mix, Op inject, bool first,
                                                    std::uint32_t layers = PairGeometry::flash_next().layers) {
    if (layers > max_pair_layers) throw std::invalid_argument("pair prefill model is deeper than the pair cut table");
    LegalCuts legal{};
    for (std::uint32_t layer = 1; layer < layers; ++layer) {
        bool opened = false, mixed = false, injected = false, valid = true;
        for (const auto& step : steps) {
            if (step.layer != layer) continue;
            if (step.op == mix) { if (first && opened) valid = false; mixed = true; }
            else if (step.op == inject) { if (!mixed) valid = false; injected = true; }
            opened = true;
        }
        legal[layer] = valid && mixed && injected;
    }
    return legal;
}
struct LayerCosts {
    std::vector<double> layers = std::vector<double>(48U);    // one entry per decoder layer (default: Flash Next depth)
    // Optional "attention": per-layer cost of the attention sub-block (part of `layers`); enables half-layer cuts
    // in the cost-model choice. Without it an explicit half cut is predicted as half of its layer.
    std::vector<double> attention = std::vector<double>(48U); // one entry per decoder layer when has_attention
    bool has_attention = false;
    double lm_head = 0;
    std::uint64_t context = 0;
    // Measured sender staging/CRC/wire cost; optional for old compute-only files.
    double transfer_ms_per_row = 0;
    double fixed_ms = 0;
    bool has_transfer = false;
    // Optional increment to the balanced length model, in ms per causal query/key pair.
    double causal_ms_per_pair = 0.0;
    // Optional "pipeline": this pair's measured two-stage length costs (pair::PipelineCost fields fixed_ms, ms_per_row,
    // seam_ms, handoff_fixed_ms, handoff_ms_per_row, single_ms_per_row). When present the length policy prices frames
    // with it instead of the geometry-scaled calibration (pipeline_cost_for).
    std::optional<pair::PipelineCost> pipeline;
};
inline const serve::Json& cost_field(const serve::Json& object, std::string_view key) {
    const auto* value = object.find(key);
    if (!value) throw std::invalid_argument("pair prefill costs missing field: " + std::string(key));
    return *value;
}
inline double cost_number(const serve::Json& value) {
    if (!value.is_number()) throw std::invalid_argument("pair prefill costs must be numbers");
    const double number = value.as_double();
    if (!std::isfinite(number) || number < 0) throw std::invalid_argument("pair prefill costs must be finite and nonnegative");
    return number;
}
// Schema: {"buckets":[{"context":32768,"layers":{"0":ms_per_row,...,"47":ms_per_row},"lm_head":ms_per_row}]}.
// Optional per bucket: "attention", "transfer_ms_per_row" + "fixed_ms", "causal_ms_per_pair" and
// "pipeline":{"fixed_ms":..,"ms_per_row":..,"seam_ms":..,"handoff_fixed_ms":..,"handoff_ms_per_row":..,"single_ms_per_row":..}.
// Use the smallest covering context bucket, or the largest bucket beyond calibration.
inline LayerCosts parse_costs(std::string_view text, std::uint64_t context,
                              std::uint32_t model_layers = PairGeometry::flash_next().layers) {
    const auto layer_count = static_cast<std::size_t>(model_layers);
    const auto root = serve::parse_json(text);
    const auto& buckets = cost_field(root, "buckets").as_array();
    if (buckets.empty()) throw std::invalid_argument("pair prefill costs require at least one context bucket");
    LayerCosts selected;
    bool found = false;
    std::vector<std::uint64_t> seen;
    for (const auto& bucket : buckets) {
        const auto bucket_context = cost_field(bucket, "context").as_int();
        if (bucket_context <= 0) throw std::invalid_argument("pair prefill cost context must be positive");
        LayerCosts candidate;
        candidate.layers.assign(layer_count, 0.0);
        candidate.attention.assign(layer_count, 0.0);
        candidate.context = static_cast<std::uint64_t>(bucket_context);
        if (const auto* causal = bucket.find("causal_ms_per_pair"))
            candidate.causal_ms_per_pair = cost_number(*causal);
        if (const auto* pipeline = bucket.find("pipeline")) {
            if (!pipeline->is_object() || pipeline->as_object().size() != 6U)
                throw std::invalid_argument("pair prefill costs: pipeline requires fixed_ms, ms_per_row, seam_ms, "
                                            "handoff_fixed_ms, handoff_ms_per_row and single_ms_per_row");
            pair::PipelineCost measured;
            measured.fixed_ms = cost_number(cost_field(*pipeline, "fixed_ms"));
            measured.ms_per_row = cost_number(cost_field(*pipeline, "ms_per_row"));
            measured.seam_ms = cost_number(cost_field(*pipeline, "seam_ms"));
            measured.handoff_fixed_ms = cost_number(cost_field(*pipeline, "handoff_fixed_ms"));
            measured.handoff_ms_per_row = cost_number(cost_field(*pipeline, "handoff_ms_per_row"));
            measured.single_ms_per_row = cost_number(cost_field(*pipeline, "single_ms_per_row"));
            if (!(measured.ms_per_row > 0.0) || !(measured.single_ms_per_row > 0.0))
                throw std::invalid_argument("pair prefill costs: pipeline row costs must be positive");
            candidate.pipeline = measured;
        }
        const auto* transfer = bucket.find("transfer_ms_per_row");
        const auto* fixed = bucket.find("fixed_ms");
        if ((transfer == nullptr) != (fixed == nullptr))
            throw std::invalid_argument("pair prefill costs require both transfer_ms_per_row and fixed_ms");
        if (transfer) {
            candidate.transfer_ms_per_row = cost_number(*transfer);
            candidate.fixed_ms = cost_number(*fixed);
            candidate.has_transfer = true;
        }
        if (std::find(seen.begin(), seen.end(), candidate.context) != seen.end())
            throw std::invalid_argument("pair prefill costs contain duplicate context buckets");
        seen.push_back(candidate.context);
        const auto& layers = cost_field(bucket, "layers");
        if (!layers.is_object() || layers.as_object().size() != candidate.layers.size())
            throw std::invalid_argument("pair prefill costs require exactly " + std::to_string(layer_count) +
                " layer costs (one per model layer)");
        double total = 0;
        for (std::size_t layer = 0; layer < candidate.layers.size(); ++layer) {
            candidate.layers[layer] = cost_number(cost_field(layers, std::to_string(layer)));
            total += candidate.layers[layer];
        }
        if (const auto* attention = bucket.find("attention")) {
            if (!attention->is_object() || attention->as_object().size() != candidate.attention.size())
                throw std::invalid_argument("pair prefill costs require exactly " + std::to_string(layer_count) +
                    " attention costs (one per model layer)");
            for (std::size_t layer = 0; layer < candidate.attention.size(); ++layer) {
                candidate.attention[layer] = cost_number(cost_field(*attention, std::to_string(layer)));
                if (candidate.attention[layer] > candidate.layers[layer])
                    throw std::invalid_argument("pair prefill attention cost exceeds its layer cost");
            }
            candidate.has_attention = true;
        }
        candidate.lm_head = cost_number(cost_field(bucket, "lm_head"));
        if (!std::isfinite(total + candidate.lm_head) || total <= 0)
            throw std::invalid_argument("pair prefill costs require positive finite layer work");
        if (!found || (candidate.context >= context && (selected.context < context || candidate.context < selected.context)) ||
            (candidate.context < context && selected.context < context && candidate.context > selected.context)) {
            selected = candidate; found = true;
        }
    }
    return selected;
}
inline LayerCosts load_costs(const char* path, std::uint64_t context,
                             std::uint32_t model_layers = PairGeometry::flash_next().layers) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::invalid_argument("cannot open STRIX_QWEN_PF_PIPE_COSTS file");
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    return parse_costs(text, context, model_layers);
}
struct CutPrediction {
    std::uint32_t cut = 24; double a = 0; double b = 0; bool half = false;
    std::array<double, 2> scale{1.0, 1.0};
    pair::StageCut stage() const noexcept { return {cut, half}; }
    // The fallback runs both stages on rank 0. Stage B already includes
    // rank 1's scale, including its head.
    double single_ms_per_row() const noexcept { return a + b * (scale[0] / scale[1]); }
};
inline std::array<double, 2> pair_cost_scale(std::span<const double> scale) {
    if (std::all_of(scale.begin(), scale.end(), [](double v) { return v == 1.0; })) return {1.0, 1.0};
    if (scale.size() != 2U || !std::all_of(scale.begin(), scale.end(), [](double v) { return v > 0 && std::isfinite(v); }))
        throw std::invalid_argument("pair prefill cut needs a positive finite cost scale per rank (2)");
    return {scale[0], scale[1]};
}
inline std::vector<double> attention_costs(const LayerCosts& costs) {
    if (costs.has_attention) return costs.attention;
    auto front = costs.layers;
    for (auto& value : front) value *= 0.5;
    return front;
}
inline CutPrediction predict_cut(const LayerCosts& costs, pair::StageCut cut, std::span<const double> rank_scale = {}) {
    const auto scale = pair_cost_scale(rank_scale);
    const auto split = pair::predict_split(costs.layers, attention_costs(costs), costs.lm_head, cut.layer, cut.half);
    return {split.cut, split.a * scale[0], split.b * scale[1], split.half, scale};
}
// Half-layer cuts compete only when the costs carry the attention sub-block times. `rank_scale` (pair route: two
// entries, pair/chain_topology.hpp stage_cost_scale of the declared topology) multiplies the costs of the rank running
// each stage; empty or all 1.0 (equal or undeclared nodes) is the equal-rank balance, bit for bit.
inline CutPrediction choose_cut(const LayerCosts& costs, const LegalCuts& legal, const LegalCuts& legal_half = {},
                                std::span<const double> rank_scale = {}) {
    const auto scale = pair_cost_scale(rank_scale);
    try {
        if (scale[0] != 1.0 || scale[1] != 1.0) {
            const auto front = attention_costs(costs);
            std::array<std::vector<double>, 2> layer{costs.layers, costs.layers}, attention{front, front};
            for (std::size_t r = 0; r < 2U; ++r)
                for (std::size_t l = 0; l < costs.layers.size(); ++l) { layer[r][l] = costs.layers[l] * scale[r]; attention[r][l] = front[l] * scale[r]; }
            const std::span<const double> stage[2] = {layer[0], layer[1]};
            const std::span<const double> fronts[2] = {attention[0], attention[1]};
            const auto chain = pair::balance_chain(std::span<const std::span<const double>>(stage),
                std::span<const std::span<const double>>(fronts), costs.lm_head * scale[1],
                [&](std::uint32_t cut) { return legal[cut]; },
                [&](std::uint32_t cut) { return costs.has_attention && legal_half[cut]; });
            return {chain.cuts.at(0), chain.work.at(0), chain.work.at(1), chain.half.at(0), scale};
        }
        const auto split = pair::balance_split(costs.layers, attention_costs(costs), costs.lm_head,
            [&](std::uint32_t cut) { return legal[cut]; },
            [&](std::uint32_t cut) { return costs.has_attention && legal_half[cut]; });
        return {split.cut, split.a, split.b, split.half};
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("pair prefill model has no legal folded attention-HC cut");
    }
}
// Largest prefix the pipeline carries: full tiles, then a remainder on the 16-row tail grain. The cursor runs a
// remainder as a merged partial block and 64 / 16-row tail blocks, and only its last rem % 16 rows serially; a
// serial row has no seam (each rank would run its own whole model), so those rows go to the hand-off suffix.
inline constexpr std::uint32_t pipe_tail_grain = 16U;
inline std::uint64_t legal_prefix(std::uint64_t prompt, std::uint32_t rows) {
    if (rows < 16U || rows % 8U != 0U) throw std::invalid_argument("pair handoff invalid tile rows");
    return prompt - prompt % pipe_tail_grain;
}
struct PromptRoute { std::uint64_t prefix = 0; const char* reason = "single-short"; };
inline PromptRoute choose_prompt_route(std::uint64_t prompt, std::uint32_t rows,
    const LayerCosts* costs, const CutPrediction& prediction) {
    const auto prefix = legal_prefix(prompt, rows);
    if (prefix <= rows) return {};
    // Conservative fallback from the supplied 32K/128K end-to-end receipts:
    // savings = 1.84s + (N-32768)*23.01s/98304, crossing at 24907 rows.
    // Round up to a 4096-row boundary (the measured default organization).
    // This is a routing estimate, not qualification of short-context speed.
    if (!costs || !costs->has_transfer)
        return prefix >= 28672U ? PromptRoute{prefix, "pipeline-measured-estimate"} : PromptRoute{};
    const auto n = static_cast<double>(prefix);
    const auto tile = static_cast<double>(rows);
    const auto chunks = static_cast<double>((prefix + rows - 1U) / rows);
    const auto transfer = costs->transfer_ms_per_row * tile + costs->fixed_ms;
    const auto stage = std::max({prediction.a * tile, prediction.b * tile, transfer});
    // Keep the old, slower handoff fit until the overlapped path is measured.
    const auto handoff_ms = 266.6666667 + n * (5200.0 / 98304.0);
    const auto pipe_ms = (prediction.a + prediction.b) * tile + transfer +
        (chunks - 1.0) * stage + handoff_ms;
    return pipe_ms < prediction.single_ms_per_row() * n ?
        PromptRoute{prefix, "pipeline-cost-model"} : PromptRoute{0U, "single-cost-model"};
}
struct ChunkChoice {
    std::uint32_t rows = 0;
    const char* reason = "legacy";
};
inline bool valid_chunk(std::uint32_t rows, std::uint64_t prompt) {
    return rows >= 16U && rows <= 16384U && rows % 8U == 0U &&
        prompt != 0U && prompt % 8U == 0U && (prompt % rows == 0U || prompt % rows >= 16U);
}
inline ChunkChoice choose_chunk(const char* value, std::uint32_t legacy, std::uint64_t prompt,
    const LayerCosts* costs, const CutPrediction& prediction) {
    prompt = legal_prefix(prompt, legacy);
    if (value && std::string_view(value) == "legacy") return {legacy, "legacy"};
    // Unset: 4096-row chunks, which were faster than legacy, 2048, 8192 and the
    // cost-model choice at 32K and 128K, all exact. Prompts where 4096 is not a legal chunk keep legacy.
    if (!value) {
        constexpr std::uint32_t measured_best = 4096U;
        if (measured_best <= legacy && measured_best < prompt && valid_chunk(measured_best, prompt))
            return {measured_best, "measured-default"};
        return {legacy, "legacy"};
    }
    if (value && std::string_view(value) != "auto") {
        std::uint32_t rows = 0;
        const std::string_view text(value);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), rows);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
            !valid_chunk(rows, prompt) || rows > legacy)
            throw std::invalid_argument("STRIX_QWEN_PF_PIPE_CHUNK requires legacy, auto, or 16..legacy rows in multiples of 8 with a valid tail");
        return {rows, "explicit"};
    }
    if (!costs || !costs->has_transfer) return {legacy, "auto-no-transfer-costs"};
    // Both stages must cover the seam, including an unbalanced cut's faster stage.
    for (const auto rows : {1024U, 2048U, 4096U, 8192U, 16384U}) {
        if (rows > legacy || rows > prompt || !valid_chunk(rows, prompt)) continue;
        const auto b = prediction.b - (prompt > rows ? costs->lm_head * prediction.scale[1] : 0.0);
        const auto compute = std::min(prediction.a, b);
        if (compute * rows > costs->transfer_ms_per_row * rows + costs->fixed_ms)
            return {rows, "auto-cost-model"};
    }
    return {legacy, "auto-transfer-bound"};
}
// Measured two-stage costs (14-nov pair receipts: exact, host USB4 route, cut 23): per chunk, both stages,
// P(c) = 168 + 0.5474 c ms (2,415 at 4,096 rows, 1,288 at 2,048, 752 at 1,024); seam latency 35 ms once;
// hand-off 28 + 0.0028 n ms (51 at 8K, 120 at 32K); one node 0.536 ms/row with its own T8192/T16384 tiles.
inline constexpr pair::PipelineCost pipeline_cost{168.0, 0.5474, 35.0, 28.0, 0.0028, 0.536};
// Alternate cuts and layer-only cost files still use this balanced cut-23 calibration, not their
// supplied stage imbalance. Their crossover and native exactness remain unqualified.
//
// The calibration belongs to the geometry it was measured on (Flash Next: 48 layers, hidden 2560, 4 streams). Used
// as is for another model it prices every row at that model's work: Qwen4 (40 x 2048) costs about half as much per
// row, so the length model predicted 11.0 s for a 32K pipeline that runs in about 6.3 s. pipeline_cost_for scales
// each term by what it is made of, from the two model contracts alone:
//   row work (ms_per_row, single_ms_per_row)   layers x hidden^2 (dense and routed GEMM work per row);
//   per-chunk fixed cost                       layers (launches and fences per layer step);
//   seam latency                               seam row bytes (hidden x streams);
//   hand-off                                   fixed part unchanged, per-row part layers x hidden (state bytes).
// Flash Next gets the calibration itself, bit for bit. For another geometry the result is a prediction until that
// pair's own receipt: a measured "pipeline" object in STRIX_QWEN_PF_PIPE_COSTS replaces it.
struct PipelineCostChoice {
    pair::PipelineCost cost;
    const char* source = "calibrated";
};
inline PipelineCostChoice pipeline_cost_for(const PairGeometry& geometry, const LayerCosts* costs = nullptr) {
    PipelineCostChoice out{pipeline_cost, "calibrated"};
    if (costs && costs->pipeline) {
        out = {*costs->pipeline, "measured"};
    } else if (!(geometry == PairGeometry::flash_next())) {
        const auto reference = PairGeometry::flash_next();
        const double layers = static_cast<double>(geometry.layers) / static_cast<double>(reference.layers);
        const double seam = static_cast<double>(geometry.seam.row_bytes()) / static_cast<double>(reference.seam.row_bytes());
        const double hidden = static_cast<double>(geometry.seam.hidden) / static_cast<double>(reference.seam.hidden);
        out.cost.ms_per_row *= layers * hidden * hidden;
        out.cost.single_ms_per_row *= layers * hidden * hidden;
        out.cost.fixed_ms *= layers;
        out.cost.seam_ms *= seam;
        out.cost.handoff_ms_per_row *= layers * hidden;
        out.source = "geometry-scaled";
    }
    if (costs) out.cost.causal_ms_per_pair = costs->causal_ms_per_pair;
    return out;
}
// Candidate rows of a short first frame (the cursor's partial-block grid is 128 rows).
inline constexpr std::array<std::uint32_t, 5> pipeline_first_frame_candidates{512U, 1024U, 2048U, 4096U, 8192U};
inline constexpr std::uint32_t pipeline_frame_grid = 128U;
// STRIX_QWEN_PAIR_OWNER_TILE=native: the pipeline's seam frames keep the length model's rows, but each rank keeps the
// one-node tile owner and runs a frame as a partial block of it (the cursor's frame schedule), instead of compiling
// a frame-sized owner. Default off: the frame-sized owner is the incumbent physical identity.
inline constexpr char owner_tile_env[] = "STRIX_QWEN_PAIR_OWNER_TILE";
// STRIX_QWEN_PAIR_FIRST_FRAME=<rows> | auto: a shorter first seam frame (multiple of 128 rows, below the chunk).
// "auto" takes the cost model's choice, which needs a measured stage split (a cost file): with balanced stages a
// short first frame cannot shorten the wall (pair::frame_schedule_wall_ms). Default off (0).
inline constexpr char first_frame_env[] = "STRIX_QWEN_PAIR_FIRST_FRAME";
struct PairFrameRequest {
    bool owner_native = false;
    bool first_auto = false;
    std::uint32_t first_rows = 0;
    [[nodiscard]] bool any() const noexcept { return owner_native || first_auto || first_rows != 0U; }
};
inline PairFrameRequest parse_pair_frame_request(const char* owner, const char* first) {
    PairFrameRequest out;
    if (owner && *owner) {
        const std::string_view text(owner);
        if (text == "native") out.owner_native = true;
        else if (text != "frame") throw std::invalid_argument("STRIX_QWEN_PAIR_OWNER_TILE requires frame or native");
    }
    if (first && *first) {
        const std::string_view text(first);
        if (text == "auto") out.first_auto = true;
        else {
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out.first_rows);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
                out.first_rows % pipeline_frame_grid != 0U)
                throw std::invalid_argument("STRIX_QWEN_PAIR_FIRST_FRAME requires auto, 0 or a multiple of 128 rows");
        }
    }
    return out;
}
inline constexpr std::array<std::uint32_t, 5> pipeline_chunk_candidates{1024U, 2048U, 4096U, 8192U, 16384U};
// qwen.pair_chunk_policy: ON = length (pair::choose_pipeline picks route and chunk per prompt length),
// OFF = fixed (4,096-row chunks, pipeline from 28,672 rows without a cost file). Both arms are bitwise.
// ON from 8,192 context tokens (measured, exact, logits equal to one node): 8K 4 x 2,048 3,302-3,309 ms
// (2,476-2,481 tok/s) vs fixed 4,358-4,365 ms; 32K identical plan (2,932-2,968 both); 128K 16 x 8,192
// 41,668 ms (3,146 tok/s) vs 32 x 4,096 42,778 ms. Below 8,192 (4K: 4 x 1,024 predicted) not measured: fixed.
inline constexpr lever::Decl chunk_policy_lever{
    "qwen.pair_chunk_policy", "STRIX_QWEN_PAIR_CHUNK_POLICY", lever::Exactness::bitwise, false,
    {lever::Axis::context, 8192U, false, true}, {},
    "pair receipts 14/15-nov: 8K 2,476-2,481 vs 1,877-1,880 tok/s; 32K equal; 128K 3,146 vs 3,064"};
// qwen.pair_single_tiles: when the pair declines a prompt (single route), rank 0 keeps the one-node tile
// instead of the pipeline chunk (8K: 4,096-row tiles 1,752 tok/s vs one node's 8,192-row tiles 1,860).
inline constexpr lever::Decl single_tiles_lever{
    "qwen.pair_single_tiles", "STRIX_QWEN_PAIR_SINGLE_TILES", lever::Exactness::bitwise, true, {}, {},
    "pair receipts 14-nov: 8K single route 1,752 tok/s at 4,096-row tiles, one node 1,853-1,867"};
// qwen.pair_half_cut: without an explicit cut or a cost file, seam inside layer 23 (23.5: stage A also runs the
// QSA attention of layer 23) instead of after it. Stage B holds 7 of the 12 QSA layers at cut 23 and is the
// critical stage; the attention block it hands over (~0.3 s at 32K, ~1.65 s at 128K) is smaller than the stage
// gap below 64K and larger at 128K (gap ~1.3 s: stage A becomes critical). ON below 65,537 context tokens
// (largest measured win), off from there; "0" keeps 23 everywhere, "1" forces 23.5. Bitwise: placement only.
inline constexpr lever::Decl half_cut_lever{
    "qwen.pair_half_cut", "STRIX_QWEN_PAIR_HALF_CUT", lever::Exactness::bitwise, false,
    {lever::Axis::context, 65537U, true, false}, {},
    "pair receipts 17-nov (exact / FAST ms, 23 vs 23.5): 8K 3,320 / 3,051 vs 3,285 / 3,003; 32K 11,176 / 10,111 vs "
    "11,105 / 10,023 (5 / 4 pairs); 64K 21,604 / 19,634 vs 21,512 / 19,369; 128K 42,489 / 38,123 vs 42,714 / 38,404"};
inline constexpr char force_pipeline_env[] = "STRIX_QWEN_PAIR_FORCE_PIPELINE";
inline constexpr char native_tail_env[] = "STRIX_QWEN_PAIR_NATIVE_TAIL";
[[nodiscard]] inline bool native_tail_requested() {
    return envcfg::flag("STRIX_QWEN_PAIR_NATIVE_TAIL", false);
}
enum class PairExecution { handoff, prefill_only };
struct PairPolicy {
    lever::Choice chunk_policy;
    lever::Choice single_tiles;
    PairExecution execution = PairExecution::handoff;
    bool baseline = false;
    lever::Choice half_cut;
    bool force_pipeline = false;
    bool native_tail = false;
    PairFrameRequest frames{};
};
// Select once before read-only inspection and retain these choices for execution.
inline PairPolicy resolve_pair_policy(std::uint64_t prompt, PairExecution execution, bool baseline) {
    const lever::Inputs inputs{0U, prompt, 0U};
    const auto select = [&](lever::Decl row) {
        // Baseline disables automatic defaults; explicit per-lever switches retain precedence.
        if (baseline) { row.default_on = false; row.regime = {}; }
        return lever::select(row, inputs);
    };
    const bool force = envcfg::flag(force_pipeline_env, false);
    const bool native_tail = native_tail_requested();
    if (native_tail && (!force || execution != PairExecution::handoff))
        throw std::invalid_argument("STRIX_QWEN_PAIR_NATIVE_TAIL requires forced native-tile handoff");
    // Baseline keeps the incumbent frame-sized owner and uniform frames whatever the switches say.
    const auto frames = baseline ? PairFrameRequest{}
        : parse_pair_frame_request(envcfg::text("STRIX_QWEN_PAIR_OWNER_TILE"), envcfg::text("STRIX_QWEN_PAIR_FIRST_FRAME"));
    if (frames.any() && force)
        throw std::invalid_argument("forced native-tile pair prefill has a fixed frame schedule "
                                    "(unset STRIX_QWEN_PAIR_OWNER_TILE and STRIX_QWEN_PAIR_FIRST_FRAME)");
    return {select(chunk_policy_lever), select(single_tiles_lever), execution, baseline, select(half_cut_lever),
        force, native_tail, frames};
}
// The stage cut without a cost file: an explicit STRIX_QWEN_PF_PIPE_CUT wins, else the measured default 23, or
// 23.5 where qwen.pair_half_cut is on and layer 23 can carry a feed-forward seam.
inline pair::StageCut resolve_stage_cut(const char* value, const LegalCuts& legal, const LegalCuts& legal_half,
                                        bool half_cut, const PairGeometry& geometry = PairGeometry::flash_next()) {
    const auto cut = parse_stage_cut(value, legal, legal_half, geometry);
    // The half cut is a Flash Next measurement: another geometry keeps its whole scaled default (never an unmeasured half).
    if (value || !half_cut || cut.half || !default_cut_is_measured(geometry) || cut.layer != measured_default_cut ||
        !legal_half[cut.layer]) return cut;
    return pair::StageCut(cut.layer, true);
}
inline std::string inspect_pair_policy(std::string_view config, const PairPolicy& policy) {
    using serve::Json;
    const auto control = [&](lever::Choice choice) {
        return Json(Json::Object{
            {"requested", choice.origin == lever::Origin::explicit_switch ? (choice.on ? "1" : "0") : "auto"},
            {"effective", choice.on}, {"source", policy.baseline && choice.origin != lever::Origin::explicit_switch
                ? "baseline" : lever::origin_name(choice.origin)}});
    };
    auto out = serve::parse_json(config);
    out.as_object().emplace_back("qwen_pair", Json::Object{
        {std::string(chunk_policy_lever.env), control(policy.chunk_policy)},
        {std::string(single_tiles_lever.env), control(policy.single_tiles)},
        {std::string(half_cut_lever.env), control(policy.half_cut)},
        {force_pipeline_env, policy.force_pipeline},
        {native_tail_env, policy.native_tail},
        {"execution", policy.execution == PairExecution::handoff ? "handoff" : "prefill-only"},
        {"route", "pending-device-admission"}, {"tile_rows", nullptr}});
    // The frame-schedule switches are reported only when set, so the incumbent inspection is unchanged.
    if (policy.frames.any()) {
        auto& pair_object = out.as_object().back().second.as_object();
        pair_object.emplace_back(owner_tile_env, policy.frames.owner_native ? "native" : "frame");
        pair_object.emplace_back(first_frame_env, policy.frames.first_auto ? Json("auto")
            : Json(static_cast<std::int64_t>(policy.frames.first_rows)));
    }
    return out.dump();
}
struct PairRoute {
    ChunkChoice chunk;               // pipeline chunk rows (the pipe's tile)
    PromptRoute route;               // prefix > 0: the pipeline prefills that prefix
    std::uint32_t tile_rows = 0;     // known-prefix prefill tile this process runs
    std::uint64_t chunks = 0;        // actual pipeline chunks (not the model's candidate)
    const char* policy = "fixed";
    pair::PipelineChoice model{};    // length policy only: the predicted walls
    const char* cost_source = "none"; // length policy only: where its PipelineCost came from (pipeline_cost_for)
    // Frame schedule the cursor runs as partial blocks of the tile owner (0: every frame is one tile, the incumbent):
    // rows of a seam frame, and of the short first frame (0: none).
    std::uint32_t frame_rows = 0;
    std::uint32_t first_frame_rows = 0;
    pair::FirstFrameChoice first_frame{};  // predicted walls of the uniform and the chosen schedule
};
// Stage A's share of a frame from a measured cut prediction (per-row costs of both stages); 0.5 when unmeasured.
inline double stage_a_share(const CutPrediction& prediction) {
    const double total = prediction.a + prediction.b;
    return prediction.a > 0.0 && prediction.b > 0.0 && std::isfinite(total) ? prediction.a / total : 0.5;
}
// The one resolver of the pair route (CLI and any server front end call this, never a second branch).
// Transfer-bearing costs retain the old cost-model route. Layer-only costs still select the cut,
// but use the calibrated length route when enabled. An explicit chunk is its only candidate.
inline PairRoute resolve_pair_route(std::uint64_t prompt, std::uint32_t legacy, const char* chunk_value,
    const LayerCosts* costs, const CutPrediction& prediction, bool length_policy, bool single_tiles,
    PairExecution execution = PairExecution::handoff, bool force_pipeline = false, bool native_tail = false,
    const PairGeometry& geometry = PairGeometry::flash_next(), const PairFrameRequest& frames = {}) {
    PairRoute out;
    if (frames.any() && force_pipeline)
        throw std::invalid_argument("forced pair prefill has a fixed frame schedule");
    if (native_tail && !force_pipeline)
        throw std::invalid_argument("native pair tail requires forced native tiles");
    if (force_pipeline) {
        const auto prefix = native_tail ? pair::native_prefill_prefix(prompt, legacy) : prompt;
        const auto geometry_rows = native_tail && prefix == 0U ? legacy : prefix;
        if (execution != PairExecution::handoff || prompt == 0U || !valid_chunk(legacy, geometry_rows) ||
            (chunk_value && std::string_view(chunk_value) == "auto"))
            throw std::invalid_argument("forced pair prefill requires handoff and a fixed native tile");
        out.chunk = choose_chunk(chunk_value ? chunk_value : "legacy", legacy, geometry_rows, costs, prediction);
        if (out.chunk.rows != legacy)
            throw std::invalid_argument("forced pair prefill chunk must match the one-node tile");
        out.tile_rows = legacy;
        if (native_tail && prefix == 0U) {
            out.route = {0U, "single-native-short-prompt"};
            out.policy = "native-tiles-serial-suffix";
            return out;
        }
        out.chunks = pair::fixed_prefill_windows(prefix, legacy);
        const bool suffix = prefix != prompt;
        out.route = {prefix, suffix ? "pipeline-native-tiles-serial-suffix" : "pipeline-explicit-native-tiles"};
        out.policy = suffix ? "native-tiles-serial-suffix" : "explicit-native-tiles";
        return out;
    }
    out.chunk = choose_chunk(chunk_value, legacy, prompt, costs, prediction);
    auto frame_cost = pipeline_cost_for(geometry, costs);
    if (length_policy && !(costs && costs->has_transfer)) {
        const auto model = frame_cost.cost;
        out.cost_source = frame_cost.source;
        out.policy = model.causal_ms_per_pair > 0.0 ? "length-causal" : "length";
        const std::array<std::uint32_t, 1> explicit_rows{out.chunk.rows};
        const bool fixed_rows = chunk_value != nullptr;
        const auto candidates = fixed_rows ? std::span<const std::uint32_t>(explicit_rows)
                                           : std::span<const std::uint32_t>(pipeline_chunk_candidates);
        // Prefill-only runs the entire prompt (below), so its candidates must hold for the full prompt;
        // trimming to a legal prefix is only sound when the suffix is handed off.
        const bool full_prompt = execution == PairExecution::prefill_only;
        out.model = pair::choose_pipeline(prompt - prompt % 8U, model, candidates, [&](std::uint32_t rows) {
            if (full_prompt) return rows <= legacy && rows < prompt && valid_chunk(rows, prompt);
            const auto prefix = legal_prefix(prompt, rows);
            return rows <= legacy && rows < prefix && valid_chunk(rows, prefix);
        });
        if (out.model.mode == pair::Mode::pipeline) {
            if (!fixed_rows) out.chunk = {out.model.chunk, "length-model"};
            out.route = {legal_prefix(prompt, out.chunk.rows), "pipeline-length-model"};
        } else {
            out.route = {0U, "single-length-model"};
        }
    } else {
        out.route = choose_prompt_route(prompt, out.chunk.rows, costs, prediction);
    }
    // Prefill-only has no single-node fallback or suffix handoff; it always runs the entire prompt.
    // Execution still validates full-prompt tails before launching the pipe.
    if (execution == PairExecution::prefill_only) out.route = {prompt, "pipeline-prefill-only"};
    out.tile_rows = out.route.prefix == 0U && single_tiles ? legacy : out.chunk.rows;
    if (out.route.prefix && out.tile_rows)
        out.chunks = (out.route.prefix + out.tile_rows - 1U) / out.tile_rows;
    // Frame schedule (opt-in): seam frames as partial blocks of the tile owner, on the cursor's 128-row grid. The
    // owner is never larger than the one-node tile the resolver admitted (`legacy`).
    if (frames.any() && out.route.prefix != 0U) {
        constexpr auto grid = pipeline_frame_grid;
        const std::uint32_t chunk = out.chunk.rows;
        if (chunk % grid != 0U || out.route.prefix % grid != 0U)
            throw std::invalid_argument("pair frame schedule requires a chunk and a pipelined prefix on the 128-row grid");
        std::uint32_t first = frames.first_rows;
        if (first != 0U && (first >= chunk || first >= out.route.prefix))
            throw std::invalid_argument("STRIX_QWEN_PAIR_FIRST_FRAME must be shorter than the pipeline chunk");
        out.first_frame = pair::choose_first_frame(out.route.prefix, chunk, frame_cost.cost, stage_a_share(prediction),
            frames.first_auto ? std::span<const std::uint32_t>(pipeline_first_frame_candidates) : std::span<const std::uint32_t>{},
            [&](std::uint32_t rows) { return rows % grid == 0U; });
        if (frames.first_auto) first = out.first_frame.first;
        else if (first != 0U) {
            out.first_frame.first = first;
            out.first_frame.wall_ms = pair::frame_schedule_wall_ms(pair::frame_schedule(out.route.prefix, chunk, first),
                frame_cost.cost, stage_a_share(prediction));
        }
        const bool native = frames.owner_native && legacy > chunk && legacy % grid == 0U;
        if (native || first != 0U) {
            out.frame_rows = chunk;
            out.first_frame_rows = first;
            if (native) out.tile_rows = legacy;
            out.chunks = pair::frame_schedule(out.route.prefix, chunk, first).size();
            if (out.cost_source == std::string_view("none")) out.cost_source = frame_cost.source;
        }
    }
    return out;
}
// The MTP pair hand-off runs the route resolve_pair_route chose (no second threshold), cut back to the rows the MTP
// owner's tiled plan carries before its serial / window tail; a prefix of at most one tile runs on one node.
inline PromptRoute handoff_route(PromptRoute resolved, std::uint64_t tiled_end, std::uint32_t tile_rows) {
    resolved.prefix = std::min(resolved.prefix, tiled_end);
    if (resolved.prefix <= tile_rows) resolved.prefix = 0U;
    return resolved;
}
// Stage costs of the interleaved (v > 1) pair prefill, as data for the shared pair::balance_map_wall (Home: shared
// mechanism pair/stage_map.hpp; only these numbers are Qwen's). Calibrated on Qwen4 UD TURBO 8K, 2048-row windows,
// uniform v=3 map (k-pf2run t8 step lines: ~17.8 ms per layer step, ~11 ms hop for 20,496 B/row, ~22 ms head on the
// last window) and the one-node TURBO growth 8K -> 32K (2,355 -> 9,950 ms) carried by the attention layers
// ((layer + 1) % attention_interval == 0). The link term is the seam row at 4.58 GB/s plus 2 ms per frame. Scheduling
// only: the map changes no bit (v=2 and v=3 maps are bitwise equal to one node), and both ranks compute the same map.
// The scope those numbers were measured in: the seam row of the calibrated geometry (20,496 B), attention every
// fourth layer, 2048-row windows, the tiers the v=3 map was measured on (exact and turbo; k-pf2run), and a USB4 link.
// Outside it the default keeps the incumbent v = 1 cut (an explicit STRIX_PAIR_STAGE_MAP still selects any map); the
// reason is printed. Empty: inside the calibration scope.
inline std::string stage_cost_model_scope_refusal(const PairGeometry& geometry, std::uint32_t attention_interval,
                                                  std::string_view transport, std::uint32_t window_rows, std::string_view tier) {
    constexpr std::uint64_t calibrated_seam_row_bytes = 20496U;
    constexpr std::uint32_t calibrated_attention_interval = 4U;
    constexpr std::uint32_t calibrated_window_rows = 2048U;
    if (geometry.seam.row_bytes() != calibrated_seam_row_bytes)
        return "seam row " + std::to_string(geometry.seam.row_bytes()) + " B outside the calibrated geometry";
    if (attention_interval != calibrated_attention_interval) return "attention interval outside the calibrated geometry";
    if (window_rows != calibrated_window_rows)
        return "window of " + std::to_string(window_rows) + " rows outside the calibrated 2048-row windows";
    if (tier != "exact" && tier != "turbo") return "tier " + std::string(tier) + " outside the measured exact and turbo tiers";
    if (!transport.starts_with("usb4")) return "transport " + std::string(transport) + " outside the calibrated USB4 link";
    return {};
}
inline pair::StageCostModel stage_cost_model(const PairGeometry& geometry, std::uint32_t attention_interval) {
    constexpr double layer_ms_per_row = 0.0087;      // 17.8 ms / 2048 rows per layer step
    constexpr double attention_ms_per_pair = 1.66e-7;
    constexpr double link_bytes_per_ms = 4.58e6;     // 4.58 GB/s
    pair::StageCostModel model;
    model.layers.resize(geometry.layers);
    for (std::uint32_t layer = 0; layer < geometry.layers; ++layer) {
        model.layers[layer].ms_per_row = layer_ms_per_row;
        if (attention_interval != 0U && (layer + 1U) % attention_interval == 0U) model.layers[layer].ms_per_pair = attention_ms_per_pair;
    }
    model.tail_ms = 22.0;
    model.step_fixed_ms = 2.0;
    model.hop_latency_ms = 2.0;
    model.hop_ms_per_row = static_cast<double>(geometry.seam.row_bytes()) / link_bytes_per_ms;
    return model;
}
// Stage costs of the interleaved pair prefill from a measured cost bucket (STRIX_QWEN_PF_PIPE_COSTS, written by
// tools/qualification/qwen_pair_costs.py from this pair's own profile): per-layer ms per row, the attention sub-block
// where the bucket carries it (then half-layer cuts are priced from it; see stage_map_half_cuts), the terminal head
// over one window, and the measured frame hop when the bucket has transfer data (else the hop of the compiled model).
// The bucket rows already average the attention work of its context, so no causal-pair term is added.
inline pair::StageCostModel stage_cost_model(const LayerCosts& costs, const PairGeometry& geometry,
                                             std::uint32_t attention_interval, std::uint32_t window_rows) {
    if (costs.layers.size() != geometry.layers)
        throw std::invalid_argument("pair stage costs: the cost bucket and the model differ in layers");
    const auto compiled = stage_cost_model(geometry, attention_interval);
    const auto first = costs.has_attention ? std::span<const double>(costs.attention) : std::span<const double>{};
    auto model = pair::stage_cost_from_layers(costs.layers, first, {}, costs.lm_head * static_cast<double>(window_rows),
        costs.has_transfer ? costs.fixed_ms : compiled.hop_latency_ms,
        costs.has_transfer ? costs.transfer_ms_per_row : compiled.hop_ms_per_row);
    // The step's seam copies are inside the measured transfer; without transfer data keep the compiled step cost.
    model.step_fixed_ms = costs.has_transfer ? 0.0 : compiled.step_fixed_ms;
    return model;
}
// Half-layer cuts enter the interleaved map only with a measured attention sub-block (an unmeasured split would price a
// half cut as half of its layer), only inside layers whose feed-forward mix can carry the seam, and only once the shared
// stage executor runs half cuts (pair::stage_maps_run_half_cuts; today it refuses them, so this offers none).
inline std::function<bool(std::uint32_t)> stage_map_half_cuts(const LayerCosts* costs, const LegalCuts& legal_half) {
    if constexpr (pair::stage_maps_run_half_cuts) {
        if (costs && costs->has_attention)
            return [legal_half](std::uint32_t layer) { return layer < legal_half.size() && legal_half[layer]; };
    }
    return {};
}
} // namespace strix::qwen_pp
