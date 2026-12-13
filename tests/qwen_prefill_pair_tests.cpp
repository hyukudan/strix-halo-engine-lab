#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/qwen_prefill_pair.hpp"
#include "strix/qwen_prefill_balance.hpp"
#include "strix/qwen_prefill_stages.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "xport/crc32c_fold.hpp"
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <optional>

namespace {
struct Wire {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> messages;
    bool closed = false;
    void send(std::span<const std::byte> bytes) {
        std::lock_guard lock(mutex);
        messages.emplace_back(bytes.begin(), bytes.end()); cv.notify_all();
    }
    void receive(std::span<std::byte> bytes) {
        std::unique_lock lock(mutex);
        if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return closed || !messages.empty(); }))
            throw std::runtime_error("fake transport timed out");
        if (messages.empty()) throw std::runtime_error("fake transport closed");
        auto message = std::move(messages.front()); messages.pop_front();
        if (message.size() != bytes.size()) throw std::runtime_error("fake transport byte count mismatch");
        std::copy(message.begin(), message.end(), bytes.begin());
    }
    void stop() { std::lock_guard lock(mutex); closed = true; cv.notify_all(); }
};
void require(bool value) { if (!value) throw std::runtime_error("pair prefill schedule assertion failed"); }

void route_mode_checks() {
    using namespace strix::qwen_pp;
    for (const char* chunk : {static_cast<const char*>(nullptr), "4096"}) {
        for (const bool single_tiles : {false, true}) {
            const auto handoff = resolve_pair_route(8192, 8192, chunk, nullptr, {}, false,
                single_tiles, PairExecution::handoff);
            require(handoff.route.prefix == 0U && handoff.chunks == 0U);
            require(handoff.tile_rows == (single_tiles ? 8192U : 4096U));
            const auto forced = resolve_pair_route(8192, 8192, chunk, nullptr, {}, false,
                single_tiles, PairExecution::prefill_only);
            require(forced.route.prefix == 8192U && forced.tile_rows == 4096U);
            require(forced.chunk.rows == 4096U && forced.chunks == 2U);
            require(std::string_view(forced.route.reason) == "pipeline-prefill-only");
        }
    }
    // A length-model decline must also preserve an explicit chunk in forced mode.
    const auto forced = resolve_pair_route(2048, 2048, "1024", nullptr, {}, true, true,
        PairExecution::prefill_only);
    require(forced.model.mode == strix::pair::Mode::single && forced.route.prefix == 2048U);
    require(forced.tile_rows == 1024U && forced.chunks == 2U);
    const auto short_fixed = resolve_pair_route(6144, 8192, nullptr, nullptr, {}, false, true,
        PairExecution::prefill_only);
    require(short_fixed.route.prefix == 6144U && short_fixed.chunk.rows == 4096U && short_fixed.chunks == 2U);
    // Prefill-only runs the whole prompt: a length-model chunk must leave a full-prompt tail the pipe accepts
    // (10,248 tokens: 2,048 rows would leave an 8-row tail; 4,096 leaves 2,056).
    const auto tail = resolve_pair_route(10248, 8192, nullptr, nullptr, {}, true, true,
        PairExecution::prefill_only);
    require(tail.route.prefix == 10248U && valid_chunk(tail.chunk.rows, 10248U));
    for (std::uint64_t prompt = 8192U; prompt <= 40960U; prompt += 8U) {
        const auto r = resolve_pair_route(prompt, 8192, nullptr, nullptr, {}, true, true,
            PairExecution::prefill_only);
        require(r.route.prefix == prompt);
        if (std::string_view(r.chunk.reason) == "length-model") require(valid_chunk(r.chunk.rows, prompt));
    }
}

struct ScopedPairEnv {
    const char* name;
    std::optional<std::string> saved;
    explicit ScopedPairEnv(const char* key) : name(key) {
        if (const char* value = strix::envcfg::text(name)) saved = value;
    }
    static void set(const char* key, const char* value) {
#if defined(_WIN32)
        require(_putenv_s(key, value ? value : "") == 0);
#else
        require((value ? ::setenv(key, value, 1) : ::unsetenv(key)) == 0);
#endif
    }
    ~ScopedPairEnv() {
#if defined(_WIN32)
        (void)_putenv_s(name, saved ? saved->c_str() : "");
#else
        if (saved) (void)::setenv(name, saved->c_str(), 1);
        else (void)::unsetenv(name);
#endif
    }
};

void policy_inspection_checks() {
    using namespace strix::qwen_pp;
    ScopedPairEnv chunk_env("STRIX_QWEN_PAIR_CHUNK_POLICY"), tiles_env("STRIX_QWEN_PAIR_SINGLE_TILES");
    for (const char* chunk : {static_cast<const char*>(nullptr), "0"}) {
        for (const char* tiles : {static_cast<const char*>(nullptr), "0"}) {
            ScopedPairEnv::set(chunk_env.name, chunk);
            ScopedPairEnv::set(tiles_env.name, tiles);
            const auto policy = resolve_pair_policy(8192, PairExecution::handoff, false);
            const auto config = strix::serve::parse_json(inspect_pair_policy("{\"kept\":true}", policy));
            require(config.find("kept") && config.find("kept")->as_bool());
            const auto* pair = config.find("qwen_pair");
            require(pair && pair->find("route")->as_string() == "pending-device-admission");
            require(pair->find("tile_rows")->is_null() && pair->find("execution")->as_string() == "handoff");
            for (const auto& item : {std::pair{chunk_env.name, chunk}, std::pair{tiles_env.name, tiles}}) {
                const auto* control = pair->find(item.first);
                require(control && control->find("requested")->as_string() == (item.second ? "0" : "auto"));
                require(control->find("effective")->as_bool() == (item.second == nullptr));
                const auto registry = strix::envcfg::registered();
                const auto entry = std::find_if(registry.begin(), registry.end(),
                    [&](const auto& e) { return e.name == item.first; });
                require(entry != registry.end() && entry->set == (item.second != nullptr));
                require(entry->value == (item.second ? "0" : "1"));
            }
            // Execution consumes the saved choices even if the environment subsequently changes.
            ScopedPairEnv::set(chunk_env.name, "1");
            ScopedPairEnv::set(tiles_env.name, "1");
            const auto route = resolve_pair_route(8192, 8192, nullptr, nullptr, {},
                policy.chunk_policy.on, policy.single_tiles.on, policy.execution);
            require(route.route.prefix == (chunk ? 0U : 8192U));
            require(route.tile_rows == (!chunk ? 2048U : (tiles ? 4096U : 8192U)));
        }
    }
    for (const char* name : {chunk_env.name, tiles_env.name}) {
        ScopedPairEnv::set(chunk_env.name, nullptr);
        ScopedPairEnv::set(tiles_env.name, nullptr);
        ScopedPairEnv::set(name, "invalid");
        bool rejected = false;
        try { (void)resolve_pair_policy(8192, PairExecution::prefill_only, false); }
        catch (const std::invalid_argument& error) { rejected = std::string_view(error.what()).find(name) != std::string_view::npos; }
        require(rejected);
    }
}
struct MockStaging final : strix::qwen_pp::PipeStaging {
    std::vector<std::byte> storage;
    std::mutex& mutex;
    std::condition_variable& cv;
    std::uint64_t& received;
    MockStaging(std::mutex& lock, std::condition_variable& condition, std::uint64_t& count)
        : mutex(lock), cv(condition), received(count) {}
    std::span<std::byte> resize(std::size_t bytes) override { storage.resize(bytes); return storage; }
    void copy(bool, std::size_t, void*, std::size_t) override {}
    void seal(std::size_t) override {}
    void await_piece(std::size_t) override {}
    void received_piece(std::size_t, std::size_t) override {}
    void finish_receive() override { std::lock_guard lock(mutex); ++received; cv.notify_all(); }
};
void balance_checks() {
    using namespace strix::qwen_pp;
    LegalCuts legal{}; legal.fill(true);
    require(parse_cut(nullptr, legal) == measured_default_cut && measured_default_cut == 23U);
    require(parse_cut("24", legal) == 24U);
    {
        LegalCuts no_default = legal; no_default[measured_default_cut] = false;
        require(parse_cut(nullptr, no_default) == 24U);
    }
    for (const char* bad : {"0", "48", "-1", "24x", "", " 24"}) {
        bool rejected = false;
        try { (void)parse_cut(bad, legal); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    legal[25] = false;
    bool rejected = false;
    try { (void)parse_cut("25", legal); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
    LayerCosts costs; std::fill(costs.layers.begin(), costs.layers.end(), 1); costs.lm_head = 8;
    require(choose_cut(costs, legal).cut == 28U);
    legal[28] = false; require(choose_cut(costs, legal).cut == 27U);
    auto prediction = predict_cut(costs, 24);
    require(prediction.a == 24 && prediction.b == 32);
    std::string layers = "{";
    for (unsigned layer = 0; layer < 48U; ++layer) {
        if (layer != 0U) layers += ',';
        layers += '"' + std::to_string(layer) + "\":1";
    }
    layers += '}';
    const auto bucket = [&](unsigned context, unsigned head) {
        return "{\"context\":" + std::to_string(context) + ",\"layers\":" + layers + ",\"lm_head\":" + std::to_string(head) + '}';
    };
    const auto json = "{\"buckets\":[" + bucket(131072, 8) + ',' + bucket(32768, 0) + "]}";
    require(parse_costs(json, 32000).context == 32768U);
    require(parse_costs(json, 32769).lm_head == 8);
    require(parse_costs(json, 262144).context == 131072U);
    require(choose_cut(parse_costs(json, 32769), legal).cut == 27U);
    for (const std::string& bad : {std::string("{\"buckets\":[]}"),
        "{\"buckets\":[" + bucket(1, 0) + ',' + bucket(1, 0) + "]}",
        std::string("{\"buckets\":[{\"context\":1,\"layers\":{},\"lm_head\":0}]}")}) {
        rejected = false;
        try { (void)parse_costs(bad, 1); } catch (const std::exception&) { rejected = true; }
        require(rejected);
    }
    legal.fill(false); rejected = false;
    try { (void)choose_cut(costs, legal); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
void half_cut_checks() {
    using namespace strix::qwen_pp;
    using strix::pair::StageCut;
    require(StageCut::parse("23") == StageCut(23U) && StageCut::parse("22.5") == StageCut(22U, true));
    require(StageCut(22U, true).text() == "22.5" && StageCut(23U).text() == "23");
    require(StageCut(23U).wire() == 23U && StageCut(22U, true).wire() == ((1ULL << 32U) | 22U));
    require(StageCut(22U, true).state_begin() == 23U && StageCut(23U).state_begin() == 23U);
    require(StageCut(22U).units() < StageCut(22U, true).units() && StageCut(22U, true).units() < StageCut(23U).units());
    for (const char* bad : {"", "x", "22.", "22.50", "22.5x", ".5", "22,5"}) {
        bool rejected = false;
        try { (void)StageCut::parse(bad); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    LegalCuts legal{}; legal.fill(true);
    LegalCuts legal_half{}; legal_half[22] = true;
    require(parse_stage_cut(nullptr, legal, legal_half) == StageCut(measured_default_cut));
    require(parse_stage_cut("24", legal, legal_half) == StageCut(24U));
    require(parse_stage_cut("22.5", legal, legal_half) == StageCut(22U, true));
    // qwen.pair_half_cut: the unset default becomes 23.5 only when on and layer 23 can carry the seam; an explicit
    // cut always wins; a fallback default (23 illegal -> 24) never turns into an unmeasured half cut.
    {
        LegalCuts half23 = legal_half; half23[23] = true;
        require(resolve_stage_cut(nullptr, legal, half23, true) == StageCut(23U, true));
        require(resolve_stage_cut(nullptr, legal, half23, false) == StageCut(23U));
        require(resolve_stage_cut(nullptr, legal, legal_half, true) == StageCut(23U));
        require(resolve_stage_cut("23", legal, half23, true) == StageCut(23U));
        require(resolve_stage_cut("22.5", legal, half23, false) == StageCut(22U, true));
        LegalCuts no23 = legal; no23[23] = false; half23[24] = true;
        require(resolve_stage_cut(nullptr, no23, half23, true) == StageCut(24U));
        namespace lv = strix::lever;
        for (const std::uint64_t ctx : {8192ULL, 32768ULL, 65536ULL})
            require(lv::select(half_cut_lever, {0U, ctx, 0U}, nullptr).on);
        require(!lv::select(half_cut_lever, {0U, 65537U, 0U}, nullptr).on && !lv::select(half_cut_lever, {0U, 131072U, 0U}, nullptr).on);
        require(!lv::select(half_cut_lever, {0U, 0U, 0U}, nullptr).on);
        require(!lv::select(half_cut_lever, {0U, 32768U, 0U}, "0").on && lv::select(half_cut_lever, {0U, 131072U, 0U}, "1").on);
    }
    for (const char* bad : {"21.5", "0.5", "48.5", "22.25", "22.5 "}) {
        bool rejected = false;
        try { (void)parse_stage_cut(bad, legal, legal_half); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    // Step topology: whole cuts need the attention mix first; half cuts need the feed-forward mix before its inject.
    struct Step { std::optional<std::uint32_t> layer; int op; };
    const std::vector<Step> steps{{1U, 0}, {1U, 1}, {1U, 2}, {1U, 3}, {2U, 1}, {2U, 0}, {2U, 3}, {2U, 2}, {std::nullopt, 2}};
    const auto whole = legal_cuts(steps, 0, 1, true), half = legal_cuts(steps, 2, 3, false);
    require(whole[1] && !whole[2] && half[1] && !half[2] && !half[3]);
    // Costs: 48 equal layers of 2 units whose attention sub-block is 1 unit, tail 1: whole cuts give 48/49 at best,
    // the half cut 24.5 gives 49/48; with a cheaper attention (0.5) the half cut balances to 48.5/48.5.
    LayerCosts costs; std::fill(costs.layers.begin(), costs.layers.end(), 2.0); costs.lm_head = 1.0;
    legal_half.fill(true);
    require(!choose_cut(costs, legal, legal_half).half);            // no attention costs: whole cuts only
    require(choose_cut(costs, legal).cut == 24U);
    std::fill(costs.attention.begin(), costs.attention.end(), 0.5); costs.has_attention = true;
    const auto chosen = choose_cut(costs, legal, legal_half);
    require(chosen.cut == 24U && chosen.half && chosen.a == 48.5 && chosen.b == 48.5);
    require(chosen.stage() == StageCut(24U, true));
    const auto explicit_half = predict_cut(costs, StageCut(22U, true));
    require(explicit_half.half && explicit_half.a == 44.5 && explicit_half.b == 52.5);
    costs.has_attention = false;                                     // explicit half cut without attention costs
    require(predict_cut(costs, StageCut(22U, true)).a == 45.0);
    std::string json = "{\"buckets\":[{\"context\":32768,\"lm_head\":1,\"layers\":{";
    for (int layer = 0; layer < 48; ++layer) json += (layer ? ",\"" : "\"") + std::to_string(layer) + "\":2";
    json += "},\"attention\":{";
    for (int layer = 0; layer < 48; ++layer) json += (layer ? ",\"" : "\"") + std::to_string(layer) + "\":0.5";
    const auto parsed = parse_costs(json + "}}]}", 32768);
    require(parsed.has_attention && parsed.attention[47] == 0.5 && choose_cut(parsed, legal, legal_half).half);
    require(parsed.causal_ms_per_pair == 0.0);
    const auto causal = parse_costs(json + "},\"causal_ms_per_pair\":0.0001}]}", 32768);
    require(causal.causal_ms_per_pair == 0.0001);
    bool rejected = false;
    try { (void)parse_costs(json + ",\"48\":1}}]}", 32768); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
// The pair route resolver (length policy, single-route tiles) at the lengths the receipts cover.
void route_checks() {
    using namespace strix::qwen_pp;
    const CutPrediction prediction{};
    const auto length = [&](std::uint64_t prompt, std::uint32_t legacy, const char* chunk = nullptr) {
        return resolve_pair_route(prompt, legacy, chunk, nullptr, prediction, true, true);
    };
    // 2K: one 1,024-row split loses to one node (1,162 vs 1,098 ms): single, one-node tile.
    auto r = length(2048, 2048);
    require(r.route.prefix == 0U && r.tile_rows == 2048U && std::string_view(r.policy) == "length");
    require(r.model.chunk == 1024U && r.model.pipeline_ms > r.model.single_ms);
    r = length(4096, 4096);   // 4 x 1,024 (1,896 ms) beats one node (2,196 ms)
    require(r.route.prefix == 4096U && r.chunk.rows == 1024U && r.tile_rows == 1024U);
    r = length(8192, 8192);   // 4 x 2,048: 3,309 ms (measured 3,250 + 51 hand-off)
    require(r.route.prefix == 8192U && r.chunk.rows == 2048U && r.model.chunks == 4U);
    require(r.model.pipeline_ms > 3300.0 && r.model.pipeline_ms < 3320.0 && std::string_view(r.chunk.reason) == "length-model");
    r = length(32768, 16384); // 8 x 4,096 stays (10,846 + 154 ms)
    require(r.route.prefix == 32768U && r.chunk.rows == 4096U && r.model.chunks == 8U);
    r = length(131072, 16384); // 16 x 8,192 edges 32 x 4,096 (39,545 vs 39,768 ms before seam and hand-off)
    require(r.route.prefix == 131072U && r.chunk.rows == 8192U);
    r = length(32771, 16384);  // odd tail: the prefix is the legal multiple of 8
    require(r.route.prefix == 32768U && r.chunk.rows == 4096U);
    r = length(32768, 16384, "2048"); // an explicit chunk is the only candidate the model routes
    require(r.route.prefix == 32768U && r.chunk.rows == 2048U && std::string_view(r.chunk.reason) == "explicit");
    r = length(8192, 2048);   // the admitted tile caps the candidates
    require(r.chunk.rows <= 2048U);
    // Fixed policy keeps today's route; a declined prompt keeps the one-node tile unless switched off.
    r = resolve_pair_route(8192, 8192, nullptr, nullptr, prediction, false, true);
    require(r.route.prefix == 0U && r.chunk.rows == 4096U && r.tile_rows == 8192U && std::string_view(r.policy) == "fixed");
    r = resolve_pair_route(8192, 8192, nullptr, nullptr, prediction, false, false);
    require(r.route.prefix == 0U && r.tile_rows == 4096U);
    // The MTP hand-off runs the resolver's route, cut back to the rows its tiled plan carries. At 8K the length
    // policy pipelines (4 x 2,048) where the old fixed rule the hand-off used to apply declined (< 28,672 rows).
    r = length(8192, 8192);
    const auto handed = handoff_route(r.route, 8192U, r.tile_rows);
    require(handed.prefix == 8192U && std::string_view(handed.reason) == "pipeline-length-model");
    require(choose_prompt_route(8192, r.tile_rows, nullptr, prediction).prefix == 0U);
    require(handoff_route(r.route, 6144U, r.tile_rows).prefix == 6144U);  // serial / window tail stays with rank 0
    require(handoff_route(r.route, 2048U, r.tile_rows).prefix == 0U);     // one tile or less: one node
    r = length(16384, 16384);
    require(r.route.prefix != 0U && handoff_route(r.route, 16384U, r.tile_rows).prefix == r.route.prefix);
    r = resolve_pair_route(8192, 8192, nullptr, nullptr, prediction, false, true);  // fixed policy: single stays single
    require(handoff_route(r.route, 8192U, r.tile_rows).prefix == 0U);
    r = length(32768, 16384);  // from 28,672 rows both rules agree
    require(handoff_route(r.route, 32768U, r.tile_rows).prefix ==
            choose_prompt_route(32768, r.tile_rows, nullptr, prediction).prefix);
    r = resolve_pair_route(32768, 16384, nullptr, nullptr, prediction, false, true);
    require(r.route.prefix == 32768U && r.chunk.rows == 4096U && r.tile_rows == 4096U);
    // A transfer-bearing cost file keeps the cost-model route under either policy.
    LayerCosts costs; std::fill(costs.layers.begin(), costs.layers.end(), 0.001); costs.has_transfer = true;
    costs.transfer_ms_per_row = 0.01; costs.fixed_ms = 20;
    const auto cut = predict_cut(costs, 24);
    const auto with_costs = resolve_pair_route(32768, 16384, nullptr, &costs, cut, true, true);
    require(std::string_view(with_costs.policy) == "fixed" &&
        std::string_view(with_costs.route.reason) == choose_prompt_route(32768, 4096, &costs, cut).reason);
    costs.has_transfer = false;
    const auto layer_only = resolve_pair_route(8192, 8192, nullptr, &costs, cut, true, true);
    require(std::string_view(layer_only.policy) == "length" && layer_only.route.prefix == 8192U);
    costs.causal_ms_per_pair = 0.0001;
    const auto base_long = length(43008, 16384);
    const auto causal_long = resolve_pair_route(43008, 16384, nullptr, &costs, cut, true, true);
    require(std::string_view(causal_long.policy) == "length-causal" && causal_long.chunk.rows < base_long.chunk.rows);
    require(causal_long.route.prefix == 43008U && causal_long.model.pipeline_ms > base_long.model.pipeline_ms);
    const auto causal_fixed = resolve_pair_route(43008, 16384, "4096", &costs, cut, true, true);
    require(causal_fixed.chunk.rows == 4096U && std::string_view(causal_fixed.chunk.reason) == "explicit");
    const auto causal_off = resolve_pair_route(43008, 16384, nullptr, &costs, cut, false, true);
    require(std::string_view(causal_off.policy) == "fixed");
    // Defaults: the length policy from 8,192 context tokens, single-route tiles always; "0"/"1" override.
    namespace lv = strix::lever;
    require(!lv::select(chunk_policy_lever, {0U, 4096U, 0U}, nullptr).on);
    require(lv::select(chunk_policy_lever, {0U, 8192U, 0U}, nullptr).on);
    require(lv::select(chunk_policy_lever, {0U, 131072U, 0U}, nullptr).on);
    require(!lv::select(chunk_policy_lever, {0U, 32768U, 0U}, "0").on && lv::select(chunk_policy_lever, {0U, 4096U, 0U}, "1").on);
    require(lv::select(single_tiles_lever, {0U, 8192U, 0U}, nullptr).on && !lv::select(single_tiles_lever, {}, "0").on);
    // Shared rule: no legal chunk, or a chunk that covers the prompt, is never a pipeline.
    const std::array<std::uint32_t, 1> whole{8192U};
    require(strix::pair::choose_pipeline(8192, pipeline_cost, whole, [](std::uint32_t) { return true; }).mode ==
        strix::pair::Mode::single);
    require(strix::pair::choose_pipeline(8192, pipeline_cost, pipeline_chunk_candidates, [](std::uint32_t) { return false; })
        .chunk == 0U);
}
// The length model's costs belong to the geometry they were measured on: Flash Next keeps the calibration bit for
// bit, another model gets it scaled from the two contracts, and a measured "pipeline" object replaces both.
void pipeline_cost_checks() {
    using namespace strix::qwen_pp;
    namespace pr = strix::pair;
    const CutPrediction balanced{};
    const auto flash = PairGeometry::flash_next();
    const auto q4 = PairGeometry::of(40U, 2048U, 4U);
    const auto same = pipeline_cost_for(flash);
    require(std::string_view(same.source) == "calibrated" && same.cost.fixed_ms == pipeline_cost.fixed_ms &&
        same.cost.ms_per_row == pipeline_cost.ms_per_row && same.cost.seam_ms == pipeline_cost.seam_ms &&
        same.cost.handoff_fixed_ms == pipeline_cost.handoff_fixed_ms &&
        same.cost.handoff_ms_per_row == pipeline_cost.handoff_ms_per_row &&
        same.cost.single_ms_per_row == pipeline_cost.single_ms_per_row && same.cost.causal_ms_per_pair == 0.0);
    // Qwen4: 40 / 48 layers, (2048 / 2560)^2 of the row work.
    const auto scaled = pipeline_cost_for(q4);
    const double work = 40.0 / 48.0 * 0.8 * 0.8;
    const auto near = [](double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); };
    require(std::string_view(scaled.source) == "geometry-scaled" && near(scaled.cost.ms_per_row, 0.5474 * work) &&
        near(scaled.cost.single_ms_per_row, 0.536 * work) && near(scaled.cost.fixed_ms, 140.0) &&
        near(scaled.cost.seam_ms, 35.0 * static_cast<double>(q4.seam.row_bytes()) / static_cast<double>(flash.seam.row_bytes())) &&
        scaled.cost.handoff_fixed_ms == 28.0 && near(scaled.cost.handoff_ms_per_row, 0.0028 * 40.0 / 48.0 * 0.8));
    require(scaled.cost.ms_per_row > 0.29 && scaled.cost.ms_per_row < 0.295);
    // The default arguments are Flash Next: every existing caller keeps its route and its predicted walls.
    for (const auto prompt : {2048U, 4096U, 8192U, 16384U, 32768U, 43008U, 131072U}) {
        const auto old = resolve_pair_route(prompt, 16384U, nullptr, nullptr, balanced, true, true);
        const auto now = resolve_pair_route(prompt, 16384U, nullptr, nullptr, balanced, true, true,
            PairExecution::handoff, false, false, flash, {});
        require(old.route.prefix == now.route.prefix && old.chunk.rows == now.chunk.rows && old.tile_rows == now.tile_rows &&
            old.chunks == now.chunks && old.model.pipeline_ms == now.model.pipeline_ms &&
            old.model.single_ms == now.model.single_ms && now.frame_rows == 0U && now.first_frame_rows == 0U &&
            std::string_view(now.cost_source) == "calibrated");
        require(now.model.chunk == 0U || now.model.pipeline_ms == pr::pipeline_wall_ms(prompt, now.model.chunk, pipeline_cost));
    }
    // Qwen4 at 32K: the same 8 x 4,096 plan, priced at its own work (about 6.1 s; the Flash Next row cost said 11.0 s).
    const auto q32 = resolve_pair_route(32768U, 16384U, nullptr, nullptr, balanced, true, true,
        PairExecution::handoff, false, false, q4);
    const auto f32 = resolve_pair_route(32768U, 16384U, nullptr, nullptr, balanced, true, true);
    require(std::string_view(q32.cost_source) == "geometry-scaled" && q32.route.prefix == 32768U &&
        q32.chunk.rows == 4096U && q32.chunks == 8U && q32.tile_rows == 4096U);
    require(f32.model.pipeline_ms > 10900.0 && f32.model.pipeline_ms < 11100.0);
    require(q32.model.pipeline_ms > 6000.0 && q32.model.pipeline_ms < 6250.0 && q32.model.single_ms > q32.model.pipeline_ms);
    require(near(q32.model.pipeline_ms, pr::pipeline_wall_ms(32768U, 4096U, scaled.cost)));
    // The fixed chunk cost scales with layers only, so the crossover moves: every decision of the scaled model is
    // the cheapest candidate under its own costs and never a pipeline it predicts slower than one node.
    for (const auto prompt : {2048U, 4096U, 8192U, 16384U, 32768U, 65536U, 131072U}) {
        const auto r = resolve_pair_route(prompt, 16384U, nullptr, nullptr, balanced, true, true,
            PairExecution::handoff, false, false, q4);
        require((r.route.prefix != 0U) == (r.model.mode == pr::Mode::pipeline));
        require(r.route.prefix == 0U || r.model.pipeline_ms < r.model.single_ms);
        for (const auto chunk : pipeline_chunk_candidates)
            require(r.model.chunk == 0U || chunk >= prompt || chunk > 16384U ||
                r.model.pipeline_ms <= pr::pipeline_wall_ms(prompt, chunk, scaled.cost));
    }
    // A measured "pipeline" object is the pair's own receipt: it replaces the calibration for any geometry.
    std::string json = "{\"buckets\":[{\"context\":32768,\"lm_head\":1,\"layers\":{";
    for (int layer = 0; layer < 48; ++layer) json += (layer ? ",\"" : "\"") + std::to_string(layer) + "\":2";
    const std::string measured_text = "\"pipeline\":{\"fixed_ms\":120,\"ms_per_row\":0.3,\"seam_ms\":30,"
        "\"handoff_fixed_ms\":25,\"handoff_ms_per_row\":0.002,\"single_ms_per_row\":0.29}";
    const auto parsed = parse_costs(json + "}," + measured_text + "}]}", 32768);
    require(parsed.pipeline && parsed.pipeline->fixed_ms == 120.0 && parsed.pipeline->ms_per_row == 0.3 &&
        parsed.pipeline->single_ms_per_row == 0.29 && !parse_costs(json + "}}]}", 32768).pipeline);
    for (const auto& geometry : {flash, q4}) {
        const auto measured = pipeline_cost_for(geometry, &parsed);
        require(std::string_view(measured.source) == "measured" && measured.cost.ms_per_row == 0.3 &&
            measured.cost.fixed_ms == 120.0 && measured.cost.handoff_ms_per_row == 0.002);
    }
    const auto measured_route = resolve_pair_route(32768U, 16384U, nullptr, &parsed, balanced, true, true);
    require(std::string_view(measured_route.cost_source) == "measured" &&
        near(measured_route.model.pipeline_ms, pr::pipeline_wall_ms(32768U, measured_route.model.chunk, *parsed.pipeline)));
    const auto rejects = [&](const std::string& object) {
        try { (void)parse_costs(json + "}," + object + "}]}", 32768); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(rejects("\"pipeline\":{\"fixed_ms\":120,\"ms_per_row\":0.3}"));                       // all six fields
    require(rejects("\"pipeline\":{\"fixed_ms\":120,\"ms_per_row\":0,\"seam_ms\":30,\"handoff_fixed_ms\":25,"
                    "\"handoff_ms_per_row\":0.002,\"single_ms_per_row\":0.29}"));                 // positive row cost
    require(rejects("\"pipeline\":3"));
}
// Frame schedule switches (STRIX_QWEN_PAIR_OWNER_TILE, STRIX_QWEN_PAIR_FIRST_FRAME): off keeps the incumbent route.
void frame_schedule_checks() {
    using namespace strix::qwen_pp;
    namespace pr = strix::pair;
    const auto q4 = PairGeometry::of(40U, 2048U, 4U);
    const CutPrediction balanced{};
    const auto route = [&](const PairFrameRequest& frames, const CutPrediction& cut = {}, const char* chunk = nullptr,
                           std::uint64_t prompt = 32768U) {
        return resolve_pair_route(prompt, 16384U, chunk, nullptr, cut, true, true, PairExecution::handoff, false, false,
            q4, frames);
    };
    const auto rejects = [](auto&& call) {
        try { call(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    // Parsing: unset is the incumbent; "frame" names it; rows sit on the cursor's 128-row grid.
    require(!parse_pair_frame_request(nullptr, nullptr).any() && !parse_pair_frame_request("", "").any() &&
        !parse_pair_frame_request("frame", "0").any());
    require(parse_pair_frame_request("native", nullptr).owner_native && parse_pair_frame_request(nullptr, "auto").first_auto &&
        parse_pair_frame_request(nullptr, "1024").first_rows == 1024U);
    require(rejects([] { (void)parse_pair_frame_request("big", nullptr); }) &&
        rejects([] { (void)parse_pair_frame_request(nullptr, "1000"); }) &&
        rejects([] { (void)parse_pair_frame_request(nullptr, "12x"); }));
    const auto incumbent = route({});
    require(incumbent.frame_rows == 0U && incumbent.first_frame_rows == 0U && incumbent.tile_rows == 4096U);
    // Owner tile: the seam frames keep the model's rows, the rank keeps the one-node owner.
    PairFrameRequest native; native.owner_native = true;
    const auto owner = route(native);
    require(owner.tile_rows == 16384U && owner.frame_rows == 4096U && owner.first_frame_rows == 0U &&
        owner.chunk.rows == incumbent.chunk.rows && owner.chunks == incumbent.chunks &&
        owner.route.prefix == incumbent.route.prefix && owner.model.pipeline_ms == incumbent.model.pipeline_ms);
    // No larger owner to keep (the chunk is the admitted tile): nothing changes.
    const auto same_owner = resolve_pair_route(32768U, 4096U, nullptr, nullptr, balanced, true, true,
        PairExecution::handoff, false, false, q4, native);
    require(same_owner.frame_rows == 0U && same_owner.tile_rows == 4096U);
    // First frame, auto: balanced stages never take one (the idle time is one stage of the largest frame).
    PairFrameRequest automatic; automatic.first_auto = true;
    const auto even = route(automatic);
    require(even.first_frame.first == 0U && even.first_frame_rows == 0U && even.frame_rows == 0U &&
        even.tile_rows == incumbent.tile_rows && even.chunks == incumbent.chunks);
    require(stage_a_share(balanced) == 0.5 && stage_a_share(CutPrediction{24U, 3.0, 5.0}) == 0.375);
    // Stage B critical (a measured 3:5 split): the first frame nearest 3/5 of a chunk's cost keeps stage B busy from
    // its first frame on; shorter ones leave it waiting for the second frame (pair::frame_schedule_wall_ms).
    const CutPrediction b_critical{24U, 3.0, 5.0};
    const auto shorter = route(automatic, b_critical);
    require(shorter.first_frame.first == 2048U && shorter.first_frame_rows == 2048U && shorter.frame_rows == 4096U &&
        shorter.tile_rows == 4096U && shorter.first_frame.wall_ms < shorter.first_frame.uniform_ms &&
        shorter.chunks == pr::frame_schedule(32768U, 4096U, 2048U).size() && shorter.chunks == 9U);
    // The model's own estimate of that gain is small: under 2% of the 32K wall.
    require(shorter.first_frame.uniform_ms - shorter.first_frame.wall_ms < 0.02 * shorter.first_frame.uniform_ms);
    // Stage A critical: the rows the first frame gives up shorten the last frame, which is what stage B ends on.
    require(route(automatic, CutPrediction{24U, 5.0, 3.0}).first_frame_rows == 2048U);
    // Explicit rows are taken as given (and priced), below the chunk only.
    PairFrameRequest fixed; fixed.first_rows = 1024U;
    const auto explicit_first = route(fixed);
    require(explicit_first.first_frame_rows == 1024U && explicit_first.frame_rows == 4096U &&
        explicit_first.first_frame.wall_ms >= explicit_first.first_frame.uniform_ms);   // balanced: it cannot win
    PairFrameRequest too_long; too_long.first_rows = 4096U;
    require(rejects([&] { (void)route(too_long); }));
    PairFrameRequest both = native; both.first_rows = 2048U;
    const auto combined = route(both, b_critical);
    require(combined.tile_rows == 16384U && combined.frame_rows == 4096U && combined.first_frame_rows == 2048U);
    // A single route has no frames; a forced native-tile pipeline has a fixed schedule and refuses the switches.
    require(route(both, balanced, nullptr, 1024U).frame_rows == 0U);
    require(rejects([&] { (void)resolve_pair_route(8192U, 2048U, "2048", nullptr, balanced, false, true,
        PairExecution::handoff, true, false, q4, native); }));
    // The cursor's cold plan is checked against the agreed schedule on both ranks.
    const auto plan_of = [](std::initializer_list<std::uint64_t> units, std::uint32_t owner_rows) {
        pr::PrefillFramePlan plan;
        std::uint64_t at = 0;
        for (const auto unit : units) { plan.append(at, at + unit, owner_rows, unit != owner_rows); at += unit; }
        return plan;
    };
    plan_of({512U, 4096U, 4096U, 3584U}, 16384U).check_frame_schedule(4096U, 512U);
    plan_of({4096U, 4096U, 4096U}, 16384U).check_frame_schedule(4096U, 0U);
    plan_of({4096U, 4096U, 1024U, 512U}, 16384U).check_frame_schedule(4096U, 0U);   // remainder: the ladder's units
    require(rejects([&] { plan_of({4096U, 4096U}, 16384U).check_frame_schedule(4096U, 512U); }));       // no short frame
    require(rejects([&] { plan_of({8192U, 4096U}, 16384U).check_frame_schedule(4096U, 0U); }));         // oversized frame
    require(rejects([&] { plan_of({4096U, 1024U, 4096U}, 16384U).check_frame_schedule(4096U, 0U); }));  // frame after tail
    require(rejects([&] { plan_of({4096U}, 16384U).check_frame_schedule(0U, 0U); }));
    pr::PrefillFramePlan serial;
    serial.append(0U, 4096U, 16384U, true); serial.append(4096U, 4097U, 1U, false);
    require(rejects([&] { serial.check_frame_schedule(4096U, 0U); }));
    // The inspection names the switches only when one is set.
    PairPolicy policy;
    const auto plain = inspect_pair_policy("{}", policy);
    require(plain.find(owner_tile_env) == std::string::npos && plain.find(first_frame_env) == std::string::npos);
    policy.frames = both;
    const auto shown = inspect_pair_policy("{}", policy);
    require(shown.find("\"STRIX_QWEN_PAIR_OWNER_TILE\":\"native\"") != std::string::npos &&
        shown.find("\"STRIX_QWEN_PAIR_FIRST_FRAME\":2048") != std::string::npos);
}
void chunk_checks() {
    using namespace strix::qwen_pp;
    LayerCosts costs; std::fill(costs.layers.begin(), costs.layers.end(), 0.001); costs.has_transfer = true;
    costs.transfer_ms_per_row = 0.01; costs.fixed_ms = 20;
    const auto prediction = predict_cut(costs, 24);
    require(choose_chunk("auto", 16384, 32768, &costs, prediction).rows == 2048);
    require(choose_chunk(nullptr, 16384, 32768, &costs, prediction).rows == 4096);   // measured default
    require(choose_chunk(nullptr, 16384, 131072, nullptr, prediction).rows == 4096);
    require(choose_chunk(nullptr, 16384, 4096, nullptr, prediction).rows == 16384);  // 4096 not < prompt: legacy
    require(choose_chunk(nullptr, 2048, 32768, nullptr, prediction).rows == 2048);   // above admitted tile: legacy
    require(choose_chunk("auto", 8192, 131072, &costs, prediction).rows == 2048);
    require(choose_chunk("legacy", 16384, 32768, &costs, prediction).rows == 16384);
    require(choose_chunk("auto", 16384, 32768, nullptr, prediction).rows == 16384);
    costs.has_transfer = false;
    require(choose_chunk("auto", 8192, 32768, &costs, prediction).rows == 8192);
    costs.has_transfer = true; costs.fixed_ms = 1e6;
    require(choose_chunk("auto", 8192, 32768, &costs, prediction).rows == 8192);
    for (const char* value : {"2048", "4096", "8192", "16", "32"})
        require(valid_chunk(choose_chunk(value, 16384, 32768, nullptr, prediction).rows, 32768));
    for (const char* value : {"", "0", "8", "17", "-2048", "4096x", "32768"}) {
        bool rejected = false;
        try { (void)choose_chunk(value, 16384, 32768, nullptr, prediction); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    require(!valid_chunk(2048, 32776)); // eight-row terminal tail cannot execute
    require(!valid_chunk(2048, 0));
    costs.fixed_ms = 20;
    // 16-row grain: an 8-row remainder (24 = 16 + 8) would leave serial rows inside the pipelined prefix.
    require(legal_prefix(1193, 4096) == 1184);
    require(legal_prefix(32777, 4096) == 32768);
    require(legal_prefix(32793, 4096) == 32784);
    require(legal_prefix(262136, 4096) == 262128);
    require(legal_prefix(262143, 4096) == 262128);
    require(legal_prefix(253952, 4096) == 253952);
    require(choose_chunk(nullptr, 16384, 32769, nullptr, prediction).rows == 4096);
    require(choose_prompt_route(1193, 4096, nullptr, prediction).prefix == 0);
    require(choose_prompt_route(32771, 4096, nullptr, prediction).prefix == 32768);
    require(choose_prompt_route(24576, 4096, nullptr, prediction).prefix == 0);
    require(choose_prompt_route(28672, 4096, nullptr, prediction).prefix == 28672);
    require(choose_prompt_route(32777, 4096, nullptr, prediction).prefix == 32768);
    require(choose_prompt_route(32793, 4096, nullptr, prediction).prefix == 32784);
    auto route_costs = costs;
    route_costs.fixed_ms = 0; route_costs.transfer_ms_per_row = 0;
    require(choose_prompt_route(131072, 4096, &route_costs, CutPrediction{24U, 0.3, 0.3}).prefix != 0);
    route_costs.fixed_ms = 1e9;
    require(choose_prompt_route(131072, 4096, &route_costs, CutPrediction{24U, 0.3, 0.3}).prefix == 0);
    const auto bucket = [&](const std::string& extra) {
        std::string text = "{\"buckets\":[{\"context\":32768,\"layers\":{";
        for (unsigned i = 0; i < 48; ++i) text += (i ? "," : "") + std::string("\"") + std::to_string(i) + "\":0.001";
        return text + "},\"lm_head\":0" + extra + "}]}";
    };
    require(parse_costs(bucket(",\"transfer_ms_per_row\":0.01,\"fixed_ms\":20"), 32768).has_transfer);
    for (const auto extra : {",\"fixed_ms\":20", ",\"transfer_ms_per_row\":-1,\"fixed_ms\":20"}) {
        bool rejected = false;
        try { (void)parse_costs(bucket(extra), 32768); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
}
void blocked_send_overlap_checks() {
    using namespace strix::qwen_pp;
    Wire forward, backward;
    std::mutex gate; std::condition_variable cv;
    bool sending = false, posted_next = false;
    const auto abort = [&] { forward.stop(); backward.stop(); };
    Pipe producer(0, 2, [&](auto bytes) {
        if (bytes.size() == sizeof(PipeFrame::header)) {
            std::unique_lock lock(gate);
            if (!sending) {
                sending = true; cv.notify_all();
                if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return posted_next; }))
                    throw std::runtime_error("stage A did not post next chunk during blocked send");
            }
        }
        forward.send(bytes);
    }, [&](auto bytes) { backward.receive(bytes); }, abort);
    Pipe consumer(1, 2, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort);
    for (std::uint64_t i = 0; i < 2U; ++i) {
        auto& frame = producer.acquire(i);
        frame.header[0] = Seam::magic; frame.header[1] = i;
        frame.header[3] = 16; frame.header[4] = 24; frame.header[41] = 2; frame.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
        frame.bytes.assign(16U * strix::qwen_pp::SeamGeometry::flash_next().row_bytes(), static_cast<std::byte>(i));
        producer.release(i);
        std::unique_lock lock(gate);
        if (i == 0U) require(cv.wait_for(lock, std::chrono::seconds(5), [&] { return sending; }));
        else { posted_next = true; cv.notify_all(); }
    }
    for (std::uint64_t i = 0; i < 2U; ++i) {
        auto& frame = consumer.acquire(i);
        require(frame.header[1] == i);
        require(std::all_of(frame.payload.begin(), frame.payload.end(), [&](auto byte) { return byte == static_cast<std::byte>(i); }));
        consumer.release(i);
    }
    consumer.finish(2); producer.finish(2);
}
void crc_checks() {
    using namespace strix::qwen_pp;
    const std::string known = "123456789";
    SeamCrc check; check.update(std::as_bytes(std::span(known)));
    require(check.value() == 0xe3069283U);
    std::vector<std::byte> data(seam_piece_bytes * 2U + 17U);
    for (std::size_t index = 0; index < data.size(); ++index) data[index] = static_cast<std::byte>(index % 251U);
    SeamCrc whole, pieces, combined; whole.update(data);
    for (std::size_t offset = 0; offset < data.size(); offset += seam_piece_bytes) {
        const auto piece = std::span(data).subspan(offset, std::min(seam_piece_bytes, data.size() - offset));
        pieces.update(piece); SeamCrc checksum; checksum.update(piece); combined.append(checksum.value(), piece.size());
    }
    require(whole.value() == pieces.value() && whole.value() == combined.value());
    SeamCrc empty; combined.append(empty.value(), 0); require(whole.value() == combined.value());
}
void fault_checks() {
    using namespace strix::qwen_pp;
    // Exercise actual multi-piece wire framing, and refuse corruption and peer cut drift.
    for (unsigned fault = 0; fault < 4U; ++fault) {
        Wire forward, backward;
        const auto abort = [&] { forward.stop(); backward.stop(); };
        unsigned messages = 0;
        Pipe producer(0, 1, [&](auto bytes) {
            ++messages;
            if ((fault == 1U && messages == 3U) || (fault == 3U && messages == 6U)) {
                std::vector<std::byte> corrupt(bytes.begin(), bytes.end()); corrupt[0] ^= std::byte{1}; forward.send(corrupt);
            } else forward.send(bytes);
        }, [&](auto bytes) { backward.receive(bytes); }, abort, 28);
        Pipe consumer(1, 1, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort,
            fault == 2U ? 24U : 28U);
        auto& sent = producer.acquire(0);
        sent.header[0] = Seam::magic; sent.header[1] = 0; sent.header[3] = 700; sent.header[4] = 28; sent.header[41] = 1; sent.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
        sent.bytes.assign(700U * strix::qwen_pp::SeamGeometry::flash_next().row_bytes(), std::byte{37}); producer.release(0);
        bool rejected = false;
        try {
            auto& received = consumer.acquire(0);
            require(received.payload.size() == sent.bytes.size());
            require(std::all_of(received.payload.begin(), received.payload.end(), [](auto byte) { return byte == std::byte{37}; }));
            consumer.release(0); consumer.finish(1); producer.finish(1);
        } catch (const std::exception&) { rejected = true; }
        require(rejected == (fault != 0U));
    }
}

void routed_piece_checks() {
    using namespace strix::qwen_pp;
    struct Staging final : PipeStaging {
        std::vector<std::byte> host, device;
        unsigned uploads = 0;
        std::span<std::byte> resize(std::size_t size) override { host.resize(size); device.resize(size); return host; }
        void copy(bool, std::size_t, void*, std::size_t) override {}
        void seal(std::size_t) override { device = host; }
        void await_piece(std::size_t) override {}
        void received_piece(std::size_t offset, std::size_t bytes) override {
            ++uploads; std::copy_n(host.data() + offset, bytes, device.data() + offset);
        }
        void finish_receive() override { require(host == device); }
        void* device_piece(std::size_t offset) override { return device.data() + offset; }
        void read_device_piece(std::size_t offset, std::size_t bytes) override {
            std::copy_n(device.data() + offset, bytes, host.data() + offset);
        }
    };
    // Same framing and CRC checks through a separate payload channel. Exercise
    // a full piece + tail, callback decline, corruption, and callback failure.
    for (unsigned mode = 0; mode < 4U; ++mode) {
        Wire forward, backward, payload;
        const auto abort = [&] { forward.stop(); backward.stop(); payload.stop(); };
        std::atomic<unsigned> sent_pieces{0}, received_pieces{0};
        const auto routed = [&](bool sending, PipeStaging& staging, std::size_t offset, std::size_t size) {
            if (mode == 1U) return false;
            if (mode == 3U) throw std::runtime_error("injected routed exchange failure");
            auto bytes = std::span(static_cast<std::byte*>(staging.device_piece(offset)), size);
            if (sending) {
                ++sent_pieces;
                if (mode == 2U && offset != 0U) bytes[0] ^= std::byte{1};
                payload.send(bytes);
            } else {
                ++received_pieces; payload.receive(bytes); staging.read_device_piece(offset, size);
            }
            return true;
        };
        Pipe producer(0, 1, [&](auto bytes) { forward.send(bytes); }, [&](auto bytes) { backward.receive(bytes); }, abort,
            24, [] { return std::make_shared<Staging>(); }, {}, routed);
        Pipe consumer(1, 1, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort,
            24, [] { return std::make_shared<Staging>(); }, {}, routed);
        auto& sent = producer.acquire(0);
        sent.header[0] = Seam::magic; sent.header[1] = 0; sent.header[3] = 700; sent.header[4] = 24; sent.header[41] = 1; sent.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
        sent.resize(700U * strix::qwen_pp::SeamGeometry::flash_next().row_bytes());
        std::fill(sent.payload.begin(), sent.payload.end(), std::byte{71});
        sent.staging->seal(sent.payload.size()); producer.release(0);
        bool rejected = false;
        try {
            auto& received = consumer.acquire(0);
            require(received.payload.size() == sent.payload.size());
            require(std::all_of(received.payload.begin(), received.payload.end(), [](auto b) { return b == std::byte{71}; }));
            const auto& staging = static_cast<const Staging&>(*received.staging);
            require(staging.uploads == (mode == 1U ? 2U : 0U));
            consumer.release(0); consumer.finish(1); producer.finish(1);
        } catch (const std::exception&) { rejected = true; }
        require(rejected == (mode >= 2U));
        if (mode == 0U) require(sent_pieces == 2U && received_pieces == 2U);
    }
}

// The device CRC fold (span digests + tail) is the seam CRC-32C bit for bit, at every length class.
std::uint32_t folded_crc(std::span<const std::byte> bytes) {
    using namespace strix::xport;
    std::vector<std::uint32_t> digests;
    const std::size_t whole = bytes.size() / crc32c_fold_span_bytes;
    for (std::size_t n = 0; n < whole; ++n) digests.push_back(crc32c_span_digest(bytes.subspan(n * crc32c_fold_span_bytes, crc32c_fold_span_bytes)));
    return crc32c_fold(digests, bytes.subspan(whole * crc32c_fold_span_bytes));
}
void crc_fold_checks() {
    using namespace strix::xport;
    const char* text = "123456789";
    require(crc32c_bytes(std::as_bytes(std::span(text, 9))) == 0xe3069283U);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (const std::size_t size : {std::size_t{1}, std::size_t{255}, std::size_t{4096}, crc32c_fold_span_bytes - 1U,
             crc32c_fold_span_bytes, crc32c_fold_span_bytes + 1U, 3U * crc32c_fold_span_bytes + 777U, 16U * crc32c_fold_span_bytes}) {
        std::vector<std::byte> data(size);
        for (auto& value : data) { state = state * 6364136223846793005ULL + 1442695040888963407ULL; value = static_cast<std::byte>(state >> 56U); }
        strix::qwen_pp::SeamCrc reference; reference.update(data);
        require(folded_crc(data) == reference.value());
        require(crc32c_bytes(data) == reference.value());
        // Appending two runs: the shift factor of the second run's length.
        const std::size_t cut = size / 3U;
        const auto head = std::span(data).first(cut), tail = std::span(data).subspan(cut);
        require(crc32c_append(crc32c_bytes(head), crc32c_bytes(tail), crc32c_shift(tail.size())) == reference.value());
        if (size > 8U) { data[size / 2U] ^= std::byte{4}; require(folded_crc(data) != reference.value()); }
    }
}
// Device-checked pieces: the CRC comes from the device snapshot at both ends and the piece never visits the host.
void device_checked_piece_checks() {
    using namespace strix::qwen_pp;
    struct Staging final : PipeStaging {
        std::vector<std::byte> host, device;
        std::function<bool(std::size_t)> rule;
        std::atomic<unsigned> host_reads{0}, device_crcs{0}, uploads{0};
        std::atomic<unsigned>* received_crcs = nullptr;
        std::span<std::byte> resize(std::size_t size) override { host.assign(size, std::byte{0}); device.assign(size, std::byte{0}); return host; }
        void copy(bool, std::size_t, void*, std::size_t) override {}
        void seal(std::size_t) override {}
        void await_piece(std::size_t) override { ++host_reads; }
        void received_piece(std::size_t offset, std::size_t bytes) override {
            ++uploads; std::copy_n(host.data() + offset, bytes, device.data() + offset);
        }
        void finish_receive() override {}
        void* device_piece(std::size_t offset) override { return device.data() + offset; }
        void read_device_piece(std::size_t, std::size_t) override { throw std::logic_error("device-checked piece read back to the host"); }
        void route_device(std::function<bool(std::size_t)> routed) override { rule = std::move(routed); }
        bool device_routed(std::size_t, std::size_t bytes) override { return rule && rule(bytes); }
        std::uint32_t device_crc(std::size_t offset, std::size_t bytes, bool received) override {
            if (received) ++*received_crcs;
            ++device_crcs; return folded_crc(std::span(device).subspan(offset, bytes));
        }
    };
    const auto rule = [](std::size_t bytes) { return bytes > 65536U; };
    for (unsigned mode = 0; mode < 3U; ++mode) {
        Wire forward, backward, payload;
        const auto abort = [&] { forward.stop(); backward.stop(); payload.stop(); };
        std::atomic<unsigned> moved{0}, send_attempts{0}, receive_attempts{0}, received_crcs{0};
        const auto routed = [&](bool sending, PipeStaging& staging, std::size_t offset, std::size_t size) {
            if (!rule(size)) return false;
            if (sending) ++send_attempts; else ++receive_attempts;
            if (mode == 2U) return false; // a transport that declines a device-checked piece is a logic error
            auto bytes = std::span(static_cast<std::byte*>(staging.device_piece(offset)), size);
            if (sending) {
                std::vector<std::byte> wire(bytes.begin(), bytes.end());
                if (mode == 1U && offset == 0U) wire[size / 2U] ^= std::byte{1};
                payload.send(wire);
            } else { payload.receive(bytes); ++moved; }
            return true;
        };
        const auto make = [&] {
            auto staging = std::make_shared<Staging>();
            staging->received_crcs = &received_crcs;
            staging->route_device(rule); return staging;
        };
        Pipe producer(0, 1, [&](auto bytes) { forward.send(bytes); }, [&](auto bytes) { backward.receive(bytes); }, abort,
            24, make, {}, routed);
        Pipe consumer(1, 1, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort,
            24, make, {}, routed);
        auto& sent = producer.acquire(0);
        sent.header[0] = Seam::magic; sent.header[1] = 0; sent.header[3] = 700; sent.header[4] = 24; sent.header[41] = 1; sent.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
        sent.resize(700U * strix::qwen_pp::SeamGeometry::flash_next().row_bytes());
        auto& source = static_cast<Staging&>(*sent.staging);
        for (std::size_t n = 0; n < source.device.size(); ++n) source.device[n] = static_cast<std::byte>(n * 131U + (n >> 9U));
        const auto expected = source.device;
        SeamCrc reference; reference.update(expected);
        producer.release(0);
        PipeFrame* received = nullptr;
        std::exception_ptr acquisition_error;
        try { received = &consumer.acquire(0); }
        catch (...) { acquisition_error = std::current_exception(); }
        // Assertions must never be caught as evidence of pipe rejection.
        if (mode == 0U) {
            if (acquisition_error) std::rethrow_exception(acquisition_error);
            require(received != nullptr);
            const auto& staging = static_cast<const Staging&>(*received->staging);
            require(staging.device == expected);
            require(received->header[40] == reference.value()); // the whole-frame CRC is the host CRC of the same bytes
            const std::size_t pieces = (expected.size() + seam_piece_bytes - 1U) / seam_piece_bytes;
            const std::size_t last = expected.size() - (pieces - 1U) * seam_piece_bytes;
            const unsigned device_pieces = static_cast<unsigned>(pieces - (rule(last) ? 0U : 1U));
            require(moved == device_pieces && staging.device_crcs == device_pieces && source.device_crcs == device_pieces);
            require(send_attempts == device_pieces && receive_attempts == device_pieces && received_crcs == device_pieces);
            require(source.host_reads == pieces - device_pieces && staging.uploads == pieces - device_pieces);
            consumer.release(0); consumer.finish(1); producer.finish(1);
        } else {
            require(received == nullptr && acquisition_error != nullptr);
            std::string reason;
            try { std::rethrow_exception(acquisition_error); }
            catch (const std::runtime_error& error) { reason = error.what(); }
            if (mode == 1U) {
                require(reason.rfind("pair prefill seam piece CRC mismatch (device-routed): sequence 0 piece 0 ", 0) == 0);
                require(moved == 1U && receive_attempts == 1U && received_crcs == 1U);
                require(send_attempts >= 1U && source.device_crcs >= 1U);
            } else {
                require(reason == "fake transport closed");
                // The decline originates on the producer, before it sends a payload.
                // A peer abort alone cannot prove that the guard ran.
                bool declined = false;
                try { producer.finish(1); }
                catch (const std::logic_error& error) {
                    declined = std::string_view(error.what()) ==
                        "pair prefill device-checked piece was not moved by the transport";
                }
                require(declined);
                require(send_attempts == 1U && source.device_crcs == 1U && source.host_reads == 0U);
                require(moved == 0U && received_crcs == 0U);
            }
        }
    }
}

}
// Default strided seam copy is exactly the per-row copy sequence (offsets, device addresses, lengths).
void copy_rows_checks() {
    struct Recorder final : strix::qwen_pp::PipeStaging {
        std::vector<std::array<std::size_t, 3>> calls;
        std::span<std::byte> resize(std::size_t) override { return {}; }
        void copy(bool, std::size_t offset, void* device, std::size_t bytes) override {
            calls.push_back({offset, reinterpret_cast<std::uintptr_t>(device), bytes});
        }
        void seal(std::size_t) override {}
        void await_piece(std::size_t) override {}
        void received_piece(std::size_t, std::size_t) override {}
        void finish_receive() override {}
    } recorder;
    std::array<std::byte, 64> device{};
    recorder.copy_rows(true, 5U, 100U, device.data(), 12U, 7U, 4U);
    require(recorder.calls.size() == 4U);
    for (std::size_t row = 0; row < 4U; ++row)
        require(recorder.calls[row][0] == 5U + row * 100U &&
            recorder.calls[row][1] == reinterpret_cast<std::uintptr_t>(device.data()) + row * 12U && recorder.calls[row][2] == 7U);
}
// Shared pair timeline: OFF records nothing; ON accumulates per step, and the pipe fills its progress columns.
void timeline_checks() {
    strix::dist::PipelineTimeline off("t", 0, strix::qwen_pp::pair_timing_columns(), false);
    off.add_ms(3, strix::qwen_pp::pt_wire, 1.0);
    require(!off.enabled() && off.measure(0, 0, [] { return 7; }) == 7);
    strix::dist::PipelineTimeline on("t", 0, strix::qwen_pp::pair_timing_columns(), true);
    on.add_ms(1, strix::qwen_pp::pt_wire, 1.5); on.add_ms(1, strix::qwen_pp::pt_wire, 0.5);
    on.add_ms(1, 999U, 1.0); // unknown column ignored
    std::FILE* file = std::tmpfile(); require(file != nullptr);
    on.report(10.0, file); std::rewind(file);
    std::string text; char buffer[512];
    while (std::fgets(buffer, sizeof buffer, file)) text += buffer;
    std::fclose(file);
    require(text.find("step=1 ") != std::string::npos && text.find("step=0 ") == std::string::npos);
    require(text.find("sum steps=1 wall-ms=10.000") != std::string::npos && text.find(" wire=2.000") != std::string::npos);
    Wire forward, backward;
    const auto abort = [&] { forward.stop(); backward.stop(); };
    strix::dist::PipelineTimeline t0("t", 0, strix::qwen_pp::pair_timing_columns(), true);
    strix::dist::PipelineTimeline t1("t", 1, strix::qwen_pp::pair_timing_columns(), true);
    strix::qwen_pp::Pipe producer(0, 3, [&](auto bytes) { forward.send(bytes); }, [&](auto bytes) { backward.receive(bytes); }, abort,
        24, {}, {}, {}, &t0);
    strix::qwen_pp::Pipe consumer(1, 3, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort,
        24, {}, {}, {}, &t1);
    std::thread stage_a([&] {
        for (std::uint64_t sequence = 0; sequence < 3U; ++sequence) {
            auto& frame = producer.acquire(sequence);
            frame.header[0] = strix::qwen_pp::Seam::magic; frame.header[1] = sequence; frame.header[41] = 3U; frame.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
            frame.header[2] = sequence * 16U; frame.header[3] = 1U; frame.header[4] = 24U;
            frame.bytes.assign(strix::qwen_pp::SeamGeometry::flash_next().row_bytes(), std::byte{1});
            producer.release(sequence);
        }
        producer.finish(3);
    });
    for (std::uint64_t sequence = 0; sequence < 3U; ++sequence) { consumer.acquire(sequence); consumer.release(sequence); }
    consumer.finish(3);
    stage_a.join();
    std::FILE* rows = std::tmpfile(); require(rows != nullptr);
    t0.report(-1.0, rows); t1.report(-1.0, rows); std::rewind(rows);
    std::string lines;
    while (std::fgets(buffer, sizeof buffer, rows)) lines += buffer;
    std::fclose(rows);
    for (const char* needle : {"rank=0 step=2 ", "rank=1 step=2 ", "rank=0 sum steps=3", "rank=1 sum steps=3"})
        require(lines.find(needle) != std::string::npos);
}
// PR-3: stage ranges, the one-node interleaved order and the per-stage lineage fold.
// Two-rank v > 1 driver pieces (k-pf2xd): the wire-4 seam validator and the shared step loop.
void stage_driver_checks() {
    using namespace strix::qwen_pp;
    const auto map = strix::pair::StageMap::parse("0,6,12,19,26,33,40", 40U);
    const auto seam = SeamGeometry::of(2048U, 4U);
    const auto validate = stage_seam_validator(map, seam);
    strix::pair::PipeHeader header{};
    header[0] = Seam::magic; header[1] = 5U; header[3] = 2048U; header[7] = 3U; header[43] = 2U;
    header[4] = map.cuts[3].wire(); header[seam_row_bytes_slot] = seam.row_bytes();
    require(validate(header, 5U) == 2048U * seam.row_bytes());
    const auto refused = [&](strix::pair::PipeHeader bad, std::uint64_t sequence) {
        try { (void)validate(bad, sequence); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    auto bad = header; bad[4] = map.cuts[2].wire();      // cut of another boundary
    require(refused(bad, 5U));
    bad = header; bad[43] = 5U;                          // no boundary 5 in a six-stage map
    require(refused(bad, 5U));
    bad = header; bad[seam_row_bytes_slot] += 8U;        // other model geometry
    require(refused(bad, 5U));
    require(refused(header, 6U));                        // out of the link order
    bad = header; bad[0] ^= 1U;
    require(refused(bad, 5U));

    // stage_ops (the Qwen StageOps::step of the shared executor): rank 1 of the map above runs stages 1, 3, 5 with
    // slots 0, 1, 2; every step sees its own stage's frontier, view, stage range and seam port, loads before it saves,
    // pipe_step / the port are cleared after each step, the session is left untouched.
    struct Session { std::uint64_t next_position = 100, committed_tokens = 100; strix::ArithmeticLineage arithmetic_lineage; };
    struct Cursor {
        int view = -1;
        std::vector<std::string> log;
        Session* session = nullptr;
        void swap_stage(int& other) { std::swap(view, other); }
        bool advance() {
            require(pipe_context.seams != nullptr && pipe_context.stage_map != nullptr);
            std::string seams;
            const auto mark = [&seams](strix::pair::PipeFrame&) { seams += "+"; };
            if (pipe_step.stage != 0U) pipe_context.seams->load(mark);
            if (pipe_step.stage + 1U < pipe_step.stages) pipe_context.seams->save(mark);
            log.push_back(std::to_string(pipe_step.stage) + "/" + std::to_string(pipe_step.chunk) + ":" +
                std::to_string(pipe_step.range.begin) + "-" + std::to_string(pipe_step.range.end) + "@" +
                std::to_string(view) + "p" + std::to_string(session->next_position) + seams);
            session->next_position += 10U; session->committed_tokens += 10U;
            return true;
        }
    };
    Session session;
    Cursor cursor; cursor.session = &session;
    std::vector<int> views{0, 1, 2};
    std::vector<StageFrontier> frontiers(3U, StageFrontier{100U, 100U, {}});
    const std::vector<strix::pair::StageStep> order{{1U, 0U}, {1U, 1U}, {3U, 0U}, {3U, 1U}, {5U, 0U}, {5U, 1U}};
    std::vector<std::uint32_t> done;
    const auto ops = stage_ops(cursor, session, views, frontiers, map, [](std::uint32_t stage) { return stage / 2U; },
        [&](const strix::pair::StageStep& step) {
            require(!pipe_step.active && !pipe_context.seams && !pipe_context.stage_map);
            done.push_back(step.stage * 10U + static_cast<std::uint32_t>(step.chunk));
        });
    std::string port_log;
    const strix::pair::layers::StageSeamPort port{
        [&port_log](const strix::pair::layers::StageSeamPort::Copy& copy) { strix::pair::PipeFrame f; copy(f); port_log += "L"; },
        [&port_log](const strix::pair::layers::StageSeamPort::Copy& copy) { strix::pair::PipeFrame f; copy(f); port_log += "S"; }};
    for (const auto& step : order) ops.step(step, strix::pair::layers::Window{}, false, port);
    require(cursor.log == std::vector<std::string>{"1/0:6-12@0p100++", "1/1:6-12@0p110++", "3/0:19-26@1p100++",
        "3/1:19-26@1p110++", "5/0:33-40@2p100+", "5/1:33-40@2p110+"});
    require(port_log == "LSLSLSLSLL");
    require(done == std::vector<std::uint32_t>{10U, 11U, 30U, 31U, 50U, 51U});
    require(session.next_position == 100U && session.committed_tokens == 100U && cursor.view == -1);
    require(frontiers[0].next_position == 120U && frontiers[2].next_position == 120U && views == std::vector<int>{0, 1, 2});
    // A cursor that throws inside advance() (a seam copy that fails): the stage's view and frontier are swapped back,
    // so the session keeps its own state and the stage keeps what the failed step wrote; nothing stays published.
    {
        struct Throwing : Cursor {
            bool advance() { session->next_position += 10U; throw std::runtime_error("seam copy failed"); }
        };
        Throwing throwing; throwing.session = &session;
        const auto bad_ops = stage_ops(throwing, session, views, frontiers, map, [](std::uint32_t stage) { return stage / 2U; });
        bool threw = false;
        try { bad_ops.step({1U, 0U}, strix::pair::layers::Window{}, false, port); } catch (const std::runtime_error&) { threw = true; }
        require(threw && throwing.view == -1 && views == std::vector<int>{0, 1, 2} && session.next_position == 100U &&
                frontiers[0].next_position == 130U && !pipe_step.active && !pipe_context.seams && !pipe_context.stage_map);
    }
    // The shared one-node executor over the same map: every stage, merged order, seams through host frames.
    {
        Session local_session;
        Cursor local; local.session = &local_session;
        std::vector<int> local_views{0, 1, 2, 3, 4, 5};
        std::vector<StageFrontier> local_frontiers(6U, StageFrontier{100U, 100U, {}});
        const std::vector<std::uint32_t> prompt(32U, 7U);
        const std::vector<strix::pair::layers::Window> ws{{0U, 16U}, {16U, 16U}};
        const auto stats = strix::pair::layers::prefill_local(map, ws, prompt, 0U,
            stage_ops(local, local_session, local_views, local_frontiers, map, [](std::uint32_t stage) { return stage; }));
        require(stats.window_ms.size() == 2U && local.log.size() == 12U);
        require(local.log.front() == "0/0:0-6@0p100+" && local.log[2] == "1/0:6-12@1p100++" && local.log.back() == "5/1:33-40@5p110+");
        require(local_session.next_position == 100U && local_frontiers[5].next_position == 120U);
    }
    // A single stage over the model runs the whole model (no seam).
    strix::pair::StageMap whole;
    whole.cuts = {strix::pair::StageCut(0U), strix::pair::StageCut(40U)};
    std::vector<int> one_view{7};
    std::vector<StageFrontier> one_frontier(1U, StageFrontier{100U, 100U, {}});
    cursor.log.clear();
    const std::vector<std::uint32_t> one_prompt(16U, 7U);
    const std::vector<strix::pair::layers::Window> one_window{{0U, 16U}};
    (void)strix::pair::layers::prefill_local(whole, one_window, one_prompt, 0U,
        stage_ops(cursor, session, one_view, one_frontier, whole, [](std::uint32_t) { return 0U; }));
    require(cursor.log == std::vector<std::string>{"0/0:0-40@7p100"});
}

void stage_checks() {
    const auto map = strix::pair::uniform_stage_map(48U, 3U);
    require(map.text() == "0,8,16,24,32,40,48");
    const auto first = strix::qwen_pp::stage_range(map, 0U), mid = strix::qwen_pp::stage_range(map, 3U),
        last = strix::qwen_pp::stage_range(map, 5U);
    require(first.enabled && first.begin == 0U && first.end == 8U && mid.begin == 24U && mid.end == 32U &&
        last.begin == 40U && last.end == 48U && !last.end_half);
    bool threw = false;
    try { (void)strix::qwen_pp::stage_range(map, 6U); } catch (const std::out_of_range&) { threw = true; }
    require(threw);
    // virtual stage counts: 0, more than layers / 2 and the values whose 2v wraps (to 0: a division by zero) are refused
    for (const std::uint32_t bad : {0U, 25U, 0x80000000U, 0x80000001U, 0xFFFFFFFFU}) {
        bool refused = false;
        try { (void)strix::pair::uniform_stage_map(48U, bad); } catch (const std::invalid_argument&) { refused = true; }
        require(refused);
    }
    require(strix::pair::uniform_stage_map(48U, 24U).text().size() > 0U && strix::pair::uniform_stage_map(48U, 24U).stages() == 48U);
    // Qwen4-35B-A3B (40 layers): whole-layer cuts, slowest stage 7 layers (each prefix balanced too); default_stage_map
    // binds the same shared map (one window: v = 1).
    require(strix::pair::uniform_stage_map(40U, 3U).text() == "0,6,12,19,26,33,40");
    require(strix::pair::default_stage_map(40U, 4U, 3U, 1U).text() == "0,6,12,19,26,33,40");
    require(strix::pair::default_stage_map(40U, 1U, 3U, 1U).text() == strix::pair::uniform_stage_map(40U, 1U).text());
    // serial tail rows: refused when split into stages, accepted unsplit or when the tail owners cover the prompt
    bool serial_refused = false;
    try { strix::qwen_pp::require_stage_seams(2U, 5U); } catch (const std::invalid_argument&) { serial_refused = true; }
    require(serial_refused);
    strix::qwen_pp::require_stage_seams(1U, 5U);
    strix::qwen_pp::require_stage_seams(6U, 0U);
    // Every (s, c) once; (s-1, c) and (s, c-1) before (s, c).
    for (const std::uint64_t chunks : {1ULL, 3ULL, 4ULL, 9ULL}) {
        const strix::pair::layers::LocalStageFrames frames(strix::pair::uniform_stage_map(48U, 3U), chunks);
        const auto order = frames.order();
        require(order.size() == 6U * chunks);
        std::vector<std::vector<int>> at(6U, std::vector<int>(chunks, -1));
        for (std::size_t i = 0; i < order.size(); ++i) {
            require(at[order[i].stage][order[i].chunk] < 0);
            at[order[i].stage][order[i].chunk] = static_cast<int>(i);
        }
        for (std::uint32_t s = 0; s < 6U; ++s) for (std::uint64_t c = 0; c < chunks; ++c) {
            if (s) require(at[s - 1U][c] < at[s][c]);
            if (c) require(at[s][c - 1U] < at[s][c]);
        }
    }
    // Fold: equal stage chains reduce to the one-stage chain; any differing stage taints it.
    strix::qwen_pp::StageFrontier a;
    a.next_position = 4096U; a.committed_tokens = 4096U;
    a.lineage.intervals = {{0U, 2048U, strix::ArithmeticProducer::prefill_chunk, 1U, 2U, 3U},
        {2048U, 4096U, strix::ArithmeticProducer::prefill_chunk, 1U, 2U, 3U}};
    a.lineage.history_identity = 77U;
    std::vector<strix::qwen_pp::StageFrontier> stages(4U, a);
    const auto folded = strix::qwen_pp::fold_stage_lineages(stages);
    require(!folded.tainted && folded.intervals == a.lineage.intervals && folded.history_identity == 77U);
    require(!strix::qwen_pp::fold_stage_lineages(std::span(stages).first(1U)).tainted);
    stages[2].lineage.intervals[1].reduction_plan_identity = 9U;
    require(strix::qwen_pp::fold_stage_lineages(stages).tainted);
    stages[2] = a; stages[3].next_position = 2048U;
    require(strix::qwen_pp::fold_stage_lineages(stages).tainted);
}
void fixed_tile_route_checks() {
    using namespace strix::qwen_pp;
    constexpr auto tile = 2048U;
    const CutPrediction cut{20U};
    for (const auto prompt : {8192U, 32768U}) {
        const auto route = resolve_pair_route(prompt, tile, "2048", nullptr, cut, false, true,
            PairExecution::handoff, true);
        require(route.route.prefix == prompt && route.chunks == prompt / tile && route.tile_rows == tile);
        require(std::string_view(route.route.reason) == "pipeline-explicit-native-tiles");
        strix::pair::PrefillFramePlan frames;
        for (std::uint64_t row = 0U; row < prompt; row += tile) {
            frames.append(row, row + tile, tile, false);
            frames.check_frame(row / tile, tile);
        }
        frames.check_fixed_tiles(prompt, tile);
        auto irregular = frames;
        irregular.unit_rows.front() -= 16U;
        bool rejected = false;
        try { irregular.check_fixed_tiles(prompt, tile); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
    }
    strix::pair::PrefillFramePlan changed_owner;
    changed_owner.append(0U, tile, tile * 2U, false);
    changed_owner.append(tile, tile * 2U, tile, false);
    bool rejected_owner = false;
    try { changed_owner.check_fixed_tiles(tile * 2U, tile); } catch (const std::invalid_argument&) { rejected_owner = true; }
    require(rejected_owner);
    const auto incumbent = resolve_pair_route(8192U, tile, "2048", nullptr, cut, false, true);
    require(!incumbent.route.prefix && incumbent.tile_rows == tile);
    const auto rejects = [&](std::uint64_t prompt, const char* chunk, PairExecution execution) {
        try {
            (void)resolve_pair_route(prompt, tile, chunk, nullptr, cut, true, true, execution, true);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    require(rejects(8192U, "auto", PairExecution::handoff));
    require(rejects(8192U, "1024", PairExecution::handoff));
    require(rejects(8192U, "2048", PairExecution::prefill_only));
    require(rejects(8191U, "2048", PairExecution::handoff));
    require(rejects(2048U, "legacy", PairExecution::handoff));
    const auto tail = resolve_pair_route(4103U, tile, "2048", nullptr, cut, false, true, PairExecution::handoff, true, true);
    const auto full = resolve_pair_route(4096U, tile, "2048", nullptr, cut, false, true, PairExecution::handoff, true);
    require(tail.route.prefix == full.route.prefix && tail.chunks == full.chunks && tail.tile_rows == full.tile_rows);
    require(std::string_view(tail.route.reason) == "pipeline-native-tiles-serial-suffix");
    const auto short_tail = resolve_pair_route(2049U, tile, "2048", nullptr, cut, false, true, PairExecution::handoff, true, true);
    require(short_tail.route.prefix == 0U && short_tail.chunks == 0U && short_tail.tile_rows == tile);
}

// Qwen4-35B-A3B (40 layers, hidden 2048, 4 HC streams) on the shared pair core; Flash Next numbers unchanged.
void geometry_checks() {
    using namespace strix::qwen_pp;
    const auto expect_throw = [](auto&& call) {
        bool rejected = false;
        try { call(); } catch (const std::exception&) { rejected = true; }
        require(rejected);
    };
    // Seam rows: 4 x 2048 x 2 + 2048 x 2 + 4 x 4 = 20,496 B; Flash Next 25,616 B.
    const auto flash = PairGeometry::flash_next();
    namespace q4_spec = strix::model_data::qwen4_35b_a3b;
    const auto q4 = PairGeometry::of(q4_spec::dims::layers, q4_spec::dims::hidden, q4_spec::hc::count);
    require(flash.seam.row_bytes() == 25616U && flash.seam.hc_bytes() == 20480U && flash.seam.attention_bytes() == 5120U);
    require(q4.layers == 40U && q4.seam.row_bytes() == 20496U && q4.seam.hc_bytes() == 16384U &&
            q4.seam.attention_bytes() == 4096U && q4.seam.coefficient_bytes() == 16U);
    require(PairGeometry::of(48U, 2560U, 4U) == flash && !(q4 == flash));
    require(Seam(3U, q4.seam).bytes.size() == 3U * 20496U && Seam(1U).bytes.size() == 25616U);
    expect_throw([] { (void)PairGeometry::of(65U, 2048U, 4U); });
    expect_throw([] { (void)PairGeometry::of(1U, 2048U, 4U); });
    expect_throw([] { (void)SeamGeometry::of(2050U, 4U); });
    expect_throw([] { (void)SeamGeometry::of(2048U, 0U); });
    expect_throw([] { (void)SeamGeometry::of(2048U, 2U); });
    expect_throw([] { (void)SeamGeometry::of(2048U, 8U); });
    // The measured stage-cost map is the default only inside its calibration scope (cx-pairrev3 HIGH 7): Qwen4 seam,
    // attention every fourth layer, USB4, 2048-row windows, the exact and turbo tiers; anything else keeps v = 1.
    {
        using strix::qwen_pp::stage_cost_model_scope_refusal;
        require(stage_cost_model_scope_refusal(q4, 4U, "usb4auto", 2048U, "turbo").empty());
        require(stage_cost_model_scope_refusal(q4, 4U, "usb4gpu", 2048U, "exact").empty());
        require(stage_cost_model_scope_refusal(q4, 4U, "usb4auto", 2048U, "fast").find("tier fast") != std::string::npos);
        require(stage_cost_model_scope_refusal(q4, 4U, "usb4auto", 1024U, "turbo").find("1024 rows") != std::string::npos);
        require(!stage_cost_model_scope_refusal(q4, 4U, "tcp", 2048U, "turbo").empty());
        require(!stage_cost_model_scope_refusal(flash, 4U, "usb4auto", 2048U, "turbo").empty());
        require(!stage_cost_model_scope_refusal(q4, 3U, "usb4auto", 2048U, "turbo").empty());
    }
    // A measured cost bucket prices the interleaved map (AT-237): per-layer rows from the bucket, the head over one
    // window, the measured hop; half-layer cuts only with the attention sub-block and only where legal.
    {
        std::string json = "{\"buckets\":[{\"context\":8192,\"lm_head\":0.01,\"transfer_ms_per_row\":0.004,\"fixed_ms\":1.5,\"layers\":{";
        std::string attention = "\"attention\":{";
        for (std::uint32_t layer = 0; layer < 40U; ++layer) {
            const char* cost = layer >= 36U ? "0.0064" : "0.0087";
            json += (layer ? ",\"" : "\"") + std::to_string(layer) + "\":" + cost;
            attention += (layer ? ",\"" : "\"") + std::to_string(layer) + "\":" + ((layer + 1U) % 4U == 0U ? "0.004" : "0.0026");
        }
        const auto plain = parse_costs(json + "}}]}", 8192U, q4.layers);
        const auto split = parse_costs(json + "}," + attention + "}}]}", 8192U, q4.layers);
        const auto model = strix::qwen_pp::stage_cost_model(plain, q4, 4U, 2048U);
        require(model.layers.size() == 40U && model.layers[0].ms_per_row == 0.0087 && model.layers[39].ms_per_row == 0.0064);
        require(model.tail_ms == 0.01 * 2048.0 && model.hop_latency_ms == 1.5 && model.hop_ms_per_row == 0.004 &&
                model.step_fixed_ms == 0.0 && model.layers[3].first_half_row_share == 0.5);
        LegalCuts half{};
        for (std::uint32_t layer = 1; layer < 40U; ++layer) half[layer] = layer % 2U == 1U;
        require(!strix::qwen_pp::stage_map_half_cuts(&plain, half));        // no measured split: whole cuts only
        require(!strix::qwen_pp::stage_map_half_cuts(nullptr, half));
        // The shared stage executor runs whole-layer stages (an explicit 0,6,12,19.5,.. map is refused at its first
        // stage step), so the adapter offers no half cut and the default map stays whole-layer until it does.
        const auto halves = strix::qwen_pp::stage_map_half_cuts(&split, half);
        require(static_cast<bool>(halves) == strix::pair::stage_maps_run_half_cuts);
        if (halves) require(halves(3U) && !halves(4U) && !halves(40U) && !halves(1000U));
        const auto offered = [&half](std::uint32_t layer) { return layer < half.size() && half[layer]; };
        const auto split_model = strix::qwen_pp::stage_cost_model(split, q4, 4U, 2048U);
        require(std::fabs(split_model.layers[3].first_half_row_share - 0.004 / 0.0087) < 1e-12);
        const auto whole_map = strix::pair::default_stage_map(model, 8192U, 2048U, 3U, 4U, 2U, 4U);
        const auto split_whole = strix::pair::default_stage_map(split_model, 8192U, 2048U, 3U, 4U, 2U, 4U);
        const auto half_map = strix::pair::default_stage_map(split_model, 8192U, 2048U, 3U, 4U, 2U, 4U, offered);
        require(whole_map.virtual_stages() == 3U && half_map.virtual_stages() == 3U);
        for (const auto& cut : half_map.cuts) require(!cut.half || (strix::pair::stage_maps_run_half_cuts && half[cut.layer]));
        if (!strix::pair::stage_maps_run_half_cuts) require(half_map.cuts == split_whole.cuts && half_map.world == split_whole.world);
        // The half-cut search itself (for the executor that runs half cuts): legal cuts only, never slower.
        const auto searched = strix::pair::balance_map_wall_halves(split_model, 8192U, 2048U, 3U,
            [](std::uint32_t) { return true; }, offered, 4U, 2U);
        for (const auto& cut : searched.cuts) require(!cut.half || half[cut.layer]);
        require(strix::pair::stage_map_wall_ms(searched, split_model, 8192U, 2048U) <=
                strix::pair::stage_map_wall_ms(split_whole, split_model, 8192U, 2048U));
        expect_throw([&] { (void)strix::qwen_pp::stage_cost_model(plain, PairGeometry::flash_next(), 4U, 2048U); });
        std::cout << "calibrated stage map: whole " << whole_map.text() << " default " << half_map.text() << " half search "
                  << searched.text() << std::endl;
    }
    // Legal cuts stop at the model depth.
    struct Step { std::uint32_t layer; int op; };
    std::vector<Step> steps;
    for (std::uint32_t layer = 0; layer < 40U; ++layer) { steps.push_back({layer, 0}); steps.push_back({layer, 1}); }
    const auto legal = legal_cuts(steps, 0, 1, true, q4.layers);
    for (std::uint32_t layer = 1; layer < 40U; ++layer) require(legal[layer]);
    for (std::uint32_t layer = 40U; layer <= max_pair_layers; ++layer) require(!legal[layer]);
    require(!legal[0]);
    expect_throw([&] { (void)legal_cuts(steps, 0, 1, true, 65U); });
    // Default cut: Flash Next keeps the measured 23; 40 layers take their measured even cut 20 (the two-node
    // receipt); the explicit 19 (the earlier scaled default round(23 x 40 / 48)) stays available as the opt-out.
    LegalCuts all{}; all.fill(true);
    require(default_cut(all) == 23U && default_cut(all, flash) == 23U && parse_cut(nullptr, all) == 23U);
    require(default_cut(legal, q4) == 20U && parse_cut(nullptr, legal, q4) == 20U);
    require(parse_cut("19", legal, q4) == 19U && parse_cut("20", legal, q4) == 20U);
    require(default_cut_is_measured(flash) && !default_cut_is_measured(q4));
    require(default_whole_cut_is_measured(flash) && default_whole_cut_is_measured(q4) &&
            !default_whole_cut_is_measured(PairGeometry::of(32U, 2048U, 4U)));
    {
        // The measured 40-layer default never turns into a half cut (that is a Flash Next measurement).
        LegalCuts half{}; half.fill(true);
        require(resolve_stage_cut(nullptr, legal, half, true, q4) == strix::pair::StageCut(20U));
        require(resolve_stage_cut("19", legal, half, true, q4) == strix::pair::StageCut(19U));
        auto gap = legal; gap[20] = false;
        require(default_cut(gap, q4) == 19U); // nearest, ties to the lower layer
        gap[19] = false; require(default_cut(gap, q4) == 21U);
        // Another depth keeps the scaled rule: 32 layers -> round(23 x 32 / 48) = 15.
        require(default_cut(all, PairGeometry::of(32U, 2048U, 4U)) == 15U);
        LegalCuts none{};
        expect_throw([&] { (void)default_cut(none, q4); });
    }
    require(parse_cut("39", legal, q4) == 39U);
    for (const char* bad : {"40", "47", "0"}) expect_throw([&] { (void)parse_cut(bad, legal, q4); });
    expect_throw([&] { (void)parse_cut("40", all, q4); }); // depth bound even when the table says legal
    require(parse_stage_cut("39.5", legal, legal, q4) == strix::pair::StageCut(39U, true));
    expect_throw([&] { (void)parse_stage_cut("40.5", all, all, q4); });
    require(resolve_stage_cut(nullptr, legal, legal, true, q4) == strix::pair::StageCut(20U, false)); // half cut: Flash Next only
    require(resolve_stage_cut(nullptr, legal, legal, false, q4) == strix::pair::StageCut(20U, false));
    require(resolve_stage_cut(nullptr, all, all, true) == strix::pair::StageCut(23U, true));
    // Cost files: one entry per model layer.
    const auto costs_json = [](unsigned layers, bool attention) {
        std::string body = "{";
        for (unsigned layer = 0; layer < layers; ++layer) body += (layer ? "," : "") + ('"' + std::to_string(layer) + "\":1");
        body += '}';
        std::string front = "{";
        for (unsigned layer = 0; layer < layers; ++layer) front += (layer ? "," : "") + ('"' + std::to_string(layer) + "\":0.5");
        front += '}';
        return "{\"buckets\":[{\"context\":8192,\"layers\":" + body + (attention ? ",\"attention\":" + front : std::string()) +
               ",\"lm_head\":0}]}";
    };
    const auto q4_costs = parse_costs(costs_json(40U, true), 8192U, q4.layers);
    require(q4_costs.layers.size() == 40U && q4_costs.attention.size() == 40U && q4_costs.has_attention);
    const auto q4_cut = choose_cut(q4_costs, legal);
    require(q4_cut.cut >= 1U && q4_cut.cut < 40U && q4_cut.a > 0.0 && q4_cut.b > 0.0 && !q4_cut.half);
    expect_throw([&] { (void)parse_costs(costs_json(48U, false), 8192U, q4.layers); });
    expect_throw([&] { (void)parse_costs(costs_json(40U, false), 8192U); }); // Flash Next default depth
    require(parse_costs(costs_json(48U, false), 8192U).layers.size() == 48U);
    // Seam frames: the producer's row size travels in the header; a peer of another geometry refuses the frame.
    expect_throw([&] { (void)Pipe(0, 1, [](auto) {}, [](auto) {}, [] {}, 40U, {}, {}, {}, nullptr, q4); });
    for (const bool same : {true, false}) {
        Wire forward, backward;
        const auto abort = [&] { forward.stop(); backward.stop(); };
        Pipe producer(0, 1, [&](auto bytes) { forward.send(bytes); }, [&](auto bytes) { backward.receive(bytes); }, abort,
            19U, {}, {}, {}, nullptr, q4);
        Pipe consumer(1, 1, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort,
            19U, {}, {}, {}, nullptr, same ? q4 : PairGeometry{40U, SeamGeometry::flash_next()});
        auto& sent = producer.acquire(0);
        sent.header[0] = Seam::magic; sent.header[1] = 0; sent.header[3] = 64; sent.header[4] = 19; sent.header[41] = 1;
        sent.header[seam_row_bytes_slot] = q4.seam.row_bytes();
        sent.bytes.assign(64U * q4.seam.row_bytes(), std::byte{11}); producer.release(0);
        bool rejected = false;
        try {
            auto& received = consumer.acquire(0);
            require(received.payload.size() == 64U * 20496U);
            consumer.release(0); consumer.finish(1); producer.finish(1);
        } catch (const std::exception&) { rejected = true; }
        require(rejected == !same);
    }
}
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--route-mode-only") {
            route_mode_checks(); return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--policy-inspection-only") {
            policy_inspection_checks(); return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--device-checked-only") {
            device_checked_piece_checks(); return 0;
        }
        route_mode_checks(); policy_inspection_checks();
        stage_driver_checks(); balance_checks(); fixed_tile_route_checks(); geometry_checks(); half_cut_checks(); route_checks(); pipeline_cost_checks(); frame_schedule_checks(); chunk_checks(); blocked_send_overlap_checks(); crc_checks(); fault_checks(); routed_piece_checks(); stage_checks(); crc_fold_checks(); device_checked_piece_checks(); timeline_checks(); copy_rows_checks();
        Wire forward, backward;
        std::mutex received_mutex; std::condition_variable received_cv; std::uint64_t received_chunks = 0;
        const auto abort = [&] { forward.stop(); backward.stop(); };
        strix::qwen_pp::Pipe producer(0, 7, [&](auto bytes) { forward.send(bytes); }, [&](auto bytes) { backward.receive(bytes); }, abort);
        strix::qwen_pp::Pipe consumer(1, 7, [&](auto bytes) { backward.send(bytes); }, [&](auto bytes) { forward.receive(bytes); }, abort, 24,
            [&] { return std::make_shared<MockStaging>(received_mutex, received_cv, received_chunks); });
        std::exception_ptr producer_error;
        std::array<const void*, 2> addresses{};
        std::mutex observed_mutex;
        std::condition_variable observed_cv;
        std::uint64_t submitted = 0;
        std::thread stage_a([&] {
            try {
                for (std::uint64_t sequence = 0; sequence < 7U; ++sequence) {
                    auto& frame = producer.acquire(sequence);
                    const auto slot = static_cast<std::size_t>(sequence % 2U);
                    if (sequence < 2U) addresses[slot] = &frame;
                    else require(addresses[slot] == &frame);
                    const auto rows = static_cast<std::size_t>(sequence + 1U);
                    frame.header[0] = strix::qwen_pp::Seam::magic; frame.header[1] = sequence;
                    frame.header[41] = 7U; frame.header[strix::qwen_pp::seam_row_bytes_slot] = 25616U;
                    frame.header[2] = sequence * 16U; frame.header[3] = rows; frame.header[4] = 24U;
                    frame.bytes.assign(rows * strix::qwen_pp::SeamGeometry::flash_next().row_bytes(), static_cast<std::byte>(sequence));
                    producer.release(sequence);
                    { std::lock_guard lock(observed_mutex); submitted = sequence + 1U; observed_cv.notify_all(); }
                }
                producer.finish(7);
            } catch (...) { producer_error = std::current_exception(); abort(); }
        });
        std::size_t total_bytes = 0;
        try {
            for (std::uint64_t sequence = 0; sequence < 7U; ++sequence) {
                auto& frame = consumer.acquire(sequence);
                if (sequence == 0U) {
                    std::unique_lock lock(observed_mutex);
                    require(observed_cv.wait_for(lock, std::chrono::seconds(5), [&] { return submitted == 2U; }));
                    {
                        std::unique_lock received_lock(received_mutex);
                        require(received_cv.wait_for(received_lock, std::chrono::seconds(5), [&] { return received_chunks == 2U; }));
                    }
                    // Stage A has completed the next chunk while stage B owns chunk 0.
                    // Slot 0 cannot be acquired for chunk 2 before this consumer releases it.
                    require(submitted == 2U);
                }
                require(frame.header[1] == sequence);
                require(frame.payload.size() == static_cast<std::size_t>(sequence + 1U) * strix::qwen_pp::SeamGeometry::flash_next().row_bytes());
                require(std::all_of(frame.payload.begin(), frame.payload.end(), [&](auto value) { return value == static_cast<std::byte>(sequence); }));
                total_bytes += frame.payload.size();
                consumer.release(sequence);
            }
            consumer.finish(7);
        } catch (...) { abort(); stage_a.join(); throw; }
        stage_a.join();
        if (producer_error) std::rethrow_exception(producer_error);
        require(total_bytes == 28U * strix::qwen_pp::SeamGeometry::flash_next().row_bytes());
        std::cout << "PASS: chunk policy/transfer schema, blocked-send overlap, cut/model/bucket validation, multi-piece CRC/corruption/cut drift, H2D lookahead before B release, 7 ordered chunks, 2 slots per rank, consumer acknowledgement before reuse, " << total_bytes << " seam bytes\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
