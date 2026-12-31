#include "core/sha256.hpp"
#include "strix/exec/layer_span_prefill.hpp"
#include "strix/ds41_tier_order.hpp"
#include "strix/glm_tier_order.hpp"
#include "strix/model_description.hpp"
#include "strix/nemochonk_tier_order.hpp"
#include "strix/tier/hint_prior.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace strix::tier;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("runtime tier plan test failed");
}
template <class F> void rejects(F run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid tier plan");
}

struct ScopedEnv {
    std::string name;
    explicit ScopedEnv(std::string key, const char* value) : name(std::move(key)) { set(value); }
    ~ScopedEnv() { set(nullptr); }
    void set(const char* value) {
#ifdef _WIN32
        (void)_putenv_s(name.c_str(), value ? value : "");
#else
        if (value) (void)::setenv(name.c_str(), value, 1);
        else (void)::unsetenv(name.c_str());
#endif
    }
};
static void transport_policy_tests() {
    const auto parse_policy = [](const std::string& fields) {
        return resolve(strix::model_description::parse("[tierstream.policy]\n" + fields + "\n"));
    };
    const auto base = parse_policy("");
    require(!base.heat_half_life_decode && !base.heat_half_life_prefill && !base.hysteresis_ratio &&
            !base.landing_deadline_margin && !base.topic_shift_threshold);
    const auto empty = strix::model_description::parse("");
    for (auto field : {&TierPolicy::heat_half_life_decode, &TierPolicy::heat_half_life_prefill}) {
        TierPolicy defaults;
        defaults.*field = 0U;
        rejects([&] { (void)resolve(empty, {}, defaults); });
        defaults.*field = 1U;
        (void)resolve(empty, {}, defaults);
    }
    for (auto field : {&TierPolicy::hysteresis_ratio, &TierPolicy::landing_deadline_margin,
                       &TierPolicy::topic_shift_threshold}) {
        TierPolicy defaults;
        for (float value : {-0.1f, 1.1f, std::nanf(""), std::numeric_limits<float>::infinity()}) {
            defaults.*field = value;
            rejects([&] { (void)resolve(empty, {}, defaults); });
        }
        for (float value : {0.0f, 1.0f}) {
            defaults.*field = value;
            (void)resolve(empty, {}, defaults);
        }
    }
    const auto hints = parse_policy(R"(
heat_half_life_decode = 64
heat_half_life_prefill = 8
hysteresis_ratio = 0.125
landing_deadline_margin = 0.25
topic_shift_threshold = 0.5
)");
    require(hints.heat_half_life_decode == 64U && hints.heat_half_life_prefill == 8U &&
            hints.hysteresis_ratio == 0.125f && hints.landing_deadline_margin == 0.25f &&
            hints.topic_shift_threshold == 0.5f);
    require(describe(hints).find("heat_half_life_decode=64") != std::string::npos);
    for (const auto* field : {"heat_half_life_decode = 0", "heat_half_life_prefill = 1.5",
                              "hysteresis_ratio = -1", "landing_deadline_margin = 1.1",
                              "topic_shift_threshold = true"})
        rejects([&] { (void)parse_policy(field); });
}

static void layer_budget_tests() {
    LayerBudget layers[] = {{5, 3, 1, 6, 0}, {3, 0, 2, 6, 1}, {1, 0, 0, 4, 100}};
    require(rebalance(layers, 9, 0.1) == Keys{4, 3, 2});
    require(rebalance(layers, 9, 0.1, 20) == Keys{3, 2, 4});
    rejects([&] { (void)rebalance(layers, 8, 0.1); });
    layers[0].pins = 6;
    rejects([&] { (void)rebalance(layers, 9, 0.1); });

    LayerBudget pair[] = {{2, 0, 0, 4, 100}, {2, 0, 0, 4, 155}};
    require(rebalance(pair, 4, 0.1) == Keys{2, 2});
    pair[1].missed_bytes_per_pass = 180;
    require(rebalance(pair, 4, 0.1) == Keys{1, 3});
    pair[0].slots = 1;
    pair[1].slots = 3;
    for (double pressure : {180., 149., 151., 145.}) {
        pair[1].missed_bytes_per_pass = pressure;
        require(rebalance(pair, 4, 0.1, 10) == Keys{1, 3});
    }
}

static void shift_and_landing_tests() {
    TopicShift shift;
    require(shift.observe(Keys{10, 0}, 0.5) == 1);
    require(shift.observe(Keys{90, 10}, 0.5) == 1);
    require(shift.observe(Keys{0, 0}, 0.5) == 1);
    require(shift.observe(Keys{0, 10}, 0.5) > 1.8);
    require(shift.observe(Keys{10, 0}, 0.5) == 1);
    require(shift.observe(Keys{20, 0}, 0.5) == 1);
    require(shift.observe(Keys{0, 10}, 0.5) == 2);
    rejects([&] { (void)shift.observe(Keys{1}, 0.5); });

    const auto score = [](Landing read) { return landing_priority(read, 0.5, 0.25); };
    require(score({0.5, 6, 8, 10}) == 5);
    require(score({1, 1, 8, 4}) == 4);
    require(!score({0.49, 1, 8, 100}));
    require(!score({1, 7, 8, 100}));
    require(!score({1, 9, 8, 100}));
    require(!score({1, 1, 8, 0}));
}

static void prompt_feedback_tests() {
    using Ids = std::vector<std::int32_t>;
    const Keys cold{0, 0, 0, 0}, hot{2, 2, 2, 2}, sample{1, 2, 2, 2};
    PromptFeedback loop;
    loop.configure({}, 2, 4, 2);
    Ids ids{1, 2};
    const Ids mru{3};
    strix::exec::SpanJob job;
    job.active = {0, 2, 3};
    job.hot = {{1, 0, 4}, {1, 2, 1}};
    require(loop.step(0, cold, 0, 100) == 1 && loop.step(1, hot, 100, 200) == 1);
    require(loop.allocation().empty());
    require(job.prompt_keep(loop, 1, 2, mru, 2, true) == job.keep_ranked(mru, 4));
    require(job.prompt_keep(loop, 1, 2, mru, 2, false) == job.keep(mru, 1));
    loop.land(ids, sample, 1, 500, 10, 1);
    require(ids == Ids({1, 2}));

    TierPolicy p;
    p.hysteresis_ratio = 0.1f;
    p.topic_shift_threshold = 0.5f;
    p.landing_deadline_margin = 0.25f;
    p.heat_half_life_prefill = 1;
    loop.configure(p, 2, 4, 2);
    const auto* slots = loop.allocation().data();
    const auto capacity = ids.capacity();
    require(loop.step(0, hot, 0, 100) == 1);
    loop.land(ids, sample, 1, 500, 10, 1); // no measured interval yet
    require(ids.size() == 2);
    require(loop.step(1, cold, 100, 200) == 1);
    require(slots[0] == 1 && slots[1] == 1);
    require(loop.step(0, hot, 0, 300) == 1);
    require(slots[0] == 0 && slots[1] == 2);
    require(loop.step(1, hot, 100, 400) == 2);
    require(job.prompt_keep(loop, 1, 2, mru, 2, true) == Ids({3, 2, 0}));
    require(job.hot.front().score == 0.75);
    loop.land(ids, sample, 1, 40, 0, 1);
    require(ids == Ids{2});
    loop.land(ids, sample, 1, 40, 1, 1);
    require(ids.empty());
    for (unsigned i = 0; i < 4096; ++i) {
        loop.step(0, {}, 0, 500);
        require(loop.step(1, hot, 100, 600) == 1);
        ids.assign({1, 2});
        loop.land(ids, sample, 1, 40, 2, 2);
        require(ids.size() == 1 && ids.front() == 2);
        require(loop.allocation().data() == slots && ids.capacity() == capacity);
    }
}

int main(int argc, char** argv) {
    prompt_feedback_tests();
    transport_policy_tests();
    layer_budget_tests();
    shift_and_landing_tests();
    require(argc == 2);
    const auto& ds = strix::ds41::tier_profile();
    require(ds.guard_layers == Keys{0, 1, 13, 14} && ds.layer_weights.at(15) == 100);
    auto hybrid = profile(strix::model_description::load(argv[1]));
    require(hybrid.moe_layers.size() == 36 && hybrid.moe_layers.front() == 5 && hybrid.moe_layers.back() == 86 &&
            hybrid.units.size() == 37);
    auto p = profile(strix::model_description::parse(R"(
[extras]
engram_layer_ids = [0,1]
[tierstream]
units_per_layer = [2,3,1]
layer_weights = [1,2,1]
fixed_experts = [[1,2]]
pin_experts = [[0,1]]
fixed_layers = [2]
)"));
    require(p.fixed == Keys{1, 4, 5} && p.guard_layers == Keys{0, 1});
    Options opts;
    require(opts.parse_flag("--pin-experts", "1:0,1:2"));
    require(fixed_keys(p, opts) == Keys{1, 2, 4, 5});
    require(opts.parse_flag("--vram-total-gib", "1.5") && opts.vram_total_gib == 1.5);
    rejects([&] { opts.parse_flag("--ram-total-gib", "1x"); });
    require(order(Keys{3, 3}, p.units, p.layer_weights, 4, 1, p.fixed) == Keys{1, 4, 5, 3, 2, 0});
    rejects([&] { order({}, p.units, {}, 2, 1, p.fixed); });
    const std::string path = "runtime-tier-test.seed";
    Keys keys{5, 0, 3};
    std::ofstream(path) << encode_seed(keys, p.units, "abc");
    require(read_seed(path, p.units, "abc") == keys);
    rejects([&] { read_seed(path, p.units, "def"); });
    rejects([&] { read_seed(path, Keys{2, 2, 2}, "abc"); });
    std::ofstream(path) << "ds41-residency-v1 sha256=abc layers=2 experts=3 n=3\n5 0 3\n";
    Keys units{3, 3};
    require(read_seed(path, units, "abc") == keys);
    std::ofstream(path) << encode_seed(keys, units, "abc");
    require(read_seed(path, units, "abc") == keys);
    std::ofstream(path) << "ds41-residency-v1 sha256=abc layers=2 experts=3 n=3\n5 0\n";
    rejects([&] { read_seed(path, units, "abc"); });
    std::ofstream(path) << "# seq 0\n0:0,1\n# seq 1\n1:2,2,1\n";
    require(seed_from_routes(path, "2:0", 2, 3) == Keys{5, 4, 0, 1, 2, 3});
    Heat heat{7, 0, 0, UINT64_MAX, 0, 7}, loaded;
    std::ofstream(path) << encode_seed(keys, units, "abc", heat);
    require(read_seed(path, units, "abc", &loaded) == Keys{3, 5, 0} && loaded == heat);
    heat[2] = 8; // observed but no longer resident
    std::ofstream(path) << encode_seed(keys, units, "abc", heat);
    require(read_seed(path, units, "abc") == Keys{3, 2, 5, 0});
    require(order(Keys{5, 4, 3, 0}, units, Keys{165, 100}, 2, 2, {}, true) == Keys{5, 4, 3, 0, 1, 2});
    std::ofstream(path) << "tierstream/residency-v2 sha256=abc layers=2 units_per_layer=3,3 n=2\n1:2 0:1\n";
    require(read_seed(path, units, "abc") == Keys{5, 1});
    std::ofstream(path) << "residency-v2 sha256=abc layers=2 units_per_layer=3,3 n=1\n1:2:18446744073709551616\n";
    rejects([&] { read_seed(path, units, "abc"); });
    std::filesystem::remove(path);
    Protection protection;
    protection.assign(Keys{1, 2}, 3);
    const int temporary[]{2, 0};
    auto keep = [](int, int, const int* ids, int n) { return Keys(ids, ids + n); };
    require(protection.apply(keep, 0, 0, temporary, 2) == Keys{1, 2, 0});
    require(protection.apply(keep, 0, 0, nullptr, 0) == Keys{1, 2});
    Slice left{4, 0, 2}, right{4, 2, 2};
    Keys seed{7, 4, 2, 1};
    require(left.local(seed) == Keys{2, 1} && right.local(seed) == Keys{3, 0});
    require(right.global(right.local(seed)) == Keys{7, 2});
    require(order(right.local(seed), Keys{2, 2}, Keys{1, 2}, 2, 0).front() == 3);

    // ---- TierPolicy: unknown keys ----
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nunknown_key = 1\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy.winpf]\nunknown_winpf = true\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream]\npolicy = 42\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nwinpf = 42\n")); });

    // ---- TierPolicy: ranges & types ----
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nevict = \"fifo\"\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nseed = \"manual\"\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\ndisk_queue = \"fast\"\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\ndisk_queue = 0\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\ndisk_queue = 65\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nlandings_per_lookahead = -1\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nlandings_per_lookahead = 4097\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nlanding_ttl = 1025\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nclean_copies = 4097\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nbank_keep = 3\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy]\nwb_defer = 1\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy.winpf]\nprior = \"\"\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy.winpf]\nprior_layers = 65\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy.winpf]\nprior_pmin = -0.01\n")); });
    rejects([] { (void)resolve(strix::model_description::parse("[tierstream.policy.winpf]\nprior_pmin = 1.01\n")); });
    rejects([] {
        Overrides bad;
        bad.bank_keep = 3;
        (void)resolve(strix::model_description::parse(""), bad);
    });
    rejects([] {
        Overrides bad;
        bad.disk_queue = std::optional<unsigned>(0U);
        (void)resolve(strix::model_description::parse(""), bad);
    });
    {
        ScopedEnv bad_env("STRIX_TIERSTREAM_BANK_KEEP", "9");
        rejects([] { (void)resolve(strix::model_description::parse("")); });
    }

    // ---- TierPolicy: precedence (default < TOML < env < CLI) ----
    {
        TierPolicy custom_default;
        custom_default.evict = Evict::lru;
        custom_default.seed = SeedMode::none;
        custom_default.landings_per_lookahead = 8;
        custom_default.landing_ttl = 2;
        custom_default.disk_queue = 4U;
        custom_default.clean_copies = 1;
        custom_default.bank_keep = 1;
        custom_default.wb_defer = false;
        custom_default.wb_stream = false;
        custom_default.winpf.enable = false;
        custom_default.winpf.prior_layers = 2;
        custom_default.winpf.prior_pmin = 0.5f;

        // 1. Default alone (empty TOML)
        const auto empty_model = strix::model_description::parse("");
        require(resolve(empty_model, {}, custom_default) == custom_default);

        // 2. TOML overrides default (unmentioned fields stay at default)
        const auto toml_model = strix::model_description::parse(R"(
[tierstream.policy]
evict = "scored"
seed = "auto"
landings_per_lookahead = 16
disk_queue = 12
wb_defer = true

[tierstream.policy.winpf]
enable = true
prior = "model.prior"
prior_layers = 5
prior_pmin = 0.8
)");
        const auto from_toml = resolve(toml_model, {}, custom_default);
        require(from_toml.evict == Evict::scored);
        require(from_toml.seed == SeedMode::auto_);
        require(from_toml.landings_per_lookahead == 16U);
        require(from_toml.landing_ttl == 2U); // inherited from custom_default
        require(from_toml.disk_queue == std::optional<unsigned>(12U));
        require(from_toml.clean_copies == 1U); // inherited from custom_default
        require(from_toml.bank_keep == 1U);
        require(from_toml.wb_defer == true);
        require(from_toml.wb_stream == false); // inherited from custom_default
        require(from_toml.winpf.enable == true);
        require(from_toml.winpf.prior == "model.prior");
        require(from_toml.winpf.prior_layers == 5U);
        require(std::fabs(from_toml.winpf.prior_pmin - 0.8f) < 1e-6f);

        // 3. Env overrides TOML
        ScopedEnv e_evict("STRIX_TIERSTREAM_EVICT", "auto");
        ScopedEnv e_dq("STRIX_TIERSTREAM_DISK_QUEUE", "18");
        ScopedEnv e_ttl("STRIX_TIERSTREAM_LANDING_TTL", "6");
        ScopedEnv e_wbs("STRIX_TIERSTREAM_WB_STREAM", "true");
        ScopedEnv e_pmin("STRIX_TIERSTREAM_WINPF_PRIOR_PMIN", "0.65");
        const auto from_env = resolve(toml_model, {}, custom_default);
        require(from_env.evict == Evict::auto_);
        require(from_env.disk_queue == std::optional<unsigned>(18U));
        require(from_env.landing_ttl == 6U);
        require(from_env.wb_stream == true);
        require(std::fabs(from_env.winpf.prior_pmin - 0.65f) < 1e-6f);
        require(from_env.landings_per_lookahead == 16U); // TOML still beats default

        // 4. CLI overrides env and TOML (including explicit "auto" for disk_queue)
        Overrides cli;
        cli.evict = Evict::lru;
        cli.disk_queue = std::optional<unsigned>(std::nullopt); // explicit auto
        cli.landing_ttl = 3U;
        cli.wb_defer = false;
        cli.winpf.prior_pmin = 0.9f;
        const auto from_cli = resolve(toml_model, cli, custom_default);
        require(from_cli.evict == Evict::lru);
        require(!from_cli.disk_queue.has_value());
        require(from_cli.landing_ttl == 3U);
        require(from_cli.wb_defer == false);
        require(from_cli.wb_stream == true); // still from env
        require(std::fabs(from_cli.winpf.prior_pmin - 0.9f) < 1e-6f);
        require(!describe(from_cli).empty());
    }

    // ---- Field-for-field identity for DS41, NemoChonk, and GLM ----
    {
        const auto ds_pol = strix::ds41::tier_policy();
        require(ds_pol.evict == Evict::auto_);
        require(ds_pol.seed == SeedMode::auto_);
        require(ds_pol.landings_per_lookahead == 32U);
        require(ds_pol.landing_ttl == 4U);
        require(!ds_pol.disk_queue.has_value());
        require(ds_pol.clean_copies == 0U);
        require(ds_pol.bank_keep == 2U);
        require(ds_pol.wb_defer == true);
        require(ds_pol.wb_stream == true);
        require(ds_pol.winpf.enable == false);
        require(ds_pol.winpf.prior == "none");
        require(ds_pol.winpf.prior_layers == 5U);
        require(std::fabs(ds_pol.winpf.prior_pmin - 0.7f) < 1e-6f);

        const auto nc_pol = strix::nemochonk::tier_policy();
        require(nc_pol.evict == Evict::scored);
        require(nc_pol.seed == SeedMode::auto_);
        require(nc_pol.landings_per_lookahead == 16U);
        require(nc_pol.landing_ttl == 4U);
        require(!nc_pol.disk_queue.has_value());
        require(nc_pol.clean_copies == 0U);
        require(nc_pol.bank_keep == 2U);
        require(nc_pol.wb_defer == true);
        require(nc_pol.wb_stream == true);
        require(nc_pol.winpf.enable == false);
        require(nc_pol.winpf.prior == "none");
        require(nc_pol.winpf.prior_layers == 4U);
        require(std::fabs(nc_pol.winpf.prior_pmin - 0.7f) < 1e-6f);

        const auto& nc_prof = strix::nemochonk::tier_profile();
        require(nc_prof.layer_weights.size() == 37U);
        require(nc_prof.layer_weights[0] == 165U && nc_prof.layer_weights[1] == 165U);
        require(nc_prof.layer_weights[2] == 130U && nc_prof.layer_weights[9] == 130U);
        require(nc_prof.layer_weights[10] == 100U && nc_prof.layer_weights[31] == 100U);
        require(nc_prof.layer_weights[32] == 115U && nc_prof.layer_weights[35] == 115U);
        require(nc_prof.layer_weights[36] == 170U);

        const auto glm_pol = strix::glm::tier_policy();
        require(glm_pol.evict == Evict::auto_);
        require(glm_pol.seed == SeedMode::auto_);
        require(glm_pol.landings_per_lookahead == 0U);
        require(glm_pol.landing_ttl == 0U);
        require(!glm_pol.disk_queue.has_value());
        require(glm_pol.clean_copies == 0U);
        require(glm_pol.bank_keep == 0U);
        require(glm_pol.wb_defer == true);
        require(glm_pol.wb_stream == true);

#if __has_include(<tierstream/ts.h>)
        // Verify apply(policy, ts_options) produces field-for-field identical ts_options.
        auto make_base = [] {
            ts_options o{};
            o.struct_size = sizeof(o);
            o.dg_wb_defer = 1;
            o.dg_wb_stream = 1;
            return o;
        };
        // NemoChonk discrete default
        ts_options nc_expected = make_base();
        nc_expected.policy = TS_POLICY_SCORED;
        nc_expected.dg_inclusive_blocks = 0;
#ifdef TS_DG_BANK_KEEP
        nc_expected.dg_bank_keep = 2;
#endif
#ifdef TS_DG_DISK_QUEUE_AUTO
        nc_expected.dg_disk_queue = TS_DG_DISK_QUEUE_AUTO;
#endif
        nc_expected.dg_landing_blocks = 16;
        nc_expected.dg_landing_ttl = 4;

        ts_options nc_actual = make_base();
        nc_actual.dg_landing_blocks = 16;
        apply(nc_pol, nc_actual);
        require(nc_actual.policy == nc_expected.policy);
        require(nc_actual.dg_inclusive_blocks == nc_expected.dg_inclusive_blocks);
        require(nc_actual.dg_bank_keep == nc_expected.dg_bank_keep);
        require(nc_actual.dg_disk_queue == nc_expected.dg_disk_queue);
        require(nc_actual.dg_wb_defer == nc_expected.dg_wb_defer);
        require(nc_actual.dg_wb_stream == nc_expected.dg_wb_stream);
        require(nc_actual.dg_landing_ttl == nc_expected.dg_landing_ttl);

        // When dg_landing_blocks == 0, apply must leave dg_landing_ttl == 0.
        ts_options no_land = make_base();
        no_land.dg_landing_blocks = 0;
        no_land.dg_landing_ttl = 0;
        apply(ds_pol, no_land);
        require(no_land.dg_landing_ttl == 0U);
#if defined(TS_DG_AUTO_EVICT)
        require(no_land.policy == TS_POLICY_SCORED_AUTO);
#else
        require(no_land.policy == TS_POLICY_SCORED);
#endif
#endif
    }

    // ---- Changing a TOML weight updates NemoChonk's tier plan ----
    {
        std::ifstream in(argv[1]);
        require(bool(in));
        std::string toml_text{std::istreambuf_iterator<char>(in), {}};
        const auto base_profile = profile(strix::model_description::parse(toml_text));
        const unsigned resident = 2000;
        const unsigned pinned = 4000;
        const auto base_order = order({}, base_profile.units, base_profile.layer_weights, resident, pinned);

        // Boost bank 10 weight (first 100 in layer_weights) from 100 to 500 in TOML text.
        const std::string needle = "    100, 100, 100, 100, 100, 100, 100, 100, 100, 100,";
        const auto pos = toml_text.find(needle);
        require(pos != std::string::npos);
        std::string modified_text = toml_text;
        modified_text.replace(pos, needle.size(), "    500, 100, 100, 100, 100, 100, 100, 100, 100, 100,");
        const auto mod_profile = profile(strix::model_description::parse(modified_text));
        require(mod_profile.layer_weights[10] == 500U);
        const auto mod_order = order({}, mod_profile.units, mod_profile.layer_weights, resident, pinned);
        require(mod_order != base_order);

        auto count_bank10_residents = [&](const Keys& ord) {
            unsigned count = 0;
            const unsigned lo = 10U * 512U;
            const unsigned hi = 11U * 512U;
            for (unsigned i = 0; i < resident; ++i)
                if (ord[i] >= lo && ord[i] < hi) ++count;
            return count;
        };
        require(count_bank10_residents(mod_order) > count_bank10_residents(base_order));
    }

    // ---- PR-3: atomic_write_file & TSHPRIO1 hint-prior writer/validator ----
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "strix_pr3_runtime_tier_tests";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir);

        // 1. Atomic write creates, overwrites, and leaves no .tmp files.
        const fs::path seed_file = tmp_dir / "auto.residency";
        atomic_write_file(seed_file.string(), "first-payload");
        atomic_write_file(seed_file.string(), "second-payload");
        {
            std::ifstream in(seed_file, std::ios::binary);
            std::string got{std::istreambuf_iterator<char>(in), {}};
            require(got == "second-payload");
        }
        unsigned entry_count = 0;
        for (const auto& entry : fs::directory_iterator(tmp_dir)) {
            ++entry_count;
            require(entry.path().filename().string().find(".tmp.") == std::string::npos);
        }
        require(entry_count == 1U);
        rejects([] { atomic_write_file("", "bad"); });

        // 2. HintPriorRecorder captures (token, layer, experts) -> TSHPRIO1.
        HintPriorDescriptor desc;
        for (std::uint32_t g = 0; g < 4U; ++g) {
            HintPriorLayer layer;
            layer.index = g;
            layer.n_units = 512U;
            layer.unit_bytes = 11698176ULL;
            layer.parts.push_back(HintPriorPart{0ULL, 11698176ULL, 11698176ULL});
            desc.gated_layers.push_back(std::move(layer));
        }

        HintPriorRecorder recorder(2U, {512U, 512U, 512U, 512U});
        const std::uint32_t obs_a[] = {7U, 42U, 7U};  // duplicate 7 deduplicated within obs
        const std::uint32_t obs_b[] = {7U, 99U};
        const std::uint32_t obs_c[] = {13U, 21U};
        recorder.record(100, 0U, obs_a);
        recorder.record(100, 0U, obs_b);
        recorder.record(100, 1U, obs_c);
        recorder.record(200, 0U, obs_c);
        recorder.record(200, 3U, obs_a);  // layer >= prior_layers ignored
        require(recorder.symbol_count() == 2U);
        require(recorder.observation_count() == 4U);

        const auto blob = recorder.encode(desc, 4U, "strix/unit-test-prior");
        const auto summary = validate_hint_prior(blob, desc);
        require(summary.n_gated == 4U);
        require(summary.layers == 2U);
        require(summary.k == 4U);
        require(summary.symbols == 2U);
        require(summary.provenance == "strix/unit-test-prior");

        // Atomic write of TSHPRIO1 file.
        const fs::path prior_file = tmp_dir / "captured.prior";
        recorder.write_atomic(prior_file.string(), desc, 4U, "strix/unit-test-prior");
        {
            std::ifstream in(prior_file, std::ios::binary);
            std::vector<std::uint8_t> disk_bytes{std::istreambuf_iterator<char>(in), {}};
            require(disk_bytes == blob);
        }

        // 3. Reject altered checksum (flip 1 bit in SHA-256 trailer).
        {
            auto bad_sha = blob;
            bad_sha.back() ^= 0x01U;
            rejects([&] { (void)validate_hint_prior(bad_sha, desc); });
        }
        // 4. Reject altered payload byte (checksum mismatch).
        {
            auto bad_body = blob;
            bad_body[12] ^= 0x01U;
            rejects([&] { (void)validate_hint_prior(bad_body, desc); });
        }
        // 5. Reject bad magic & truncated buffer.
        {
            auto bad_magic = blob;
            bad_magic[0] = 'X';
            rejects([&] { (void)validate_hint_prior(bad_magic, desc); });
            rejects([&] {
                (void)validate_hint_prior(std::span<const std::uint8_t>(blob.data(), blob.size() - 1U), desc);
            });
        }
        // 6. Reject different descriptor (different unit_bytes, different offset, different n_units, different hash).
        {
            auto other_ub = desc;
            other_ub.gated_layers[0].unit_bytes += 4096ULL;
            rejects([&] { (void)validate_hint_prior(blob, other_ub); });

            auto other_off = desc;
            other_off.gated_layers[1].parts[0].offset = 4096ULL;
            rejects([&] { (void)validate_hint_prior(blob, other_off); });

            auto other_units = desc;
            other_units.gated_layers[0].n_units = 256U;
            rejects([&] { (void)validate_hint_prior(blob, other_units); });

            auto other_hash = desc;
            other_hash.gated_layers[0].hash.push_back(0xDEADBEEFCAFEBABEULL);
            rejects([&] { (void)validate_hint_prior(blob, other_hash); });
        }
        // 7. Reject non-ascending and duplicate symbols even with a valid SHA-256 checksum.
        {
            auto resign = [](std::vector<std::uint8_t>& buf) {
                strix::core::Sha256 sha;
                sha.update(buf.data(), buf.size() - 32U);
                const auto d = sha.finish();
                for (std::size_t i = 0; i < 32U; ++i) buf[buf.size() - 32U + i] = d[i];
            };
            const std::size_t per = 4U + 4U * 2U * 4U;  // 4 + 4 * (layers=2 * k=4)
            const std::size_t sym0_off = blob.size() - 32U - 2U * per;
            const std::size_t sym1_off = sym0_off + per;

            // Swap symbol 0 (100) and symbol 1 (200) -> descending order must be rejected.
            auto unsorted = blob;
            for (std::size_t b = 0; b < 4U; ++b)
                std::swap(unsorted[sym0_off + b], unsorted[sym1_off + b]);
            resign(unsorted);
            rejects([&] { (void)validate_hint_prior(unsorted, desc); });

            // Duplicate symbol (100, 100) -> must be rejected.
            auto dup = blob;
            for (std::size_t b = 0; b < 4U; ++b)
                dup[sym1_off + b] = dup[sym0_off + b];
            resign(dup);
            rejects([&] { (void)validate_hint_prior(dup, desc); });
        }

        // 8. Full precedence: defaults < TOML < platform_defaults < env < CLI (NemoChonk HIP, DS41 HIP, GLM profile).
        {
            // Invalid platform_defaults must be rejected just like CLI overrides.
            rejects([] {
                Overrides bad_plat;
                bad_plat.bank_keep = 3U;
                (void)strix::nemochonk::tier_policy({}, {}, bad_plat);
            });
            rejects([] {
                Overrides bad_plat;
                bad_plat.disk_queue = std::optional<unsigned>(0U);
                (void)strix::ds41::tier_policy({}, {}, bad_plat);
            });

            // NemoChonk HIP platform_defaults override TOML baseline (bank_keep=2, disk_queue="auto")
            // while unmentioned fields inherit from models/nemochonk_flash_422b.toml.
            Overrides nc_hip_plat{};
            nc_hip_plat.bank_keep = 0U;
            nc_hip_plat.disk_queue = std::optional<unsigned>(8U);
            const auto nc_hip = strix::nemochonk::tier_policy({}, {}, nc_hip_plat);
            require(nc_hip.bank_keep == 0U && nc_hip.disk_queue == std::optional<unsigned>(8U));
            require(nc_hip.evict == Evict::scored && nc_hip.landings_per_lookahead == 16U &&
                    nc_hip.landing_ttl == 4U && nc_hip.winpf.prior_layers == 4U);

            // DS41 HIP recipe platform_defaults override TOML baseline (evict="auto", disk_queue="auto",
            // bank_keep=2, clean_copies=0, landing_ttl=4) while unmentioned fields inherit from TOML.
            Overrides ds_hip_plat{};
            ds_hip_plat.evict = Evict::scored;
            ds_hip_plat.clean_copies = 2U;
            ds_hip_plat.bank_keep = 1U;
            ds_hip_plat.disk_queue = std::optional<unsigned>(4U);
            ds_hip_plat.landing_ttl = 5U;
            const auto ds_hip = strix::ds41::tier_policy({}, {}, ds_hip_plat);
            require(ds_hip.evict == Evict::scored && ds_hip.clean_copies == 2U && ds_hip.bank_keep == 1U &&
                    ds_hip.disk_queue == std::optional<unsigned>(4U) && ds_hip.landing_ttl == 5U);
            require(ds_hip.seed == SeedMode::auto_ && ds_hip.landings_per_lookahead == 32U &&
                    ds_hip.winpf.prior_layers == 5U);

            // GLM profile platform_defaults override models/glm-5.3-flash.toml (evict="auto").
            Overrides glm_prof_plat{};
            glm_prof_plat.evict = Evict::scored;
            const auto glm_prof = strix::glm::tier_policy({}, {}, glm_prof_plat);
            require(glm_prof.evict == Evict::scored && !glm_prof.disk_queue.has_value() &&
                    glm_prof.bank_keep == 0U);

            // Env overrides platform_defaults and TOML across NemoChonk, DS41, and GLM.
            {
                ScopedEnv e_evict("STRIX_TIERSTREAM_EVICT", "lru");
                ScopedEnv e_bk("STRIX_TIERSTREAM_BANK_KEEP", "1");
                ScopedEnv e_dq("STRIX_TIERSTREAM_DISK_QUEUE", "12");
                ScopedEnv e_ttl("STRIX_TIERSTREAM_LANDING_TTL", "7");
                ScopedEnv e_cc("STRIX_TIERSTREAM_CLEAN_COPIES", "4");
                const auto nc_env = strix::nemochonk::tier_policy({}, {}, nc_hip_plat);
                require(nc_env.evict == Evict::lru && nc_env.bank_keep == 1U &&
                        nc_env.disk_queue == std::optional<unsigned>(12U));
                const auto ds_env = strix::ds41::tier_policy({}, {}, ds_hip_plat);
                require(ds_env.evict == Evict::lru && ds_env.bank_keep == 1U &&
                        ds_env.disk_queue == std::optional<unsigned>(12U) &&
                        ds_env.landing_ttl == 7U && ds_env.clean_copies == 4U);
                const auto glm_env = strix::glm::tier_policy({}, {}, glm_prof_plat);
                require(glm_env.evict == Evict::lru && glm_env.disk_queue == std::optional<unsigned>(12U) &&
                        glm_env.landing_ttl == 7U);

                // Explicit CLI overrides env and platform_defaults, leaving unmentioned fields at env.
                Overrides cli{};
                cli.evict = Evict::scored;
                cli.disk_queue = std::optional<unsigned>(std::nullopt); // explicit auto
                const auto glm_cli = strix::glm::tier_policy(cli, {}, glm_prof_plat);
                require(glm_cli.evict == Evict::scored && !glm_cli.disk_queue.has_value() &&
                        glm_cli.landing_ttl == 7U);
            }

            // Explicit env "auto" overrides numeric platform_defaults.disk_queue.
            {
                ScopedEnv e_dq_auto("STRIX_TIERSTREAM_DISK_QUEUE", "auto");
                const auto nc_env_auto = strix::nemochonk::tier_policy({}, {}, nc_hip_plat);
                require(nc_env_auto.bank_keep == 0U && !nc_env_auto.disk_queue.has_value());
            }
        }

        fs::remove_all(tmp_dir, ec);
    }
}
