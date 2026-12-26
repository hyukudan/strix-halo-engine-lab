#include "glm/serve/glm_cohort_decoder.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Ids = std::vector<std::uint32_t>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> old;
    explicit ScopedEnvVar(std::string n) : name(std::move(n)) {
        if (const char* v = std::getenv(name.c_str())) old = v;
    }
    void set(const char* v) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }
    ~ScopedEnvVar() { set(old ? old->c_str() : nullptr); }
};

class FixedChainDrafter final : public strix::spec::ChainDrafter {
public:
    explicit FixedChainDrafter(Ids ids) : ids_(std::move(ids)) {}
    void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        const std::size_t n = std::min<std::size_t>(k, ids_.size());
        out.assign(ids_.begin(), ids_.begin() + static_cast<std::ptrdiff_t>(n));
    }
    void accept(std::span<const std::uint32_t>) override {}
private:
    Ids ids_;
};

void test_glm_suffix_tail_adapter() {
    using strix::glm::serve::extend_glm_suffix_tail;
    // Default flag must be off when STRIX_SPEC_SUFFIX_TAIL is unset.
    check(!strix::glm::serve::suffix_tail_enabled(), "GLM suffix_tail default must be off");
    check(!strix::glm::serve::miss_budget_enabled(), "GLM miss_budget default must be off");

    // 1. Empty chain -> 0 drafts added.
    {
        strix::spec::DualSam sam(Ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        Ids empty;
        check(extend_glm_suffix_tail(sam, empty, 16U) == 0U, "GLM empty chain must return 0");
    }

    // 2. Non-matching text -> 0 wasted suffix drafts.
    {
        strix::spec::DualSam sam(Ids{100, 101, 102, 103, 104, 105, 106, 107, 108, 109});
        Ids chain{1, 2, 3, 4, 5, 6, 7, 8};
        check(extend_glm_suffix_tail(sam, chain, 16U) == 0U, "GLM non-matching text must emit 0 drafts");
        check(chain.size() == 8U, "GLM non-matching chain must be unchanged");
    }

    // 3. Matching repeated context extends chain and respects max_total_rows.
    {
        const Ids anchor{1, 2, 3, 4, 5, 6, 7, 8};
        const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
        strix::spec::DualSam sam(history);
        std::array<double, 18> flat_costs{};
        flat_costs.fill(8.0);

        Ids chain = anchor;
        const unsigned added = extend_glm_suffix_tail(sam, chain, 11U, flat_costs, 0.5, 2.0, 0.5);
        check(added == 2U, "GLM max_total_rows=11 with 8-token chain (+1 anchor) allows at most 2 drafts");
        check(chain.size() == 10U && chain[8] == 9U && chain[9] == 10U, "GLM appended tokens mismatch");

        // Tight bound: max_total_rows == chain.size() + 1 -> 0 room.
        Ids full = anchor;
        check(extend_glm_suffix_tail(sam, full, 9U, flat_costs) == 0U, "GLM tight bound must emit 0");

        // Bound clamped to kSpecMaxVerifyRows (16).
        Ids wide = anchor;
        const unsigned added_wide = extend_glm_suffix_tail(sam, wide, 64U, flat_costs, 0.5, 2.0, 0.5);
        check(wide.size() + 1U <= strix::spec::kSpecMaxVerifyRows, "GLM must respect kSpecMaxVerifyRows");
        check(added_wide == 4U, "GLM wide bound should append all 4 matching tokens");
    }
}

void test_hy4_suffix_tail_adapter() {
    using strix::hy4::hipbind::rows::extend_hy4_suffix_tail;
    // PR-4: Hy4 suffix_tail defaults ON (rollback: STRIX_HY4_SPEC_SUFFIX_TAIL=0); miss_budget remains off.
    {
        ScopedEnvVar guard("STRIX_HY4_SPEC_SUFFIX_TAIL");
        guard.set(nullptr);
        check(strix::hy4::hipbind::rows::suffix_tail_enabled(), "Hy4 suffix_tail default must be on");
        check(!strix::hy4::hipbind::rows::miss_budget_enabled(), "Hy4 miss_budget default must be off");

        strix::hy4::hipbind::rows::SpecOptions opts;
        check(opts.suffix_tail, "Hy4 SpecOptions::suffix_tail default must be on");
        check(!opts.miss_budget, "Hy4 SpecOptions::miss_budget default must be off");

        guard.set("0");
        check(!strix::hy4::hipbind::rows::suffix_tail_enabled(), "STRIX_HY4_SPEC_SUFFIX_TAIL=0 must roll back Hy4 suffix_tail");
        strix::hy4::hipbind::rows::SpecOptions off_opts;
        check(!off_opts.suffix_tail, "Hy4 SpecOptions::suffix_tail must respect rollback flag");
    }

    // 1. Non-matching text -> 0 wasted suffix drafts.
    {
        strix::spec::DualSam sam(Ids{200, 201, 202, 203, 204, 205, 206, 207, 208});
        Ids chain{1, 2, 3, 4, 5, 6, 7, 8};
        check(extend_hy4_suffix_tail(sam, chain, 16U) == 0U, "Hy4 non-matching text must emit 0 drafts");
        check(chain.size() == 8U, "Hy4 non-matching chain must be unchanged");
    }

    // 2. Matching repeated context extends chain and respects max_total_rows.
    {
        const Ids anchor{1, 2, 3, 4, 5, 6, 7, 8};
        const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
        strix::spec::DualSam sam(history);
        std::array<double, 16> flat_ms{};
        flat_ms.fill(8.0);

        Ids chain = anchor;
        const unsigned added = extend_hy4_suffix_tail(sam, chain, 11U, flat_ms, 0.5, 2.0, 0.5);
        check(added == 2U, "Hy4 max_total_rows=11 with 8-token chain (+1 anchor) allows at most 2 drafts");
        check(chain.size() == 10U && chain[8] == 9U && chain[9] == 10U, "Hy4 appended tokens mismatch");

        // Tight bound: no room left.
        Ids full = anchor;
        check(extend_hy4_suffix_tail(sam, full, 9U, flat_ms) == 0U, "Hy4 tight bound must emit 0");

        // Upper clamp to kSpecMaxVerifyRows.
        Ids wide = anchor;
        const unsigned added_wide = extend_hy4_suffix_tail(sam, wide, 64U, flat_ms, 0.5, 2.0, 0.5);
        check(wide.size() + 1U <= strix::spec::kSpecMaxVerifyRows, "Hy4 must respect kSpecMaxVerifyRows");
        check(added_wide == 4U, "Hy4 wide bound should append all 4 matching tokens");
    }

    // 3. End-to-end BlockDrafter wiring via tune_drafter (extends neural chain on repeated code/JSON context,
    //    adds 0 on novel prose, and adds 0 when rolled back via suffix_tail=false).
    {
        const Ids repeated{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 99,
                           10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 98,
                           10, 11, 12, 13, 14, 15};
        strix::hy4::hipbind::rows::SpecOptions o;
        o.copy = false;
        o.max_rows = 8U;
        o.verify_ms = {10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 11.2, 11.4};
        o.chain_step_ms = 0.5;
        o.chain_flush_ms = 0.5;
        o.suffix_tail = true;

        strix::spec::BlockConfig cfg_on;
        cfg_on.max_block = o.max_rows;
        strix::hy4::hipbind::rows::tune_drafter(cfg_on, o);
        cfg_on.fixed_model_depth = 2U;
        FixedChainDrafter chain_on({16U, 17U});
        strix::spec::BlockDrafter drafter_on(cfg_on, &chain_on);
        strix::hy4::hipbind::rows::seed_drafter(drafter_on, o, std::array<double, 6>{0.9, 0.9, 0.5, 0.5, 0.5, 0.5});
        drafter_on.commit(repeated);
        const auto blk_on = drafter_on.next({.remaining = 32U, .max_rows = 8U, .context = repeated.size()});
        check(blk_on.ext == 2U && blk_on.suffix_tail >= 4U && blk_on.drafts.size() == blk_on.ext + blk_on.suffix_tail,
              "BlockDrafter with suffix_tail=true must append free suffix-copy tokens after neural chain");
        check(blk_on.drafts[0] == 16U && blk_on.drafts[1] == 17U &&
                  blk_on.drafts[2] == 18U && blk_on.drafts[3] == 19U,
              "BlockDrafter suffix-tail appended wrong continuation tokens");

        // Rollback: suffix_tail = false must not append any suffix-tail drafts.
        o.suffix_tail = false;
        strix::spec::BlockConfig cfg_off;
        cfg_off.max_block = o.max_rows;
        strix::hy4::hipbind::rows::tune_drafter(cfg_off, o);
        cfg_off.fixed_model_depth = 2U;
        FixedChainDrafter chain_off({16U, 17U});
        strix::spec::BlockDrafter drafter_off(cfg_off, &chain_off);
        strix::hy4::hipbind::rows::seed_drafter(drafter_off, o, std::array<double, 6>{0.9, 0.9, 0.5, 0.5, 0.5, 0.5});
        drafter_off.commit(repeated);
        const auto blk_off = drafter_off.next({.remaining = 32U, .max_rows = 8U, .context = repeated.size()});
        check(blk_off.ext == 2U && blk_off.suffix_tail == 0U && blk_off.drafts.size() == 2U,
              "BlockDrafter with suffix_tail=false must add zero suffix-tail drafts");

        // Novel prose: suffix_tail = true adds 0 drafts when nothing matches.
        o.suffix_tail = true;
        strix::spec::BlockConfig cfg_novel;
        cfg_novel.max_block = o.max_rows;
        strix::hy4::hipbind::rows::tune_drafter(cfg_novel, o);
        cfg_novel.fixed_model_depth = 2U;
        FixedChainDrafter chain_novel({501U, 502U});
        strix::spec::BlockDrafter drafter_novel(cfg_novel, &chain_novel);
        strix::hy4::hipbind::rows::seed_drafter(drafter_novel, o, std::array<double, 6>{0.9, 0.9, 0.5, 0.5, 0.5, 0.5});
        drafter_novel.commit(repeated);
        const auto blk_novel = drafter_novel.next({.remaining = 32U, .max_rows = 8U, .context = repeated.size()});
        check(blk_novel.ext == 2U && blk_novel.suffix_tail == 0U && blk_novel.drafts.size() == 2U,
              "BlockDrafter suffix_tail on novel text must add zero wasted drafts");
    }
}

void test_hy4_miss_budget_hook() {
    using strix::hy4::hipbind::rows::Hy4MissBudgetHook;

    // Disabled hook is a complete pass-through / no-op.
    Hy4MissBudgetHook off(false);
    check(!off.enabled(), "disabled hook reports false");
    check(off.limit(6U) == 6U, "disabled hook must not clamp room");
    for (unsigned i = 0; i < 16U; ++i) off.observe({50, 240, 5.0}, 1, 0, 70.0);
    check(off.limit(6U) == 6U, "disabled hook must stay pass-through after observations");

    // Enabled hook enforces MissBudgetController gating.
    Hy4MissBudgetHook on(true);
    check(on.enabled(), "enabled hook reports true");
    check(on.limit(6U) == 1U, "enabled hook starts conservative at 1 row");
    for (unsigned i = 0; i < 4U; ++i) on.observe({0, 240, 0.0}, 1, 0, 70.0);
    check(on.limit(6U) == 2U, "enabled hook widens after 4 hot single-row passes");
    on.observe({40, 500, 2.0}, 2, 1, 70.0);
    check(on.limit(6U) == 1U, "enabled hook backs off on miss storm");
}

}  // namespace

int main() {
    test_glm_suffix_tail_adapter();
    test_hy4_suffix_tail_adapter();
    test_hy4_miss_budget_hook();
    std::cout << "glm_hy4_spec_wire_tests: PASS\n";
    return 0;
}
