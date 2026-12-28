#include "strix/deepseek41_prefix_cache.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "strix/session/kv.hpp"
#include "strix/ds41_fast_profile.hpp"
#include "strix/deepseek41_serve_cache_policy.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

// Hold the tier and capacity fixed. Use the actual slot checkpoint and continuation
// methods with host forwards that record which rows the two routes receive.
namespace strix::deepseek41::pair_defaults {
const strix::profile::Resolution& profile_resolution() {
    static const strix::profile::Resolution startup{};
    return startup;
}
PromptBand whole_prompt_band(const strix::profile::Resolution&) { return {8128U, 32768U}; }
}
namespace cohort {
namespace ds = strix::deepseek41;
constexpr std::uint32_t kMinRows = 9U;
struct BatchForward {
    static constexpr unsigned max_rows = 8U;
    ds::AttentionState state;
    unsigned capacity(unsigned) const { return 32768U; }
    ds::AttentionState export_state(unsigned) const { return state; }
    void import_state(unsigned, const ds::AttentionState& st) { state = st; }
};
struct Prefill {
    ds::AttentionState state;
    bool admit = true;
    unsigned whole = 0, extended = 0;
    void set_prompt_rows(std::uint32_t) {}
    void import_state(const ds::AttentionState& st) { state = st; }
    ds::AttentionState export_state() const { return state; }
    ds::DevicePrefill::DraftSeed draft_seed() const { return {}; }
    ds::PrefillResult run_full_prompt(std::span<const unsigned> prompt, strix::serve::PrefillSnapshotPolicy, ds::PrefillPrefix prefix) {
        require(prefix.block == BatchForward::max_rows && prefix.resume == state.position &&
                prefix.aligned(prompt.size(), 32768U, 8U, {}) && prompt.size() == 30975U &&
                std::equal(state.tokens.begin(), state.tokens.end(), prompt.begin()), "lost cohort history or window alignment");
        ++whole;
        state.position = static_cast<unsigned>(prompt.size());
        ds::PrefillResult r;
        r.d1_admitted = admit;
        r.logits = {7.0F};
        return r;
    }
    ds::PrefillResult extend(std::span<const unsigned> rows) {
        require(rows.size() == 255U, "native continuation used full prompt");
        ++extended;
        state.position += static_cast<unsigned>(rows.size());
        return {};
    }
};
struct Host {
    struct Args { unsigned prefill_rows = 32768U, context = 32768U; std::string session_dir; } a_;
    std::uint32_t max_rows_ = 0U;
    BatchForward fwd;
    BatchForward& fwd_ = fwd;
    Prefill device;
    Prefill* prefill_ = &device;
    std::vector<std::vector<unsigned>> hist{std::vector<unsigned>(30720U, 42U)};
    std::vector<bool> d1_prefix{true};
    std::vector<bool> d1_nonreusable{false};
#include "cohort_continue.inc"
#include "cohort_checkpoint.inc"
};
void run() {
    Host h;
    h.fwd.state.position = 30720U;
    const auto saved = h.capture(0U);
    h.hist[0].clear();
    h.d1_prefix[0] = false;
    require(!h.restore(0U, saved, 30719U) && !h.d1_prefix[0], "invalid restore changed slot provenance");
    const std::vector<unsigned> tail(255U, 19U);
    std::vector<float> scores;
    for (const bool admit : {true, false}) {
        require(h.restore(0U, saved, 30720U) && h.d1_prefix[0], "D1 marker lost on restore");
        h.device.admit = admit;
        const auto out = h.continue_slot(0U, h.hist[0], tail, scores, h.d1_prefix[0]);
        require(out.reusable_d1 == admit && out.resume == (admit ? 30720U : 0U) &&
                scores == std::vector<float>{7.0F} && h.fwd.state.tokens.size() == 30975U &&
                h.fwd.state.tokens.back() == 19U, "wrong cold retry accounting or slot image");
    }
    require(h.restore(0U, saved, 30720U), "restore before native fallback");
    h.d1_prefix[0] = false;
    const auto native = h.capture(0U);
    h.d1_prefix[0] = true;
    require(h.restore(0U, native, 30720U) && !h.d1_prefix[0], "stale D1 marker after native restore");
    (void)h.continue_slot(0U, h.hist[0], tail, scores, h.d1_prefix[0]);
    require(h.device.whole == 2U && h.device.extended == 1U, "wrong cohort dispatch");
    h.d1_nonreusable[0] = true;  // bounded replay / W4A4 slot state is never published
    require(!h.capture(0U).owner, "non-reusable slot state was captured");
    require(h.restore(0U, saved, 30720U) && !h.d1_nonreusable[0], "restore keeps a non-reusable marker");
}
}  // namespace cohort

void env(const char* name, const char* value) {
#ifdef _WIN32
    require(_putenv_s(name, value) == 0, "set environment");
#else
    require((*value ? setenv(name, value, 1) : unsetenv(name)) == 0, "set environment");
#endif
}
int main(int argc, char** argv) {
    try {
        namespace ds = strix::deepseek41;
        namespace fast = strix::ds41::fast_profile;
        if (argc > 1 && std::string(argv[1]) == "cohort-continuation") { cohort::run(); return 0; }
        env("STRIX_DS41_FAST_PREFILL", "0");
        env("STRIX_DS41_FAST_ATTN", "");
        env("STRIX_DS41_FAST_MOE", "");
        env("STRIX_DS41_FAST_DENSE", "1");
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "");
        env("STRIX_DS41_FAST_SHARED", "0");
        if (argc > 1) {
            env("STRIX_DS41_FAST_DENSE", "0");
            const auto exact = ds::prefix_namespace_from_env(false);
            require(ds::prefix_continuation_decline().empty(), "exact continuation declined");
            if (std::string(argv[1]) == "prompt-continuation") {
                // the explicit prompt tile's route is pinned once by the whole prompt (every piece, every cache hit runs
                // the uncached whole prompt's route; the cache files states under their prompt's pin): the prefix
                // tiers resume, the session tiers (decoded rows) stay off, its states keep their own namespace; value
                // 0 restores everything
                env("STRIX_DS41_PROMPT_Q8_F16", "1");
                require(ds::prefix_continuation_decline().empty(), "prompt tile continuation declined");
                const auto session = ds::session_continuation_decline();
                require(session.find("q8-prompt-f16-v1") != std::string::npos, "prompt tile session tier admitted");
                ds::ServeCachePolicy policy;
                require(policy.parse("--prefix-cache-mb", "512") && policy.parse("--prefix-inrun-snapshots"), "parse cache tiers");
                policy.continuation_decline = ds::prefix_continuation_decline();
                policy.resolve(true, false, false);
                require(policy.prefix_cache_mb == 512 && policy.prefix_inrun, "prompt tile prefix tier stayed off");
                const auto tile = ds::prefix_namespace_from_env(false);
                require(tile.tag != exact.tag &&
                            tile.text.find("prefill_q8=q8-prompt-f16-v1;prompt_route=whole-prompt-pin-v1;") != std::string::npos,
                        "prompt tile states alias the exact namespace");
                env("STRIX_DS41_PROMPT_Q8_F16", "0");
                require(ds::prefix_continuation_decline().empty() && ds::session_continuation_decline().empty() &&
                            ds::prefix_namespace_from_env(false).tag == exact.tag,
                        "prompt tile OFF did not restore the tiers and the namespace");
                env("STRIX_DS41_PROMPT_Q8_F16", "");
                return 0;
            }
            env("STRIX_DS41_FAST_SHARED", "1");
            if (std::string(argv[1]) == "shared-continuation") {
                const auto why = ds::prefix_continuation_decline();
                require(why.find("ds41-shared-f16-v1") != std::string::npos &&
                        why.find("dense_min_rows=128") != std::string::npos, "shared-only continuation admitted");
                for (const bool explicit_tiers : {false, true}) {
                    ds::ServeCachePolicy policy;
                    if (explicit_tiers) {
                        require(policy.parse("--prefix-cache-mb", "512") && policy.parse("--prefix-cache-disk-mb", "1024") &&
                                policy.parse("--prefix-cache-dir", "cache") && policy.parse("--prefix-before-tail") &&
                                policy.parse("--prefix-session-snapshots") && policy.parse("--prefix-inrun-snapshots"), "parse cache tiers");
                    }
                    policy.continuation_decline = why;
                    policy.resolve(true, false, false);
                    require(policy.prefix_cache_mb == 0 && policy.prefix_disk_mb == 0 && policy.prefix_dir.empty() &&
                            !policy.prefix_before_tail && !policy.prefix_session && !policy.prefix_inrun, "shared cache tier stayed active");
                }
                env("STRIX_DS41_FAST_SHARED", "0");
                require(ds::prefix_continuation_decline().empty(), "shared OFF did not restore continuation");
            } else {
                const auto shared = ds::prefix_namespace_from_env(false);
                require(shared.tag != exact.tag, "shared arithmetic aliases exact namespace");
                env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "4096");
                const auto large_shared = ds::prefix_namespace_from_env(false);
                require(shared.tag != large_shared.tag, "shared-only thresholds alias namespace");
                require(large_shared.text.find("dense_min_rows=4096;") != std::string::npos, "shared threshold not reported");
                env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "004096");
                require(ds::prefix_namespace_from_env(false).tag == large_shared.tag, "shared threshold not normalized");
                env("STRIX_DS41_FAST_SHARED", "0");
                require(ds::prefix_namespace_from_env(false).tag == exact.tag, "inactive shared threshold changes namespace");
            }
            return 0;
        }
        const auto initial = ds::prefix_namespace_from_env(false);
        require(fast::dense_min_rows() == 128U, "default dispatch threshold");
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "4096");
        const auto large = ds::prefix_namespace_from_env(false);
        require(fast::dense_min_rows() == 4096U, "explicit dispatch threshold");
        require(initial.tag != large.tag, "different dense arithmetic aliases the prefix namespace");
        require(large.text.find("dense_min_rows=4096;") != std::string::npos, "effective threshold not reported");
        const std::filesystem::path model = "pr584-model.bin";
        { std::ofstream fixture(model, std::ios::binary); fixture << "prefix identity fixture"; }
        const bool distinct_models = ds::prefix_model_id(model, 1U, initial) != ds::prefix_model_id(model, 1U, large);
        std::filesystem::remove(model);
        require(distinct_models, "persistent model IDs alias different thresholds");
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "004096");
        require(ds::prefix_namespace_from_env(false).tag == large.tag, "threshold not normalized");
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "0");
        require(fast::dense_min_rows() == 0U, "explicit zero threshold");
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "-1");
        require(fast::dense_min_rows() == std::numeric_limits<unsigned>::max(), "legacy unsigned threshold");
        env("STRIX_DS41_FAST_DENSE", "0");
        const auto off = ds::prefix_namespace_from_env(false);
        env("STRIX_DS41_FAST_DENSE_MIN_ROWS", "128");
        require(ds::prefix_namespace_from_env(false).tag == off.tag, "inactive threshold changes exact namespace");
        env("STRIX_DS41_FAST_PREFILL", "1");
        require(!fast::dense_on() && fast::attention_flash() && fast::moe_on(), "explicit OFF must beat bundle");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
