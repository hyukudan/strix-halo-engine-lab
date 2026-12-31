// Hy4-flash verify rows, host side (src/hy4/hip/hy4_hip_rows.hpp):
//  1. rewind replay: with the rings sized by rows::cache_rows(prompt_rows, 8) every read after a verify pass of R <= 8
//     rows and any commit k finds its own key (sliding latent ring and indexer token ring, tiny and window-512 geometry);
//     negative control: rings sized for one row (the decode-only allocation before hy4_rows) are clobbered.
//  2. position words of a row == the decode step's {p, p/4*4, p/4, 0}.
//  3. speculative decode through the shared strix::spec layer over a history-exact fake forward: ids == plain greedy,
//     speculation engages (accepted drafts > 0) and a commit that keeps rejected rows is detected (ids differ).
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/env_arms.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {
namespace hb = strix::hy4::hipbind;
int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            ++failures;                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                           \
    } while (0)

void check_expert_union_switch() {
    const char* key = "STRIX_HY4_ROWS_EXPERT_UNION";
    const char* raw = std::getenv(key);
    const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
    strix::env_arms::set_env(key, std::nullopt);
    CHECK(hb::rows::expert_union_enabled());
    strix::env_arms::set_env(key, "0");
    CHECK(!hb::rows::expert_union_enabled());
    strix::env_arms::set_env(key, saved);
}

void check_tp_verify_split_head_switch() {
    const char* key = "STRIX_HY4_TP_VERIFY_SPLIT_HEAD";
    const char* raw = strix::envcfg::text(key);
    const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
    strix::env_arms::set_env(key, std::nullopt);
    CHECK(hb::rows::tp_verify_split_head_enabled());
    strix::env_arms::set_env(key, "0");
    CHECK(!hb::rows::tp_verify_split_head_enabled());
    strix::env_arms::set_env(key, "1");
    CHECK(hb::rows::tp_verify_split_head_enabled());
    strix::env_arms::set_env(key, saved);
}

void check_tp_push2_switches() {
    // AllReduce85Plan gate: off in EXACT (fast_or_turbo=false), on in FAST/TURBO (fast_or_turbo=true), exact-match override.
    {
        const char* key = "STRIX_HY4_TP_ALLREDUCE85";
        const char* raw = strix::envcfg::text(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        CHECK(!hb::rows::tp_allreduce85_enabled(false));  // EXACT: bitwise 128-gather untouched
        CHECK(hb::rows::tp_allreduce85_enabled(true));    // FAST & TURBO: default ON
        strix::env_arms::set_env(key, "1");
        CHECK(hb::rows::tp_allreduce85_enabled(false));   // explicit opt-in
        strix::env_arms::set_env(key, "0");
        CHECK(!hb::rows::tp_allreduce85_enabled(true));   // clean rollback
        strix::env_arms::set_env(key, "1extra");
        CHECK(!hb::rows::tp_allreduce85_enabled(false));  // exact-match rejects garbage
        CHECK(hb::rows::tp_allreduce85_enabled(true));    // exact-match falls back to default (true) on garbage
        strix::env_arms::set_env(key, saved);
    }
    // INT8_G256 wire gate: STRIX_TP2_WIRE_INT8 > STRIX_TP_INT8_WIRE > turbo default (off in EXACT/FAST).
    {
        const char* k1 = "STRIX_TP2_WIRE_INT8";
        const char* k2 = "STRIX_TP_INT8_WIRE";
        const char* r1 = strix::envcfg::text(k1);
        const char* r2 = strix::envcfg::text(k2);
        const auto s1 = r1 ? std::optional<std::string>(r1) : std::nullopt;
        const auto s2 = r2 ? std::optional<std::string>(r2) : std::nullopt;
        strix::env_arms::set_env(k1, std::nullopt);
        strix::env_arms::set_env(k2, std::nullopt);
        CHECK(!hb::rows::tp_int8_wire_enabled(false));
        CHECK(hb::rows::tp_int8_wire_enabled(true));
        strix::env_arms::set_env(k2, "1");
        CHECK(hb::rows::tp_int8_wire_enabled(false));
        strix::env_arms::set_env(k2, "0");
        CHECK(!hb::rows::tp_int8_wire_enabled(true));
        // Canonical STRIX_TP2_WIRE_INT8 takes precedence over alias STRIX_TP_INT8_WIRE.
        strix::env_arms::set_env(k1, "1");
        CHECK(hb::rows::tp_int8_wire_enabled(false));
        strix::env_arms::set_env(k1, "0");
        strix::env_arms::set_env(k2, "1");
        CHECK(!hb::rows::tp_int8_wire_enabled(true));
        strix::env_arms::set_env(k1, s1);
        strix::env_arms::set_env(k2, s2);
    }
    // IdEp2Plan opt-in strict_flag gate: default off, "1" enables, "0" disables, invalid value throws.
    {
        const char* key = "STRIX_HY4_TP_EP2";
        const char* raw = strix::envcfg::text(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        CHECK(!hb::rows::tp_ep2_enabled());
        strix::env_arms::set_env(key, "1");
        CHECK(hb::rows::tp_ep2_enabled());
        strix::env_arms::set_env(key, "0");
        CHECK(!hb::rows::tp_ep2_enabled());
        strix::env_arms::set_env(key, "maybe");
        bool threw = false;
        try { (void)hb::rows::tp_ep2_enabled(); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        strix::env_arms::set_env(key, saved);
    }
}

void check_verify_fusion_switches() {
    {
        const char* key = "STRIX_HY4_VERIFY_ATTN_GROUP";
        const char* raw = strix::envcfg::text(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        CHECK(hb::rows::verify_attn_group_enabled());
        strix::env_arms::set_env(key, "0");
        CHECK(!hb::rows::verify_attn_group_enabled());
        strix::env_arms::set_env(key, "1");
        CHECK(hb::rows::verify_attn_group_enabled());
        strix::env_arms::set_env(key, saved);
    }
    {
        const char* key = "STRIX_HY4_VERIFY_Q8_GLU";
        const char* raw = strix::envcfg::text(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        CHECK(hb::rows::verify_q8_glu_enabled());
        strix::env_arms::set_env(key, "0");
        CHECK(!hb::rows::verify_q8_glu_enabled());
        strix::env_arms::set_env(key, "1");
        CHECK(hb::rows::verify_q8_glu_enabled());
        strix::env_arms::set_env(key, saved);
    }
}

void check_rows_target_device_logits() {
    struct ThreeArgForward {
        struct Cfg { std::uint32_t vocab = 8; } cfg;
        std::vector<std::uint32_t> greedy;
        std::vector<float> dev_logits;
        bool last_host_logits = true;
        bool last_device_logits = true;
        const Cfg& config() const { return cfg; }
        void forward_rows(std::span<const std::uint32_t> toks, bool host_logits, bool device_logits = false) {
            last_host_logits = host_logits;
            last_device_logits = device_logits;
            greedy.assign(toks.size(), 3U);
            dev_logits.assign(toks.size() * cfg.vocab, 0.0F);
            for (std::size_t r = 0; r < toks.size(); ++r) dev_logits[r * cfg.vocab + 3U] = 10.0F;
        }
        std::span<const std::uint32_t> rows_greedy() const { return greedy; }
        const float* rows_logits_device() const { return dev_logits.data(); }
        void read_f32(const float* src, std::size_t n, float* dst) const {
            if (!last_host_logits && !last_device_logits)
                throw std::logic_error("read_f32 called without full logits");
            std::copy_n(src, n, dst);
        }
        void commit_rows(std::uint32_t) {}
    } f;
    hb::rows::RowsTarget<ThreeArgForward> target(f);
    std::vector<std::uint32_t> out;
    const std::array<std::uint32_t, 3> toks{1U, 2U, 3U};
    // Greedy verify: neither host nor device full logits requested (TP2 split head engages).
    target.verify(toks, out);
    CHECK(!f.last_host_logits && !f.last_device_logits);
    CHECK(out.size() == 3U && out[0] == 3U);
    // Served score-reading verify: full device logits requested without host D2H copy.
    target.verify_rows(toks, out, false, true);
    CHECK(!f.last_host_logits && f.last_device_logits);
    CHECK(target.logits(0U).size() == 8U);
    // Explicit host logits request.
    target.verify_rows(toks, out, true);
    CHECK(f.last_host_logits && !f.last_device_logits);
    // Sampled row rule: requests full device logits so logits() / sample_verify_rows read valid scores.
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.7F;
    policy.seed = 42U;
    target.set_row_rule(strix::spec::RowRule(policy, 1U));
    target.verify(toks, out);
    CHECK(!f.last_host_logits && f.last_device_logits);
    std::printf("rows target device_logits: greedy=(0,0), served_scores=(0,1), host=(1,0), sampled=(0,1) PASS\n");
}

void check_rings(const strix::hy4::Config& c, const char* name) {
    const std::uint32_t context = 8192;
    std::uint32_t clobbered = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        for (const std::uint32_t prompt_rows : {0U, 16U, 1024U}) {
            const auto e = hb::rows::check_rewind(c, l, context, hb::rows::cache_rows(prompt_rows, hb::rows::kMaxVerifyRows),
                                                  hb::rows::kMaxVerifyRows);
            if (!e.empty()) std::fprintf(stderr, "%s: %s\n", name, e.c_str());
            CHECK(e.empty());
        }
        const auto broken = hb::rows::check_rewind(c, l, context, hb::rows::cache_rows(0U, 0U), hb::rows::kMaxVerifyRows);
        clobbered += broken.empty() ? 0U : 1U;
    }
    CHECK(clobbered == c.layers);  // every layer keeps a ring: one-row rings fail the replay
    std::printf("%s: rewind replay R 1..8 PASS on %u layers, one-row rings clobbered on %u\n", name, c.layers, clobbered);
}

// The next-token block in the rows form (Forward::nextn_rows): chunks cover the call's rows once, in order, each within
// the verify rows (its workspace), and the block's caches (the layout allocate_nextn appends at block id c.layers, rings
// sized cache_rows(prompt, verify)) survive a chunk written ahead of its reads then redone (the flush after a rejection).
void check_nextn_rows(const strix::hy4::Config& c, const char* name) {
    for (const std::uint32_t vmax : {0U, 1U, 2U, 5U, hb::rows::kMaxVerifyRows})
        for (std::uint32_t R = 1; R <= 32U; ++R) {
            std::uint32_t off = 0, chunks = 0;
            while (const std::uint32_t n = hb::rows::nextn_chunk(off, R, vmax)) {
                CHECK(n <= std::max(1U, vmax));
                off += n;
                ++chunks;
            }
            CHECK(off == R);
            CHECK(chunks == (R + std::max(1U, vmax) - 1U) / std::max(1U, vmax));
        }
    for (const std::uint8_t indexed : {std::uint8_t{0}, std::uint8_t{1}}) {
        auto cx = c;  // allocate_nextn's form: the block's heads / indexed / dense appended at id c.layers
        cx.heads.push_back(indexed != 0U ? 32U : 64U);
        cx.indexed.push_back(indexed);
        cx.dense.push_back(0U);
        for (const std::uint32_t prompt_rows : {0U, 16U}) {
            const auto e = hb::rows::check_rewind(cx, c.layers, 8192U, hb::rows::cache_rows(prompt_rows, hb::rows::kMaxVerifyRows),
                                                  hb::rows::kMaxVerifyRows);
            if (!e.empty()) std::fprintf(stderr, "%s nextn: %s\n", name, e.c_str());
            CHECK(e.empty());
        }
    }
    std::printf("%s: next-token rows chunks 1..32 x verify 0..8 PASS, block rings (indexed / sliding) PASS\n", name);
}

void check_words() {
    for (std::uint32_t p = 0; p < 100; ++p) {
        const auto w = hb::rows::position_words(p, 4U);
        CHECK(w[0] == p && w[1] == p / 4U * 4U && w[2] == p / 4U && w[3] == 0U);
    }
    CHECK(hb::rows::cache_rows(0U, 0U) == 1U && hb::rows::cache_rows(0U, 8U) == 8U && hb::rows::cache_rows(1024U, 8U) == 1024U);
}

// A target whose greedy id is a pure function of its whole token history: next = the pattern successor of the last
// token, except at every 11th position (a function of the history length) -> copy-friendly with rejections.
struct FakeForward {
    std::vector<std::uint32_t> hist, greedy;
    std::uint32_t p0 = 0, rows = 0;
    bool broken_commit = false;
    static std::uint32_t next(const std::vector<std::uint32_t>& h) {
        const auto n = static_cast<std::uint32_t>(h.size());
        if (n % 11U == 0U) return 100U + n % 7U;
        const std::uint32_t last = h.back();
        return last < 100U ? (last + 1U) % 9U : 0U;
    }
    void forward_rows(std::span<const std::uint32_t> toks, bool) {
        if (rows != 0U) throw std::logic_error("fake: pass before commit");
        p0 = static_cast<std::uint32_t>(hist.size());
        rows = static_cast<std::uint32_t>(toks.size());
        greedy.clear();
        for (const auto t : toks) {
            hist.push_back(t);
            greedy.push_back(next(hist));
        }
    }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const { return greedy; }
    void commit_rows(std::uint32_t k) {
        if (k > rows) throw std::logic_error("fake: commit beyond the pass");
        if (!broken_commit) hist.resize(p0 + k);
        rows = 0;
    }
    [[nodiscard]] std::uint32_t position() const { return static_cast<std::uint32_t>(hist.size()); }
};

void check_spec() {
    const std::vector<std::uint32_t> prompt{0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2};
    const std::uint32_t n = 300;
    std::vector<std::uint32_t> plain{FakeForward::next(prompt)};
    {
        auto h = prompt;
        while (plain.size() < n) {
            h.push_back(plain.back());
            plain.push_back(FakeForward::next(h));
        }
    }
    hb::rows::SpecOptions o;
    o.max_rows = hb::rows::kMaxVerifyRows;
    for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(57.7 + 18.0 * (r - 1U));  // the predicted curve
    FakeForward f;
    f.hist = prompt;
    const auto res = hb::rows::spec_decode(f, prompt, plain[0], n, o);
    CHECK(res.ids == plain);
    CHECK(res.accepted > 0U);
    CHECK(res.steps.size() < n - 1U);  // fewer passes than ids: rows > 1 were verified and kept
    std::uint64_t multi = 0;
    for (std::size_t r = 2; r < res.rows_hist.size(); ++r) multi += res.rows_hist[r];
    CHECK(multi > 0U);
    CHECK(f.hist.size() == prompt.size() + plain.size() - 1U);
    CHECK(std::ranges::equal(std::span(plain).first(plain.size() - 1U),
                             std::span(f.hist).subspan(prompt.size())));

    class Block final : public strix::spec::ChainDrafter {
    public:
        void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
            ++calls;
            out.assign(k, 123U);  // deliberately wrong, so the target must correct the proposal
        }
        void accept(std::span<const std::uint32_t>) override {}
        std::uint32_t calls = 0;
    } block;
    FakeForward selected;
    selected.hist = prompt;
    hb::rows::RowsTarget target(selected);
    const auto arm = hb::rows::block_arm(block, strix::spec::hy4_dfly2(), hb::rows::block_options(o),
        [](std::uint64_t pos, std::uint32_t width) { return pos < 40U && width >= 2U; }, false);
    const strix::spec::ChainArm arms[]{arm, hb::rows::block_lookup_fallback(arm)};
    const auto with_block = hb::rows::detail::spec_run(selected.position(), prompt, plain[0], n, o, target, arms);
    CHECK(with_block.ids == plain);
    CHECK(selected.hist == f.hist);
    CHECK(block.calls != 0U && with_block.arms[0].passes != 0U && with_block.arms[1].passes != 0U);
    // The block arm proposes wrong ids; how often the shared selector leaves it (fast exit on its measured rate) or
    // falls back for room depends on wall-clock rates, so the count is not checked. Both arms ran and the ids equal the
    // plain run.
    std::printf("spec: ids == plain over %u ids, %zu passes, %llu multi-row, accepted %llu of %llu proposed\n", n, res.steps.size(),
                static_cast<unsigned long long>(multi), static_cast<unsigned long long>(res.accepted),
                static_cast<unsigned long long>(res.proposed));
    FakeForward bad;
    bad.hist = prompt;
    bad.broken_commit = true;
    const auto wrong = hb::rows::spec_decode(bad, prompt, plain[0], n, o);
    CHECK(wrong.ids != plain);  // negative control: rejected rows left in the history change the ids
    std::printf("spec negative control (commit keeps rejected rows): ids differ = %d\n", wrong.ids != plain ? 1 : 0);
}

// The chain arm (MtpSource = the shared MtpChain over the forward's next-token block). Target: next = (5 last + 3 n) % 97
// (n = history length: hardly copyable). Its "next-token block" knows the stream only through what the chain feeds it:
// block position p gets the token at target position p + 1, so with every position fed once, in order, with the right
// successor, it predicts the target exactly; it errs on purpose at every p % 5 == 3. Hidden rows carry their source: the
// target's (verify / prompt rows) hold +p, the block's own output at p holds -(p + 1).
struct FakeMtpForward {
    struct Cfg { std::uint32_t hidden = 4; } cfg;
    static constexpr std::uint32_t kNextnRows = 32;
    std::vector<std::uint32_t> hist, greedy, mtp_tok;
    std::vector<float> rows_h, pre, post;
    std::array<std::uint32_t, kNextnRows> top{};
    std::uint32_t p0 = 0, rows = 0;
    std::uint64_t bad_hidden = 0, bad_position = 0, teacher_rows = 0, chain_rows = 0, wrong_on_purpose = 0, kv_only_rows = 0;
    std::function<void(const float*, std::uint32_t, std::uint32_t)> sink;
    static std::uint32_t next(std::uint32_t last, std::size_t n) { return static_cast<std::uint32_t>((5U * last + 3U * n) % 97U); }
    [[nodiscard]] const Cfg& config() const { return cfg; }
    [[nodiscard]] std::uint32_t position() const { return static_cast<std::uint32_t>(hist.size()); }
    void forward_rows(std::span<const std::uint32_t> toks, bool) {
        if (rows != 0U) throw std::logic_error("fake: pass before commit");
        p0 = position();
        rows = static_cast<std::uint32_t>(toks.size());
        greedy.clear();
        rows_h.assign(std::size_t{rows} * 4U, 0.0F);
        for (std::uint32_t r = 0; r < rows; ++r) {
            hist.push_back(toks[r]);
            greedy.push_back(next(toks[r], hist.size()));
            rows_h[std::size_t{r} * 4U] = static_cast<float>(p0 + r);
        }
    }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const { return greedy; }
    void commit_rows(std::uint32_t k) {
        hist.resize(p0 + k);
        rows = 0;
    }
    [[nodiscard]] const float* rows_hidden() const { return rows_h.data(); }
    // prompt windows of 16 rows: the sink sees the target hidden of every prompt row; returns the anchor
    std::uint32_t prefill(const std::vector<std::uint32_t>& prompt) {
        std::vector<float> win;
        for (std::size_t i = 0; i < prompt.size(); i += 16U) {
            const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(16U, prompt.size() - i));
            win.assign(std::size_t{n} * 4U, 0.0F);
            for (std::uint32_t r = 0; r < n; ++r) {
                hist.push_back(prompt[i + r]);
                win[std::size_t{r} * 4U] = static_cast<float>(hist.size() - 1U);
            }
            if (sink) sink(win.data(), static_cast<std::uint32_t>(i), n);
        }
        return next(hist.back(), hist.size());
    }
    void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> s) { sink = std::move(s); }
    void set_nextn_tp(bool) {}  // the pair form (spec_decode / spec_follow with a pair exchange); one node here
    float* alloc_f32(std::size_t n) { return new float[std::max<std::size_t>(n, 1U)](); }
    void free_f32(float* p) noexcept { delete[] p; }
    void copy_f32_async(float* d, const float* s, std::size_t n) { std::copy(s, s + n, d); }
    void read_ids(const std::uint32_t* src, std::uint32_t n, std::uint32_t* host) { std::copy(src, src + n, host); }
    struct Out {
        const std::uint32_t* top;
        const float* hidden_pre;
        const float* hidden_post;
    };
    // outputs: the forward's KV-only contract: rows before the trailing `outputs` get poisoned outputs (NaN hidden): a chain
    // that read one would feed it back (bad_hidden) or draft from it.
    Out nextn_rows(const std::uint32_t* toks, const float* hidden, std::uint32_t R, std::uint32_t pos0, bool want_top,
                   std::uint32_t outputs = ~0U) {
        if (R == 0U || R > kNextnRows || pos0 > mtp_tok.size()) {
            ++bad_position;
            throw std::logic_error("fake: next-token rows / position");
        }
        mtp_tok.resize(pos0);  // a redo at the same positions replaces a rejected chain
        pre.assign(std::size_t{R} * 4U, 0.0F);
        post.assign(std::size_t{R} * 4U, 0.0F);
        for (std::uint32_t r = 0; r < R; ++r) {
            const std::uint32_t p = pos0 + r;
            const float h0 = hidden[std::size_t{r} * 4U];
            if (h0 == static_cast<float>(p)) ++teacher_rows;
            else if (h0 == -static_cast<float>(p)) ++chain_rows;  // the block's own output at p - 1
            else ++bad_hidden;
            mtp_tok.push_back(toks[r]);
            const bool kv_only = r + std::min(outputs, R) < R;
            post[std::size_t{r} * 4U] = kv_only ? std::numeric_limits<float>::quiet_NaN() : -static_cast<float>(p + 1U);
            kv_only_rows += kv_only ? 1U : 0U;
            top[r] = 0U;
        }
        if (want_top) {
            const std::uint32_t p = pos0 + R - 1U;  // block position p holds target token p + 1; predicts target token p + 2
            std::uint32_t pred = next(mtp_tok[p], std::size_t{p} + 2U);
            if (p % 5U == 3U) {
                pred = (pred + 1U) % 97U;
                ++wrong_on_purpose;
            }
            top[R - 1U] = pred;
        }
        return {top.data(), pre.data(), post.data()};
    }
};

void check_spec_mtp() {
    std::vector<std::uint32_t> prompt;
    for (std::uint32_t i = 0; i < 37; ++i) prompt.push_back((i * 13U + 5U) % 97U);
    const std::uint32_t n = 300;
    std::vector<std::uint32_t> plain;
    {
        auto h = prompt;
        plain.push_back(FakeMtpForward::next(h.back(), h.size()));
        while (plain.size() < n) {
            h.push_back(plain.back());
            plain.push_back(FakeMtpForward::next(h.back(), h.size()));
        }
    }
    hb::rows::SpecOptions o;
    o.max_rows = hb::rows::kMaxVerifyRows;
    for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(57.7 + 11.6 * (r - 1U));
    o.chain_survival = {0.714, 0.633, 0.436, 0.675, 0.256, 0.5};
    FakeMtpForward c;  // copy only (the incumbent) on the same target
    const std::uint32_t anchor_c = c.prefill(prompt);
    const auto copy_only = hb::rows::spec_decode(c, prompt, anchor_c, n, o);
    CHECK(copy_only.ids == plain);
    for (const bool with_copy : {true, false}) {
        FakeMtpForward f;
        hb::rows::MtpSource<FakeMtpForward> source(f);
        source.install(prompt);
        const std::uint32_t anchor = f.prefill(prompt);
        source.finish_prompt(anchor);
        CHECK(anchor == plain[0]);
        auto oo = o;
        oo.copy = with_copy;
        const auto res = hb::rows::spec_decode(f, prompt, anchor, n, oo, source);
        CHECK(res.ids == plain);                            // the chain changes which rows are verified, never an id
        CHECK(f.bad_hidden == 0U && f.bad_position == 0U);  // teacher rows = target hidden at p, chain rows = own output
        CHECK(f.teacher_rows >= prompt.size());             // every prompt position fed to the block
        CHECK(f.kv_only_rows > 0U);                         // the chain used the KV-only rows (never read their outputs)
        CHECK(res.chain_drafts > 0U && f.chain_rows > 0U && f.wrong_on_purpose > 0U);
        CHECK(res.accepted > 2U * copy_only.accepted);      // a predictive block beats the copy source on a non-copy stream
        CHECK(res.steps.size() < copy_only.steps.size());
        std::printf("spec mtp (%s): ids == plain over %u ids, %zu passes (copy only %zu), accepted %llu (copy only %llu), "
                    "block calls %llu rows %llu (teacher %llu chain %llu)\n",
                    with_copy ? "chain+copy+hybrid" : "chain only", n, res.steps.size(), copy_only.steps.size(),
                    static_cast<unsigned long long>(res.accepted), static_cast<unsigned long long>(copy_only.accepted),
                    static_cast<unsigned long long>(res.chain_calls), static_cast<unsigned long long>(res.chain_rows),
                    static_cast<unsigned long long>(f.teacher_rows), static_cast<unsigned long long>(f.chain_rows));
    }
    FakeMtpForward seeded;
    auto oo = o;
    hb::rows::MtpSource<FakeMtpForward> source(seeded);
    source.install(prompt);
    const auto anchor = seeded.prefill(prompt);
    source.finish_prompt(anchor);
    const auto seeds = hb::rows::parse_verify_seeds("44.6,52.4,60,67.5,74.9,82.3,89.6,97");
    struct Probe {
        unsigned steps = 0, rewinds = 0;
        std::uint32_t token = 0;
        void step_greedy(std::uint32_t id) { ++steps; token = id; }
        void rewind() { ++rewinds; }
    } probe;
    const auto skipped = strix::spec::probe_verify_step(probe, anchor, seeds);
    CHECK(!skipped && probe.steps == 0U && probe.rewinds == 0U);
    CHECK(strix::spec::probe_verify_step(probe, anchor).has_value());
    CHECK(probe.steps == 2U && probe.rewinds == 2U && probe.token == anchor);
    strix::spec::BlockConfig pricing;
    hb::rows::seed_spec_options(oo, seeds.front(), 2);
    hb::rows::tune_drafter(pricing, oo);
    CHECK(!oo.verify_ms.empty() && !pricing.fixed_costs);
    hb::rows::seed_spec_options(oo, seeds.front(), 2, 0, 0, {}, false, true);
    hb::rows::tune_drafter(pricing, oo);
    CHECK(oo.online_seed && !pricing.arbiter.learn_costs);
    pricing.max_block = oo.max_rows;
    strix::spec::BlockDrafter online(pricing);
    hb::rows::seed_drafter(online, oo, {});
    const std::array verified{anchor};
    online.observe({}, 0, seeds.front() * 1.1, verified, 100);
    CHECK(online.arbiter().verify_ms(1, 100) > seeds.front());
    hb::rows::seed_spec_options(oo, skipped.value_or(0.0), 2, 0, 0, seeds, false, true);
    CHECK(!oo.online_seed);
    hb::rows::tune_drafter(pricing, oo);
    CHECK(pricing.fixed_costs);
    CHECK(oo.verify_ms == seeds);
    const auto result = hb::rows::spec_decode(seeded, prompt, anchor, n, oo, source);
    CHECK(result.ids == plain);
}

// The stated confidence (BlockDrafter::seed_chain_survival -> Arbiter::seed_model_survival) raises the chain arm's
// expected tokens of the first decision; with no seed the flat prior prices it.
struct NullChain final : strix::spec::ChainDrafter {
    void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override { out.assign(k, 0U); }
    void accept(std::span<const std::uint32_t>) override {}
};
void check_survival_seed() {
    strix::spec::BlockConfig bc;
    bc.max_block = 8;
    bc.arbiter.windows = {1, 2, 3, 4, 5, 6, 7, 8};
    bc.copy = false;
    bc.hybrid = false;
    bc.chain_max_k = 7;
    bc.fixed_costs = true;
    bc.chain_seed_step_ms = 6.1;
    bc.chain_seed_flush_ms = 9.6;
    NullChain a, b;
    strix::spec::BlockDrafter flat(bc, &a), seeded(bc, &b);
    for (std::uint32_t r = 1; r <= 8; ++r) {
        flat.seed_verify_ms(r, 57.7 + 11.6 * (r - 1U));
        seeded.seed_verify_ms(r, 57.7 + 11.6 * (r - 1U));
    }
    const std::vector<double> high(7, 0.95);
    seeded.seed_chain_survival(high, 64.0);
    const std::vector<std::uint32_t> stream{1, 2, 3};
    flat.commit(stream);
    seeded.commit(stream);
    strix::spec::StepParams p;
    p.max_rows = 8;
    p.context = 3;
    const auto bf = flat.next(p);
    const auto bs = seeded.next(p);
    CHECK(bs.decision.expected_tokens > bf.decision.expected_tokens);
    CHECK(bs.decision.k >= bf.decision.k && bs.decision.k > 1U);
    std::printf("chain survival seed: first decision k %u -> %u, expected tokens %.2f -> %.2f\n", bf.decision.k, bs.decision.k,
                bf.decision.expected_tokens, bs.decision.expected_tokens);
}
// The verify window's batched token keys + group tail for the closing rows only (Forward::cache_vrows) and the Engram window
// form's pad fallback: the closing rows are exactly the rows whose position closes a group of `ratio` slots (the per-row loop's
// index_keys pooled at those rows and only there), in row order, each group closed once, and the pool reads slots <= its own
// position (every ring slot stored before the reads, the order check_rings replays).
void check_window_groups() {
    namespace rows = strix::hy4::hipbind::rows;
    for (std::uint32_t ratio : {4U, 8U})
        for (std::uint32_t R = 1; R <= rows::kMaxVerifyRows; ++R)
            for (std::uint32_t p0 = 0; p0 < 64; ++p0) {
                std::uint32_t closing = 0, last_group = 0;
                for (std::uint32_t r = 0; r < R; ++r) {
                    const auto w = rows::position_words(p0 + r, ratio);
                    if (!rows::closes_group(p0 + r, ratio)) continue;
                    CHECK(w[2] * ratio + ratio - 1U == p0 + r);  // the closing group's last slot is this row
                    CHECK(closing == 0U || w[2] == last_group + 1U);
                    last_group = w[2];
                    ++closing;
                }
                CHECK(closing == (p0 + R) / ratio - p0 / ratio);
            }
    const std::vector<std::uint32_t> toks{5, 6, 7, 0, 9, 10, 11, 12};
    CHECK(rows::window_has_pad(toks, 0, 8, 0U));
    CHECK(rows::window_has_pad(toks, 3, 1, 0U));
    CHECK(!rows::window_has_pad(toks, 4, 4, 0U));
    CHECK(!rows::window_has_pad(toks, 0, 3, 0U));
}

// Start order of the MTP + DFly2 selector (ordered_arms). The block arm's room predicate has the shape of
// Forward::dfly_room: no window below two rows (anchor + one draft). Asked at one row, the order was always MTP first.
void check_dfly_first() {
    class Idle final : public strix::spec::ChainDrafter {
    public:
        void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override { out.assign(k, 0U); }
        void accept(std::span<const std::uint32_t>) override {}
    } mtp_chain, block_chain;
    constexpr std::int64_t kMin = 8192;  // a policy threshold that admits DFly2 first (the model data's value is checked below)
    const auto arms_at = [&](std::function<bool(std::uint64_t, std::uint32_t)> room, std::uint64_t prompt_tokens, bool pair,
                             std::int64_t min_context) {
        strix::spec::ChainArm mtp{&mtp_chain, "mtp"};
        strix::spec::ChainArm block{&block_chain, "dfly", 2.5, true};
        block.available = std::move(room);
        return hb::rows::ordered_arms(std::move(mtp), std::move(block), prompt_tokens, pair, min_context);
    };
    const auto arms = [&](std::function<bool(std::uint64_t, std::uint32_t)> room, std::uint64_t prompt_tokens, bool pair) {
        return arms_at(std::move(room), prompt_tokens, pair, kMin);
    };
    const auto room = [](std::uint64_t, std::uint32_t width) { return width >= hb::rows::kBlockMinRows; };
    constexpr std::uint64_t kLong = std::uint64_t{1} << 20;
    CHECK(hb::rows::dfly_first(kLong, false, kMin));
    // Model data: 0 = never (k-hy4-t1: DFly2 first lost to MTP first at 8,192 and 32,500 on one node, ids equal).
    CHECK(!hb::rows::dfly_first(kLong, false));
    CHECK(arms_at(room, kLong, false, strix::hy4::draft_data::block_first_min_context)[0].name == "mtp");
    const auto first = arms(room, kLong, false);
    CHECK(first[0].name == "dfly" && first[1].name == "mtp");
    CHECK(first[0].probe_min_tokens == 0.0);  // the incumbent carries no probe gate
    const auto unseen = arms({}, kLong, false);  // no room predicate: available everywhere
    CHECK(unseen[0].name == "dfly");
    const auto refused = arms([](std::uint64_t, std::uint32_t) { return false; }, kLong, false);
    CHECK(refused[0].name == "mtp" && refused[1].probe_min_tokens == 2.5);
    CHECK(arms(room, kLong, true)[0].name == "mtp");  // pair: MTP first
    CHECK(arms(room, 0U, false)[0].name == "mtp");    // short prompt: MTP first
    std::printf("dfly first: long prompt starts dfly with the dfly_room predicate shape; refused / pair / short start mtp\n");
}

// DFly2 v4.1 (block=7, sample_from_anchor=true, logit_correction=true) through DflySource / DflyForward / block_arm /
// spec_decode: policy auto-detection from Forward::dfly_policy(), rows_needed == k (not k + 1), override bounds,
// confidence trimming, and exact greedy ID parity against plain decode.
void check_dfly_v41_source(double row_ms, std::uint32_t expected_k) {
    struct FakeDflyForward {
        struct Cfg { std::uint32_t hidden = 4; } cfg;
        strix::spec::BlockPolicy pol = strix::spec::hy4_dfly2_v41();
        bool conf_on = true;
        std::vector<std::uint32_t> hist, greedy;
        std::vector<float> hidden_rows;
        std::uint32_t p0 = 0, rows = 0, pred = ~0U;
        std::uint64_t calls = 0;
        std::uint32_t max_k_seen = 0;
        std::function<void(const float*, std::uint32_t, std::uint32_t)> sink;

        static std::uint32_t next(const std::vector<std::uint32_t>& h) {
            const auto n = static_cast<std::uint32_t>(h.size());
            if (n % 13U == 0U) return 100U + n % 5U;
            return (h.back() + 1U) % 11U;
        }
        const Cfg& config() const { return cfg; }
        const strix::spec::BlockPolicy& dfly_policy() const { return pol; }
        bool dfly_confidence() const { return conf_on; }
        std::uint32_t position() const { return static_cast<std::uint32_t>(hist.size()); }
        const float* rows_hidden() const { return hidden_rows.data(); }
        void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> s) { sink = std::move(s); }
        void dfly_hidden(const float*, std::uint32_t p) { pred = p; }
        bool dfly_room(std::uint64_t p, std::uint32_t R) const {
            const std::uint32_t min_r = pol.anchor_proposes ? 1U : 2U;
            return p > 0U && R >= min_r && R <= hb::rows::kMaxVerifyRows && pred == p - 1U;
        }
        void dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out, float* conf,
                        std::span<const std::uint32_t> prefix = {}) {
            const auto n = static_cast<std::uint32_t>(prefix.size());
            const std::uint32_t R = strix::spec::rows_needed(pol, n, k);
            CHECK(dfly_room(p, R));
            CHECK(p == hist.size());
            ++calls;
            if (n != 0U) {
                ++hybrid_calls;
                max_prefix_seen = std::max(max_prefix_seen, n);
            }
            max_k_seen = std::max(max_k_seen, k);
            auto sim = hist;
            sim.push_back(anchor);
            sim.insert(sim.end(), prefix.begin(), prefix.end());
            for (std::uint32_t j = 0; j < k; ++j) {
                const std::uint32_t tok = (j < 6U || (p % 5U) != 0U) ? next(sim) : (next(sim) + 1U);
                out[j] = tok;
                if (conf) conf[j] = (j < 6U || (p % 5U) != 0U) ? 0.95F : 0.15F;
                sim.push_back(tok);
            }
        }
        std::uint64_t hybrid_calls = 0;
        std::uint32_t max_prefix_seen = 0;
        std::uint64_t dfly_blocks() const { return calls; }
        double dfly_ms() const { return double(calls) * 2.0; }
        void forward_rows(std::span<const std::uint32_t> toks, bool) {
            p0 = static_cast<std::uint32_t>(hist.size());
            rows = static_cast<std::uint32_t>(toks.size());
            greedy.clear();
            hidden_rows.assign(rows * cfg.hidden, 1.0F);
            for (const auto t : toks) {
                hist.push_back(t);
                greedy.push_back(next(hist));
            }
        }
        std::span<const std::uint32_t> rows_greedy() const { return greedy; }
        void commit_rows(std::uint32_t k) {
            hist.resize(p0 + k);
            rows = 0;
        }
    };

    const std::vector<std::uint32_t> prompt{0, 1, 2, 3, 4, 5, 6, 7};
    const std::uint32_t n = 120;
    std::vector<std::uint32_t> plain{FakeDflyForward::next(prompt)};
    {
        auto h = prompt;
        while (plain.size() < n) {
            h.push_back(plain.back());
            plain.push_back(FakeDflyForward::next(h));
        }
    }

    FakeDflyForward f;
    // Policy selection & override validation
    const auto p_default = hb::rows::dfly_policy_for(f, 0U);
    CHECK(p_default.block == 7U && p_default.anchor_proposes && p_default.logit_correction &&
          p_default.fusion == strix::spec::Fusion::fuse012);
    const auto p_sub = hb::rows::dfly_policy_for(f, 5U);
    CHECK(p_sub.block == 5U && p_sub.anchor_proposes);
    bool threw_over = false;
    try { (void)hb::rows::dfly_policy_for(f, 8U); }
    catch (const std::invalid_argument&) { threw_over = true; }
    CHECK(threw_over);

    // End-to-end speculative decode with DflySource v4.1 (including k=7 draft block + confidence + exact IDs)
    hb::rows::DflySource<FakeDflyForward> dsrc(f, 0U);
    dsrc.install(prompt);
    f.hist = prompt;
    std::vector<float> prompt_h(prompt.size() * f.cfg.hidden, 1.0F);
    f.sink(prompt_h.data(), 0U, static_cast<std::uint32_t>(prompt.size()));
    dsrc.finish_prompt(plain[0]);

    hb::rows::SpecOptions o;
    o.max_rows = hb::rows::kMaxVerifyRows;
    o.copy = false;
    for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(50.0 + row_ms * (r - 1U));
    const auto res = hb::rows::spec_decode(f, prompt, plain[0], n, hb::rows::block_options(o), dsrc);
    CHECK(res.ids == plain);
    CHECK(f.calls > 0U && f.max_k_seen == expected_k);
    CHECK(res.accepted > 0U && res.chain_calls == f.calls);
    std::printf("dfly v4.1 source: block=7 anchor_proposes ids == plain (%u ids, %llu blocks, max_k=%u, accepted=%llu) PASS\n",
                n, static_cast<unsigned long long>(f.calls), f.max_k_seen, static_cast<unsigned long long>(res.accepted));
}

// P0-2a (fixed): block_lookup_fallback stays conditionally gated on !dfly_room with base=false so:
//   - DFly2 stays arm 0 / base_ (never retired under uncalibrated ArmSelector, and never interrupted at pass 8
//     while winning);
//   - LaneSpeculator keeps c.copy enabled inside DFly2 during normal decode (both uncalibrated and steady);
//   - Lookup takes over cleanly whenever DFly2 lacks shared-KV room and cannot be retired while DFly2 is unavailable.
void check_block_lookup_fallback_availability() {
    NullChain chain;
    hb::rows::SpecOptions o;
    for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(50.0 + 10.0 * (r - 1U));
    const auto block = hb::rows::block_arm(chain, strix::spec::hy4_dfly2_v41(), hb::rows::block_options(o),
        [](std::uint64_t pos, std::uint32_t width) { return pos < 100U && width >= 1U; }, false);
    CHECK(block.probe_min_tokens == 0.0);
    for (bool pair : {false, true}) {
        const auto probe = hb::rows::block_arm(chain, strix::spec::hy4_dfly2_v41(), hb::rows::block_options(o),
                                               block.available, true, pair);
        CHECK(probe.probe_min_tokens == 1.5);
    }
    CHECK(block.available(10U, 2U));
    CHECK(!block.available(150U, 2U));

    const auto fallback = hb::rows::block_lookup_fallback(block);
    CHECK(fallback.chain == nullptr && fallback.name == "lookup" && fallback.copy && !fallback.base);
    CHECK(fallback.available && !fallback.available(10U, 2U) && fallback.available(150U, 2U));
    CHECK(fallback.probe_max_tokens <= 1.5);

    // Uncalibrated ArmSelector (default retire_after == 2, exit_after == 3, first_probe == 8):
    //  1. 10 consecutive 1-token passes on "dfly" (arm 0) must NEVER retire or exit arm 0.
    {
        strix::spec::ArmSelector selector;  // default uncalibrated config (retire_after=2, exit_after=3)
        CHECK(selector.config().retire_after == 2U && selector.config().exit_after == 3U);
        const auto i0 = selector.add(block.name, block.probe_min_tokens, block.available, block.wins_ties,
                                     block.probe_max_tokens);
        const auto i1 = selector.add(fallback.name, fallback.probe_min_tokens, fallback.available, fallback.wins_ties,
                                     fallback.probe_max_tokens);
        if (fallback.base) selector.set_base(i1);
        CHECK(i0 == 0U && i1 == 1U && selector.base() == 0U);
        for (std::uint32_t pass = 0; pass < 10U; ++pass) {
            const auto picked = selector.begin_pass(10U + pass, 8U);
            CHECK(picked == 0U);
            selector.end_pass_count(picked, 1U, 50.0);
        }
        CHECK(!selector.retired(0U) && selector.retirements() == 0U && selector.active() == 0U);
        CHECK(selector.stats(0U).passes == 10U && selector.stats(1U).passes == 0U);
    }

    //  2. Winning "dfly" (5 tokens/pass) must NOT be interrupted at pass 8 (first_probe) by a lookup probe.
    {
        strix::spec::ArmSelector selector;
        CHECK(selector.config().first_probe == 8U);
        (void)selector.add(block.name, block.probe_min_tokens, block.available, block.wins_ties, block.probe_max_tokens);
        (void)selector.add(fallback.name, fallback.probe_min_tokens, fallback.available, fallback.wins_ties,
                           fallback.probe_max_tokens);
        for (std::uint32_t pass = 0; pass < 20U; ++pass) {
            const auto picked = selector.begin_pass(10U + pass, 8U);
            CHECK(picked == 0U);
            selector.end_pass_count(picked, 5U, 55.0);
        }
        CHECK(selector.stats(0U).passes == 20U && selector.stats(1U).probes == 0U && selector.stats(1U).passes == 0U);
    }

    //  3. When dfly_room == false for 10 consecutive 1-token passes, lookup serves safely without being retired,
    //     and returns control to dfly as soon as dfly_room becomes true again.
    {
        bool room_ok = true;
        const auto dyn_block = hb::rows::block_arm(chain, strix::spec::hy4_dfly2_v41(), hb::rows::block_options(o),
            [&](std::uint64_t, std::uint32_t width) { return room_ok && width >= 1U; }, false);
        const auto dyn_fallback = hb::rows::block_lookup_fallback(dyn_block);
        strix::spec::ArmSelector selector;
        (void)selector.add(dyn_block.name, dyn_block.probe_min_tokens, dyn_block.available, dyn_block.wins_ties,
                           dyn_block.probe_max_tokens);
        (void)selector.add(dyn_fallback.name, dyn_fallback.probe_min_tokens, dyn_fallback.available,
                           dyn_fallback.wins_ties, dyn_fallback.probe_max_tokens);
        // Start with dfly winning, then drop room_ok for 10 dry passes, then restore room_ok.
        for (std::uint32_t pass = 0; pass < 4U; ++pass) {
            const auto picked = selector.begin_pass(10U + pass, 8U);
            CHECK(picked == 0U);
            selector.end_pass_count(picked, 4U, 50.0);
        }
        room_ok = false;
        for (std::uint32_t pass = 0; pass < 10U; ++pass) {
            const auto picked = selector.begin_pass(20U + pass, 8U);
            CHECK(picked == 1U);
            selector.end_pass_count(picked, 1U, 50.0);
        }
        CHECK(!selector.retired(0U) && !selector.retired(1U) && selector.retirements() == 0U);
        room_ok = true;
        const auto resumed = selector.begin_pass(30U, 8U);
        CHECK(resumed == 0U);
    }
    std::printf("block_lookup_fallback availability: !room + dfly non-retiring + no pass-8 probe PASS\n");
}

// P0-2b: Causal hybrid copy+DFly2 v4.1 (prefix_in_block):
//  1. STRIX_HY4_DFLY_HYBRID default-on enables prefix_in_block & BlockConfig::hybrid; =0 cleanly rolls back.
//  2. Direct DflyForward + ParallelBlockDrafter composition: m copied tokens occupy block[1..m], DFly2 drafts the
//     exact novel continuation m..k-1, and m=0 produces zero-regression parity.
//  3. End-to-end spec_decode on a partially repetitive stream fires hybrid copy+DFly2 blocks with exact greedy IDs,
//     while a non-repetitive stream (0 lookup hits) shows zero regression and STRIX_HY4_DFLY_HYBRID=0 disables hybrid.
void check_dfly_v41_hybrid_prefix_composition() {
    const char* key = "STRIX_HY4_DFLY_HYBRID";
    const char* raw = strix::envcfg::text(key);
    const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
    struct RestoreEnv {
        const char* k;
        std::optional<std::string> v;
        ~RestoreEnv() { strix::env_arms::set_env(k, v); }
    } restore{key, saved};

    // 1. Default-on and rollback switch
    strix::env_arms::set_env(key, std::nullopt);
    const auto pol_on = strix::spec::hy4_dfly2_v41();
    CHECK(pol_on.prefix_in_block && pol_on.mask == strix::spec::BlockMask::causal && pol_on.anchor_proposes);
    CHECK(strix::spec::parallel_block_config(pol_on, 4.5).hybrid);
    strix::env_arms::set_env(key, "0");
    const auto pol_off = strix::spec::hy4_dfly2_v41();
    CHECK(!pol_off.prefix_in_block);
    CHECK(!strix::spec::parallel_block_config(pol_off, 4.5).hybrid);
    strix::env_arms::set_env(key, std::nullopt);

    // 2. Hybrid fake target: repeats a 5-token structural tag [200..204] every 9 tokens followed by 4 novel
    //    deterministic tokens (mimicking HTML tags / JSON keys followed by novel values). Once the anchor lands
    //    after [200, 201] (matching min_match=2), lookup proposes [202, 203, 204] (m <= 3 copied tokens) and
    //    DFly2 v4.1 drafts the novel continuation in the same causal block!
    struct HybridDflyForward {
        struct Cfg { std::uint32_t hidden = 4; } cfg;
        strix::spec::BlockPolicy pol = strix::spec::hy4_dfly2_v41();
        bool conf_on = false;
        bool repetitive = true;
        std::vector<std::uint32_t> hist, greedy;
        std::vector<float> hidden_rows;
        std::uint32_t p0 = 0, rows = 0, pred = ~0U;
        std::uint64_t calls = 0, hybrid_calls = 0;
        std::vector<std::uint32_t> last_prefix;
        std::uint32_t last_k = 0;
        std::function<void(const float*, std::uint32_t, std::uint32_t)> sink;

        std::uint32_t next(const std::vector<std::uint32_t>& h) const {
            const auto n = static_cast<std::uint32_t>(h.size());
            if (!repetitive) return 500U + n;  // strictly unique stream: 0 lookup hits
            const std::uint32_t slot = n % 9U;
            if (slot < 5U) return 200U + slot;
            return 1000U + n * 3U + slot;      // novel continuation after the 5-token repeated tag
        }
        const Cfg& config() const { return cfg; }
        const strix::spec::BlockPolicy& dfly_policy() const { return pol; }
        bool dfly_confidence() const { return conf_on; }
        std::uint32_t position() const { return static_cast<std::uint32_t>(hist.size()); }
        const float* rows_hidden() const { return hidden_rows.data(); }
        void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> s) { sink = std::move(s); }
        void dfly_hidden(const float*, std::uint32_t p) { pred = p; }
        bool dfly_room(std::uint64_t p, std::uint32_t R) const {
            return p > 0U && R >= 1U && R <= hb::rows::kMaxVerifyRows && pred == p - 1U;
        }
        void dfly_block(std::uint32_t anchor, std::uint32_t p, std::uint32_t k, std::uint32_t* out, float*,
                        std::span<const std::uint32_t> prefix = {}) {
            const auto m = static_cast<std::uint32_t>(prefix.size());
            const std::uint32_t R = strix::spec::rows_needed(pol, m, k);
            CHECK(R == m + k && m + k <= pol.block);
            CHECK(dfly_room(p, R) && p == hist.size());
            ++calls;
            if (m != 0U) ++hybrid_calls;
            last_prefix.assign(prefix.begin(), prefix.end());
            last_k = k;
            auto sim = hist;
            sim.push_back(anchor);
            sim.insert(sim.end(), prefix.begin(), prefix.end());
            for (std::uint32_t j = 0; j < k; ++j) {
                // Without a copied prefix, miss on slot 2..4 of the repeated tag so proven lookup + causal
                // DFly2 continuation strictly beats both pure lookup and pure DFly2.
                const std::uint32_t truth = next(sim);
                const bool miss = repetitive && m == 0U && ((sim.size() % 9U) >= 2U && (sim.size() % 9U) < 5U);
                const std::uint32_t tok = miss ? (truth + 1U) : truth;
                out[j] = tok;
                sim.push_back(tok);
            }
        }
        std::uint64_t dfly_blocks() const { return calls; }
        double dfly_ms() const { return double(calls) * 2.0; }
        void forward_rows(std::span<const std::uint32_t> toks, bool) {
            p0 = static_cast<std::uint32_t>(hist.size());
            rows = static_cast<std::uint32_t>(toks.size());
            greedy.clear();
            hidden_rows.assign(rows * cfg.hidden, 1.0F);
            for (const auto t : toks) {
                hist.push_back(t);
                greedy.push_back(next(hist));
            }
        }
        std::span<const std::uint32_t> rows_greedy() const { return greedy; }
        void commit_rows(std::uint32_t k) {
            hist.resize(p0 + k);
            rows = 0;
        }
    };

    // 2a. Direct DflyForward + ParallelBlockDrafter prefix composition check (m = 2 copied tokens, k = 5 novel)
    {
        HybridDflyForward f;
        // Prompt length 11 so hist ends with [200, 201] and anchor=202; copied=[203, 204] -> 5 novel drafts
        f.hist = {200U, 201U, 202U, 203U, 204U, 10U, 11U, 12U, 13U, 200U, 201U};
        f.pred = 10U;
        hb::rows::DflyForward<HybridDflyForward> dfwd(f);
        strix::spec::ParallelBlockDrafter pbd(f.pol, dfwd);
        const std::uint32_t anchor = 202U;
        pbd.start(anchor, f.hist.size());
        const std::array<std::uint32_t, 2> copied{203U, 204U};
        std::vector<std::uint32_t> out;
        // Two copied slots plus six requested exceed the seven v4.1 scales. Only slots 2..6 may reach forward.
        pbd.draft(copied, 6U, out);
        CHECK(f.calls == 1U && f.hybrid_calls == 1U && f.last_k == 5U &&
              f.last_prefix == std::vector<std::uint32_t>({203U, 204U}));
        CHECK(out.size() == 5U);
        auto sim = f.hist;
        sim.push_back(anchor);
        sim.insert(sim.end(), copied.begin(), copied.end());
        for (std::uint32_t j = 0; j < 5U; ++j) {
            const std::uint32_t want = f.next(sim);
            CHECK(out[j] == want);
            sim.push_back(want);
        }
        // m = 0 check (no prefix): drafts all 7 tokens from anchor
        pbd.draft({}, 7U, out);
        CHECK(f.calls == 2U && f.hybrid_calls == 1U && f.last_prefix.empty() && out.size() == 7U);
    }

    // 2b. End-to-end spec_decode: partially repetitive stream engages causal hybrid copy+DFly2 with exact IDs
    const auto run_e2e = [&](bool repetitive, bool allow_hybrid) {
        strix::env_arms::set_env(key, allow_hybrid ? std::nullopt : std::optional<std::string>("0"));
        HybridDflyForward f;
        f.repetitive = repetitive;
        // Seed prompt with 4 occurrences of the 5-token tag so lookup has clean matches after [200, 201]
        std::vector<std::uint32_t> prompt;
        for (std::uint32_t i = 0; i < 36U; ++i) {
            const std::uint32_t slot = i % 9U;
            if (!repetitive) prompt.push_back(100U + i);
            else if (slot < 5U) prompt.push_back(200U + slot);
            else prompt.push_back(300U + i);
        }
        const std::uint32_t n = 220U;
        std::vector<std::uint32_t> plain;
        {
            auto h = prompt;
            plain.push_back(f.next(h));
            while (plain.size() < n) {
                h.push_back(plain.back());
                plain.push_back(f.next(h));
            }
        }
        hb::rows::DflySource<HybridDflyForward> dsrc(f, 0U);
        dsrc.install(prompt);
        f.hist = prompt;
        std::vector<float> prompt_h(prompt.size() * f.cfg.hidden, 1.0F);
        f.sink(prompt_h.data(), 0U, static_cast<std::uint32_t>(prompt.size()));
        dsrc.finish_prompt(plain[0]);

        hb::rows::SpecOptions o;
        o.max_rows = hb::rows::kMaxVerifyRows;
        o.copy = true;
        for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(50.0 + 4.0 * (r - 1U));
        auto bo = hb::rows::block_options(o);
        bo.chain_flush_ms = 4.5;
        bo.chain_step_ms = 0.05;
        const auto res = hb::rows::spec_decode(f, prompt, plain[0], n, bo, dsrc);
        CHECK(res.ids == plain);
        std::uint64_t hybrid_steps = 0;
        for (const auto& st : res.steps)
            if (st.copy > 0U && st.ext > 0U) ++hybrid_steps;
        return std::tuple{f.calls, f.hybrid_calls, hybrid_steps, res.accepted};
    };

    const auto [rep_calls, rep_hyb, rep_hyb_steps, rep_acc] = run_e2e(true, true);
    CHECK(rep_calls > 0U && rep_hyb > 0U && rep_hyb_steps > 0U && rep_acc > 0U);
    // Rollback with STRIX_HY4_DFLY_HYBRID=0 disables hybrid blocks while preserving exact IDs
    const auto [rb_calls, rb_hyb, rb_hyb_steps, rb_acc] = run_e2e(true, false);
    CHECK(rb_calls > 0U && rb_hyb == 0U && rb_hyb_steps == 0U && rb_acc > 0U);
    // Zero regression when lookup finds 0 tokens: pure DFly2 runs with 0 hybrid overhead and exact IDs
    const auto [norep_calls, norep_hyb, norep_hyb_steps, norep_acc] = run_e2e(false, true);
    CHECK(norep_calls > 0U && norep_hyb == 0U && norep_hyb_steps == 0U && norep_acc > 0U);
    std::printf("dfly v4.1 hybrid prefix: repetitive hybrid=%llu/%llu steps=%llu, rollback hybrid=%llu, non-rep hybrid=%llu PASS\n",
                static_cast<unsigned long long>(rep_hyb), static_cast<unsigned long long>(rep_calls),
                static_cast<unsigned long long>(rep_hyb_steps), static_cast<unsigned long long>(rb_hyb),
                static_cast<unsigned long long>(norep_hyb));
}

void check_tp_dfly_shard_switch_and_lockstep() {
    // 1. Strict boolean gate STRIX_HY4_TP_DFLY_SHARD (default true; rollback =0; rejects unknown values).
    {
        const char* key = "STRIX_HY4_TP_DFLY_SHARD";
        const char* raw = strix::envcfg::text(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        CHECK(hb::rows::tp_dfly_shard_enabled());
        strix::env_arms::set_env(key, "0");
        CHECK(!hb::rows::tp_dfly_shard_enabled());
        strix::env_arms::set_env(key, "false");
        CHECK(!hb::rows::tp_dfly_shard_enabled());
        strix::env_arms::set_env(key, "off");
        CHECK(!hb::rows::tp_dfly_shard_enabled());
        strix::env_arms::set_env(key, "1");
        CHECK(hb::rows::tp_dfly_shard_enabled());
        strix::env_arms::set_env(key, "true");
        CHECK(hb::rows::tp_dfly_shard_enabled());
        bool threw = false;
        strix::env_arms::set_env(key, "maybe");
        try {
            (void)hb::rows::tp_dfly_shard_enabled();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
        strix::env_arms::set_env(key, saved);
    }

    // 2. Two-rank lockstep simulation of sharded DFly2 (PairVerifyLeader + kBlockDraft + pair_follow),
    // verifying hidden predecessor sync on commit, exact proposal hash cross-check even with Rank-0
    // confidence trimming, set_dfly_tp RAII toggle, and ids == plain.
    struct SimPipe {
        std::mutex mu;
        std::condition_variable cv;
        std::array<std::vector<std::uint8_t>, 2> slot;
        std::array<std::uint64_t, 2> seq{0, 0};
        std::array<std::uint64_t, 2> consumed{0, 0};
        bool aborted = false;
        void abort() {
            std::lock_guard<std::mutex> lk(mu);
            aborted = true;
            cv.notify_all();
        }
        void exchange(std::uint32_t rank, const std::uint8_t* mine, std::uint8_t* peer, std::size_t bytes) {
            std::unique_lock<std::mutex> lk(mu);
            const std::uint64_t next_seq = seq[rank] + 1U;
            cv.wait(lk, [&] { return aborted || consumed[rank] == seq[rank]; });
            if (aborted) throw std::runtime_error("sim pipe aborted");
            slot[rank].assign(mine, mine + bytes);
            seq[rank] = next_seq;
            cv.notify_all();
            cv.wait(lk, [&] { return aborted || seq[1U - rank] >= next_seq; });
            if (aborted) throw std::runtime_error("sim pipe aborted");
            std::copy_n(slot[1U - rank].data(), bytes, peer);
            consumed[1U - rank] = next_seq;
            cv.notify_all();
        }
    };

    struct SimShardedDflyForward {
        struct Cfg { std::uint32_t hidden = 4; } cfg;
        strix::spec::BlockPolicy pol = strix::spec::hy4_dfly2_v41();
        std::vector<std::uint32_t> hist, greedy;
        std::vector<float> rows_h, pred_h;
        std::uint32_t p0 = 0, rows = 0, pred = ~0U;
        bool dfly_tp_active = false;
        std::uint64_t dfly_calls = 0;
        std::function<void(const float*, std::uint32_t, std::uint32_t)> sink;

        static std::uint32_t next(const std::vector<std::uint32_t>& h) {
            const auto n = static_cast<std::uint32_t>(h.size());
            return (h.back() * 7U + n * 3U + 5U) % 53U;
        }
        const Cfg& config() const { return cfg; }
        const strix::spec::BlockPolicy& dfly_policy() const { return pol; }
        bool dfly_confidence() const { return true; }
        std::uint32_t position() const { return static_cast<std::uint32_t>(hist.size()); }
        bool dfly_room(std::uint64_t p, std::uint32_t R) const {
            return R >= 1U && p > 0U && pred == static_cast<std::uint32_t>(p - 1U);
        }
        void set_dfly_tp(bool on) { dfly_tp_active = on; }
        void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> s) { sink = std::move(s); }
        void dfly_hidden(const float* row, std::uint32_t p) {
            pred_h.assign(row, row + cfg.hidden);
            pred = p;
        }
        const float* rows_hidden() const { return rows_h.data(); }
        void forward_rows(std::span<const std::uint32_t> toks, bool) {
            p0 = position();
            rows = static_cast<std::uint32_t>(toks.size());
            greedy.clear();
            rows_h.assign(std::size_t{rows} * cfg.hidden, 0.0F);
            for (std::uint32_t r = 0; r < rows; ++r) {
                hist.push_back(toks[r]);
                greedy.push_back(next(hist));
                rows_h[std::size_t{r} * cfg.hidden] = static_cast<float>(p0 + r);
            }
        }
        std::span<const std::uint32_t> rows_greedy() const { return greedy; }
        void commit_rows(std::uint32_t k) {
            hist.resize(p0 + k);
            rows = 0;
        }
        void dfly_block(std::uint32_t anchor, std::uint32_t pos, std::uint32_t k, std::uint32_t* out,
                        float* confidence = nullptr, std::span<const std::uint32_t> prefix = {}) {
            if (!dfly_tp_active) throw std::logic_error("sim: set_dfly_tp not active");
            if (pred != pos - 1U || pred_h.empty() || pred_h[0] != static_cast<float>(pos - 1U))
                throw std::logic_error("sim: predecessor hidden mismatch");
            ++dfly_calls;
            auto sim = hist;
            sim.push_back(anchor);
            sim.insert(sim.end(), prefix.begin(), prefix.end());
            for (std::uint32_t j = 0; j < k; ++j) {
                const std::uint32_t tok = (j == 4U) ? ((next(sim) + 1U) % 53U) : next(sim);
                out[j] = tok;
                sim.push_back(tok);
                if (confidence != nullptr) confidence[j] = j < 3U ? 0.92F : 0.15F;
            }
        }
        std::uint64_t dfly_blocks() const { return dfly_calls; }
        double dfly_ms() const { return static_cast<double>(dfly_calls) * 4.0; }
    };

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::uint32_t gen = 64U;
    std::vector<std::uint32_t> plain;
    {
        auto h = prompt;
        plain.push_back(SimShardedDflyForward::next(h));
        while (plain.size() < gen) {
            h.push_back(plain.back());
            plain.push_back(SimShardedDflyForward::next(h));
        }
    }
    SimShardedDflyForward f0, f1;
    std::vector<float> ph(prompt.size() * f0.cfg.hidden, 0.0F);
    for (std::size_t i = 0; i < prompt.size(); ++i) ph[i * f0.cfg.hidden] = static_cast<float>(i);

    hb::rows::DflySource<SimShardedDflyForward> d0(f0, 0U);
    d0.install(prompt);
    f0.hist = prompt;
    f0.sink(ph.data(), 0U, static_cast<std::uint32_t>(prompt.size()));
    d0.finish_prompt(plain[0]);

    // Rank 1 only needs dfly_hidden primed (just like hy4_rows_main / hy4_rank_main).
    hb::rows::DflySource<SimShardedDflyForward> d1(f1, 0U);
    d1.install(prompt);
    f1.hist = prompt;
    hb::rows::PromptFeed& feed = d1;
    CHECK(feed.last_row_only());
    const auto last_pos = static_cast<std::uint32_t>(prompt.size() - 1U);
    feed.skip_prefix(last_pos);
    f1.sink(ph.data() + last_pos * f1.cfg.hidden, last_pos, 1U);
    d1.finish_prompt(plain[0]);
    CHECK(f0.pred == f1.pred && f0.pred_h == f1.pred_h && f1.pred == last_pos);

    SimPipe pipe;
    strix::spec::pair_round::Exchange ex0 = [&](const std::uint8_t* m, std::uint8_t* p) {
        pipe.exchange(0U, m, p, strix::spec::pair_round::kMessageBytes);
    };
    strix::spec::pair_round::Exchange ex1 = [&](const std::uint8_t* m, std::uint8_t* p) {
        pipe.exchange(1U, m, p, strix::spec::pair_round::kMessageBytes);
    };

    hb::rows::SpecOptions o;
    o.max_rows = hb::rows::kMaxVerifyRows;
    for (std::uint32_t r = 1; r <= o.max_rows; ++r) o.verify_ms.push_back(25.0 + 4.0 * (r - 1U));
    auto bo = hb::rows::block_options(o);
    bo.dfly_tp = true;

    strix::spec::pair_round::FollowResult fr{};
    std::exception_ptr r1_err;
    std::thread t1([&] {
        try {
            fr = hb::rows::spec_follow(f1, ex1, true);
        } catch (...) {
            r1_err = std::current_exception();
            pipe.abort();
        }
    });
    hb::rows::SpecResult res{};
    std::exception_ptr r0_err;
    try {
        res = hb::rows::spec_decode(f0, prompt, plain[0], gen, bo, d0, &ex0);
    } catch (...) {
        r0_err = std::current_exception();
        pipe.abort();
    }
    t1.join();
    if (r0_err) std::rethrow_exception(r0_err);
    if (r1_err) std::rethrow_exception(r1_err);

    CHECK(res.ids == plain);
    CHECK(f0.dfly_calls > 0U && f0.dfly_calls == f1.dfly_calls);
    CHECK(fr.drafts == f0.dfly_calls);
    CHECK(f0.position() == f1.position());
    CHECK(!f0.dfly_tp_active && !f1.dfly_tp_active);
    std::printf("tp dfly shard switch + 2-rank lockstep: calls=%llu/%llu drafts=%llu ids_equal=1 PASS\n",
                static_cast<unsigned long long>(f0.dfly_calls), static_cast<unsigned long long>(f1.dfly_calls),
                static_cast<unsigned long long>(fr.drafts));
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto tiny = strix::hy4::Config::tiny();
        check_rings(tiny, "tiny");
        auto wide = tiny;
        wide.window = 512;  // the pack's sliding window: ring 1024 with 8 verify rows, 512 (clobbered) with one
        check_rings(wide, "window 512");
        if (argc > 1 && std::filesystem::exists(argv[1])) check_rings(strix::hy4::Config::from_gguf(argv[1]), "pack");
        check_expert_union_switch();
        check_tp_verify_split_head_switch();
        check_tp_push2_switches();
        check_verify_fusion_switches();
        check_rows_target_device_logits();
        check_words();
        check_window_groups();
        check_nextn_rows(wide, "window 512");
        check_spec();
        check_spec_mtp();
        check_survival_seed();
        check_dfly_first();
        // The rising curve prices six proposals. Flat verify prices exercise the full block.
        check_dfly_v41_source(12.0, 6U);
        check_dfly_v41_source(0.0, 7U);
        check_block_lookup_fallback_availability();
        check_dfly_v41_hybrid_prefix_composition();
        check_tp_dfly_shard_switch_and_lockstep();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("hy4 rows tests PASS\n");
    return 0;
}
