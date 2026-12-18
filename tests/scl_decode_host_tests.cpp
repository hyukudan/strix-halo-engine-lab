// SCL decode controller (strix/quality/scl_decode.hpp) over the shared EngineVerifyTarget's scored windows: the keep
// path is the plain decode (no window, same ids), the lookahead's windows are discarded (keep 0) and leave the committed
// stream as the plain decoder's, the contrast and lookahead levels change the pick where the toy model says so, and a
// missing tap / drafter declines to the plain pick.
#include "strix/quality/scl_decode.hpp"
#include "strix/spec/verify/engine_target.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <vector>

namespace scl = strix::quality::scl;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

constexpr std::uint32_t kVocab = 8;

// A bigram model: the next row's scores depend on the previous token only.
//   0 -> 1 (sure)               keep
//   1 -> 2 (5.0) vs 3 (4.9)     margin 0.1: lookahead; after 2 the model is flat, after 3 it is sure of 4
//   4 -> 5 (3.0) vs 6 (2.5)     margin 0.5: contrast; the tap favours 5, so the contrast picks 6
void bigram(std::uint32_t prev, std::span<float> out) {
    for (auto& v : out) v = 0.0f;
    switch (prev) {
    case 0: out[1] = 9.0f; break;
    case 1: out[2] = 5.0f; out[3] = 4.9f; break;
    case 2: for (auto& v : out) v = 1.0f; break;
    case 3: out[4] = 8.0f; break;
    case 4: out[5] = 3.0f; out[6] = 2.5f; break;
    default: out[0] = 6.0f; break;
    }
}
std::uint32_t argmax(std::span<const float> s) {
    std::uint32_t best = 0;
    for (std::uint32_t i = 1; i < s.size(); ++i)
        if (s[i] > s[best]) best = i;
    return best;
}

struct ToyEngine {
    enum class LogitRows { all, scores };
    using Rows = std::span<const std::uint32_t>;
    std::vector<std::uint32_t> committed, staged, top;
    int windows = 0, discards = 0;
    Rows forward_rows(const std::uint32_t* ids, std::uint32_t rows, LogitRows, std::span<float> host = {}) {
        if (!staged.empty()) throw std::logic_error("toy: window already staged");
        staged.assign(ids, ids + rows);
        top.resize(rows);
        std::array<float, kVocab> row{};
        for (std::uint32_t r = 0; r < rows; ++r) {
            bigram(ids[r], row);
            top[r] = argmax(row);
            if (!host.empty()) std::copy(row.begin(), row.end(), host.begin() + static_cast<std::ptrdiff_t>(r * kVocab));
        }
        ++windows;
        return top;
    }
    void read_top(Rows out, std::uint32_t rows, std::uint32_t* host) const {
        for (std::uint32_t r = 0; r < rows; ++r) host[r] = out[r];
    }
    void commit(std::uint32_t k) {
        if (k > staged.size()) throw std::logic_error("toy: commit past the window");
        committed.insert(committed.end(), staged.begin(), staged.begin() + k);
        if (k == 0U) ++discards;
        staged.clear();
    }
    void sync() const {}
    [[nodiscard]] static std::uint32_t scored_vocab() { return kVocab; }
    std::uint32_t decode(std::uint32_t token, std::span<float> scores) {
        if (!staged.empty()) throw std::logic_error("toy: decode over a staged window");
        committed.push_back(token);
        std::array<float, kVocab> row{};
        bigram(token, row);
        if (!scores.empty()) std::copy(row.begin(), row.end(), scores.begin());
        return argmax(row);
    }
};

using Target = strix::spec::EngineVerifyTarget<ToyEngine>;

scl::Hooks make_hooks(ToyEngine& e, Target* target, bool tap, bool drafter) {
    scl::Hooks h;
    h.decode = [&e](std::uint32_t input, std::span<float> scores) { return e.decode(input, scores); };
    if (tap)
        h.tap_scores = [&e](std::span<float> scores) {
            for (auto& v : scores) v = 0.0f;
            if (!e.committed.empty() && e.committed.back() == 4U) scores[5] = 5.0f;
            return true;
        };
    if (drafter)
        h.draft = [](std::uint32_t anchor, std::uint64_t, std::uint32_t k, std::vector<std::uint32_t>& out) {
            std::array<float, kVocab> row{};
            auto prev = anchor;
            for (std::uint32_t i = 0; i < k; ++i) {
                bigram(prev, row);
                prev = argmax(row);
                out.push_back(prev);
            }
        };
    h.target = target;
    return h;
}

scl::Params on(float tau, float tau_branch, std::uint32_t tap) {
    auto p = scl::parse("on", scl::Params{});
    p.tau = tau;
    p.tau_branch = tau_branch;
    p.tap_layer = tap;
    p.branches = 2;
    p.depth = 3;
    return p;
}
}  // namespace

int main() {
    // A caller bypassing the option parser still cannot activate an unbound LoopCD arm.
    {
        ToyEngine e;
        auto p = on(1.0f, 0.25f, 5);
        p.loopcd_beta = 0.25f;
        bool refused = false;
        try {
            scl::Decoder d(p, kVocab, 64, 7, make_hooks(e, nullptr, true, false));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused && e.committed.empty(), "decoder refuses nonzero beta before token zero");
    }
    // top_k: descending, ties keep the lower index.
    {
        const std::array<float, 5> s{1.0f, 3.0f, 3.0f, 0.5f, 2.0f};
        const auto k = scl::top_k(s, 3);
        check(k.size() == 3 && k[0] == 1 && k[1] == 2 && k[2] == 4, "top_k order and ties");
    }
    // Keep path: tau 0 never triggers; the ids are the plain greedy chain and no window runs.
    {
        ToyEngine e;
        Target t(e);
        scl::Decoder d(on(0.0f, 0.0f, 5), kVocab, 64, 7, make_hooks(e, &t, true, true));
        std::uint32_t x = 0;
        std::vector<std::uint32_t> got;
        for (std::uint64_t pos = 0; pos < 4; ++pos) got.push_back(x = d.step(x, pos));
        check((got == std::vector<std::uint32_t>{1, 2, 0, 1}), "keep path equals the plain greedy chain");
        check(e.windows == 0 && d.stats().contrast == 0 && d.stats().lookahead == 0, "keep path runs no window");
    }
    // Lookahead: after 1, branch 3 (then sure of 4) beats the plain 2 (then flat); both windows are discarded.
    {
        ToyEngine e;
        Target t(e);
        check(t.supports_scored_windows(), "toy engine offers scored windows");
        scl::Decoder d(on(1.0f, 0.25f, 0), kVocab, 64, 7, make_hooks(e, &t, false, true));
        check(d.lookahead_ready(), "lookahead ready");
        const auto pick = d.step(1, 10);
        check(pick == 3, "lookahead picks the branch with the better continuation");
        check((e.committed == std::vector<std::uint32_t>{1}) && e.staged.empty(), "lookahead leaves the plain stream");
        check(e.windows == 2 && e.discards == 2, "one scored window per branch, each discarded");
        check(d.stats().lookahead == 1 && d.stats().lookahead_changed == 1 && d.stats().lookahead_rows == 4,
              "lookahead receipt");
        // The next step feeds the chosen token through the plain path.
        check(d.step(pick, 11) == 4 && (e.committed == std::vector<std::uint32_t>{1, 3}), "chosen token re-enters plain");
    }
    // Lookahead without a drafter declines to the plain pick (no window).
    {
        ToyEngine e;
        Target t(e);
        scl::Decoder d(on(1.0f, 0.25f, 0), kVocab, 64, 7, make_hooks(e, &t, false, false));
        check(!d.lookahead_ready() && d.step(1, 0) == 2 && e.windows == 0 && d.stats().declined == 1,
              "no drafter: declined, plain pick");
    }
    // Contrast: after 4 the tap favours 5, the contrast picks 6; without a tap it declines to 5.
    {
        ToyEngine e;
        Target t(e);
        scl::Decoder d(on(1.0f, 0.25f, 5), kVocab, 64, 7, make_hooks(e, &t, true, true));
        check(d.step(4, 0) == 6 && d.stats().contrast == 1 && d.stats().contrast_changed == 1, "contrast changes the pick");
        ToyEngine e2;
        Target t2(e2);
        scl::Decoder d2(on(1.0f, 0.25f, 5), kVocab, 64, 7, make_hooks(e2, &t2, false, true));
        check(d2.step(4, 0) == 5 && d2.stats().declined == 1, "no tap: declined, plain pick");
    }
    // Q-gate modes over choose (strix/serve/scl_quality_lever.hpp): forced acts on a sure row, never keeps, structural
    // runs the level's work (windows discarded, contrast alpha 0) and emits the plain pick without acting.
    {
        using Mode = scl::Decoder::Mode;
        std::array<float, kVocab> row{};
        ToyEngine e;
        Target t(e);
        scl::Decoder d(on(1.0f, 0.25f, 5), kVocab, 64, 7, make_hooks(e, &t, true, true));
        const auto plain4 = e.decode(4, row);  // 4 -> margin 0.5: contrast
        auto c = d.choose(row, plain4, 1, Mode::natural);
        check(c.acted && c.token == 6, "natural: contrast acts");
        c = d.choose(row, plain4, 1, Mode::never);
        check(!c.acted && c.token == plain4, "never: plain pick");
        c = d.choose(row, plain4, 1, Mode::structural);
        check(!c.acted && c.token == plain4 && d.stats().contrast == 2, "structural contrast: work, no effect");
        const auto plain0 = e.decode(0, row);  // 0 -> sure: keep
        c = d.choose(row, plain0, 2, Mode::natural);
        check(!c.acted && c.token == plain0, "natural keeps a sure row");
        c = d.choose(row, plain0, 2, Mode::forced);
        check(c.acted, "forced acts on a sure row");
        const auto before = e.committed;
        const auto plain1 = e.decode(1, row);  // 1 -> margin 0.1: lookahead
        const int windows = e.windows;
        c = d.choose(row, plain1, 3, Mode::natural, 4);
        check(!c.acted && c.token == plain1 && e.windows == windows,
              "last token cannot borrow lookahead room from a longer gate request");
        c = d.choose(row, plain1, 3, Mode::structural);
        check(!c.acted && c.token == plain1 && e.windows == windows + 1 && e.discards == windows + 1 && e.staged.empty(),
              "structural lookahead: one branch verified and discarded, plain pick");
        c = d.choose(row, plain1, 3, Mode::natural);
        check(c.acted && c.token == 3 && e.staged.empty(), "natural lookahead acts");
        check(e.committed.size() == before.size() + 1U, "choose never commits");
    }
    // Scored rows: log-probabilities normalise; discard needs a staged scored window.
    {
        ToyEngine e;
        Target t(e);
        std::vector<std::uint32_t> greedy;
        const std::array<std::uint32_t, 2> w{1, 3};
        t.verify_scored(w, greedy);
        double sum = 0.0;
        for (std::uint32_t id = 0; id < kVocab; ++id) sum += std::exp(t.row_logprob(0, id));
        check(std::fabs(sum - 1.0) < 1e-9 && greedy[0] == 2 && greedy[1] == 4, "row log-probabilities normalise");
        t.discard();
        check(e.committed.empty() && e.discards == 1, "discard keeps 0 rows");
        bool threw = false;
        try { t.discard(); } catch (const std::logic_error&) { threw = true; }
        check(threw, "a second discard refuses");
        t.verify(w, greedy);
        threw = false;
        try { t.discard(); } catch (const std::logic_error&) { threw = true; }
        check(threw, "discard refuses a plain verify");
        t.commit(1);
        check((e.committed == std::vector<std::uint32_t>{1}), "plain verify commits as before");
    }
    if (g_fail) return 1;
    std::puts("scl decode host tests: PASS");
    return 0;
}
