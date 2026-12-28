// DSpark shortlist draft domain (strix/spec/dspark/shortlist_domain.hpp) and its DeepSeek V4.1 binding
// (strix/deepseek41/dspark/ds41_dspark_shortlist.hpp; DeviceDrafter STRIX_DS41_DSPARK_SHORTLIST):
//   - switch off (unset / 0): no shortlist, the incumbent domain; invalid values refused; defaults = the model data;
//   - admission matrix (explicit vocabulary, several contexts, split head keep the incumbent domain; the split head
//     keeps the shortlist only with an explicit 1 and replicated histories; the set_rank admission words agree only
//     when both ranks opted in alike with the same geometry, and a one-sided opt-in throws on both ranks);
//   - the domain: static + control at install, prompt ids observed without misses, committed ids scored then observed,
//     edits that a packed device image (append at the end / rewrite in place, as DeviceDrafter::apply_edits) follows
//     exactly, bounded slots with second-chance rewrites, the full head after a miss and on a miss window;
//   - head top-1: on a hit (the full head's argmax is in the domain) the shortlist head's argmax is the same id, on a miss
//     it differs (negative control);
//   - served ids: a verify loop over a synthetic greedy target emits the plain greedy ids with the shortlist head, the
//     full head and a deliberately wrong head alike (the target verifies every drafted row).
#include "strix/deepseek41/dspark/ds41_dspark_shortlist.hpp"
#include "strix/spec/dspark/shortlist_domain.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
namespace sd = strix::spec::dspark::shortlist_domain;
namespace sl = strix::spec::dflash::shortlist;
namespace ds = strix::ds41::dspark::shortlist;

int failures = 0;
#define EXPECT(c, ...) do { if (!(c)) { ++failures; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_settings() {
    const auto off = ds::settings(nullptr, nullptr, nullptr);
    EXPECT(!off.requested, "unset: off (the default)");
    EXPECT(!ds::settings("0", nullptr, nullptr).requested && !ds::settings("", nullptr, nullptr).requested,
           "0: off; empty: the default (off)");
    EXPECT(ds::settings("1", nullptr, nullptr).requested, "1: opt-in on");
    const auto& g = off.config.geometry;
    EXPECT(g.vocab == 129280U && g.static_rows == ds::policy::static_rows && g.dynamic_rows == ds::policy::dynamic_rows &&
               g.control_ranges == 1U && g.control[0].begin == ds::policy::control_begin &&
               g.control[0].end == ds::policy::control_end && g.valid(),
           "defaults are the model data");
    EXPECT(off.config.pressure.window == ds::policy::miss_window &&
               off.config.pressure.window_miss_trigger == ds::policy::miss_trigger, "miss window");
    EXPECT(!ds::policy::default_on && off.requested == ds::policy::default_on,
           "the model data is the single source of truth for the default (off)");
    const auto custom = ds::settings("1", "16384", "4096");
    EXPECT(custom.config.geometry.static_rows == 16384U && custom.config.geometry.dynamic_rows == 4096U, "overrides");
    for (const char* bad : {"2", "yes", "on"}) EXPECT(throws([&] { (void)ds::settings(bad, nullptr, nullptr); }), "switch '%s'", bad);
    for (const char* bad : {"0", "128000", "x", "-5"}) EXPECT(throws([&] { (void)ds::settings("1", bad, nullptr); }), "rows '%s'", bad);
    for (const char* bad : {"0", "65537", "1e3"}) EXPECT(throws([&] { (void)ds::settings("1", nullptr, bad); }), "slots '%s'", bad);
    // a control range inside the static rows is refused (127999 static rows still admits it)
    EXPECT(!throws([&] { (void)ds::settings("1", "127999", nullptr); }), "static rows just below the control range");
}

void test_admission() {
    struct Case {
        bool requested, full;
        std::uint32_t sequences, world;
        bool on;
        const char* reason;
    };
    const Case cases[] = {
        {false, true, 1U, 1U, false, "off"},       {true, false, 1U, 1U, false, "explicit-vocabulary"},
        {true, true, 0U, 1U, false, "sequences"},  {true, true, 1U, 0U, false, "world"},
        {true, true, 1U, 3U, false, "world"},      {true, true, 1U, 1U, true, "shortlist"},
        {true, true, 1U, 2U, false, "split-head"},   {true, true, 4U, 2U, false, "split-head"},
        {true, true, 4U, 1U, true, "shortlist"},   {true, true, 8U, 1U, true, "shortlist"},
    };
    for (const auto& c : cases) {
        const auto a = ds::admit(c.requested, c.full, c.sequences, c.world);
        EXPECT(a.on == c.on && std::strcmp(a.reason, c.reason) == 0, "admit -> %d %s", a.on, a.reason);
    }
    // Two ranks: only an explicit 1 with replicated histories keeps the domain on the split head; one rank ignores both.
    const auto unset = ds::settings(nullptr, nullptr, nullptr), empty = ds::settings("", nullptr, nullptr);
    const auto one = ds::settings("1", nullptr, nullptr), zero = ds::settings("0", nullptr, nullptr);
    EXPECT(!unset.explicit_on && !empty.explicit_on && one.explicit_on && !zero.explicit_on, "explicit_on");
    EXPECT(!ds::split_admitted(unset, true) && !ds::split_admitted(empty, true), "unset: the default 2-rank full head");
    EXPECT(!ds::split_admitted(one, false), "explicit 1 without replicated histories: refused");
    EXPECT(!ds::split_admitted(zero, true), "0: off");
    EXPECT(ds::split_admitted(one, true), "explicit 1 + replicated histories: admitted");
    struct Split {
        const ds::Settings* s;
        bool replicated, full;
        std::uint32_t sequences, world;
        bool on;
        const char* reason;
    };
    const Split splits[] = {
        {&unset, true, true, 1U, 2U, false, "off"},         {&unset, false, true, 4U, 2U, false, "off"},
        {&one, false, true, 1U, 2U, false, "split-head"},   {&one, true, true, 1U, 2U, true, "shortlist-split"},
        {&one, true, true, 8U, 2U, true, "shortlist-split"}, {&one, true, false, 1U, 2U, false, "explicit-vocabulary"},
        {&zero, true, true, 1U, 2U, false, "off"},          {&one, true, true, 1U, 1U, true, "shortlist"},
        {&unset, false, true, 1U, 1U, false, "off"},        {&one, true, true, 1U, 3U, false, "world"},
    };
    for (const auto& c : splits) {
        const auto a = ds::admit(c.s->requested, c.full, c.sequences, c.world, ds::split_admitted(*c.s, c.replicated));
        EXPECT(a.on == c.on && std::strcmp(a.reason, c.reason) == 0, "split admit -> %d %s (want %d %s)", a.on, a.reason, c.on,
               c.reason);
    }
    // set_rank's admission words: both ranks hold both words, so each verdict (or refusal) is the same on both ranks.
    const auto throws = [](const ds::SplitWord& a, const ds::SplitWord& b) {
        try {
            (void)ds::split_agreed(a, b);
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    const auto w_one = ds::split_admission_word(one, true), w_unset = ds::split_admission_word(unset, true);
    const auto w_zero = ds::split_admission_word(zero, true), w_norep = ds::split_admission_word(one, false);
    const auto w_rows = ds::split_admission_word(ds::settings("1", "1000", nullptr), true);
    const auto w_slots = ds::split_admission_word(ds::settings("1", nullptr, "64"), true);
    EXPECT(w_one[0] == ds::kSplitWordTag && w_one[1] == 1U && w_unset[1] == 0U && w_norep[1] == 0U, "admission word flag");
    EXPECT(w_unset == w_zero && w_unset == w_norep, "not admitted: one word whatever the geometry");
    EXPECT(ds::split_agreed(w_one, w_one) && !ds::split_agreed(w_unset, w_unset) && !ds::split_agreed(w_zero, w_unset),
           "equal words: both ranks keep (or both drop) the split shortlist");
    EXPECT(throws(w_one, w_unset) && throws(w_unset, w_one), "one-sided opt-in throws on both ranks");
    EXPECT(throws(w_one, w_zero) && throws(w_zero, w_one), "1 against 0 throws on both ranks");
    EXPECT(throws(w_one, w_rows) && throws(w_rows, w_one), "different static rows throw on both ranks");
    EXPECT(throws(w_one, w_slots) && throws(w_slots, w_one), "different dynamic slots throw on both ranks");
    EXPECT(throws(w_one, ds::SplitWord{}) && throws(ds::SplitWord{}, w_one), "a peer without the word throws");
}

// The packed device image as DeviceDrafter::apply_edits keeps it.
struct Image {
    std::uint32_t core = 0;
    std::vector<std::uint32_t> extras;
    void apply(const std::vector<sd::Edit>& edits) {
        const auto have = static_cast<std::uint32_t>(extras.size());
        std::vector<std::uint32_t> appends;
        for (const auto& e : edits) {
            if (e.index < have) extras[e.index] = e.id;
            else if (e.index == have + appends.size()) appends.push_back(e.id);
            else throw std::logic_error("edits out of order");
        }
        extras.insert(extras.end(), appends.begin(), appends.end());
    }
    [[nodiscard]] bool contains(std::uint32_t id) const {
        return id < core || std::find(extras.begin(), extras.end(), id) != extras.end();
    }
};

sd::Config small_config(std::uint32_t vocab, std::uint32_t stat, std::uint32_t slots, std::uint32_t cb, std::uint32_t ce) {
    sd::Config c;
    c.geometry.vocab = vocab;
    c.geometry.static_rows = stat;
    c.geometry.dynamic_rows = slots;
    c.geometry.control[0] = {cb, ce};
    c.geometry.control_ranges = 1U;
    c.pressure.window = 8U;
    c.pressure.window_miss_trigger = 3U;
    return c;
}

void check_image(const sd::Domain& d, const Image& img, const char* what) {
    EXPECT(img.core == d.core() && img.extras.size() == d.extras().size() &&
               std::equal(img.extras.begin(), img.extras.end(), d.extras().begin()),
           "%s: the device image follows the domain", what);
    std::set<std::uint32_t> seen(img.extras.begin(), img.extras.end());
    EXPECT(seen.size() == img.extras.size(), "%s: unique extras", what);
    for (const auto id : img.extras) EXPECT(id >= d.core(), "%s: extra %u inside the core", what, id);
    for (const auto id : img.extras) EXPECT(d.covers(id), "%s: extra %u not covered", what, id);
}

void test_domain() {
    // vocab 1000: static [0, 200), control [900, 910), 16 slots
    sd::Domain d(small_config(1000U, 200U, 16U, 900U, 910U));
    Image img;
    img.core = d.core();
    img.extras.assign(d.extras().begin(), d.extras().end());
    EXPECT(d.core() == 200U && d.extras().size() == 10U && d.extras()[0] == 900U && d.extras()[9] == 909U, "install domain");
    EXPECT(d.size() == 210U, "size");
    std::vector<sd::Edit> edits;
    // prompt: static, control and rare ids; duplicates; an id past the vocabulary
    const std::vector<std::uint32_t> prompt{5, 300, 905, 301, 300, 199, 999, 4000};
    EXPECT(d.feed(prompt, edits) == 3U, "three rare ids take slots");
    img.apply(edits);
    check_image(d, img, "prompt");
    EXPECT(d.covers(300U) && d.covers(301U) && d.covers(999U) && d.covers(905U) && d.covers(5U) && !d.covers(302U) &&
               !d.covers(4000U), "coverage after the prompt");
    EXPECT(d.stats().committed == 0U && d.stats().rare_miss_pressure == 0U, "prompt ids are context, not misses");
    // first draft from a covered anchor: shortlist
    EXPECT(d.decide(300U).head == sl::HeadKind::shortlist, "covered anchor -> shortlist");
    // committed: one hit and one miss (777): the next draft is full
    edits.clear();
    EXPECT(d.feed(std::vector<std::uint32_t>{301, 777}, edits) == 1U, "the missed id takes a slot");
    img.apply(edits);
    check_image(d, img, "commit");
    EXPECT(d.stats().committed == 2U && d.stats().rare_miss_pressure == 1U && d.stats().shortlist_tokens == 2U &&
               d.stats().shortlist_hits == 1U, "hit / miss accounting");
    const auto after_miss = d.decide(777U);
    EXPECT(after_miss.head == sl::HeadKind::full && after_miss.reason == sl::FallbackReason::uncovered_anchor,
           "the draft after a miss runs the full head");
    edits.clear();
    (void)d.feed(std::vector<std::uint32_t>{777, 300}, edits);
    img.apply(edits);
    EXPECT(edits.empty(), "known ids: no edit");
    EXPECT(d.decide(300U).head == sl::HeadKind::shortlist, "hits again -> shortlist");
    // a miss window: three misses within eight committed ids (anchor covered at the end) -> full (window)
    edits.clear();
    (void)d.feed(std::vector<std::uint32_t>{400, 5, 401, 6, 402, 7, 300}, edits);
    img.apply(edits);
    const auto win = d.decide(300U);
    EXPECT(win.head == sl::HeadKind::full && win.reason == sl::FallbackReason::window_misses, "miss window -> full head");
    // bounded slots: 40 distinct rare ids through 16 slots; rewrites in place, the image follows every feed
    std::uint64_t rewrites = 0;
    for (std::uint32_t i = 0; i < 40U; ++i) {
        edits.clear();
        const std::uint32_t id = 500U + i;
        (void)d.feed(std::vector<std::uint32_t>{id}, edits);
        for (const auto& e : edits) rewrites += e.index < img.extras.size() ? 1U : 0U;
        img.apply(edits);
        check_image(d, img, "slots");
        EXPECT(d.covers(id), "the newest id is covered");
        EXPECT(d.extras().size() <= 10U + 16U, "bounded extras");
        (void)d.decide(id);
    }
    EXPECT(d.extras().size() == 26U && rewrites > 0U && d.evictions() == rewrites, "full table: %llu rewrites, %llu evictions",
           static_cast<unsigned long long>(rewrites), static_cast<unsigned long long>(d.evictions()));
    // an unfed anchor (never seen, not static) -> full head
    EXPECT(d.decide(899U).head == sl::HeadKind::full, "an uncovered anchor runs the full head");
}

// One head step: argmax over a domain (value desc, ties by lower id).
std::uint32_t argmax(const std::vector<float>& logits, const Image* domain) {
    float best = -std::numeric_limits<float>::infinity();
    std::uint32_t id = 0xffffffffU;
    for (std::uint32_t v = 0; v < logits.size(); ++v) {
        if (domain != nullptr && !domain->contains(v)) continue;
        if (logits[v] > best || (logits[v] == best && v < id)) best = logits[v], id = v;
    }
    return id;
}

void test_head_top1() {
    std::mt19937 rng(7U);
    sd::Domain d(small_config(3000U, 600U, 128U, 2900U, 2920U));
    Image img;
    img.core = d.core();
    img.extras.assign(d.extras().begin(), d.extras().end());
    std::vector<sd::Edit> edits;
    std::vector<std::uint32_t> prompt;
    for (unsigned i = 0; i < 200U; ++i) prompt.push_back(static_cast<std::uint32_t>(rng() % 3000U));
    (void)d.feed(prompt, edits);
    img.apply(edits);
    std::normal_distribution<float> n(0.0F, 1.0F);
    unsigned hits = 0, misses = 0;
    for (unsigned trial = 0; trial < 4000U; ++trial) {
        std::vector<float> logits(3000U);
        for (auto& x : logits) x = n(rng);
        if (trial % 3U == 0U) logits[rng() % 600U] += 6.0F;          // a confident static winner
        if (trial % 7U == 0U) logits[700U + rng() % 2000U] += 6.0F;  // a rare winner (in or out of the domain)
        if (trial % 11U == 0U) logits[2905U] = logits[argmax(logits, nullptr)];  // a tie with a control id
        const auto full = argmax(logits, nullptr), shortlisted = argmax(logits, &img);
        if (img.contains(full)) {
            ++hits;
            EXPECT(shortlisted == full, "trial %u: hit but the shortlist head chose %u, full %u", trial, shortlisted, full);
        } else {
            ++misses;
            EXPECT(shortlisted != full && img.contains(shortlisted), "trial %u: a miss cannot be proposed", trial);
        }
    }
    std::printf("shortlist head top-1: %u hits (all equal to the full head), %u misses\n", hits, misses);
    EXPECT(hits > 0U && misses > 0U, "both branches exercised");
}

// Served ids: plain greedy vs the verify loop with a drafter whose head is the shortlist / full / wrong.
std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
constexpr std::uint32_t kVocab = 1000U;
std::uint32_t target_next(std::uint32_t t, std::uint64_t p) {
    const auto h = mix(t * 131ULL + p);
    return static_cast<std::uint32_t>(h % 4U == 0U ? 200U + h % 800U : h % 200U);  // mostly static ids, some rare
}
enum class Head { full, shortlist, wrong };
std::vector<std::uint32_t> run(Head head, std::uint64_t& drafts_full, std::uint64_t& drafts_short, std::uint64_t& accepted) {
    sd::Domain d(small_config(kVocab, 200U, 32U, 990U, 1000U));
    std::vector<sd::Edit> edits;
    const std::vector<std::uint32_t> prompt{3, 250, 251, 17, 990};
    (void)d.feed(prompt, edits);
    std::vector<std::uint32_t> out{target_next(prompt.back(), prompt.size() - 1U)};
    (void)d.feed(std::vector<std::uint32_t>{out[0]}, edits);
    std::uint64_t pos = prompt.size();
    while (out.size() < 300U) {
        const auto anchor = out.back();
        const bool full = head != Head::shortlist || d.decide(anchor).head == sl::HeadKind::full;
        (full ? drafts_full : drafts_short) += 1U;
        // the drafter knows the target, but proposes only inside its head's domain (and the wrong head is off by one)
        std::vector<std::uint32_t> draft;
        std::uint32_t prev = anchor;
        for (unsigned k = 0; k < 5U; ++k) {
            auto t = target_next(prev, pos + k);
            if (head == Head::wrong && (pos + k) % 3U == 0U) t = (t + 1U) % kVocab;
            if (!full) {
                const bool in = t < d.core() || std::find(d.extras().begin(), d.extras().end(), t) != d.extras().end();
                if (!in) t = 0U;  // the shortlist head cannot propose it: its best in-domain id
            }
            draft.push_back(t);
            prev = t;
        }
        // verify: the target's greedy at every row; accept the agreeing prefix, then the target's own token
        std::vector<std::uint32_t> committed;
        std::uint32_t p = anchor;
        for (unsigned k = 0; k <= draft.size(); ++k) {
            const auto g = target_next(p, pos + k);
            committed.push_back(g);
            if (k == draft.size() || draft[k] != g) break;
            ++accepted;
            p = g;
        }
        for (const auto t : committed) out.push_back(t);
        pos += committed.size();
        if (head == Head::shortlist) (void)d.feed(committed, edits);
    }
    out.resize(300U);
    return out;
}

void test_served_ids() {
    std::vector<std::uint32_t> plain{target_next(990U, 4U)};
    for (std::uint64_t p = 5U; plain.size() < 300U; ++p) plain.push_back(target_next(plain.back(), p));
    std::uint64_t f[3] = {}, s[3] = {}, a[3] = {};
    const auto full = run(Head::full, f[0], s[0], a[0]);
    const auto shortlisted = run(Head::shortlist, f[1], s[1], a[1]);
    const auto wrong = run(Head::wrong, f[2], s[2], a[2]);
    EXPECT(full == plain && shortlisted == plain && wrong == plain, "every head serves the plain greedy ids");
    EXPECT(s[1] > 0U && f[1] > 0U, "the shortlist run used both heads (shortlist %llu, full %llu)",
           static_cast<unsigned long long>(s[1]), static_cast<unsigned long long>(f[1]));
    std::printf("served ids == plain greedy: full head accepted %llu, shortlist %llu (%llu shortlist / %llu full drafts), "
                "wrong %llu\n",
                static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                static_cast<unsigned long long>(s[1]), static_cast<unsigned long long>(f[1]),
                static_cast<unsigned long long>(a[2]));
}
void test_world2_replicated_shortlist() {
    // Two ranks sharing replicated weights and lockstep token streams split the shortlist domain
    // [0, half) on rank 0 and [half, size) on rank 1 (as DeviceDrafter::Impl::local_rows does).
    // Verify identical domain state, fallback decisions, and top-1 argmax against world=1.
    std::mt19937 rng(19U);
    const auto cfg = small_config(3000U, 600U, 64U, 2900U, 2920U);
    sd::Domain r0(cfg), r1(cfg);
    Image img0{r0.core(), {r0.extras().begin(), r0.extras().end()}};
    Image img1{r1.core(), {r1.extras().begin(), r1.extras().end()}};
    std::vector<sd::Edit> e0, e1;
    std::vector<std::uint32_t> prompt;
    for (unsigned i = 0; i < 150U; ++i) prompt.push_back(static_cast<std::uint32_t>(rng() % 3000U));
    (void)r0.feed(prompt, e0);
    (void)r1.feed(prompt, e1);
    img0.apply(e0);
    img1.apply(e1);
    EXPECT(img0.core == img1.core && img0.extras == img1.extras, "world=2 replicated shortlist images stay identical");

    const auto split_argmax = [](const std::vector<float>& logits, const Image& img) {
        const auto core = img.core;
        const auto size = core + static_cast<std::uint32_t>(img.extras.size());
        const auto half = (size + 1U) / 2U;
        const auto scan = [&](std::uint32_t lo, std::uint32_t hi) {
            float best = -std::numeric_limits<float>::infinity();
            std::uint32_t best_id = 0xffffffffU;
            for (std::uint32_t p = lo; p < hi; ++p) {
                const std::uint32_t id = p < core ? p : img.extras[p - core];
                const float v = logits[id];
                if (v > best || (v == best && id < best_id)) best = v, best_id = id;
            }
            return std::pair{best, best_id};
        };
        const auto [v0, id0] = scan(0U, half);
        const auto [v1, id1] = scan(half, size);
        return (v0 > v1 || (v0 == v1 && id0 < id1)) ? id0 : id1;
    };

    std::normal_distribution<float> norm(0.0F, 1.0F);
    for (unsigned step = 0; step < 200U; ++step) {
        const auto anchor = static_cast<std::uint32_t>(rng() % 3000U);
        const auto d0 = r0.decide(anchor), d1 = r1.decide(anchor);
        EXPECT(d0.head == d1.head && d0.reason == d1.reason, "world=2 shortlist fallback decisions match");
        std::vector<float> logits(3000U);
        for (auto& x : logits) x = norm(rng);
        if (d0.head == sl::HeadKind::shortlist) {
            EXPECT(split_argmax(logits, img0) == argmax(logits, &img0),
                   "world=2 split shortlist argmax == world=1 shortlist argmax");
        }
        e0.clear();
        e1.clear();
        const std::vector<std::uint32_t> committed{anchor, static_cast<std::uint32_t>(rng() % 3000U)};
        (void)r0.feed(committed, e0);
        (void)r1.feed(committed, e1);
        img0.apply(e0);
        img1.apply(e1);
        EXPECT(img0.extras == img1.extras, "world=2 shortlist edits stay identical across commits");
    }
}
}  // namespace

int main() {
    test_settings();
    test_admission();
    test_domain();
    test_head_top1();
    test_served_ids();
    test_world2_replicated_shortlist();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("dspark shortlist domain tests OK");
    return 0;
}
