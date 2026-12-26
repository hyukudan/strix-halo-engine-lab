// GLM speculative decoding, CPU equivalence tests (design notes section 5, gate S0).
// A toy target built ONLY from the Tier A host ops (KDA layer with 2 heads + DSA/MLA layer with the pooled indexer, random
// weights, D = 256, vocabulary 97) is decoded twice: plain greedy (kda_step / dsa_append per token) and speculative
// (verify rows of one slot through KdaVerify + dsa_append_rows + per-row indexer/attention, greedy acceptance, commit and
// rollback), with drafters that are right, wrong, or right up to a random depth, K = 1..7, prefill in random row chunks.
// Required, every cycle: emitted tokens == plain greedy and the committed rows' logits == the plain run's bit for bit; after commit the DSA caches (latent, key, gate, pooled) equal the
// plain run's prefix byte for byte and the flushed KDA state + conv equal the plain state at the same position bit for bit.
// The run crosses 2,051 tokens so the indexer selects (P > 512 pools), and rollbacks land on every pool phase.
// Plus: accept_greedy cases; MTP layer composition: one call over R rows == R single-row calls (bitwise), and rollback.
// usage: glm_spec_cpu_tests [tokens=2300] [seed=7] [mutant=0]   (mutant 1..3 must FAIL: the checks are not vacuous)
#include "glm/spec/glm_spec_host.hpp"
#include "glm/spec/glm_spec_merge.hpp"
#include "serve/pair_verify_device.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/drafting.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <limits>
#include <string>
#include <vector>

using namespace strix::glm;
using namespace strix::glm::spec;
using host::WType;

namespace {

int failures = 0;
int g_mutant = 0;  // negative controls: 1 commit one row too many, 2 rows see the whole block, 3 keep a rejected row,
                   // 4 MTP cache truncated to p + m instead of p, 5 a flagged rejected row aborts the cycle
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "OK  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

void head_argmax_adapter() {
    const std::array first{-2.0F, -0.0F, 0.0F};
    const std::array second{0.0F, -1.0F};
    const auto a = host::argmax_local(first, 77'440U);
    const auto b = host::argmax_local(second, 77'443U);
    const auto ab = host::argmax_merge(a, b);
    const auto ba = host::argmax_merge(b, a);
    check(a.id == 77'441U && b.id == 77'443U && ab.id == a.id && ba.id == a.id &&
              std::bit_cast<std::uint32_t>(ab.value) == 0x80000000U &&
              std::bit_cast<std::uint32_t>(ba.value) == 0x80000000U,
          "host head argmax preserves shard offsets, first max and signed zero");

    const std::array invalid{5.0F, std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity()};
    try {
        (void)host::argmax_local(invalid, 77'440U);
        check(false, "host head argmax rejects the first non-finite logit");
    } catch (const host::NonFinite& e) {
        check(std::string(e.what()) == "non-finite at C5 logits index 1",
              "host head argmax rejects the first non-finite logit");
    }

    try {
        (void)host::argmax_local({}, 0U);
        check(false, "host head argmax rejects an empty vocabulary slice");
    } catch (const std::invalid_argument&) {
        check(true, "host head argmax rejects an empty vocabulary slice");
    }
}

std::uint16_t to_f16(float f) {  // round-to-nearest F16 of a small finite value (test weights only)
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t s = (u >> 16) & 0x8000U;
    int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
    std::uint32_t m = u & 0x7fffffU;
    if (e <= 0) return static_cast<std::uint16_t>(s);
    std::uint32_t r = (static_cast<std::uint32_t>(e) << 10) | (m >> 13);
    if ((m & 0x1fffU) > 0x1000U || ((m & 0x1fffU) == 0x1000U && (r & 1U))) ++r;
    return static_cast<std::uint16_t>(s | r);
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(std::uint64_t s) : g(s) {}
    float u(float a) { return std::uniform_real_distribution<float>(-a, a)(g); }
    unsigned n(unsigned k) { return static_cast<unsigned>(g() % k); }
};

std::uint64_t fnv(const void* p, std::size_t n, std::uint64_t h = 1469598103934665603ULL) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}
std::uint64_t kda_hash(const KdaState& s) {
    return fnv(s.conv.data(), s.conv.size() * 4, fnv(s.S.data(), s.S.size() * 4));
}

// ---------------------------------------------------------------- toy target from Tier A host ops
struct Toy {
    static constexpr unsigned D = 256, V = 97, H = 2, C = H * kKdaDim;
    static constexpr std::uint32_t POISON = V - 1;  // NaN embedding (fires C2 in the KDA layer); never a greedy output
    std::vector<float> emb, w_o1, w_o2, w_head;
    std::vector<std::uint16_t> w_qkv, w_f, w_g, w_b, w_kv, w_q, w_iq, w_ik, w_igate, w_iw, ik_w, ik_b, kv_b, conv, onorm, kvnorm;
    std::vector<float> A_log, dt_bias, ape;
    Mat m_qkv, m_f, m_g, m_b, m_o1, m_kv, m_q, m_iq, m_o2, m_head, m_kvb;
    IndexerWeights iw;
    KdaWeights kw;
    Vec v_kvnorm;

    static void fill16(std::vector<std::uint16_t>& v, std::size_t n, Rng& r, float a) {
        v.resize(n);
        for (auto& x : v) x = to_f16(r.u(a));
    }
    static void fill32(std::vector<float>& v, std::size_t n, Rng& r, float a) {
        v.resize(n);
        for (auto& x : v) x = r.u(a);
    }
    explicit Toy(std::uint64_t seed) {
        Rng r(seed);
        const float a = 1.0F / 16.0F;  // ~1/sqrt(D)
        fill32(emb, static_cast<std::size_t>(V) * D, r, 1.0F);
        for (unsigned d = 0; d < D; ++d) emb[static_cast<std::size_t>(POISON) * D + d] = __builtin_nanf("");
        fill16(w_qkv, static_cast<std::size_t>(3) * C * D, r, a);
        fill16(w_f, static_cast<std::size_t>(C) * D, r, a);
        fill16(w_g, static_cast<std::size_t>(C) * D, r, a);
        fill16(w_b, static_cast<std::size_t>(H) * D, r, a);
        fill32(w_o1, static_cast<std::size_t>(D) * C, r, 1.0F / 16.0F);
        fill16(w_kv, static_cast<std::size_t>(kKvLora) * D, r, a);
        fill16(w_q, static_cast<std::size_t>(kMlaDim) * D, r, a);
        fill16(w_iq, static_cast<std::size_t>(kIdxHeads) * kIdxDim * D, r, a);
        fill16(w_ik, static_cast<std::size_t>(kIdxDim) * D, r, a);
        fill16(w_igate, static_cast<std::size_t>(kIdxDim) * D, r, a);
        fill16(w_iw, static_cast<std::size_t>(kIdxHeads) * D, r, a);
        fill16(ik_w, kIdxDim, r, 1.0F);
        fill16(ik_b, kIdxDim, r, 0.1F);
        fill16(kv_b, static_cast<std::size_t>(2 * kMlaDim) * kKvLora, r, 1.0F / 22.0F);
        fill32(w_o2, static_cast<std::size_t>(D) * kMlaDim, r, 1.0F / 16.0F);
        fill32(w_head, static_cast<std::size_t>(V) * D, r, 1.0F / 16.0F);
        conv.resize(static_cast<std::size_t>(3) * C * kConvK);
        for (auto& x : conv) x = float_to_bf16(r.u(0.5F));
        onorm.resize(kKdaDim);
        for (auto& x : onorm) x = float_to_bf16(1.0F + r.u(0.1F));
        kvnorm.resize(kKvLora);
        for (auto& x : kvnorm) x = float_to_bf16(1.0F + r.u(0.1F));
        fill32(A_log, H, r, 0.5F);
        fill32(dt_bias, C, r, 0.5F);
        fill32(ape, static_cast<std::size_t>(kKpool) * kIdxDim, r, 0.5F);
        m_qkv = {w_qkv.data(), WType::F16, 3 * C, D};
        m_f = {w_f.data(), WType::F16, C, D};
        m_g = {w_g.data(), WType::F16, C, D};
        m_b = {w_b.data(), WType::F16, H, D};
        m_o1 = {w_o1.data(), WType::F32, D, C};
        m_kv = {w_kv.data(), WType::F16, kKvLora, D};
        m_q = {w_q.data(), WType::F16, kMlaDim, D};
        m_iq = {w_iq.data(), WType::F16, kIdxHeads * kIdxDim, D};
        m_o2 = {w_o2.data(), WType::F32, D, kMlaDim};
        m_head = {w_head.data(), WType::F32, V, D};
        m_kvb = {kv_b.data(), WType::F16, 2 * kMlaDim, kKvLora};
        iw = {{w_ik.data(), WType::F16, kIdxDim, D}, {w_igate.data(), WType::F16, kIdxDim, D},
              {w_iw.data(), WType::F16, kIdxHeads, D}, {ik_w.data(), WType::F16, kIdxDim}, {ik_b.data(), WType::F16, kIdxDim},
              ape.data()};
        kw = {conv.data(), A_log.data(), dt_bias.data(), {onorm.data(), WType::BF16, kKdaDim}};
        v_kvnorm = {kvnorm.data(), WType::BF16, kKvLora};
    }
    KdaState fresh_kda() const {
        KdaState s;
        s.heads = H;
        s.S.assign(static_cast<std::size_t>(H) * kKdaDim * kKdaDim, 0.0F);
        s.conv.assign(static_cast<std::size_t>(3) * C * 3, 0.0F);
        return s;
    }
    KdaRow kda_row(std::span<const float> x) const {
        KdaRow k;
        k.qkv.resize(3 * C);
        k.f.resize(C);
        k.gate.resize(C);
        k.b.resize(H);
        host::dense(x, m_qkv, k.qkv);
        host::dense(x, m_f, k.f);
        host::dense(x, m_g, k.gate);
        host::dense(x, m_b, k.b);
        return k;
    }
    void add_proj(std::span<float> x, const Mat& w, std::span<const float> y) const {
        std::vector<float> t(D);
        host::dense(y, w, t);
        for (unsigned d = 0; d < D; ++d) x[d] = x[d] + t[d];
    }
    void latent(std::span<const float> x, std::span<float> lat) const {
        std::vector<float> t(kKvLora);
        host::dense(x, m_kv, t);
        host::rmsnorm(t, &v_kvnorm, kEps, lat);
    }
    // the DSA layer's attention for the row at position t (cache already holds positions <= t)
    void attend(const DsaCache& c, unsigned t, std::span<float> x) const {
        std::vector<float> qI(kIdxHeads * kIdxDim), q(kMlaDim), o(kMlaDim);
        host::dense(x, m_iq, qI);
        host::dense(x, m_q, q);
        const auto tok = host::indexer_select(c, t, qI, x, iw);
        host::mla_attention(c, tok, q, m_kvb, 1, o);
        add_proj(x, m_o2, o);
    }
    struct Out {
        std::uint32_t id;
        std::uint64_t logits;  // FNV of the logits bits: committed rows must match the plain run bit for bit
    };
    Out head(std::span<const float> x) const {
        std::vector<float> l(V);
        host::dense(x, m_head, l);
        return {host::argmax_local(std::span<const float>(l).first(V - 1), 0).id, fnv(l.data(), l.size() * 4)};
    }
};

// plain greedy: one token at position t = cache length
Toy::Out plain_step(const Toy& m, KdaState& kda, DsaCache& c, std::uint32_t tok) {
    std::vector<float> x(m.emb.begin() + static_cast<std::ptrdiff_t>(tok) * Toy::D, m.emb.begin() + static_cast<std::ptrdiff_t>(tok + 1) * Toy::D);
    std::vector<float> y(Toy::C), lat(kKvLora);
    const KdaRow r = m.kda_row(x);
    host::kda_step(kda, r.in(), m.kw, y);
    m.add_proj(x, m.m_o1, y);
    const unsigned t = c.tokens();
    m.latent(x, lat);
    host::dsa_append(c, lat, x, m.iw);
    m.attend(c, t, x);
    return m.head(x);
}

// verify rows of one slot at positions p .. p+R-1 (p = committed cache length): argmax per valid row + the first row
// whose checkpoint fired (R if none; rows from it on have no outputs)
struct VerifyOut {
    std::vector<Toy::Out> o;
    unsigned first = 0;
};
VerifyOut verify_rows(const Toy& m, KdaVerify& kv, DsaCache& c, std::span<const std::uint32_t> toks) {
    const unsigned R = static_cast<unsigned>(toks.size()), D = Toy::D, p = c.tokens();
    std::vector<float> X(static_cast<std::size_t>(R) * D), lat(static_cast<std::size_t>(R) * kKvLora);
    std::vector<KdaRow> rows;
    for (unsigned r = 0; r < R; ++r) {
        std::copy_n(m.emb.begin() + static_cast<std::ptrdiff_t>(toks[r]) * D, D, X.begin() + static_cast<std::ptrdiff_t>(r) * D);
        rows.push_back(m.kda_row(std::span<const float>(&X[static_cast<std::size_t>(r) * D], D)));
    }
    std::vector<std::vector<float>> y;
    unsigned first = kv.run(rows, m.kw, y);
    for (unsigned r = 0; r < first; ++r) {
        std::span<float> xr(&X[static_cast<std::size_t>(r) * D], D);
        m.add_proj(xr, m.m_o1, y[r]);
        m.latent(xr, std::span<float>(&lat[static_cast<std::size_t>(r) * kKvLora], kKvLora));
    }
    if (first > 0) first = dsa_append_rows(c, lat, X, D, m.iw, first);
    VerifyOut out;
    for (unsigned r = 0; r < first; ++r) {
        std::span<float> xr(&X[static_cast<std::size_t>(r) * D], D);
        try {
            m.attend(c, g_mutant == 2 ? std::min(p + R - 1, c.tokens() - 1) : p + r, xr);
            out.o.push_back(m.head(xr));
        } catch (const host::NonFinite&) {
            first = r;
            break;
        }
    }
    out.first = first;
    return out;
}

bool caches_equal_prefix(const DsaCache& a, const DsaCache& plain, unsigned n) {
    if (a.tokens() != n || a.pools() != n / kKpool) return false;
    return std::memcmp(a.latent.data(), plain.latent.data(), static_cast<std::size_t>(n) * kKvLora * 2) == 0 &&
           std::memcmp(a.ikey.data(), plain.ikey.data(), static_cast<std::size_t>(n) * kIdxDim * 2) == 0 &&
           std::memcmp(a.igate.data(), plain.igate.data(), static_cast<std::size_t>(n) * kIdxDim * 2) == 0 &&
           std::memcmp(a.pooled.data(), plain.pooled.data(), static_cast<std::size_t>(n / kKpool) * kIdxDim * 4) == 0;
}

void test_accept() {
    const std::uint32_t d1[] = {5, 6, 7}, t1[] = {5, 6, 7, 8};
    auto a = accept_greedy(d1, t1);
    check(a.m == 3 && a.bonus == 8, "accept_greedy: all drafts accepted, bonus = last target");
    // sampled windows commit by the sampler's accepted count: row 0 rejected with its token equal to the draft (5)
    // ends the window at row 0, although row 1's (undecided) token equals draft 2
    a = accept_decided(d1, t1, 0);
    check(a.m == 0 && a.has_bonus && a.bonus == 5 && a.rows == 1, "accept_decided: same-token rejection at row 0 commits one row");
    a = accept_decided(d1, t1, 2, kNoFlag, Terminal{kNoFlag, 9});
    check(a.m == 2 && a.has_bonus && a.bonus == 7 && a.rows == 3, "accept_decided: two accepted, row 2 decides the last token");
    a = accept_decided(d1, t1, 3, kNoFlag, Terminal{kNoFlag, 2});
    check(a.m == 2 && a.stop && a.rows == 2, "accept_decided: the budget still ends the window");
    // a sampled window that decided a stop id (the cycle passes it as the terminal): an accepted stop draft at row 0
    // ends the request there (one row committed, no bonus), and row 1's non-finite flag is never required, as plain
    // sampling never processes the stop token as input; without the terminal the same window aborts the request
    const std::uint32_t d_stop[] = {154820, 6}, t_stop[] = {154820, 6};
    a = accept_decided(d_stop, t_stop, 1, 1, Terminal{154820, 9});
    check(!a.abort && a.stop && a.m == 1 && !a.has_bonus && a.rows == 1, "accept_decided: accepted stop at row 0 ends before a flagged row 1");
    a = accept_decided(d_stop, t_stop, 1, 1, Terminal{kNoFlag, 9});
    check(a.abort && a.rows == 1, "accept_decided: without the stop terminal the flagged row 1 aborts");
    bool refused = false;
    try { (void)accept_decided(d1, std::span<const std::uint32_t>(t1), 4); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "accept_decided: more accepted rows than drafts refused");
    refused = false;
    const std::uint32_t t_bad[] = {5, 9, 7, 8};
    try { (void)accept_decided(d1, t_bad, 2); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "accept_decided: an accepted row whose token is not its draft refused");
    const std::uint32_t t2[] = {5, 9, 7, 8};
    a = accept_greedy(d1, t2);
    check(a.m == 1 && a.bonus == 9, "accept_greedy: first mismatch at depth 2 (later equal drafts ignored)");
    const std::uint32_t t3[] = {4, 6, 7, 8};
    a = accept_greedy(d1, t3);
    check(a.m == 0 && a.bonus == 4, "accept_greedy: none accepted, bonus = target of row 0");
    a = accept_greedy(d1, std::span<const std::uint32_t>(t2).first(2), 2);
    check(a.m == 1 && a.bonus == 9 && !a.abort, "accept_greedy: row 2 flagged but rejected (m = 1): no abort");
    a = accept_greedy(d1, std::span<const std::uint32_t>(t1).first(2), 2);
    check(a.m == 2 && a.abort, "accept_greedy: flagged row 2 would be committed (d1, d2 accepted): abort after emitting d1, d2");
    a = accept_greedy(d1, std::span<const std::uint32_t>(t1).first(0), 0);
    check(a.m == 0 && a.abort, "accept_greedy: row 0 flagged: abort");
    // terminal frontier first (review #2): EOS = 5 emitted by valid row 0 as an accepted draft, row 1 flagged -> no abort
    const std::uint32_t de[] = {5, 6, 7}, te[] = {5};
    a = accept_greedy(de, te, 1, Terminal{5, kNoFlag});
    check(a.m == 1 && a.stop && !a.abort && !a.has_bonus && a.rows == 1,
          "accept_greedy: accepted draft = EOS, the flagged next row is beyond the frontier: stop, no abort, 1 row committed");
    a = accept_greedy(de, te, 1, Terminal{kNoFlag, 1});
    check(a.m == 1 && a.stop && !a.abort && a.rows == 1, "accept_greedy: budget 1 reached by the accepted draft: stop, no abort");
    a = accept_greedy(de, te, 1, Terminal{kNoFlag, 2});
    check(a.m == 1 && a.abort && a.rows == 1, "accept_greedy: budget 2: the flagged row 1 is within the frontier: abort");
    const std::uint32_t tb[] = {5, 9};
    a = accept_greedy(de, tb, 2, Terminal{9, kNoFlag});
    check(a.m == 1 && a.has_bonus && a.bonus == 9 && a.stop && !a.abort && a.rows == 2,
          "accept_greedy: terminal bonus from row 1, row 2 flagged beyond the frontier: stop after the bonus, no abort");
    const std::uint32_t tc[] = {5, 6};
    a = accept_greedy(de, tc, 2, Terminal{6, kNoFlag});
    check(a.m == 2 && a.stop && !a.abort && a.rows == 2, "accept_greedy: second accepted draft = EOS, row 2 flagged: stop, no abort");
    a = accept_greedy(de, tc, 2, Terminal{kNoFlag, 3});
    check(a.m == 2 && a.abort && a.rows == 2, "accept_greedy: same with no terminal: abort at row 2");
}

// G04: a caller without the request's stop ids (native greedy serving) holds a flagged row after accepted drafts
// instead of aborting; the lead ends the request at its own stop id among the emitted tokens, or the next cycle's anchor
// (input = the last emitted token) is the flagged row and fails as plain greedy.
void test_accept_held() {
    const std::uint32_t d[] = {7, 42}, t2[] = {42, 17};
    // inputs [x0 = 7, d1 = 42], target [42, 17], flags [0, 1]: valid rows = {0}
    auto a = accept_greedy_held(std::span<const std::uint32_t>(d).subspan(1), std::span<const std::uint32_t>(t2).first(1), 1);
    check(a.held && !a.abort && !a.stop && !a.has_bonus && a.m == 1 && a.rows == 1,
          "accept_greedy_held: flag [0,1], d1 accepted: emits d1, commits 1 row, held (a stop at d1 ends the request cleanly)");
    // the same window with the stop known: terminal at the accepted draft, never held
    a = accept_greedy_held(std::span<const std::uint32_t>(d).subspan(1), std::span<const std::uint32_t>(t2).first(1), 1, Terminal{42, kNoFlag});
    check(a.stop && !a.held && !a.abort && a.m == 1 && a.rows == 1, "accept_greedy_held: a known stop at d1 stops, no hold");
    // a flagged first row is the plain run's own failure: abort, nothing held
    a = accept_greedy_held(std::span<const std::uint32_t>(d).subspan(1), std::span<const std::uint32_t>(t2).first(0), 0);
    check(a.abort && !a.held && a.m == 0 && a.rows == 0, "accept_greedy_held: flagged row 0 aborts");
    // flag at row 2 after two accepted drafts: held with 2 rows, d1 d2 emitted, no bonus
    const std::uint32_t d3[] = {5, 6}, t3[] = {5, 6};
    a = accept_greedy_held(d3, t3, 2);
    check(a.held && !a.abort && a.m == 2 && a.rows == 2 && !a.has_bonus, "accept_greedy_held: flag at row 2, two drafts accepted: hold after both");
    // flag after a rejection is beyond the frontier: the ordinary bonus window, no hold and no abort
    const std::uint32_t tr[] = {5, 9};
    a = accept_greedy_held(d3, tr, 2);
    check(!a.held && !a.abort && a.m == 1 && a.has_bonus && a.bonus == 9 && a.rows == 2, "accept_greedy_held: rejected draft before the flag: bonus, no hold");
    // budget reached by the accepted draft before the flagged row: stop, not held
    a = accept_greedy_held(d3, t3, 1, Terminal{kNoFlag, 1});
    check(a.stop && !a.held && !a.abort && a.m == 1, "accept_greedy_held: budget ends the window before the flagged row");
    // no flag: identical to accept_greedy
    const std::uint32_t t4[] = {5, 6, 8};
    const auto g = accept_greedy(d3, t4), h = accept_greedy_held(d3, t4);
    check(g.m == h.m && g.bonus == h.bonus && g.has_bonus == h.has_bonus && g.stop == h.stop && g.rows == h.rows && !h.held,
          "accept_greedy_held: finite window equals accept_greedy");
}

void test_equivalence(unsigned total, std::uint64_t seed) {
    const Toy m(seed);
    Rng r(seed * 31 + 1);
    const unsigned prompt_len = 37;
    std::vector<std::uint32_t> text;
    for (unsigned i = 0; i < prompt_len; ++i) text.push_back(r.n(Toy::V - 1));
    // ---- plain greedy reference: per-position KDA hashes, final caches
    KdaState pk = m.fresh_kda();
    DsaCache pc;
    std::vector<std::uint64_t> kh;  // kh[t] = KDA state hash after position t
    std::vector<std::uint32_t> g;   // g[t] = greedy next token after position t
    std::vector<std::uint64_t> lh;  // lh[t] = logits hash of position t
    for (unsigned t = 0; t + 1 < total; ++t) {
        const Toy::Out o = plain_step(m, pk, pc, text[t]);
        const std::uint32_t nx = o.id;
        g.push_back(nx);
        lh.push_back(o.logits);
        kh.push_back(kda_hash(pk));
        if (t + 1 >= prompt_len) text.push_back(nx);
    }
    std::printf("     plain: %u positions, %u pools, last greedy %u\n", pc.tokens(), pc.pools(), g.back());
    // ---- speculative run
    KdaVerify kv(m.fresh_kda());
    DsaCache sc;
    unsigned p = 0;  // committed positions [0, p)
    bool ok = true;
    unsigned cycles = 0, drafted = 0, accepted = 0, prefill_chunks = 0, rejects_cross_pool = 0, poisoned = 0, aborts = 0, stops = 0;
    std::array<unsigned, 4> frontier_phase{};
    while (p < prompt_len) {  // prefill through the verify path, every row committed
        const unsigned R = std::min(1 + r.n(8), prompt_len - p);
        if (verify_rows(m, kv, sc, std::span<const std::uint32_t>(&text[p], R)).first != R) {
            check(false, "spec: prefill row flagged");
            return;
        }
        kv.commit(R);
        p += R;
        ++prefill_chunks;
    }
    // position p-1 is the last prompt row: its greedy next token is the first generated one; x0 of a cycle = text[p-1]?
    // Cycles verify [x0 = text[p], d1..dK]: row 0 is the first not-yet-processed position p.
    // After prefill, positions [0, prompt_len) are in the caches; the next row to process is position prompt_len with
    // token text[prompt_len] = g[prompt_len - 1].
    while (p + 2 < total && ok) {  // the bonus of the last cycle needs g[p + K]: p + K <= total - 2
        const unsigned K = std::min<unsigned>(1 + r.n(7), total - 2 - p);
        if (K == 0) break;
        const unsigned mode = r.n(4), good = mode == 0 ? K : (mode == 1 ? 0 : r.n(K + 1));
        std::vector<std::uint32_t> rows{text[p]};
        for (unsigned j = 1; j <= K; ++j) {
            const std::uint32_t right = g[p + j - 1];
            rows.push_back(j <= good ? right : (right + 1 + r.n(Toy::V - 2)) % (Toy::V - 1));
        }
        if (good < K && r.n(4) == 0) {  // a poisoned (NaN) draft after the first wrong one: flagged, rejected, no abort
            rows[1 + good + r.n(K - good)] = Toy::POISON;
            ++poisoned;
        }
        const auto vr = verify_rows(m, kv, sc, rows);
        const auto& vo = vr.o;
        std::vector<std::uint32_t> tgt;
        for (const auto& o : vo) tgt.push_back(o.id);
        Accepted a = accept_greedy(std::span<const std::uint32_t>(rows).subspan(1), tgt, vr.first == rows.size() ? kNoFlag : vr.first,
                                   Terminal{kNoFlag, total - 1 - p});  // output limit: position total - 1
        if (g_mutant == 5 && vr.first < rows.size()) a.abort = true;
        if (a.abort) {
            ++aborts;
            check(false, "spec: cycle aborted on a flagged row although plain greedy never fails (cycle start " + std::to_string(p) + ")");
            ok = false;
            break;
        }
        for (unsigned j = 0; j < a.rows; ++j) ok = ok && vo[j].logits == lh[p + j];  // committed rows: logits bitwise
        // emitted d1..dm, bonus: must equal the plain greedy stream
        for (unsigned j = 0; j < a.m; ++j) ok = ok && rows[1 + j] == g[p + j];
        ok = ok && (!a.has_bonus || a.bonus == g[p + a.m]);
        stops += a.stop;
        if (!ok) {
            check(false, "spec: emitted token or committed-row logits differ from plain at cycle start " + std::to_string(p));
            break;
        }
        const unsigned front = p + a.rows;
        if (a.m < K && (p + K) / kKpool > front / kKpool) ++rejects_cross_pool;  // drafted into a pool, rolled back
        kv.commit(g_mutant == 1 ? std::min(a.rows + 1, K + 1) : a.rows);
        sc.truncate(g_mutant == 3 && a.m < K ? front + 1 : front);
        ++frontier_phase[front % kKpool];
        ++cycles;
        drafted += K;
        accepted += a.m;
        if (!caches_equal_prefix(sc, pc, front)) {
            check(false, "spec: DSA caches differ from plain after commit at frontier " + std::to_string(front));
            ok = false;
            break;
        }
        KdaVerify probe = kv;
        probe.flush(m.kw);
        if (kda_hash(probe.committed()) != kh[front - 1]) {
            check(false, "spec: KDA state/conv differ from plain at position " + std::to_string(front - 1));
            ok = false;
            break;
        }
        p = front;
        if (a.stop) break;
    }
    char b[256];
    std::snprintf(b, sizeof b,
                  "spec == plain greedy, caches + KDA bitwise after every commit (%u cycles, %u drafted, %u accepted, "
                  "%u prefill chunks, %u rollbacks across a pool boundary, frontier phases %u/%u/%u/%u, %u cycles with a "
                  "flagged rejected row, end %u)",
                  cycles, drafted, accepted, prefill_chunks, rejects_cross_pool, frontier_phase[0], frontier_phase[1],
                  frontier_phase[2], frontier_phase[3], poisoned, p);
    check(ok && p + 2 >= total && pc.pools() > kIdxPools && rejects_cross_pool > 0 && poisoned > 0 && aborts == 0 && stops <= 1 &&
              frontier_phase[0] && frontier_phase[1] && frontier_phase[2] && frontier_phase[3],
          b);
}

// ---------------------------------------------------------------- MTP composition
void test_mtp(std::uint64_t seed) {
    Rng r(seed);
    const unsigned D = kHidden, V = 1000;
    std::vector<std::uint16_t> nrm(D), qan(kQLora), kvan(kKvLora), kvb(static_cast<std::size_t>(2 * kMlaDim) * kKvLora),
        router(static_cast<std::size_t>(kExperts) * D), ik(static_cast<std::size_t>(kIdxDim) * D), ig(static_cast<std::size_t>(kIdxDim) * D),
        iwp(static_cast<std::size_t>(kIdxHeads) * D), ikw(kIdxDim), ikb(kIdxDim);
    for (auto& x : nrm) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : qan) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : kvan) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : kvb) x = to_f16(r.u(0.05F));
    for (auto& x : router) x = to_f16(r.u(0.02F));
    for (auto& x : ik) x = to_f16(r.u(0.02F));
    for (auto& x : ig) x = to_f16(r.u(0.02F));
    for (auto& x : iwp) x = to_f16(r.u(0.02F));
    for (auto& x : ikw) x = to_f16(1.0F);
    for (auto& x : ikb) x = to_f16(r.u(0.1F));
    std::vector<float> bias(kExperts), ape(static_cast<std::size_t>(kKpool) * kIdxDim), emb(static_cast<std::size_t>(V) * D);
    for (auto& x : bias) x = r.u(0.01F);
    for (auto& x : ape) x = r.u(0.5F);
    for (auto& x : emb) x = r.u(1.0F);
    // EXL3 sites stand-ins: deterministic sparse mixes (any fixed function will do: the test is composition order)
    auto mix = [](unsigned salt) {
        return [salt](std::span<const float> x, std::span<float> y) {
            const std::size_t n = x.size();
            for (std::size_t o = 0; o < y.size(); ++o) {
                float acc = 0.0F;
                for (unsigned k = 0; k < 8; ++k) {
                    const std::size_t i = (o * 2654435761ULL + k * 40503ULL + salt * 97ULL) % n;
                    acc = __builtin_fmaf(x[i], (k & 1U) ? 0.125F : -0.0625F, acc);
                }
                y[o] = acc;
            }
        };
    };
    MtpWeights w;
    w.embed = [&](std::uint32_t t, std::span<float> e) { std::copy_n(emb.begin() + static_cast<std::ptrdiff_t>(t) * D, D, e.begin()); };
    w.enorm = w.hnorm = w.input_ln = w.post_ln = w.head_norm = {nrm.data(), WType::BF16, D};
    w.q_a_norm = {qan.data(), WType::BF16, kQLora};
    w.kv_a_norm = {kvan.data(), WType::BF16, kKvLora};
    w.eh_proj = mix(1);
    w.q_a = mix(2);
    w.q_b = mix(3);
    w.kv_a = mix(4);
    w.o_proj = mix(5);
    w.idx_wq_b = mix(6);
    w.kv_b = {kvb.data(), WType::F16, 2 * kMlaDim, kKvLora};
    w.heads = 1;
    w.idx = {{ik.data(), WType::F16, kIdxDim, D}, {ig.data(), WType::F16, kIdxDim, D}, {iwp.data(), WType::F16, kIdxHeads, D},
             {ikw.data(), WType::F16, kIdxDim}, {ikb.data(), WType::F16, kIdxDim}, ape.data()};
    w.router = {router.data(), WType::F16, kExperts, D};
    w.router_bias = bias.data();
    w.expert = [&](std::uint32_t e, std::span<const float> x, std::span<float> y) { mix(100 + e)(x, y); };
    w.shared = mix(7);
    w.head = mix(8);
    w.vocab_n = V;
    const unsigned R = 6, T = 23;
    std::vector<float> h(static_cast<std::size_t>(T) * D);
    for (auto& x : h) x = r.u(1.0F);
    std::vector<std::uint32_t> x(T);
    for (auto& t : x) t = r.n(V);
    // A: all rows one by one; B: rows 0..T-R-1 one by one, then the last R rows in one call (catch-up form)
    DsaCache ca, cb;
    std::vector<MtpOut> oa, ob;
    for (unsigned t = 0; t < T; ++t) {
        auto o = mtp_forward(ca, std::span<const float>(&h[static_cast<std::size_t>(t) * D], D), std::span<const std::uint32_t>(&x[t], 1), w);
        oa.push_back(o[0]);
    }
    for (unsigned t = 0; t < T - R; ++t) {
        auto o = mtp_forward(cb, std::span<const float>(&h[static_cast<std::size_t>(t) * D], D), std::span<const std::uint32_t>(&x[t], 1), w);
        ob.push_back(o[0]);
    }
    for (auto& o : mtp_forward(cb, std::span<const float>(&h[static_cast<std::size_t>(T - R) * D], static_cast<std::size_t>(R) * D),
                               std::span<const std::uint32_t>(&x[T - R], R), w))
        ob.push_back(o);
    bool same = caches_equal_prefix(cb, ca, T);
    for (unsigned t = 0; t < T; ++t)
        same = same && oa[t].top.id == ob[t].top.id && std::memcmp(oa[t].h.data(), ob[t].h.data(), D * 4) == 0 &&
               std::memcmp(&oa[t].top.value, &ob[t].top.value, 4) == 0;
    check(same, "mtp: one call over R = 6 rows == 6 single-row calls (h', argmax, MTP caches bitwise)");
    // rollback: truncate to 19 and redo rows 19..22 -> same as A
    cb.truncate(19);
    bool same2 = true;
    for (unsigned t = 19; t < T; ++t) {
        auto o = mtp_forward(cb, std::span<const float>(&h[static_cast<std::size_t>(t) * D], D), std::span<const std::uint32_t>(&x[t], 1), w);
        same2 = same2 && std::memcmp(o[0].h.data(), oa[t].h.data(), D * 4) == 0;
    }
    check(same2 && caches_equal_prefix(cb, ca, T), "mtp: rollback across a pool boundary (truncate 19) + redo == straight run");
}


// Independent single-row MTP reference written from the design formula (not from glm_spec_host.cpp): appends the row at
// the next MTP index, then attends with either a fresh selection or the shared rule (pools of the last catch-up row,
// then every position from 4 * P0 to t). Returns h', argmax, the list used and the fresh list (to show the test
// discriminates).
struct RefRow {
    std::vector<float> h;
    std::uint32_t top = 0;
    std::vector<std::uint32_t> tokens, fresh;
};
RefRow ref_mtp_row(DsaCache& c, std::span<const float> h, std::uint32_t x, const MtpWeights& w,
                   const std::vector<std::uint32_t>* pools, unsigned P0) {
    const unsigned D = kHidden;
    std::vector<float> e(D), cat(2 * D), z(D), xin(D), t1(kQLora), qres(kQLora), kv(kKvLora), lat(kKvLora);
    w.embed(x, e);
    host::rmsnorm(e, &w.enorm, kEps, std::span<float>(cat).first(D));
    host::rmsnorm(h, &w.hnorm, kEps, std::span<float>(cat).last(D));
    w.eh_proj(cat, z);
    host::rmsnorm(z, &w.input_ln, kEps, xin);
    w.q_a(xin, t1);
    host::rmsnorm(t1, &w.q_a_norm, kEps, qres);
    w.kv_a(xin, kv);
    host::rmsnorm(kv, &w.kv_a_norm, kEps, lat);
    host::dsa_append(c, lat, xin, w.idx);
    const unsigned t = c.tokens() - 1;
    std::vector<float> q(w.heads * kMlaDim), qI(kIdxHeads * kIdxDim), o(w.heads * kMlaDim), a(D), y(D), yn(D), sh(D),
        eo(static_cast<std::size_t>(kTopE) * D);
    w.q_b(qres, q);
    w.idx_wq_b(qres, qI);
    RefRow r;
    r.fresh = host::indexer_select(c, t, qI, xin, w.idx);
    if (pools) {
        r.tokens = *pools;
        for (unsigned pos = P0 * kKpool; pos <= t; ++pos) r.tokens.push_back(pos);
    } else {
        r.tokens = r.fresh;
    }
    host::mla_attention(c, r.tokens, q, w.kv_b, w.heads, o);
    w.o_proj(o, a);
    for (unsigned d = 0; d < D; ++d) y[d] = z[d] + a[d];
    host::rmsnorm(y, &w.post_ln, kEps, yn);
    const host::Route rt = host::route(yn, w.router, w.router_bias);
    for (unsigned k = 0; k < kTopE; ++k) w.expert(rt.id[k], yn, std::span<float>(&eo[static_cast<std::size_t>(k) * D], D));
    w.shared(yn, sh);
    host::moe_combine(rt, eo, sh, a);
    for (unsigned d = 0; d < D; ++d) y[d] = y[d] + a[d];
    r.h.resize(D);
    host::rmsnorm(y, &w.head_norm, kEps, r.h);
    std::vector<float> logits(w.vocab_n);
    w.head(r.h, logits);
    r.top = host::argmax_local(logits, w.vocab0).id;
    return r;
}

// MTP cycle protocol (design notes 4.2): at a cycle with committed trunk positions [0, p) (MTP pairs 0 .. p-1 true), after
// accepting m drafts the MTP cache is truncated to p, the m + 1 true pairs (h_j, x_{j+1}), j = p .. p+m, are appended as
// one catch-up pass, then K' - 1 draft steps (h', d') are appended (approximate rows, replaced next cycle). Required:
// after every catch-up the MTP cache == a straight run over the true pairs and the catch-up outputs == the straight run's
// rows bitwise; zero, partial and full acceptance, across pool boundaries and beyond 2,051 rows, sharing on and off.
void test_mtp_cycles(std::uint64_t seed, bool share_on, unsigned T) {
    Rng r(seed);
    const unsigned D = kHidden, V = 1000;
    std::vector<std::uint16_t> nrm(D), qan(kQLora), kvan(kKvLora), kvb(static_cast<std::size_t>(2 * kMlaDim) * kKvLora),
        router(static_cast<std::size_t>(kExperts) * D), ik(static_cast<std::size_t>(kIdxDim) * D), ig(static_cast<std::size_t>(kIdxDim) * D),
        iwp(static_cast<std::size_t>(kIdxHeads) * D), ikw(kIdxDim), ikb(kIdxDim);
    for (auto& x : nrm) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : qan) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : kvan) x = float_to_bf16(1.0F + r.u(0.1F));
    for (auto& x : kvb) x = to_f16(r.u(0.05F));
    for (auto& x : router) x = to_f16(r.u(0.02F));
    for (auto& x : ik) x = to_f16(r.u(0.02F));
    for (auto& x : ig) x = to_f16(r.u(0.02F));
    for (auto& x : iwp) x = to_f16(r.u(0.02F));
    for (auto& x : ikw) x = to_f16(1.0F);
    for (auto& x : ikb) x = to_f16(r.u(0.1F));
    std::vector<float> bias(kExperts), ape(static_cast<std::size_t>(kKpool) * kIdxDim), emb(static_cast<std::size_t>(V) * D);
    for (auto& x : bias) x = r.u(0.01F);
    for (auto& x : ape) x = r.u(0.5F);
    for (auto& x : emb) x = r.u(1.0F);
    auto mix = [](unsigned salt) {
        return [salt](std::span<const float> x, std::span<float> y) {
            const std::size_t n = x.size();
            for (std::size_t o = 0; o < y.size(); ++o) {
                float acc = 0.0F;
                for (unsigned k = 0; k < 8; ++k) {
                    const std::size_t i = (o * 2654435761ULL + k * 40503ULL + salt * 97ULL) % n;
                    acc = __builtin_fmaf(x[i], (k & 1U) ? 0.125F : -0.0625F, acc);
                }
                y[o] = acc;
            }
        };
    };
    MtpWeights w;
    w.embed = [&](std::uint32_t t, std::span<float> e) { std::copy_n(emb.begin() + static_cast<std::ptrdiff_t>(t) * D, D, e.begin()); };
    w.enorm = w.hnorm = w.input_ln = w.post_ln = w.head_norm = {nrm.data(), WType::BF16, D};
    w.q_a_norm = {qan.data(), WType::BF16, kQLora};
    w.kv_a_norm = {kvan.data(), WType::BF16, kKvLora};
    w.eh_proj = mix(1);
    w.q_a = mix(2);
    w.q_b = mix(3);
    w.kv_a = mix(4);
    w.o_proj = mix(5);
    w.idx_wq_b = mix(6);
    w.kv_b = {kvb.data(), WType::F16, 2 * kMlaDim, kKvLora};
    w.heads = 1;
    w.idx = {{ik.data(), WType::F16, kIdxDim, D}, {ig.data(), WType::F16, kIdxDim, D}, {iwp.data(), WType::F16, kIdxHeads, D},
             {ikw.data(), WType::F16, kIdxDim}, {ikb.data(), WType::F16, kIdxDim}, ape.data()};
    w.router = {router.data(), WType::F16, kExperts, D};
    w.router_bias = bias.data();
    w.expert = [&](std::uint32_t e, std::span<const float> x, std::span<float> y) { mix(100 + e)(x, y); };
    w.shared = mix(7);
    w.head = mix(8);
    w.vocab_n = V;
    std::vector<float> h(static_cast<std::size_t>(T) * D);  // "trunk" final-normed hiddens of positions 0 .. T-1
    for (auto& x : h) x = r.u(1.0F);
    std::vector<std::uint32_t> x(T + 1);
    for (auto& t : x) t = r.n(V);
    // straight run over the true pairs (h_j, x_{j+1}), j = 0 .. T-1
    DsaCache cs;
    std::vector<MtpOut> os;
    for (unsigned j = 0; j < T; ++j)
        os.push_back(mtp_forward(cs, std::span<const float>(&h[static_cast<std::size_t>(j) * D], D), std::span<const std::uint32_t>(&x[j + 1], 1), w)[0]);
    // cycles
    DsaCache cc;
    MtpShare sh;
    sh.on = share_on;
    const unsigned prompt = 41;  // bootstrap: prompt pairs 0 .. prompt-2 in chunks, then the first cycle starts at p = prompt-1
    unsigned p = 0;
    bool ok = true;
    while (p + 1 < prompt) {
        const unsigned R = std::min(1 + r.n(8), prompt - 1 - p);
        mtp_forward(cc, std::span<const float>(&h[static_cast<std::size_t>(p) * D], static_cast<std::size_t>(R) * D),
                    std::span<const std::uint32_t>(&x[p + 1], R), w, &sh, false);
        p += R;
    }
    unsigned cycles = 0, full = 0, zero = 0, cross = 0, steps = 0, ext_sparse = 0, ext_differ = 0;
    DsaCache cr = cc;  // the independent reference's own MTP cache
    while (p + 9 < T && ok) {
        const unsigned K = 1 + r.n(7), mode = r.n(3), m = mode == 0 ? 0 : (mode == 1 ? K : r.n(K + 1));
        cc.truncate(g_mutant == 4 ? std::min(cc.tokens(), p + m) : p);
        const auto oc = mtp_forward(cc, std::span<const float>(&h[static_cast<std::size_t>(p) * D], static_cast<std::size_t>(m + 1) * D),
                                    std::span<const std::uint32_t>(&x[p + 1], m + 1), w, &sh, false);
        ok = ok && caches_equal_prefix(cc, cs, p + m + 1);
        for (unsigned j = 0; j <= m && ok; ++j)
            ok = std::memcmp(oc[j].h.data(), os[p + j].h.data(), D * 4) == 0 && oc[j].top.id == os[p + j].top.id;
        // independent reference: catch-up rows with fresh selection, the last one's pools for the extensions
        cr.truncate(p);
        RefRow last;
        for (unsigned j = 0; j <= m; ++j)
            last = ref_mtp_row(cr, std::span<const float>(&h[static_cast<std::size_t>(p + j) * D], D), x[p + j + 1], w, nullptr, 0);
        const unsigned tl = p + m, P0 = (tl + 1) / kKpool;
        const std::vector<std::uint32_t> pools(last.tokens.begin(), last.tokens.begin() + static_cast<std::ptrdiff_t>(last.tokens.size() - (tl + 1 - P0 * kKpool)));
        std::vector<float> hp = oc[m].h;  // draft extension: K' - 1 steps from (h', d')
        std::uint32_t d = oc[m].top.id;
        std::vector<float> hr = last.h;
        std::uint32_t dr = last.top;
        const unsigned K2 = 1 + r.n(7);
        for (unsigned s = 1; s < K2 && ok; ++s) {
            auto od = mtp_forward(cc, hp, std::span<const std::uint32_t>(&d, 1), w, &sh, true);
            const RefRow rr = ref_mtp_row(cr, hr, dr, w, share_on ? &pools : nullptr, P0);
            ok = std::memcmp(od[0].h.data(), rr.h.data(), D * 4) == 0 && od[0].top.id == rr.top;
            ext_sparse += cc.tokens() / kKpool > kIdxPools;
            ext_differ += rr.tokens != rr.fresh;
            hp = od[0].h;
            d = od[0].top.id;
            hr = rr.h;
            dr = rr.top;
            ++steps;
        }
        ok = ok && caches_equal_prefix(cc, cr, cc.tokens());
        if ((p + K2 + m) / kKpool > (p + m + 1) / kKpool) ++cross;
        full += m == K;
        zero += m == 0;
        ++cycles;
        p += m + 1;
    }
    char b[400];
    std::snprintf(b, sizeof b, "mtp cycles (sharing %s): catch-up after truncation to p == straight run; every extension step == "
                               "independent reference (h', argmax, caches) (%u cycles, %u zero / %u full acceptance, %u extension steps, "
                               "%u sparse, %u where shared != fresh, %u crossing a pool, end %u)",
                  share_on ? "on" : "off", cycles, zero, full, steps, ext_sparse, ext_differ, cross, p);
    check(ok && zero > 0 && full > 0 && cross > 0 && p + 20 > T && (T < 2100 || (p > 2060 && ext_sparse > 0)) &&
              (!share_on || T < 2100 || ext_differ > 0),
          b);
}

}  // namespace

void test_adaptive() {
    auto table = seeded_cost_table();
    check(valid_cost_table(table), "adaptive measured seed is valid");
    float wire[11] = {};
    store_cost_table(table, wire);
    CostTable merged;
    check(load_cost_table(wire, 17, merged) && merged.version == 17 && merged.catchup_ms == 3.1F,
          "adaptive wire layout includes catch-up and version");
    Calibration calibration;
    check(calibration.probability(1, 0.5F) == 0.90F && calibration.probability(2, 0.5F) == 0.80F &&
          calibration.probability(3, 0.5F) == 0.70F, "calibration virtual priors");
    calibration.observe(1, 0.5F, false);
    check(calibration.probability(1, 0.5F) < 0.9F && calibration.probability(1, 0.1F) == 0.9F,
          "calibration updates only reached confidence bin");
    check(Calibration{}.probability(1, 0.5F) == 0.9F, "calibration resets per prompt");
    check(calibration.probability(2, -1) == calibration.probability(2, 0) &&
          calibration.probability(2, 2) == calibration.probability(2, 1), "confidence bins clamp");
    check(draft_limit(99, 100, 5, 100) == 7 && draft_limit(3, 1, 5, 100) == 0 &&
          draft_limit(3, 0, 5, 100) == 0 && draft_limit(3, 10, 99, 100) == 0 &&
          draft_limit(3, 10, 101, 100) == 0 && draft_limit(3, 3, 5, 100) == 2,
          "adaptive launch limits clamp budget, capacity, K and underflow");
    WindowEstimate w{1, 0.9F, 1.9F, table.verify_ms[2] + table.catchup_ms};
    check(window_extend(table, w, 0.8F, 3), "adaptive extension uses current predicted throughput");
    check(!window_extend(table, w, 0.0F, 3) && !window_extend(table, w, 1, 1), "adaptive closes at low survival or Kmax");
    // Two deliberately unrelated local clocks/publishers; decisions consume only a returned rank-0 packet.
    auto local0 = table, local1 = table;
    bool identical = true;
    for (unsigned i = 0; i < 32; ++i) {
        observe_cost(local0, 2, 40 + i);
        observe_cost(local1, 2, 4000 + 20 * i);
        store_cost_table(local0, wire);
        CostTable a, b;
        identical = identical && load_cost_table(wire, local0.version, a) && load_cost_table(wire, local0.version, b);
        identical = identical && window_extend(a, w, 0.8F, 3) == window_extend(b, w, 0.8F, 3);
    }
    check(identical && local0.verify_ms[2] != local1.verify_ms[2], "identical merged inputs ignore differing local timings");
    {  // a window that only verifies R = 4 keeps R = 3 one slope below it (no stale-seed K lock-in)
        auto t = seeded_cost_table();
        for (unsigned i = 0; i < 64; ++i) observe_cost(t, 4, 60.0);
        const float d = t.verify_ms[4] - t.verify_ms[3];
        check(t.verify_ms[4] < 61.0F && d > 9.0F && d < 11.0F && t.verify_ms[1] < t.verify_ms[3],
              "unsampled verify rows follow the sampled row by the seed slope");
        for (unsigned i = 0; i < 64; ++i) observe_cost(t, 3, 52.0);
        const float d2 = t.verify_ms[4] - t.verify_ms[3];
        check(d2 > 7.0F && d2 < 9.0F && std::fabs((t.verify_ms[3] - t.verify_ms[2]) - d2) < 0.01F,
              "two sampled rows set the slope for the unsampled ones");
        // chat-like acceptance (n2 traces: survival to depth 3 ~0.61, conditional 0.63) closes at K2 under the
        // measured table; code-like (0.85 / 0.86) extends to K3.
        const auto m = seeded_cost_table();
        const float c2 = m.verify_ms[3] + m.step_ms + m.catchup_ms;
        check(!window_extend(m, WindowEstimate{2, 0.61F, 1.0F + 0.84F + 0.61F, c2}, 0.63F, 3) &&
                  window_extend(m, WindowEstimate{2, 0.85F, 1.0F + 0.92F + 0.85F, c2}, 0.86F, 3),
              "measured table: chat stops at K2, code extends to K3");
    }
    observe_cost(table, 2, 1000);
    check(valid_cost_table(table) && table.verify_ms[8] >= table.verify_ms[2], "EMA publication enforces monotone verify costs");
    store_cost_table(table, wire);
    wire[9] = 0;
    check(!load_cost_table(wire, 99, merged), "invalid merged table rejected for fixed-K fallback");
    wire[9] = std::numeric_limits<float>::quiet_NaN();
    check(!load_cost_table(wire, 99, merged), "NaN table rejected");
    store_cost_table(table, wire);
    wire[3] = wire[2] - 1;
    check(!load_cost_table(wire, 99, merged), "nonmonotone merged table rejected");
}


// GLM binding of the shared strix::spec Arbiter (glm_spec_run.cpp, resolver row STRIX_SPEC_ARBITER=1): each TP2 rank runs
// its own Arbiter and both must take the same decision every cycle with no exchange. learn_costs = false plus costs
// seeded from the replicated CostTable every cycle make decide() a pure function of replicated data, so rank-local walls
// given to observe() (deliberately different here) never change a decision. Lookup windows stay <= 7 drafts (8 rows:
// the Engine::mtp catch-up bound), and on a verbatim copy run the byte-priced arbiter does choose lookup.
void test_arbiter_replica() {
    namespace ss = strix::spec;
    std::mt19937_64 rng(11);
    std::vector<std::uint32_t> truth;  // the target's greedy stream: prompt, then the output
    for (int i = 0; i < 1500; ++i) truth.push_back(static_cast<std::uint32_t>(rng() % 40U));
    const std::size_t prompt = truth.size(), copy_end = prompt + 400;
    for (std::size_t i = 0; i < 400; ++i) truth.push_back(truth[200 + i]);  // verbatim copy of a prompt span
    for (int i = 0; i < 400; ++i) truth.push_back(static_cast<std::uint32_t>(1000U + rng() % 5000U));  // new text
    const CostTable table = seeded_cost_table();
    ss::ArbiterConfig config;
    config.learn_costs = false;
    ss::Arbiter rank0(config), rank1(config);
    ss::ContextProposer prop0, prop1;
    prop0.commit(std::span<const std::uint32_t>(truth.data(), prompt));
    prop1.commit(std::span<const std::uint32_t>(truth.data(), prompt));
    std::mt19937_64 accept_rng(5);
    std::size_t p = prompt;
    unsigned cycles = 0, lookup_copy = 0, lookup_new = 0;
    bool same = true, bounded = true;
    while (p + 9 < truth.size()) {
        for (std::uint32_t r = 1; r <= 8; ++r) {
            rank0.seed_cost(r, static_cast<double>(table.verify_ms[r] + table.catchup_ms));
            rank1.seed_cost(r, static_cast<double>(table.verify_ms[r] + table.catchup_ms));
        }
        const ss::Proposal q0 = prop0.propose({}, 7), q1 = prop1.propose({}, 7);
        ss::StepInput in0;
        in0.lookup = &q0;
        in0.max_rows = 8;
        in0.context = p;
        in0.model_max_k = 3;
        in0.model_pass_tokens = 2.0;
        in0.model_pass_ms = static_cast<double>(table.verify_ms[3] + table.step_ms + table.catchup_ms);
        ss::StepInput in1 = in0;
        in1.lookup = &q1;
        const ss::Decision d0 = rank0.decide(in0), d1 = rank1.decide(in1);
        same = same && d0.source == d1.source && d0.k == d1.k && d0.rows == d1.rows;
        bounded = bounded && d0.k <= 7 && d0.rows <= 8;
        std::uint32_t m = 0;  // accepted drafts: computed once (both ranks see the same merged argmax)
        if (d0.source == ss::Source::lookup) {
            while (m < d0.k && m < q0.tokens.size() && q0.tokens[m] == truth[p + m]) ++m;
            if (p < copy_end) ++lookup_copy;
            else ++lookup_new;
        } else if (d0.source == ss::Source::model) {
            m = static_cast<std::uint32_t>(accept_rng() % (d0.k + 1U));
        }
        const std::span<const std::uint32_t> emitted(truth.data() + p, m + 1U);
        ss::Outcome o0{d0.source, q0.bucket(), d0.k, m, d0.k + 1U, 40.0 + d0.k, 0.0, p};
        ss::Outcome o1 = o0;
        o1.bucket = q1.bucket();
        o1.verify_ms = 90.0 + 7.0 * d0.k;  // the other rank's local wall differs
        rank0.observe(o0, emitted);
        rank1.observe(o1, emitted);
        prop0.commit(emitted);
        prop1.commit(emitted);
        p += m + 1U;
        ++cycles;
    }
    check(same, "arbiter replica: both ranks decide the same in all " + std::to_string(cycles) + " cycles (local walls differ)");
    check(bounded, "arbiter replica: lookup windows <= 7 drafts / 8 rows");
    check(lookup_copy > 0, "arbiter replica: lookup chosen on the verbatim copy run (" + std::to_string(lookup_copy) + " cycles)");
    std::printf("     arbiter replica: lookup cycles on new text %u\n", lookup_new);
}

// Retained CommExchange inline arithmetic: an independent oracle for the extracted helper.
void old_inline_merge(std::span<MergeRow> rows, MergeCtl& ctl, std::span<const MergeRow> peer,
                      const MergeCtl& pc, std::uint32_t rank) {
    const MergeCtl& c0 = rank == 0 ? ctl : pc;
    const MergeCtl& c1 = rank == 0 ? pc : ctl;
    MergeCtl out = c0;
    out.replay_flag = c0.replay_flag | c1.replay_flag;
    out.mtp_max = std::max(c0.mtp_max, c1.mtp_max);
    out.mtp_sum = c0.mtp_sum * std::exp(c0.mtp_max - out.mtp_max) + c1.mtp_sum * std::exp(c1.mtp_max - out.mtp_max);
    ctl = out;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const MergeRow p = peer[r];
        const MergeRow& a = rank == 0 ? rows[r] : p;
        const MergeRow& b = rank == 0 ? p : rows[r];
        MergeRow m = (b.value > a.value || (b.value == a.value && b.id < a.id)) ? b : a;
        m.flag = a.flag | b.flag;
        rows[r] = m;
    }
}

void test_merge_rank_order() {
    // A wide target is still one control and a single packed row span.
    std::array<MergeRow, 512> wide0{}, wide1{};
    for (unsigned row = 0; row < wide0.size(); ++row) {
        wide0[row] = {1.0F, 2U * row + 1U, 2U};
        wide1[row] = {1.0F, 2U * row, 4U};
    }
    MergeCtl c0_wide{}, c1_wide{};
    c0_wide.replay_flag = 1U;
    c1_wide.replay_flag = 2U;
    auto oracle_wide = wide0;
    auto expected_ctl = c0_wide;
    old_inline_merge(oracle_wide, expected_ctl, wide1, c1_wide, 0U);
    merge_rank_order(wide0, c0_wide, wide1, c1_wide, 0U);
    check(std::memcmp(wide0.data(), oracle_wide.data(), sizeof(wide0)) == 0 &&
          std::memcmp(&c0_wide, &expected_ctl, sizeof(c0_wide)) == 0, "wide target merge inline oracle");

    // All candidates are NaN-free; infinities are excluded here too (head checkpoint owns C5).
    const std::array<MergeRow, 8> r0{{{1, 9, 1}, {2, 8, 2}, {3, 7, 4}, {0.0F, 5, 8},
                                    {-0.0F, 6, 16}, {-4, 3, 32}, {0.0F, 2, 64}, {-0.0F, 1, 128}}};
    const std::array<MergeRow, 8> r1{{{2, 10, 2}, {2, 7, 4}, {3, 8, 8}, {-0.0F, 5, 16},
                                    {0.0F, 6, 32}, {-5, 2, 64}, {-0.0F, 1, 128}, {0.0F, 2, 256}}};
    const std::array<unsigned, 8> ids{10, 7, 7, 5, 6, 3, 1, 1};
    const std::array<float, 6> maxima{-0.0F, 0.0F, -100.25F, 13.125F, 0.0001F, 88.0F};
    for (unsigned n = 1; n <= 8; ++n) for (float m0 : maxima) for (float m1 : maxima) {
        MergeCtl c0{}, c1{};
        c0.cycle = c1.cycle = 17;
        c0.step = c1.step = 3;
        c0.kind = c1.kind = 2;
        c0.replay_flag = 2; c1.replay_flag = 8;
        c0.table_version = 19; c1.table_version = 99;
        for (unsigned j = 0; j < 11; ++j) { c0.table[j] = static_cast<float>(j + 1); c1.table[j] = -1; }
        c0.mtp_max = m0; c1.mtp_max = m1;
        c0.mtp_sum = 1.234567F; c1.mtp_sum = 17.76543F;
        auto expected = r0;
        auto ec = c0;
        old_inline_merge({expected.data(), n}, ec, {r1.data(), n}, c1, 0);
        for (std::uint32_t rank = 0; rank < 2; ++rank) {
            auto mine = rank == 0 ? r0 : r1;
            const auto& peer = rank == 0 ? r1 : r0;
            auto ctl = rank == 0 ? c0 : c1;
            const auto& pc = rank == 0 ? c1 : c0;
            auto oracle = mine;
            auto oc = ctl;
            old_inline_merge({oracle.data(), n}, oc, {peer.data(), n}, pc, rank);
            merge_rank_order({mine.data(), n}, ctl, {peer.data(), n}, pc, rank);
            check(std::memcmp(mine.data(), oracle.data(), n * sizeof(MergeRow)) == 0, "merge row inline oracle");
            check(std::memcmp(&ctl, &oc, sizeof(ctl)) == 0, "merge ctl inline oracle / sum bits");
            check(std::memcmp(mine.data(), expected.data(), n * sizeof(MergeRow)) == 0, "merge both rank orientations");
            check(std::memcmp(&ctl, &ec, sizeof(ctl)) == 0, "merge rank agreement / table ownership");
            check(ctl.replay_flag == 10 && ctl.table_version == 19, "merge replay OR / rank-0 version");
            for (unsigned j = 0; j < n; ++j) {
                check(std::isfinite(mine[j].value), "merge NaN-free candidates");
                check(mine[j].id == ids[j] && mine[j].flag == (r0[j].flag | r1[j].flag), "merge R18 / row OR");
            }
            if (n >= 5) {
                check(std::bit_cast<std::uint32_t>(mine[3].value) == 0, "merge +0 rank-0 tie");
                check(std::bit_cast<std::uint32_t>(mine[4].value) == 0x80000000U, "merge -0 rank-0 tie");
            }
            for (unsigned field = 0; field < 3; ++field) {
                auto bad = pc;
                if (field == 0) ++bad.cycle;
                if (field == 1) ++bad.step;
                if (field == 2) ++bad.kind;
                auto untouched = mine;
                auto before = ctl;
                bool threw = false;
                try { merge_rank_order({mine.data(), n}, ctl, {peer.data(), n}, bad, rank); }
                catch (const std::runtime_error&) { threw = true; }
                check(threw, "merge control mismatch throws");
                check(std::memcmp(&before, &ctl, sizeof(ctl)) == 0 &&
                      std::memcmp(mine.data(), untouched.data(), sizeof(mine)) == 0, "mismatch leaves output untouched");
            }
        }
    }
}

void test_verify_reply() {
    struct Output {
        std::vector<std::uint32_t> id, flag;
        bool replay_flag = false;
    };
    strix::spec::PairVerifyReply<MergeCtl, 8> reply{};
    reply.control.replay_flag = 3U;
    reply.control.table_version = 12U;
    reply.picks[0] = {23, 1};
    reply.picks[1] = {42, 4};
    MergeCtl control{};
    const auto out = strix::serve::reply_to_verify<Output>(reply, 2U, control);
    check(out.id == std::vector<std::uint32_t>{23, 42} && out.flag == std::vector<std::uint32_t>{1, 4} &&
              out.replay_flag && std::memcmp(&reply.control, &control, sizeof(control)) == 0,
          "device verify reply preserves picks in row order and the zero normalizer");

    reply.control.mtp_max = -0.0F;
    reply.control.mtp_sum = 1.234567F;
    reply.rank1_max = 1.25F;
    reply.rank1_sum = 5.432101F;
    MergeCtl oracle = reply.control;
    MergeCtl peer{};
    peer.mtp_max = reply.rank1_max;
    peer.mtp_sum = reply.rank1_sum;
    old_inline_merge({}, oracle, {}, peer, 0U);
    (void)strix::serve::reply_to_verify<Output>(reply, 2U, control);
    check(std::memcmp(&oracle, &control, sizeof(control)) == 0, "scored verify reply matches the rank-order oracle");

    reply.mismatch = 1U;
    bool threw = false;
    try { (void)strix::serve::reply_to_verify<Output>(reply, 2U, control); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw && std::memcmp(&oracle, &control, sizeof(control)) == 0,
          "device verify mismatch never publishes control");
}

void test_paid_mtp_seed_policy() {
    namespace ss = strix::spec;
    const CostTable table = seeded_cost_table();
    Calibration cal;
    check(has_paid_mtp_seed(true, true, table, cal, 0.90F),
          "paid_mtp_seed: gate-open seed.draft is preserved under adaptive policy");
    check(!has_paid_mtp_seed(false, true, table, cal, 0.90F),
          "paid_mtp_seed: empty seed allows plain arm");
    check(has_paid_mtp_seed(true, false, table, cal, 0.10F),
          "paid_mtp_seed: non-adaptive mode keeps any available seed.draft");
    // Drive calibration below window_gate_open break-even (~0.2675 for seeded_cost_table).
    for (int i = 0; i < 20; ++i) cal.observe(1U, 0.10F, false);
    check(!has_paid_mtp_seed(true, true, table, cal, 0.10F),
          "paid_mtp_seed: gate-closed seed permits plain arm without wasting verify");

    // Simulate GreedyDecoder's ArmSelector wiring across 100 passes with a paid gate-open seed:
    // "plain" must NEVER be probed or discard the already-paid seed.draft, while "lookup" still competes.
    bool plain_available = false;
    bool lookup_available = false;
    ss::ArmSelector sel;
    const auto mtp_arm = sel.add("mtp");
    const auto plain_arm = sel.add("plain", 0.0, [&](std::uint64_t, std::uint32_t) { return plain_available; });
    const auto lookup_arm = sel.add("lookup", 0.0, [&](std::uint64_t, std::uint32_t) { return lookup_available; });
    const std::array<std::uint32_t, 1> one{1U};
    const std::array<std::uint32_t, 2> two{1U, 2U};
    const std::array<std::uint32_t, 4> four{1U, 2U, 3U, 4U};
    Calibration fresh_cal;
    for (unsigned step = 0; step < 64; ++step) {
        const bool paid = has_paid_mtp_seed(true, true, table, fresh_cal, 0.85F);
        plain_available = !paid;
        lookup_available = false;
        const auto arm = sel.begin_pass(100U + step, 8U);
        check(arm == mtp_arm, "paid_mtp_seed: ArmSelector never probes plain while a paid gate-open seed is ready");
        sel.end_pass(arm, two, static_cast<double>(table.verify_ms[2] + table.catchup_ms));
    }
    check(sel.stats(plain_arm).passes == 0U && sel.stats(plain_arm).probes == 0U,
          "paid_mtp_seed: zero plain passes/probes wasted over 64 paid-seed cycles");
    // When lookup becomes available on a copy span, lookup still competes and wins.
    for (unsigned step = 64; step < 96; ++step) {
        plain_available = !has_paid_mtp_seed(true, true, table, fresh_cal, 0.85F);
        lookup_available = true;
        const auto arm = sel.begin_pass(100U + step, 8U);
        if (arm == lookup_arm) sel.end_pass(arm, four, static_cast<double>(table.verify_ms[4] + table.catchup_ms));
        else sel.end_pass(arm, two, static_cast<double>(table.verify_ms[2] + table.catchup_ms));
    }
    check(sel.stats(lookup_arm).passes > 0U && sel.active() == lookup_arm,
          "paid_mtp_seed: lookup arm still competes and wins on copy spans");
    // When seed closes (e.g. disabled or gate-closed), plain becomes available, then yields immediately when paid seed returns.
    lookup_available = false;
    plain_available = !has_paid_mtp_seed(false, true, table, fresh_cal, 0.0F);
    check(plain_available, "paid_mtp_seed: plain becomes available when no paid seed exists");
    sel.end_pass(sel.begin_pass(200U, 8U), one, static_cast<double>(table.verify_ms[1] + table.catchup_ms));
    plain_available = !has_paid_mtp_seed(true, true, table, fresh_cal, 0.85F);
    check(sel.begin_pass(201U, 8U) == mtp_arm,
          "paid_mtp_seed: mtp immediately resumes once a paid gate-open seed returns");
}

int main(int argc, char** argv) {
    const unsigned total = argc > 1 ? static_cast<unsigned>(std::stoul(argv[1])) : 2300;
    const std::uint64_t seed = argc > 2 ? std::stoull(argv[2]) : 7;
    g_mutant = argc > 3 ? std::stoi(argv[3]) : 0;
    try {
        head_argmax_adapter();
        test_merge_rank_order();
        test_verify_reply();
        test_adaptive();
        test_arbiter_replica();
        test_paid_mtp_seed_policy();
        test_accept();
        test_accept_held();
        test_equivalence(total, seed);
        test_mtp(seed + 1);
        if (g_mutant == 0 || g_mutant == 4) {
            test_mtp_cycles(seed + 2, true, 2200);
            test_mtp_cycles(seed + 3, false, 600);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
