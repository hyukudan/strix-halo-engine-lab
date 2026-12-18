// Host contract of the prompt MTP trim (src/glm/engine/glm_mtp_trim.hpp, STRIX_GLM_PF_MTP_TRIM):
//   1. the switch: default ON; only exactly "0" turns it off (unset, empty and other text keep it on);
//   2. the plan: interior prompt rows (no consumed output) with a cache-only DSA form take the trimmed pass with no
//      collective; decode drafter steps, verify replays, passes whose output a caller reads and paths without the
//      cache-only form (KV shard) keep the full pass. There is no deferred flag: the trimmed pass keeps the full
//      pass's per-piece readback and synchronization;
//   3. the route (receipt effective value): trimmed only with the request, MTP on, the chunked exact prefill and an
//      unsharded DSA state, each refusal with its own reason name;
//   4. the cache-only indexer projection group runs wk and gate only (no weights_proj), and GlmPfPath::dsa_cache binds
//      that constant (source check);
//   5. a host model of the chunked prompt drafter: every prompt position gets exactly one cache append (interior
//      pairs per chunk, then the single-row seed for the terminal position), the trimmed and full schedules leave
//      the same cache, and the seed's drafter output (the only consumed row) is the same; the interior outputs the
//      trimmed schedule no longer computes are never read.
#include "glm/engine/glm_mtp_trim.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef STRIX_SOURCE_DIR
#error "STRIX_SOURCE_DIR is required (source check of GlmPfPath::dsa_cache)"
#endif

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

namespace mt = strix::glm::mtp_trim;

void test_switch() {
    check(std::strcmp(mt::kEnv, "STRIX_GLM_PF_MTP_TRIM") == 0, "switch name");
    check(mt::requested_from(nullptr), "default ON: unset is on");
    check(mt::requested_from(""), "default ON: empty is on");
    check(mt::requested_from("1"), "1 is on");
    check(!mt::requested_from("0"), "explicit opt-out: 0 is off");
    check(mt::requested_from("00"), "exact match: only \"0\" opts out");
    check(mt::requested_from("false"), "exact match: other text keeps the default");
}

mt::Inputs interior() {
    mt::Inputs in;
    in.requested = true;
    in.prompt = true;
    in.consumed_rows = 0;
    in.cache_form = true;
    return in;
}

void test_plan() {
    {
        mt::Inputs in = interior();
        in.requested = false;  // STRIX_GLM_PF_MTP_TRIM=0
        const auto p = mt::plan(in);
        check(!p.cache_only && p.collectives == 2 && p.reason == mt::Reason::off, "opt-out keeps the full pass");
        check(std::strcmp(mt::reason_name(p.reason), "off") == 0, "off reason name");
    }
    {
        const auto p = mt::plan(interior());
        check(p.cache_only && p.collectives == 0 && p.reason == mt::Reason::trimmed,
              "interior prompt rows: cache-only, no collective");
        check(std::strcmp(mt::reason_name(p.reason), "trimmed") == 0, "reason name");
    }
    {
        mt::Inputs in = interior();
        in.prompt = false;  // decode drafter step / verify replay: m_h feeds the head
        const auto p = mt::plan(in);
        check(!p.cache_only && p.collectives == 2 && p.reason == mt::Reason::decode, "decode drafter keeps the full pass");
    }
    for (unsigned consumed : {1U, 7U, 8192U}) {
        mt::Inputs in = interior();
        in.consumed_rows = consumed;  // a boundary row whose output a caller reads
        const auto p = mt::plan(in);
        check(!p.cache_only && p.collectives == 2 && p.reason == mt::Reason::consumed, "consumed rows keep the full pass");
    }
    {
        mt::Inputs in = interior();
        in.cache_form = false;  // KV-sharded DSA state: prefill_rows owns the whole layer
        const auto p = mt::plan(in);
        check(!p.cache_only && p.collectives == 2 && p.reason == mt::Reason::no_cache_form,
              "KV shard (no cache-only form) falls back to the full pass");
        check(std::strcmp(mt::reason_name(p.reason), "no-cache-form") == 0, "no-cache-form reason name");
    }
    // Both ranks derive the same collective count from the same inputs (the pair hello and fingerprint carry it).
    for (unsigned mask = 0; mask < 16U; ++mask) {
        mt::Inputs in;
        in.requested = (mask & 1U) != 0;
        in.prompt = (mask & 2U) != 0;
        in.consumed_rows = (mask & 4U) != 0 ? 1U : 0U;
        in.cache_form = (mask & 8U) != 0;
        const auto p = mt::plan(in);
        const bool trimmed = in.requested && in.prompt && in.consumed_rows == 0 && in.cache_form;
        check(p.cache_only == trimmed, "trim iff requested, prompt, nothing consumed, cache form");
        check(p.collectives == (trimmed ? 0U : 2U), "collectives follow the pass");
    }
}

void test_route() {
    const mt::Route deflt{mt::requested_from(nullptr), true, true, false};
    {
        const auto p = mt::route_plan(deflt);
        check(p.cache_only && p.reason == mt::Reason::trimmed, "default: MTP + chunked prefill + replicated KV is trimmed");
    }
    {
        mt::Route r = deflt;
        r.requested = mt::requested_from("0");
        const auto p = mt::route_plan(r);
        check(!p.cache_only && p.reason == mt::Reason::off, "STRIX_GLM_PF_MTP_TRIM=0: effective off");
    }
    {
        mt::Route r = deflt;
        r.mtp = false;  // --mtp 0: no drafter, no prompt teacher forcing
        const auto p = mt::route_plan(r);
        check(!p.cache_only && p.reason == mt::Reason::no_mtp, "--mtp 0: effective off");
        check(std::strcmp(mt::reason_name(p.reason), "no-mtp") == 0, "no-mtp reason name");
    }
    {
        mt::Route r = deflt;
        r.kv_shard = true;
        const auto p = mt::route_plan(r);
        check(!p.cache_only && p.reason == mt::Reason::no_cache_form && p.collectives == 2,
              "KV shard: effective off, full pass");
    }
    {
        mt::Route r = deflt;
        r.chunked_prefill = false;  // --prefill ref: prefill_mtp refuses the path
        const auto p = mt::route_plan(r);
        check(!p.cache_only && p.reason == mt::Reason::wrong_route, "reference prefill: effective off");
        check(std::strcmp(mt::reason_name(p.reason), "no-chunked-prefill") == 0, "wrong-route reason name");
    }
    for (unsigned mask = 0; mask < 16U; ++mask) {
        const mt::Route r{(mask & 1U) != 0, (mask & 2U) != 0, (mask & 4U) != 0, (mask & 8U) != 0};
        const bool on = r.requested && r.mtp && r.chunked_prefill && !r.kv_shard;
        check(mt::route_plan(r).cache_only == on, "effective iff requested, MTP, chunked prefill and no KV shard");
    }
}

std::string read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

void test_cache_index_projections() {
    static_assert(!mt::kCacheIndexQuery, "the cache-only form never computes the indexer query projections");
    static_assert(mt::index_projection_jobs(mt::kCacheIndexQuery) == 2U, "cache-only form: wk and gate only");
    static_assert(mt::index_projection_jobs(true) == 3U, "full form: wk, gate and weights_proj");
    const std::string src = read_file(STRIX_SOURCE_DIR "/src/glm/prefill/glm_pf_path.hip");
    check(!src.empty(), "glm_pf_path.hip readable");
    const auto begin = src.find("void dsa_cache(");
    const auto end = begin == std::string::npos ? begin : src.find("\n    }\n", begin);
    check(begin != std::string::npos && end != std::string::npos, "dsa_cache body found");
    if (begin != std::string::npos && end != std::string::npos) {
        const std::string body = src.substr(begin, end - begin);
        check(body.find("dsa_index_projections(w, c, x, R, mtp_trim::kCacheIndexQuery)") != std::string::npos,
              "dsa_cache passes query=false to the projection group");
        check(body.find("index_query(") == std::string::npos, "dsa_cache does not follow dsa()'s query decision");
    }
    const auto proj = src.find("void dsa_index_projections(");
    const auto proj_end = proj == std::string::npos ? proj : src.find("\n    }\n", proj);
    check(proj != std::string::npos && proj_end != std::string::npos, "dsa_index_projections body found");
    if (proj != std::string::npos && proj_end != std::string::npos) {
        const std::string body = src.substr(proj, proj_end - proj);
        // The route is chosen on the full group (the same WMMA / FMA choice as dsa()); both routes run `jobs`.
        check(body.find("kda_wmma::supported(D::WType::F16, kHidden, px, 3, R)") != std::string::npos,
              "route admission on the full group");
        check(body.find("kda_wmma::dense_group(x, kHidden, px, jobs,") != std::string::npos, "WMMA route honours query=false");
        check(body.find("dense_rows_group(x, D::WType::F16, kHidden, px, jobs,") != std::string::npos,
              "FMA route honours query=false");
    }
}

// Host model of layer 45 on one slot: a cache append depends on its own row only (eh_proj -> in_norm -> kv_a / wk /
// gate); a row's output depends on its row and the causal cache (attention) and then on itself (MoE).
struct Model {
    std::vector<std::uint64_t> cache;  // position -> producer value (latent / keys)
    std::vector<std::optional<std::uint64_t>> out;  // m_h of the last pass, by pass row
    unsigned appends = 0, collectives = 0, syncs = 0;

    static std::uint64_t producer(std::uint64_t h, std::uint32_t tok, std::uint64_t pos) {
        return (h * 0x9e3779b97f4a7c15ULL) ^ (std::uint64_t{tok} << 17U) ^ (pos * 0xbf58476d1ce4e5b9ULL);
    }
    std::uint64_t attend(std::uint64_t pos, std::uint64_t self) const {
        std::uint64_t acc = self;
        for (std::uint64_t p = 0; p <= pos; ++p) acc = acc * 31U + cache.at(p);
        return acc ^ 0x5555U;  // then MoE / head_norm
    }
    // One pass of R rows at pos0 (the drafter input h_j of row j pairs with token t_{j+1}); the caller then reads the
    // flag and synchronizes (both schedules).
    void pass(const std::vector<std::uint64_t>& h, const std::vector<std::uint32_t>& tok, std::uint64_t pos0, bool cache_only) {
        const auto R = h.size();
        for (std::size_t j = 0; j < R; ++j) {
            const auto pos = pos0 + j;
            if (cache.size() <= pos) cache.resize(pos + 1, 0);
            cache[pos] = producer(h[j], tok[j], pos);
            ++appends;
        }
        out.assign(R, std::nullopt);
        ++syncs;
        if (cache_only) return;
        collectives += 2;
        for (std::size_t j = 0; j < R; ++j) out[j] = attend(pos0 + j, cache[pos0 + j]);
    }
};

struct PromptResult {
    std::vector<std::uint64_t> cache;
    std::uint64_t seed = 0;
    unsigned appends = 0, collectives = 0, syncs = 0;
};

// prefill_mtp_advance: per piece of C rows, pairs = min(R, N - c0 - 1) teacher-forced rows (none of their outputs is
// read), then the single-row seed (bootstrap mtp()) at position N - 1 with the trunk's y0; its m_h is consumed.
PromptResult run_prompt(const std::vector<std::uint32_t>& tokens, std::size_t C, bool trim) {
    Model m;
    const std::size_t N = tokens.size();
    auto trunk = [&](std::size_t row) { return std::uint64_t{0xabcdef} * (row + 1) + tokens[row]; };
    for (std::size_t c0 = 0; c0 < N; c0 += C) {
        const std::size_t R = std::min(C, N - c0);
        const std::size_t pairs = std::min(R, N - c0 - 1);
        if (pairs == 0) continue;
        std::vector<std::uint64_t> h(pairs);
        std::vector<std::uint32_t> t(pairs);
        for (std::size_t j = 0; j < pairs; ++j) {
            h[j] = trunk(c0 + j);
            t[j] = tokens[c0 + 1 + j];
        }
        mt::Inputs in;
        in.requested = trim;
        in.prompt = true;
        in.consumed_rows = 0;
        in.cache_form = true;
        const auto plan = mt::plan(in);
        m.pass(h, t, c0, plan.cache_only);
    }
    const std::uint32_t y0 = 7;  // the trunk head's token after the prompt
    mt::Inputs seed_in;
    seed_in.requested = trim;
    seed_in.prompt = false;  // the seed is the decode drafter body: its output feeds the head
    seed_in.consumed_rows = 1;
    seed_in.cache_form = true;
    const auto seed_plan = mt::plan(seed_in);
    check(!seed_plan.cache_only, "the seed row keeps the full pass");
    m.pass({trunk(N - 1)}, {y0}, N - 1, seed_plan.cache_only);
    PromptResult r;
    r.cache = m.cache;
    r.seed = m.out.at(0).value();
    r.appends = m.appends;
    r.collectives = m.collectives;
    r.syncs = m.syncs;
    return r;
}

void test_prompt_model() {
    for (std::size_t N : {std::size_t{1}, std::size_t{2}, std::size_t{9}, std::size_t{16}, std::size_t{17}, std::size_t{33}}) {
        for (std::size_t C : {std::size_t{1}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
            std::vector<std::uint32_t> tokens(N);
            for (std::size_t i = 0; i < N; ++i) tokens[i] = static_cast<std::uint32_t>((i * 2654435761U) % 154880U);
            const auto full = run_prompt(tokens, C, false), trim = run_prompt(tokens, C, true);
            check(full.cache.size() == N && full.appends == N, "every prompt position appended exactly once (full)");
            check(trim.appends == N, "every prompt position appended exactly once (trimmed)");
            check(full.cache == trim.cache, "trimmed prompt leaves the same layer-45 cache");
            check(full.seed == trim.seed, "the consumed seed row is the same");
            const std::size_t pieces = N > 1 ? (N - 1 + C - 1) / C : 0;  // pieces with at least one pair
            check(full.collectives == 2U * (static_cast<unsigned>(pieces) + 1U), "full: two all-reduces per piece + seed");
            check(trim.collectives == 2U, "trimmed: only the seed's two all-reduces");
            check(full.syncs == trim.syncs && trim.syncs == static_cast<unsigned>(pieces) + 1U,
                  "trimmed: the same per-piece synchronization as the full pass");
        }
    }
}

}  // namespace

int main() {
    test_switch();
    test_plan();
    test_route();
    test_cache_index_projections();
    test_prompt_model();
    if (g_fail != 0) {
        std::printf("glm mtp trim cpu tests: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("glm mtp trim cpu tests: PASS\n");
    return 0;
}
