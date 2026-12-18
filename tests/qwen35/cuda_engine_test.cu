// CudaEngine bitwise tests on a small synthetic qwen35 model (device generated weights):
//  1. serial decode == forward_rows(R) + commit(k) chains (random R and k, also k = 0 and k < R), logits and hidden, bf16 and q8_0
//  2. CUDA graph on == graph off
//  3. MTP: rows in one call == rows one at a time
//  --kv8fed: decode_attn8 verify fed (forward_rows_fed) == unfed (forward_rows) after a big prefill (bounded ticket)
//  --kv8tree: tree / serial bitwise logits and hidden over one e4m3 KV reader (bounded ticket)
//  --kv8reset: a large FP8 append after reset and a BF16 window must match a fresh engine
// Home: specific (qwen35 engine test).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strix/qwen35/cuda_engine.hpp"
#include "strix/cuda_core/dense_big.hpp"
#include "strix/spec/verify/tree_window.hpp"

namespace q = strix::qwen35;
static int g_fail = 0;
#define CHECK(c, ...)                         \
    do {                                      \
        if (!(c)) {                           \
            std::printf("FAIL: " __VA_ARGS__); \
            std::printf("\n");                \
            ++g_fail;                         \
        }                                     \
    } while (0)

static q::Config small_cfg() {
    q::Config c;
    c.layers = 8;
    c.hidden = 512;
    c.intermediate = 1024;
    c.vocab = 2048;
    c.heads = 6;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.rotary_dim = 64;
    c.gdn_key_heads = 2;
    c.gdn_value_heads = 6;
    c.mtp_layers = 1;
    return c;
}

struct Rec {
    std::vector<float> logits, hidden;  // [pos][V], [pos][H]
};

static void run_serial(q::CudaEngine& E, const std::vector<std::uint32_t>& tok, Rec& r) {
    const auto& c = E.config();
    E.reset();
    r.logits.assign(tok.size() * c.vocab, 0);
    r.hidden.assign(tok.size() * c.hidden, 0);
    for (std::size_t i = 0; i < tok.size(); ++i) {
        const auto o = E.forward_rows(&tok[i], 1, q::LogitRows::all);
        E.read_logits(o, 0, &r.logits[i * c.vocab]);
        E.read_hidden(o.hidden_post, 1, &r.hidden[i * c.hidden]);
        E.commit(1);
    }
}

static void run_chain(q::CudaEngine& E, const std::vector<std::uint32_t>& tok, Rec& r, std::mt19937& rng, bool mark) {
    const auto& c = E.config();
    E.reset();
    r.logits.assign(tok.size() * c.vocab, 0);
    r.hidden.assign(tok.size() * c.hidden, 0);
    std::size_t pos = 0;
    int zero_k = 0, partial = 0, full = 0;
    std::vector<float> lg(c.vocab), hd(32 * c.hidden);
    while (pos < tok.size()) {
        const std::uint32_t R = std::min<std::size_t>(1 + rng() % 32, tok.size() - pos);
        const auto o = E.forward_rows(&tok[pos], R, q::LogitRows::all);
        E.read_hidden(o.hidden_post, R, hd.data());
        for (std::uint32_t i = 0; i < R; ++i) {
            E.read_logits(o, i, lg.data());
            std::copy(lg.begin(), lg.end(), r.logits.begin() + (pos + i) * c.vocab);
            std::copy(hd.begin() + i * c.hidden, hd.begin() + (i + 1) * c.hidden, r.hidden.begin() + (pos + i) * c.hidden);
        }
        std::uint32_t k = static_cast<std::uint32_t>(rng() % (R + 1));
        if (rng() % 4 == 0) k = R;
        if (k == 0 && rng() % 3 != 0) k = 1;
        zero_k += k == 0;
        partial += k > 0 && k < R;
        full += k == R;
        E.commit(k);
        pos += k;
        // the next window re-feeds the rejected rows: record only rows that will not be overwritten later is unnecessary,
        // later windows overwrite the same positions with identical bits when the engine is exact.
    }
    if (mark) std::printf("  chain: %d full, %d partial, %d zero commits\n", full, partial, zero_k);
}

// Token-tree windows (strix/spec/tree_window.hpp) over the teacher-forced stream tok: chain drafts true up to a random wrong
// depth, leaf siblings (some = the true token at the wrong depth). Every row whose path is a prefix of tok must give the
// serial bits (logits + hidden) at its position; the commit takes the true path (a true leaf: K/V move + path replay), so
// every later window also checks the committed state.
static void run_tree(q::CudaEngine& E, const std::vector<std::uint32_t>& tok, const Rec& ser, std::mt19937& rng, bool mark) {
    namespace sp = strix::spec;
    const auto& c = E.config();
    E.reset();
    std::size_t pos = 0;
    int compared = 0, leaf_true = 0, taken = 0, mism = 0;
    std::vector<float> lg(c.vocab), hd(32 * c.hidden);
    while (pos + 1 < tok.size()) {
        const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(1 + rng() % 12, tok.size() - pos - 1));
        const std::uint32_t wrong = 1 + static_cast<std::uint32_t>(rng() % (n + 1));  // > n: every draft true
        sp::Block b;
        for (std::uint32_t j = 1; j <= n; ++j) {
            const std::uint32_t truth = tok[pos + j];
            const std::uint32_t d = j < wrong ? truth : (truth + 1 + static_cast<std::uint32_t>(rng() % 2000)) % 2048;
            std::uint32_t alt = (j == wrong && rng() % 2 == 0) ? truth : (d + 1 + static_cast<std::uint32_t>(rng() % 2000)) % 2048;
            if (alt == d) alt = (d + 1) % 2048;
            const bool sib = n + 1 + b.siblings < 32 && rng() % 2 == 0;
            b.drafts.push_back(d);
            b.alts.push_back(alt);
            b.sib.push_back(sib ? 1 : 0);
            b.siblings += sib ? 1 : 0;
        }
        sp::TreeRows t;
        b.tree_rows(tok[pos], t);
        const auto w = sp::tree_window(t);
        const auto o = E.forward_tree(t.tokens.data(), w, q::LogitRows::all);
        E.read_hidden(o.hidden_post, w.rows, hd.data());
        std::vector<std::uint8_t> on(w.rows, 0);
        std::vector<std::uint32_t> greedy(w.rows, 0xffffffffu);
        on[0] = 1;
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            if (r > 0) on[r] = on[static_cast<std::size_t>(t.parent[r])] && t.tokens[r] == tok[pos + w.pos[r]];
            if (!on[r]) continue;
            const std::size_t p = pos + w.pos[r];
            greedy[r] = p + 1 < tok.size() ? tok[p + 1] : sp::kNoToken;
            E.read_logits(o, r, lg.data());
            const bool ok = std::memcmp(lg.data(), &ser.logits[p * c.vocab], c.vocab * 4) == 0 &&
                            std::memcmp(&hd[static_cast<std::size_t>(r) * c.hidden], &ser.hidden[p * c.hidden], c.hidden * 4) == 0;
            mism += ok ? 0 : 1;
            ++compared;
            leaf_true += (w.leaf >> r & 1u) ? 1 : 0;
        }
        const auto acc = sp::accept_tree(t, greedy);
        taken += acc.sibling ? 1 : 0;
        const auto pc = sp::path_commit(w, acc.path);
        E.commit_path(pc);
        pos += pc.accepted;
    }
    CHECK(mism == 0, "tree rows differ from serial: %d of %d", mism, compared);
    CHECK(taken > 0 && leaf_true >= taken, "tree coverage: %d leaves taken", taken);
    if (mark) std::printf("  tree: %d on-path rows == serial (%d true leaves, %d taken)\n", compared, leaf_true, taken);
}

static bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// --kv8fed (bounded ticket, no model): decode_attn8 (FAST class d8) with the device-fed verify of the spec pre-launch. Both
// window entries run the same input prologue, so after a big prefill (which advances the committed prefix without the e4m3
// decode shadow) the first verify fed (forward_rows_fed: ids from MTP feed slots and host values) == unfed (forward_rows):
// top ids and logits of every row bitwise, then a committed partial window and a second verify; graphs on and off, again
// after reset(), and fed as the very first window of a fresh engine (shadow allocated on first use).
struct Verify { std::vector<float> logits; std::vector<std::uint32_t> top; };
static Verify read_window(q::CudaEngine& E, const q::RowsOut& o, std::uint32_t rows) {
    const auto& c = E.config();
    Verify v{std::vector<float>(static_cast<std::size_t>(rows) * c.vocab), std::vector<std::uint32_t>(rows)};
    for (std::uint32_t r = 0; r < rows; ++r) E.read_logits(o, r, v.logits.data() + static_cast<std::size_t>(r) * c.vocab);
    E.read_top(o, rows, v.top.data());
    return v;
}
static int kv8reset() {
    q::EngineOptions opt;
    opt.max_positions = 512;
    opt.prefill_chunk = 128;
    opt.prefill_arith = q::PrefillArith::flash;
    opt.prefill_attn8 = true;
    opt.quiet = true;
    auto cfg = small_cfg();
    cfg.gdn_value_heads = 16;
    std::mt19937 rng(3921);
    std::vector<std::uint32_t> ids(384);
    for (auto& id : ids) id = rng() % cfg.vocab;
    for (const bool decode8 : {false, true}) {
        opt.decode_attn8 = decode8;
        auto reused = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);
        CHECK(reused->prefill_is_big(), "kv8reset: requires large prefill");
        for (const bool graphs : {false, true}) {
            auto fresh = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);
            reused->reset();
            reused->prefill(ids.data(), 128, q::LogitRows::none);
            auto append = [&](q::CudaEngine& e) {
                e.set_graphs(graphs);
                e.reset();
                e.forward_rows(ids.data() + 128, 16, q::LogitRows::none);
                e.commit(8);
                e.forward_rows(ids.data() + 144, 8, q::LogitRows::none);
                e.commit(0);
                const auto o = e.prefill(ids.data() + 152, 131, q::LogitRows::last);
                auto result = read_window(e, o, 1);
                const auto next = read_window(e, e.forward_rows(ids.data() + 283, 8, q::LogitRows::all), 8);
                result.logits.insert(result.logits.end(), next.logits.begin(), next.logits.end());
                result.top.insert(result.top.end(), next.top.begin(), next.top.end());
                return result;
            };
            const auto ref = append(*fresh);
            const auto got = append(*reused);
            CHECK(std::all_of(ref.logits.begin(), ref.logits.end(), [](float x) { return std::isfinite(x); }) &&
                      same(got.logits, ref.logits) && got.top == ref.top,
                  "kv8reset: stale prefix after reset (graphs=%d, decode8=%d)", graphs, decode8);
        }
    }
    std::printf(g_fail ? "kv8reset: FAILED (%d)\n" : "kv8reset: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

static int kv8fed() {
    if (!strix::cuda_core::dense_big_fast8_supported()) {
        std::printf("kv8fed: SKIP (this build has no FAST8 e4m3 tensor-core kernels)\n");
        return 0;
    }
    constexpr std::uint32_t kHost = 0xFFFFFFFFU;  // strix::spec::DraftFeed::kHost
    q::EngineOptions opt;
    opt.max_positions = 512;
    opt.quiet = true;
    opt.multi_gemv = true;
    opt.prefill_chunk = 128;
    opt.decode_attn8 = true;
    q::Config cfg = small_cfg();
    cfg.gdn_value_heads = 16;  // large-M prefill admission (as the prefill section of the full test)
    auto A = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);  // unfed reference
    auto B = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);  // fed (verify pre-launch entry)
    CHECK(A->prefill_is_big() && B->has_mtp(), "kv8fed: needs the large-M prefill and MTP tensors");
    if (g_fail) return 1;
    std::mt19937 rng(1119);
    std::uint32_t* dev_ids = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&dev_ids), 8 * 4);
    // One verify window of 5 rows: row 0 host, rows 1 and 3 from feed slots 2 and 9, rows 2 and 4 host values.
    auto verify_pair = [&](const std::vector<std::uint32_t>& w, const char* what) {
        const auto oa = A->forward_rows(w.data(), 5, q::LogitRows::all);
        const Verify va = read_window(*A, oa, 5);
        cudaMemcpy(dev_ids, w.data(), 5 * 4, cudaMemcpyHostToDevice);
        B->mtp_feed_put(2, dev_ids + 1);
        B->mtp_feed_put(9, dev_ids + 3);
        const std::uint32_t slot[4] = {2, kHost, 9, kHost}, vals[4] = {0, w[2], 0, w[4]};
        const auto ob = B->forward_rows_fed(w.data(), 1, slot, vals, 4, q::LogitRows::all);
        const Verify vb = read_window(*B, ob, 5);
        const bool ok = va.top == vb.top && std::memcmp(va.logits.data(), vb.logits.data(), va.logits.size() * 4) == 0;
        bool finite = true;
        for (float f : va.logits) finite = finite && std::isfinite(f);
        CHECK(ok && finite, "kv8fed %s: fed verify != unfed verify (top/logits bitwise) or not finite", what);
        std::printf("  kv8fed %s: top %u %u %u %u %u %s\n", what, va.top[0], va.top[1], va.top[2], va.top[3], va.top[4],
                    ok ? "fed == unfed bitwise" : "MISMATCH");
    };
    auto window = [&](std::uint32_t first) {
        std::vector<std::uint32_t> w(5);
        w[0] = first;
        for (std::uint32_t i = 1; i < 5; ++i) w[i] = static_cast<std::uint32_t>(rng() % cfg.vocab);
        return w;
    };
    const std::size_t n = 387;  // three 128-row chunks and a 3-row tail
    for (int graphs = 1; graphs >= 0; --graphs) {
        for (int round = 0; round < 2; ++round) {  // round 1: a second sequence after reset()
            std::vector<std::uint32_t> prompt(n);
            for (auto& t : prompt) t = static_cast<std::uint32_t>(rng() % cfg.vocab);
            std::uint32_t anchor[2] = {};
            q::CudaEngine* E2[2] = {A.get(), B.get()};
            for (int e = 0; e < 2; ++e) {
                E2[e]->set_graphs(graphs != 0);
                E2[e]->reset();
                const auto o = E2[e]->prefill(prompt.data(), static_cast<std::uint32_t>(n), q::LogitRows::last);
                E2[e]->read_top(o, 1, &anchor[e]);
            }
            CHECK(anchor[0] == anchor[1], "kv8fed: big prefill anchors differ");
            char what[64];
            std::snprintf(what, sizeof what, "graphs %d seq %d first verify", graphs, round);
            const auto w1 = window(anchor[0]);
            verify_pair(w1, what);
            A->commit(3);
            B->commit(3);
            std::snprintf(what, sizeof what, "graphs %d seq %d after commit 3", graphs, round);
            verify_pair(window(w1[3]), what);
        }
    }
    {  // fed as the first window of a fresh engine (no prefill, no earlier unfed window)
        auto C = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);
        A->reset();
        B.swap(C);  // verify_pair's fed side is now the fresh engine
        A->set_graphs(true);
        B->set_graphs(true);
        verify_pair(window(static_cast<std::uint32_t>(rng() % cfg.vocab)), "fresh engine first window");
    }
    cudaFree(dev_ids);
    std::printf(g_fail ? "kv8fed: FAILED (%d)\n" : "kv8fed: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

static int kv8tree() {
    const auto cfg = small_cfg();
    q::EngineOptions opt;
    opt.max_positions = 1024;
    opt.quiet = true;
    opt.decode_attn8 = true;
    auto engine = q::CudaEngine::synthetic(cfg, q::PackFormat::bf16, opt, 7);
    CHECK(engine->supports_tree_kv(), "FP8 reader lacks indexed tree KV");
    std::mt19937 rng(99);
    std::vector<std::uint32_t> tokens(600);
    for (auto& token : tokens) token = static_cast<std::uint32_t>(rng() % cfg.vocab);
    Rec serial;
    run_serial(*engine, tokens, serial);
    for (const bool graphs : {false, true}) {
        engine->set_graphs(graphs);
        run_tree(*engine, tokens, serial, rng, true);
    }
    std::printf(g_fail ? "kv8tree: FAILED (%d)\n" : "kv8tree: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--kv8reset") == 0) return kv8reset();
    if (argc > 1 && std::strcmp(argv[1], "--kv8tree") == 0) return kv8tree();
    if (argc > 1 && std::strcmp(argv[1], "--kv8fed") == 0) return kv8fed();
    // variants: 0 bf16, 1 q8_0, 2 nvfp4 onfly (all 2-D incl. lm_head, ssm beta/alpha, multi launches), 3 nvfp4 onfly lm_head bf16
    for (int var = 0; var < 4; ++var) {
        const auto pack = var == 1 ? q::PackFormat::q8_0 : q::PackFormat::bf16;
        std::printf("variant %d: %s%s\n", var, var == 0 ? "bf16" : var == 1 ? "q8_0" : "nvfp4 onfly", var == 3 ? " lm_head bf16" : "");
        q::EngineOptions opt;
        opt.max_positions = 512;
        opt.quiet = true;
        q::Config cfg = small_cfg();
        if (var >= 2) {
            opt.turbo_weights = q::TurboWeights::onfly;
            opt.turbo_lm_head = var == 2;
            cfg.gdn_value_heads = 16;  // ssm beta/alpha out = 16: NVFP4-eligible, exercises the 4-job multi launch
        }
        auto E = q::CudaEngine::synthetic(cfg, pack, opt, 7);
        const std::uint32_t invalid_id = cfg.vocab;
        bool rejected = false;
        try { (void)E->forward_rows(&invalid_id, 1); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected, "engine rejects token outside vocabulary");
        if (var >= 2) CHECK(E->nvfp4_tensors() > 40, "nvfp4 tensors converted");
        std::mt19937 rng(99);
        std::vector<std::uint32_t> tok(160);
        for (auto& t : tok) t = rng() % 2048;
        Rec ser, ch, chg;
        run_serial(*E, tok, ser);
        bool finite = true;
        for (float f : ser.logits) finite = finite && std::isfinite(f);
        CHECK(finite, "serial logits finite");
        run_chain(*E, tok, ch, rng, true);
        CHECK(same(ser.logits, ch.logits), "chain logits differ from serial");
        CHECK(same(ser.hidden, ch.hidden), "chain hidden differs from serial");
        E->set_graphs(false);
        run_chain(*E, tok, chg, rng, false);
        CHECK(same(ser.logits, chg.logits), "graph-off chain logits differ from serial");
        run_tree(*E, tok, ser, rng, false);  // token tree, graphs off
        E->set_graphs(true);
        run_tree(*E, tok, ser, rng, true);  // token tree, graphs on (tree graphs keyed apart from the linear ones)
        run_chain(*E, tok, chg, rng, false);  // linear windows after tree windows: unchanged
        CHECK(same(ser.logits, chg.logits), "chain after tree differs from serial");
        {  // Every pack, including mixed eligible/ineligible BF16 and Q8 projections.
            opt.multi_gemv = false;
            opt.use_graphs = false;
            std::size_t free_before = 0, total_memory = 0;
            cudaMemGetInfo(&free_before, &total_memory);
            auto E2 = q::CudaEngine::synthetic(cfg, pack, opt, 7);
            Rec s2;
            run_serial(*E2, tok, s2);
            CHECK(same(ser.logits, s2.logits), "multi-launch off differs");
            CHECK(E2->launches_last_forward() == 0, "factory graphs-off option ignored");
            E2->configure_slots(2);
            E2.reset();
            std::size_t free_after = 0;
            cudaMemGetInfo(&free_after, &total_memory);
            CHECK(free_after + (1U << 20) >= free_before, "engine resources leaked on destruction");
        }
        // 4. multi-session slots: every row bitwise equal to the session run alone (legacy single-session serial decode as reference);
        //    sessions at different lengths, 1-row lanes mixed with 3-row windows, auto-commit and partial accept, rotating order.
        {
            const auto& c = E->config();
            const std::uint32_t NS = 4, N = 44;
            E->configure_slots(NS);
            const q::SlotRows invalid_group{0, 1};
            rejected = false;
            try { (void)E->forward_slots(&invalid_group, 1, &invalid_id); } catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected, "slot rejects token outside vocabulary");
            std::vector<std::vector<std::uint32_t>> T(NS, std::vector<std::uint32_t>(N));
            std::vector<Rec> ref(NS);
            for (auto& v : T) for (auto& t : v) t = rng() % 2048;
            for (std::uint32_t i = 0; i < NS; ++i) run_serial(*E, T[i], ref[i]);
            const std::uint32_t pre[NS] = {0, 5, 13, 22};
            for (std::uint32_t i = 0; i < NS; ++i) {
                E->reset_slot(i);
                for (std::uint32_t done = 0; done < pre[i];) {
                    const std::uint32_t n = std::min<std::uint32_t>(7, pre[i] - done);
                    const q::SlotRows g{i, n};
                    E->forward_slots(&g, 1, &T[i][done], q::LogitRows::none);
                    done += n;
                }
                CHECK(E->slot_committed(i) == pre[i], "slot prefill length");
            }
            std::vector<float> lg(c.vocab), hd(c.hidden);
            const q::SlotRows mixed[]{{0, 3}, {1, 3}, {2, 2}};
            const std::uint32_t mixed_ids[]{T[0][0], T[0][1], T[0][2], T[1][5], T[1][6], T[1][7],
                                           T[2][13], T[2][14]};
            const auto mixed_out = E->forward_slots(mixed, 3, mixed_ids, q::LogitRows::all, false, 1, 3);
            CHECK(E->slot_committed(0) == 3 && E->slot_committed(1) == 5 && E->slot_committed(2) == 13,
                  "prompt rows commit eagerly; the decode windows remain staged");
            E->read_hidden(mixed_out.hidden_post + 2U * c.hidden, 1, hd.data());
            CHECK(std::memcmp(hd.data(), &ref[0].hidden[2U * c.hidden], c.hidden * sizeof(float)) == 0,
                  "prompt hidden_post stays intact when score_row0 skips prompt lm_head");
            E->read_logits(mixed_out, 5, lg.data());
            CHECK(std::memcmp(lg.data(), &ref[1].logits[7U * c.vocab], c.vocab * sizeof(float)) == 0,
                  "mixed prompt/decode logits equal the solo reference");
            std::uint32_t mixed_top[5]{};
            E->read_top(mixed_out, 5, mixed_top, 3);
            const auto argmax_ref = [&](std::uint32_t sl, std::size_t pos) {
                const float* row = &ref[sl].logits[pos * c.vocab];
                std::uint32_t best = 0;
                for (std::uint32_t v = 1; v < c.vocab; ++v) if (row[v] > row[best]) best = v;
                return best;
            };
            CHECK(mixed_top[0] == argmax_ref(1, 5) && mixed_top[1] == argmax_ref(1, 6) &&
                  mixed_top[2] == argmax_ref(1, 7) && mixed_top[3] == argmax_ref(2, 13) &&
                  mixed_top[4] == argmax_ref(2, 14),
                  "read_top with score_row0 matches solo reference argmax");
            const std::uint32_t mixed_keep[]{1, 0};
            E->commit_slots(mixed_keep);
            CHECK(E->slot_committed(0) == 3 && E->slot_committed(1) == 6 && E->slot_committed(2) == 13,
                  "mixed commit preserves prompt, accepts a decode prefix and discards the other window");
            // Same total rows (8) and group count (3) with a different score_row0 (2 vs 3): graph key must distinguish them.
            const q::SlotRows mixed2[]{{0, 2}, {1, 3}, {2, 3}};
            const std::uint32_t mixed2_ids[]{T[0][3], T[0][4], T[1][6], T[1][7], T[1][8],
                                            T[2][13], T[2][14], T[2][15]};
            const auto mixed2_out = E->forward_slots(mixed2, 3, mixed2_ids, q::LogitRows::all, false, 1, 2);
            E->read_logits(mixed2_out, 2, lg.data());
            CHECK(std::memcmp(lg.data(), &ref[1].logits[6U * c.vocab], c.vocab * sizeof(float)) == 0,
                  "different score_row0 under same rows/groups computes row 2 logits");
            std::uint32_t mixed2_top[6]{};
            E->read_top(mixed2_out, 6, mixed2_top, 2);
            CHECK(mixed2_top[0] == argmax_ref(1, 6) && mixed2_top[5] == argmax_ref(2, 15),
                  "different score_row0 under same rows/groups matches solo argmax");
            const std::uint32_t mixed2_keep[]{0, 2};
            E->commit_slots(mixed2_keep);
            CHECK(E->slot_committed(0) == 5 && E->slot_committed(1) == 6 && E->slot_committed(2) == 15,
                  "second mixed commit updates lengths accurately");
            // Eager prompt commit followed by keep-all and keep-zero staged commits (C02 async eager commit).
            const q::SlotRows mixed3[]{{0, 2}, {1, 2}};
            const std::uint32_t mixed3_ids[]{T[0][5], T[0][6], T[1][6], T[1][7]};
            const auto mixed3_out = E->forward_slots(mixed3, 2, mixed3_ids, q::LogitRows::all, false, 1, 2);
            std::uint32_t mixed3_top[2]{};
            E->read_top(mixed3_out, 2, mixed3_top, 2);
            CHECK(mixed3_top[0] == argmax_ref(1, 6) && mixed3_top[1] == argmax_ref(1, 7),
                  "async eager commit + read_top matches solo reference argmax");
            const std::uint32_t mixed3_keep[]{2};
            E->commit_slots(mixed3_keep);
            CHECK(E->slot_committed(0) == 7 && E->slot_committed(1) == 8,
                  "full staged commit after async eager commit updates lengths accurately");
            const q::SlotRows mixed4[]{{0, 1}, {1, 2}};
            const std::uint32_t mixed4_ids[]{T[0][7], T[1][8], T[1][9]};
            const auto mixed4_out = E->forward_slots(mixed4, 2, mixed4_ids, q::LogitRows::all, false, 1, 1);
            std::uint32_t mixed4_top[2]{};
            E->read_top(mixed4_out, 2, mixed4_top, 1);
            CHECK(mixed4_top[0] == argmax_ref(1, 8) && mixed4_top[1] == argmax_ref(1, 9),
                  "keep-zero round after async eager commit matches solo reference argmax");
            const std::uint32_t mixed4_keep[]{0};
            E->commit_slots(mixed4_keep);
            CHECK(E->slot_committed(0) == 8 && E->slot_committed(1) == 8,
                  "keep-zero staged commit preserves eager prompt and discards staged decode");
            bool bad_score_row0 = false;
            try { (void)E->forward_slots(mixed2, 3, mixed2_ids, q::LogitRows::all, false, 1, 9); }
            catch (const std::invalid_argument&) { bad_score_row0 = true; }
            CHECK(bad_score_row0, "score_row0 past batch rows is rejected");
            bool all_same = true;
            std::uint32_t rows_checked = 0;
            for (std::uint32_t step = 0; step < 400; ++step) {
                std::vector<q::SlotRows> g;
                std::vector<std::uint32_t> tk;
                const bool windowed = step % 3 == 0;
                for (std::uint32_t k = 0; k < NS; ++k) {
                    const std::uint32_t sl = (k + step) % NS;
                    const std::uint32_t len = E->slot_committed(sl);
                    if (len >= N) continue;
                    if (step % 5 == 4 && k == 1) continue;  // a slot skipping steps
                    const std::uint32_t r = windowed && sl % 2 == 1 ? std::min<std::uint32_t>(3, N - len) : 1;
                    g.push_back({sl, r});
                    for (std::uint32_t j = 0; j < r; ++j) tk.push_back(T[sl][len + j]);
                }
                if (g.empty()) continue;
                const auto o = E->forward_slots(g.data(), static_cast<std::uint32_t>(g.size()), tk.data(), q::LogitRows::all, !windowed);
                std::uint32_t row = 0;
                std::vector<std::uint32_t> acc;
                for (std::size_t gi = 0; gi < g.size(); ++gi) {
                    const std::uint32_t len = E->slot_committed(g[gi].slot) - (windowed ? 0 : g[gi].rows);
                    for (std::uint32_t j = 0; j < g[gi].rows; ++j, ++row) {
                        E->read_logits(o, row, lg.data());
                        E->read_hidden(o.hidden_post + static_cast<std::size_t>(row) * c.hidden, 1, hd.data());
                        const std::size_t pos = len + j;
                        all_same = all_same && std::memcmp(lg.data(), &ref[g[gi].slot].logits[pos * c.vocab], c.vocab * 4) == 0 &&
                                   std::memcmp(hd.data(), &ref[g[gi].slot].hidden[pos * c.hidden], c.hidden * 4) == 0;
                        ++rows_checked;
                    }
                    acc.push_back(g[gi].rows == 1 ? 1 : (step / 3) % (g[gi].rows + 1));
                }
                if (windowed) E->commit_slots(acc.data());
            }
            CHECK(all_same, "slot batch rows differ from the single-session reference");
            CHECK(rows_checked > 120, "slot test rows checked (%u)", rows_checked);
            for (std::uint32_t i = 0; i < NS; ++i) CHECK(E->slot_committed(i) == N, "slot %u reached its length", i);
            // copy_slot: a copy continues bitwise like the original
            E->copy_slot(3, 1);
            CHECK(E->slot_committed(3) == N, "copy_slot length");
            const q::SlotRows continuation[] = {{1, 1}, {3, 1}};
            const std::uint32_t next[] = {T[1][0], T[1][0]};
            const auto continued = E->forward_slots(continuation, 2, next, q::LogitRows::all);
            std::vector<float> original(c.vocab), copied(c.vocab);
            E->read_logits(continued, 0, original.data());
            E->read_logits(continued, 1, copied.data());
            CHECK(same(original, copied), "copied slot continuation logits");
        }
        // large-M prefill: exact policy == windowed serial decode (logits of the last prompt token and of 8 continuation tokens,
        // which exercises the committed KV / GDN delta / conv state); flash policy is gated (finite, close, same top-1 mostly).
        for (int pol = 0; pol < 6; ++pol) {
            q::EngineOptions po = opt;
            po.multi_gemv = true;
            po.prefill_chunk = 128;  // three full chunks and an arbitrary three-row tail
            po.prefill_arith = pol < 4 ? q::PrefillArith::exact : pol == 4 ? q::PrefillArith::flash : q::PrefillArith::fast8;
            if (pol == 5 && !strix::cuda_core::dense_big_fast8_supported()) continue;
            using Arithmetic = strix::cuda_core::DenseArith;
            const Arithmetic policies[] = {Arithmetic::mma3, Arithmetic::mma2, Arithmetic::mma1, Arithmetic::fp32};
            po.dense_arithmetic = pol < 4 ? policies[pol] : opt.dense_arithmetic;
            const auto saved_default = strix::cuda_core::dense_arith();
            strix::cuda_core::set_dense_arith(po.dense_arithmetic == Arithmetic::mma3 ? Arithmetic::fp32 : Arithmetic::mma3);
            q::Config pcfg = cfg;
            pcfg.gdn_value_heads = 16;  // beta/alpha out = 16: serves the large-M path (out % 16 == 0)
            auto P = q::CudaEngine::synthetic(pcfg, pack, po, 7);
            CHECK(P->prefill_is_big() == (po.dense_arithmetic != Arithmetic::fp32), "variant %d: large-M admission follows engine arithmetic", var);
            const std::size_t n = 387, extra = 8;
            std::vector<std::uint32_t> t2(n);
            for (auto& id : t2) id = rng() % 2048;
            for (std::size_t i = 0; i < extra; ++i) t2.push_back(rng() % 2048);
            auto Ref = q::CudaEngine::synthetic(pcfg, pack, po, 7);
            Rec sr;
            run_serial(*Ref, t2, sr);
            P->reset();
            const auto o = P->prefill(t2.data(), static_cast<std::uint32_t>(n), q::LogitRows::last);
            const auto& c2 = P->config();
            std::vector<float> lp(c2.vocab);
            P->read_logits(o, 0, lp.data());
            std::vector<float> lref(sr.logits.begin() + (n - 1) * c2.vocab, sr.logits.begin() + n * c2.vocab);
            std::vector<float> cont(extra * c2.vocab), cref(sr.logits.begin() + n * c2.vocab, sr.logits.end());
            for (std::size_t i = 0; i < extra; ++i) {
                const auto oo = P->forward_rows(&t2[n + i], 1, q::LogitRows::all);
                P->read_logits(oo, 0, &cont[i * c2.vocab]);
                P->commit(1);
            }
            CHECK(P->committed() == n + extra, "committed length");
            strix::cuda_core::set_dense_arith(saved_default);
            if (pol < 4) {
                CHECK(same(lp, lref), "variant %d: prefill(exact) last-token logits differ from serial", var);
                CHECK(same(cont, cref), "variant %d: prefill(exact) continuation logits differ from serial", var);
            } else {
                double mx = 0, ref = 0;
                std::size_t top_ok = 0;
                bool fin = true;
                auto arg = [&](const std::vector<float>& v, std::size_t off) { return std::max_element(v.begin() + off, v.begin() + off + c2.vocab) - (v.begin() + off); };
                for (std::size_t i = 0; i < cont.size(); ++i) {
                    fin = fin && std::isfinite(cont[i]);
                    mx = std::max(mx, static_cast<double>(std::fabs(cont[i] - cref[i])));
                    ref = std::max(ref, static_cast<double>(std::fabs(cref[i])));
                }
                for (std::size_t i = 0; i < extra; ++i) top_ok += arg(cont, i * c2.vocab) == arg(cref, i * c2.vocab);
                std::printf("  %s prefill vs serial: max|dlogit| %.4g (max|logit| %.4g), top-1 agree %zu/%zu\n", pol == 4 ? "flash" : "fast8", mx, ref, top_ok, extra);
                // fast8 = e4m3 x e4m3 on nvfp4 weights: ~3.2 % uniform relative RMS per GEMM (dense_big_test: per-row/per-output spread 2.5-4.2 %, i.e.
                // precision, not a defect); on the flat tiny synthetic logits that reads as ~0.14 * max|logit|. The real gate is the
                // KL / top-1 kit at 8K (P-RESULT). Here: finite, within 0.25 * max|logit|, and most top-1 agree.
                const double tol = (pol == 5 && var >= 2) ? 0.25 : 0.1;
                CHECK(fin && mx < tol * ref + 1e-3, "variant %d: flash/fast8 prefill finite and close", var);
                if (pol == 5 && var >= 2) CHECK(top_ok * 4 >= extra * 3 - 1, "variant %d: fast8 top-1 mostly agrees", var);
            }
        }
        // The decode CLI's builtin EXACT large route (admit_prefill + prefill) against the windows of 16 rows + commit it
        // replaced, over the shapes the route is resolved on: prompts shorter than a window, both sides of the 16-row window
        // and of the chunk (128 here, 2048 on the CLI), several chunks with a short tail; 1 and 2 slots; then a declined
        // admission (headroom past the device) runs prefill()'s windows bit for bit and leaves no slot behind.
        {
            q::EngineOptions po = opt;
            po.multi_gemv = true;
            po.prefill_chunk = 128;
            po.prefill_arith = q::PrefillArith::exact;
            po.dense_arithmetic = strix::cuda_core::DenseArith::mma3;
            q::Config pcfg = cfg;
            pcfg.gdn_value_heads = 16;
            const std::uint32_t extra = 4;
            for (const std::uint32_t n : {13U, 16U, 17U, 127U, 129U, 259U}) {
                std::vector<std::uint32_t> t2(n + extra);
                for (auto& id : t2) id = rng() % 2048;
                auto Ref = q::CudaEngine::synthetic(pcfg, pack, po, 7);  // the old CLI: windows of 16 rows + commit, then 1-row decode
                const auto& c2 = Ref->config();
                std::vector<float> want((extra + 1) * c2.vocab), got((extra + 1) * c2.vocab);
                for (std::uint32_t p = 0; p < n; p += 16) {
                    const std::uint32_t r = std::min<std::uint32_t>(16, n - p);
                    const auto wo = Ref->forward_rows(&t2[p], r, p + r == n ? q::LogitRows::last : q::LogitRows::none);
                    if (p + r == n) Ref->read_logits(wo, 0, want.data());
                    Ref->commit(r);
                }
                for (std::uint32_t i = 0; i < extra; ++i) {
                    const auto wo = Ref->forward_rows(&t2[n + i], 1, q::LogitRows::all);
                    Ref->read_logits(wo, 0, &want[(i + 1) * c2.vocab]);
                    Ref->commit(1);
                }
                for (std::uint32_t arm = 1; arm <= 3; ++arm) {  // 3 = 2 slots then a declined admission
                    q::EngineOptions so = po;
                    so.prefill_slots = std::min<std::uint32_t>(arm, 2);
                    auto P = q::CudaEngine::synthetic(pcfg, pack, so, 7);
                    const auto adm = P->admit_prefill(n, arm == 3 ? UINT64_MAX : 0);
                    const std::uint32_t chunks = (n + 127) / 128;
                    if (arm == 3)
                        CHECK(!adm.admitted && adm.slots == 0 && adm.workspace_bytes == 0 && !adm.reason.empty(), "n %u: a budget past the device declines", n);
                    else
                        CHECK(adm.admitted && adm.slots == std::min(so.prefill_slots, chunks) && adm.slots_wanted == adm.slots,
                              "n %u slots %u: admitted with min(slots, chunks)", n, arm);
                    const auto wo = P->prefill(t2.data(), n, q::LogitRows::last);
                    P->read_logits(wo, 0, got.data());
                    for (std::uint32_t i = 0; i < extra; ++i) {
                        const auto co = P->forward_rows(&t2[n + i], 1, q::LogitRows::all);
                        P->read_logits(co, 0, &got[(i + 1) * c2.vocab]);
                        P->commit(1);
                    }
                    CHECK(P->committed() == n + extra, "n %u: committed length", n);
                    CHECK(same(got, want), "variant %d n %u slots %u%s: last prompt + %u continuation logits differ from the CLI windows of 16", var,
                          n, so.prefill_slots, arm == 3 ? " (declined)" : "", extra);
                    if (arm == 3) {
                        const auto again = P->admit_prefill(n, 0);
                        CHECK(again.admitted, "n %u: a later admission within the budget succeeds", n);
                    }
                }
            }
        }
        // MTP: one call with rows == the same rows one at a time
        if (E->has_mtp()) {
            const auto& c = E->config();
            E->reset();
            std::vector<std::uint32_t> t8(tok.begin(), tok.begin() + 9);
            const auto o = E->forward_rows(t8.data(), 8, q::LogitRows::none);
            std::vector<float> hid(8 * c.hidden);
            E->read_hidden(o.hidden_post, 8, hid.data());
            float* dh = nullptr;
            cudaMalloc(reinterpret_cast<void**>(&dh), hid.size() * 4);
            cudaMemcpy(dh, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice);
            std::vector<std::uint32_t> nxt(t8.begin() + 1, t8.begin() + 9);
            rejected = false;
            try { (void)E->mtp_forward(&invalid_id, dh, 1, 0); } catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected, "MTP rejects token outside vocabulary");
            const auto m8 = E->mtp_forward(nxt.data(), dh, 8, 0);
            std::vector<float> l8(8 * c.vocab), l1(8 * c.vocab);
            for (int r = 0; r < 8; ++r) E->read_logits(q::RowsOut{m8.logits}, r, &l8[r * c.vocab]);
            for (int r = 0; r < 8; ++r) {
                const auto m1 = E->mtp_forward(&nxt[r], dh + r * c.hidden, 1, r);
                E->read_logits(q::RowsOut{m1.logits}, 0, &l1[r * c.vocab]);
            }
            CHECK(same(l8, l1), "mtp 8 rows != 8 single rows");
            cudaFree(dh);
        }
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
