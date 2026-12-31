// Window entries of the CUDA Qwen main session, extracted from the decode and verify units (prepare.py -> window*.inc)
// against the mock runtime. Invariant: forward and forward_fed run the same input prologue, so with decode_attn8 the e4m3
// shadow mirrors the committed prefix (including after a big prefill or a reset) before any
// window reads it, outside graph capture and before the window's input kernel; run_rows refuses an entry that skipped it.
#include "strix/qwen35/cuda_engine.hpp"
#include "strix/qwen35/layer_capture.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "../../src/core/dense_linear.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cc = strix::cuda_core;
namespace q = strix::qwen35;
namespace core = strix::core;
#define CK(expr) do { if ((expr) != cudaSuccess) throw std::runtime_error("mock CUDA failure"); } while (0)

// Call log: A shadow allocated, Q one layer quantised into the shadow, I / F host / fed input kernel,
// B / E graph capture begin / end, T trunk body, L graph launch.
static std::string calls;
static bool capturing = false;
static int failures = 0;
static void check(bool ok, const char* name) {
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s (calls %s)\n", name, calls.c_str()); }
}

using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
constexpr int cudaStreamCaptureModeThreadLocal = 1;
static char graph_token, exec_token;
int cudaStreamBeginCapture(cudaStream_t, int) { capturing = true; calls += 'B'; return cudaSuccess; }
int cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) { capturing = false; calls += 'E'; *g = &graph_token; return cudaSuccess; }
int cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
int cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t, unsigned long long) { *e = &exec_token; return cudaSuccess; }
int cudaGraphGetNodes(cudaGraph_t, void*, std::size_t* n) { *n = 3; return cudaSuccess; }
int cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { calls += 'L'; return cudaSuccess; }
int cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
// The engine installs its captures through the shared segment instantiation (strix/device/graph_inspection.hpp);
// the mock graph has no node vocabulary to inspect, so it instantiates directly.
namespace strix::device::native {
inline int instantiate_segment_graph(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
    return cudaGraphInstantiate(e, g, flags);
}
}  // namespace strix::device::native
int cudaGetLastError() { return cudaSuccess; }
int cudaMemsetAsync(void*, int, std::size_t, cudaStream_t) { return cudaSuccess; }

struct ShadowWrite { int layer; std::uint32_t from, count; bool operator==(const ShadowWrite&) const = default; };
static std::vector<ShadowWrite> shadow_writes;
namespace strix::cuda_core {
DenseArith dense_arith() { return DenseArith::mma3; }  // EngineOptions default (process policy); not used by the window entries
struct KvShadowE4m3 { int layer = -1; };
struct GdnCommitLayer {};
cudaError_t kv_shadow_e4m3(int, const std::uint16_t*, const std::uint16_t*, const KvShadowE4m3& sh, std::uint32_t from,
                           std::uint32_t count, cudaStream_t) {
    check(!capturing, "shadow catch-up must run outside graph capture");
    calls += 'Q';
    shadow_writes.push_back({sh.layer, from, count});
    return cudaSuccess;
}
struct KvShadowNvfp4 { int layer = -1; };  // decode_nvfp4 (--kv nvfp4): the same catch-up over the NVFP4 shadow
cudaError_t kv_shadow_nvfp4(int, const std::uint16_t*, const std::uint16_t*, const KvShadowNvfp4& sh, std::uint32_t from,
                            std::uint32_t count, cudaStream_t) {
    check(!capturing, "shadow catch-up must run outside graph capture");
    calls += 'Q';
    shadow_writes.push_back({sh.layer, from, count});
    return cudaSuccess;
}
template <class G>
cudaError_t gdn_commit(const G&, const GdnCommitLayer*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t*, cudaStream_t) {
    return cudaSuccess;
}
}  // namespace strix::cuda_core

#include "window_types.inc"
struct Impl {
    using LogitRows = q::LogitRows;
    using PrefillArith = q::PrefillArith;
    using RowsOut = q::RowsOut;
    using CudaEngine = q::CudaEngine;
    static constexpr std::uint32_t RM = 32;
    q::EngineOptions opt;
    q::CaptureBuffers capture;
    const float* captured = nullptr;
    struct Config { std::uint32_t layers = 4, vocab = 64; } c;
    struct Gdn {
        std::uint32_t key_dim = 2, value_dim = 2, value_heads = 1;
        std::uint32_t conv_channels() const { return 2; }
    } gd;
    struct LayerW { bool attn = false; };
    std::vector<LayerW> L{{false}, {true}, {false}, {true}};
    std::vector<float*> conv = std::vector<float*>(4), delta = std::vector<float*>(4);
    std::vector<std::uint16_t*> kc = std::vector<std::uint16_t*>(4), vc = std::vector<std::uint16_t*>(4);
    std::vector<cc::GdnCommitLayer> commit_layers = std::vector<cc::GdnCommitLayer>(2);
    int ad = 0;
    cudaStream_t s = nullptr;
    bool mtp_ok = true;
    std::uint32_t pos_word = 0, ids_words[cc::kMaxRows] = {}, feed_words[CudaEngine::kMtpFeedSlots] = {}, parity_word = 0, top_words[cc::kMaxRows] = {};
    std::uint32_t *d_pos = &pos_word, *d_feed = feed_words, *d_parity = &parity_word, *d_top = top_words;
    std::span<std::uint32_t> d_ids{ids_words};
    float logit_words[4] = {}, x_words[4] = {}, xn_words[4] = {};
    float *logits = logit_words, *x = x_words, *xn = xn_words;
    std::uint32_t tree_words[si::kTreeWords] = {};
    std::span<std::uint32_t> d_tree{tree_words};
    bool tree_mode = false, last_tree = false;
    std::uint32_t committed = 0, last_rows = 0, e4m3_valid_end = 0, q4_valid_end = 0, top_valid = 0;
    bool graphs_on = true;
    // serve::ForwardGraphs<std::uint32_t, 32> as the window uses it: capture once per key (B..E), then launch (L).
    struct RowGraphs : std::unordered_map<std::uint32_t, std::uint64_t> {
        template <class Enqueue> bool try_launch(std::uint32_t key, cudaStream_t stream, Enqueue&& enqueue) {
            if (find(key) == end()) {
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                enqueue();
                cudaGraph_t graph = nullptr;
                cudaStreamEndCapture(stream, &graph);
                std::size_t count = 0;
                cudaGraphGetNodes(graph, nullptr, &count);
                emplace(key, count);
            }
            cudaGraphLaunch(&exec_token, stream);
            return true;
        }
        template <class Match> std::uint64_t nodes(Match&& match) const {
            for (const auto& [key, count] : *this)
                if (match(key)) return count;
            return 0U;
        }
    } graphs;
    std::uint64_t last_nodes = 0;
    struct Pf { std::vector<cc::KvShadowE4m3> sh; std::uint32_t sh_from = 0, start = 0; } pf;
    std::vector<cc::KvShadowNvfp4> q4;
    void q4_init() {  // engine.cu allocates the NVFP4 shadow per attention layer on first use; tagged like pf.sh
        if (!q4.empty()) return;
        calls += 'A';
        for (std::uint32_t l = 0; l < c.layers; ++l) q4.push_back({L[l].attn ? static_cast<int>(l) : -1});
    }
    bool trunk_saw_stale = false;
    void pf_shadow_init() {  // engine.cu allocates one shadow per attention layer on first use; the mock tags each layer
        if (!pf.sh.empty()) return;
        calls += 'A';
        for (std::uint32_t l = 0; l < c.layers; ++l) pf.sh.push_back({L[l].attn ? static_cast<int>(l) : -1});
    }
    template <bool Capture>
    void trunk(std::uint32_t, LogitRows) {  // the window's attention reads &pf.sh[l] and shadow positions < committed + row
        check(Capture == (capture.window != nullptr), "trunk specialization matches layer capture");
        calls += 'T';
        if (shadow_on() && ((q4_on() ? q4.size() : pf.sh.size()) != c.layers || decode_valid_end() != committed)) trunk_saw_stale = true;
    }
#include "window.inc"
};

template <class F> static bool rejects(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
static std::vector<ShadowWrite> attn_catch_up(std::uint32_t from, std::uint32_t count) { return {{1, from, count}, {3, from, count}}; }
static void clear() { calls.clear(); shadow_writes.clear(); }

static void check_linear_descriptor() {
    std::array<std::uint32_t, si::kRows> ids{};
    for (std::uint32_t i = 0; i < ids.size(); ++i) ids[i] = i + 17U;
    // A linear verify window is one 32-bit valid mask wide (exec::kStepMaskRows), below the descriptor capacity.
    for (std::uint32_t rows = 1; rows <= exec::kStepMaskRows; ++rows) {
        const std::uint32_t pos = UINT32_MAX - rows + 1U;
        for (const auto* tokens : {static_cast<const std::uint32_t*>(ids.data()), static_cast<const std::uint32_t*>(nullptr)}) {
            exec::StepBlock expected{};
            expected.h.rows = std::bit_ceil(rows);
            expected.h.valid_mask = 0xffffffffU >> (exec::kStepMaskRows - rows);
            for (std::uint32_t i = 0; i < rows; ++i)
                expected.row[i] = {tokens ? tokens[i] : 0U, pos + i, 0U, i ? i - 1U : exec::kStepNoParent,
                                   expected.h.valid_mask >> (rows - i - 1U), exec::step_valid, 0U, 0U};
            const auto actual = linear_inputs(tokens, rows, pos);
            check(std::memcmp(&actual, &expected, sizeof(actual)) == 0, "linear descriptor matches every previous byte");
        }
    }
}

static void run() {
    check_linear_descriptor();
    const std::uint32_t ids[4] = {11, 12, 13, 14};
    const std::uint32_t host_slot[3] = {kFeedHostRow, kFeedHostRow, kFeedHostRow};
    {
        Impl e;
        e.opt.max_positions = 512;
        float window[4] = {};
        e.capture.window = window;
        e.forward(ids, 4, q::LogitRows::all, nullptr);
        check(e.captured == window, "forward publishes the layer capture buffer");
        e.commit_rows(0);
        e.captured = nullptr;
        clear();
        e.forward(ids, 4, q::LogitRows::all, nullptr);
        check(calls == "IL" && e.captured == window, "graph replay republishes the layer capture buffer");
    }
    for (int reader = 0; reader != 4; ++reader) {
        Impl e;
        e.opt.max_positions = 512;
        e.opt.prefill_arith = q::PrefillArith::flash;
        e.opt.prefill_attn8 = true;
        e.opt.decode_attn8 = reader == 1;
        e.opt.decode_nvfp4 = reader == 2;
        e.opt.decode_int4 = reader == 3;
        e.prefill_big(128);
        e.reset();
        e.forward(ids, 4, q::LogitRows::none, nullptr);
        e.commit_rows(3);
        e.prefill_big(64);
        check(e.pf.sh_from == (reader == 1 ? 3U : 0U), "append after reset uses only this sequence's E4M3 prefix");
        clear();
        e.forward(ids, 4, q::LogitRows::none, nullptr);
        e.commit_rows(0);
        check(shadow_writes == (reader >= 2 ? attn_catch_up(3, 64) : std::vector<ShadowWrite>{}),
              "FP8 prefill updates only the E4M3 reader, with no second conversion");
    }
    {  // forward_fed as the very first window: the shadow is allocated before the trunk takes &pf.sh[l]
        Impl e;
        e.opt.max_positions = 512;
        e.opt.decode_attn8 = true;
        clear();
        e.feed_words[5] = 21;
        const std::uint32_t slot[2] = {kFeedHostRow, 5}, vals[2] = {12, 0};
        e.forward_fed(ids, 1, slot, vals, 2, q::LogitRows::all);
        check(calls == "AFBTEL" && shadow_writes.empty() && !e.trunk_saw_stale, "first fed window allocates the shadow first");
        check(e.ids_words[0] == 11 && e.ids_words[1] == 12 && e.ids_words[2] == 21 && e.pos_word == 0, "fed inputs gathered");
        e.commit_rows(3);
        check(e.committed == 3 && e.decode_valid_end() == 3, "commit keeps the shadow current");
        clear();  // big prefill, then the first (pre-launched) verify: catch-up before the fed input kernel and the graph
        e.prefill_big(100);
        e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        check(calls == "QQFBTEL" && shadow_writes == attn_catch_up(3, 100) && !e.trunk_saw_stale, "fed verify after big prefill catches up");
        e.commit_rows(4);
        check(e.committed == 107 && e.decode_valid_end() == 107, "commit after the caught-up fed verify");
        clear();  // reset: a new sequence re-quantises from position 0, no second allocation
        e.reset();
        check(e.committed == 0 && e.decode_valid_end() == 0, "reset rewinds the shadow mirror");
        e.prefill_big(40);
        e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        check(calls == "QQFL" && shadow_writes == attn_catch_up(0, 40) && !e.trunk_saw_stale, "fed verify after reset + big prefill");
        e.commit_rows(0);
        clear();  // graphs off: same prologue, the trunk runs eagerly after it
        e.graphs_on = false;
        e.prefill_big(10);
        e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        check(calls == "QQFT" && shadow_writes == attn_catch_up(40, 10) && !e.trunk_saw_stale, "graphs off: catch-up before the trunk");
        e.commit_rows(4);
        clear();  // an entry that skips the prologue is refused before any trunk work
        e.prefill_big(5);
        check(rejects([&] { (void)e.run_rows(1, q::LogitRows::all); }) && calls.empty(), "run_rows refuses a stale shadow");
        clear();  // bounds stay ahead of the catch-up: an over-capacity fed window launches nothing
        e.committed = 510;
        check(rejects([&] { (void)e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all); }) && calls.empty(),
              "capacity checked before any launch");
    }
    {  // fed and unfed verify after the same big prefill: same catch-up, same window inputs, same graph key
        Impl a, b;
        for (Impl* e : {&a, &b}) {
            e->opt.max_positions = 512;
            e->opt.decode_attn8 = true;
            e->prefill_big(64);
        }
        clear();
        a.forward(ids, 4, q::LogitRows::all, nullptr);
        const std::string calls_a = calls;
        const auto writes_a = shadow_writes;
        clear();
        b.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        check(calls_a == "AQQIBTEL" && calls == "AQQFBTEL" && writes_a == shadow_writes, "fed and unfed run the same prologue");
        bool same = a.pos_word == b.pos_word;
        for (std::uint32_t i = 0; i < cc::kMaxRows; ++i) same = same && a.ids_words[i] == b.ids_words[i];
        check(same && a.graphs.size() == 1 && b.graphs.count(a.graphs.begin()->first) == 1, "fed and unfed window inputs identical");
    }
    {  // decode_nvfp4 (--kv nvfp4): the same prologue over the NVFP4 shadow; the e4m3 shadow stays unallocated
        Impl e;
        e.opt.max_positions = 512;
        e.opt.decode_nvfp4 = true;
        clear();
        e.prefill_big(100);
        e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        check(calls == "AQQFBTEL" && shadow_writes == attn_catch_up(0, 100) && !e.trunk_saw_stale, "nvfp4 fed verify catches up");
        check(e.q4.size() == 4 && e.pf.sh.empty(), "nvfp4 shadow allocated, e4m3 shadow untouched");
        e.commit_rows(4);
        check(e.committed == 104 && e.decode_valid_end() == 104, "commit keeps the nvfp4 shadow current");
    }
    {  // decode_attn8 off (default): no shadow, no catch-up, no guard
        Impl e;
        e.opt.max_positions = 512;
        clear();
        e.prefill_big(50);
        e.forward_fed(ids, 1, host_slot, ids + 1, 3, q::LogitRows::all);
        e.commit_rows(4);
        e.forward(ids, 4, q::LogitRows::last, nullptr);
        check(calls == "FBTELIBTEL" && shadow_writes.empty() && e.pf.sh.empty() && e.decode_valid_end() == 0, "default path untouched");
    }
    {  // token-tree window: same prologue, the tree input kernel instead of the linear one, its own graph key
        strix::spec::TreeWindow tw;
        tw.rows = 4;
        tw.chain = 3;
        tw.leaf = 1u << 3;
        tw.pos = {0, 1, 2, 2};
        tw.index = {0, 1, 2, 3};
        Impl e;
        e.opt.max_positions = 512;
        e.prefill_big(20);
        clear();
        e.forward(ids, 4, q::LogitRows::all, nullptr);
        e.commit_rows(0);
        e.forward(ids, 4, q::LogitRows::all, &tw);
        check(calls == "IBTELRBTEL" && e.graphs.size() == 2 && e.tree_mode && e.last_tree, "tree window: own input kernel and graph");
        check(e.tree_words[0] == tw.leaf && e.tree_words[1 + 3] == 22 && e.tree_words[si::kTreeSelfOffset + 3] == 23,
              "tree inputs at absolute positions / K/V indices");
        e.opt.decode_attn8 = true;
        clear();
        check(rejects([&] { (void)e.forward(ids, 4, q::LogitRows::all, &tw); }) && calls.empty(),
              "tree window refused under decode_attn8 before any launch");
    }
}

// One-step-ahead greedy feed (forward_top_fed): the device-fed row must give the trunk exactly the inputs of the host-fed
// row forward(&id, 1) with id = the previous window's argmax: same prologue, every scratch word (ids, padding, position)
// equal, the same graph key. The mock trunk writes no argmax, so each step stores the "argmax" in d_top by hand.
static void run_top_fed() {
    const std::uint32_t ids[4] = {11, 12, 13, 14};
    const std::uint32_t chain[5] = {7, 40, 3, 63, 0};
    Impl a, b;  // a: host-fed decode, b: device-fed decode
    for (Impl* e : {&a, &b}) {
        e->opt.max_positions = 512;
        e->prefill_big(30);
        e->forward(ids, 4, q::LogitRows::all, nullptr);  // stale ids in rows 1..3 of the scratch
        e->commit_rows(4);
    }
    check(b.top_valid == 4, "an all-rows window leaves every row's argmax readable");
    for (std::uint32_t step = 0; step < 5; ++step) {
        const std::uint32_t tok = chain[step];
        clear();
        a.forward(&tok, 1, q::LogitRows::last, nullptr);
        const std::string calls_a = calls;
        clear();
        b.top_words[step == 0 ? 3 : 0] = tok;  // the previous window's argmax at the fed row
        b.forward_top_fed(step == 0 ? 3U : 0U, q::LogitRows::last);
        check(calls_a == (step == 0 ? "IBTEL" : "IL") && calls == (step == 0 ? "FBTEL" : "FL"), "same prologue and graph replay");
        bool same = a.pos_word == b.pos_word && a.pos_word == 34U + step;
        for (std::uint32_t i = 0; i < cc::kMaxRows; ++i) same = same && a.ids_words[i] == b.ids_words[i];
        check(same && b.ids_words[0] == tok && b.ids_words[1] == 0U, "device-fed row inputs byte-identical to the host-fed row");
        check(a.graphs.size() == b.graphs.size() && b.top_valid == 1U && b.last_rows == 1U, "same graph keys, one-row top");
        a.commit_rows(1);
        b.commit_rows(1);
    }
    {  // negative control: a stale argmax gives different inputs (the comparison above can fail)
        const std::uint32_t tok = 9;
        a.forward(&tok, 1, q::LogitRows::last, nullptr);
        b.top_words[0] = 10;
        b.forward_top_fed(0, q::LogitRows::last);
        check(a.ids_words[0] != b.ids_words[0], "negative control: a different argmax changes the fed id");
        a.commit_rows(0);
        b.commit_rows(0);
    }
    clear();  // refusals launch nothing: no window yet, a window without argmax, a row past the last window's top
    Impl e;
    e.opt.max_positions = 512;
    check(rejects([&] { (void)e.forward_top_fed(0, q::LogitRows::last); }) && calls.empty(), "no previous window: refused");
    e.forward(ids, 2, q::LogitRows::none, nullptr);
    e.commit_rows(2);
    clear();
    check(rejects([&] { (void)e.forward_top_fed(0, q::LogitRows::last); }) && calls.empty(), "no argmax in the last window: refused");
    e.forward(ids, 1, q::LogitRows::last, nullptr);
    e.commit_rows(1);
    clear();
    check(rejects([&] { (void)e.forward_top_fed(1, q::LogitRows::last); }) && calls.empty(), "row past the last top: refused");
    e.reset();
    clear();
    check(rejects([&] { (void)e.forward_top_fed(0, q::LogitRows::last); }) && calls.empty(), "reset forgets the argmax");
}

int main() {
    try {
        run();
        run_top_fed();
    } catch (const std::exception& ex) {  // a window refused where the prologue should have run: a failure, not terminate
        ++failures;
        std::fprintf(stderr, "FAIL: unexpected exception: %s (calls %s)\n", ex.what(), calls.c_str());
    }
    std::printf(failures ? "window prologue: FAILED (%d)\n" : "window prologue: forward and forward_fed share the decode_attn8 catch-up: PASS\n", failures);
    return failures ? 1 : 0;
}
