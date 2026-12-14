// Model-free device fixture of the FAST QSA form v2 through the shared row-group core:
//   1. union byte-compare: the device union lists (tokens, row masks, counts) left in the workspace equal the host oracle
//      built with the same rowgroup_union.hpp functions (an exact invariant of the FAST form);
//   2. accuracy against the exact three-kernel attention() on the same inputs (FAST: reported, loose sanity bound);
//   3. ABAB timing of an 8,192-row prefill (history 0) in 1,024-row chunks, exact three kernels vs v2.
// Selections are shaped like select_kernel_body's output (ascending): all tokens while <= 512 complete blocks, else 512
// ascending 4-token blocks per row, drawn per 4-row tile from a shared base set with churn 0.12 (4-row union / per-row
// count ~1.4, the in-model 8K figure is 1.37), then the tail.
//   qwen_qsa_rowgroup_test <tables dir> [--no-timing]
//   qwen_qsa_rowgroup_test --binding-exact
#include "strix/cuda/qwen_qsa.hpp"
#include "qwen_qsa_rowgroup.hpp"

#include "strix/cuda/amd_math_tables.hpp"
#include "../../src/cuda/core/attention_rowgroup.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace qsa = strix::cuda::qwen_qsa;
namespace am = strix::cuda::amdmath;
namespace rg = strix::cuda::core::rowgroup;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
// One-warp-per-row policy and entry points from qwen_qsa.cu at 302722588.
// Match the compiled GQA geometry so --binding-exact also checks GQA8 pairs.
struct FrozenRowgroup {
    static constexpr unsigned D = qsa::kHeadDim, Heads = qsa::kHeads / qsa::kKvHeads, Rows = 4, Cap = qsa::kMaxSelected;
    static constexpr float kScaleLog2 = 0.0625F * 1.44269504088896341F;
    const float* q_gate;
    std::uint64_t first_position;
    const std::uint32_t* selected;
    const std::uint16_t* kv;
    float* output;
    std::uint32_t rows;
    __device__ unsigned count(unsigned row) const { return qsa::selected_count(first_position + row); }
    __device__ std::uint32_t key(unsigned row, unsigned j) const {
        return selected[static_cast<std::uint64_t>(row) * Cap + j];
    }
    __device__ const std::uint16_t* key_row(std::uint32_t token, unsigned kvh) const {
        return kv + static_cast<std::uint64_t>(token) * (qsa::kKvWidth * 2ULL) + static_cast<std::uint64_t>(kvh) * D;
    }
    __device__ const std::uint16_t* value_row(std::uint32_t token, unsigned kvh) const {
        return key_row(token, kvh) + qsa::kKvWidth;
    }
    __device__ float query(unsigned row, unsigned kvh, unsigned h, unsigned d) const {
        return q_gate[static_cast<std::uint64_t>(row) * qsa::kQGateWidth +
            static_cast<std::uint64_t>(kvh * Heads + h) * D * 2ULL + d];
    }
    __device__ static float round_bf16(float x) {
        const auto b = __float_as_uint(x);
        return __uint_as_float(((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U) << 16U);
    }
    __device__ void store2(unsigned row, unsigned kvh, unsigned h, unsigned d, float a0, float a1) const {
        const auto head = kvh * Heads + h;
        const float* g = q_gate + static_cast<std::uint64_t>(row) * qsa::kQGateWidth +
            static_cast<std::uint64_t>(head) * D * 2ULL + D + d;
        const float g0 = round_bf16(1.0F / (1.0F + __expf(-g[0]))), g1 = round_bf16(1.0F / (1.0F + __expf(-g[1])));
        *reinterpret_cast<float2*>(output + static_cast<std::uint64_t>(row) * qsa::kAttnWidth +
            static_cast<std::uint64_t>(head) * D + d) =
            make_float2(round_bf16(round_bf16(a0) * g0), round_bf16(round_bf16(a1) * g1));
    }
};
using Layout = FrozenRowgroup;
using Shape = rg::Shape<Layout>;
constexpr unsigned kR = Layout::Rows, kUnionCap = Shape::UnionCap;
__global__ __launch_bounds__(256) void frozen_union(Layout p, rg::Union u) { rg::union_body(p, u); }
__global__ __launch_bounds__(Shape::Threads, 2) void frozen_flash(Layout p, rg::Union u) { rg::flash_body(p, u); }

std::mt19937 rng(20261118);
float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }
std::uint16_t to_bf16(float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16); }
float bf16_value(float x) { std::uint32_t u = static_cast<std::uint32_t>(to_bf16(x)) << 16; float y; std::memcpy(&y, &u, 4); return y; }
template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<std::size_t>(v.size(), 1) * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

struct Inputs { std::uint16_t* kv = nullptr; float* q = nullptr; std::uint32_t* sel = nullptr; std::vector<std::uint32_t> host_sel; };
Inputs make_inputs(std::uint32_t rows, std::uint64_t first, float qscale, double churn) {
    const std::uint64_t positions = first + rows;
    std::vector<std::uint16_t> kv(positions * qsa::kKvWidth * 2ULL);
    for (auto& x : kv) x = to_bf16(uniform(-1.5F, 1.5F));
    std::vector<float> q(std::uint64_t{rows} * qsa::kQGateWidth);
    for (auto& x : q) x = bf16_value(uniform(-qscale, qscale));
    Inputs in;
    in.host_sel.assign(std::uint64_t{rows} * qsa::kMaxSelected, 0U);
    std::vector<std::uint32_t> base;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const auto visible = static_cast<std::uint32_t>(first + r + 1), nb = visible / qsa::kRatio;
        auto* s = &in.host_sel[std::uint64_t{r} * qsa::kMaxSelected];
        if (nb <= qsa::kTopK) { for (std::uint32_t i = 0; i < visible; ++i) s[i] = i; continue; }
        if (r % kR == 0U || base.empty()) {  // the tile's shared base set
            base.resize(nb);
            for (std::uint32_t i = 0; i < nb; ++i) base[i] = i;
            for (std::uint32_t i = 0; i < qsa::kTopK; ++i) std::swap(base[i], base[i + rng() % (nb - i)]);
            base.resize(qsa::kTopK);
        }
        std::set<std::uint32_t> blocks;
        for (const auto b : base) if (b < nb && std::uniform_real_distribution<double>(0, 1)(rng) >= churn) blocks.insert(b);
        while (blocks.size() < qsa::kTopK) blocks.insert(static_cast<std::uint32_t>(rng() % nb));
        std::uint32_t i = 0;
        for (const auto b : blocks) for (std::uint32_t o = 0; o < qsa::kRatio; ++o) s[i++] = b * qsa::kRatio + o;
        for (std::uint32_t t = nb * qsa::kRatio; t < visible; ++t) s[i++] = t;
    }
    in.kv = upload(kv); in.q = upload(q); in.sel = upload(in.host_sel);
    return in;
}
void free_inputs(Inputs& in) { cudaFree(in.kv); cudaFree(in.q); cudaFree(in.sel); }

int binding_exact() {
    constexpr unsigned rows = 7, first = 2047, tiles = (rows + kR - 1U) / kR;
    constexpr auto workspace_bytes = rg::workspace_bytes<Layout>(tiles);
    constexpr auto out_count = rows * qsa::kAttnWidth;
    auto in = make_inputs(rows, first, 2.0F, 0.12);
    // Force the last (partial) tile down the ordered concatenation path.
    auto* row5 = in.host_sel.data() + 5U * qsa::kMaxSelected;
    row5[3] = row5[1];
    ck(cudaMemcpy(in.sel, in.host_sel.data(), in.host_sel.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice), "patch selected");
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    qsa::prepare_attention_mma();
    ck(cudaFuncSetAttribute(frozen_union, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(Shape::UnionSmem)), "frozen union smem");
    std::uint8_t *old_ws = nullptr, *new_ws = nullptr;
    float *old_out = nullptr, *new_out = nullptr;
    ck(cudaMalloc(&old_ws, workspace_bytes), "old workspace");
    ck(cudaMalloc(&new_ws, workspace_bytes), "new workspace");
    ck(cudaMalloc(&old_out, out_count * sizeof(float)), "old output");
    ck(cudaMalloc(&new_out, out_count * sizeof(float)), "new output");
    for (auto* ws : {old_ws, new_ws}) ck(cudaMemsetAsync(ws, 0xA5, workspace_bytes, stream), "workspace sentinel");
    for (auto* out : {old_out, new_out}) ck(cudaMemsetAsync(out, 0xFF, out_count * sizeof(float), stream), "output sentinel");
    const Layout old{in.q, first, in.sel, in.kv, old_out, rows};
    const auto u = rg::carve<Layout>(old_ws, tiles);
    frozen_union<<<tiles, 256, Shape::UnionSmem, stream>>>(old, u);
    ck(cudaGetLastError(), "frozen union");
    frozen_flash<<<dim3(qsa::kKvHeads, tiles), Shape::Threads, Shape::FlashSmem, stream>>>(old, u);
    ck(cudaGetLastError(), "frozen flash");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    qsa::enqueue_attention_mma(in.q, rows, first, in.sel, in.kv, new_ws, new_out, stream);
    ck(cudaStreamEndCapture(stream, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    ck(cudaGraphLaunch(exec, stream), "replay");
    ck(cudaStreamSynchronize(stream), "sync");

    std::vector<std::uint8_t> old_workspace(workspace_bytes), new_workspace(workspace_bytes);
    std::vector<float> old_output(out_count), new_output(out_count);
    ck(cudaMemcpy(old_workspace.data(), old_ws, workspace_bytes, cudaMemcpyDeviceToHost), "read old workspace");
    ck(cudaMemcpy(new_workspace.data(), new_ws, workspace_bytes, cudaMemcpyDeviceToHost), "read new workspace");
    ck(cudaMemcpy(old_output.data(), old_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), "read old output");
    ck(cudaMemcpy(new_output.data(), new_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), "read new output");
    bool valid_counts = true;
    if constexpr (rg::RowPair<Layout>::supported) {
        const auto plan = rg::carve<Layout>(new_workspace.data(), tiles);
        strix::attn::rowgroup::PairOverlap overlap;
        for (unsigned t = 0; t < tiles; ++t) {
            if (plan.count[t] > kUnionCap) { valid_counts = false; break; }
            overlap.observe(plan.mask + t * kUnionCap, plan.count[t]);
        }
        std::printf("QSA pair chunks both=%llu one=%llu fewer_mma=%d\n",
            static_cast<unsigned long long>(overlap.both), static_cast<unsigned long long>(overlap.one), overlap.fewer_mma());
    }
    const bool exact = valid_counts && old_workspace == new_workspace &&
        std::memcmp(old_output.data(), new_output.data(), out_count * sizeof(float)) == 0 &&
        std::all_of(new_output.begin(), new_output.end(), [](float x) { return std::isfinite(x); });
    ck(cudaGraphExecDestroy(exec), "destroy exec");
    ck(cudaGraphDestroy(graph), "destroy graph");
    ck(cudaStreamDestroy(stream), "destroy stream");
    ck(cudaFree(old_ws), "free old workspace");
    ck(cudaFree(new_ws), "free new workspace");
    ck(cudaFree(old_out), "free old output");
    ck(cudaFree(new_out), "free new output");
    free_inputs(in);
    std::printf("QSA row-group graph output and full workspace %s\n", exact ? "EXACT" : "MISMATCH");
    return exact ? 0 : 1;
}

void run(const Inputs& in, std::uint32_t n, std::uint64_t first, std::uint32_t c, float* scores, float* out, const am::Tables& t, bool mma) {
    const auto* query = in.q + std::uint64_t{c} * qsa::kQGateWidth;
    const auto* selected = in.sel + std::uint64_t{c} * qsa::kMaxSelected;
    out += std::uint64_t{c} * qsa::kAttnWidth;
    if (mma) qsa::enqueue_attention_mma(query, n, first + c, selected, in.kv, scores, out, nullptr);
    else qsa::attention(query, n, first + c, selected, in.kv, scores, out, t, nullptr);
}

int failures = 0;
// Host union of tile `tile` (same functions as the device union_body; ascending input -> rank form).
void host_union(const Inputs& in, std::uint32_t rows, std::uint64_t first, unsigned tile, std::vector<std::uint32_t>& tok, std::vector<std::uint8_t>& mask) {
    std::vector<std::uint32_t> lists(kR * Layout::Cap, 0U);
    std::vector<std::uint16_t> pre(kR * (Layout::Cap + 1U), 0U);
    unsigned n[kR];
    for (unsigned r = 0; r < kR; ++r) {
        const unsigned row = tile * kR + r;
        n[r] = row < rows ? qsa::selected_count(first + row) : 0U;
        if (n[r]) std::copy_n(&in.host_sel[std::uint64_t{row} * qsa::kMaxSelected], n[r], lists.begin() + r * Layout::Cap);
    }
    unsigned total = 0;
    for (unsigned r = 0; r < kR; ++r) {
        unsigned run = 0;
        for (unsigned j = 0; j < n[r]; ++j) {
            pre[r * (Layout::Cap + 1U) + j] = static_cast<std::uint16_t>(run);
            run += rg::owned(lists.data(), Layout::Cap, n, r, lists[r * Layout::Cap + j]) ? 1U : 0U;
        }
        pre[r * (Layout::Cap + 1U) + n[r]] = static_cast<std::uint16_t>(run);
        total += run;
    }
    tok.assign(total, 0U); mask.assign(total, 0U);
    for (unsigned r = 0; r < kR; ++r)
        for (unsigned j = 0; j < n[r]; ++j) {
            if (!rg::owned(lists.data(), Layout::Cap, n, r, lists[r * Layout::Cap + j])) continue;
            unsigned m = 0;
            const unsigned at = rg::rank_and_mask<kR>(lists.data(), Layout::Cap, n, pre.data(), Layout::Cap + 1U, r, j, m);
            tok[at] = lists[r * Layout::Cap + j]; mask[at] = static_cast<std::uint8_t>(m);
        }
}

void compare(std::uint32_t rows, std::uint64_t first, float qscale, const am::Tables& tables) {
    auto in = make_inputs(rows, first, qscale, 0.12);
    const std::uint64_t n_out = std::uint64_t{rows} * qsa::kAttnWidth;
    const std::size_t ws_bytes = std::uint64_t{rows} * qsa::kHeads * qsa::kMaxSelected * 4;
    float *scores, *oa, *ob;
    ck(cudaMalloc(&scores, ws_bytes), "scores");
    ck(cudaMalloc(&oa, n_out * 4), "oa");
    ck(cudaMalloc(&ob, n_out * 4), "ob");
    ck(cudaMemset(ob, 0xff, n_out * 4), "poison");
    run(in, rows, first, 0, scores, oa, tables, false);
    run(in, rows, first, 0, scores, ob, tables, true);  // leaves the union lists in `scores`
    ck(cudaDeviceSynchronize(), "run");
    // 1. union byte-compare
    const unsigned tiles = (rows + kR - 1U) / kR;
    std::vector<std::uint8_t> ws(rg::workspace_bytes<Layout>(tiles));
    ck(cudaMemcpy(ws.data(), scores, ws.size(), cudaMemcpyDeviceToHost), "dl union");
    const auto u = rg::carve<Layout>(ws.data(), tiles);
    std::uint64_t union_bad = 0, union_entries = 0, per_row = 0;
    for (unsigned t = 0; t < tiles; ++t) {
        std::vector<std::uint32_t> tok; std::vector<std::uint8_t> mask;
        host_union(in, rows, first, t, tok, mask);
        union_entries += tok.size();
        bool ok = u.count[t] == tok.size();
        for (std::size_t i = 0; ok && i < tok.size(); ++i)
            ok = u.tok[std::size_t{t} * kUnionCap + i] == tok[i] && u.mask[std::size_t{t} * kUnionCap + i] == mask[i];
        union_bad += ok ? 0U : 1U;
    }
    for (std::uint32_t r = 0; r < rows; ++r) per_row += qsa::selected_count(first + r);
    // 2. accuracy vs the exact path
    std::vector<float> a(n_out), b(n_out);
    ck(cudaMemcpy(a.data(), oa, n_out * 4, cudaMemcpyDeviceToHost), "dl a");
    ck(cudaMemcpy(b.data(), ob, n_out * 4, cudaMemcpyDeviceToHost), "dl b");
    double max_ref = 0.0, max_diff = 0.0, sum_diff = 0.0;
    std::uint64_t nonfinite = 0;
    for (std::uint64_t i = 0; i < n_out; ++i) {
        if (!std::isfinite(b[i])) { ++nonfinite; continue; }
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(a[i])));
        max_diff = std::max(max_diff, d);
        sum_diff += d;
    }
    const bool ok = union_bad == 0U && nonfinite == 0U && max_diff <= 0.02 * max_ref;
    failures += ok ? 0 : 1;
    std::printf("QSA_RG compare rows %u first %llu qscale %.1f: union %s (%llu of %u tiles differ, inflation %.3f) | vs exact max %.3e "
                "(ref max %.3e) mean %.3e nonfinite %llu: %s\n", rows, static_cast<unsigned long long>(first), qscale,
        union_bad ? "DIFF" : "BYTE-EQUAL", static_cast<unsigned long long>(union_bad), tiles,
        per_row ? static_cast<double>(union_entries) * kR / static_cast<double>(per_row) : 0.0, max_diff, max_ref,
        sum_diff / static_cast<double>(n_out), static_cast<unsigned long long>(nonfinite), ok ? "PASS" : "FAIL");
    cudaFree(scores); cudaFree(oa); cudaFree(ob); free_inputs(in);
}

void timing(std::uint32_t rows, const am::Tables& tables) {
    const std::uint32_t chunk = 1024;
    auto in = make_inputs(rows, 0, 2.0F, 0.12);
    float *scores, *out;
    ck(cudaMalloc(&scores, std::uint64_t{chunk} * qsa::kHeads * qsa::kMaxSelected * 4), "scores");
    ck(cudaMalloc(&out, std::uint64_t{rows} * qsa::kAttnWidth * 4), "out");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const auto all = [&](bool mma) {
        for (std::uint32_t c = 0; c < rows; c += chunk) run(in, std::min(chunk, rows - c), 0, c, scores, out, tables, mma);
    };
    all(false); all(true); ck(cudaDeviceSynchronize(), "warm");
    float sum[2] = {0.0F, 0.0F};
    for (int pair = 0; pair < 3; ++pair)
        for (int mode = 0; mode < 2; ++mode) {
            cudaEventRecord(e0);
            all(mode == 1);
            cudaEventRecord(e1); ck(cudaEventSynchronize(e1), "time");
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            sum[mode] += ms;
            std::printf("QSA_RG timing pair %d %s: %.3f ms per layer (%u rows, 1024-row chunks)\n", pair, mode ? "rowgroup_v2" : "exact_three", ms, rows);
        }
    std::printf("QSA_RG timing mean exact_three %.3f ms rowgroup_v2 %.3f ms per layer; x12 layers: %.1f ms vs %.1f ms\n", sum[0] / 3.0F,
        sum[1] / 3.0F, 4.0F * sum[0], 4.0F * sum[1]);
    cudaFree(scores); cudaFree(out); free_inputs(in);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--binding-exact") == 0) return binding_exact();
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--no-timing") != 0)) {
        std::fprintf(stderr, "usage: qwen_qsa_rowgroup_test <tables dir> [--no-timing] | --binding-exact\n"); return 1;
    }
    const auto tables = am::load_tables(argv[1]);
    qsa::prepare_attention_mma();
    for (const std::uint64_t first : {0ULL, 9000ULL})
        for (const std::uint32_t rows : {1U, 17U, 1024U}) compare(rows, first, 2.0F, tables);
    compare(1024, 9000, 6.0F, tables);   // peaked softmax
    compare(17, 2040, 2.0F, tables);     // crosses the dense -> selected boundary inside one tile
    compare(1024, 7052, 2.0F, tables);   // the last chunk of the 8,076-token cell
    if (argc == 2) timing(8192, tables);
    std::printf(failures ? "QSA_RG FAIL (%d)\n" : "QSA_RG PASS\n", failures);
    return failures ? 1 : 0;
}
