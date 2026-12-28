// Device test of the A8 union rows form (strix/moe/expert_union.hpp): for R = 1, 2, 3, 8 rows that share experts, the union
// probe / down (enqueue_probe_union, enqueue_down_*_union) must write byte-for-byte what R C1 calls write (A8 codes, the
// gate / up / activation intermediates, the down codes and the raw dots), and its device plan must equal expert_union::build.
// Synthetic Q4_K gate / up and Q6_K down weights in the Hy4 preset geometry (latent 1536, I 1536, K 16); no model.
#include "strix/hip_moe_a8_down.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/moe/expert_union.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace a8 = strix::moe_q4k_a8;
namespace eu = strix::moe::expert_union;
constexpr std::uint32_t L = 1536, I = 1536, E = 64, K = 16;
int failures = 0;
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}
struct Buffer {
    void* p = nullptr;
    std::uint64_t bytes = 0;
    explicit Buffer(std::uint64_t n) : bytes(n) {
        check(hipMalloc(&p, n), "hipMalloc");
        check(hipMemset(p, 0, n), "hipMemset");
    }
    ~Buffer() { static_cast<void>(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    a8::DeviceBytes all() const { return {reinterpret_cast<std::uintptr_t>(p), bytes}; }
    a8::DeviceBytes row(std::uint32_t r, std::uint32_t rows) const {
        const std::uint64_t each = bytes / rows;
        return {reinterpret_cast<std::uintptr_t>(p) + static_cast<std::uintptr_t>(each * r), each};
    }
    std::vector<unsigned char> host() const {
        std::vector<unsigned char> h(bytes);
        check(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost), "copy back");
        return h;
    }
};
// Random K-quant blocks with a finite, small super-block scale (bytes 0..1 for Q4_K d and 2..3 dmin; 208..209 for Q6_K d).
std::vector<unsigned char> blocks(std::uint64_t count, std::uint32_t block_bytes, std::mt19937& g) {
    std::vector<unsigned char> w(count * block_bytes);
    for (auto& b : w) b = static_cast<unsigned char>(g() & 0xFFU);
    const std::uint16_t small[] = {0x1C00U, 0x2000U, 0x2400U, 0x9C00U};
    for (std::uint64_t i = 0; i < count; ++i) {
        unsigned char* blk = w.data() + i * block_bytes;
        const std::uint16_t d = small[g() % 4U], m = small[g() % 4U];
        if (block_bytes == 144U) {
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &m, 2);
        } else {
            std::memcpy(blk + 208, &d, 2);
        }
    }
    return w;
}

struct Weights {
    Buffer gate, up, down;
    Weights(std::mt19937& g)
        : gate(std::uint64_t{E} * I * (L / 256U) * 144U), up(gate.bytes),
          down(std::uint64_t{E} * L * a8::down_row_bytes(14, I)) {
        const auto gw = blocks(gate.bytes / 144U, 144U, g), uw = blocks(up.bytes / 144U, 144U, g),
                   dw = blocks(down.bytes / 210U, 210U, g);
        check(hipMemcpy(gate.p, gw.data(), gate.bytes, hipMemcpyHostToDevice), "gate");
        check(hipMemcpy(up.p, uw.data(), up.bytes, hipMemcpyHostToDevice), "up");
        check(hipMemcpy(down.p, dw.data(), down.bytes, hipMemcpyHostToDevice), "down");
    }
};
// One path's buffers for R rows (C1 uses row slices, the union the whole extents).
struct Path {
    Buffer input, routes, codes, deltas, sums, status, output, dcodes, ddeltas, dsums, rawdots, dstatus;
    explicit Path(std::uint32_t R)
        : input(R * L * 4ULL), routes(R * K * 4ULL), codes(R * std::uint64_t{L}), deltas(R * (L / 32U) * 4ULL),
          sums(R * (L / 32U) * 4ULL), status(4), output(R * K * 2ULL * I * 4U), dcodes(R * K * std::uint64_t{I}),
          ddeltas(R * K * (I / 32U) * 4ULL), dsums(R * K * (I / 32U) * 4ULL), rawdots(R * K * std::uint64_t{L} * 4U),
          dstatus(4) {}
};
a8::Request probe_request(std::uint32_t rows) {
    a8::Request rq;
    rq.enabled = true;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate_type(12);
    rq.input = a8::InputKind::fp32;
    rq.shape = {L, I, E, K, rows};
    return rq;
}
a8::DownRequest down_request() {
    a8::DownRequest dq;
    dq.enabled = true;
    dq.weight_type = 14;
    dq.approved_numerical_identity = a8::down_numerical_identity(14);
    dq.shape = {L, I, E, K};
    dq.swiglu_limit = 10.0F;
    return dq;
}

enum class RouteCase { valid, repeated, out_of_range };

void run_case(std::uint32_t R, const Weights& w, std::mt19937& g, hipStream_t s, RouteCase route_case,
              a8::UnionPlanLayout layout = a8::UnionPlanLayout::row_mask) {
    const bool compact = layout == a8::UnionPlanLayout::compact;
    const bool valid = route_case == RouteCase::valid;
    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    for (std::uint32_t r = 0; r < R; ++r)
        for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 5U + r * 3U) % E;  // distinct per row, shared across rows
    // A previous row already selected the repeated expert. Validation
    // must compare against earlier slots in the current row as well.
    if (route_case == RouteCase::repeated) ids[K + 1U] = ids[K] = ids[0];
    if (route_case == RouteCase::out_of_range) ids[K] = E;
    std::vector<float> x(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    for (auto& v : x) v = nd(g);
    Path c1(R), un(R);
    for (Path* p : {&c1, &un}) {
        check(hipMemcpy(p->input.p, x.data(), p->input.bytes, hipMemcpyHostToDevice), "input");
        check(hipMemcpy(p->routes.p, ids.data(), p->routes.bytes, hipMemcpyHostToDevice), "routes");
    }
    Buffer plan(compact ? a8::compact_union_plan_bytes(R, K, E) : eu::plan_bytes);
    const auto dq = down_request();
    if (valid) {
        for (std::uint32_t r = 0; r < R; ++r) {
            const a8::Bindings b{c1.input.row(r, R), w.gate.all(), w.up.all(), c1.routes.row(r, R), c1.codes.row(r, R),
                                 c1.deltas.row(r, R), c1.sums.row(r, R), c1.status.all(), c1.output.row(r, R)};
            a8::enqueue_probe(probe_request(1), b, s);
            const a8::DownBindings db{c1.output.row(r, R), w.down.all(), c1.routes.row(r, R), c1.dcodes.row(r, R),
                                      c1.ddeltas.row(r, R), c1.dsums.row(r, R), c1.rawdots.row(r, R), c1.dstatus.all(), {0, 0}};
            a8::enqueue_down_activation_quantize(dq, db, s);
            a8::enqueue_down_rawdots(dq, db, s);
        }
    }
    const a8::Bindings ub{un.input.all(), w.gate.all(), w.up.all(), un.routes.all(), un.codes.all(), un.deltas.all(),
                          un.sums.all(), un.status.all(), un.output.all()};
    a8::enqueue_probe_union(probe_request(R), ub, plan.all(), s, layout);
    const a8::DownBindings udb{un.output.all(), w.down.all(), un.routes.all(), un.dcodes.all(), un.ddeltas.all(),
                               un.dsums.all(), un.rawdots.all(), un.dstatus.all(), {0, 0}};
    a8::enqueue_down_activation_quantize_union(dq, udb, R, plan.all(), s, layout);
    a8::enqueue_down_rawdots_union(dq, udb, R, plan.all(), s, layout);
    check(hipStreamSynchronize(s), "sync");
    const std::string tag = (compact ? "compact R" : "mask R") + std::to_string(R) +
                            (valid ? "" : route_case == RouteCase::repeated ? " repeat" : " out of range");
    std::uint32_t status = 0;
    std::memcpy(&status, un.status.host().data(), 4);
    if (!valid) {
        expect(status == a8::invalid_route, tag + ": malformed route sets invalid_route");
        std::uint32_t tiles = 0;
        std::memcpy(&tiles, plan.host().data(), sizeof tiles);
        expect(tiles == 0U, tag + ": malformed route publishes an empty plan");
        expect(un.output.host() == c1.output.host(), tag + ": invalid plan leaves projection untouched");
        expect(un.rawdots.host() == c1.rawdots.host(), tag + ": invalid plan leaves down raw dots untouched");
        return;
    }
    expect(status == 0U, tag + ": union probe status 0");
    std::memcpy(&status, un.dstatus.host().data(), 4);
    expect(status == 0U, tag + ": union down status 0");
    std::memcpy(&status, c1.status.host().data(), 4);
    expect(status == 0U, tag + ": C1 status 0");
    if (!compact) {
        const auto ph = plan.host();
        eu::Header h{};
        std::memcpy(&h, ph.data(), sizeof h);
        const auto ref = eu::build(ids, R, K, E);
        bool plan_ok = h.count == ref.size() && h.rows == R && h.top_k == K;
        for (std::size_t u = 0; plan_ok && u < ref.size(); ++u)
            plan_ok = std::memcmp(ph.data() + sizeof(eu::Header) + u * sizeof(eu::Entry), &ref[u], sizeof(eu::Entry)) == 0;
        expect(plan_ok, tag + ": device plan == expert_union::build");
        std::cout << tag << ": " << h.count << " distinct experts of " << R * K << " assignments\n";
    }
    const std::pair<const Buffer*, const Buffer*> same[] = {
        {&c1.codes, &un.codes},     {&c1.deltas, &un.deltas},   {&c1.sums, &un.sums},   {&c1.output, &un.output},
        {&c1.dcodes, &un.dcodes},   {&c1.ddeltas, &un.ddeltas}, {&c1.dsums, &un.dsums}, {&c1.rawdots, &un.rawdots}};
    const char* names[] = {"codes", "deltas", "sums", "intermediates", "down codes", "down deltas", "down sums", "rawdots"};
    for (std::size_t i = 0; i < 8; ++i) expect(same[i].first->host() == same[i].second->host(), tag + ": " + names[i] + " bitwise == R x C1");
}

float host_bf16(float x) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7f800000U) == 0x7f800000U && (bits & 0x7fffffU)) return x;
    bits = (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U;
    float out = 0.0F;
    std::memcpy(&out, &bits, 4);
    return out;
}

// EP2 range-filtered union + owned-slot masked BF16-steps combine test:
// Splits E=64 into Rank 0 [0,32) and Rank 1 [32,64) with half-sized weight buffers, poisons unowned
// intermediate/rawdot slots with quiet NaNs to prove peer slots are never read, includes extreme rows
// where 0 slots belong to one rank (all 16 to the peer), and verifies bitwise exactness vs full C1.
void run_ep2_case(std::uint32_t R, const Weights& w, std::mt19937& g, hipStream_t s, a8::UnionPlanLayout layout) {
    const bool compact = layout == a8::UnionPlanLayout::compact;
    const std::uint32_t half_e = E / 2U;
    const std::string tag = std::string(compact ? "ep2 compact R" : "ep2 mask R") + std::to_string(R);

    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    std::vector<float> rw(std::size_t{R} * K);
    std::uniform_real_distribution<float> wd(0.05F, 0.25F);
    for (std::uint32_t r = 0; r < R; ++r) {
        if (R >= 3U && r == 1U) {
            // Row 1: all 16 experts in [0, half_e) -> Rank 1 owns 0 slots!
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = k * 2U;
        } else if (R >= 3U && r == 2U) {
            // Row 2: all 16 experts in [half_e, E) -> Rank 0 owns 0 slots!
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = half_e + k * 2U;
        } else {
            // Mixed across both halves with cross-row sharing.
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 3U + r * 5U) % E;
        }
        std::sort(ids.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * K),
                  ids.begin() + static_cast<std::ptrdiff_t>(std::size_t{r + 1U} * K));
        for (std::uint32_t k = 0; k < K; ++k) rw[std::size_t{r} * K + k] = wd(g);
    }
    std::vector<float> x(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    for (auto& v : x) v = nd(g);

    // Full 1-node reference via C1.
    Path ref(R);
    check(hipMemcpy(ref.input.p, x.data(), ref.input.bytes, hipMemcpyHostToDevice), "ep2 ref input");
    check(hipMemcpy(ref.routes.p, ids.data(), ref.routes.bytes, hipMemcpyHostToDevice), "ep2 ref routes");
    const auto dq_full = down_request();
    for (std::uint32_t r = 0; r < R; ++r) {
        const a8::Bindings b{ref.input.row(r, R), w.gate.all(), w.up.all(), ref.routes.row(r, R), ref.codes.row(r, R),
                             ref.deltas.row(r, R), ref.sums.row(r, R), ref.status.all(), ref.output.row(r, R)};
        a8::enqueue_probe(probe_request(1), b, s);
        const a8::DownBindings db{ref.output.row(r, R), w.down.all(), ref.routes.row(r, R), ref.dcodes.row(r, R),
                                  ref.ddeltas.row(r, R), ref.dsums.row(r, R), ref.rawdots.row(r, R), ref.dstatus.all(), {0, 0}};
        a8::enqueue_down_activation_quantize(dq_full, db, s);
        a8::enqueue_down_rawdots(dq_full, db, s);
    }
    check(hipStreamSynchronize(s), "ep2 ref sync");
    const auto ref_raw_bytes = ref.rawdots.host();
    std::vector<float> ref_raw(std::size_t{R} * K * L);
    std::memcpy(ref_raw.data(), ref_raw_bytes.data(), ref_raw_bytes.size());

    // Split weights into two half-sized rank buffers (Rank 0: [0, 32), Rank 1: [32, 64)).
    const std::uint64_t g_half = w.gate.bytes / 2U, d_half = w.down.bytes / 2U;
    Buffer rw_dev(rw.size() * sizeof(float));
    check(hipMemcpy(rw_dev.p, rw.data(), rw_dev.bytes, hipMemcpyHostToDevice), "ep2 rw");

    std::vector<float> acc_rank[2];
    for (std::uint32_t rank = 0; rank < 2U; ++rank) {
        const std::uint32_t e0 = rank * half_e, e1 = e0 + half_e;
        Buffer g_shard(g_half), u_shard(g_half), d_shard(d_half);
        check(hipMemcpy(g_shard.p, static_cast<const unsigned char*>(w.gate.p) + rank * g_half, g_half, hipMemcpyDeviceToDevice), "g shard");
        check(hipMemcpy(u_shard.p, static_cast<const unsigned char*>(w.up.p) + rank * g_half, g_half, hipMemcpyDeviceToDevice), "u shard");
        check(hipMemcpy(d_shard.p, static_cast<const unsigned char*>(w.down.p) + rank * d_half, d_half, hipMemcpyDeviceToDevice), "d shard");

        Path p(R);
        // Poison output & rawdots with quiet NaN (0x7FC00000) to guarantee unowned slots are never touched/read.
        std::vector<std::uint32_t> nan_out(p.output.bytes / 4U, 0x7FC00000U);
        std::vector<std::uint32_t> nan_raw(p.rawdots.bytes / 4U, 0x7FC00000U);
        check(hipMemcpy(p.output.p, nan_out.data(), p.output.bytes, hipMemcpyHostToDevice), "poison out");
        check(hipMemcpy(p.rawdots.p, nan_raw.data(), p.rawdots.bytes, hipMemcpyHostToDevice), "poison raw");
        check(hipMemcpy(p.input.p, x.data(), p.input.bytes, hipMemcpyHostToDevice), "ep2 input");
        check(hipMemcpy(p.routes.p, ids.data(), p.routes.bytes, hipMemcpyHostToDevice), "ep2 routes");

        Buffer plan(compact ? a8::compact_union_plan_bytes(R, K, half_e) : eu::plan_bytes);
        Buffer acc_dev(std::size_t{R} * L * sizeof(float));
        a8::Request rq = probe_request(R);
        rq.shape.experts = half_e;
        a8::DownRequest dq = down_request();
        dq.shape.experts = half_e;
        const a8::ExpertRange range{e0, e1, E};
        const a8::Bindings ub{p.input.all(), g_shard.all(), u_shard.all(), p.routes.all(), p.codes.all(), p.deltas.all(),
                              p.sums.all(), p.status.all(), p.output.all()};
        a8::enqueue_probe_union(rq, ub, plan.all(), s, layout, range);
        const a8::DownBindings udb{p.output.all(), d_shard.all(), p.routes.all(), p.dcodes.all(), p.ddeltas.all(),
                                   p.dsums.all(), p.rawdots.all(), p.dstatus.all(), {0, 0}};
        a8::enqueue_down_activation_quantize_union(dq, udb, R, plan.all(), s, layout, range);
        a8::enqueue_down_rawdots_union(dq, udb, R, plan.all(), s, layout);
        a8::enqueue_combine_owned_bf16(static_cast<const float*>(rw_dev.p), static_cast<const float*>(p.rawdots.p),
                                       static_cast<const std::uint32_t*>(p.routes.p), static_cast<float*>(acc_dev.p),
                                       R, K, L, e0, e1, true, s);
        check(hipStreamSynchronize(s), "ep2 rank sync");

        std::uint32_t st = 0, dst = 0;
        std::memcpy(&st, p.status.host().data(), 4);
        std::memcpy(&dst, p.dstatus.host().data(), 4);
        expect(st == 0U && dst == 0U, tag + " rank " + std::to_string(rank) + ": status 0 with NaN-poisoned unowned slots");

        const auto raw_bytes = p.rawdots.host();
        bool owned_exact = true;
        for (std::uint32_t r = 0; r < R && owned_exact; ++r) {
            for (std::uint32_t k = 0; k < K && owned_exact; ++k) {
                const std::uint32_t e = ids[std::size_t{r} * K + k];
                if (e < e0 || e >= e1) continue;
                const std::size_t off = (std::size_t{r} * K + k) * L * 4U;
                owned_exact = std::memcmp(raw_bytes.data() + off, ref_raw_bytes.data() + off, L * 4U) == 0;
            }
        }
        expect(owned_exact, tag + " rank " + std::to_string(rank) + ": owned rawdots bitwise == full C1");

        const auto acc_bytes = acc_dev.host();
        acc_rank[rank].resize(std::size_t{R} * L);
        std::memcpy(acc_rank[rank].data(), acc_bytes.data(), acc_bytes.size());
    }

    // Verify per-rank owned-slot combine matches host BF16-steps oracle bit for bit (including 0-owned-slot rows == 0.0F).
    bool combine_exact = true;
    for (std::uint32_t rank = 0; rank < 2U && combine_exact; ++rank) {
        const std::uint32_t e0 = rank * half_e, e1 = e0 + half_e;
        for (std::uint32_t r = 0; r < R && combine_exact; ++r) {
            for (std::uint32_t d = 0; d < L && combine_exact; ++d) {
                float acc = 0.0F;
                for (std::uint32_t k = 0; k < K; ++k) {
                    const std::size_t slot = std::size_t{r} * K + k;
                    const std::uint32_t e = ids[slot];
                    if (e < e0 || e >= e1) continue;
                    const float v = host_bf16(ref_raw[slot * L + d]);
                    acc = host_bf16(acc + host_bf16(v * rw[slot]));
                }
                std::uint32_t got = 0, want = 0;
                std::memcpy(&got, &acc_rank[rank][std::size_t{r} * L + d], 4);
                std::memcpy(&want, &acc, 4);
                if (got != want) combine_exact = false;
            }
        }
    }
    expect(combine_exact, tag + ": owned-slot BF16 combine bitwise == host oracle (incl. 0-owned-slot rows)");

    // Verify invalid route (e == E) still fails closed under ExpertRange.
    {
        std::vector<std::uint32_t> bad_ids = ids;
        bad_ids[0] = E;
        Buffer g_shard(g_half), u_shard(g_half);
        Path p(R);
        check(hipMemcpy(p.input.p, x.data(), p.input.bytes, hipMemcpyHostToDevice), "bad input");
        check(hipMemcpy(p.routes.p, bad_ids.data(), p.routes.bytes, hipMemcpyHostToDevice), "bad routes");
        Buffer plan(compact ? a8::compact_union_plan_bytes(R, K, half_e) : eu::plan_bytes);
        a8::Request rq = probe_request(R);
        rq.shape.experts = half_e;
        const a8::Bindings ub{p.input.all(), g_shard.all(), u_shard.all(), p.routes.all(), p.codes.all(), p.deltas.all(),
                              p.sums.all(), p.status.all(), p.output.all()};
        a8::enqueue_probe_union(rq, ub, plan.all(), s, layout, {0U, half_e, E});
        check(hipStreamSynchronize(s), "bad sync");
        std::uint32_t st = 0;
        std::memcpy(&st, p.status.host().data(), 4);
        expect(st == a8::invalid_route, tag + ": out-of-range route fails closed under ExpertRange");
    }
}
}  // namespace

int main() {
    try {
        hipStream_t s = nullptr;
        check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream");
        std::mt19937 g(20261119U);
        const Weights w(g);
        for (std::uint32_t R : {1U, 2U, 3U, 8U}) run_case(R, w, g, s, RouteCase::valid);
        for (std::uint32_t R : {2U, 8U, 64U}) run_case(R, w, g, s, RouteCase::valid, a8::UnionPlanLayout::compact);
        for (const auto layout : {a8::UnionPlanLayout::row_mask, a8::UnionPlanLayout::compact}) {
            run_case(2U, w, g, s, RouteCase::repeated, layout);
            run_case(2U, w, g, s, RouteCase::out_of_range, layout);
            for (std::uint32_t R : {1U, 3U, 8U}) run_ep2_case(R, w, g, s, layout);
        }
        check(hipStreamDestroy(s), "stream destroy");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " union check(s) failed\n";
        return 1;
    }
    std::cout << "A8 union rows device tests: PASS\n";
    return 0;
}
