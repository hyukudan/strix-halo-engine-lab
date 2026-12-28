// Native per-row fused-boundary qualification: R17 + R7 vs split Tier A, both rank orientations.
#include "glm/xfer/glm_post_exchange.hpp"
#include "glm/kernels/glm_tier_a.hpp"
#include "xport/exchange_join_hip.hpp"
#include "xport/row_fold.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace X = strix::glm::xfer;
namespace D = strix::glm::dev;
constexpr unsigned H = 4096, C = 4, M = 24;
void ok(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) { ok(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Buffer() { (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
__global__ void sum_rank_order(const float* local, const float* peer, float* y, unsigned rank, unsigned n) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = rank == 0 ? local[i] + peer[i] : peer[i] + local[i];
}
void run(unsigned rows, unsigned rank, unsigned poisoned, unsigned source) {
    const std::size_t nx = static_cast<std::size_t>(rows) * C * H, np = static_cast<std::size_t>(rows) * H;
    std::vector<float> x(nx), mix(static_cast<std::size_t>(rows) * M), local(np), peer(np);
    for (std::size_t i = 0; i < nx; ++i) x[i] = static_cast<float>(static_cast<int>(i % 71) - 35) * 0.031371F;
    for (std::size_t i = 0; i < np; ++i) {
        local[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.062731F;
        peer[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125117F;
    }
    for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < M; ++i)
        mix[static_cast<std::size_t>(r) * M + i] = static_cast<float>(i % 5 + 1) * 0.125231F;
    if (poisoned < rows) {
        const float inf = std::numeric_limits<float>::infinity();
        if (source == 0) local[static_cast<std::size_t>(poisoned) * H + 17] = inf;
        else if (source == 1) peer[static_cast<std::size_t>(poisoned) * H + 31] = inf;
        else x[static_cast<std::size_t>(poisoned) * C * H + 47] = inf;
    }
    Buffer<float> dx(nx), dm(mix.size()), dl(np), dp(np), dy(np), split(nx), fused(nx), bracket(nx);
    // Guard words and pre-existing bits verify attribution and OR semantics.
    std::vector<unsigned> initial(rows + 2, 0x40U), sf(rows + 2), ff(rows + 2);
    initial.front() = initial.back() = 0xa5a5U;
    Buffer<unsigned> dsf(initial.size()), dff(initial.size());
    ok(hipMemcpy(dx.p, x.data(), nx * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dm.p, mix.data(), mix.size() * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dl.p, local.data(), np * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dp.p, peer.data(), np * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dsf.p, initial.data(), initial.size() * sizeof(unsigned), hipMemcpyHostToDevice));
    sum_rank_order<<<(rows * H + 255) / 256, 256>>>(dl.p, dp.p, dy.p, rank, rows * H);
    ok(hipGetLastError());
    D::hc_expand(dx.p, dm.p, dy.p, split.p, dsf.p + 1, rows, nullptr, 1);
    std::vector<float> expected(nx), actual(nx);
    ok(hipMemcpy(expected.data(), split.p, nx * sizeof(float), hipMemcpyDeviceToHost));
    ok(hipMemcpy(sf.data(), dsf.p, sf.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
    if (sf.front() != initial.front() || sf.back() != initial.back()) throw std::runtime_error("split flag guard");
    for (unsigned r = 0; r < rows; ++r)
        if (sf[r + 1] != (0x40U | (r == poisoned ? 1U : 0U))) throw std::runtime_error("split row attribution");
    Buffer<std::uint64_t> ready(1), gate(1);
    const std::uint64_t sequence = 1;
    ok(hipMemcpy(ready.p, &sequence, sizeof(sequence), hipMemcpyHostToDevice));
    const X::RxView none{};
    // Exchange row fold: the pair sum computed on the host (rank 0's partial first), read as one folded slot.
    std::vector<float> folded(np);
    strix::xport::fold_rows(strix::xport::RowFold::sum_f32, folded.data(), rank == 0 ? local.data() : peer.data(),
                            rank == 0 ? peer.data() : local.data(), np * sizeof(float));
    Buffer<float> df(np);
    ok(hipMemcpy(df.p, folded.data(), np * sizeof(float), hipMemcpyHostToDevice));
    for (unsigned fold = 0; fold < 2; ++fold) for (unsigned wait = 0; wait < 2; ++wait) for (unsigned form = 0; form < 2; ++form) {
        ok(hipMemset(gate.p, 0, sizeof(sequence)));
        const float* payload = fold == 0 ? dp.p : df.p;
        const float* dlp = fold == 0 ? dl.p : nullptr;
        const X::RxView view = wait == 0 ? none : X::RxView{payload, ready.p, sequence, gate.p};
        const float* remote = wait == 0 ? payload : nullptr;
        ok(hipMemcpy(dff.p, initial.data(), initial.size() * sizeof(unsigned), hipMemcpyHostToDevice));
        if (form == 0) X::post_expand(dx.p, dm.p, dlp, remote, view, rank, fused.p, dff.p + 1, rows, nullptr, 1);
        else {
            X::hc_bracket(dx.p, dm.p, bracket.p, rows, nullptr);
            X::post_expand_bracket(bracket.p, dm.p, dlp, remote, view, rank, fused.p, dff.p + 1, rows, nullptr, 1);
        }
        ok(hipMemcpy(actual.data(), fused.p, nx * sizeof(float), hipMemcpyDeviceToHost));
        ok(hipMemcpy(ff.data(), dff.p, ff.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), nx * sizeof(float)) != 0 || sf != ff)
            throw std::runtime_error("fused/split output bits or per-row flags differ");
    }
}
// Host fold == device sum on 1e6 rows x 64 pairs of raw bit patterns (every exponent, subnormals, signed zeros,
// infinities, cancellation, overflow, ties). NaN results must be NaN on both sides (payload is not compared).
void fold_equals_device() {
    const std::size_t n = std::size_t{1000000} * 64;
    std::vector<float> a(n), b(n), hs(n), ds(n);
    std::uint64_t z = 0x9e3779b97f4a7c15ULL;
    auto word = [](std::uint32_t u) {
        float v;
        std::memcpy(&v, &u, 4);
        return v;
    };
    for (std::size_t i = 0; i < n; ++i) {
        z ^= z << 13U;
        z ^= z >> 7U;
        z ^= z << 17U;
        std::uint32_t ua = static_cast<std::uint32_t>(z), ub = static_cast<std::uint32_t>(z >> 32U);
        const std::uint32_t ea = (ua >> 23U) & 0xffU;
        switch (i % 16) {
        case 1: ub = (ub & 0x807fffffU) | (ua & 0x7f800000U); break;                       // same exponent
        case 2: ub = ua ^ 0x80000000U; break;                                              // exact cancellation
        case 3: ua &= 0x807fffffU; ub &= 0x807fffffU; break;                               // subnormals
        case 4: ua &= 0x80000000U; ub &= 0x80000000U; break;                               // signed zeros
        case 5: ua = (ua & 0x80000000U) | 0x7f7fffffU; ub = (ub & 0x80000000U) | 0x7f7ffff0U; break;  // overflow
        case 6: ub = (ub & 0x807fffffU) | ((ea > 24U ? ea - 24U : 0U) << 23U); break;      // sticky bits / ties
        default: break;
        }
        a[i] = word(ua);
        b[i] = word(ub);
    }
    strix::xport::fold_rows(strix::xport::RowFold::sum_f32, hs.data(), a.data(), b.data(), n * sizeof(float));
    Buffer<float> da(n), db(n), dy(n);
    ok(hipMemcpy(da.p, a.data(), n * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(db.p, b.data(), n * sizeof(float), hipMemcpyHostToDevice));
    sum_rank_order<<<static_cast<unsigned>((n + 255) / 256), 256>>>(da.p, db.p, dy.p, 0, static_cast<unsigned>(n));
    ok(hipGetLastError());
    ok(hipMemcpy(ds.data(), dy.p, n * sizeof(float), hipMemcpyDeviceToHost));
    std::size_t bad = 0, nans = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const bool hn = hs[i] != hs[i], dn = ds[i] != ds[i];
        if (hn || dn) {
            ++nans;
            if (hn != dn) ++bad;
        } else if (std::memcmp(&hs[i], &ds[i], 4) != 0) {
            ++bad;
        }
    }
    std::printf("row fold sum_f32: host == device on %zu pairs (1e6 rows x 64), %zu NaN results, %zu differ\n", n, nans, bad);
    if (bad != 0) throw std::runtime_error("row fold: host sum differs from the device sum");
}
// Fused packed post_expand / post_expand_bracket vs unfused enqueue_peer_sum + D::hc_expand, bitwise.
// Covers i8b64 (including subnormal scale 0x000108d5 / code 124 and sum overflow to Inf), i4b64, bf16,
// both rank orientations, in-kernel wait vs stream-waited, bracket vs plain, and folded i8b64.
void run_packed(strix::xport::ExchangeFormat fmt, unsigned rows, unsigned rank, unsigned poisoned, bool poison_x) {
    using F = strix::xport::ExchangeFormat;
    const std::size_t nx = static_cast<std::size_t>(rows) * C * H, np = static_cast<std::size_t>(rows) * H;
    const std::size_t wire_bytes = strix::xport::exchange_payload_bytes(fmt, rows, H);
    std::vector<float> x(nx), mix(static_cast<std::size_t>(rows) * M), local(np), peer(np);
    for (std::size_t i = 0; i < nx; ++i) x[i] = static_cast<float>(static_cast<int>(i % 71) - 35) * 0.031371F;
    for (std::size_t i = 0; i < np; ++i) {
        local[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.062731F;
        peer[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125117F;
    }
    for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < M; ++i)
        mix[static_cast<std::size_t>(r) * M + i] = static_cast<float>(i % 5 + 1) * 0.125231F;
    if (poisoned < rows) {
        if (poison_x) {
            x[static_cast<std::size_t>(poisoned) * C * H + 47] = std::numeric_limits<float>::infinity();
        } else {
            // Two finite operands whose widened sum overflows FP32 to +inf (exercises C1 flag from wire sum).
            const float big = 3.0e38F;
            local[static_cast<std::size_t>(poisoned) * H + 19] = big;
            peer[static_cast<std::size_t>(poisoned) * H + 19] = big;
        }
    }
    std::vector<std::byte> wire_local(wire_bytes), wire_peer(wire_bytes);
    (void)strix::xport::pack_exchange(fmt, local, wire_local);
    (void)strix::xport::pack_exchange(fmt, peer, wire_peer);
    if (fmt == F::i8b64 && poisoned == rows && rows > 0) {
        // Inject a subnormal-scale i8b64 group (scale word 0x000108d5, code 124) into group 0 of row 0.
        // Without fp-contract=off, code 124 decodes to 0x00010293 instead of 0x00010294.
        constexpr std::uint32_t kSubScale = 0x000108d5U;
        std::memcpy(wire_local.data(), &kSubScale, 4);
        wire_local[4] = static_cast<std::byte>(124);
        wire_local[5] = static_cast<std::byte>(0x84);  // -124
    }
    const auto& r0_host = rank == 0 ? wire_local : wire_peer;
    const auto& r1_host = rank == 0 ? wire_peer : wire_local;
    Buffer<float> dx(nx), dm(mix.size()), dy(np), split(nx), fused(nx), bracket(nx);
    Buffer<std::byte> dr0(wire_bytes), dr1(wire_bytes);
    std::vector<unsigned> initial(rows + 2, 0x40U), sf(rows + 2), ff(rows + 2);
    initial.front() = initial.back() = 0xa5a5U;
    Buffer<unsigned> dsf(initial.size()), dff(initial.size());
    ok(hipMemcpy(dx.p, x.data(), nx * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dm.p, mix.data(), mix.size() * sizeof(float), hipMemcpyHostToDevice));
    ok(hipMemcpy(dr0.p, r0_host.data(), wire_bytes, hipMemcpyHostToDevice));
    ok(hipMemcpy(dr1.p, r1_host.data(), wire_bytes, hipMemcpyHostToDevice));
    ok(hipMemcpy(dsf.p, initial.data(), initial.size() * sizeof(unsigned), hipMemcpyHostToDevice));
    strix::xport::hip::PeerSumArgs args;
    args.rank0 = dr0.p;
    args.rank1 = dr1.p;
    args.out = dy.p;
    args.elems = np;
    ok(strix::xport::hip::enqueue_peer_sum(fmt, nullptr, args));
    D::hc_expand(dx.p, dm.p, dy.p, split.p, dsf.p + 1, rows, nullptr, 1);
    std::vector<float> expected(nx), actual(nx);
    ok(hipMemcpy(expected.data(), split.p, nx * sizeof(float), hipMemcpyDeviceToHost));
    ok(hipMemcpy(sf.data(), dsf.p, sf.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
    if (sf.front() != initial.front() || sf.back() != initial.back()) throw std::runtime_error("packed split flag guard");
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned want = 0x40U | (r == poisoned ? 1U : 0U);
        if (sf[r + 1] != want) throw std::runtime_error("packed split row attribution");
    }
    Buffer<std::uint64_t> ready(1), gate(1);
    const std::uint64_t sequence = 1;
    ok(hipMemcpy(ready.p, &sequence, sizeof(sequence), hipMemcpyHostToDevice));
    const X::RxView none{};
    for (unsigned wait = 0; wait < 2; ++wait) for (unsigned form = 0; form < 2; ++form) {
        ok(hipMemset(gate.p, 0, sizeof(sequence)));
        const X::RxView view = wait == 0 ? none : X::RxView{rank == 0 ? dr1.p : dr0.p, ready.p, sequence, gate.p};
        ok(hipMemcpy(dff.p, initial.data(), initial.size() * sizeof(unsigned), hipMemcpyHostToDevice));
        if (form == 0) X::post_expand_packed(fmt, dx.p, dm.p, dr0.p, dr1.p, view, fused.p, dff.p + 1, rows, nullptr, 1);
        else {
            X::hc_bracket(dx.p, dm.p, bracket.p, rows, nullptr);
            X::post_expand_packed_bracket(fmt, bracket.p, dm.p, dr0.p, dr1.p, view, fused.p, dff.p + 1, rows, nullptr, 1);
        }
        ok(hipMemcpy(actual.data(), fused.p, nx * sizeof(float), hipMemcpyDeviceToHost));
        ok(hipMemcpy(ff.data(), dff.p, ff.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), nx * sizeof(float)) != 0 || sf != ff)
            throw std::runtime_error(std::string("packed fused/split mismatch for ") + strix::xport::exchange_format_name(fmt));
    }
    if (fmt == F::i8b64) {
        std::vector<float> folded(np);
        strix::xport::fold_rows(strix::xport::RowFold::sum_i8b64_to_f32, folded.data(),
                                r0_host.data(), r1_host.data(), strix::xport::RowFoldShape{np, 0});
        Buffer<float> df(np);
        ok(hipMemcpy(df.p, folded.data(), np * sizeof(float), hipMemcpyHostToDevice));
        for (unsigned wait = 0; wait < 2; ++wait) {
            ok(hipMemset(gate.p, 0, sizeof(sequence)));
            const X::RxView view = wait == 0 ? none : X::RxView{df.p, ready.p, sequence, gate.p};
            const float* peer_p = wait == 0 ? df.p : nullptr;
            ok(hipMemcpy(dff.p, initial.data(), initial.size() * sizeof(unsigned), hipMemcpyHostToDevice));
            X::post_expand(dx.p, dm.p, nullptr, peer_p, view, rank, fused.p, dff.p + 1, rows, nullptr, 1);
            ok(hipMemcpy(actual.data(), fused.p, nx * sizeof(float), hipMemcpyDeviceToHost));
            ok(hipMemcpy(ff.data(), dff.p, ff.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
            if (std::memcmp(expected.data(), actual.data(), nx * sizeof(float)) != 0 || sf != ff)
                throw std::runtime_error("packed folded i8b64 mismatch vs split");
        }
    }
}
}  // namespace

int main() {
    try {
        for (unsigned rows = 1; rows <= 8; ++rows) for (unsigned rank = 0; rank < 2; ++rank)
            for (unsigned poisoned = 0; poisoned <= rows; ++poisoned) for (unsigned source = 0; source < 3; ++source)
                run(rows, rank, poisoned, source);
        for (const auto fmt : {strix::xport::ExchangeFormat::i8b64, strix::xport::ExchangeFormat::i4b64,
                               strix::xport::ExchangeFormat::bf16}) {
            for (unsigned rows : {1U, 2U, 4U, 8U}) for (unsigned rank = 0; rank < 2; ++rank) {
                run_packed(fmt, rows, rank, rows, false);          // clean (+ subnormal scale group for i8b64)
                run_packed(fmt, rows, rank, rows - 1U, true);      // poisoned X
                run_packed(fmt, rows, rank, 0U, false);            // overflow to +inf in rank_order_sum
            }
        }
        fold_equals_device();
        std::puts("post-exchange stride-1: all output bits and row flags match split (f32 + i8b64/i4b64/bf16)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "post-exchange stride-1 FAIL: %s\n", e.what());
        return 1;
    }
}
