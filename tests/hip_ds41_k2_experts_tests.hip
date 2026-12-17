// GPU test of the deepseek41 trellis routed experts (hip_ds41_k2_experts.hpp) on the shared trellis MoE family, DS41
// shape (H 5120, I 2304), 3 experts, 2 rows, top 2, random tiles and +-1 suh / svh, read through the pack loader, for
// three packs: every matrix K2 (the incumbent uniform kernels), every matrix K1 (uniform Bits = 1) and a per-(expert,
// matrix) K2+K1 mix (the descriptor form):
//   (1) two-rank form == single-node form, bitwise (rank partials placed in one array, same down finish);
//   (2) the same launch twice gives the same bits;
//   (3) single-node y vs a float64 CPU reference of the EXL3 linear (normalized 128-block Hadamards, mul1 codebook via
//       core::trellis::reference_bits) with the DS41 clamped SwiGLU: relative L2 error < 1e-2 (FP16 activations);
//   (4) the routed engine form (enqueue_routed: entries grouped per expert, raw unweighted slots) == the entry form,
//       bitwise: y from the raw slots with the finish's weighted sum order equals enqueue_k2_down_finish's y;
//   (5) a uniform layer through the descriptor instantiation (the K2 pack with desc forced) == its uniform kernels.
// Usage: strix-hip-ds41-k2-experts-tests [scratch dir]   (writes synthetic packs there, removes them at the end)
#include "strix/hip_ds41_k2_experts.hpp"

#include "core/trellis_codec.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k2 = strix::ds41::k2;

namespace {
#define HIP_OK(x) do { if ((x) != hipSuccess) { std::fprintf(stderr, "HIP error %s\n", #x); std::exit(2); } } while (0)

void write_pack(const std::filesystem::path& file, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& data,
                const std::vector<std::string>& meta) {
    std::string header = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        header += (i ? "," : "") + std::string("\"") + data[i].first + "\":{" + meta[i] + ",\"data_offsets\":[" + std::to_string(off) + "," +
                  std::to_string(off + data[i].second.size()) + "]}";
        off += data[i].second.size();
    }
    header += "}";
    while (header.size() % 8U != 0U) header += ' ';
    std::ofstream f(file, std::ios::binary);
    const std::uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(header.data(), static_cast<std::streamsize>(n));
    for (const auto& d : data) f.write(reinterpret_cast<const char*>(d.second.data()), static_cast<std::streamsize>(d.second.size()));
}

void fwht128(std::vector<double>& v) {  // normalized, per 128-block
    for (std::size_t b = 0; b < v.size(); b += 128)
        for (std::size_t h = 1; h < 128; h <<= 1)
            for (std::size_t i = b; i < b + 128; i += 2 * h)
                for (std::size_t j = i; j < i + h; ++j) {
                    const double a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
    for (auto& x : v) x /= std::sqrt(128.0);
}

double half_of(const std::vector<std::uint8_t>& b, std::size_t i) {
    std::uint16_t h;
    std::memcpy(&h, b.data() + 2 * i, 2);
    return static_cast<double>(static_cast<float>(__builtin_bit_cast(_Float16, h)));
}

// y = svh * H_O(Q^T H_I(suh * x)) in double.
std::vector<double> linear_ref(const std::vector<std::uint8_t>& t, int bits, const std::vector<std::uint8_t>& suh,
                               const std::vector<std::uint8_t>& svh, const std::vector<double>& x, unsigned in, unsigned out) {
    std::vector<double> u(in), acc(out, 0.0);
    for (unsigned k = 0; k < in; ++k) u[k] = x[k] * half_of(suh, k);
    fwht128(u);
    const auto* words = reinterpret_cast<const std::uint32_t*>(t.data());
    for (unsigned k = 0; k < in; ++k)
        for (unsigned n = 0; n < out; ++n)
            acc[n] += u[k] * static_cast<double>(static_cast<float>(
                __builtin_bit_cast(_Float16, strix::core::trellis::reference_bits(words, bits, out, k, n))));
    fwht128(acc);
    for (unsigned n = 0; n < out; ++n) acc[n] *= half_of(svh, n);
    return acc;
}

constexpr unsigned kExperts = 3, kRows = 2, kTopK = 2;

struct Case {
    const char* name;
    std::function<int(unsigned e, unsigned w)> bits;
    std::uint32_t uniform;  // expected LayerLayout::uniform_bits
};

bool run_case(const Case& cs, const std::filesystem::path& root, std::mt19937& rng) {
    const k2::Geometry g{5120, 2304, kExperts, 0};
    const auto dir = root / cs.name;
    std::filesystem::create_directories(dir);
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> data;
    std::vector<std::string> meta;
    std::vector<std::uint8_t> T[kExperts][3], SU[kExperts][3], SV[kExperts][3];
    auto signs = [&](unsigned n) {
        std::vector<std::uint8_t> v(2U * n);
        for (unsigned i = 0; i < n; ++i) { const std::uint16_t h = (rng() & 1U) ? 0x3C00 : 0xBC00; std::memcpy(v.data() + 2 * i, &h, 2); }
        return v;
    };
    for (unsigned e = 0; e < kExperts; ++e)
        for (unsigned w = 0; w < 3; ++w) {
            const unsigned in = w < 2 ? g.hidden : g.inter, out = w < 2 ? g.inter : g.hidden;
            const int bits = cs.bits(e, w);
            T[e][w].resize(std::size_t{in} * out * static_cast<unsigned>(bits) / 8U);
            for (auto& b : T[e][w]) b = static_cast<std::uint8_t>(rng() & 255U);
            SU[e][w] = signs(in);
            SV[e][w] = signs(out);
            const std::string name = k2::pack_name(0, e, static_cast<k2::Mat>(w));
            data.push_back({name + ".trellis", T[e][w]});
            meta.push_back("\"dtype\":\"I16\",\"shape\":[" + std::to_string(in / 16) + "," + std::to_string(out / 16) + "," +
                           std::to_string(16 * bits) + "]");
            data.push_back({name + ".suh", SU[e][w]});
            meta.push_back("\"dtype\":\"F16\",\"shape\":[" + std::to_string(in) + "]");
            data.push_back({name + ".svh", SV[e][w]});
            meta.push_back("\"dtype\":\"F16\",\"shape\":[" + std::to_string(out) + "]");
            data.push_back({name + ".mul1", {0x2D, 0xD1, 0xDC, 0x83}});
            meta.push_back("\"dtype\":\"I32\",\"shape\":[]");
        }
    write_pack(dir / "x.L0.c00.safetensors", data, meta);
    std::vector<float> x(std::size_t{kRows} * g.hidden);
    std::uniform_real_distribution<float> dist(-0.05F, 0.05F);
    for (auto& v : x) v = dist(rng);
    const std::int32_t ids[kRows * kTopK] = {2, 0, 1, 2};  // expert 2 twice: a routed chunk of two rows
    const float wts[kRows * kTopK] = {0.625F, 0.375F, 0.5F, 0.25F};
    const unsigned entries = kRows * kTopK;
    k2::Pack pack(dir, g);
    float *dx, *dw, *gu, *dn, *dy, *draw;
    std::int32_t* di;
    _Float16* dh;
    HIP_OK(hipMalloc(&dx, 4 * x.size()));
    HIP_OK(hipMalloc(&dw, sizeof(wts)));
    HIP_OK(hipMalloc(&di, sizeof(ids)));
    HIP_OK(hipMemcpy(dx, x.data(), 4 * x.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw, wts, sizeof(wts), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(di, ids, sizeof(ids), hipMemcpyHostToDevice));
    HIP_OK(hipMalloc(&gu, 4 * std::size_t{entries} * 2 * 16 * g.inter));
    HIP_OK(hipMalloc(&dh, 2 * std::size_t{entries} * g.inter));
    HIP_OK(hipMalloc(&dn, 4 * std::size_t{entries} * 4 * g.hidden));
    HIP_OK(hipMalloc(&dy, 4 * std::size_t{kRows} * g.hidden));
    HIP_OK(hipMalloc(&draw, 4 * std::size_t{entries} * g.hidden));
    const std::size_t ny = std::size_t{kRows} * g.hidden;
    auto download = [&](const float* d, std::size_t n) {
        std::vector<float> v(n);
        HIP_OK(hipMemcpy(v.data(), d, 4 * n, hipMemcpyDeviceToHost));
        return v;
    };
    auto run = [&](std::uint32_t ranks, bool force_desc) {
        HIP_OK(hipMemset(dn, 0xFF, 4 * std::size_t{entries} * 4 * g.hidden));
        k2::DeviceLayer last{};
        for (std::uint32_t r = 0; r < ranks; ++r) {
            auto L = k2::upload_layer(pack, 0, k2::rank_slice(g, r, ranks));
            if (force_desc) { L.bits = 0; L.tile_bytes = 0; }
            k2::DecodeView v{&L, kRows, kTopK, 10.0F, dx, di, dw, gu, dh, dn, dy};
            k2::enqueue_k2_experts(v, nullptr);
            HIP_OK(hipDeviceSynchronize());
            if (r + 1 < ranks) k2::free_layer(L); else last = L;
        }
        k2::DecodeView v{&last, kRows, kTopK, 10.0F, dx, di, dw, gu, dh, dn, dy};
        k2::enqueue_k2_down_finish(v, nullptr);  // any rank's layer: down svh is whole H on both
        HIP_OK(hipDeviceSynchronize());
        k2::free_layer(last);
        return download(dy, ny);
    };
    const auto y1 = run(1, false), y1b = run(1, false), y2 = run(2, false);
    const bool same_tp = std::memcmp(y1.data(), y2.data(), 4 * ny) == 0;
    const bool same_rerun = std::memcmp(y1.data(), y1b.data(), 4 * ny) == 0;
    bool same_desc = true;
    if (cs.uniform != 0U) {
        const auto yd = run(1, true);
        same_desc = std::memcmp(y1.data(), yd.data(), 4 * ny) == 0;
    }
    // Routed engine form: raw slots, then the finish's weighted sum order on the host (no contraction).
    bool same_routed = false;
    {
        auto L = k2::upload_layer(pack, 0, k2::rank_slice(g, 0, 1));
        const bool uniform_ok = L.bits == cs.uniform;
        const std::size_t ws = k2::routed_workspace_bytes(L, entries);
        void* dws = nullptr;
        HIP_OK(hipMalloc(&dws, ws));
        k2::RoutedView rv;
        rv.layer = &L;
        rv.rows = kRows;
        rv.top_k = kTopK;
        rv.swiglu_limit = 10.0F;
        rv.x = dx;
        rv.ids = reinterpret_cast<const std::uint32_t*>(di);
        rv.raw = draw;
        rv.workspace = dws;
        rv.workspace_bytes = ws;
        k2::enqueue_routed(rv, nullptr);
        HIP_OK(hipDeviceSynchronize());
        const auto raw = download(draw, std::size_t{entries} * g.hidden);
        std::vector<float> yr(ny, 0.0F);
        for (unsigned r = 0; r < kRows; ++r)
            for (unsigned n = 0; n < g.hidden; ++n) {
                float out = 0.0F;
                for (unsigned s = 0; s < kTopK; ++s) {
                    volatile float p = wts[r * kTopK + s] * raw[(std::size_t{r} * kTopK + s) * g.hidden + n];
                    out = out + p;
                }
                yr[std::size_t{r} * g.hidden + n] = out;
            }
        same_routed = uniform_ok && std::memcmp(yr.data(), y1.data(), 4 * ny) == 0;
        // Compare R1 slots before weighting, including the expert shared by both routed rows.
        k2::Experts single;
        single.load({dir, 0U, 1U, g, kTopK, 1U, false});
        HIP_OK(hipMemset(draw, 0xff, raw.size() * sizeof(float)));
        for (unsigned r = 0; r < kRows; ++r)
            single.enqueue(0U, dx + r * g.hidden, rv.ids + r * kTopK, draw + r * kTopK * g.hidden, 1U, 10.0F, nullptr);
        const auto actual = download(draw, raw.size());
        if (std::memcmp(raw.data(), actual.data(), raw.size() * sizeof(float))) {
            std::fprintf(stderr, "K2GPU R1 raw slot mismatch\n");
            same_routed = false;
        }
        HIP_OK(hipFree(dws));
        k2::free_layer(L);
    }
    // Mixed bank, uneven expert groups and a tail on every pass width.
    // Compare every unweighted slot before any cancellation in the combine.
    if (cs.uniform == 0U) {
        constexpr unsigned rows = 1031U;
        k2::Experts bank;
        bank.load({dir, 0U, 1U, g, kTopK, 64U, false});
        std::vector<float> input(std::size_t{rows} * g.hidden);
        for (auto& value : input) value = dist(rng);
        std::vector<std::uint32_t> routes(rows * kTopK);
        for (unsigned r = 0; r < rows; ++r) {
            routes[r * kTopK] = r % kExperts;
            routes[r * kTopK + 1U] = (r + 1U + r % 2U) % kExperts;
        }
        float *source, *slots;
        std::uint32_t* route;
        const auto count = input.size() * kTopK;
        HIP_OK(hipMalloc(&source, input.size() * sizeof(float)));
        HIP_OK(hipMalloc(&route, routes.size() * sizeof(*route)));
        HIP_OK(hipMalloc(&slots, count * sizeof(float)));
        HIP_OK(hipMemcpy(source, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(route, routes.data(), routes.size() * sizeof(*route), hipMemcpyHostToDevice));
        bank.enqueue(0U, source, route, slots, rows, 10.0F, nullptr);
        const auto reference = download(slots, count);
        for (unsigned width : {64U, 512U, 1024U}) {
            auto wide = bank.share_prefill(width == 64U ? 2048U : width, width == 64U ? 0U : UINT64_MAX, 0U);
            HIP_OK(hipMemset(slots, 0xff, count * sizeof(float)));
            wide.enqueue(0U, source, route, slots, rows, 10.0F, nullptr);
            const auto actual = download(slots, count);
            if (wide.max_rows() != width || std::memcmp(reference.data(), actual.data(), count * sizeof(float))) {
                std::fprintf(stderr, "K2GPU prefill mismatch requested=%u admitted=%u\n", width, wide.max_rows());
                same_routed = false;
            }
        }
        // A 2048-row allocation covers the whole uneven pass. Require the
        // scalar bypass to match bitwise and WMMA to repeat within the same plan.
        static_assert(k2::smaller_pass(2048U) == 1024U);
        auto tiled = bank.share_prefill(2048U, UINT64_MAX, 0U, true);
        const auto plan = k2::split_plan(g, k2::rank_slice(g, 0, 1));
        const auto saved = std::size_t{2048} * kTopK * sizeof(float) *
                           (2U * (plan.gate_splits - 1U) * g.inter + plan.down_splits * g.hidden);
        if (tiled.workspace_bytes() + saved != bank.prefill_share_bytes(2048U, 0U) ||
            tiled.workspace_bytes() != bank.prefill_share_bytes(2048U, 0U, true)) {
            std::fprintf(stderr, "K2GPU unsplit workspace mismatch\n");
            same_routed = false;
        }
        for (unsigned n : {15U, 16U, 23U, rows}) {
            const auto size = std::size_t{n} * kTopK * g.hidden;
            auto run_tiled = [&] {
                HIP_OK(hipMemset(slots, 0xff, size * sizeof(float)));
                tiled.enqueue(0U, source, route, slots, n, 10.0F, nullptr);
                return download(slots, size);
            };
            const auto actual = run_tiled();
            const auto repeat = run_tiled();
            double error = 0.0, energy = 0.0;
            for (std::size_t i = 0; i < size; ++i) {
                const double delta = static_cast<double>(actual[i]) - reference[i];
                error += delta * delta;
                energy += static_cast<double>(reference[i]) * reference[i];
            }
            const double relative = std::sqrt(error / energy);
            const bool identical = std::memcmp(reference.data(), actual.data(), size * sizeof(float)) == 0;
            if (tiled.max_rows() != 2048U || std::memcmp(actual.data(), repeat.data(), size * sizeof(float)) ||
                (n < 16U ? !identical : identical || !(relative < 1e-2))) {
                std::fprintf(stderr, "K2GPU WMMA mismatch rows=%u relative_l2=%.3e\n", n, relative);
                same_routed = false;
            }
        }
        HIP_OK(hipFree(source)); HIP_OK(hipFree(route)); HIP_OK(hipFree(slots));
    }
    std::vector<double> ref(ny, 0.0);
    for (unsigned r = 0; r < kRows; ++r) {
        const std::vector<double> xd(x.begin() + static_cast<std::ptrdiff_t>(r * g.hidden), x.begin() + static_cast<std::ptrdiff_t>((r + 1) * g.hidden));
        for (unsigned s = 0; s < kTopK; ++s) {
            const unsigned e = static_cast<unsigned>(ids[r * kTopK + s]);
            const auto gt = linear_ref(T[e][0], cs.bits(e, 0), SU[e][0], SV[e][0], xd, g.hidden, g.inter);
            const auto ut = linear_ref(T[e][1], cs.bits(e, 1), SU[e][1], SV[e][1], xd, g.hidden, g.inter);
            std::vector<double> hh(g.inter);
            for (unsigned i = 0; i < g.inter; ++i) {
                const double gg = std::min(gt[i], 10.0), uu = std::max(-10.0, std::min(ut[i], 10.0));
                hh[i] = gg / (1.0 + std::exp(-gg)) * uu;
            }
            const auto yd = linear_ref(T[e][2], cs.bits(e, 2), SU[e][2], SV[e][2], hh, g.inter, g.hidden);
            for (unsigned n = 0; n < g.hidden; ++n) ref[std::size_t{r} * g.hidden + n] += wts[r * kTopK + s] * yd[n];
        }
    }
    double num = 0, den = 0;
    for (std::size_t n = 0; n < ny; ++n) { num += (y1[n] - ref[n]) * (y1[n] - ref[n]); den += ref[n] * ref[n]; }
    const double rel = std::sqrt(num / den);
    HIP_OK(hipFree(dx)); HIP_OK(hipFree(dw)); HIP_OK(hipFree(di)); HIP_OK(hipFree(gu)); HIP_OK(hipFree(dh));
    HIP_OK(hipFree(dn)); HIP_OK(hipFree(dy)); HIP_OK(hipFree(draw));
    const bool ok = same_tp && same_rerun && same_desc && same_routed && rel < 1e-2;
    std::printf("K2GPU %-6s tp2_equals_single=%d rerun_equal=%d desc_equals_uniform=%d routed_equals_entries=%d rel_l2_vs_f64=%.3e %s\n",
                cs.name, same_tp ? 1 : 0, same_rerun ? 1 : 0, same_desc ? 1 : 0, same_routed ? 1 : 0, rel, ok ? "PASS" : "FAIL");
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const auto root = std::filesystem::path(argc > 1 ? argv[1] : std::filesystem::temp_directory_path().string()) / "strix-k2-gpu-test";
    std::filesystem::create_directories(root);
    std::mt19937 rng(77);
    const Case cases[] = {
        {"k2", [](unsigned, unsigned) { return 2; }, 2U},
        {"k1", [](unsigned, unsigned) { return 1; }, 1U},
        // w2 of every expert K2 (the allocator's priority), gate/up K1 on odd experts: every combination of a CTA's K.
        {"k21", [](unsigned e, unsigned w) { return w == 2U || (e % 2U) == 0U ? 2 : 1; }, 0U},
    };
    bool ok = true;
    for (const auto& cs : cases) ok = run_case(cs, root, rng) && ok;
    std::error_code ec;
    std::filesystem::remove_all(root, ec);  // the test's own synthetic packs
    std::puts(ok ? "K2GPU PASS" : "K2GPU FAIL");
    return ok ? 0 : 1;
}
