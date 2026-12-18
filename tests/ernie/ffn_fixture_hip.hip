// ERNIE 5.5 Flash Preview ffn device-vs-host fixture.
//   strix-hip-ernie-ffn-fixture ffn MODEL_DIR LAYER ROWS [SMALL_ROWS]
// x = BF16 RMS-normed embedding rows of fixed tokens (the layer's post_attention_layernorm gain). Host: the public calls
// the engine's feed_forward makes (src/ernie/engine.cpp, private: its body is reproduced here with the public functions),
// under the chat contract (router-summed-scores, norm-routed-output, checkpoint-stores, soft-clip, route scale 1, every
// projection stored BF16 except the router planes). Device: FfnLayer::rows with ROWS rows, then row by row.
// Reports: expert ids / weights vs host (rows differing), the MXFP4 image of every touched expert bitwise vs the host
// decode, output bit mismatches and per-row relative RMS vs host, batch invariance (rows=ROWS vs rows=1) bitwise, and a
// SiTU kernel check on synthetic BF16 operands (device expf / tanhf vs the host std::exp / std::tanh).
#include "ffn_witness.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/bf16_reference.hpp"
#include "core/linear_reference.hpp"
#include "attn_core/declared_order_reference.hpp"
#include "ernie/hip/device_weights.hpp"
#include "ernie/hip/ffn_device.hpp"
#include "moe_core/route_wave_split.hpp"
#include "moe_core/latent_experts_reference.hpp"
#include "moe_core/reference.hpp"
#include "strix/ernie/engine.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/ernie/forward.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ernie = strix::ernie;
namespace dev = strix::ernie::device;
namespace wd = strix::core::weight_decode;
namespace m = strix::ernie::data::moe;
using strix::model::nearest_float;

constexpr unsigned kHidden = 4096U;

bool ok(hipError_t status, const char* what) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(status));
    return false;
}
std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
std::size_t bit_mismatch(const float* a, const float* b, std::size_t n) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) bad += bits(a[i]) != bits(b[i]) ? 1U : 0U;
    return bad;
}
double rel_rms(const float* a, const float* b, std::size_t n) {
    double d = 0, s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        d += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i]));
        s += double(b[i]) * double(b[i]);
    }
    return s > 0 ? std::sqrt(d / s) : std::sqrt(d);
}
float bf16(float v) { return strix::attn::group_indexer::bf16_round(v); }

// The host reference of one row: feed_forward's body with the public functions.
class HostFfn {
public:
    HostFfn(const ernie::CheckpointWeights& w, unsigned layer) : w_(w), layer_(layer), prefix_(ernie::target_layer_prefix(layer)) {
        shape_ = ernie::checkpoint_reference_shape();
        shape_.route.scale = 1.0F;  // chats ran multiply_fixed_gain = false
        shape_.contracts.norm_routed_output = true;
        shape_.contracts.checkpoint_stores = true;
        // The declared order (the host CLI's --order row-sweep) is the default here, as in the attention fixture.
        shape_.contracts.declared_order = std::getenv("ATTN_SEQUENTIAL") == nullptr;
    }
    void row(std::span<const float> input, std::vector<float>& out, std::vector<std::uint32_t>& ids, std::vector<float>& weights) {
        const auto& s = shape_;
        const auto activation = ernie::candidate_activation(ernie::CandidateActivation::soft_clip, shape_.contracts.declared_order);
        const auto activate = [&](float gate, float up) {
            const float value = activation(gate, up, nearest_float(m::activation_situ_beta), nearest_float(m::activation_situ_linear_beta));
            return bf16(value);
        };
        const auto glu = [&](const std::string& g, const std::string& u, const std::string& d, unsigned width,
                             std::span<const float> in, std::span<float> o) {
            std::vector<float> gv(width), uv(width);
            project(g, in, gv);
            project(u, in, uv);
            strix::moe::activate_glu_reference(gv, uv, gv, activate, [](float v) { return v; });
            project(d, gv, o);
        };
        out.assign(kHidden, 0.0F);
        if (!ernie::layer_has_moe(layer_)) {
            glu(prefix_ + "mlp.gate_proj.weight", prefix_ + "mlp.up_proj.weight", prefix_ + "mlp.down_proj.weight", s.dense_width, input, out);
            return;
        }
        const auto p = prefix_ + "block_sparse_moe.";
        std::vector<float> select(s.route.experts), mix(s.route.experts);
        project(p + "gate.weight", input, select, false);
        project(p + "gate.weight_1", input, mix, false);
        auto gain = read(p + "gate.routed_scaling_factor_param", s.route.experts);
        ids.assign(s.route.top_k, 0U);
        weights.assign(s.route.top_k, 0.0F);
        struct StdRouteMath {
            static float exp(float v) { return std::exp(v); }
        };
        struct DeclaredRouteMath {
            static float exp(float v) { return strix::numeric::declared_exp(v); }
        };
        const auto bias = read(p + "e_score_correction_bias", s.route.experts);
        if (s.contracts.declared_order)
            strix::moe::route_split_logits_ref<DeclaredRouteMath>(s.route, select, mix, bias, gain, ids, weights,
                                                                  nearest_float(m::router_renorm_floor));
        else
            strix::moe::route_split_logits_ref<StdRouteMath>(s.route, select, mix, bias, gain, ids, weights,
                                                             nearest_float(m::router_renorm_floor));
        const auto project_expert = [&](unsigned id, strix::moe::ExpertProjection kind, std::span<const float> value, std::span<float> o) {
            const auto e = p + "experts." + std::to_string(id) + ".";
            if (kind == strix::moe::ExpertProjection::gate_up) {
                project(e + "w1.weight", value, o.first(s.expert_width));
                project(e + "w3.weight", value, o.subspan(s.expert_width));
            } else {
                project(e + "w2.weight", value, o);
            }
        };
        const float eps = nearest_float(strix::ernie::data::attention::rms_norm_eps);
        strix::moe_core::latent_experts_reference(input, read(p + "latent_norm.weight", s.latent_width), eps,
            [&](auto in, auto o) { project(p + "fc1_latent_proj.weight", in, o); },
            [&](auto in, auto o) {
                strix::moe::combine_routed_reference(s.expert_width, in, ids, weights, project_expert, activate,
                                                     [](float v) { return v; }, o);
                strix::core::round_bf16_reference(o);
            },
            [&](auto in, auto o) { project(p + "fc2_latent_proj.weight", in, o); },
            [&](auto in, auto o) {
                const auto sh = p + "shared_experts.";
                glu(sh + "w1.weight", sh + "w3.weight", sh + "w2.weight", s.expert_width, in, o);
            },
            out, strix::moe_core::LatentNormSite::routed_output,
            s.contracts.declared_order ? strix::attn::ReferenceOrder::declared : strix::attn::ReferenceOrder::sequential);
        strix::core::round_bf16_reference(out);
    }

private:
    std::vector<float> read(const std::string& name, std::size_t count) const {
        std::vector<float> v(count);
        w_.read(name, v, 0);
        return v;
    }
    const std::vector<float>& matrix(const std::string& name, std::size_t count) {
        if (const auto it = cache_.find(name); it != cache_.end()) return it->second;
        if (name.find(".experts.") != std::string::npos && ++experts_cached_ > 24U) {
            for (auto it = cache_.begin(); it != cache_.end();)
                it = it->first.find(".experts.") != std::string::npos ? cache_.erase(it) : std::next(it);
            experts_cached_ = 1U;
        }
        return cache_[name] = read(name, count);
    }
    void project(const std::string& name, std::span<const float> in, std::span<float> out, bool store = true) {
        const auto& weights = matrix(name, out.size() * in.size());
        if (shape_.contracts.declared_order) {  // the device row sweep's order
            for (std::size_t o = 0; o < out.size(); ++o)
                out[o] = strix::attn_core::declared_order::row_sweep_dot(weights.data() + o * in.size(), in.data(),
                                                                         static_cast<std::uint32_t>(in.size()));
        } else {
            strix::core::linear_reference(weights, in, out);
        }
        if (store) strix::core::round_bf16_reference(out);
    }
    const ernie::CheckpointWeights& w_;
    unsigned layer_;
    std::string prefix_;
    ernie::ReferenceShape shape_;
    std::map<std::string, std::vector<float>> cache_;
    unsigned experts_cached_ = 0;
};

// The chunk decoder of core/weight_decode.hpp over a device row image: out[o][i + k] = Chunk(row o, i).at(k).
__global__ void decode_image_kernel(const std::uint8_t* image, std::size_t row_bytes, unsigned inputs, unsigned outputs, float* out) {
    const std::size_t t = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const unsigned chunks = inputs / 16U;
    if (t >= std::size_t{outputs} * chunks) return;
    const unsigned o = static_cast<unsigned>(t / chunks), i = static_cast<unsigned>(t % chunks) * 16U;
    const wd::Chunk<wd::Format::mxfp4_b32> c(image + std::size_t{o} * row_bytes, i);
    for (unsigned k = 0; k < 16U; ++k) out[std::size_t{o} * inputs + i + k] = c.at(k);
}

// The device router (summed sigmoids through declared_exp) against the host route_split_logits_ref on the same Math: ids
// equal, weights bitwise equal, on random planes, coarse planes (ties at the cut) and constant planes. The host row
// with std::exp (the incumbent route) is counted too, for information.
bool route_check() {
    std::mt19937 random(11U);
    constexpr unsigned rows = 600U, experts = 512U, top_k = 10U;
    std::vector<float> l1(std::size_t{rows} * experts), l2(l1.size()), bias(experts), gain(experts);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    for (auto& v : l1) v = normal(random);
    for (auto& v : l2) v = normal(random);
    for (unsigned e = 0; e < experts; ++e) {
        bias[e] = 0.05F * static_cast<float>(random() % 5U) - 0.1F;
        gain[e] = 0.5F + 0.001F * static_cast<float>(random() % 1000U);
    }
    for (unsigned r = 100; r < 200; ++r)  // coarse logits: many tied summed scores and keys at the cut
        for (unsigned e = 0; e < experts; ++e) {
            l1[std::size_t{r} * experts + e] = static_cast<float>(e % 5U) - 2.0F;
            l2[std::size_t{r} * experts + e] = static_cast<float>((e / 5U) % 3U) - 1.0F;
        }
    for (unsigned r = 200; r < 210; ++r)  // constant planes: every key tied
        for (unsigned e = 0; e < experts; ++e) l1[std::size_t{r} * experts + e] = l2[std::size_t{r} * experts + e] = 0.25F * static_cast<float>(r - 200U);
    float *d1 = nullptr, *d2 = nullptr, *db = nullptr, *dg = nullptr, *dw = nullptr;
    std::uint32_t* di = nullptr;
    if (!ok(hipMalloc(&d1, l1.size() * 4), "m") || !ok(hipMalloc(&d2, l1.size() * 4), "m") || !ok(hipMalloc(&db, experts * 4), "m") ||
        !ok(hipMalloc(&dg, experts * 4), "m") || !ok(hipMalloc(&dw, rows * top_k * 4), "m") || !ok(hipMalloc(&di, rows * top_k * 4), "m"))
        return false;
    if (!ok(hipMemcpy(d1, l1.data(), l1.size() * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    if (!ok(hipMemcpy(d2, l2.data(), l1.size() * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    if (!ok(hipMemcpy(db, bias.data(), experts * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    if (!ok(hipMemcpy(dg, gain.data(), experts * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    if (!ok(strix::moe_core::enqueue_route_wave_split_summed<dev::kFfnRoute, dev::RouteMath, true>(
                d1, d2, db, dg, nearest_float(m::router_renorm_floor), 1.0F, di, dw, rows, nullptr), "route kernel"))
        return false;
    if (!ok(hipDeviceSynchronize(), "hipDeviceSynchronize")) return false;
    std::vector<std::uint32_t> ids(std::size_t{rows} * top_k);
    std::vector<float> w(ids.size());
    if (!ok(hipMemcpy(ids.data(), di, ids.size() * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
    if (!ok(hipMemcpy(w.data(), dw, w.size() * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
    struct HostMath { static float exp(float v) { return strix::numeric::declared_exp(v); } };
    struct StdMath { static float exp(float v) { return std::exp(v); } };
    auto policy = ernie::checkpoint_reference_shape().route;
    policy.scale = 1.0F;
    std::size_t id_bad = 0, w_bad = 0, std_id_bad = 0, std_w_bad = 0;
    for (unsigned r = 0; r < rows; ++r) {
        std::vector<float> a(l1.begin() + std::ptrdiff_t{r} * experts, l1.begin() + std::ptrdiff_t{r + 1U} * experts);
        std::vector<float> b(l2.begin() + std::ptrdiff_t{r} * experts, l2.begin() + std::ptrdiff_t{r + 1U} * experts);
        auto g = gain;
        std::vector<std::uint32_t> hid(top_k);
        std::vector<float> hw(top_k);
        strix::moe::route_split_logits_ref<HostMath>(policy, a, b, bias, g, hid, hw,
                                                     nearest_float(m::router_renorm_floor));
        std::vector<unsigned> order(top_k);
        for (unsigned k = 0; k < top_k; ++k) order[k] = k;
        std::ranges::sort(order, {}, [&](unsigned k) { return hid[k]; });
        bool same = true, wsame = true;
        for (unsigned k = 0; k < top_k; ++k) {
            same = same && hid[order[k]] == ids[std::size_t{r} * top_k + k];
            wsame = wsame && bits(hw[order[k]]) == bits(w[std::size_t{r} * top_k + k]);
        }
        id_bad += same ? 0U : 1U;
        w_bad += wsame ? 0U : 1U;
        {
            std::vector<float> a2(l1.begin() + std::ptrdiff_t{r} * experts, l1.begin() + std::ptrdiff_t{r + 1U} * experts);
            std::vector<float> b2(l2.begin() + std::ptrdiff_t{r} * experts, l2.begin() + std::ptrdiff_t{r + 1U} * experts);
            auto g2 = gain;
            std::vector<std::uint32_t> sid(top_k);
            std::vector<float> sw(top_k);
            strix::moe::route_split_logits_ref<StdMath>(policy, a2, b2, bias, g2, sid, sw,
                                                        nearest_float(m::router_renorm_floor));
            std::vector<unsigned> o2(top_k);
            for (unsigned k = 0; k < top_k; ++k) o2[k] = k;
            std::ranges::sort(o2, {}, [&](unsigned k) { return sid[k]; });
            bool s1 = true, s2 = true;
            for (unsigned k = 0; k < top_k; ++k) {
                s1 = s1 && sid[o2[k]] == ids[std::size_t{r} * top_k + k];
                s2 = s2 && bits(sw[o2[k]]) == bits(w[std::size_t{r} * top_k + k]);
            }
            std_id_bad += s1 ? 0U : 1U;
            std_w_bad += s2 ? 0U : 1U;
        }
    }
    std::printf("ROUTE synthetic rows=%u ids_diff_rows=%zu weights_diff_rows=%zu (host std::exp route: ids %zu weights %zu rows differ) -> %s\n",
                rows, id_bad, w_bad, std_id_bad, std_w_bad, (id_bad == 0 && w_bad == 0) ? "PASS" : "FAIL");
    (void)hipFree(d1); (void)hipFree(d2); (void)hipFree(db); (void)hipFree(dg); (void)hipFree(dw); (void)hipFree(di);
    return id_bad == 0 && w_bad == 0;
}

bool situ_check() {
    constexpr std::size_t n = 1U << 18;
    std::mt19937 random(7U);
    std::uniform_real_distribution<float> dist(-40.0F, 40.0F);
    std::vector<float> g(n), u(n), host(n), got(n), host32(n), got32(n);
    const float beta = nearest_float(m::activation_situ_beta), linear_beta = nearest_float(m::activation_situ_linear_beta);
    for (std::size_t i = 0; i < n; ++i) {
        g[i] = bf16(dist(random));
        u[i] = bf16(dist(random));
        // The bound form: declared exp / tanh on both sides (FP32 bits and the BF16 store).
        host32[i] = strix::moe::SoftcappedSwiglu<strix::moe::declared_math::DeclaredGluMath>{beta, linear_beta}(g[i], u[i]);
        host[i] = bf16(host32[i]);
    }
    float *dg = nullptr, *du = nullptr, *da = nullptr;
    if (!ok(hipMalloc(&dg, n * 4), "m") || !ok(hipMalloc(&du, n * 4), "m") || !ok(hipMalloc(&da, n * 4), "m")) return false;
    if (!ok(hipMemcpy(dg, g.data(), n * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    if (!ok(hipMemcpy(du, u.data(), n * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    strix::ops::glu::launch_softcapped_swiglu<strix::moe::declared_math::DeclaredGluMath, strix::ops::glu::Round::none>(dg, du, n, beta, linear_beta, da, nullptr);
    if (!ok(hipDeviceSynchronize(), "hipDeviceSynchronize")) return false;
    if (!ok(hipMemcpy(got32.data(), da, n * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
    const std::size_t bad32 = bit_mismatch(got32.data(), host32.data(), n);
    strix::ops::glu::launch_softcapped_swiglu<strix::moe::declared_math::DeclaredGluMath, strix::ops::glu::Round::bf16>(dg, du, n, beta, linear_beta, da, nullptr);
    if (!ok(hipDeviceSynchronize(), "hipDeviceSynchronize")) return false;
    if (!ok(hipMemcpy(got.data(), da, n * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
    const std::size_t bad = bit_mismatch(got.data(), host.data(), n);
    std::size_t ulp1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto d = std::int64_t(bits(got[i]) >> 16U) - std::int64_t(bits(host[i]) >> 16U);
        if (bits(got[i]) != bits(host[i]) && (d == 1 || d == -1)) ++ulp1;
    }
    std::printf("SITU synthetic declared n=%zu f32_mismatch=%zu bf16_mismatch=%zu (1 bf16 ulp: %zu) rel_rms=%.3e -> %s\n", n, bad32, bad, ulp1,
                rel_rms(got.data(), host.data(), n), bad32 == 0U && bad == 0U ? "PASS" : "FAIL");
    (void)hipFree(dg);
    (void)hipFree(du);
    (void)hipFree(da);
    return bad32 == 0 && bad == 0;
}

bool ffn_case(const std::string& dir, unsigned layer, unsigned rows, unsigned small) {
    if (!rows) return false;
    ernie::CheckpointReadPolicy policy;
    policy.table_mxfp4 = true;  // the chats' decode policy
    dev::Weights weights(dir, policy);
    const auto prefix = ernie::target_layer_prefix(layer);
    std::vector<float> x(std::size_t{rows} * kHidden), gain(kHidden), e(kHidden);
    weights.host().read(prefix + "post_attention_layernorm.weight", gain, 0);
    const float eps = nearest_float(strix::ernie::data::attention::rms_norm_eps);
    for (unsigned r = 0; r < rows; ++r) {
        weights.host().read("model.embed_tokens.weight", e,
                           std::size_t{(100U + 9001U * r) % static_cast<unsigned>(strix::ernie::data::dims::vocab)} * kHidden);
        strix::core::rms_norm_bf16_reference(e, gain, eps);
        std::copy(e.begin(), e.end(), x.begin() + std::ptrdiff_t{r} * kHidden);
    }
    const auto t0 = std::chrono::steady_clock::now();
    // FFN_MAX_ROWS = the chunk size of rows() (default 16, the decode / draft chunk); FFN_EXPERT_TILE = 0 auto, 1 slot path, 4 / 8 / 16.
    const char* chunk_env = std::getenv("FFN_MAX_ROWS");
    const char* tile_env = std::getenv("FFN_EXPERT_TILE");
    dev::FfnScratch scratch(chunk_env != nullptr ? static_cast<unsigned>(std::atoi(chunk_env)) : 16U);  // rows of one chunk
    dev::FfnLayer ffn(weights, layer, scratch);
    if (tile_env != nullptr) ffn.set_expert_tile(static_cast<unsigned>(std::atoi(tile_env)));
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float *dx = nullptr, *dy = nullptr;
    if (!ok(hipMalloc(&dx, x.size() * 4), "x") || !ok(hipMalloc(&dy, x.size() * 4), "y")) return false;
    if (!ok(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "hipMemcpy")) return false;
    std::vector<float> batch(x.size()), single(x.size());
    const auto run = [&](unsigned first, unsigned count, ernie_fixture::Routes& routes) {
        const auto offset = std::size_t{first} * kHidden;
        return ok(ffn.rows_observed(dx + offset, count, dy + offset, nullptr, [&](unsigned n) {
            if (const auto status = ffn.fetch_route(nullptr); status != hipSuccess) return status;
            const auto entries = ernie::layer_has_moe(layer) ? std::size_t{n} * dev::kFfnTopK : 0U;
            return routes.append(ffn.last_ids(), ffn.last_weights(), entries) ? hipSuccess : hipErrorInvalidValue;
        }), "observed FFN rows");
    };
    ernie_fixture::Routes routes;
    const auto t1 = std::chrono::steady_clock::now();
    if (!run(0U, rows, routes)) return false;
    const double rows_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    if (!ok(hipMemcpy(batch.data(), dy, batch.size() * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
    const auto& batch_ids = routes.ids;
    const auto& batch_w = routes.weights;
    std::size_t single_route_diff = 0;
    for (unsigned r = 0; r < rows; ++r) {
        if (!ok(hipMemset(dy, 0, x.size() * 4), "hipMemset")) return false;
        ernie_fixture::Routes one;
        if (!run(r, 1U, one)) return false;
        if (!ok(hipMemcpy(single.data() + std::size_t{r} * kHidden, dy + std::size_t{r} * kHidden, kHidden * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
        if (ernie::layer_has_moe(layer) && !routes.matches(one, std::size_t{r} * dev::kFfnTopK)) ++single_route_diff;
    }
    std::size_t invariance = bit_mismatch(single.data(), batch.data(), batch.size());
    // The first `small` rows as their own batch (the 5-row case of the same process) equal the rows of the large batch.
    if (small != 0U && small < rows) {
        if (!ok(hipMemset(dy, 0, x.size() * 4), "hipMemset")) return false;
        ernie_fixture::Routes prefix_routes;
        if (!run(0U, small, prefix_routes)) return false;
        std::vector<float> part(std::size_t{small} * kHidden);
        if (!ok(hipMemcpy(part.data(), dy, part.size() * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
        const bool same_route = routes.matches(prefix_routes, 0U);
        if (!same_route) ++single_route_diff;
        const auto bad = bit_mismatch(part.data(), batch.data(), part.size());
        std::printf("batch %u vs first %u rows of batch %u: output mismatch %zu, route %s\n", small, small, rows, bad,
                    same_route ? "equal" : "DIFFERENT");
        invariance += bad;
    }

    // Device time per FFN layer call (host wall clock around rows() + a device sync; the same inputs every call, so the
    // route is fixed). Median and minimum of 25 calls after 3 warm-ups, 1 row (decode) and `rows` rows.
    for (const unsigned n : {1U, 16U, 64U, 256U, 1024U, 2048U, rows}) {
        if (n > rows) continue;
        std::vector<double> ms;
        for (unsigned i = 0; i < 28U; ++i) {
            const auto a = std::chrono::steady_clock::now();
            if (!ok(ffn.rows(dx, n, dy, nullptr), "rows timing") || !ok(hipDeviceSynchronize(), "timing sync")) return false;
            if (i >= 3U) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::ranges::sort(ms);
        std::printf("TIMING ffn layer=%u rows=%u ms_median=%.3f ms_min=%.3f\n", layer, n, ms[ms.size() / 2U], ms.front());
        if (n == rows) break;
    }

    if (std::getenv("FFN_TIMING_ONLY") != nullptr) {  // device arms only: no host reference (A/B timing tickets)
        std::uint64_t quick = 1469598103934665603ULL;
        for (const float v : batch) quick = (quick ^ bits(v)) * 1099511628211ULL;
        std::printf("DIGEST ffn layer=%u rows=%u out_fnv=%016llx (timing only)\n", layer, rows, static_cast<unsigned long long>(quick));
        (void)hipFree(dx);
        (void)hipFree(dy);
        return invariance == 0 && single_route_diff == 0;
    }

    HostFfn host(weights.host(), layer);
    std::vector<float> ref(x.size()), row_out;
    std::vector<std::uint32_t> host_ids, touched;
    std::vector<float> host_w;
    double worst = 0;
    std::size_t out_bad = 0, id_row_diff = 0, w_diff = 0;
    std::string per_row;
    for (unsigned r = 0; r < rows; ++r) {
        host.row(std::span<const float>(x).subspan(std::size_t{r} * kHidden, kHidden), row_out, host_ids, host_w);
        std::copy(row_out.begin(), row_out.end(), ref.begin() + std::ptrdiff_t{r} * kHidden);
        if (ernie::layer_has_moe(layer)) {
            if (host_ids.size() != dev::kFfnTopK || host_w.size() != dev::kFfnTopK) return false;
            std::vector<unsigned> order(host_ids.size());
            for (unsigned k = 0; k < order.size(); ++k) order[k] = k;
            std::ranges::sort(order, {}, [&](unsigned k) { return host_ids[k]; });
            bool same = true, wsame = true;
            for (unsigned k = 0; k < order.size(); ++k) {
                same = same && host_ids[order[k]] == batch_ids[std::size_t{r} * dev::kFfnTopK + k];
                wsame = wsame && bits(host_w[order[k]]) == bits(batch_w[std::size_t{r} * dev::kFfnTopK + k]);
                touched.push_back(host_ids[order[k]]);
            }
            id_row_diff += same ? 0U : 1U;
            w_diff += wsame ? 0U : 1U;
        }
        const double rr = rel_rms(batch.data() + std::size_t{r} * kHidden, ref.data() + std::size_t{r} * kHidden, kHidden);
        if (!std::isfinite(rr)) return false;
        worst = std::max(worst, rr);
        out_bad += bit_mismatch(batch.data() + std::size_t{r} * kHidden, ref.data() + std::size_t{r} * kHidden, kHidden);
        char buf[32];
        std::snprintf(buf, sizeof buf, " %.2e", rr);
        per_row += buf;
    }
    std::ranges::sort(touched);
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
    std::size_t image_bad = 0, image_total = 0;
    for (const auto id : touched) {
        for (const char* w : {"w1", "w3", "w2"}) {
            const auto name = prefix + "block_sparse_moe.experts." + std::to_string(id) + "." + w + ".weight";
            const auto& mat = weights.matrix(name);
            std::vector<float> hostw(std::size_t{mat.view.inputs} * mat.view.outputs);
            weights.host().read(name, hostw, 0);
            float* decoded = nullptr;
            if (!ok(hipMalloc(&decoded, hostw.size() * 4), "decoded")) return false;
            const std::size_t items = std::size_t{mat.view.outputs} * (mat.view.inputs / 16U);
            hipLaunchKernelGGL(decode_image_kernel, dim3(static_cast<unsigned>((items + 255U) / 256U)), dim3(256), 0, nullptr,
                               mat.view.data, mat.view.row_bytes, mat.view.inputs, mat.view.outputs, decoded);
            std::vector<float> devw(hostw.size());
            if (!ok(hipMemcpy(devw.data(), decoded, hostw.size() * 4, hipMemcpyDeviceToHost), "hipMemcpy")) return false;
            (void)hipFree(decoded);
            image_bad += bit_mismatch(devw.data(), hostw.data(), hostw.size());
            image_total += hostw.size();
        }
    }
    std::uint64_t digest = 1469598103934665603ULL;
    for (const float v : batch) digest = (digest ^ bits(v)) * 1099511628211ULL;
    std::printf("DIGEST ffn layer=%u rows=%u out_fnv=%016llx\n", layer, rows, static_cast<unsigned long long>(digest));
    const bool pass = ernie_fixture::FfnWitness{
        id_row_diff, w_diff, single_route_diff, image_bad, out_bad, invariance, worst}.pass();
    std::printf("RESULT ffn layer=%u rows=%u moe=%d ids_diff_rows=%zu weights_diff_rows=%zu single_vs_batch_route_diff=%zu "
                "mxfp4_image_mismatch=%zu/%zu (experts %zu) out_bit_mismatch=%zu/%zu rel_rms_max=%.3e per_row:%s "
                "batch_invariance_mismatch=%zu load_s=%.1f scratch_MB=%.1f weights_MB=%.0f observed_rows_ms=%.1f bitwise -> %s\n",
                layer, rows, int(ernie::layer_has_moe(layer)), id_row_diff, w_diff, single_route_diff, image_bad, image_total,
                touched.size(), out_bad, ref.size(), worst, per_row.c_str(), invariance, load_s,
                double(ffn.device_bytes() + scratch.bytes()) / 1048576.0, double(weights.device_bytes()) / 1048576.0, rows_ms,
                pass ? "PASS" : "CHECK");
    (void)hipFree(dx);
    (void)hipFree(dy);
    return pass;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || std::string(argv[1]) != "ffn") {
        std::fprintf(stderr, "usage: %s ffn MODEL_DIR LAYER ROWS\n", argv[0]);
        return 2;
    }
    try {
        if (!situ_check() || !route_check()) return 1;
        return ffn_case(argv[2], static_cast<unsigned>(std::atoi(argv[3])), static_cast<unsigned>(std::atoi(argv[4])),
                        argc > 5 ? static_cast<unsigned>(std::atoi(argv[5])) : 0U) ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR %s\n", ex.what());
        return 1;
    }
}
