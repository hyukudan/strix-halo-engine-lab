// ERNIE 5.5 Flash Preview attention device-vs-host fixture (real checkpoint tensors, rank-0 copy).
//   strix-hip-ernie-attention-fixture attn MODEL_DIR LAYER ROWS
//       Inputs: ROWS consecutive positions from 0; row r = the BF16-rounded RMS norm (unit gain) of the embedding row of a
//       fixed pseudo-random token (token = (r * 7919 + 100) % 200000). Host: ernie::attention_reference row by row with the
//       chat contract set (checkpoint-attention, kv-no-head-norm, vha-swap, checkpoint-stores) and the CLI's projection
//       semantics (decoded weights, ascending FMA dot, BF16 store after every projection but the routers). Device:
//       AttentionLayer::rows once with ROWS rows, then (after reset()) row by row. Per row: relative RMS and max abs of
//       the batch output vs the host, the bitwise mismatch count vs the host, and the bitwise mismatch count of the
//       batch output vs the row-by-row output (batch invariance). ROWS may pass 128 (the rows then run in chunks of
//       ATTN_CHUNK rows, default 128; HCA layers close a compressor group every 128 positions). When ROWS > 128 the
//       batch is run a second time in chunks of ATTN_CHUNK2 rows (default 100: a group straddles the chunks, so the
//       carry ring is read) and that output is also compared bitwise with the host (bitwise_vs_host_total sums both).
//   strix-hip-ernie-attention-fixture idx MODEL_DIR LAYER TOTAL TEST FULL
//       MLA selection indexer beyond the dense window (TOTAL > 2176 positions of the same inputs, the last TEST rows run as
//       one call). Compared with the host indexer (select_indexed_rows_reference + the key chain, declared-order
//       projections): every stored index key row (bitwise), the selected list of each of the TEST rows in the prefill and
//       the decode head-weight forms (ids and count), and with FULL=1 (prefill pass) the attention context of the TEST rows
//       from the device's own query and cache rows over the host list in the declared order. FULL=0 fills the prefix with
//       index keys only (long TOTAL).
//   strix-hip-ernie-attention-fixture synth
//       Synthetic host-vs-device cases of the shared pieces added for this layer: dense_decode attend_sink (Dim 512 group
//       64 / kv 1, and the padded Dim 768 form; the window + pooled key list), the compressor pool, FoldedHeadMix, Bf16RoundedSigmoidProduct, StridedCopy and the plain
//       (unweighted, FP32) per-head RMS rows.
#include "attn_core/hybrid_reference.hpp"
#include "ernie/hip/attention_device.hpp"

#include "attn_core/declared_order_reference.hpp"
#include "attn_core/window_pool_keys.hpp"
#include "attn_core/layer_reference_common.hpp"
#include "attn_core/rotary_reference.hpp"
#include "attn_core/selected_latent_layer_reference.hpp"
#include "attn_core/value_head_mix_reference.hpp"
#include "core/bf16_reference.hpp"
#include "core/linear_reference.hpp"
#include "strix/attn/head_rms_reference.hpp"
#include "strix/ernie/attention.hpp"
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/inventory.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ernie = strix::ernie;
namespace dev = strix::ernie::device;
using strix::exec::Phase;
namespace rt = strix::core::row_transforms;

constexpr unsigned kHidden = 4096U;

bool ok(hipError_t status, const char* what) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(status));
    return false;
}

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(std::size_t n) { (void)hipMalloc(&p, n * sizeof(T)); }
    Dev(const std::vector<T>& v) : Dev(v.size()) { (void)hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    ~Dev() { (void)hipFree(p); }
    std::vector<T> get(std::size_t n) const {
        std::vector<T> v(n);
        (void)hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost);
        return v;
    }
};

struct Diff {
    double rel = 0, max_abs = 0;
    std::size_t bitwise = 0;
};
Diff compare(std::span<const float> dev_v, std::span<const float> host_v) {
    Diff d;
    double num = 0, den = 0;
    for (std::size_t i = 0; i < dev_v.size(); ++i) {
        const double e = double(dev_v[i]) - double(host_v[i]);
        num += e * e;
        den += double(host_v[i]) * double(host_v[i]);
        d.max_abs = std::max(d.max_abs, std::fabs(e));
        std::uint32_t a, b;
        std::memcpy(&a, &dev_v[i], 4);
        std::memcpy(&b, &host_v[i], 4);
        d.bitwise += a != b;
    }
    d.rel = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
    return d;
}

// ---------------------------------------------------------------------------------------------------------- attn case
int attn_case(const std::string& dir, unsigned layer, unsigned rows) {
    ernie::Inventory inventory;
    if (const auto status = ernie::inspect_weights(dir, inventory); !status) {
        std::fprintf(stderr, "inventory: %s\n", status.detail.c_str());
        return 2;
    }
    const ernie::CheckpointWeights host_weights(inventory);
    auto shape = ernie::checkpoint_reference_shape();
    shape.contracts.checkpoint_attention = true;
    shape.contracts.checkpoint_stores = true;

    // Inputs.
    std::vector<float> x(std::size_t{rows} * kHidden);
    const std::vector<float> ones(kHidden, 1.0F);
    for (unsigned r = 0; r < rows; ++r) {
        auto row = std::span(x).subspan(std::size_t{r} * kHidden, kHidden);
        host_weights.read("model.embed_tokens.weight", row, std::size_t{(r * 7919U + 100U) % 200000U} * kHidden);
        strix::core::rms_norm_bf16_reference(row, ones, 1e-6F);
    }

    // Host reference (decoded matrices cached by name: the host decode is the same for every row).
    std::map<std::string, std::vector<float>> decoded;
    const auto decode = [&](std::string_view name, std::size_t count) -> const std::vector<float>& {
        auto it = decoded.find(std::string(name));
        if (it == decoded.end()) {
            std::vector<float> v(count);
            host_weights.read(name, v, 0);
            it = decoded.emplace(std::string(name), std::move(v)).first;
        }
        return it->second;
    };
    const ernie::ReferenceRead read = [&](std::string_view name, std::span<float> out, std::size_t first) {
        if (first == 0 && out.size() >= 65536U) std::ranges::copy(decode(name, out.size()), out.begin());
        else host_weights.read(name, out, first);
    };
    std::map<std::string, std::vector<std::vector<float>>> captured;  // ATTN_DEBUG: projection outputs per row
    unsigned current_row = 0;
    const bool debug = std::getenv("ATTN_DEBUG") != nullptr, isolate = std::getenv("ATTN_ISOLATE") != nullptr;
    shape.contracts.declared_order = std::getenv("ATTN_SEQUENTIAL") == nullptr;  // the declared order is the default here
    // Device.
    std::unique_ptr<dev::Weights> weights;
    std::unique_ptr<dev::AttentionLayer> att;
    const auto l0 = std::chrono::steady_clock::now();
    try {
        weights = std::make_unique<dev::Weights>(dir);
        att = std::make_unique<dev::AttentionLayer>(*weights, layer, rows);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "device construct: %s\n", e.what());
        return 2;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
    if (debug || isolate) att->enable_debug();
    const Dev<float> d_x(x);
    const Dev<float> d_batch(std::size_t{rows} * kHidden), d_rows(std::size_t{rows} * kHidden), d_batch2(std::size_t{rows} * kHidden);
    hipStream_t stream = nullptr;
    (void)hipStreamCreate(&stream);
    const auto env_rows = [](const char* name, unsigned fallback) {
        const char* v = std::getenv(name);
        const long n = v != nullptr ? std::strtol(v, nullptr, 10) : 0L;
        return n > 0 ? static_cast<unsigned>(n) : fallback;
    };
    const unsigned chunk = std::min(env_rows("ATTN_CHUNK", dev::AttentionLayer::kMaxRows), dev::AttentionLayer::kMaxRows);
    const unsigned chunk2 = std::min(env_rows("ATTN_CHUNK2", 100U), dev::AttentionLayer::kMaxRows);
    // All ROWS rows from position 0 in chunks of `step` rows (the object appends the rows to its own cache).
    const auto run_chunks = [&](const float* in, float* out, unsigned step) {
        for (unsigned first = 0; first < rows; first += step) {
            const unsigned n = std::min(step, rows - first);
            if (!ok(att->rows(in + std::size_t{first} * kHidden, n, first, Phase::prefill, out + std::size_t{first} * kHidden, stream), "chunk rows"))
                return false;
        }
        return ok(hipStreamSynchronize(stream), "sync");
    };
    if (isolate && rows > dev::AttentionLayer::kMaxRows) {
        std::fprintf(stderr, "ATTN_ISOLATE supports at most %u rows\n", dev::AttentionLayer::kMaxRows);
        return 2;
    }
    // ATTN_ISOLATE: the host projections return the device's own projection outputs (row by row), so that only the
    // arithmetic between the projections (norms, attention core, mix, gate) is compared; the inputs the host hands to
    // q_up / o_group / o_proj are compared with the device's snapshots of the same tensors.
    std::map<std::string, std::vector<float>> snaps;
    const auto fetch = [&](const char* name, std::size_t per_row) {
        const float* snap = att->snapshot(name);
        if (snap == nullptr) return;
        auto& v = snaps[name];
        v.resize(std::size_t{rows} * per_row);
        (void)hipMemcpy(v.data(), snap, v.size() * sizeof(float), hipMemcpyDeviceToHost);
    };
    std::vector<float> iso_out;
    if (isolate) {
        iso_out.resize(std::size_t{rows} * kHidden);
        const Dev<float> d_x0(x), d_o(std::size_t{rows} * kHidden);
        if (!run_chunks(d_x0.p, d_o.p, chunk)) return 2;
        att->reset();
        iso_out = d_o.get(iso_out.size());
        for (const char* nm : {"linear_q_down_proj.weight", "linear_q_up_proj.weight", "linear_kv_proj.weight", "linear_o_group_proj",
                               "gate_proj.weight", "q_a_proj.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight"}) {
            const std::size_t width = std::string_view(nm) == "linear_q_down_proj.weight" || std::string_view(nm) == "q_a_proj.weight" ? 1024U
                : std::string_view(nm) == "linear_q_up_proj.weight" ? 32768U : std::string_view(nm) == "linear_kv_proj.weight" ? 512U
                : std::string_view(nm) == "linear_o_group_proj" ? 8192U : std::string_view(nm) == "q_b_proj.weight" ? 16384U
                : std::string_view(nm) == "kv_a_proj_with_mqa.weight" ? 576U : (layer == 0 ? 8192U : 16384U);
            fetch(nm, width);
        }
        fetch("in:q_up", 1024U);
        fetch("in:o_group", 32768U);
        fetch("in:o_proj", layer == 0 ? 8192U : 16384U);
        fetch("q_attn", layer == 0 ? 32768U : 64U * 768U);
        fetch("ctx", layer == 0 ? 32768U : 64U * 768U);
    }
    std::map<std::string, std::vector<std::vector<float>>> host_in;  // inputs the host handed to the checked projections
    const ernie::ReferenceProject project = [&](const std::string& name, std::span<const float> in, std::span<float> out,
                                               unsigned groups) {
        const auto role_name = name.substr(name.find("self_attn.") + 10U);
        if (isolate) {
            const auto cut = [&](const std::vector<float>& v) {
                std::copy_n(v.begin() + std::ptrdiff_t(std::size_t{current_row} * out.size()), out.size(), out.begin());
            };
            if (role_name == "o_proj.weight") std::copy_n(iso_out.begin() + std::ptrdiff_t(std::size_t{current_row} * kHidden), out.size(), out.begin());
            else cut(snaps.at(role_name));
            auto& held = host_in[role_name];
            held.resize(current_row + 1U);
            held[current_row].assign(in.begin(), in.end());
        } else if (shape.contracts.declared_order) {  // the device row sweep's order (the host CLI's --order row-sweep)
            const auto matrix = decode(name, out.size() * (in.size() / groups));
            const std::size_t gi = in.size() / groups, go = out.size() / groups;
            for (std::size_t g = 0; g < groups; ++g)
                for (std::size_t o = 0; o < go; ++o)
                    out[g * go + o] = strix::attn_core::declared_order::row_sweep_dot(
                        matrix.data() + (g * go + o) * gi, in.data() + g * gi, static_cast<std::uint32_t>(gi));
            strix::core::round_bf16_reference(out);
        } else {
            strix::core::grouped_linear_reference(decode(name, out.size() * (in.size() / groups)), in, out, groups);
            strix::core::round_bf16_reference(out);  // checkpoint-stores: every projection but the router planes
        }
        if (debug) {
            const auto role = name.substr(name.find("self_attn.") + 10U);
            auto& rows_of = captured[role];
            rows_of.resize(current_row + 1U);
            rows_of[current_row].assign(out.begin(), out.end());
        }
    };
    ernie::AttentionHistory history(rows);
    std::vector<float> host(std::size_t{rows} * kHidden);
    const auto h0 = std::chrono::steady_clock::now();
    for (unsigned r = 0; r < rows; ++r) {
        current_row = r;
        const auto out = ernie::attention_reference(layer, shape, read, std::span<const float>(x).subspan(std::size_t{r} * kHidden, kHidden),
                                                   history, project, {}, true);
        std::copy(out.begin(), out.end(), host.begin() + std::ptrdiff_t(std::size_t{r} * kHidden));
    }
    const double host_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();

    if (!run_chunks(d_x.p, d_batch.p, chunk)) return 2;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 1; ++rep) {
        att->reset();
        if (!run_chunks(d_x.p, d_batch.p, chunk)) return 2;
    }
    const double batch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (debug)
        for (const auto& [role, per_row] : captured) {
            const float* snap = att->snapshot(role);
            if (snap == nullptr) continue;
            const std::size_t width = per_row[0].size();
            std::vector<float> got(std::size_t{rows} * width);
            (void)hipMemcpy(got.data(), snap, got.size() * sizeof(float), hipMemcpyDeviceToHost);
            double worst_rel = 0;
            std::size_t mism = 0, first_bad = rows;
            for (unsigned r = 0; r < rows; ++r) {
                const auto d = compare(std::span<const float>(got).subspan(std::size_t{r} * width, width), per_row[r]);
                if (d.rel > worst_rel) worst_rel = d.rel;
                if (d.bitwise != 0 && first_bad == rows) first_bad = r;
                mism += d.bitwise;
            }
            std::printf("DEBUG %s width=%zu rows=%u worst_row_rel_rms=%.3e bitwise_mismatch=%zu first_row_with_mismatch=%zu\n",
                        role.c_str(), width, rows, worst_rel, mism, first_bad);
        }
    std::size_t iso_bitwise = 0;
    if (isolate) {
        const auto cmp_in = [&](const char* role, const char* snap_name) {
            const auto& held = host_in.at(role);
            const auto& dv = snaps.at(snap_name);
            const std::size_t width = held[0].size();
            std::size_t mism = 0;
            double worst = 0;
            for (unsigned r = 0; r < rows; ++r) {
                const auto d = compare(std::span<const float>(dv).subspan(std::size_t{r} * width, width), held[r]);
                mism += d.bitwise;
                worst = std::max(worst, d.rel);
            }
            std::printf("ISO input_of=%s width=%zu rows=%u bitwise_mismatch=%zu worst_rel_rms=%.3e\n", role, width, rows, mism, worst);
            iso_bitwise += mism;
            if (mism != 0 && width == 32768U) {  // HCA heads: where do the mismatches sit (rope columns are 448..511 of a head)
                std::size_t rope = 0, nope = 0, first = width;
                for (unsigned r = 0; r < rows; ++r)
                    for (std::size_t c = 0; c < width; ++c)
                        if (std::memcmp(&dv[std::size_t{r} * width + c], &held[r][c], sizeof(float)) != 0) {
                            (c % 512U >= 448U ? rope : nope) += 1;
                            if (first == width) first = c;
                        }
                std::printf("ISO   o_group mismatches: rope_columns=%zu other_columns=%zu first_column=%zu\n", rope, nope, first);
            }
        };
        cmp_in(layer == 0 ? "linear_q_up_proj.weight" : "q_b_proj.weight", "in:q_up");
        if (layer == 0) cmp_in("linear_o_group_proj", "in:o_group");
        cmp_in("o_proj.weight", "in:o_proj");
        // The attention core alone, from the device's own query and cache rows, in the declared order on the host.
        const bool is_mla = ernie::layer_is_mla(layer);
        const unsigned dim = is_mla ? 768U : 512U, live = is_mla ? 576U : 512U, out_w = 512U;
        const float scale = 1.0F / std::sqrt(static_cast<float>(is_mla ? 256U : 512U));
        std::vector<float> sink(64U);
        host_weights.read(ernie::target_layer_prefix(layer) + "self_attn." + (is_mla ? "core_attention.softmax_offset" : "core_attention.attn_sink"), sink, 0);
        std::vector<std::uint16_t> cb(std::size_t{rows} * live);
        (void)hipMemcpy(cb.data(), att->debug_cache(), cb.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost);
        std::vector<float> cf(cb.size());
        for (std::size_t i = 0; i < cb.size(); ++i) cf[i] = strix::weight::scalar_float::u2f(std::uint32_t{cb[i]} << 16U);
        const auto& qa = snaps.at("q_attn");
        const auto& cx = snaps.at("ctx");
        std::size_t mism = 0, total = 0;
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned h = 0; h < 64U; ++h) {
                const std::size_t at = (std::size_t{r} * 64U + h) * dim;
                const auto qh = std::span<const float>(qa).subspan(at, live);
                std::vector<float> want(out_w);
                strix::attn_core::declared_order::sink_head(
                    want, r + 1U, sink[h], scale,
                    [&](std::size_t k) { return strix::attn_core::declared_order::lane_tree_dot(qh, std::span<const float>(cf).subspan(k * live, live), dim); },
                    [&](std::size_t k) { return std::span<const float>(cf).subspan(k * live, out_w); });
                for (unsigned d = 0; d < out_w; ++d) mism += std::memcmp(&want[d], &cx[at + d], sizeof(float)) != 0;
                total += out_w;
            }
        std::printf("ISO attention_core live_columns=%zu bitwise_mismatch=%zu\n", total, mism);
        iso_bitwise += mism;
        if (layer == 0) {  // query and key rows after norm + rope + BF16, host declared order from the device projection outputs
            namespace da = ernie::data::attention;
            const strix::attn::HybridYarn yarn{static_cast<double>(da::rope_scaling::original_max_position_embeddings),
                                               da::rope_scaling::factor, da::rope_scaling::beta_fast, da::rope_scaling::beta_slow};
            const float eps = static_cast<float>(da::rms_norm_eps);
            std::vector<float> kv_gain(512U);
            host_weights.read(ernie::target_layer_prefix(layer) + "self_attn.kv_layernorm.weight", kv_gain, 0);
            std::size_t mq = 0, mk = 0, mq_rope = 0;
            for (unsigned r = 0; r < rows; ++r) {
                const strix::attn_core::RotaryReferenceRow rope(64U, r, da::compress_rope_theta, &yarn);
                std::vector<float> q(snaps.at("linear_q_up_proj.weight").begin() + std::ptrdiff_t{r} * 32768,
                                     snaps.at("linear_q_up_proj.weight").begin() + std::ptrdiff_t{r + 1U} * 32768);
                strix::attn_core::order_head_rms_reference(strix::attn::ReferenceOrder::declared, q, 512U, eps);
                rope.apply(q, 512U);
                strix::core::round_bf16_reference(q);
                for (std::size_t c = 0; c < q.size(); ++c)
                    if (std::memcmp(&q[c], &qa[std::size_t{r} * 32768 + c], sizeof(float)) != 0) { ++mq; mq_rope += c % 512U >= 448U; }
                std::vector<float> kv(snaps.at("linear_kv_proj.weight").begin() + std::ptrdiff_t{r} * 512,
                                      snaps.at("linear_kv_proj.weight").begin() + std::ptrdiff_t{r + 1U} * 512);
                strix::attn_core::order_rms_norm_bf16_reference(strix::attn::ReferenceOrder::declared, kv, kv_gain, eps);
                rope.apply(kv, 512U);
                strix::core::round_bf16_reference(kv);
                for (std::size_t c = 0; c < kv.size(); ++c) mk += std::memcmp(&kv[c], &cf[std::size_t{r} * 512 + c], sizeof(float)) != 0;
            }
            std::printf("ISO q_after_rope mismatches=%zu (rope columns %zu) k_row mismatches=%zu\n", mq, mq_rope, mk);
            iso_bitwise += mq + mk;
        }
        std::printf("RESULT attn-iso layer=%u rows=%u %s bitwise_total=%zu\n", layer, rows, iso_bitwise == 0 ? "PASS" : "FAIL", iso_bitwise);
    }
    att->reset();
    for (unsigned r = 0; r < rows; ++r)
        if (!ok(att->rows(d_x.p + std::size_t{r} * kHidden, 1, r, Phase::prefill, d_rows.p + std::size_t{r} * kHidden, stream), "row") ||
            !ok(hipStreamSynchronize(stream), "sync"))
            return 2;
    if (rows > dev::AttentionLayer::kMaxRows) {  // groups straddling the chunks
        att->reset();
        if (!run_chunks(d_x.p, d_batch2.p, chunk2)) return 2;
    }
    // Rejections.
    att->reset();
    const Dev<float> d_tmp(kHidden);
    const bool reject = att->rows(d_x.p, 1, 5, Phase::prefill, d_tmp.p, stream) == hipErrorInvalidValue &&
                        att->rows(d_x.p, dev::AttentionLayer::kMaxRows + 1U, 0, Phase::prefill, d_tmp.p, stream) == hipErrorNotSupported &&
                        att->rows(d_x.p, 1, 0, Phase::prefill, d_tmp.p, stream) == hipSuccess;
    (void)hipStreamSynchronize(stream);

    const auto batch = d_batch.get(host.size()), rowwise = d_rows.get(host.size());
    const auto batch2 = rows > dev::AttentionLayer::kMaxRows ? d_batch2.get(host.size()) : std::vector<float>{};
    bool pass = reject;
    double worst = 0;
    std::size_t invariance = 0, bitwise_total = 0;
    for (unsigned r = 0; r < rows; ++r) {
        const auto b = std::span<const float>(batch).subspan(std::size_t{r} * kHidden, kHidden);
        const auto w = std::span<const float>(rowwise).subspan(std::size_t{r} * kHidden, kHidden);
        const auto h = std::span<const float>(host).subspan(std::size_t{r} * kHidden, kHidden);
        const auto vs_host = compare(b, h), vs_rows = compare(b, w), rows_vs_host = compare(w, h);
        worst = std::max({worst, vs_host.rel, rows_vs_host.rel});
        invariance += vs_rows.bitwise;
        bitwise_total += vs_host.bitwise;
        if (!batch2.empty())
            bitwise_total += compare(std::span<const float>(batch2).subspan(std::size_t{r} * kHidden, kHidden), h).bitwise;
        std::printf("ROW attn layer=%u rows=%u row=%u rel_rms_batch_vs_host=%.3e rel_rms_rowwise_vs_host=%.3e max_abs=%.3e "
                    "bitwise_mismatch_vs_host=%zu batch_vs_rowwise_mismatch=%zu\n",
                    layer, rows, r, vs_host.rel, rows_vs_host.rel, vs_host.max_abs, vs_host.bitwise, vs_rows.bitwise);
    }
    pass = pass && worst <= 1e-4 && invariance == 0;
    std::printf("RESULT attn layer=%u rows=%u %s worst_rel_rms=%.3e batch_invariance_mismatch=%zu bitwise_vs_host_total=%zu "
                "reject_check=%s device_bytes=%zu weights_bytes=%zu load_s=%.2f host_s=%.2f batch_ms=%.2f\n",
                layer, rows, pass ? "PASS" : "FAIL", worst, invariance, bitwise_total, reject ? "ok" : "FAIL",
                att->device_bytes(), weights->device_bytes(), load_s, host_s, batch_ms);
    return pass ? 0 : 1;
}

// --------------------------------------------------------------------------------------------------------- synth case
std::vector<float> noise(std::size_t n, std::mt19937& rng, float scale, bool bf16 = false) {
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (auto& e : v) {
        e = dist(rng);
        if (bf16) e = strix::weight::scalar_float::bf16_round(e);
    }
    return v;
}

bool sink_case(unsigned dim, unsigned live, std::mt19937& rng) {
    namespace dd = strix::attn_core::dense_decode;
    constexpr unsigned heads = 64U, rows = 5U, pos0 = 11U;
    const unsigned keys = pos0 + rows;
    auto q = noise(std::size_t{rows} * heads * dim, rng, 0.7F, true);
    auto cache_f = noise(std::size_t{keys} * dim, rng, 0.9F, true);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned h = 0; h < heads; ++h)
            for (unsigned d = live; d < dim; ++d) q[(std::size_t{r} * heads + h) * dim + d] = 0.0F;
    for (unsigned k = 0; k < keys; ++k)
        for (unsigned d = live; d < dim; ++d) cache_f[std::size_t{k} * dim + d] = 0.0F;
    const auto sinks = noise(heads, rng, 1.5F);
    std::vector<std::uint16_t> cache(cache_f.size());
    for (std::size_t i = 0; i < cache.size(); ++i) cache[i] = strix::weight::scalar_float::bf16_encode(cache_f[i]);
    const float scale = 1.0F / std::sqrt(static_cast<float>(live));
    std::vector<float> expect(std::size_t{rows} * heads * dim);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned h = 0; h < heads; ++h) {
            const auto qh = std::span<const float>(q).subspan((std::size_t{r} * heads + h) * dim, dim);
            const auto out = std::span<float>(expect).subspan((std::size_t{r} * heads + h) * dim, dim);
            // The declared order of the shared attend (attn_core/declared_order_reference.hpp), declared_exp.
            namespace dor = strix::attn_core::declared_order;
            const auto score_at = [&](std::size_t k) {
                return dor::lane_tree_dot(qh.first(live), std::span<const float>(cache_f).subspan(k * dim, live), dim);
            };
            const auto value_at = [&](std::size_t k) { return std::span<const float>(cache_f).subspan(k * dim, live); };
            dor::sink_head(out.first(live), pos0 + r + 1U, sinks[h], scale, score_at, value_at);
        }
    const Dev<float> dq(q), dsink(sinks), dctx(expect.size());
    const Dev<std::uint16_t> dcache(cache);
    const dd::Params p{rows, heads, 1U, dim, 0U, pos0, 1e-6F, scale, 0.0, false};
    if (dim == 512U) dd::attend_sink<512, dd::DeclaredExpMath>(p, dq.p, dq.p, dcache.p, dcache.p, dctx.p, dsink.p, nullptr);
    else dd::attend_sink<768, dd::DeclaredExpMath>(p, dq.p, dq.p, dcache.p, dcache.p, dctx.p, dsink.p, nullptr);
    if (!ok(hipDeviceSynchronize(), "attend_sink")) return false;
    const auto got = dctx.get(expect.size());
    if (dim == 768U && live == 576U) {
        std::vector<std::uint16_t> packed(std::size_t{keys} * live);
        for (unsigned k = 0; k < keys; ++k)
            std::copy_n(cache.data() + std::size_t{k} * dim, live, packed.data() + std::size_t{k} * live);
        const Dev<std::uint16_t> dpacked(packed);
        dd::attend_sink<768U, dd::DeclaredExpMath, 576U>(p, dq.p, dq.p, dpacked.p, dpacked.p, dctx.p, dsink.p, nullptr);
        if (!ok(hipDeviceSynchronize(), "attend_sink packed")) return false;
        const auto compact = dctx.get(expect.size());
        if (std::memcmp(compact.data(), got.data(), got.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "packed KV changed the padded sink attention bits\n");
            return false;
        }
    }
    // Compare the live columns (the padded form's tail holds the zero columns' own sums).
    double num = 0, den = 0;
    std::size_t bitwise = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
        if (i % dim < live) {
            num += double(got[i] - expect[i]) * double(got[i] - expect[i]);
            den += double(expect[i]) * double(expect[i]);
            bitwise += std::memcmp(&got[i], &expect[i], sizeof(float)) != 0;
        }
    const double rel = std::sqrt(num / den);
    std::printf("SYNTH attend_sink dim=%u live=%u declared_exp bitwise_mismatch=%zu rel_rms=%.3e %s\n", dim, live, bitwise, rel,
                bitwise == 0 ? "PASS" : "FAIL");
    // The incumbent default (library expf): same order, the exponential differs in the last bits only.
    const Dev<float> dctx2(expect.size());
    if (dim == 512U) dd::attend_sink<512>(p, dq.p, dq.p, dcache.p, dcache.p, dctx2.p, dsink.p, nullptr);
    else dd::attend_sink<768>(p, dq.p, dq.p, dcache.p, dcache.p, dctx2.p, dsink.p, nullptr);
    if (!ok(hipDeviceSynchronize(), "attend_sink expf")) return false;
    const auto got2 = dctx2.get(expect.size());
    double n2 = 0;
    for (std::size_t i = 0; i < got2.size(); ++i)
        if (i % dim < live) n2 += double(got2[i] - expect[i]) * double(got2[i] - expect[i]);
    std::printf("SYNTH attend_sink dim=%u default_expf rel_rms_vs_declared=%.3e\n", dim, std::sqrt(n2 / den));
    return bitwise == 0;
}

// Compressor pool (attn_core/compressor_pool.hpp, R = 128 x dim 512) over windows of rows that split the groups (carry
// ring read), bitwise vs the declared host projected_ape_pool_reference.
bool pool_case(std::mt19937& rng) {
    namespace cp = strix::attn_core::compressor_pool;
    constexpr unsigned R = 128U, dim = 512U, total = 256U;
    const auto value = noise(std::size_t{total} * dim, rng, 1.3F, true), logit = noise(std::size_t{total} * dim, rng, 2.1F, true);
    const auto ape = noise(std::size_t{R} * dim, rng, 0.8F);
    const Dev<float> dv(value), dl(logit), dape(ape), dring_v(std::size_t{R} * dim), dring_l(std::size_t{R} * dim), dout(std::size_t{2U} * dim);
    std::size_t bad = 0, checked = 0;
    for (const auto [pos0, n] : {std::pair{0U, 100U}, std::pair{100U, 100U}, std::pair{200U, 56U}}) {
        const cp::PoolArgs a{dv.p + std::size_t{pos0} * dim, dl.p + std::size_t{pos0} * dim, dape.p, dring_v.p, dring_l.p, dout.p,
                             pos0, n, pos0 / R, dim};
        ok(cp::pool<R>(a, nullptr), "pool");
        ok(cp::carry_store<R>(a, nullptr), "carry store");
        ok(hipDeviceSynchronize(), "sync");
        const unsigned first = pos0 / R, closed = (pos0 + n) / R - first;
        const auto got = dout.get(std::size_t{closed} * dim);
        for (unsigned g = 0; g < closed; ++g) {
            const std::size_t at = std::size_t{(first + g) * R} * dim;
            std::vector<float> want(dim);
            strix::attn_core::projected_ape_pool_reference<R>(
                std::span<const float>(value).subspan(at, std::size_t{R - 1U} * dim), std::span<const float>(logit).subspan(at, std::size_t{R - 1U} * dim),
                std::span<const float>(value).subspan(at + std::size_t{R - 1U} * dim, dim), std::span<const float>(logit).subspan(at + std::size_t{R - 1U} * dim, dim),
                ape, want, strix::attn::ReferenceOrder::declared);
            bad += compare(std::span<const float>(got).subspan(std::size_t{g} * dim, dim), want).bitwise;
            checked += dim;
        }
    }
    std::printf("SYNTH compressor_pool groups=2 channels=%zu bitwise_mismatch=%zu %s\n", checked, bad, bad == 0 && checked == 2U * dim ? "PASS" : "FAIL");
    return bad == 0 && checked == 2U * dim;
}

// Window + pooled key list (window_pool::Keys through dense_decode attend_sink_keys, window 128, ratio 128): positions
// 253 .. 257 see 1 then 2 pooled rows; bitwise vs the declared sink_head over the same logical keys.
bool window_keys_case(std::mt19937& rng) {
    namespace dd = strix::attn_core::dense_decode;
    namespace dor = strix::attn_core::declared_order;
    constexpr unsigned dim = 512U, heads = 64U, rows = 5U, pos0 = 253U, pool_base = 262U, total_rows = pool_base + 2U;
    const strix::attn_core::window_pool::Keys keys{128U, 128U, pool_base};
    const auto q = noise(std::size_t{rows} * heads * dim, rng, 0.7F, true);
    const auto cache_f = noise(std::size_t{total_rows} * dim, rng, 0.9F, true);
    const auto sinks = noise(heads, rng, 1.5F);
    std::vector<std::uint16_t> cache(cache_f.size());
    for (std::size_t i = 0; i < cache.size(); ++i) cache[i] = strix::weight::scalar_float::bf16_encode(cache_f[i]);
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
    std::vector<float> expect(std::size_t{rows} * heads * dim);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned h = 0; h < heads; ++h) {
            const unsigned t = pos0 + r;
            const auto qh = std::span<const float>(q).subspan((std::size_t{r} * heads + h) * dim, dim);
            const auto row_at = [&](std::size_t k) { return std::span<const float>(cache_f).subspan(std::size_t{keys.slot(t, static_cast<unsigned>(k))} * dim, dim); };
            dor::sink_head(std::span<float>(expect).subspan((std::size_t{r} * heads + h) * dim, dim), std::size_t{keys.last(t)} + 1U, sinks[h], scale,
                           [&](std::size_t k) { return dor::lane_tree_dot(qh, row_at(k), dim); }, row_at);
        }
    const Dev<float> dq(q), dsink(sinks), dctx(expect.size());
    const Dev<std::uint16_t> dcache(cache);
    const dd::Params p{rows, heads, 1U, dim, 0U, pos0, 1e-6F, scale, 0.0, false};
    dd::attend_sink_keys<512, dd::DeclaredExpMath>(p, dq.p, dq.p, dcache.p, dcache.p, dctx.p, dsink.p, keys, nullptr);
    ok(hipDeviceSynchronize(), "attend_sink_keys");
    const auto dk = compare(dctx.get(expect.size()), expect);
    std::printf("SYNTH window_pool_keys rows=%u keys=%u..%u bitwise_mismatch=%zu rel_rms=%.3e %s\n", rows, keys.last(pos0) + 1U,
                keys.last(pos0 + rows - 1U) + 1U, dk.bitwise, dk.rel, dk.bitwise == 0 ? "PASS" : "FAIL");
    return dk.bitwise == 0;
}

int synth() {
    std::mt19937 rng(7);
    bool all = sink_case(512U, 512U, rng) && sink_case(768U, 512U, rng);
    // FoldedHeadMix vs the host apply (bitwise), Bf16RoundedSigmoidProduct vs the host (bitwise: declared exp both sides), StridedCopy.
    constexpr unsigned heads = 64U, width = 24U, rows = 3U;
    const auto values = noise(std::size_t{rows} * heads * width, rng, 1.0F, true);
    auto folded = noise(std::size_t{heads} * heads, rng, 0.2F, true);
    auto expect = values;
    for (unsigned r = 0; r < rows; ++r)
        strix::attn_core::apply_folded_value_head_mix_reference(
            std::span(expect).subspan(std::size_t{r} * heads * width, heads * width), heads, folded);
    const Dev<float> dv(values), df(folded), dm(values.size());
    ok(rt::elements(values.size(), rt::FoldedHeadMix{dv.p, df.p, dm.p, heads, width}, nullptr), "mix");
    ok(hipDeviceSynchronize(), "sync");
    const auto mixed = dm.get(values.size());
    const auto dmix = compare(mixed, expect);
    std::printf("SYNTH folded_head_mix bitwise_mismatch=%zu rel_rms=%.3e %s\n", dmix.bitwise, dmix.rel, dmix.bitwise == 0 ? "PASS" : "FAIL");
    all = all && dmix.bitwise == 0;

    const auto gate = noise(values.size(), rng, 2.0F, true);
    std::vector<float> sig(values.size());
    strix::core::sigmoid_product_reference(values, gate, sig, strix::core::SigmoidGatePrecision::bf16_sigmoid, true);
    const Dev<float> dg(gate), ds(values.size());
    ok(rt::elements(values.size(), rt::Bf16RoundedSigmoidProduct<rt::DeclaredSigmoidExp>{dv.p, dg.p, ds.p}, nullptr), "sigmoid");
    ok(hipDeviceSynchronize(), "sync");
    const auto dsig = compare(ds.get(values.size()), sig);
    std::printf("SYNTH bf16_rounded_sigmoid_product bitwise_mismatch=%zu of %zu rel_rms=%.3e %s\n", dsig.bitwise, sig.size(), dsig.rel,
                dsig.rel <= 1e-2 && dsig.bitwise * 100 <= sig.size() ? "PASS" : "FAIL");
    all = all && dsig.rel <= 1e-2 && dsig.bitwise * 100 <= sig.size();

    // StridedCopy: [rows][heads][width] -> [heads][rows][width] and back.
    const Dev<float> dt(values.size()), db(values.size());
    ok(rt::elements(values.size(), rt::StridedCopy{dv.p, dt.p, width, heads, std::size_t{heads} * width, width, width, std::size_t{rows} * width}, nullptr), "gather");
    ok(rt::elements(values.size(), rt::StridedCopy{dt.p, db.p, width, heads, width, std::size_t{rows} * width, std::size_t{heads} * width, width}, nullptr), "scatter");
    ok(hipDeviceSynchronize(), "sync");
    const auto t = dt.get(values.size()), b = db.get(values.size());
    bool perm = compare(b, values).bitwise == 0;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned h = 0; h < heads; ++h)
            perm = perm && t[(std::size_t{h} * rows + r) * width + 5U] == values[(std::size_t{r} * heads + h) * width + 5U];
    std::printf("SYNTH strided_copy %s\n", perm ? "PASS" : "FAIL");
    all = all && perm;

    // Plain per-head RMS rows (unweighted, FP32): bitwise vs the declared-order host norm; vs the sequential host (info).
    constexpr unsigned hw = 512U, hn = 4U * 64U;
    auto hv = noise(std::size_t{hn} * hw, rng, 1.3F);
    auto href = hv, hseq = hv;
    strix::attn_core::order_head_rms_reference(strix::attn::ReferenceOrder::declared, href, hw, 1e-6F);
    strix::attn::head_rms_reference(hseq, hw, 1e-6F);
    const Dev<float> dh(hv);
    ok(strix::ops::norm::enqueue_rms_bf16_rows_rounded_numerator<strix::ops::norm::Bf16DeclaredSqrtPlainTraits>(
           {dh.p, nullptr, dh.p, hn, hw, hw, hw}, 1e-6F, strix::ops::norm::RmsRowsReduction::parallel, nullptr), "plain rms");
    ok(hipDeviceSynchronize(), "sync");
    const auto hgot = dh.get(hv.size());
    const auto dr = compare(hgot, href);
    std::printf("SYNTH plain_head_rms bitwise_mismatch=%zu rel_rms=%.3e (sequential host rel_rms=%.3e) %s\n", dr.bitwise, dr.rel,
                compare(hgot, hseq).rel, dr.bitwise == 0 ? "PASS" : "FAIL");
    all = all && dr.bitwise == 0;
    // Gained BF16 norm rows (q lora 1024, kv latent 512, a row stride wider than the width): bitwise vs the declared host.
    for (const unsigned nw : {1024U, 512U}) {
        constexpr unsigned nr = 6U;
        const unsigned stride = nw + 64U;
        auto xv = noise(std::size_t{nr} * stride, rng, 1.7F, true);
        const auto gain_f = noise(nw, rng, 0.9F, true);
        std::vector<std::uint16_t> gain_b(nw);
        for (unsigned i = 0; i < nw; ++i) gain_b[i] = strix::weight::scalar_float::bf16_encode(gain_f[i]);
        std::vector<float> want(std::size_t{nr} * nw);
        for (unsigned r = 0; r < nr; ++r) {
            std::vector<float> row(xv.begin() + std::ptrdiff_t{r} * std::ptrdiff_t{stride}, xv.begin() + std::ptrdiff_t{r} * std::ptrdiff_t{stride} + std::ptrdiff_t{nw});
            strix::attn_core::order_rms_norm_bf16_reference(strix::attn::ReferenceOrder::declared, row, gain_f, 1e-6F);
            std::copy(row.begin(), row.end(), want.begin() + std::ptrdiff_t{r} * std::ptrdiff_t{nw});
        }
        const Dev<float> dx(xv), dy(want.size());
        const Dev<std::uint16_t> dgain(gain_b);
        ok(strix::ops::norm::enqueue_rms_bf16_rows<strix::ops::norm::Bf16DeclaredSqrtTraits>({dx.p, dgain.p, dy.p, nr, nw, stride, nw}, 1e-6F,
                                                   strix::ops::norm::RmsRowsReduction::parallel, nullptr), "gained rms");
        ok(hipDeviceSynchronize(), "sync");
        const auto dn = compare(dy.get(want.size()), want);
        std::printf("SYNTH rms_bf16_rows width=%u bitwise_mismatch=%zu rel_rms=%.3e %s\n", nw, dn.bitwise, dn.rel,
                    dn.bitwise == 0 ? "PASS" : "FAIL");
        all = all && dn.bitwise == 0;
    }
    // Residual-site / latent / head norms (one row): bitwise vs the declared host, and us per call, serial vs parallel tree.
    {
        namespace on = strix::ops::norm;
        for (const unsigned nw : {4096U, 1024U}) {
            auto xv = noise(nw, rng, 1.9F, true);
            const auto gain_f = noise(nw, rng, 0.9F, true);
            std::vector<std::uint16_t> gain_b(nw);
            for (unsigned i = 0; i < nw; ++i) gain_b[i] = strix::weight::scalar_float::bf16_encode(gain_f[i]);
            auto want = xv;
            strix::core::rms_norm_bf16_reference(want, gain_f, 1e-6F, true, strix::attn::ReferenceOrder::declared);
            const Dev<float> dx(xv), dy(nw);
            const Dev<std::uint16_t> dgain(gain_b);
            const on::Bf16RmsRows args{dx.p, dgain.p, dy.p, 1U, nw, nw, nw};
            using RoundedDeclared = on::DeclaredSqrtOf<on::Bf16RoundedNumeratorTraits>;
            ok(on::enqueue_rms_bf16_rows_rounded_numerator<RoundedDeclared>(args, 1e-6F, on::RmsRowsReduction::parallel, nullptr), "site norm");
            ok(hipDeviceSynchronize(), "sync");
            const auto dn = compare(dy.get(nw), want);
            double us[2] = {0, 0};
            for (int form = 0; form < 2; ++form) {
                const auto red = form == 0 ? on::RmsRowsReduction::serial_reference : on::RmsRowsReduction::parallel;
                hipEvent_t e0, e1;
                (void)hipEventCreate(&e0);
                (void)hipEventCreate(&e1);
                for (int w = 0; w < 5; ++w) (void)on::enqueue_rms_bf16_rows_rounded_numerator<RoundedDeclared>(args, 1e-6F, red, nullptr);
                (void)hipEventRecord(e0, nullptr);
                for (int it = 0; it < 200; ++it) (void)on::enqueue_rms_bf16_rows_rounded_numerator<RoundedDeclared>(args, 1e-6F, red, nullptr);
                (void)hipEventRecord(e1, nullptr);
                (void)hipEventSynchronize(e1);
                float ms = 0;
                (void)hipEventElapsedTime(&ms, e0, e1);
                us[form] = double(ms) * 1000.0 / 200.0;
            }
            std::printf("SYNTH site_norm width=%u declared_parallel bitwise_mismatch=%zu %s us_per_call serial=%.1f parallel=%.1f\n", nw, dn.bitwise,
                        dn.bitwise == 0 ? "PASS" : "FAIL", us[0], us[1]);
            all = all && dn.bitwise == 0;
        }
    }
    all = pool_case(rng) && all;
    all = window_keys_case(rng) && all;
    std::printf("RESULT synth %s\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}


// ----------------------------------------------------------------------------------------------------------- idx case
int idx_case(const std::string& dir, unsigned layer, unsigned total, unsigned test, bool full) {
    namespace da = ernie::data::attention;
    namespace ac = strix::attn_core;
    constexpr unsigned kDense = dev::idx::kDenseRows;
    if (!ernie::layer_is_mla(layer) || test == 0U || test > 128U || total <= test || total <= kDense) {
        std::fprintf(stderr, "idx: MLA layer, 0 < TEST <= 128, TOTAL > %u\n", kDense);
        return 2;
    }
    ernie::Inventory inventory;
    if (const auto status = ernie::inspect_weights(dir, inventory); !status) {
        std::fprintf(stderr, "inventory: %s\n", status.detail.c_str());
        return 2;
    }
    const ernie::CheckpointWeights host_weights(inventory);
    std::vector<float> x(std::size_t{total} * kHidden);
    const std::vector<float> ones(kHidden, 1.0F);
    for (unsigned r = 0; r < total; ++r) {
        auto row = std::span(x).subspan(std::size_t{r} * kHidden, kHidden);
        host_weights.read("model.embed_tokens.weight", row, std::size_t{(r * 7919U + 100U) % 200000U} * kHidden);
        strix::core::rms_norm_bf16_reference(row, ones, 1e-6F);
    }
    // Host: the declared-order projections of the attn case, with the tensors cached by name.
    const std::string prefix = ernie::target_layer_prefix(layer) + "self_attn.";
    std::map<std::string, std::vector<float>> decoded;
    const auto decode = [&](const std::string& name, std::size_t count) -> const std::vector<float>& {
        auto it = decoded.find(name);
        if (it == decoded.end()) {
            std::vector<float> v(count);
            host_weights.read(name, v, 0);
            it = decoded.emplace(name, std::move(v)).first;
        }
        return it->second;
    };
    struct HostW {
        const decltype(decode)& dec;
        const std::string& prefix;
        std::vector<float> tensor(std::string_view role, std::size_t count) const { return dec(prefix + std::string(role), count); }
        void linear(std::string_view role, std::span<const float> in, std::span<float> out, unsigned groups = 1) const {
            const std::size_t gi = in.size() / groups, go = out.size() / groups;
            const auto& matrix = dec(prefix + std::string(role), out.size() * gi);
            for (std::size_t g = 0; g < groups; ++g)
                for (std::size_t o = 0; o < go; ++o)
                    out[g * go + o] = ac::declared_order::row_sweep_dot(matrix.data() + (g * go + o) * gi, in.data() + g * gi,
                                                                        static_cast<std::uint32_t>(gi));
            strix::core::round_bf16_reference(out);
        }
    } hw{decode, prefix};
    const ac::SelectedLatentLayerRoles roles{
        "q_a_proj.weight", "q_a_layernorm.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight",
        "kv_b_proj.weight", "core_attention.indexer.wk.weight", "core_attention.indexer.k_norm.weight",
        "core_attention.indexer.k_norm.bias", "core_attention.indexer.wq_b.weight", "core_attention.indexer.weights_proj.weight",
        "core_attention.indexer.linear_gate.weight", "core_attention.indexer.flashindexer_bias", "core_attention.softmax_offset",
        // The checkpoint stores the two post-mix factors exchanged: the tensor named V expands, U contracts.
        "o_proj.weight", "gate_proj.weight", {"vha_postmix_V", "vha_postmix_U"}};
    const float index_eps = static_cast<float>(da::rms_norm_eps);
    const ac::SelectedLatentLayerShape lshape{
        {64U, static_cast<unsigned>(da::mla::kv_lora_rank), static_cast<unsigned>(da::mla::qk_nope_head_dim),
         static_cast<unsigned>(da::mla::qk_rope_head_dim), static_cast<unsigned>(da::mla::v_head_dim)},
        kHidden, 1024U, static_cast<unsigned>(da::vha_rank), static_cast<unsigned>(da::indexer::index_head_dim),
        static_cast<unsigned>(da::indexer::index_n_heads), static_cast<unsigned>(da::indexer::index_topk),
        static_cast<unsigned>(da::indexer::prefill_head_topk), static_cast<unsigned>(da::sliding_window), index_eps, index_eps,
        ac::StorePrecision::bf16, ac::HeadNorm::none, true, true, true, true, true, ac::FoldForm::folded,
        strix::core::SigmoidGatePrecision::bf16_sigmoid, strix::attn::ReferenceOrder::declared, 128U};
    const auto rope_at = [&](unsigned position) {
        return ac::RotaryReferenceRow(64U, position, static_cast<double>(da::rope_theta), nullptr);
    };
    const unsigned packed = lshape.packed_index_bytes();
    std::vector<std::uint8_t> entries(std::size_t{total} * packed);
    std::vector<std::vector<float>> host_keys(total, std::vector<float>(128U));
    {
        const auto gain = hw.tensor("core_attention.indexer.k_norm.weight", 128U);
        const auto bias = hw.tensor("core_attention.indexer.k_norm.bias", 128U);
        for (unsigned q = 0; q < total; ++q) {
            std::vector<float> key(128U);
            hw.linear("core_attention.indexer.wk.weight", std::span<const float>(x).subspan(std::size_t{q} * kHidden, kHidden), key, 1U);
            ac::index_layer_norm_reference(key, gain, bias, index_eps);
            ac::rotate_index_rows_reference(key, 128U, rope_at(q), true, true);
            const auto entry = ac::pack_index_fp4_reference(key);
            std::copy(entry.begin(), entry.end(), entries.begin() + std::ptrdiff_t(std::size_t{q} * packed));
            ac::unpack_index_fp4_reference(entry, host_keys[q]);
        }
    }
    std::vector<float> sink(64U);
    host_weights.read(prefix + "core_attention.softmax_offset", sink, 0);

    std::unique_ptr<dev::Weights> weights;
    std::unique_ptr<dev::AttentionLayer> att;
    try {
        weights = std::make_unique<dev::Weights>(dir);
        att = std::make_unique<dev::AttentionLayer>(*weights, layer, total);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "device construct: %s\n", e.what());
        return 2;
    }
    att->enable_debug();
    const Dev<float> d_x(x), d_out(std::size_t{128U} * kHidden);
    hipStream_t stream = nullptr;
    if (!ok(hipStreamCreate(&stream), "index witness stream")) return 2;
    std::size_t bad_total = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const bool prefill = pass == 0;
        att->reset();
        const auto phase = prefill ? Phase::prefill : Phase::verify;
        const unsigned lead = total - test;
        // A launch straddling the boundary leaves only the sparse tail in
        // the index and projection snapshots. The output covers both pieces.
        const unsigned first_sparse = std::max(lead, kDense);
        const unsigned sparse_rows = total - first_sparse;
        for (unsigned first = 0; first < lead; first += 128U) {
            const unsigned n = std::min(128U, lead - first);
            const float* in = d_x.p + std::size_t{first} * kHidden;
            const auto status = full ? att->rows(in, n, first, Phase::prefill, d_out.p, stream)
                                     : att->index_fill(in, n, first, stream);
            if (!ok(status, "fill")) return 2;
        }
        if (!ok(att->rows(d_x.p + std::size_t{lead} * kHidden, test, lead, phase, d_out.p, stream), "test rows") ||
            !ok(hipStreamSynchronize(stream), "sync"))
            return 2;
        // Index keys: every stored row.
        std::vector<float> keys(std::size_t{total} * 128U);
        if (!ok(hipMemcpy(keys.data(), att->debug_index_keys(), keys.size() * sizeof(float), hipMemcpyDeviceToHost), "index witness copy")) return 2;
        std::size_t key_bad = 0;
        for (unsigned q = 0; q < total; ++q)
            key_bad += compare(std::span<const float>(keys).subspan(std::size_t{q} * 128U, 128U), host_keys[q]).bitwise;
        std::vector<std::uint32_t> ids(std::size_t{128U} * dev::idx::kListMax), counts(128U);
        if (!ok(hipMemcpy(ids.data(), att->debug_index_ids(), ids.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "index witness copy")) return 2;
        if (!ok(hipMemcpy(counts.data(), att->debug_index_counts(), counts.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "index witness copy")) return 2;
        std::vector<float> qlora(std::size_t{sparse_rows} * 1024U);
        if (!ok(hipMemcpy(qlora.data(), att->snapshot("in:q_up"), qlora.size() * sizeof(float), hipMemcpyDeviceToHost), "index witness copy")) return 2;
        std::size_t list_bad = 0, list_total = 0;
        std::vector<std::vector<std::uint32_t>> lists(sparse_rows);
        for (unsigned t = 0; t < sparse_rows; ++t) {
            const unsigned p = first_sparse + t;
            const auto cur = std::span<const std::uint8_t>(entries).subspan(std::size_t{p} * packed, packed);
            lists[t] = ac::select_indexed_rows_reference(
                hw, roles, lshape, rope_at(p), std::span<const float>(x).subspan(std::size_t{p} * kHidden, kHidden),
                std::span<const float>(qlora).subspan(std::size_t{t} * 1024U, 1024U), p,
                std::span<const std::uint8_t>(entries).first(std::size_t{p} * packed), cur, prefill);
            bool same = lists[t].size() == counts[t];
            for (std::size_t i = 0; same && i < lists[t].size(); ++i) same = lists[t][i] == ids[std::size_t{t} * dev::idx::kListMax + i];
            list_bad += same ? 0U : 1U;
            list_total += lists[t].size();
        }
        std::printf("IDX pass=%s total=%u test_rows=%u key_rows=%u key_bitwise_mismatch=%zu list_rows_mismatch=%zu list_entries=%zu\n",
                    prefill ? "prefill" : "decode", total, sparse_rows, total, key_bad, list_bad, list_total);
        std::size_t attend_bad = 0;
        if (full) {
            constexpr unsigned dim = 768U, live = 576U, out_w = 512U;
            const float scale = 1.0F / std::sqrt(256.0F);
            std::vector<std::uint16_t> cb(std::size_t{total} * live);
            if (!ok(hipMemcpy(cb.data(), att->debug_cache(), cb.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost), "index witness copy")) return 2;
            std::vector<float> cf(cb.size());
            for (std::size_t i = 0; i < cb.size(); ++i) cf[i] = strix::weight::scalar_float::u2f(std::uint32_t{cb[i]} << 16U);
            std::vector<float> qa(std::size_t{sparse_rows} * 64U * dim), cx(qa.size());
            if (!ok(hipMemcpy(qa.data(), att->snapshot("q_attn"), qa.size() * sizeof(float), hipMemcpyDeviceToHost), "index witness copy")) return 2;
            if (!ok(hipMemcpy(cx.data(), att->snapshot("ctx"), cx.size() * sizeof(float), hipMemcpyDeviceToHost), "index witness copy")) return 2;
            std::size_t cols = 0;
            for (unsigned t = 0; t < sparse_rows; ++t)
                for (unsigned h = 0; h < 64U; ++h) {
                    const std::size_t at = (std::size_t{t} * 64U + h) * dim;
                    const auto qh = std::span<const float>(qa).subspan(at, live);
                    std::vector<float> want(out_w);
                    ac::declared_order::sink_head(
                        want, lists[t].size(), sink[h], scale,
                        [&](std::size_t k) {
                            return ac::declared_order::lane_tree_dot(
                                qh, std::span<const float>(cf).subspan(std::size_t{lists[t][k]} * live, live), dim);
                        },
                        [&](std::size_t k) { return std::span<const float>(cf).subspan(std::size_t{lists[t][k]} * live, out_w); });
                    for (unsigned d = 0; d < out_w; ++d) attend_bad += std::memcmp(&want[d], &cx[at + d], sizeof(float)) != 0;
                    cols += out_w;
                }
            std::printf("IDX attend_selected live_columns=%zu bitwise_mismatch=%zu\n", cols, attend_bad);
        }
        bad_total += key_bad + list_bad + attend_bad;
        if (full && !prefill) {
            // Discard the whole verify and replay the same inputs as serial
            // decode. Compare every output bit, including any dense head.
            std::vector<float> batched(std::size_t{test} * kHidden), serial(batched.size());
            const auto bytes = batched.size() * sizeof(float);
            if (!ok(hipMemcpy(batched.data(), d_out.p, bytes, hipMemcpyDeviceToHost), "verify output")) return 2;
            att->rewind(lead);
            for (unsigned r = 0; r < test; ++r) {
                const auto p = lead + r;
                if (!ok(att->rows(d_x.p + std::size_t{p} * kHidden, 1U, p, Phase::decode,
                                   d_out.p + std::size_t{r} * kHidden, stream), "serial decode")) return 2;
            }
            if (!ok(hipStreamSynchronize(stream), "serial sync") ||
                !ok(hipMemcpy(serial.data(), d_out.p, bytes, hipMemcpyDeviceToHost), "serial output")) return 2;
            const auto mismatch = compare(batched, serial).bitwise;
            std::printf("IDX verify_vs_serial_decode rows=%u bitwise_mismatch=%zu\n", test, mismatch);
            bad_total += mismatch;
        }
    }
    if (!ok(hipStreamDestroy(stream), "index witness stream destroy")) return 2;
    std::printf("IDX RESULT idx_bitwise_total=%zu %s\n", bad_total, bad_total == 0 ? "PASS" : "FAIL");
    return bad_total == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "synth") return synth();
        if (argc == 7 && std::string(argv[1]) == "idx")
            return idx_case(argv[2], unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4])),
                            unsigned(std::stoul(argv[5])), std::string(argv[6]) == "1");
        if (argc == 5 && std::string(argv[1]) == "attn") return attn_case(argv[2], unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4])));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    std::fprintf(stderr, "usage: %s attn MODEL_DIR LAYER ROWS | idx MODEL_DIR LAYER TOTAL TEST FULL | synth\n", argv[0]);
    return 2;
}
