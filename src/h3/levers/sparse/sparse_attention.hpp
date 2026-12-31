#pragma once
// Runner hook of the sparse-attention lever (identity h3-attn-sparse-thr-v1, FAST-class, OFF by default; 1 node v1).
// One SparseAttention per sampling run on one stream; the block runner wraps it in a DeviceAttentionOp adapter:
//
//   sparse::SparseAttention sa(params);                    // tau (0.75), dense_calls (3), dense_layers (2), band (1)
//   sa.begin_run();                                        // start of every sampling run: model-call counter = 0
//   per model call (one DiT forward):
//     sa.begin_forward(P);                                 // P = rows before the target video (layout video start)
//     DeviceForward::run(..., adapter, ...)                // adapter::run(q, k, vt, pitch, rows, keys, split, out, s):
//                                                          //   split == false (refiner): the dense op, unchanged;
//                                                          //   split == true: sa.run(q, k, vt, pitch, rows, keys, out, s)
//     sa.end_forward(s);                                   // throws if any LUT contract violation was counted
//
// FBC reuse still validates block 0 (which can be sparse), but does not advance the dense window.
// Dense layers: layers < dense_layers plus Params::dense_layer_mask (e.g. layer_mask("39-42")).
// Calls are counted in order: DiT layer = index of the split call within the forward. Every call of this identity uses
// the lever cut 128 floor(S / 256) (two key blocks, canonical merge): dense calls (model call < dense_calls, layer <
// dense_layers, or a degenerate shape) run dense K1 at that cut; the other calls run the router (router.hpp) + the sparse
// K1 variant (attn_sparse.hpp). Q / K token-major [S][56][128] (row pitch 7168), V^T [56][128][vt_pitch], out [S][7168]
// bf16. Requires rows == keys (one node). Telemetry: calls, mean density, union inflation, per-layer density.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "h3/attn/attn.hpp"
#include "h3/levers/sparse/forward_state.hpp"
#include "h3/levers/sparse/attn_sparse.hpp"
#include "h3/levers/sparse/router.hpp"

namespace strix::h3::levers::sparse {

struct SparseTelemetry {
    std::uint64_t dense_calls = 0, sparse_calls = 0;
    double density_sum = 0.0;                    // over sparse calls
    unsigned long long union_sum = 0, parts_sum = 0;
    std::vector<double> layer_density;           // last forward, per layer (-1 = dense call)
    double mean_density() const { return sparse_calls ? density_sum / static_cast<double>(sparse_calls) : 0.0; }
};

class SparseAttention {
public:
    explicit SparseAttention(Params p = {}) : p_(p) {
        if (!(p.tau == p.tau)) throw std::invalid_argument("h3 sparse: tau NaN");
        begin_run();
    }
    SparseAttention(const SparseAttention&) = delete;
    SparseAttention& operator=(const SparseAttention&) = delete;
    const Params& params() const { return p_; }
    const SparseTelemetry& telemetry() const { return tele_; }
    void begin_run() {
        // Run boundary: previous work is drained. Complete the reset before any non-default stream reads it.
        state_.begin_run([&] {
            dev::check(hipMemset(lut_errors_.as<void>(), 0, sizeof(unsigned)), "memset");
            dev::check(hipStreamSynchronize(nullptr), "reset LUT errors");
        });
        pending_.clear();
        tele_ = SparseTelemetry{};
    }
    void begin_forward(std::uint32_t prefix_rows) {
        state_.begin_forward();
        P_ = prefix_rows;
        layer_ = 0;
        tele_.layer_density.clear();
        pending_.clear();
    }
    void queue_reports(LutReport* dst, std::size_t capacity, unsigned* errors, hipStream_t s) {
        if (pending_.size() > capacity) throw std::length_error("h3 sparse: report capacity");
        for (std::size_t i = 0; i < pending_.size(); i += kPage) {
            const auto bytes = std::min(kPage, pending_.size() - i) * sizeof(LutReport);
            dev::check(hipMemcpyAsync(dst + i, reports_[i / kPage].as<void>(), bytes, hipMemcpyDeviceToHost, s), "reports");
        }
        dev::check(hipMemcpyAsync(errors, lut_errors_.as<void>(), sizeof(*errors), hipMemcpyDeviceToHost, s), "copy");
    }
    void finish_reports(const LutReport* reports, unsigned errors, bool reused) {
        state_.end_forward(reused, !pending_.empty(), [&] { validate_reports(reports, errors); });
    }
    // Standalone callers have no block-stack record.
    void end_forward(hipStream_t s, bool reused = false) {
        state_.end_forward(reused, !pending_.empty(), [&] {
            host_.resize(pending_.size());
            unsigned errors = 0;
            queue_reports(host_.data(), host_.size(), &errors, s);
            dev::check(hipStreamSynchronize(s), "sync");
            validate_reports(host_.data(), errors);
        });
    }
    std::uint32_t model_call() const { return state_.model_call(); }

private:
    void validate_reports(const LutReport* reports, unsigned errors) {
        check_lut_errors(errors);
        for (std::size_t i = 0; i < pending_.size(); ++i) {
            const auto& r = reports[i];
            const double density = static_cast<double>(r.entries) / pending_[i].slots;
            ++tele_.sparse_calls;
            tele_.density_sum += density;
            tele_.union_sum += r.union_sum;
            tele_.parts_sum += r.parts_sum;
            tele_.layer_density[pending_[i].layer] = density;
        }
    }

public:
    void run(const std::uint16_t* q, const std::uint16_t* k, const std::uint16_t* vt, std::uint64_t vt_pitch, std::uint32_t rows, std::uint32_t keys,
        std::uint16_t* out, hipStream_t s, unsigned* bound_rows = nullptr) {
        if (!state_.active()) throw std::logic_error("h3 sparse: run outside begin_forward / end_forward");
        if (rows != keys) throw std::invalid_argument("h3 sparse: one node only (rows == keys)");
        const Geometry g = geometry(keys, P_);
        const std::uint32_t layer = layer_++;
        constexpr std::uint64_t W = static_cast<std::uint64_t>(kHeads) * kDim;
        const attn::Queries qq{q, kDim, W, rows, kHeads, kDim};
        if (!sparse_call(p_, g, model_call(), layer)) {
            const attn::KeyBlock blk{k, vt, kDim, W, kDim * vt_pitch, vt_pitch, keys};
            attn::launch_fused_single(qq, blk, attn::Output{out, nullptr, W, bound_rows}, s);
            ++tele_.dense_calls;
            tele_.layer_density.push_back(-1.0);
            return;
        }
        kc_.need(static_cast<std::size_t>(g.KT) * W * 2);
        qbar_.need(static_cast<std::size_t>(g.KT) * W * 4);
        st_.need(4U * W * 4);
        mv_.need(2U * W * 4);
        thr_.need(static_cast<std::size_t>(g.KT) * kHeads * 4);
        std::uint16_t* kc = kc_.as<std::uint16_t>();
        float* st = st_.as<float>();
        float* mean = mv_.as<float>();
        float* var = mean + W;
        const std::uint32_t jc = g.cut / kTile;
        launch_key_centroids(k, W, g, 0, jc, kc, s);
        launch_key_centroids(k + static_cast<std::size_t>(g.cut) * W, W, g, jc, g.KT, kc + static_cast<std::size_t>(jc) * W, s);
        launch_stats_partial(kc, jc, st, st + W, s);
        launch_stats_partial(kc + static_cast<std::size_t>(jc) * W, g.KT - jc, st + 2 * W, st + 3 * W, s);
        launch_stats_finalize(st, st + W, st + 2 * W, st + 3 * W, g.KT, mean, var, s);
        launch_query_centroids(q, W, g, 0, g.KT, qbar_.as<float>(), s);
        launch_thresholds(qbar_.as<float>(), g.KT, mean, var, p_.tau, thr_.as<float>(), s);
        const std::size_t idx = pending_.size();
        if (idx / kPage >= reports_.size()) reports_.emplace_back(kPage * sizeof(LutReport));
        auto* report = reports_[idx / kPage].as<LutReport>() + (idx % kPage);
        const auto* qb = qbar_.as<float>();
        const auto* th = thr_.as<float>();
        enqueue_lut(lut_[0], report, g, p_, 0, g.QT, qb, th, 0, g.KT, kc, s);
        const BlockLut lut{lut_[0].entries.as<std::int32_t>(), lut_[0].offsets.as<std::uint32_t>(), 0};
        const attn::KeyBlock blk{k, vt, kDim, W, kDim * vt_pitch, vt_pitch, keys};
        launch_sparse_fused(qq, blk, lut, attn::Output{out, nullptr, W, bound_rows}, lut_errors_.as<unsigned>(), s);
        pending_.push_back(Pending{layer, static_cast<double>(g.QT) * kHeads * g.KT});
        tele_.layer_density.push_back(0.0);
    }

private:
    Params p_;
    std::uint32_t P_ = 0, layer_ = 0;
    ForwardState state_;
    SparseTelemetry tele_;
    dev::Buf lut_errors_{sizeof(unsigned)}, kc_, qbar_, st_, mv_, thr_, part_;
    DeviceLut lut_[2];
    struct Pending {
        std::uint32_t layer;
        double slots;
    };
    static constexpr std::size_t kPage = 64;
    std::vector<Pending> pending_;
    std::vector<dev::Buf> reports_;
    std::vector<LutReport> host_;
};

}  // namespace strix::h3::levers::sparse
