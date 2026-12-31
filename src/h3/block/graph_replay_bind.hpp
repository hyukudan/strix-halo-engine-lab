#pragma once

#include "strix/h3/h3_graph_replay_plan.hpp"
#include <atomic>
#include <bit>

#if defined(__HIPCC__)
#include "h3/block/device_forward.hpp"
#include "h3/gemm/api.hpp"
#include "strix/exec/hip_graph_cache.hpp"
#endif

namespace strix::h3::block {

inline std::uint64_t allocation_generation() {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

struct StackWindow {
    bool sparse{}, mod_hit{}, telemetry{}, fbc_decision{}, host_copy{};
    bool safe() const { return !telemetry && !fbc_decision && !host_copy; }
};

// A single DiT evaluation. Sampler state, timestep values and positions are
// uploaded inputs. Changes to the position table replace both rope buffers.
template<class Layout, class Plan>
graph::Key stack_key(const Layout& l, const Plan& p, StackWindow window,
                     std::uint32_t blocks, double epsilon, std::uint64_t model) {
    graph::Key k;
    k.backend = graph::Backend::hip;
    k.mode = graph::Mode::image;
    k.width = l.latent_w * 16U;
    k.height = l.latent_h * 16U;
    k.frames = k.latent_frames = l.latent_t;
    k.steps = 1;
    k.audio_rows = l.audio_t;
    k.text_rows = l.text_len;
    k.model = "h3-resident/" + std::to_string(model);
    k.lora = "none";
    k.quant = "h3-gemm-v1";
    for (const auto& seg : l.segments)
        k.conditioning += std::to_string(static_cast<unsigned>(seg.kind)) + "/" +
            std::to_string(seg.start) + "/" + std::to_string(seg.stop) + ";";
    k.forward_plan = window.sparse ? "sparse" : "dense";
    k.forward_plan += window.mod_hit ? "/hit" : "/miss";
    for (auto v : {blocks, l.seq_len, p.n_t(), p.n_mod_rows()})
        k.forward_plan += "/" + std::to_string(v);
    k.forward_plan += "/" + std::to_string(std::bit_cast<std::uint64_t>(epsilon));
    for (const auto& m : p.mod_segments)
        k.forward_plan += ";" + std::to_string(m.start) + "/" + std::to_string(m.stop) + "/" + std::to_string(m.row);
    return k;
}

class GraphReplayBind {
    graph::ReplayPlan plan_{1};
    std::uint64_t revision_{};
#if defined(__HIPCC__)
    exec::GraphCache<std::uint64_t, 1> cache_;
#endif
public:
    void invalidate() { plan_.clear(); }

    // The shared native slot is keyed by a fresh revision on every miss,
    // including same-address reuse. Never publish metadata before launch.
    template<class Launch>
    bool submit(const graph::Request& r, StackWindow window, Launch launch) {
        if (!window.safe()) return false;
        const auto action = plan_.lookup(r);
        if (action == graph::Action::eager) return false;
        if (action == graph::Action::capture) {
            invalidate();
            ++revision_;
        }
        launch(revision_);
        if (action == graph::Action::capture) plan_.captured(r);
        return true;
    }

#if defined(__HIPCC__)
    template<class Driver, class Work>
    void dispatch(Driver& d, DeviceLinearOp& lin, DeviceAttentionOp& att, const PackedLayout& layout,
                  const ForwardPlan& p, std::uint32_t count, const DeviceForwardTaps* taps, Work work) {
        if (envcfg::h3_graph_replay() && !d.acc.turbo) {
            auto* resident = dynamic_cast<GemmDeviceLinear*>(&lin);
            auto* flash = dynamic_cast<FlashDeviceAttention*>(&att);
            StackWindow window{.sparse = d.acc.sparse != nullptr,
                               .telemetry = taps && taps->block_ms,
                               .fbc_decision = d.acc.fbc,
                               .host_copy = taps && (taps->blocks || taps->teacher)};
            // Output taps add host-timed sync boundaries outside the captured stack.
            if (resident && flash && window.safe() && !taps &&
                run(d, *resident, *flash, layout, p, count, window, work)) return;
        }
        work();
    }

private:
    template<class Driver, class Linear, class Flash, class Work>
    bool run(Driver& d, Linear& linear, Flash& flash, const PackedLayout& l, const ForwardPlan& p,
             std::uint32_t count, StackWindow window, Work work) {
        // Sparse routing mutates host state. HIP currently always computes modulation.
        if (window.sparse || window.mod_hit || !count || l.latent_t != 1 || l.audio_t)
            return false;
        auto& m = *linear.impl_;
        auto& a = *flash.impl_;
        if (m.max_rows < l.seq_len || !m.ws.max_rows()) return false;
        graph::Request r;
        auto& k = r.key;
        k = stack_key(l, p, window, count, kNormEps, m.generation);
        if (!k.complete()) return false;
        k.forward_plan += "/" + std::to_string(d.g.basis) + "/" + std::to_string(linear.fused_) +
            "/" + std::to_string(linear.fuse_residual_) + "/" + std::to_string(envcfg::h3_direct_vt());
        // Dense flash has exactly one key block. Force lazy counter creation before capture.
        flash.bound_counter(d.stream);
        auto add = [&](const auto& buf) { r.buffers.push_back(buf.binding()); };
        for (auto* b : {&d.w_x, &d.w_h, &d.w_o, &d.w_qkv, &d.w_q, &d.w_k, &d.w_vt, &d.w_ao,
                        &d.w_sw, &d.w_ada, &d.w_temb, &d.w_mrow, &d.w_nmax, &d.rope_c, &d.rope_s, &a.counter})
            add(*b);
        for (auto& b : d.w_mod) add(b);
        if (!linear.fused_) { add(d.w_f1); add(d.silu); }
        auto raw = [&](const void* ptr, std::size_t bytes) {
            r.buffers.push_back({reinterpret_cast<std::uintptr_t>(ptr), bytes, m.generation});
        };
        raw(m.ws.codes(), static_cast<std::size_t>(m.max_rows) * kFfn);
        raw(m.ws.row_scale(), m.max_rows * sizeof(float));
        raw(m.ws.flush(), sizeof(unsigned));
        bool table = false, fallback = false;
        for (std::uint32_t i = 0; i < count; ++i) {
            // Let the eager path populate missing weights and lazy fc1 scratch.
            if (!linear.prepared(i) || !d.blocks.count(i)) return false;
            auto& b = d.blocks.at(i);
            for (auto* buf : {&b.norm1, &b.norm2, &b.q_norm, &b.k_norm, &b.ada_w, &b.ada_b}) add(*buf);
            auto& w = m.blocks.at(i);
            table |= w.fc1_fused;
            fallback |= linear.fused_ && !w.fc1_fused;
            for (auto* mat : {&w.qkv, &w.out, &w.fc1, &w.fc2}) {
                add(mat->codes);
                if (!mat->dense) add(mat->scales);
                for (auto& buf : mat->packed)
                    if (buf.binding().address) add(buf);
            }
        }
        if (fallback) { add(m.f1); add(m.silu); }
        if (table) raw(gemm::device_silu_table(), 65536U * sizeof(std::uint16_t));
        r.static_shape = true;
        // The previous forward fences the stream for telemetry before returning.
        return submit(r, window, [&](std::uint64_t revision) {
            cache_.launch(0, revision, d.stream, work);
        });
    }
#endif
};

}  // namespace strix::h3::block
