#include "engine_impl.hpp"

#include "strix/qwen35/prefill_windows.hpp"
#include "../../core/dense_linear.hpp"
#include "../../core/embedding_rows_hip.hpp"
#include "../../core/head_argmax_mapped_hip.hpp"
#include "../../core/row_copy_device.hpp"

namespace strix::qwen35 {

HipRowsOut HipEngine::Impl::prefill(const std::uint32_t* tokens, unsigned n, LogitRows want,
                   std::span<const std::uint32_t> taps) {
    if (!opt.prefill_liveness || tp.on || lp.on || stage_begin != 0U || stage_end != cfg.layers)
        return run(tokens, n, want, false);
    const bool final_kv = gdn_index[cfg.layers - 1U] == ~0U;
    const auto plan = plan_prefill_window(cfg.layers, final_kv, want, mtp.ok, taps);
    return run_range(0U, cfg.layers, tokens, n, want, false, {}, 0U, nullptr, plan.ends_at_state());
}

// A lone committed prompt window on one slot through the session window: the slot's GDN state, conv history and
// linear K/V take the session's place for the call (pointers only, the session's own kernels), then go back. Only
// the last row is scored (its logits and pick).
void HipEngine::Impl::prefill_slot(const SlotGroup& group, std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
    core::require_single_pass_state(lp.on, "prefill_slot");
    auto& slot = slots[group.slot];
    const std::size_t kv_stride = std::size_t(opt.max_positions) * KW;
    struct Saved {
        float* matrix;
        std::uint16_t *conv, *k, *v;
    };
    std::vector<Saved> saved(cfg.layers);
    const unsigned lone_committed = committed, lone_pending = pending;
    unsigned attn = 0;
    for (unsigned l = 0; l < cfg.layers; ++l) {
        auto& y = L[l];
        saved[l] = {y.gdn_state, y.conv_state, y.k_cache, y.v_cache};
        if (gdn_index[l] != ~0U) {
            y.gdn_state = slot.matrix + std::size_t(gdn_index[l]) * sb / sizeof(float);
            y.conv_state = slot.conv + std::size_t(gdn_index[l]) * cb / sizeof(std::uint16_t);
        } else {
            y.k_cache = slot.linear_kv + 2U * attn * kv_stride;
            y.v_cache = y.k_cache + kv_stride;
            ++attn;
        }
    }
    const auto restore = [&] {
        for (unsigned l = 0; l < cfg.layers; ++l) {
            auto& y = L[l];
            y.gdn_state = saved[l].matrix;
            y.conv_state = saved[l].conv;
            y.k_cache = saved[l].k;
            y.v_cache = saved[l].v;
        }
        committed = lone_committed;
        pending = lone_pending;
        vt_valid = 0;  // the V^T copy and the kv8 shadow hold slot rows now: rebuilt from the cache when read
        kv8_valid = 0;
    };
    committed = group.pos0;
    pending = 0;
    vt_valid = 0;
    kv8_valid = 0;
    try {
        slot_out = prefill(tokens.data(), group.rows, LogitRows::last, {});
        HK(hipMemcpyAsync(top.data() + group.rows - 1U, slot_out.top, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream));
        HK(hipStreamSynchronize(stream));
        pick.check("Qwen slot prompt head");
    } catch (...) {
        (void)hipStreamSynchronize(stream);
        restore();
        throw;
    }
    restore();
}

}  // namespace strix::qwen35
