#pragma once

#include <algorithm>

#include "strix/env_flags.hpp"
#include "strix/models/nemochonk/nano_shortcut_overlap_runtime.hpp"

namespace strix::nemochonk {

// Only the fused IU4 projection + chunked WY route can defer projections.
// One stream orders history and memory. Prep and scan share one workspace,
// so only the independent next projection may move between them.
inline bool nano_pf_recurrence_delay() {
    static const bool enabled = envcfg::flag("STRIX_NANO_PF_RECURRENCE_DELAY", false,
                                               EnvFlagMatch::exact);
    return enabled;
}

template<class Project, class Prepare, class Scan>
void nano_pf_wy_schedule(unsigned rows, unsigned chunk, bool delay,
                         Project project, Prepare prepare, Scan scan) {
    // The caller supplies the positive WY chunk size. Without delay the
    // complete projection has already run at its original launch site.
    if (delay && rows) project(0U, std::min(rows, chunk));
    for (unsigned first = 0; first < rows;) {
        const unsigned count = std::min(chunk, rows - first);
        const unsigned next = first + count;
        prepare(first, count);
        if (delay && next < rows) project(next, std::min(chunk, rows - next));
        scan(first, count);
        first = next;
    }
}

// One per resident prefill runner, outside capture. Keep main and its two
// x16 buffers alive and at fixed capacity until this object is destroyed.
template<class Backend>
class BasicNanoPfSideOverlap {
    using Stream = typename Backend::Stream;
    using Scratch = exec::ShortcutScratch;
    exec::ShortcutOverlapDevice<Backend, std::uint16_t> device_;
    typename Backend::Event latent_{};
    std::size_t tmp_bytes_{};

    void reset() noexcept {
        device_.reset();
        if (latent_) Backend::destroy_event(latent_);
        latent_ = {};
    }

public:
    ~BasicNanoPfSideOverlap() { reset(); }

    // Mirror both x16 capacities in one private allocation. Default backend
    // options request an ordinary nonblocking stream without a decode mask.
    [[nodiscard]] bool init(Stream main, Scratch tmp, Scratch act) {
        if (device_.ready() || !envcfg::nano_pf_side_overlap() || !main ||
            !tmp.isolated_from(act) || tmp.bytes % 2 || act.bytes % 2 ||
            tmp.bytes > std::numeric_limits<std::size_t>::max() - act.bytes ||
            !Backend::outside_capture(main)) return false;
        try {
            if (!device_.init(main, act, tmp, {}, tmp.bytes + act.bytes)) return false;
            if (!Backend::create_event(latent_) || !latent_) {
                reset();
                return false;
            }
            tmp_bytes_ = tmp.bytes;
            return true;
        } catch (...) {
            reset();
            throw;
        }
    }

    bool ready() const noexcept { return device_.ready(); }

    // Inputs ready on main. Ops must throw on launch failure. Only false
    // permits the original serial path. Combine on main after success.
    template<class Ops>
    [[nodiscard]] bool try_layer(Ops& ops) {
        if (!ready()) return false;
        const auto& q = device_.queue();
        if (!Backend::outside_capture(q.main)) return false;
        const Scratch tmp{q.routed.data, tmp_bytes_};
        const Scratch act{static_cast<std::byte*>(tmp.data) + tmp.bytes, q.routed.bytes - tmp.bytes};
        try {
            Backend::record(q.main, q.shortcut_ready);
            Backend::wait(q.side, q.shortcut_ready);
            ops.latent_down(q.side, tmp);
            Backend::record(q.side, latent_);
            ops.shared_ffn(q.side, tmp, act);
            Backend::record(q.side, q.routed_done);
            ops.router(q.main);
            Backend::wait(q.main, latent_);
            ops.routed_moe(q.main);
            Backend::wait(q.main, q.routed_done);
            return true;
        } catch (...) {
            reset();
            throw;
        }
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
using NanoPfSideOverlap = BasicNanoPfSideOverlap<shortcut::NanoShortcutBackend>;
#endif

} // namespace strix::nemochonk
