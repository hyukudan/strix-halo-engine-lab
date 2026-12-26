#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// ---- Native MTP engine adapter over any backend forward ------------------------------------------------------------
// Fwd supplies: config().hidden, read_ids(top, n, host), nextn_rows(next, hidden, rows, pos0, want_top[, outputs]),
// alloc_f32 / free_f32 / copy_f32_async.
template <class Fwd>
class MtpEngine {
public:
    struct Cfg {
        std::uint32_t hidden = 0;
    };
    struct Rows {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
        std::uint32_t logits_rows = 0;
    };
    using MtpOut = Rows;

    explicit MtpEngine(Fwd& f) : f_(f) { cfg_.hidden = f.config().hidden; }

    [[nodiscard]] const Cfg& config() const noexcept { return cfg_; }

    void read_top(const Rows& r, std::uint32_t n, std::uint32_t* host) {
        if constexpr (requires(Fwd& f) { f.read_ids(r.top, n, host); }) {
            f_.read_ids(r.top, n, host);
        } else {
            (void)r;
            (void)n;
            (void)host;
            throw std::logic_error("slot runtime: MtpEngine::read_top requires Fwd::read_ids");
        }
    }

    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top) {
        if constexpr (requires(Fwd& f) { f.nextn_rows(next, hidden, rows, pos0, want_top); }) {
            const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top);
            return {o.top, o.hidden_pre, o.hidden_post, want_top ? rows : 0U};
        } else {
            (void)next;
            (void)hidden;
            (void)rows;
            (void)pos0;
            (void)want_top;
            throw std::logic_error("slot runtime: MtpEngine::mtp_forward requires Fwd::nextn_rows");
        }
    }

    // MtpKvRowsEngine optional hook: only the trailing `outputs` rows' top / hidden are read.
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top, std::uint32_t outputs)
        requires requires(Fwd& f) { f.nextn_rows(next, hidden, rows, pos0, want_top, outputs); } {
        const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top, outputs);
        return {o.top, o.hidden_pre, o.hidden_post, want_top ? rows : 0U};
    }

    // nextn_logits exposes only the final row of the latest want_top forward.
    void read_mtp_logits(const MtpOut& out, std::uint32_t row, std::vector<float>& logits,
                         std::vector<std::uint32_t>& ids)
        requires requires(Fwd& f) { f.nextn_logits(); } {
        if (!out.logits_rows || row != out.logits_rows - 1U)
            throw std::invalid_argument("nextn_logits requires the last MTP row");
        ids.clear();
        logits = f_.nextn_logits();
    }

    float* alloc_f32(std::size_t n) {
        if constexpr (requires(Fwd& f) { { f.alloc_f32(n) } -> std::convertible_to<float*>; }) {
            return f_.alloc_f32(n);
        } else {
            (void)n;
            throw std::logic_error("slot runtime: MtpEngine::alloc_f32 requires Fwd::alloc_f32");
        }
    }
    void free_f32(float* p) {
        if constexpr (requires(Fwd& f) { f.free_f32(p); }) {
            f_.free_f32(p);
        } else {
            (void)p;
        }
    }
    void copy_f32_async(float* d, const float* src, std::size_t n) {
        if constexpr (requires(Fwd& f) { f.copy_f32_async(d, src, n); }) {
            f_.copy_f32_async(d, src, n);
        } else {
            (void)d;
            (void)src;
            (void)n;
            throw std::logic_error("slot runtime: MtpEngine::copy_f32_async requires Fwd::copy_f32_async");
        }
    }

private:
    Fwd& f_;
    Cfg cfg_;
};

}  // namespace strix::serve
