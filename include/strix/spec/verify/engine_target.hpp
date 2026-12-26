#pragma once
// Shared VerifyTarget over any engine with the window contract (CUDA CudaEngine, HIP HipEngine):
//   forward_rows(tokens, rows, LogitRows) -> Out; read_top(Out, rows, host) (synchronizes); commit(k); sync().
// Greedy verification keeps read_top. Sampled verification optionally reads [rows][vocab()] host floats through
// read_logits_rows(Out, rows, float*), or samples on the device through sample_logits_rows when a TokenSampler is bound:
//   - linear windows: sample_logits_rows(Out, TokenSampler&, uint64_t first, span<uint32_t> ids) -> bool
//   - tree/general windows: sample_logits_rows(Out, TokenSampler&, span<const uint64_t> positions, span<uint32_t> ids) -> bool
//     or sample_logits_rows(Out, TokenSampler&, uint64_t first, span<const uint32_t> depth, span<uint32_t> ids) -> bool
// Both reads synchronize. By default commit(k) / commit_path(path) / discard() call e_.sync() after committing; with
// async commit enabled (STRIX_VERIFY_ASYNC_COMMIT=1 or set_async_commit(true)), the stream-ordered commit omits that
// host wait and defers synchronization until the next host-synchronizing read, explicit sync(), or target teardown.
// An engine whose LogitRows names `scores` gets it for windows whose scores may be read (sampled verification, or any
// window an observer sees unless the observer declared it reads no scores), `all` only for greedy windows nobody else
// reads, so it may serve those with a pick form that writes no scores.
// Optional: decode_committed_row(token, host_logits) -> next token, the engine's plain one-row decode step
// (committed at once; host_logits empty or [vocab()]). A one-row verify (a serial step of the speculator) then
// runs as that decode step and the following commit(1) has nothing left to do: a one-row window is always kept.
// Optional scored windows (VerifyTarget::verify_scored / row_scores / discard): an engine whose
// forward_rows(tokens, rows, LogitRows::scores, std::span<float> host) writes [rows][scored_vocab()] host scores and whose
// commit(0) discards the whole staged window. A scored window always stages (no one-row decode shortcut) and is never
// shown to the observer (it is a probe, not a pass a drafter learns from). Unused, it changes nothing.
// Home: shared (host spec layer): no device types; each backend binds it with its own engine type.
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "strix/env_flags.hpp"
#include "strix/spec/block/block_drafter.hpp"

namespace strix::spec {

// Opt-in deferred sync for EngineVerifyTarget commit/commit_path/discard: off by default so unverified backends keep
// immediate host waits after every commit; set STRIX_VERIFY_ASYNC_COMMIT=1 on stream-ordered engines.
[[nodiscard]] inline bool verify_async_commit_enabled() {
    return strix::envcfg::flag("STRIX_VERIFY_ASYNC_COMMIT", false, strix::EnvFlagMatch::exact);
}

template <class Engine>
class EngineVerifyTarget final : public VerifyTarget {
    using Rows = typename Engine::Rows;
    static constexpr bool has_logits = requires(Engine& e, const Rows& out, std::uint32_t rows, float* host) {
        { e.vocab() } -> std::convertible_to<std::uint32_t>;
        e.read_logits_rows(out, rows, host);
    };
    static constexpr bool has_device_sample_linear = requires(Engine& e, const Rows& out, TokenSampler& sampler,
                                                              std::uint64_t first, std::span<std::uint32_t> ids) {
        { e.sample_logits_rows(out, sampler, first, ids) } -> std::convertible_to<bool>;
    };
    static constexpr bool has_device_sample_positions = requires(Engine& e, const Rows& out, TokenSampler& sampler,
                                                                 std::span<const std::uint64_t> positions,
                                                                 std::span<std::uint32_t> ids) {
        { e.sample_logits_rows(out, sampler, positions, ids) } -> std::convertible_to<bool>;
    };
    static constexpr bool has_device_sample_depths = requires(Engine& e, const Rows& out, TokenSampler& sampler,
                                                              std::uint64_t first, std::span<const std::uint32_t> depth,
                                                              std::span<std::uint32_t> ids) {
        { e.sample_logits_rows(out, sampler, first, depth, ids) } -> std::convertible_to<bool>;
    };
    static constexpr bool has_decode_row = requires(Engine& e, std::uint32_t token, std::span<float> logits) {
        { e.decode_committed_row(token, logits) } -> std::convertible_to<std::uint32_t>;
    };
    // An engine that verifies a tree supplies its geometry, forward and path commit together.
    static constexpr bool has_tree = requires(Engine& e, const TreeRows& tree, std::span<const std::uint32_t> path) {
        { e.tree_rows() } -> std::convertible_to<std::uint32_t>;
        { e.forward_tree_rows(tree, Engine::LogitRows::all) } -> std::same_as<Rows>;
        e.commit_path(path);
    };
    static constexpr bool has_scored_rows = requires(Engine& e, const std::uint32_t* ids, std::uint32_t rows,
                                                     std::span<float> host) {
        { e.scored_vocab() } -> std::convertible_to<std::uint32_t>;
        e.forward_rows(ids, rows, Engine::LogitRows::scores, host);
    };

public:
    explicit EngineVerifyTarget(Engine& e, bool async_commit = verify_async_commit_enabled())
        : e_(e), async_commit_(async_commit) {}
    ~EngineVerifyTarget() override {
        if (!sync_pending_) return;
        sync_pending_ = false;
        try {
            e_.sync();
        } catch (...) {
        }
    }
    EngineVerifyTarget(const EngineVerifyTarget&) = delete;
    EngineVerifyTarget& operator=(const EngineVerifyTarget&) = delete;
    // Optional observer of every verify pass (rows of [anchor, drafts...] + the engine's per-row outputs): the MTP chain
    // (strix/spec/mtp_chain.hpp) takes the hidden rows of the pass from it. Needs Engine::Rows.
    // An observer may read the pass's row scores (e.g. read_logits_rows on `out`): by default its windows ask for them.
    // reads_scores = false declares an observer that reads no scores (hidden rows only).
    using Observer = std::function<void(const Rows&, std::uint32_t)>;
    void set_observer(Observer f, bool reads_scores = true) {
        observer_ = std::move(f);
        observer_reads_scores_ = reads_scores;
    }
    void set_async_commit(bool on) {
        if (!on && sync_pending_) sync();
        async_commit_ = on;
    }
    [[nodiscard]] bool async_commit() const noexcept { return async_commit_; }
    [[nodiscard]] bool sync_pending() const noexcept { return sync_pending_; }
    void sync() {
        sync_pending_ = false;
        e_.sync();
    }
    void set_row_rule(const RowRule& rule) override { rule_ = rule; }
    [[nodiscard]] bool supports_row_rule(bool sampled) const override { return !sampled || has_logits; }
    void set_first_position(std::uint64_t position) override { first_position_ = position; }

    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        const auto rows = static_cast<std::uint32_t>(tokens.size());
        const auto first = verify_position();
        row_committed_ = false;
        scored_rows_ = 0;
        scored_staged_ = false;
        if constexpr (has_decode_row) {
            if (rows == 1U && !observer_) {
                greedy.resize(1);
                greedy[0] = decode_row(tokens[0], first);
                sync_pending_ = false;
                row_committed_ = true;
                return;
            }
        }
        const auto out = e_.forward_rows(tokens.data(), rows, logit_rows());
        read_tokens(out, rows, first, {}, greedy, tokens);
        sync_pending_ = false;
        if (observer_) observer_(out, rows);
    }
    void commit(std::uint32_t k) override {
        if (row_committed_) {
            if (k != 1U) throw std::logic_error("engine verify target: a one-row window commits one row");
            row_committed_ = false;
            return;
        }
        scored_staged_ = false;
        e_.commit(k);
        finish_commit();
    }
    [[nodiscard]] std::uint32_t tree_rows() const override {
        if constexpr (has_tree) return static_cast<std::uint32_t>(e_.tree_rows());
        else return 0;
    }
    void verify_tree(const TreeRows& tree, std::vector<std::uint32_t>& greedy) override {
        if constexpr (has_tree) {
            const auto rows = static_cast<std::uint32_t>(tree.tokens.size());
            scored_rows_ = 0;
            scored_staged_ = false;
            if (tree.depth.size() != rows) throw std::logic_error("engine verify target: missing tree row depths");
            const auto first = verify_position();
            const auto out = e_.forward_tree_rows(tree, logit_rows());
            read_tokens(out, rows, first, tree.depth, greedy);
            sync_pending_ = false;
            if (observer_) observer_(out, rows);
        } else {
            VerifyTarget::verify_tree(tree, greedy);
        }
    }
    void commit_path(std::span<const std::uint32_t> path) override {
        if constexpr (has_tree) {
            e_.commit_path(path);
            finish_commit();
        } else {
            VerifyTarget::commit_path(path);
        }
    }
    [[nodiscard]] bool supports_scored_windows() const override { return has_scored_rows; }
    void verify_scored(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        if constexpr (has_scored_rows) {
            const auto rows = static_cast<std::uint32_t>(tokens.size());
            const auto vocab = static_cast<std::uint32_t>(e_.scored_vocab());
            if (rows == 0U || vocab == 0U) throw std::invalid_argument("engine verify target: empty scored window");
            row_committed_ = false;
            scored_rows_ = 0;
            scores_.resize(static_cast<std::size_t>(rows) * vocab);
            const auto out = e_.forward_rows(tokens.data(), rows, Engine::LogitRows::scores, std::span<float>(scores_));
            greedy.resize(rows);
            e_.read_top(out, rows, greedy.data());
            sync_pending_ = false;
            scored_rows_ = rows;
            scored_vocab_ = vocab;
            scored_staged_ = true;
        } else {
            VerifyTarget::verify_scored(tokens, greedy);
        }
    }
    [[nodiscard]] std::span<const float> row_scores(std::uint32_t row) const override {
        if constexpr (has_scored_rows) {
            if (row >= scored_rows_) throw std::out_of_range("engine verify target: row outside the scored window");
            return std::span<const float>(scores_).subspan(static_cast<std::size_t>(row) * scored_vocab_, scored_vocab_);
        } else {
            return VerifyTarget::row_scores(row);
        }
    }
    void discard() override {
        if constexpr (has_scored_rows) {
            if (row_committed_ || !scored_staged_)
                throw std::logic_error("engine verify target: discard needs a staged scored window");
            scored_staged_ = false;
            e_.commit(0U);
            finish_commit();
        } else {
            VerifyTarget::discard();
        }
    }
    Engine& engine() { return e_; }
    void bind_device_sampler(TokenSampler* sampler) { device_sampler_ = sampler; }

private:
    void finish_commit() {
        if (async_commit_) {
            sync_pending_ = true;
            return;
        }
        sync_pending_ = false;
        e_.sync();
    }

    // Sampled verification reads every row's scores (read_tokens), and an observer may: an engine that names that
    // need gets `scores`; `all` only when neither reads.
    [[nodiscard]] typename Engine::LogitRows logit_rows() const {
        if constexpr (requires { Engine::LogitRows::scores; }) {
            if ((has_logits && rule_.sampled()) || (observer_ && observer_reads_scores_)) return Engine::LogitRows::scores;
        }
        return Engine::LogitRows::all;
    }
    [[nodiscard]] std::uint64_t verify_position() const {
        if (rule_.sampled()) {
            if constexpr (!has_logits) throw std::logic_error("engine verify target: sampled rows require host logits");
            if constexpr (requires(Engine& e) { { e.committed() } -> std::convertible_to<std::uint64_t>; }) {
                return static_cast<std::uint64_t>(e_.committed()) + 1;
            }
        }
        return first_position_;
    }

    [[nodiscard]] std::uint32_t decode_row(std::uint32_t token, std::uint64_t first) {
        if (!rule_.sampled()) return static_cast<std::uint32_t>(e_.decode_committed_row(token, std::span<float>{}));
        if constexpr (has_logits) {
            logits_.resize(static_cast<std::size_t>(e_.vocab()));
            (void)e_.decode_committed_row(token, std::span<float>(logits_));
            return rule_.row_token(logits_, first);
        } else {
            throw std::logic_error("engine verify target: sampled rows require host logits");
        }
    }

    [[nodiscard]] static bool is_sequential_depth(std::span<const std::uint32_t> depth) noexcept {
        for (std::size_t r = 0; r < depth.size(); ++r)
            if (depth[r] != r) return false;
        return true;
    }

    // Device sampling dispatch for both linear windows (depth empty -> first + r) and tree windows
    // (row r at logical position first + depth[r]). Returns false to fall back to host logits.
    [[nodiscard]] bool try_device_sample(const Rows& out, std::uint32_t rows, std::uint64_t first,
                                         std::span<const std::uint32_t> depth, std::vector<std::uint32_t>& greedy) {
        if (!device_sampler_ || rows == 0U) return false;
        if (depth.empty()) {
            if constexpr (has_device_sample_linear) {
                return static_cast<bool>(e_.sample_logits_rows(out, *device_sampler_, first, std::span(greedy)));
            } else if constexpr (has_device_sample_positions) {
                sample_positions_.resize(rows);
                for (std::uint32_t r = 0; r < rows; ++r) sample_positions_[r] = first + r;
                return static_cast<bool>(e_.sample_logits_rows(
                    out, *device_sampler_, std::span<const std::uint64_t>(sample_positions_), std::span(greedy)));
            } else if constexpr (has_device_sample_depths) {
                sample_depths_.resize(rows);
                for (std::uint32_t r = 0; r < rows; ++r) sample_depths_[r] = r;
                return static_cast<bool>(e_.sample_logits_rows(
                    out, *device_sampler_, first, std::span<const std::uint32_t>(sample_depths_), std::span(greedy)));
            }
            return false;
        }
        if constexpr (has_device_sample_positions) {
            sample_positions_.resize(rows);
            for (std::uint32_t r = 0; r < rows; ++r) sample_positions_[r] = first + depth[r];
            return static_cast<bool>(e_.sample_logits_rows(
                out, *device_sampler_, std::span<const std::uint64_t>(sample_positions_), std::span(greedy)));
        } else if constexpr (has_device_sample_depths) {
            return static_cast<bool>(e_.sample_logits_rows(out, *device_sampler_, first, depth, std::span(greedy)));
        } else if constexpr (has_device_sample_linear) {
            if (is_sequential_depth(depth))
                return static_cast<bool>(e_.sample_logits_rows(out, *device_sampler_, first, std::span(greedy)));
        }
        return false;
    }

    // inputs (a linear window: anchor, drafts): row r's token is only compared with inputs[r + 1], and the first row
    // that differs ends the accepted prefix, so the rows after it are never read. A sampled row's draw is keyed by its
    // position (RowRule::row_token is a pure function of the row and the position), so the rows after the first
    // difference are not drawn: no emitted id changes, and a window pays the host sampler only for the rows it can
    // use. Those rows repeat the differing row's token. Tree windows (depth) and greedy reads are unchanged.
    void read_tokens(const Rows& out, std::uint32_t rows, std::uint64_t first, std::span<const std::uint32_t> depth,
                     std::vector<std::uint32_t>& greedy, std::span<const std::uint32_t> inputs = {}) {
        greedy.resize(rows);
        if constexpr (has_logits) {
            if (rule_.sampled()) {
                if (try_device_sample(out, rows, first, depth, greedy)) return;
                const auto vocab = static_cast<std::uint32_t>(e_.vocab());
                if (vocab == 0) throw std::logic_error("engine verify target: sampled rows require a non-empty vocabulary");
                logits_.resize(static_cast<std::size_t>(rows) * vocab);
                e_.read_logits_rows(out, rows, logits_.data());
                const auto select = [&](std::uint32_t r) {
                    const auto row = std::span<const float>(logits_).subspan(static_cast<std::size_t>(r) * vocab, vocab);
                    return rule_.row_token(row, first + (depth.empty() ? r : depth[r]));
                };
                if (depth.empty() && !inputs.empty()) select_linear_rows(inputs.subspan(1), greedy, select);
                else for (std::uint32_t r = 0; r < rows; ++r) greedy[r] = select(r);
                return;
            }
        }
        e_.read_top(out, rows, greedy.data());
    }

    Engine& e_;
    TokenSampler* device_sampler_ = nullptr;
    Observer observer_;
    bool observer_reads_scores_ = true;
    RowRule rule_;
    std::uint64_t first_position_ = 1;
    std::vector<float> logits_;
    std::vector<float> scores_;  // host scores of the last scored window ([scored_rows_][scored_vocab_])
    std::vector<std::uint64_t> sample_positions_;
    std::vector<std::uint32_t> sample_depths_;
    std::uint32_t scored_rows_ = 0, scored_vocab_ = 0;
    bool scored_staged_ = false;  // the last verify was scored and is still staged (discard() may drop it)
    bool row_committed_ = false;  // the last verify was one row, already committed by decode_committed_row
    bool async_commit_ = false;
    bool sync_pending_ = false;
};

}  // namespace strix::spec
