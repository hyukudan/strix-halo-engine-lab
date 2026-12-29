#pragma once
// N-rank layer pipeline (model-agnostic): the stages of a contiguous layer split on a line of ranks, stage s runs
// layers [cuts[s], cuts[s+1]). Only the residual rows cross a cut; every layer's sequence state (KV cache, recurrent
// state) stays with the rank that owns the layer, during prefill AND decode.
// - Prefill: windows in prompt order, a flow shop (stage s+1 runs window w while stage s runs window w+1) over ONE
//   shared two-party seam pair::Pipe PER LINK; on a link the lower stage produces (role 0) and the upper consumes
//   (role 1), so a middle stage holds a consumer pipe upstream and a producer pipe downstream (pipe.hpp unchanged).
// - Decode (one row per token): one hidden row per cut per token downstream, the next token relayed back upstream
//   hop by hop, so every stage knows every generated id.
// The cuts come from the shared planner (strix/pair/chain.hpp via the family binding) and the ranks/links from the
// topology declaration (strix/device/topology.hpp); one stage (no links) is the single-rank path.
// Home: shared (host shared). Bound by: qwen35 dense HIP (apps/hip_qwen35_pair_main.hip). Families with the same
// layer-range engine shape (one residual stream, layer-owned state) bind it through StageOps / DecodeOps.
// Frame header words owned here (engine words of pair::Pipe): [0] magic, [2] start position, [3] rows, [4] payload
// bytes, [5] identity (model + plan + prompt), [6] FNV-1a of the window's token ids, [7] cut layer.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/lever.hpp"
#include "strix/pair/bf16_wire.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/plan/rank_split.hpp"

namespace strix::pair::layers {
inline constexpr std::uint64_t seam_magic = 0x31454e4950594c53ULL;   // "SLYPINE1"
inline constexpr std::uint64_t hidden_magic = 0x31444e4459414c53ULL; // decode hidden row
inline constexpr std::uint64_t token_magic = 0x314e4b5459414c53ULL;  // decode token relay
inline constexpr std::uint64_t stop_magic = 0x31504f5459414c53ULL;   // decode stop
inline constexpr std::size_t decode_header_bytes = 4U * sizeof(std::uint64_t);
inline constexpr std::uint64_t state_magic = 0x31544154535941ULL;    // end-of-prefill state relay to the decoder
enum Word : std::size_t { w_magic = 0, w_start = 2, w_rows = 3, w_bytes = 4, w_identity = 5, w_tokens = 6, w_cut = 7, w_format = 8 };

// Wire format of residual rows on a layer-pipeline seam.
// - fp32 (default): 4 bytes per value, raw FP32 words.
// - bf16_exact: 2 bytes per value (strix/pair/bf16_wire.hpp), exact high halves of BF16-rounded FP32 words; fail-closed
//   if any word has a non-zero low 16 bits. Cuts seam wire bytes in half with bitwise-identical FP32 rows on widen.
enum class SeamFormat : std::uint64_t { fp32 = 0, bf16_exact = 1 };
inline constexpr lever::Decl bf16_seam_lever{
    .name = "pair-seam-bf16", .env = "STRIX_PAIR_SEAM_BF16", .exactness = lever::Exactness::bitwise,
    .default_on = false, .source = "exact bfloat16 wire on the layer-pipeline seam (strix/pair/bf16_wire.hpp)"};

[[nodiscard]] constexpr std::size_t seam_wire_bytes(std::size_t fp32_row_bytes, SeamFormat format) noexcept {
    return format == SeamFormat::bf16_exact ? bf16_wire::wire_bytes(fp32_row_bytes / sizeof(float)) : fp32_row_bytes;
}

// Host exact BF16 seam packer: FP32 bytes -> exact BF16 wire bytes (half the size). Fail-closed on non-BF16 words.
inline void pack_seam_bf16_exact(std::span<const std::byte> src_fp32, std::span<std::byte> dst_bf16) {
    if (src_fp32.size() % sizeof(float) != 0U || dst_bf16.size() != bf16_wire::wire_bytes(src_fp32.size() / sizeof(float)))
        throw std::invalid_argument("layer pipeline: exact BF16 seam pack size mismatch");
    const std::size_t n = src_fp32.size() / sizeof(float);
    bool all_exact = true;
    for (std::size_t i = 0; i < n; ++i) {
        float v = 0.0F;
        std::memcpy(&v, src_fp32.data() + i * sizeof(float), sizeof(float));
        bool exact = true;
        const std::uint16_t h = bf16_wire::encode(v, exact);
        all_exact = all_exact && exact;
        std::memcpy(dst_bf16.data() + i * sizeof(std::uint16_t), &h, sizeof(std::uint16_t));
    }
    if (!all_exact)
        throw std::runtime_error("layer pipeline: seam value is not a bfloat16 (exact BF16 wire refused)");
}
inline void unpack_seam_bf16_exact(std::span<const std::byte> src_bf16, std::span<std::byte> dst_fp32) {
    if (src_bf16.size() % sizeof(std::uint16_t) != 0U || dst_fp32.size() != (src_bf16.size() / sizeof(std::uint16_t)) * sizeof(float))
        throw std::invalid_argument("layer pipeline: exact BF16 seam unpack size mismatch");
    const std::size_t n = src_bf16.size() / sizeof(std::uint16_t);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src_bf16.data() + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
        const float v = bf16_wire::decode(h);
        std::memcpy(dst_fp32.data() + i * sizeof(float), &v, sizeof(float));
    }
}
inline void pack_seam_bf16_exact(std::span<const float> src, std::span<std::byte> dst_bf16) {
    pack_seam_bf16_exact(std::as_bytes(src), dst_bf16);
}
inline void unpack_seam_bf16_exact(std::span<const std::byte> src_bf16, std::span<float> dst) {
    unpack_seam_bf16_exact(src_bf16, std::as_writable_bytes(dst));
}

// Wrap a host FP32 residual buffer as a StageOps::seam callback for `format` (fp32: memcpy; bf16_exact: exact pack/unpack).
// `buffer(fp32_bytes)` returns at least `fp32_bytes` of the engine's host FP32 residual rows for the window.
inline std::function<void(PipeFrame&, bool, std::size_t)> host_seam_io(
    std::function<std::span<std::byte>(std::size_t fp32_bytes)> buffer, SeamFormat format) {
    return [buffer = std::move(buffer), format](PipeFrame& f, bool save, std::size_t wire_bytes) {
        if (format == SeamFormat::fp32) {
            auto buf = buffer(wire_bytes);
            if (save) std::memcpy(f.payload.data(), buf.data(), wire_bytes);
            else std::memcpy(buf.data(), f.payload.data(), wire_bytes);
            return;
        }
        const std::size_t fp32_bytes = wire_bytes * 2U;
        auto buf = buffer(fp32_bytes);
        if (save) pack_seam_bf16_exact(buf.first(fp32_bytes), std::span<std::byte>(f.payload).first(wire_bytes));
        else unpack_seam_bf16_exact(std::span<const std::byte>(f.payload).first(wire_bytes), buf.first(fp32_bytes));
    };
}

inline std::uint64_t fnv(std::uint64_t hash, std::span<const std::uint32_t> values) {
    for (const auto v : values) { hash ^= v; hash *= 1099511628211ULL; }
    return hash;
}
inline std::uint64_t fnv(std::uint64_t hash, std::string_view text) {
    for (const auto c : text) { hash ^= static_cast<unsigned char>(c); hash *= 1099511628211ULL; }
    return hash;
}

// This rank's place in the split: stage index and the stage boundaries (cuts.front() == 0, cuts.back() == layers).
struct Placement {
    std::vector<std::uint32_t> cuts;
    std::uint32_t stage = 0;
    std::uint32_t stages() const { return cuts.size() < 2U ? 0U : static_cast<std::uint32_t>(cuts.size() - 1U); }
    std::uint32_t first() const { return cuts.at(stage); }
    std::uint32_t last() const { return cuts.at(stage + 1U); }
    bool head() const { return stage + 1U == stages(); }   // runs the final layers, the head and the sampler
    bool embeds() const { return stage == 0U; }
    void check() const {
        if (stages() == 0U || stage >= stages() || cuts.front() != 0U)
            throw std::invalid_argument("layer pipeline: cuts must start at 0 and name this rank's stage");
        for (std::size_t i = 1; i < cuts.size(); ++i)
            if (cuts[i] <= cuts[i - 1U]) throw std::invalid_argument("layer pipeline: cuts must increase");
    }
};

[[nodiscard]] inline Placement pair_placement(std::uint32_t layers, std::uint32_t rank, std::uint32_t legacy_cut,
                                               const plan::PairDevices& devices, std::uint32_t explicit_cut = 0) {
    const auto cut = explicit_cut == 0U ? plan::rank_cut(layers, legacy_cut, devices) : explicit_cut;
    Placement placement{{0U, cut, layers}, rank};
    placement.check();
    return placement;
}

// Prompt windows (same windows on every stage and on the single-rank path: the bits depend on them).
struct Window { std::uint32_t start = 0, rows = 0; };
// Windows of `width` rows in prompt order. tail_rows (0 = plain windows): the final window absorbs a remainder of up to
// tail_rows, the one-node chunk rule of session::prompt_windows::append_chunks, so a binding whose one-node prefill
// absorbs its tail runs the same windows (same row counts -> same per-window forms -> same bits) on the pipeline.
inline std::vector<Window> windows(std::size_t prompt, std::uint32_t width, std::uint32_t tail_rows = 0) {
    if (width == 0U) throw std::invalid_argument("layer pipeline: window width must be positive");
    std::vector<Window> out;
    for (std::size_t at = 0; at < prompt;) {
        const std::size_t left = prompt - at;
        const std::size_t rows = left <= std::size_t{width} + tail_rows ? left : std::size_t{width};
        out.push_back({static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(rows)});
        at += rows;
    }
    return out;
}

// Window width of a two-stage pipe from a calibration of the half-window time per width (stage time of one window).
// The width changes no bit when the binding is window-invariant; only the flow shop changes: wall = (windows + 1) x
// half-window time, so a narrower window that costs a little more per row can win by filling the pipe sooner. Costs are
// an input measured on the deployment, never compiled in; no usable cost -> 0 (the caller keeps its width). Ties keep
// the first entry.
struct WindowCost {
    std::uint32_t rows = 0;
    double half_ms = 0;
};
[[nodiscard]] inline std::uint32_t two_stage_window_rows(std::size_t prompt, std::span<const WindowCost> costs) {
    std::uint32_t best = 0;
    double best_ms = 0;
    for (const auto& w : costs) {
        if (w.rows == 0U || !(w.half_ms > 0)) continue;
        const double ms = static_cast<double>((prompt + w.rows - 1U) / w.rows + 1U) * w.half_ms;
        if (best_ms == 0 || ms < best_ms) best = w.rows, best_ms = ms;
    }
    return best;
}

// Consumer-side header check (PipeOptions::validate) of one link: returns the payload bytes.
inline std::function<std::size_t(const PipeHeader&, std::uint64_t)> validator(
    std::uint64_t identity, std::uint64_t count, std::uint32_t cut, std::uint32_t max_rows, std::size_t row_bytes,
    SeamFormat format = SeamFormat::fp32) {
    return [=](const PipeHeader& h, std::uint64_t sequence) {
        if (h[w_magic] != seam_magic || h[1] != sequence || h[41] != count || h[w_cut] != cut || h[w_identity] != identity ||
            h[w_format] != static_cast<std::uint64_t>(format) ||
            h[w_rows] == 0U || h[w_rows] > max_rows || h[w_bytes] != h[w_rows] * row_bytes)
            throw std::runtime_error("layer pipeline seam header mismatch (model, plan, prompt, cut or window)");
        return static_cast<std::size_t>(h[w_bytes]);
    };
}

// Seam points of one interleaved (stage, chunk) step for an engine whose seam copies run inside its own step
// (StageOps::step). The executor owns acquire / fence / release and their order: the step's input frame goes back
// before its output frame is acquired (StagePipes refuses hold-and-wait), so no engine can hold a slot across a wait.
// load(copy): every stage but the first, once, before save. copy(frame) checks the engine's header words and moves
// the payload into the engine; it returns with the rows in the engine (then ops.fence, if bound, and release_in).
// save(copy): every stage but the last, once. copy(frame) sizes the frame, writes the payload and the engine's header
// words (StagePipes owns [1], [41], [43], [44]) and seals its staging, if any; then release_out.
struct StageSeamPort {
    using Copy = std::function<void(PipeFrame&)>;
    std::function<void(const Copy&)> load, save;
};

// What a model binds for prefill. All engine work is stream-ordered; `fence` waits for it.
struct StageOps {
    // Run this rank's layers for one window. tokens: the window's ids (only the first stage embeds them; others find
    // their input rows already loaded by `seam`). head: compute the logits of the window's last row (last stage, last window).
    std::function<void(std::span<const std::uint32_t> tokens, const Window& window, bool head)> forward;
    // save: residual rows of the window -> frame (snapshot ordered after `forward`); load: frame -> residual rows.
    std::function<void(PipeFrame& frame, bool save, std::size_t bytes)> seam;
    std::function<void()> fence;
    std::size_t row_bytes = 0;  // wire bytes per seam row (for bf16_exact: seam_wire_bytes(fp32_row_bytes, SeamFormat::bf16_exact))
    SeamFormat seam_format = SeamFormat::fp32;
    // Interleaved stages (prefill over a StageMap, below): run layers [first, last) for one window; first == 0 embeds
    // `tokens`, a later range finds its rows loaded by `seam`. Not used by the Placement form.
    std::function<void(std::span<const std::uint32_t> tokens, const Window& window, std::uint32_t first, std::uint32_t last,
                       bool head)> range;
    // Interleaved stages, inline seams (instead of range + seam): the engine meets the stage boundary inside its own
    // step (a chunk cursor whose seam rows are resolved by the step's dispatch). Runs stage step.stage for chunk
    // step.chunk (layers map.cuts[stage] .. map.cuts[stage + 1]) and calls `port` at its seams (StageSeamPort).
    std::function<void(const StageStep& step, const Window& window, bool head, const StageSeamPort& port)> step;
};
inline constexpr lever::Decl stage_warmup_lever{
    .name = "pair-prefill-warmup", .env = "STRIX_PAIR_PREFILL_WARMUP", .exactness = lever::Exactness::bitwise,
    .default_on = false, .source = "warm a full local prefill window before starting the split pipeline"};

// On a fresh stage, warm the same full-window kernels used by the real
// pipeline. A downstream stage supplies a zero seam locally. The reset must
// discard committed rows and recurrence and fence before returning.
template <class ClearInput, class Reset>
std::uint32_t warm_prefill_stage(bool enabled, const Placement& placement,
                                std::span<const std::uint32_t> prompt, std::uint32_t width,
                                const StageOps& ops, ClearInput&& clear_input, Reset&& reset) {
    if (!enabled || placement.stages() < 2U || !width || prompt.size() <= width) return 0;
    placement.check();
    if (!placement.embeds()) clear_input(width);
    ops.forward(prompt.first(width), Window{0, width}, placement.head());
    reset();
    return width;
}

struct PrefillStats {
    double wait_ms = 0, seal_ms = 0, total_ms = 0;
    std::vector<double> window_ms;   // forward enqueue + its seam work, per window
    // Per-window timeline (host clock). wait: acquire of the input frame. sync: the consumer's load + fence (it drains the
    // previous window's GPU work) or the producer's seal (it drains this window's). enqueue: the forward call.
    // The GPU work of a rank's windows is hidden in sync (+ enqueue, which overlaps it); wait is the rank idling on its input.
    std::vector<double> wait_window_ms, sync_window_ms, enqueue_window_ms;
};

// One prefill on this rank. `in`: consumer pipe from the previous stage (null on the first), `out`: producer pipe to the
// next stage (null on the last). Both pipes must have been built with count == windows().size().
// tail_rows: windows(prompt, width, tail_rows) (0 = plain windows); every rank of the line passes the same value.
inline PrefillStats prefill(const Placement& p, std::span<const std::uint32_t> prompt, std::uint32_t width, std::uint64_t identity,
                            Pipe* in, Pipe* out, const StageOps& ops, std::uint32_t tail_rows = 0) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    p.check();
    if ((in != nullptr) == p.embeds() || (out != nullptr) == p.head())
        throw std::invalid_argument("layer pipeline: pipes do not match the stage (in: not first, out: not last)");
    const auto ws = windows(prompt.size(), width, tail_rows);
    if ((in && in->count() != ws.size()) || (out && out->count() != ws.size()))
        throw std::invalid_argument("layer pipeline: pipe count differs from the window count");
    PrefillStats stats;
    const auto begin = Clock::now();
    for (std::uint64_t w = 0; w < ws.size(); ++w) {
        const auto& win = ws[w];
        const auto tokens = prompt.subspan(win.start, win.rows);
        const auto bytes = std::size_t(win.rows) * ops.row_bytes;
        const auto t0 = Clock::now();
        double wait = 0, sync = 0;
        if (in) {
            auto& frame = in->acquire(w);
            wait = ms(Clock::now() - t0);
            stats.wait_ms += wait;
            const auto l0 = Clock::now();
            const auto& h = frame.header;
            if (h[w_start] != win.start || h[w_rows] != win.rows || h[w_tokens] != fnv(14695981039346656037ULL, tokens) ||
                h[w_cut] != p.first() || h[w_format] != static_cast<std::uint64_t>(ops.seam_format))
                throw std::runtime_error("layer pipeline seam window does not match this stage's window (position, rows, tokens)");
            ops.seam(frame, false, bytes);
            ops.fence();            // the slot is reused only after its rows are in the engine
            in->release(w);
            sync += ms(Clock::now() - l0);
        }
        const auto e0 = Clock::now();
        ops.forward(tokens, win, p.head() && w + 1U == ws.size());
        stats.enqueue_window_ms.push_back(ms(Clock::now() - e0));
        if (out) {
            const auto s0 = Clock::now();
            auto& frame = out->acquire(w);
            frame.header = {};
            auto& h = frame.header;
            h[w_magic] = seam_magic; h[1] = w; h[41] = out->count();
            h[w_start] = win.start; h[w_rows] = win.rows; h[w_bytes] = bytes; h[w_identity] = identity;
            h[w_tokens] = fnv(14695981039346656037ULL, tokens); h[w_cut] = p.last();
            h[w_format] = static_cast<std::uint64_t>(ops.seam_format);
            frame.resize(bytes);
            ops.seam(frame, true, bytes);
            if (frame.staging) frame.staging->seal(bytes);
            out->release(w);
            const auto seal = ms(Clock::now() - s0);
            stats.seal_ms += seal;
            sync += seal;
        }
        stats.wait_window_ms.push_back(wait);
        stats.sync_window_ms.push_back(sync);
        stats.window_ms.push_back(ms(Clock::now() - t0));
    }
    if (in) in->finish(ws.size());
    if (out) out->finish(ws.size());
    stats.total_ms = ms(Clock::now() - begin);
    return stats;
}

// Ordered byte link to a neighbour stage for the decode messages (the same transport the pipe ran on, after finish()).
struct Link {
    std::function<void(std::span<const std::byte>)> send;
    std::function<void(std::span<std::byte>)> receive;
};
struct DecodeOps {
    // One row at the next position: the first stage embeds `token`; the others find the row loaded by import_row.
    // head: the last stage computes the logits; top() returns their argmax (synchronizes).
    std::function<void(std::uint32_t token, bool head)> forward;
    std::function<std::uint32_t()> top;
    std::function<void(std::span<std::byte>)> export_row;        // synchronizes; writes `row_bytes` (FP32) bytes
    std::function<void(std::span<const std::byte>)> import_row;  // host bytes (`row_bytes` FP32) stay valid until the next forward returns
    std::size_t row_bytes = 0;                                   // engine FP32 row bytes; wire size is seam_wire_bytes(row_bytes, seam_format)
    SeamFormat seam_format = SeamFormat::fp32;
    // Interleaved stages (decode over a StageMap, below): one row through layers [first, last); first == 0 embeds `token`.
    std::function<void(std::uint32_t token, std::uint32_t first, std::uint32_t last, bool head)> range;
    // Pipelined speculation (optional, first stage of two or more; both set = on). The first stage is idle while the
    // later stages finish row n, so it runs row n+1 on a GUESSED token and sends it only when the relayed token equals
    // the guess; on a miss it undoes the guessed row and runs the true one. The wire carries the same messages as
    // without guessing and every row is the one-row forward of the true token at its position: bitwise the plain loop.
    // guess(last, next): `last` = the confirmed token this stage just ran (each confirmed id is passed once, in order);
    //   return true with a proposal in `next`, false = no guess this step.
    // rewind(): undo the last forward completely (position and host state back; the redo at the same position must
    //   rewrite every device row the guessed forward wrote). A family whose state cannot be undone leaves it empty.
    std::function<bool(std::uint32_t last, std::uint32_t& next)> guess;
    std::function<void()> rewind;
    // Optional serial token visit, including the first token. The embedding stage may replace the next input token
    // (e.g. sampling on that stage) or return false to terminate. All stages opt in to the in-band stop frame.
    std::function<bool(std::uint32_t& token)> visit_token;
    bool allow_early_stop = false;
};
struct DecodeStats {
    std::vector<std::uint32_t> ids;
    double total_ms = 0;
    std::uint64_t guesses = 0, hits = 0;  // first stage with guess/rewind: guessed rows run / rows sent without a redo
};

namespace detail {
struct DecodeWire {
    const DecodeOps& ops;
    std::vector<std::byte> fp32_row;

    explicit DecodeWire(const DecodeOps& o)
        : ops(o), fp32_row(o.seam_format == SeamFormat::bf16_exact ? o.row_bytes : 0U) {}

    void export_row(std::span<std::byte> dst) {
        if (ops.seam_format == SeamFormat::bf16_exact) {
            ops.export_row(fp32_row);
            pack_seam_bf16_exact(fp32_row, dst);
        } else {
            ops.export_row(dst);
        }
    }

    void import_row(std::span<const std::byte> src) {
        if (ops.seam_format == SeamFormat::bf16_exact) {
            unpack_seam_bf16_exact(src, fp32_row);
            ops.import_row(fp32_row);
        } else {
            ops.import_row(src);
        }
    }
};
}  // namespace detail

// Greedy decode of `count` ids, the first one being `first_token` (known on the last stage only: the head of the
// prefill). `up` / `down`: links to the previous / next stage (null at the ends). A pure greedy run returns the same
// ids on every stage. A sampling visitor on the embedding stage owns the published IDs for that run.
inline DecodeStats decode(const Placement& p, std::uint32_t first_token, std::uint32_t count, const Link* up, const Link* down,
                          const DecodeOps& ops) {
    p.check();
    if ((up != nullptr) == p.embeds() || (down != nullptr) == p.head())
        throw std::invalid_argument("layer pipeline: links do not match the stage (up: not first, down: not last)");
    const bool guessing = !up && down && ops.guess && ops.rewind;
    if (guessing && (ops.visit_token || ops.allow_early_stop))
        throw std::invalid_argument("layer pipeline: token visits require serial decode");
    if (ops.seam_format == SeamFormat::bf16_exact && ops.row_bytes % sizeof(float) != 0U)
        throw std::invalid_argument("layer pipeline: exact BF16 decode seam requires FP32-aligned row_bytes");
    const std::size_t wire_bytes = seam_wire_bytes(ops.row_bytes, ops.seam_format);
    std::vector<std::byte> message(decode_header_bytes + wire_bytes);
    detail::DecodeWire wire{ops};
    const auto relay = [&](std::uint32_t token, std::uint64_t step) {   // last -> ... -> first
        std::uint64_t words[4] = {token_magic, step, token, 0};
        if (down) {
            down->receive(std::as_writable_bytes(std::span(words)));
            if (words[0] != token_magic || words[1] != step || words[3] != 0U) throw std::runtime_error("layer pipeline token relay out of order");
            token = static_cast<std::uint32_t>(words[2]);
        }
        if (up) { words[0] = token_magic; words[1] = step; words[2] = token; words[3] = 0; up->send(std::as_bytes(std::span(words))); }
        return token;
    };
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    DecodeStats out;
    if (count == 0U) return out;
    const auto visit = [&](std::uint32_t& token, std::uint64_t step) {
        const bool keep = !ops.visit_token || ops.visit_token(token);
        out.ids.push_back(token);
        if (!keep && step + 1U < count) {
            if (up || !ops.allow_early_stop)
                throw std::logic_error("layer pipeline: stop requires the embedding stage and early stop admission");
            if (down) {
                const std::uint64_t words[4] = {stop_magic, step + 1U, 0, 0};
                std::memcpy(message.data(), words, sizeof words);
                std::ranges::fill(std::span(message).subspan(decode_header_bytes), std::byte{});
                down->send(message);
            }
        }
        return keep;
    };
    std::uint32_t token = relay(p.head() ? first_token : 0U, 0U);
    if (!visit(token, 0U)) {
        out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return out;
    }
    if (guessing) {  // first stage, pipelined speculation (see DecodeOps::guess)
        std::vector<std::byte> spare(message.size());
        bool ready = false;  // `message` already holds the row of this step (a guess that hit)
        for (std::uint64_t step = 1; step < count; ++step) {
            if (!ready) {
                ops.forward(token, false);
                wire.export_row(std::span(message).subspan(decode_header_bytes));
            }
            SeamCrc crc; crc.update(std::span<const std::byte>(message).subspan(decode_header_bytes));
            const std::uint64_t h[4] = {hidden_magic, step, wire_bytes, crc.value()};
            std::memcpy(message.data(), h, sizeof h);
            down->send(message);
            std::uint32_t g = 0;
            const bool guessed = step + 1U < count && ops.guess(token, g);
            if (guessed) {
                ops.forward(g, false);
                wire.export_row(std::span(spare).subspan(decode_header_bytes));
                ++out.guesses;
            }
            token = relay(0U, step);
            out.ids.push_back(token);
            ready = guessed && g == token;
            if (ready) { message.swap(spare); ++out.hits; }
            else if (guessed) ops.rewind();
        }
        out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return out;
    }
    for (std::uint64_t step = 1; step < count; ++step) {
        if (up) {
            up->receive(message);
            std::uint64_t h[4];
            std::memcpy(h, message.data(), sizeof h);
            if (ops.allow_early_stop && h[0] == stop_magic && h[1] == step && h[2] == 0U && h[3] == 0U) {
                if (down) down->send(message);
                break;
            }
            SeamCrc crc; crc.update(std::span(message).subspan(decode_header_bytes));
            if (h[0] != hidden_magic || h[1] != step || h[2] != wire_bytes || h[3] != crc.value())
                throw std::runtime_error("layer pipeline decode row mismatch (order, size or CRC)");
            wire.import_row(std::span<const std::byte>(message).subspan(decode_header_bytes));
        }
        ops.forward(token, p.head());
        if (down) {
            wire.export_row(std::span(message).subspan(decode_header_bytes));
            SeamCrc crc; crc.update(std::span<const std::byte>(message).subspan(decode_header_bytes));
            const std::uint64_t h[4] = {hidden_magic, step, wire_bytes, crc.value()};
            std::memcpy(message.data(), h, sizeof h);
            down->send(message);
        }
        token = relay(p.head() ? ops.top() : 0U, step);
        if (!visit(token, step)) break;
    }
    out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

// A bulk payload crosses a link in pieces of at most `chunk` bytes (the byte stream is the same; only the transport
// calls are bounded). The chunk keeps every call of the layer-state and tail-row messages within what the pipe frames
// already exercise (8 MiB); it is not a proven fix: a checksum mismatch also occurred with 8 MiB calls.
inline constexpr std::size_t link_chunk_bytes = std::size_t{8} << 20;
inline void send_chunked(const Link& link, std::span<const std::byte> bytes, std::size_t chunk = link_chunk_bytes) {
    if (chunk == 0) throw std::invalid_argument("link chunk must be positive");
    for (std::size_t at = 0; at < bytes.size(); at += chunk) link.send(bytes.subspan(at, std::min(chunk, bytes.size() - at)));
}
inline void receive_chunked(const Link& link, std::span<std::byte> bytes, std::size_t chunk = link_chunk_bytes) {
    if (chunk == 0) throw std::invalid_argument("link chunk must be positive");
    for (std::size_t at = 0; at < bytes.size(); at += chunk) link.receive(bytes.subspan(at, std::min(chunk, bytes.size() - at)));
}

// ---- two-stage session helpers (shared by the pair sessions; bound by ERNIE and first_token) ---------------------
// Any transport with send(span<const byte>) / receive(span<byte>) as a layer Link (the decode messages ride it).
template <class Transport>
[[nodiscard]] Link link_of(Transport& link) {
    return {[&link](std::span<const std::byte> bytes) { link.send(bytes); },
            [&link](std::span<std::byte> bytes) { link.receive(bytes); }};
}
// One trivially copyable session word (request header, command, id) on such a transport.
template <class Transport, class T>
void send_value(Transport& link, const T& value) { link.send(std::as_bytes(std::span(&value, 1))); }
template <class Transport, class T>
void receive_value(Transport& link, T& value) { link.receive(std::as_writable_bytes(std::span(&value, 1))); }

// Identity word of one prompt's pipeline: fnv(fnv(offset, tag), cuts) then the prompt ids. The tag names the model,
// layer count and window width; both ranks derive it and the consumer refuses a seam frame of another prompt or plan.
[[nodiscard]] inline std::uint64_t pipeline_identity(std::string_view tag, std::span<const std::uint32_t> cuts,
                                                     std::span<const std::uint32_t> prompt) {
    return fnv(fnv(fnv(14695981039346656037ULL, tag), cuts), prompt);
}

// --window-costs ROWS:MS[,ROWS:MS...] (half-window ms per width measured on the deployment). Rows must be a positive
// multiple of `multiple` up to `max_rows`, ms > 0. Throws std::invalid_argument.
[[nodiscard]] inline std::vector<WindowCost> parse_window_costs(const std::string& list, std::uint32_t max_rows,
                                                                std::uint32_t multiple) {
    std::vector<WindowCost> costs;
    for (std::size_t at = 0; at <= list.size();) {
        const auto end = std::min(list.find(',', at), list.size());
        const auto item = list.substr(at, end - at);
        const auto colon = item.find(':');
        if (colon == std::string::npos) throw std::invalid_argument("--window-costs takes ROWS:MS[,ROWS:MS...]");
        const auto text = item.substr(0, colon);
        std::size_t used = 0;
        unsigned long rows = 0;
        try { rows = std::stoul(text, &used); } catch (const std::exception&) { used = 0; }
        if (text.empty() || used != text.size() || text[0] == '-')
            throw std::invalid_argument("--window-costs needs a non-negative integer, got '" + text + "'");
        const double ms = std::stod(item.substr(colon + 1U));
        if (rows == 0UL || rows > max_rows || multiple == 0U || rows % multiple != 0UL || !(ms > 0.0))
            throw std::invalid_argument("--window-costs: rows a multiple of " + std::to_string(multiple) + " up to " +
                                        std::to_string(max_rows) + ", ms > 0");
        costs.push_back({static_cast<std::uint32_t>(rows), ms});
        at = end + 1U;
    }
    return costs;
}

// One two-stage prefill over a transport: builds the seam pair::Pipe (role = the stage, validator over the identity,
// window count and cut), runs prefill() and joins the pipe before returning, so the transport serves the session
// messages again. `staging` (optional) returns the engine's seam staging; `abort_reason` goes to link.abort when the
// transport has one. `checksum` (optional): the piece CRC32C of the seam (empty = SeamCrc, hardware-backed CRC32C
// with portable fallback). A binder may still pass an explicit checksum such as dist::crc32c.
template <class Transport>
PrefillStats prefill_two_stage(const Placement& p, std::span<const std::uint32_t> prompt, std::uint32_t width,
                               std::uint64_t identity, Transport& link, const StageOps& ops, PipeOptions options,
                               std::function<std::shared_ptr<PipeStaging>()> staging = {},
                               std::string abort_reason = "layer pipeline: prefill pipe failed", std::uint32_t tail_rows = 0,
                               Pipe::Checksum checksum = {}) {
    p.check();
    if (p.stages() != 2U) throw std::invalid_argument("layer pipeline: prefill_two_stage needs two stages");
    const auto count = windows(prompt.size(), width, tail_rows).size();
    options.validate = validator(identity, count, p.cuts.at(1), width + tail_rows, ops.row_bytes, ops.seam_format);
    // A link that negotiated seam CRC elision (agree_link / use_agreement) governs delivery_verified, so a device
    // route without agreed device CRC keeps its seam CRC even when the host transport verifies delivery. A host-only
    // link without link agreement falls back to verifies_delivery() (usb4 integrity, in-process).
    if constexpr (requires { link.crc_elided(); })
        options.delivery_verified = options.delivery_verified || link.crc_elided();
    else if constexpr (requires { link.verifies_delivery(); })
        options.delivery_verified = options.delivery_verified || link.verifies_delivery();
    auto bound_staging = std::move(staging);
    if constexpr (requires(Transport& l, PipeStaging& s) { l.bind_staging(s); }) {
        if (bound_staging) {
            bound_staging = [&link, make = std::move(bound_staging)] {
                auto s = make();
                if (s) link.bind_staging(*s);
                return s;
            };
        }
    }
    Pipe::TransferPiece transfer_piece;
    if constexpr (requires(Transport& l, PipeStaging& s, std::size_t o, std::size_t b) { l.piece(true, s, o, b); }) {
        transfer_piece = [&link](bool sending, PipeStaging& s, std::size_t o, std::size_t b) {
            return link.piece(sending, s, o, b);
        };
    }
    const auto pipe = std::make_unique<Pipe>(
        p.stage, count, [&link](std::span<const std::byte> d) { link.send(d); },
        [&link](std::span<std::byte> d) { link.receive(d); },
        [&link, abort_reason] {
            if constexpr (requires { link.abort(std::string{}); }) link.abort(abort_reason);
        },
        std::move(options), std::move(bound_staging), std::move(checksum), std::move(transfer_piece));
    return prefill(p, prompt, width, identity, p.embeds() ? nullptr : pipe.get(), p.head() ? nullptr : pipe.get(), ops,
                   tail_rows);
}

// One bulk message with end-to-end integrity: {magic, id, bytes, checksum, extra} + payload. The receiver answers every
// attempt with one word (1 accepted, 0 resend); a payload that fails its checksum is requested again, at most
// `message_attempts` times, and the two copies are compared on stderr (differing bytes, first offset, 4 KiB pages) so a
// transport that corrupts intermittently is measured instead of guessed. Measured on the two-cable host transport (8K
// prompt, KV of one attention layer = 32 MiB): a single run of the hand-off failed its checksum without any fault in the
// sender, in sizes the 10 MiB pipe frames never showed.
inline constexpr unsigned message_attempts = 3;
inline unsigned send_verified(const Link& to, const std::uint64_t (&words)[5], std::span<const std::byte> bytes, std::size_t chunk) {
    for (unsigned attempt = 0; attempt < message_attempts; ++attempt) {
        to.send(std::as_bytes(std::span(words)));
        send_chunked(to, bytes, chunk);
        std::uint64_t ack = 0;
        to.receive(std::as_writable_bytes(std::span(&ack, 1)));
        if (ack == 1U) return attempt;
        if (ack != 0U) throw std::runtime_error("bulk message: bad acknowledgement word (protocol error)");
    }
    throw std::runtime_error("bulk message refused " + std::to_string(message_attempts) + " times by the receiver (checksum)");
}
// `admit` checks the header words (id, length, extra) against what the receiver expects and throws a named protocol error
// otherwise; it runs on every attempt BEFORE the payload is allocated or read, so a damaged length never sizes a buffer.
inline unsigned receive_verified(const Link& from, std::uint64_t (&words)[5], std::vector<std::byte>& bytes, std::uint64_t magic,
                                 const std::function<std::uint32_t(std::span<const std::byte>)>& check, std::size_t chunk,
                                 const std::string& what, const std::function<void(const std::uint64_t (&)[5])>& admit) {
    std::vector<std::byte> bad;
    for (unsigned attempt = 0; attempt < message_attempts; ++attempt) {
        from.receive(std::as_writable_bytes(std::span(words)));
        if (words[0] != magic) throw std::runtime_error(what + ": bad message header");
        admit(words);
        bytes.resize(static_cast<std::size_t>(words[2]));
        receive_chunked(from, bytes, chunk);
        const bool ok = check(bytes) == words[3];
        const std::uint64_t ack = ok ? 1U : 0U;
        from.send(std::as_bytes(std::span(&ack, 1)));
        if (ok) {
            if (!bad.empty() && bad.size() == bytes.size()) {
                std::size_t differing = 0, first = bytes.size(), pages = 0;
                for (std::size_t i = 0; i < bytes.size(); ++i)
                    if (bad[i] != bytes[i]) { ++differing; if (first == bytes.size()) first = i; }
                for (std::size_t i = 0; i < bytes.size(); i += 4096U)
                    if (std::memcmp(bad.data() + i, bytes.data() + i, std::min<std::size_t>(4096U, bytes.size() - i)) != 0) ++pages;
                std::fprintf(stderr, "%s: checksum mismatch repaired by resend (message %llu, %zu bytes): %zu differing bytes in %zu pages, first at %zu\n",
                             what.c_str(), static_cast<unsigned long long>(words[1]), bytes.size(), differing, pages, first);
            }
            return attempt;
        }
        if (bad.empty()) bad = bytes;
    }
    throw std::runtime_error(what + ": checksum mismatch (message " + std::to_string(words[1]) + ", " + std::to_string(bytes.size()) +
                             " bytes) after " + std::to_string(message_attempts) + " attempts");
}

// End-of-prefill relay of every stage's layer state to ONE decoder stage (the planner's handoff plan: the decoder owns
// the whole model, decode then runs there alone at single-rank cost instead of crossing every cut per token).
// Messages travel along the line towards `decoder`: a stage below it forwards what arrives from below plus its own
// layers downwards (to stage + 1), a stage above it forwards upwards (to stage - 1). One message per layer, so the
// sender's export of layer l + 1 overlaps the receiver's check and import of layer l. The head stage attaches the
// prefill's first token. The decoder calls `load` once per layer it does not run and returns the first token.
struct RelayOps {
    std::function<std::vector<std::byte>(std::uint32_t layer)> save;          // one layer's state on this stage
    std::function<void(std::uint32_t layer, std::span<const std::byte>)> load; // decoder only
    // Checksum of one message's bytes; empty = SeamCrc (hardware-backed CRC32C with portable fallback).
    // A binder may still supply an explicit checksum such as dist::crc32c.
    std::function<std::uint32_t(std::span<const std::byte>)> checksum;
    std::size_t chunk_bytes = link_chunk_bytes;   // largest single transport call of a message's payload
    // Receiver-side length check of each incoming message, before its payload is allocated: the exact state bytes of one
    // layer on this engine, from its local state layout. The decoder of a plan of two or more stages must bind it; a
    // forwarding stage may leave it empty (only the bound below applies). A header outside it is a named protocol error.
    std::function<std::uint64_t(std::uint32_t layer)> layer_bytes;
    std::uint64_t max_message_bytes = std::uint64_t{1} << 32;
};
struct RelayStats { std::uint32_t token = 0; std::uint64_t bytes = 0, messages = 0, resends = 0; double ms = 0; };
inline RelayStats relay_state(const Placement& p, std::uint32_t decoder, std::uint32_t first_token, const Link* up,
                              const Link* down, const RelayOps& ops) {
    using Clock = std::chrono::steady_clock;
    p.check();
    if (decoder >= p.stages()) throw std::invalid_argument("state relay: decoder stage outside the plan");
    if ((up != nullptr) == p.embeds() || (down != nullptr) == p.head())
        throw std::invalid_argument("layer pipeline: links do not match the stage (up: not first, down: not last)");
    if (p.stage == decoder && p.stages() > 1U && !ops.layer_bytes)
        throw std::invalid_argument("state relay: the decoder needs its layer state sizes (RelayOps::layer_bytes)");
    const auto start = Clock::now();
    const auto check_sum = [&](std::span<const std::byte> b) {
        if (ops.checksum) return ops.checksum(b);
        SeamCrc crc; crc.update(b); return crc.value();
    };
    RelayStats out;
    // One message per layer, streamed: {state_magic, layer, bytes, checksum, token + 1 (0: none)} + bytes. A link
    // carries a count first; a forwarding stage passes each message on as it arrives, then appends its own layers.
    struct Message { std::uint64_t words[5]{}; std::vector<std::byte> bytes; };
    const std::uint64_t layers_total = p.cuts.back();
    std::vector<bool> seen(static_cast<std::size_t>(layers_total));
    const auto get_msg = [&](const Link* from) {
        const bool from_up = from == up;
        const auto admit = [&](const std::uint64_t (&w)[5]) {
            if (w[1] >= layers_total)
                throw std::runtime_error("state relay: message names layer " + std::to_string(w[1]) + " of a " +
                                         std::to_string(layers_total) + "-layer plan (protocol error)");
            if (w[1] >= p.first() && w[1] < p.last())
                throw std::runtime_error("state relay: message names layer " + std::to_string(w[1]) +
                                         " of the receiving stage itself (protocol error)");
            if (from_up != (w[1] < p.first()) || seen[static_cast<std::size_t>(w[1])])
                throw std::runtime_error("state relay: unexpected or repeated layer " + std::to_string(w[1]) +
                                         " (protocol error)");
            const std::uint64_t expected = ops.layer_bytes ? ops.layer_bytes(static_cast<std::uint32_t>(w[1])) : 0U;
            if ((ops.layer_bytes && w[2] != expected) || w[2] > ops.max_message_bytes)
                throw std::runtime_error("state relay: message length " + std::to_string(w[2]) + " bytes for layer " +
                                         std::to_string(w[1]) + (ops.layer_bytes ? ", expected " + std::to_string(expected)
                                                                                 : ", bound " + std::to_string(ops.max_message_bytes)) +
                                         " (protocol error)");
        };
        Message m;
        out.resends += receive_verified(*from, m.words, m.bytes, state_magic, check_sum, ops.chunk_bytes, "state relay", admit);
        seen[static_cast<std::size_t>(m.words[1])] = true;
        return m;
    };
    const auto put_msg = [&](const Link* to, const Message& m) { out.resends += send_verified(*to, m.words, m.bytes, ops.chunk_bytes); };
    const auto own = [&](std::uint32_t layer) {
        Message m;
        m.bytes = ops.save(layer);
        m.words[0] = state_magic; m.words[1] = layer; m.words[2] = m.bytes.size(); m.words[3] = check_sum(m.bytes);
        m.words[4] = p.head() ? std::uint64_t(first_token) + 1U : 0U;
        return m;
    };
    const auto count_from = [&](const Link* from) {
        std::uint64_t count = 0;
        if (!from) return count;
        from->receive(std::as_writable_bytes(std::span(&count, 1)));
        const std::uint64_t expected = from == up ? p.first() : layers_total - p.last();
        if (count != expected)
            throw std::runtime_error("state relay: message count " + std::to_string(count) + ", expected " +
                                     std::to_string(expected) + " (protocol error)");
        return count;
    };
    const std::uint64_t mine = p.last() - p.first();
    if (p.stage != decoder) {
        const bool below = p.stage < decoder;
        const Link* from = below ? up : down;   // the far side of the line (null at the end)
        const Link* to = below ? down : up;
        const auto incoming = count_from(from);
        const std::uint64_t count = incoming + mine;
        to->send(std::as_bytes(std::span(&count, 1)));
        for (std::uint64_t i = 0; i < incoming; ++i) { const auto m = get_msg(from); out.bytes += m.bytes.size(); put_msg(to, m); }
        for (auto layer = p.first(); layer < p.last(); ++layer) { const auto m = own(layer); out.bytes += m.bytes.size(); put_msg(to, m); }
        out.messages = count;
    } else {
        bool token = p.head();
        out.token = first_token;
        std::uint64_t received = 0;
        for (const Link* from : {p.stage > 0U ? up : nullptr, down}) {
            const auto count = count_from(from);
            for (std::uint64_t i = 0; i < count; ++i) {
                const auto m = get_msg(from);
                ops.load(static_cast<std::uint32_t>(m.words[1]), m.bytes);
                out.bytes += m.bytes.size();
                if (m.words[4]) { out.token = static_cast<std::uint32_t>(m.words[4] - 1U); token = true; }
                ++received;
            }
        }
        out.messages = received;
        if (received + mine != p.cuts.back() || !token) throw std::runtime_error("state relay: decoder did not receive every layer");
    }
    out.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

// When the layer-split prefill beats every rank prefilling the whole prompt alone (the replicated prefill a tensor-parallel
// decode otherwise starts from). Equal ranks, one half-window time t / 2 per stage: the flow shop wall is (W + 1) t / 2
// against W t, a saving of (W - 1) t / 2 for W windows; the hand-off moves the state of the layers each rank lacks once
// (about 0.12 s per 8K positions of the 27B model on the USB4 link). From three windows the saving is at least one full
// window time, longer than that hand-off for every window width the engine runs (>= 64 rows). Below, the replicated
// prefill stays.
// Route-level checks before prompt planning. TP decode needs both ranks' layer
// state after the split. Callers must also price the actual prompt windows.
[[nodiscard]] constexpr const char* tp_prefill_split_refusal(bool enabled, bool looped, unsigned layers,
                                                              bool state_handoff) noexcept {
    if (!enabled) return "STRIX_TP_PREFILL_SPLIT=0";
    if (looped) return "looped-model";
    if (layers < 2U) return "insufficient-layers";
    if (!state_handoff) return "missing-layer-state-handoff";
    return nullptr;
}

[[nodiscard]] constexpr bool pipeline_prefill_wins(std::size_t windows) noexcept { return windows >= 3U; }

// Line barrier of a stage chain over its links: returns on a stage only after every stage has entered it. The head stage
// speaks first (up), each stage forwards to the next one down the line only after hearing from below; so no rank sends or
// reads anything but these words until all stages are here. Run it after the prefill pipes are gone (a stage that finished
// first must not start the state hand-off while another stage's pipe progress thread still reads the shared transport;
// the barrier only orders the hand-off after the pipes: intermittent corruption was seen with it in place) and before the first timed phase.
inline void line_barrier(const Link* up, const Link* down) {
    std::uint64_t word = 0x52524142ULL;
    const auto out = [](const Link* l, std::uint64_t& w) { l->send(std::as_bytes(std::span(&w, 1))); };
    const auto in = [](const Link* l, std::uint64_t& w) { l->receive(std::as_writable_bytes(std::span(&w, 1))); };
    if (down) in(down, word);            // everything below has arrived
    if (up) { out(up, word); in(up, word); }   // report up, wait for the release
    if (down) out(down, word);           // release below
}

// Wire version of the layer-pipeline line: 2 = every bulk message of the state relay and the tail rows is answered with
// one acknowledgement word (version 1 had none, and its builds send no hello). A stage chain checks it once, before
// anything else crosses the line, in the line barrier's order: the request {hello_magic, version} travels up from the
// head stage, the answer {hello_answer_magic, version} travels back down, and each word is checked before the next is
// read. A peer of another build is refused by name instead of waiting for words it never sends: a version-1 peer's first
// word is its line barrier word, or the echo of our request (the barrier sends back the word it received), never an
// answer.
inline constexpr std::uint64_t hello_magic = 0x314f4c4c45485953ULL;         // "SYHELLO1" (request, upwards)
inline constexpr std::uint64_t hello_answer_magic = 0x414f4c4c45485953ULL;  // "SYHELLOA" (answer, downwards)
inline constexpr std::uint64_t wire_version = 2;
inline void line_hello(const Link* up, const Link* down, std::uint64_t version = wire_version) {
    const auto out = [&](const Link* l, std::uint64_t magic) {
        const std::uint64_t words[2] = {magic, version};
        l->send(std::as_bytes(std::span(words)));
    };
    const auto in = [&](const Link* l, std::uint64_t magic, const char* side) {
        std::uint64_t word = 0;
        l->receive(std::as_writable_bytes(std::span(&word, 1)));
        if (word != magic)
            throw std::runtime_error(std::string("layer pipeline: the ") + side +
                                     " peer sent no wire hello (a build before layer wire version 2); this build speaks version " +
                                     std::to_string(version) + ": run every rank from the same build");
        l->receive(std::as_writable_bytes(std::span(&word, 1)));
        return word;
    };
    const auto refuse_if = [&](std::uint64_t peer, const char* side) {
        if (peer != version)
            throw std::runtime_error("layer pipeline: wire version mismatch: this build speaks version " + std::to_string(version) +
                                     ", the " + side + " peer version " + std::to_string(peer) + ": run every rank from the same build");
    };
    std::uint64_t below = version;
    if (down) below = in(down, hello_magic, "downstream");
    if (up) { out(up, hello_magic); refuse_if(in(up, hello_answer_magic, "upstream"), "upstream"); }
    if (down) { out(down, hello_answer_magic); refuse_if(below, "downstream"); }   // answer first: the peer names it too
}

// End-of-prefill hand-off of a layer-split prefill to a decode that runs on EVERY rank (tensor-parallel decode: each rank
// holds the whole model and the whole sequence state). Every stage is the decoder once, in stage order, over the same
// per-layer messages as relay_state(): afterwards every rank holds the state of every layer, bit for bit what a whole
// prefill on that rank leaves (the layer ranges run the same launches as the whole range, so the state bytes are equal).
// The caller runs a line barrier after the prefill pipes are gone (a stage that finished first must not send while the
// other stage's pipe progress thread still reads the shared transport; the barrier orders the phases, it does not explain the
// intermittent corruption seen on the host transport with it in place, whose cause is not established).
// The first token (known on the head stage) reaches the other stages with the relay to them. One round per stage, so the
// two directions of a link do not overlap: the wall is the sum of the rounds. Every rank is a decoder once, so ops must bind
// layer_bytes on every rank (relay_state).
inline RelayStats share_state(const Placement& p, std::uint32_t first_token, const Link* up, const Link* down,
                              const RelayOps& ops) {
    RelayStats total;
    total.token = first_token;
    for (std::uint32_t decoder = 0; decoder < p.stages(); ++decoder) {
        const auto round = relay_state(p, decoder, first_token, up, down, ops);
        total.bytes += round.bytes;
        total.messages += round.messages;
        total.resends += round.resends;
        total.ms += round.ms;
        if (p.stage == decoder) total.token = round.token;
    }
    return total;
}

// Two-stage alternative to share_state. Both peers must agree on this protocol and chunk size.
// exchange completes both buffers before returning. Engine callbacks stay on the calling thread.
// Pair layers in ascending order, exchanging their common prefix concurrently. Only the longer
// payload's suffix travels one way. A NACK retries both images before either is imported.
template<class Exchange>
inline RelayStats share_state_duplex(const Placement& p, std::uint32_t first_token, const Link& peer,
                                     const RelayOps& ops, Exchange exchange) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    p.check();
    if (p.stages() != 2U || !ops.layer_bytes || !ops.chunk_bytes)
        throw std::invalid_argument("duplex state: need two stages, layer sizes and a positive chunk");
    const auto checksum = [&](std::span<const std::byte> bytes) {
        if (ops.checksum) return ops.checksum(bytes);
        SeamCrc crc; crc.update(bytes); return crc.value();
    };
    RelayStats out;
    out.token = first_token;
    const auto other = 1U - p.stage;
    const auto mine = p.last() - p.first(), theirs = p.cuts[other + 1U] - p.cuts[other];
    std::vector<std::byte> rx;
    for (std::uint32_t i = 0; i < std::max(mine, theirs); ++i) {
        const auto local = p.first() + i, remote = p.cuts[other] + i;
        const auto tx = i < mine ? ops.save(local) : std::vector<std::byte>{};
        const std::uint64_t header[5]{state_magic, local, tx.size(), checksum(tx), first_token};
        std::uint64_t incoming[5]{};
        const auto admit = [&](const std::uint64_t (&h)[5]) {
            if (h[0] != state_magic || h[1] != remote || h[2] > ops.max_message_bytes ||
                h[2] != ops.layer_bytes(remote) || h[4] > UINT32_MAX || (p.embeds() && i && h[4] != out.token))
                throw std::runtime_error("duplex state: unexpected layer, length or token");
        };
        if (i >= theirs) {
            out.resends += send_verified(peer, header, tx, ops.chunk_bytes);
        } else if (i >= mine) {
            out.resends += receive_verified(peer, incoming, rx, state_magic, checksum, ops.chunk_bytes, "duplex state", admit);
        } else {
            exchange(std::as_bytes(std::span(header)), std::as_writable_bytes(std::span(incoming)));
            admit(incoming);
            rx.resize(static_cast<std::size_t>(incoming[2]));
            const auto common = std::min(tx.size(), rx.size());
            for (unsigned attempt = 0;; ++attempt) {
                for (std::size_t at = 0; at < common;) {
                    const auto n = std::min(common - at, ops.chunk_bytes);
                    exchange(std::span(tx).subspan(at, n), std::span(rx).subspan(at, n));
                    at += n;
                }
                if (tx.size() > common) send_chunked(peer, std::span(tx).subspan(common), ops.chunk_bytes);
                if (rx.size() > common) receive_chunked(peer, std::span(rx).subspan(common), ops.chunk_bytes);
                const std::uint64_t ack = checksum(rx) == incoming[3] ? 1U : 0U;
                std::uint64_t accepted = 0;
                exchange(std::as_bytes(std::span(&ack, 1)), std::as_writable_bytes(std::span(&accepted, 1)));
                if (ack && accepted == 1U) break;
                if (accepted > 1U || attempt + 1U == message_attempts)
                    throw std::runtime_error("duplex state: bad acknowledgement or checksum");
                out.resends += 2U;
            }
        }
        if (i < theirs) {
            ops.load(remote, rx);
            if (p.embeds()) out.token = static_cast<std::uint32_t>(incoming[4]);
            out.bytes += rx.size();
        }
        out.bytes += tx.size();
    }
    out.messages = p.cuts.back();
    out.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

// Per-window rows from the head stage back to the first stage after a two-stage prefill (the rows only the head computes:
// the final trunk hidden that a speculation drafter reads on every rank). One message per window, in window order:
// {tail_magic, window, rows, bytes, checksum} + bytes. `save` fills the head's rows of one window (its own record of them),
// `load` hands them to the first stage. Two stages only; returns the bytes moved on this rank.
inline constexpr std::uint64_t tail_magic = 0x314c494154594c53ULL;  // "SLYTAIL1"
struct TailOps {
    std::size_t row_bytes = 0;
    std::function<void(std::uint32_t window, std::span<std::byte> out)> save;                   // head stage
    std::function<void(std::uint32_t window, const Window&, std::span<const std::byte>)> load;  // first stage
    std::function<std::uint32_t(std::span<const std::byte>)> checksum;                          // empty: SeamCrc
    std::size_t chunk_bytes = link_chunk_bytes;
};
inline std::uint64_t return_rows(const Placement& p, std::size_t prompt_tokens, std::uint32_t width, const Link* up,
                                 const Link* down, const TailOps& ops) {
    p.check();
    if (p.stages() != 2U) throw std::invalid_argument("tail rows: two stages only");
    if (ops.row_bytes == 0) throw std::invalid_argument("tail rows: row_bytes unset");
    const auto check_sum = [&](std::span<const std::byte> b) {
        if (ops.checksum) return ops.checksum(b);
        SeamCrc crc; crc.update(b); return crc.value();
    };
    const auto ws = windows(prompt_tokens, width);
    std::uint64_t moved = 0;
    std::vector<std::byte> bytes;
    for (std::uint32_t w = 0; w < ws.size(); ++w) {
        std::uint64_t words[5]{};
        if (p.head()) {
            if (!up) throw std::invalid_argument("tail rows: the head stage needs its upstream link");
            bytes.resize(std::size_t(ws[w].rows) * ops.row_bytes);
            ops.save(w, bytes);
            words[0] = tail_magic; words[1] = w; words[2] = bytes.size(); words[3] = check_sum(bytes); words[4] = ws[w].rows;
            (void)send_verified(*up, words, bytes, ops.chunk_bytes);
        } else {
            if (!down) throw std::invalid_argument("tail rows: the first stage needs its downstream link");
            const std::uint64_t expected = std::uint64_t(ws[w].rows) * ops.row_bytes;
            (void)receive_verified(*down, words, bytes, tail_magic, check_sum, ops.chunk_bytes, "tail rows",
                                   [&](const std::uint64_t (&h)[5]) {
                                       if (h[1] != w || h[4] != ws[w].rows || h[2] != expected)
                                           throw std::runtime_error("tail rows: message does not match the window (window " +
                                                                    std::to_string(h[1]) + ", length " + std::to_string(h[2]) +
                                                                    " bytes, expected " + std::to_string(expected) + ")");
                                   });
            ops.load(w, ws[w], bytes);
        }
        moved += bytes.size();
    }
    return moved;
}

// Interleaved virtual stages (strix/pair/stage_map.hpp): stage s runs on rank s % world and keeps its layer state.
// Each rank runs its (stage, chunk) steps in the shared StagePipes order (groups of chunks, depth-first); every
// stage still takes the windows in prompt order, so each layer sees the same windows in the same order as the
// single-rank path at the same width (regime.hpp interleaved_wall_ms prices the schedule).
// Whole-layer cuts only: a half cut splits a layer inside the engine and is not a layer range.
inline void check_stage_map(const StageMap& map, unsigned rank, bool range_bound) {
    map.validate(map.layers());
    if (rank >= map.world) throw std::invalid_argument("layer pipeline: rank is outside the stage map");
    if (!range_bound) throw std::invalid_argument("layer pipeline: a stage map needs the engine's range hook");
    for (const auto& cut : map.cuts)
        if (cut.half && !stage_maps_run_half_cuts)
            throw std::invalid_argument("layer pipeline: stage maps run whole-layer cuts (a half cut is not a layer range)");
}

// Consumer-side header check of a StageMap seam (StagePipes checks [42]-[44] first): the cut word names the boundary's cut.
inline std::function<std::size_t(const PipeHeader&, std::uint64_t)> stage_validator(
    std::uint64_t identity, const StageMap& map, std::uint32_t max_rows, std::size_t row_bytes,
    SeamFormat format = SeamFormat::fp32) {
    return [=](const PipeHeader& h, std::uint64_t sequence) {
        const std::uint64_t boundary = map.wire_version() == 4U ? h[43] : 0U;
        if (h[w_magic] != seam_magic || h[1] != sequence || boundary >= map.stages() - 1U ||
            h[w_cut] != map.cuts[static_cast<std::size_t>(boundary) + 1U].wire() || h[w_identity] != identity ||
            h[w_format] != static_cast<std::uint64_t>(format) ||
            h[w_rows] == 0U || h[w_rows] > max_rows || h[w_bytes] != h[w_rows] * row_bytes)
            throw std::runtime_error("layer pipeline stage seam header mismatch (model, plan, prompt, cut or window)");
        return static_cast<std::size_t>(h[w_bytes]);
    };
}

// One-node frames of an interleaved map (the identity emulation): every stage runs on this process, a seam frame is
// kept per (chunk, boundary) from its producer step to its consumer step. Same acquire / release surface as
// StagePipes, host payloads (no staging); [1] carries the chunk and [43] the boundary, as on the pair wire.
class LocalStageFrames {
public:
    LocalStageFrames(StageMap map, std::uint64_t chunks) : map_(std::move(map)), chunks_(chunks) {
        for (std::uint64_t base = 0; base < chunks_; base += stage_group_chunks)
            for (std::uint32_t s = 0; s < map_.stages(); ++s)
                for (std::uint64_t c = base; c < std::min<std::uint64_t>(chunks_, base + stage_group_chunks); ++c)
                    order_.push_back({s, c});
    }
    [[nodiscard]] unsigned rank() const { return 0U; }
    [[nodiscard]] const StageMap& map() const { return map_; }
    [[nodiscard]] std::uint64_t chunks() const { return chunks_; }
    // Groups of stage_group_chunks chunks, stage-major inside a group: the merge of every rank's StagePipes order; it
    // respects (s - 1, c) -> (s, c) and (s, c - 1) -> (s, c).
    [[nodiscard]] std::span<const StageStep> order() const { return order_; }
    // The one-node twin of StagePipes::InFrame: the only way to read a saved seam; released after the load fence.
    class InFrame {
    public:
        InFrame(InFrame&& other) noexcept
            : frames_(std::exchange(other.frames_, nullptr)), frame_(other.frame_), chunk_(other.chunk_),
              boundary_(other.boundary_) {}
        InFrame(const InFrame&) = delete;
        InFrame& operator=(const InFrame&) = delete;
        InFrame& operator=(InFrame&&) = delete;
        ~InFrame() {
            if (frames_) frames_->held_in_ = false;  // not consumed (an exception): the seam stays saved
        }
        PipeFrame& frame() const {
            if (!frames_) throw std::logic_error("local stage frames: input frame used after its release");
            return *frame_;
        }
        void release() {
            if (!frames_) throw std::logic_error("local stage frames: input frame released twice");
            std::exchange(frames_, nullptr)->release_in(chunk_, boundary_);
        }

    private:
        friend class LocalStageFrames;
        InFrame(LocalStageFrames& owner, PipeFrame& slot, std::uint64_t chunk, std::uint32_t boundary) noexcept
            : frames_(&owner), frame_(&slot), chunk_(chunk), boundary_(boundary) {}
        LocalStageFrames* frames_;
        PipeFrame* frame_;
        std::uint64_t chunk_;
        std::uint32_t boundary_;
    };
    [[nodiscard]] InFrame load_in(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_) throw std::logic_error("local stage frames: one input frame at a time");
        const auto found = frames_.find(Key{chunk, boundary});
        if (found == frames_.end()) throw std::logic_error("local stage frames: no saved seam for this (stage, chunk) step");
        held_in_ = true;
        return InFrame(*this, found->second, chunk, boundary);
    }
    PipeFrame& acquire_out(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_) throw std::logic_error("local stage frames: release the step's input frame before acquiring its output");
        if (chunk >= chunks_ || boundary + 1U >= map_.stages()) throw std::logic_error("local stage frames: no such seam");
        const auto [slot, fresh] = frames_.try_emplace(Key{chunk, boundary});
        if (!fresh) throw std::logic_error("local stage frames: seam saved twice");
        slot->second.header[1] = chunk;
        slot->second.header[43] = boundary;
        return slot->second;
    }
    void release_out(std::uint64_t, std::uint32_t) {}
    void finish() {
        if (held_in_ || !frames_.empty()) throw std::logic_error("local stage frames: a seam was never consumed");
    }

private:
    using Key = std::pair<std::uint64_t, std::uint32_t>;  // (chunk, boundary)
    void release_in(std::uint64_t chunk, std::uint32_t boundary) {
        if (!held_in_ || !frames_.erase(Key{chunk, boundary})) throw std::logic_error("local stage frames: release of a frame not held");
        held_in_ = false;
    }
    StageMap map_;
    std::uint64_t chunks_ = 0;
    std::vector<StageStep> order_;
    std::map<Key, PipeFrame> frames_;
    bool held_in_ = false;
};

namespace detail {
// The one step loop of an interleaved prefill, over StagePipes (a pair rank) or LocalStageFrames (one node).
// range form: load + check + seam + fence + release_in, layers, acquire_out + stamp + seam + seal + release_out.
// step form: the engine runs its step and calls the port; the port runs the same acquire / release order.
template <class Frames>
PrefillStats run_stage_steps(const StageMap& map, unsigned rank, std::span<const Window> ws, std::span<const std::uint32_t> prompt,
                             std::uint64_t identity, Frames& frames, const StageOps& ops) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    if (static_cast<bool>(ops.range) == static_cast<bool>(ops.step))
        throw std::invalid_argument("layer pipeline: a stage map binds exactly one of ops.range and ops.step");
    if (ws.empty()) throw std::invalid_argument("layer pipeline: a stage prefill needs a window");
    for (const auto& w : ws)
        if (w.rows == 0U || std::size_t(w.start) + w.rows > prompt.size())
            throw std::invalid_argument("layer pipeline: a stage window is empty or outside the prompt");
    if (frames.rank() != rank || frames.chunks() != ws.size() || frames.map().world != map.world || frames.map().cuts != map.cuts)
        throw std::invalid_argument("layer pipeline: stage pipes were built for another rank, map or window count");
    const std::uint32_t last_stage = map.stages() - 1U;
    PrefillStats stats;
    stats.window_ms.assign(ws.size(), 0.0);
    const auto begin = Clock::now();
    for (const auto step : frames.order()) {
        const auto& win = ws[static_cast<std::size_t>(step.chunk)];
        const auto tokens = prompt.subspan(win.start, win.rows);
        const auto bytes = std::size_t(win.rows) * ops.row_bytes;
        const bool head = step.stage == last_stage && step.chunk + 1U == ws.size();
        const auto t0 = Clock::now();
        // The step's input: acquire, engine copy, fence (the slot is reused only after its rows are in the engine),
        // release, all before the step may acquire its output.
        const auto load = [&](const StageSeamPort::Copy& copy) {
            const std::uint32_t boundary = step.stage - 1U;
            const auto w0 = Clock::now();
            auto in = frames.load_in(step.chunk, boundary);
            stats.wait_ms += ms(Clock::now() - w0);
            copy(in.frame());
            if (ops.fence) ops.fence();
            in.release();   // before this step's compute and output acquire (the frames refuse hold-and-wait)
        };
        const auto save = [&](const StageSeamPort::Copy& copy) {
            const auto s0 = Clock::now();
            auto& frame = frames.acquire_out(step.chunk, step.stage);   // the frames own [1], [41], [43], [44]
            copy(frame);
            frames.release_out(step.chunk, step.stage);
            stats.seal_ms += ms(Clock::now() - s0);
        };
        if (ops.step) {
            bool loaded = false, saved = false;
            const StageSeamPort port{
                [&](const StageSeamPort::Copy& copy) {
                    if (step.stage == 0U || loaded || saved)
                        throw std::logic_error("layer pipeline step: a stage loads its input seam once, before its save (none on stage 0)");
                    loaded = true;
                    load(copy);
                },
                [&](const StageSeamPort::Copy& copy) {
                    if (step.stage == last_stage || saved || (step.stage != 0U && !loaded))
                        throw std::logic_error("layer pipeline step: a stage saves its output seam once, after its load (none on the last stage)");
                    saved = true;
                    save(copy);
                }};
            ops.step(step, win, head, port);
            if ((step.stage != 0U && !loaded) || (step.stage != last_stage && !saved))
                throw std::logic_error("layer pipeline step: the engine skipped a seam of its stage step");
        } else {
            if (step.stage > 0U) load([&](PipeFrame& frame) {
                const auto& h = frame.header;
                if (h[w_start] != win.start || h[w_rows] != win.rows || h[w_tokens] != fnv(14695981039346656037ULL, tokens) ||
                    h[w_format] != static_cast<std::uint64_t>(ops.seam_format))
                    throw std::runtime_error("layer pipeline stage seam window does not match this stage's window (position, rows, tokens)");
                ops.seam(frame, false, bytes);
            });
            ops.range(tokens, win, map.cuts[step.stage].layer, map.cuts[step.stage + 1U].layer, head);
            if (step.stage < last_stage) save([&](PipeFrame& frame) {
                auto& h = frame.header;
                h[w_magic] = seam_magic; h[w_start] = win.start; h[w_rows] = win.rows; h[w_bytes] = bytes; h[w_identity] = identity;
                h[w_tokens] = fnv(14695981039346656037ULL, tokens); h[w_cut] = map.cuts[step.stage + 1U].wire();
                h[w_format] = static_cast<std::uint64_t>(ops.seam_format);
                frame.resize(bytes);
                ops.seam(frame, true, bytes);
                if (frame.staging) frame.staging->seal(bytes);
            });
        }
        stats.window_ms[static_cast<std::size_t>(step.chunk)] += ms(Clock::now() - t0);
    }
    frames.finish();
    stats.total_ms = ms(Clock::now() - begin);
    return stats;
}
} // namespace detail

// One prefill on this rank over `pipes` (built for the same map with chunks == ws.size() and options.validate =
// stage_validator for the range form, the engine's validator for the step form). Engine hooks: ops.range (layers of
// one stage) + ops.seam, or ops.step (inline seams); ops.fence. `ws`: the engine's windows in prompt order (the same
// windows on every stage and on the single-rank path: the bits depend on them).
inline PrefillStats prefill(const StageMap& map, unsigned rank, std::span<const Window> ws, std::span<const std::uint32_t> prompt,
                            std::uint64_t identity, StagePipes& pipes, const StageOps& ops) {
    check_stage_map(map, rank, true);
    return detail::run_stage_steps(map, rank, ws, prompt, identity, pipes, ops);
}
inline PrefillStats prefill(const StageMap& map, unsigned rank, std::span<const std::uint32_t> prompt, std::uint32_t width,
                            std::uint64_t identity, StagePipes& pipes, const StageOps& ops) {
    const auto ws = windows(prompt.size(), width);
    return prefill(map, rank, std::span<const Window>(ws), prompt, identity, pipes, ops);
}
// The same steps on one node (identity emulation of the pair): every stage of `map` in LocalStageFrames order. A
// one-stage map (cuts 0, layers) runs the step loop unsplit (no seam), the reference of the emulation itself.
inline PrefillStats prefill_local(const StageMap& map, std::span<const Window> ws, std::span<const std::uint32_t> prompt,
                                  std::uint64_t identity, const StageOps& ops) {
    if (map.stages() > 1U) check_stage_map(map, 0U, true);
    else if (map.cuts.size() != 2U || map.cuts.front() != StageCut(0U) || map.cuts.back().half || map.cuts.back().layer == 0U)
        throw std::invalid_argument("layer pipeline: a one-stage local map spans 0..layers with whole-layer cuts");
    LocalStageFrames frames(map, ws.size());
    return detail::run_stage_steps(map, 0U, ws, prompt, identity, frames, ops);
}

// Greedy decode over the same map. Seams move to the next rank, wrapping from the last rank to rank 0
// between virtual rounds. The final head sends each ID back up the rank line. The duplex links can be
// reused after StagePipes::finish(); a map with one stage per rank needs no wrap link.
inline DecodeStats decode(const StageMap& map, unsigned rank, std::uint32_t first_token, std::uint32_t count,
                          const Link* up, const Link* down, const DecodeOps& ops) {
    check_stage_map(map, rank, static_cast<bool>(ops.range));
    const std::uint32_t stages = map.stages();
    const bool head_rank = map.owner(stages - 1U) == rank;
    const bool wraps = map.virtual_stages() > 1U;
    if ((!up && (rank != 0U || wraps)) || (!down && (!head_rank || wraps)))
        throw std::invalid_argument("layer pipeline: missing interleaved decode link");
    if (ops.visit_token || ops.allow_early_stop)
        throw std::invalid_argument("layer pipeline: StageMap decode does not support visit_token or allow_early_stop");
    if (ops.seam_format == SeamFormat::bf16_exact && ops.row_bytes % sizeof(float) != 0U)
        throw std::invalid_argument("layer pipeline: exact BF16 decode seam requires FP32-aligned row_bytes");
    const std::size_t wire_bytes = seam_wire_bytes(ops.row_bytes, ops.seam_format);
    std::vector<std::byte> message(decode_header_bytes + wire_bytes);
    detail::DecodeWire wire{ops};
    const auto relay = [&](std::uint32_t token, std::uint64_t step) {
        std::uint64_t words[4] = {token_magic, step, token, 0};
        if (!head_rank) {
            down->receive(std::as_writable_bytes(std::span(words)));
            if (words[0] != token_magic || words[1] != step || words[3] != 0U)
                throw std::runtime_error("layer pipeline token relay out of order");
        }
        if (rank != 0U) up->send(std::as_bytes(std::span(words)));
        return static_cast<std::uint32_t>(words[2]);
    };
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    DecodeStats out;
    if (count == 0U) return out;
    std::uint32_t token = relay(head_rank ? first_token : 0U, 0U);
    out.ids.push_back(token);
    const bool can_guess = map.owner(0U) == rank && !head_rank && ops.guess && ops.rewind;
    std::vector<std::byte> guessed_row(can_guess ? wire_bytes : 0U);
    bool ready = false;
    for (std::uint64_t step = 1; step < count; ++step) {
        for (std::uint32_t s = 0; s < stages; ++s) {
            if (map.owner(s) != rank) continue;
            if (s > 0U) {
                up->receive(message);
                std::uint64_t h[4];
                std::memcpy(h, message.data(), sizeof h);
                SeamCrc crc; crc.update(std::span(message).subspan(decode_header_bytes));
                if (h[0] != hidden_magic || h[1] != step * stages + s - 1U || h[2] != wire_bytes || h[3] != crc.value())
                    throw std::runtime_error("layer pipeline decode row mismatch (order, size or CRC)");
                wire.import_row(std::span<const std::byte>(message).subspan(decode_header_bytes));
            }
            if (s != 0U || !ready)
                ops.range(token, map.cuts[s].layer, map.cuts[s + 1U].layer, s + 1U == stages);
            if (s + 1U < stages) {
                auto row = std::span(message).subspan(decode_header_bytes);
                if (s == 0U && ready) std::ranges::copy(guessed_row, row.begin());
                else wire.export_row(row);
                SeamCrc crc; crc.update(std::span<const std::byte>(message).subspan(decode_header_bytes));
                const std::uint64_t h[4] = {hidden_magic, step * stages + s, wire_bytes, crc.value()};
                std::memcpy(message.data(), h, sizeof h);
                down->send(message);
            }
        }
        std::uint32_t guess = 0U;
        const bool guessed = can_guess && step + 1U < count && ops.guess(token, guess);
        if (guessed) {
            ops.range(guess, map.cuts[0].layer, map.cuts[1].layer, false);
            wire.export_row(guessed_row);
            ++out.guesses;
        }
        token = relay(head_rank ? ops.top() : 0U, step);
        ready = guessed && guess == token;
        if (ready) ++out.hits;
        else if (guessed) ops.rewind();
        out.ids.push_back(token);
    }
    out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}
inline DecodeStats decode(const StageMap& map, unsigned rank, std::uint32_t first_token, std::uint32_t count,
                          const Link& peer, const DecodeOps& ops) {
    if (map.world != 2U) throw std::invalid_argument("layer pipeline: interleaved decode with one peer requires world 2");
    return decode(map, rank, first_token, count, &peer, &peer, ops);
}
} // namespace strix::pair::layers
