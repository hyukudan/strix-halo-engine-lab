#pragma once
// Hy4 adapter of the pair prime on a whole-model tensor-parallel rank (shared by strix-hy4-rank and strix-hy4-rows): the
// prompt windows of the one-node plan as the shared layer-stage pipeline (strix/pair/layer_pipeline.hpp StageMap +
// strix/pair/relayout.hpp) or the shared context-parallel window ring (strix/pair/window_ring.hpp) over the pair's host
// transport, the drafter's teacher rows replayed, the tail as steps; both ranks end with every cache row and the same
// anchor. Bits = the one-node prime at the same rows (each window runs the one-node kernels on the one-node inputs).
// Only the Forward calls live here; the pipeline, ring, relayout and their win rule are the shared ones.
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/dist/transport.hpp"
#include "strix/pair/wire_mode.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/relayout.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/pair/window_ring.hpp"
#include "xport/hip_pipe_staging.hpp"
#include "xport/tp_gather_hip.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::hy4::hipbind::prime {

[[nodiscard]] inline bool ring_auto_width() {
    static const bool enabled = strix::envcfg::flag("STRIX_HY4_RING_AUTO_WIDTH", true);
    return enabled;
}

[[nodiscard]] inline std::uint32_t ring_width(std::uint32_t prefix, std::uint32_t cap) {
    return ring_auto_width() ? strix::pair::ring::pair_width(prefix, cap, kPromptRule.align,
                                                             strix::pair::relayout::kStagePrimeMinRows)
                             : cap;
}

// --prefill-route on a TP pair: the gather's transport, this rank, the pack identity and the prompt rows.
struct PairPrime {
    strix::xport::tp_gather::HipPairGather* gather = nullptr;
    // Optional transport provider (e.g. serve::HipTpGather::host_transport, draining the channel first).
    // Takes precedence over `gather` when set.
    std::function<strix::dist::Transport&()> host_transport{};
    unsigned rank = 0;
    std::string route = "auto";  // auto | stages | one | ring
    std::string pack;            // pack identity in the request digest (file size)
    std::uint32_t rows = 0;      // --prompt-rows (the windows)
    // Optional cooperative cancellation predicate polled between layers of the window ring (TP2 served).
    std::function<bool()> cancelled{};
};
// The prime's anchor (greedy id after the last prompt token) and the logits it came from. The caller finishes the
// drafter's prompt (PromptFeed::finish_prompt(anchor)); the prime installed it. When `cancelled` is true, the ring
// aborted cooperatively with the shared transport aligned and the forward reset to position 0.
struct Prime {
    std::uint32_t anchor = 0;
    std::vector<float> logits;
    bool cancelled = false;
};
enum class Route { one, stages, ring };

[[nodiscard]] inline bool valid_route(const std::string& r) { return r == "auto" || r == "stages" || r == "one" || r == "ring"; }

// The route of a batched prompt of `prompt` tokens on this pair: an explicit word, else (auto) the ring where the shared
// rule relayout::stage_prime_wins holds (>= 2 full windows of >= its minimum rows; the ring beats the stages at the same
// bits: pair 8K 6.15 vs 8.8-9.1 s, 32K 23.5 vs 25.7 s, same tickets), else one node.
[[nodiscard]] inline Route route_for(const Forward& f, std::size_t prompt, const PairPrime& sp) {
    if (sp.route == "one") return Route::one;
    if (sp.route == "ring") return Route::ring;
    if (sp.route == "stages") return Route::stages;
    const auto prefix = f.window_rows(static_cast<std::uint32_t>(prompt));
    const auto width = ring_width(prefix, sp.rows);
    return width && strix::pair::relayout::stage_prime_wins(prefix / width, width) ? Route::ring : Route::one;
}
[[nodiscard]] inline const char* route_name(Route r) { return r == Route::ring ? "ring" : r == Route::stages ? "stages" : "one"; }

namespace detail {
inline std::uint32_t argmax(const float* v, std::size_t n) {  // first max, lowest token on ties (the device greedy rule)
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return static_cast<std::uint32_t>(best);
}
inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline strix::dist::Transport& prime_transport(const PairPrime& sp) {
    if (sp.host_transport) return sp.host_transport();
    if (sp.gather) return sp.gather->host_transport();
    throw std::invalid_argument("hy4 prime: missing pair transport");
}
struct ClearPromptHidden {
    Forward& f;
    ~ClearPromptHidden() { f.set_prompt_hidden({}); }
};
}  // namespace detail

inline void swap_words(strix::dist::Transport& t, unsigned rank, std::span<const std::byte> mine, std::span<std::byte> peer) {
    if (rank == 0U) {
        t.send(mine);
        t.receive(peer);
    } else {
        t.receive(peer);
        t.send(mine);
    }
}

// The end of a pair prime once every window's caches are on this rank: the drafter's teacher pass over the windows' rows
// (host `hidden`, prompt order, as prefill() feeds them), position Pw, then the tail as TP steps (or the last window's
// logits), the anchor.
struct PrimeEnd {
    std::uint32_t anchor = 0;
    double block_ms = 0, tail_ms = 0;
};
inline PrimeEnd prime_end(Forward& f, const std::vector<std::uint32_t>& prompt, rows::PromptFeed* mtp, std::uint32_t Pw,
                   std::uint32_t W, const std::vector<strix::pair::layers::Window>& chunks, const std::vector<float>& hidden,
                   std::vector<float>& logits, std::uint32_t skipped = 0U) {
    const double t0 = detail::now_ms();
    const std::size_t h = f.config().hidden;
    const auto stream = static_cast<hipStream_t>(f.stream_handle());
    if (mtp) {
        mtp->install(prompt);  // position 0: the teacher rows' first position
        if (skipped) mtp->skip_prefix(skipped);
        if (spec::mtp_defer::decode_phase_priming()) mtp->defer_prompt(prompt.size());
    }
    f.seat(Pw);
    if (mtp && skipped < Pw) {  // the block's teacher pass: the windows' rows in prompt order, as prefill() feeds them
        float* dev = f.alloc_f32(std::size_t{W} * h);
        try {
            for (const auto& w : chunks) {
                if (hipMemcpyAsync(dev, hidden.data() + std::size_t{w.start - skipped} * h, std::size_t{w.rows} * h * sizeof(float), hipMemcpyHostToDevice,
                                   stream) != hipSuccess)
                    throw std::runtime_error("pair prime: teacher rows upload");
                f.feed_prompt_hidden(dev, w.start, w.rows);
            }
            f.sync();
        } catch (...) {
            f.free_f32(dev);
            throw;
        }
        f.free_f32(dev);
    }
    const double t_block = detail::now_ms();
    if (Pw != prompt.size()) logits = f.prompt_tail(std::span<const std::uint32_t>(prompt).subspan(Pw));
    const auto anchor = detail::argmax(logits.data(), logits.size());
    return {anchor, t_block - t0, detail::now_ms() - t_block};
}

// The pair prime as layer stages on this rank's whole-model forward (both ranks, same point, same prompt): the windows
// of the one-node prompt plan through the shared stage pipeline (StageMap default_stage_map, StagePipes over a LinkMux on
// the gather's transport), every layer's caches re-laid out to both ranks (strix/pair/relayout.hpp), the head rank's
// teacher rows to a drafting peer and replayed into the drafter (the same block calls in the same order as prefill()),
// the anchor logits from the last window's head (no tail) or the tail as TP steps. Bits = the one-node prime.
inline Prime prime_stages(Forward& f, const std::vector<std::uint32_t>& prompt, rows::PromptFeed* mtp,
                           const PairPrime& sp) {
    namespace layers = strix::pair::layers;
    namespace relayout = strix::pair::relayout;
    const double t0 = detail::now_ms();
    auto& t = detail::prime_transport(sp);
    const unsigned rank = sp.rank;
    f.reset();
    const auto P = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t Pw = f.window_rows(P), W = sp.rows;
    if (Pw == 0U) throw std::invalid_argument("--prefill-route stages: the prompt has no full window");
    const std::size_t h = f.config().hidden;
    const auto chunks = layers::windows(Pw, W);
    const auto map = strix::pair::default_stage_map(f.config().layers, chunks.size());
    layers::check_stage_map(map, rank, true);
    const auto seam_format = f.seam_format();
    const std::uint64_t identity = layers::fnv(
        layers::fnv(14695981039346656037ULL, "hy4-prime|" + sp.pack + "|" + map.text() + "|" + std::to_string(W) +
                                                 (seam_format == layers::SeamFormat::bf16_exact ? "|bf16" : "|fp32")),
        std::span<const std::uint32_t>(prompt));
    // which ranks draft (their teacher pass needs the head rank's rows); doubles as the start barrier of the pipes
    std::array<std::uint64_t, 2> mine{identity, mtp ? 1ULL : 0ULL}, peer{};
    swap_words(t, rank, std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    if (peer[0] != identity) throw std::runtime_error("--prefill-route stages: the ranks prime different requests");
    const bool head_rank = rank == map.owner(map.stages() - 1U), no_tail = Pw == P;
    std::vector<float> hidden;
    const auto stream = static_cast<hipStream_t>(f.stream_handle());
    std::vector<float> logits;
    {
        detail::ClearPromptHidden clear_hidden{f};
        if (head_rank && (mtp || peer[1] != 0U)) {
            hidden.resize(std::size_t{Pw} * h);
            f.set_prompt_hidden([&hidden, h, stream](const float* rows, std::uint32_t p0, std::uint32_t n) {
                if (hipMemcpyAsync(hidden.data() + std::size_t{p0} * h, rows, std::size_t{n} * h * sizeof(float), hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    throw std::runtime_error("--prefill-route stages: teacher rows read");
            });
        }
        layers::StageOps ops;
        const std::size_t row_bytes = f.seam_row_bytes();
        ops.row_bytes = row_bytes;
        ops.seam_format = seam_format;
        ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
            const auto& l = f.range_window(tok, w.start, a, b, head && no_tail);
            if (head && no_tail) logits = l;
        };
        ops.seam = [&f](strix::pair::PipeFrame& fr, bool save, std::size_t bytes) { fr.staging->copy(save, 0, f.range_seam(), bytes); };
        ops.fence = [&f] { f.sync(); };
        const bool delivery_verified = strix::pair::agreed_delivery_verified(t);  // negotiate raw before LinkMux starts its reader
        strix::pair::LinkMux mux([&t](std::span<const std::byte> d) { t.send(d); }, [&t](std::span<std::byte> d) { t.receive(d); },
                                 [&t](const std::string& why) { t.abort(why); }, 2U, std::size_t{16} << 20U);
        const auto channel = [&mux](std::uint32_t ch) {
            return strix::pair::PipeLink{[&mux, ch](std::span<const std::byte> d) { mux.send(ch, d); },
                                         [&mux, ch](std::span<std::byte> d) { mux.receive(ch, d); },
                                         [&mux] { mux.abort("hy4 stage prime pipe stopped"); }};
        };
        strix::pair::PipeOptions po;
        po.validate = layers::stage_validator(identity, map, W, row_bytes, seam_format);
        po.profile_label = "hy4-stage-prime";
        po.delivery_verified = delivery_verified;  // negotiated, both ranks the same
        auto pipes = std::make_unique<strix::pair::StagePipes>(
            rank, map, chunks.size(), channel(0U), channel(1U), std::move(po), [stream, W, row_bytes] {
                return strix::pair::make_hip_pipe_staging(std::size_t{W} * row_bytes, [stream] { return stream; });
            });
        (void)layers::prefill(map, rank, std::span<const std::uint32_t>(prompt.data(), Pw), W, identity, *pipes, ops);
        f.sync();
        pipes.reset();
        mux.close();
    }
    const double t_stages = detail::now_ms();
    const auto plan = relayout::plan(map, rank, [&f, Pw](std::uint32_t l) { return f.cache_bytes(l, Pw); });
    relayout::Link lk{[&t](std::span<const std::byte> b) { t.send(b); }, [&t](std::span<std::byte> b) { t.receive(b); },
                      [&t](const std::string& why) { t.abort(why); }};
    relayout::Io io{[&f, Pw](std::uint32_t l, std::span<std::byte> out) { f.export_cache(l, Pw, out); },
                    [&f, Pw](std::uint32_t l, std::span<const std::byte> in) { f.import_cache(l, Pw, in); }};
    const auto rs = relayout::exchange(map, rank, identity, plan, lk, io);
    const double t_relayout = detail::now_ms();
    // the head rank's teacher rows to a drafting peer, its anchor logits (no tail) to the peer
    if (head_rank && peer[1] != 0U) t.send(std::as_bytes(std::span(hidden)));
    if (!head_rank && mtp) {
        hidden.resize(std::size_t{Pw} * h);
        t.receive(std::as_writable_bytes(std::span(hidden)));
    }
    if (no_tail) {
        if (head_rank) t.send(std::as_bytes(std::span(logits)));
        else {
            logits.resize(f.config().vocab);
            t.receive(std::as_writable_bytes(std::span(logits)));
        }
    }
    const double t_hidden = detail::now_ms();
    const auto end = prime_end(f, prompt, mtp, Pw, W, chunks, hidden, logits);
    const double t_end = detail::now_ms();
    std::printf("STAGES rank %u map %s windows %zu rows %u tail %u: stages %.1f relayout %.1f (sent %.1f MB, received %.1f MB) "
                "teacher+logits %.1f block %.1f tail %.1f total %.1f ms\n",
                rank, map.text().c_str(), chunks.size(), W, P - Pw, t_stages - t0, t_relayout - t_stages, static_cast<double>(rs.sent) / 1e6,
                static_cast<double>(rs.received) / 1e6, t_hidden - t_relayout, end.block_ms, end.tail_ms, t_end - t0);
    return {end.anchor, std::move(logits)};
}

// The pair prime as a context-parallel window ring (strix/pair/window_ring.hpp) on this rank's whole-model forward (both
// ranks, same point, same prompt): window k of the one-node prompt plan runs on rank k % 2 through every layer (resident
// range_window per layer); before layer L its rank loads the peer's layer-L cache rows of window k-1 (export_rows /
// import_rows: every slot window k-1 wrote), and the last window's rows cross once more, so both ranks end with every
// cache row: no relayout. Each window runs the one-node kernels on the one-node inputs: bits = the one-node prime at the
// same rows. Each rank's own windows' teacher rows go to a drafting peer; the last window's head logits (no tail) to the
// peer; the tail as TP steps.
inline Prime prime_ring(Forward& f, const std::vector<std::uint32_t>& prompt, rows::PromptFeed* mtp,
                         const PairPrime& sp) {
    namespace layers = strix::pair::layers;
    namespace ring = strix::pair::ring;
    const double t0 = detail::now_ms();
    auto& t = detail::prime_transport(sp);
    const unsigned rank = sp.rank;
    f.reset();
    const auto P = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t Pw = f.window_rows(P), W = ring_width(Pw, sp.rows);
    const auto chunks = layers::windows(Pw, W);
    if (chunks.size() < 2U) throw std::invalid_argument("--prefill-route ring: the prompt needs two full windows of --prompt-rows");
    const std::size_t h = f.config().hidden;
    const std::uint32_t L = f.config().layers;
    const auto seam_format = f.seam_format();
    const std::uint64_t identity = layers::fnv(
        layers::fnv(14695981039346656037ULL, "hy4-ring|" + sp.pack + "|" + std::to_string(L) + "|" + std::to_string(W) +
                                                 (seam_format == layers::SeamFormat::bf16_exact ? "|bf16" : "|fp32")),
        std::span<const std::uint32_t>(prompt));
    // Bit 0 requests teacher rows. Bit 1 permits compact replay only if both ranks agree.
    const bool compact_ok = strix::envcfg::flag("STRIX_HY4_TP2_LAST_ROW_ONLY", false) && (!mtp || mtp->last_row_only());
    std::array<std::uint64_t, 2> mine{identity, (mtp ? 1ULL : 0ULL) | (compact_ok ? 2ULL : 0ULL)}, peer{};
    swap_words(t, rank, std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    if (peer[0] != identity) throw std::runtime_error("--prefill-route ring: the ranks prime different requests");
    const bool no_tail = Pw == P;
    const std::size_t last = chunks.size() - 1U;
    const bool peer_feed = (peer[1] & 1U) != 0U;
    const bool compact = compact_ok && (peer[1] & 2U) != 0U && (mtp || peer_feed);
    // A serial tail supplies the final row itself. Keep the ring sink installed for prompt selection capture.
    const std::uint32_t skipped = compact ? Pw - (no_tail ? 1U : 0U) : 0U;
    const auto teacher_rows = [&](std::size_t k) {
        return compact ? layers::Window{skipped, Pw - skipped} : chunks[k];
    };
    std::vector<float> hidden;
    const auto stream = static_cast<hipStream_t>(f.stream_handle());
    std::vector<float> logits;
    ring::Stats rs;
    {
        detail::ClearPromptHidden clear_hidden{f};
        if (mtp || peer_feed) {
            hidden.resize(std::size_t{Pw - skipped} * h);
            f.set_prompt_hidden([&hidden, h, stream, skipped](const float* rows, std::uint32_t p0, std::uint32_t n) {
                if (p0 + n <= skipped) return;
                if (p0 < skipped) {
                    rows += std::size_t{skipped - p0} * h;
                    n -= skipped - p0;
                    p0 = skipped;
                }
                if (hipMemcpyAsync(hidden.data() + std::size_t{p0 - skipped} * h, rows, std::size_t{n} * h * sizeof(float), hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    throw std::runtime_error("--prefill-route ring: teacher rows read");
            });
        }
        f.record_prompt(std::span<const std::uint32_t>(prompt.data(), Pw));
        for (std::size_t k = rank; k < chunks.size(); k += 2U)
            f.prefetch_engram_window(chunks[k].start, chunks[k].rows);
        std::size_t max_row_bytes = 0U;
        for (std::uint32_t l = 0; l < L; ++l) {
            max_row_bytes = std::max(max_row_bytes,
                                     static_cast<std::size_t>(f.rows_bytes(l, chunks.front().start, chunks.front().start + chunks.front().rows)));
            if (chunks.back().rows != chunks.front().rows) {
                max_row_bytes = std::max(max_row_bytes,
                                         static_cast<std::size_t>(f.rows_bytes(l, chunks.back().start, chunks.back().start + chunks.back().rows)));
            }
        }
        ring::Ops ops;
        ops.run = [&](std::size_t k, const layers::Window& w, std::uint32_t l) {
            const bool head = no_tail && k == last && l + 1U == L;
            const auto& lg = f.range_window(std::span<const std::uint32_t>(prompt.data() + w.start, w.rows), w.start, l, l + 1U, head, true);
            if (head) logits = lg;
        };
        ops.bytes = [&f](const layers::Window& w, std::uint32_t l) { return static_cast<std::size_t>(f.rows_bytes(l, w.start, w.start + w.rows)); };
        ops.save = [&f](const layers::Window& w, std::uint32_t l, std::span<std::byte> out) { f.export_rows(l, w.start, w.start + w.rows, out); };
        ops.save_async = [&f](const layers::Window& w, std::uint32_t l, std::span<std::byte> out) {
            return f.export_rows_async(l, w.start, w.start + w.rows, out);
        };
        ops.load = [&f](const layers::Window& w, std::uint32_t l, std::span<const std::byte> in) {
            f.import_rows(l, w.start, w.start + w.rows, in);
        };
        ops.load_async = [&f](const layers::Window& w, std::uint32_t l, std::span<const std::byte> in) {
            return f.import_rows_async(l, w.start, w.start + w.rows, in);
        };
        ops.cancelled = sp.cancelled;
        ops.allocator.allocate = [&f](std::size_t bytes) { return f.alloc_ring_pinned(bytes); };
        ops.allocator.deallocate = [&f](std::byte* ptr) { f.free_ring_pinned(ptr); };
        ops.allocator.min_slab_bytes = max_row_bytes;
        strix::pair::LinkMux mux([&t](std::span<const std::byte> d) { t.send(d); }, [&t](std::span<std::byte> d) { t.receive(d); },
                                 [&t](const std::string& why) { t.abort(why); }, 1U, std::size_t{16} << 20U);
        const ring::Link lk{[&mux](std::span<const std::byte> d) { mux.send(0U, d); }, [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                            [&mux](const std::string& why) { mux.abort(why); }};
        struct SyncOnFailure {
            hipStream_t stream;
            ~SyncOnFailure() { if (stream) (void)hipStreamSynchronize(stream); }
        } guard{stream};
        rs = ring::prefill(chunks, L, rank, identity, lk, ops, 16U);
        mux.close();
        f.sync();
        guard.stream = nullptr;
    }
    if (rs.cancelled) {
        f.reset();
        return {0U, {}, true};
    }
    const double t_ring = detail::now_ms();
    // The mux is closed. A local packing failure must wake the peer blocked on the raw link.
    const strix::dist::PairAbortOnUnwind abort_peer(&t, rank);
    // each rank's own windows' teacher rows to a drafting peer (rank 0 sends first: no crossing sends on the raw link;
    // output_norm values are exact BF16, so bf16_exact halves teacher wire traffic at 0-ULP).
    std::vector<std::byte> teacher_wire;
    const auto send_own = [&] {
        for (std::size_t k = rank; k < chunks.size(); k += 2U) {
            if (compact && (!no_tail || k != last)) continue;
            const auto w = teacher_rows(k);
            const auto src = std::span<const float>(hidden.data() + std::size_t{w.start - skipped} * h, std::size_t{w.rows} * h);
            if (seam_format == layers::SeamFormat::bf16_exact) {
                teacher_wire.resize(strix::pair::bf16_wire::wire_bytes(src.size()));
                layers::pack_seam_bf16_exact(src, teacher_wire);
                t.send(teacher_wire);
            } else {
                t.send(std::as_bytes(src));
            }
        }
    };
    const auto receive_peer = [&] {
        for (std::size_t k = 1U - rank; k < chunks.size(); k += 2U) {
            if (compact && (!no_tail || k != last)) continue;
            const auto w = teacher_rows(k);
            const auto dst = std::span<float>(hidden.data() + std::size_t{w.start - skipped} * h, std::size_t{w.rows} * h);
            if (seam_format == layers::SeamFormat::bf16_exact) {
                teacher_wire.resize(strix::pair::bf16_wire::wire_bytes(dst.size()));
                t.receive(teacher_wire);
                layers::unpack_seam_bf16_exact(teacher_wire, dst);
            } else {
                t.receive(std::as_writable_bytes(dst));
            }
        }
    };
    if (rank == 0U) {
        if (peer_feed) send_own();
        if (mtp) receive_peer();
    } else {
        if (mtp) receive_peer();
        if (peer_feed) send_own();
    }
    if (no_tail) {
        if (rank == ring::owner(last)) t.send(std::as_bytes(std::span(logits)));
        else {
            logits.resize(f.config().vocab);
            t.receive(std::as_writable_bytes(std::span(logits)));
        }
    }
    const double t_hidden = detail::now_ms();
    const auto end = compact ? prime_end(f, prompt, mtp, Pw, 1U, {teacher_rows(last)}, hidden, logits, skipped)
                             : prime_end(f, prompt, mtp, Pw, W, chunks, hidden, logits);
    const double t_end = detail::now_ms();
    std::printf("RING rank %u windows %zu (here %zu) rows %u tail %u: ring %.1f (run %.1f wait %.1f load %.1f save %.1f send-wait %.1f; "
                "sent %.1f MB, received %.1f MB) teacher+logits %.1f block %.1f tail %.1f total %.1f ms\n",
                rank, chunks.size(), rs.windows_here, W, P - Pw, t_ring - t0, rs.run_ms, rs.wait_ms, rs.load_ms, rs.save_ms, rs.send_wait_ms,
                static_cast<double>(rs.sent) / 1e6, static_cast<double>(rs.received) / 1e6, t_hidden - t_ring, end.block_ms, end.tail_ms,
                t_end - t0);
    return {end.anchor, std::move(logits)};
}

// One-node identity emulation of an N-rank stage map (world >= 2, e.g. world = 3 for 3x Strix prefill stages): runs
// every stage of `map` through layers::prefill_local over host seam frames, then replays teacher rows and prompt tail
// via prime_end. Bits = the one-node prefill at the same window width.
inline Prime prime_stages_local(Forward& f, const std::vector<std::uint32_t>& prompt, rows::PromptFeed* mtp,
                                const strix::pair::StageMap& map, std::uint32_t rows) {
    namespace layers = strix::pair::layers;
    const double t0 = detail::now_ms();
    f.reset();
    const auto P = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t Pw = f.window_rows(P);
    if (Pw == 0U || rows == 0U)
        throw std::invalid_argument("stage-map local emulation: prompt needs at least one full --prompt-rows window");
    const auto chunks = layers::windows(Pw, rows);
    if (map.stages() > 1U) layers::check_stage_map(map, 0U, true);
    const auto seam_format = f.seam_format();
    const std::size_t row_bytes = f.seam_row_bytes();
    const std::size_t h = f.config().hidden;
    const bool no_tail = Pw == P;
    const auto stream = static_cast<hipStream_t>(f.stream_handle());
    const std::uint64_t identity = layers::fnv(
        layers::fnv(14695981039346656037ULL, "hy4-local|" + map.text() + "|w" + std::to_string(map.world) + "|" +
                                                 std::to_string(rows) +
                                                 (seam_format == layers::SeamFormat::bf16_exact ? "|bf16" : "|fp32")),
        std::span<const std::uint32_t>(prompt));
    std::vector<float> hidden;
    std::vector<float> logits;
    {
        detail::ClearPromptHidden clear_hidden{f};
        if (mtp) {
            hidden.resize(std::size_t{Pw} * h);
            f.set_prompt_hidden([&hidden, h, stream](const float* dev_rows, std::uint32_t p0, std::uint32_t n) {
                if (hipMemcpyAsync(hidden.data() + std::size_t{p0} * h, dev_rows, std::size_t{n} * h * sizeof(float),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    throw std::runtime_error("stage-map local emulation: teacher rows read");
            });
        }
        layers::StageOps ops;
        ops.row_bytes = row_bytes;
        ops.seam_format = seam_format;
        ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
            const auto& l = f.range_window(tok, w.start, a, b, head && no_tail);
            if (head && no_tail) logits = l;
        };
        ops.seam = [&f, stream](strix::pair::PipeFrame& fr, bool save, std::size_t bytes) {
            if (save) {
                if (hipMemcpyAsync(fr.payload.data(), f.range_seam(), bytes, hipMemcpyDeviceToHost, stream) != hipSuccess)
                    throw std::runtime_error("stage-map local emulation: seam download");
                f.sync();
            } else {
                if (hipMemcpyAsync(f.range_seam(), fr.payload.data(), bytes, hipMemcpyHostToDevice, stream) != hipSuccess)
                    throw std::runtime_error("stage-map local emulation: seam upload");
            }
        };
        ops.fence = [&f] { f.sync(); };
        (void)layers::prefill_local(map, chunks, std::span<const std::uint32_t>(prompt.data(), Pw), identity, ops);
        f.sync();
    }
    const double t_stages = detail::now_ms();
    const auto end = prime_end(f, prompt, mtp, Pw, rows, chunks, hidden, logits);
    const double t_end = detail::now_ms();
    std::printf("STAGES_LOCAL world %u map %s windows %zu rows %u tail %u: stages %.1f block %.1f tail %.1f total %.1f ms\n",
                map.world, map.text().c_str(), chunks.size(), rows, P - Pw, t_stages - t0, end.block_ms, end.tail_ms, t_end - t0);
    return {end.anchor, std::move(logits)};
}

// The routed prime (stages or ring); Route::one is the caller's own one-node prefill.
inline Prime run(Route r, Forward& f, const std::vector<std::uint32_t>& prompt, rows::PromptFeed* mtp, const PairPrime& sp) {
    if (r == Route::ring) return prime_ring(f, prompt, mtp, sp);
    if (r == Route::stages) return prime_stages(f, prompt, mtp, sp);
    throw std::logic_error("hy4 prime: the one-node route is the caller's prefill");
}

}  // namespace strix::hy4::hipbind::prime
