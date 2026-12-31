// strix/pair/window_ring.hpp: a two-rank window-ring prefill of a causal toy model (one by-position cache and one
// sliding ring cache per layer, rows resident between layers) leaves BOTH ranks with every cache slot equal to the
// one-rank sequential prefill, and the last window's output rows equal; odd and even window counts, a short last window,
// a ring that wraps inside a window (attn/cache_rows.hpp slot_spans); one window is refused; an identity disagreement
// makes both ranks throw. The ranks talk through LinkMux over an in-memory byte stream (the binding's link).
#include "strix/attn/cache_rows.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/window_ring.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

namespace cr = strix::attn::cache_rows;
namespace layers = strix::pair::layers;
namespace ring = strix::pair::ring;

std::uint64_t mix(std::uint64_t a, std::uint64_t b) {
    std::uint64_t h = a * 0x9E3779B97F4A7C15ULL + b + 0x632BE59BD9B4E019ULL;
    h ^= h >> 29U;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 32U);
}

// One rank's toy model: layer l writes full[l][p] (by position) and rng[l][p % ring] (sliding window `win`), then each
// row reads every earlier full row and its window of ring rows (causal, inclusive).
struct Toy {
    std::uint32_t P = 0, layers_n = 0, win = 0;
    cr::Rows full_rows{1U, 0U}, ring_rows{1U, 0U};
    std::vector<std::uint32_t> tok;
    std::vector<std::vector<std::uint64_t>> full, rng;
    std::vector<std::uint64_t> x;
    Toy(std::uint32_t p, std::uint32_t width, std::uint32_t nl, std::uint32_t w) : P(p), layers_n(nl), win(w) {
        ring_rows.ring = cr::window_ring(w, width);
        for (std::uint32_t i = 0; i < P; ++i) tok.push_back((i * 2654435761U) % 50021U);
        full.assign(nl, std::vector<std::uint64_t>(P, 0U));
        rng.assign(nl, std::vector<std::uint64_t>(ring_rows.ring, 0U));
        x.assign(P, 0U);
    }
    void run(const layers::Window& w, std::uint32_t l) {
        const std::uint32_t p1 = w.start + w.rows;
        if (l == 0U)
            for (std::uint32_t p = w.start; p < p1; ++p) x[p] = mix(tok[p], 7U);
        for (std::uint32_t p = w.start; p < p1; ++p) {
            full[l][p] = mix(x[p], 2U * l + 1U);
            rng[l][cr::slot(ring_rows, p)] = mix(x[p], 2U * l + 2U);
        }
        std::vector<std::uint64_t> nx(w.rows);
        for (std::uint32_t p = w.start; p < p1; ++p) {
            std::uint64_t acc = x[p];
            for (std::uint32_t q = 0; q <= p; ++q) acc = mix(acc, full[l][q]);
            for (std::uint32_t q = p + 1U > win ? p + 1U - win : 0U; q <= p; ++q) acc = mix(acc, rng[l][cr::slot(ring_rows, q)]);
            nx[p - w.start] = acc;
        }
        std::copy(nx.begin(), nx.end(), x.begin() + w.start);
    }
    // a window's rows of layer l: its full rows, then its ring slots (slot_spans order)
    std::size_t bytes(const layers::Window& w, std::uint32_t) const {
        std::uint64_t n = w.rows;
        const auto s = cr::slot_spans(ring_rows, w.start, std::uint64_t{w.start} + w.rows);
        for (unsigned i = 0; i < s.count; ++i) n += s.span[i].rows;
        return static_cast<std::size_t>(n) * sizeof(std::uint64_t);
    }
    template <class Copy> void pieces(const layers::Window& w, std::uint32_t l, Copy&& copy) {
        std::size_t at = 0;
        copy(full[l].data() + w.start, w.rows, at);
        at += w.rows;
        const auto s = cr::slot_spans(ring_rows, w.start, std::uint64_t{w.start} + w.rows);
        for (unsigned i = 0; i < s.count; ++i) {
            copy(rng[l].data() + s.span[i].slot, static_cast<std::size_t>(s.span[i].rows), at);
            at += static_cast<std::size_t>(s.span[i].rows);
        }
    }
    // Verify 1-token post-prefill decode logits at position `P` using only this rank's local KV (0 B relayout).
    std::uint64_t decode_next_logit(std::uint32_t next_tok) const {
        std::uint64_t h = mix(next_tok, 7U);
        for (std::uint32_t l = 0; l < layers_n; ++l) {
            const std::uint64_t k_new = mix(h, 2U * l + 1U);
            const std::uint64_t r_new = mix(h, 2U * l + 2U);
            std::uint64_t acc = h;
            for (std::uint32_t q = 0; q < P; ++q) acc = mix(acc, full[l][q]);
            acc = mix(acc, k_new);
            const std::uint32_t q0 = P + 1U > win ? P + 1U - win : 0U;
            for (std::uint32_t q = q0; q < P; ++q) acc = mix(acc, rng[l][cr::slot(ring_rows, q)]);
            acc = mix(acc, r_new);
            h = acc;
        }
        return h;
    }
};

// Ordered in-memory byte stream both ways: q[r] carries bytes from rank r.
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::byte> q[2];
    bool aborted = false;
    void send(unsigned r, std::span<const std::byte> b) {
        std::lock_guard<std::mutex> g(m);
        if (aborted) throw std::runtime_error("wire aborted");
        q[r].insert(q[r].end(), b.begin(), b.end());
        cv.notify_all();
    }
    void receive(unsigned r, std::span<std::byte> b) {
        std::unique_lock<std::mutex> g(m);
        auto& in = q[1U - r];
        for (auto& v : b) {
            cv.wait(g, [&] { return aborted || !in.empty(); });
            if (in.empty()) throw std::runtime_error("wire aborted");
            v = in.front();
            in.pop_front();
        }
    }
    void abort() {
        std::lock_guard<std::mutex> g(m);
        aborted = true;
        cv.notify_all();
    }
};

struct Result {
    Toy toy;
    ring::Stats st;
    std::string error;
};

void ring_rank(Wire& wire, unsigned r, std::uint64_t identity, std::uint32_t width, Result& out) {
    try {
        strix::pair::LinkMux mux([&wire, r](std::span<const std::byte> d) { wire.send(r, d); },
                                 [&wire, r](std::span<std::byte> d) { wire.receive(r, d); }, [&wire](const std::string&) { wire.abort(); }, 1U,
                                 std::size_t{64});
        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); }, [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                        [&mux](const std::string& why) { mux.abort(why); }};
        Toy& t = out.toy;
        ring::Ops ops;
        ops.run = [&t](std::size_t, const layers::Window& w, std::uint32_t l) { t.run(w, l); };
        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
        ops.save = [&t](const layers::Window& w, std::uint32_t l, std::span<std::byte> b) {
            t.pieces(w, l, [&b](const std::uint64_t* src, std::size_t n, std::size_t at) {
                std::memcpy(b.data() + at * sizeof(std::uint64_t), src, n * sizeof(std::uint64_t));
            });
        };
        ops.load = [&t](const layers::Window& w, std::uint32_t l, std::span<const std::byte> b) {
            t.pieces(w, l, [&b](std::uint64_t* dst, std::size_t n, std::size_t at) {
                std::memcpy(dst, b.data() + at * sizeof(std::uint64_t), n * sizeof(std::uint64_t));
            });
        };
        out.st = ring::prefill(layers::windows(t.P, width), t.layers_n, r, identity, link, ops, 2U);
        mux.close();
    } catch (const std::exception& e) {
        out.error = e.what();
        wire.abort();
    }
}

void check_case(std::uint32_t P, std::uint32_t width, std::uint32_t nl, std::uint32_t win) {
    const std::string tag = "P=" + std::to_string(P) + " R=" + std::to_string(width) + " L=" + std::to_string(nl) + " win=" + std::to_string(win);
    Toy ref(P, width, nl, win);
    const auto ws = layers::windows(P, width);
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
    Wire wire;
    Result res[2]{{Toy(P, width, nl, win), {}, {}}, {Toy(P, width, nl, win), {}, {}}};
    std::thread a(ring_rank, std::ref(wire), 0U, 77ULL, width, std::ref(res[0]));
    std::thread b(ring_rank, std::ref(wire), 1U, 77ULL, width, std::ref(res[1]));
    a.join();
    b.join();
    for (unsigned r = 0; r < 2U; ++r) {
        expect(res[r].error.empty(), tag + " rank " + std::to_string(r) + " error: " + res[r].error);
        expect(res[r].toy.full == ref.full, tag + " rank " + std::to_string(r) + " by-position caches equal one rank");
        expect(res[r].toy.rng == ref.rng, tag + " rank " + std::to_string(r) + " ring caches equal one rank");
        expect(res[r].st.windows_here == (ws.size() + 1U - r) / 2U, tag + " windows on rank " + std::to_string(r));
    }
    const auto& last = ws.back();
    const auto& own = res[ring::owner(ws.size() - 1U)].toy;
    expect(std::equal(ref.x.begin() + last.start, ref.x.begin() + last.start + last.rows, own.x.begin() + last.start),
           tag + " last window output rows equal one rank");
    expect(res[0].st.sent == res[1].st.received && res[1].st.sent == res[0].st.received, tag + " every sent byte received");
}

void cancel_ring_rank(Wire& wire, unsigned r, std::uint64_t identity, std::uint32_t width,
                      std::function<bool()> cancel_fn, Result& out, std::atomic<unsigned>* run_calls = nullptr) {
    try {
        strix::pair::LinkMux mux([&wire, r](std::span<const std::byte> d) { wire.send(r, d); },
                                 [&wire, r](std::span<std::byte> d) { wire.receive(r, d); },
                                 [&wire](const std::string&) { wire.abort(); }, 1U, std::size_t{64});
        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                        [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                        [&mux](const std::string& why) { mux.abort(why); }};
        Toy& t = out.toy;
        ring::Ops ops;
        ops.run = [&t, run_calls](std::size_t, const layers::Window& w, std::uint32_t l) {
            if (run_calls) run_calls->fetch_add(1U, std::memory_order_relaxed);
            t.run(w, l);
        };
        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
        ops.save = [&t](const layers::Window& w, std::uint32_t l, std::span<std::byte> b) {
            t.pieces(w, l, [&b](const std::uint64_t* src, std::size_t n, std::size_t at) {
                std::memcpy(b.data() + at * sizeof(std::uint64_t), src, n * sizeof(std::uint64_t));
            });
        };
        ops.load = [&t](const layers::Window& w, std::uint32_t l, std::span<const std::byte> b) {
            t.pieces(w, l, [&b](std::uint64_t* dst, std::size_t n, std::size_t at) {
                std::memcpy(dst, b.data() + at * sizeof(std::uint64_t), n * sizeof(std::uint64_t));
            });
        };
        ops.cancelled = std::move(cancel_fn);
        out.st = ring::prefill(layers::windows(t.P, width), t.layers_n, r, identity, link, ops, 2U);
        mux.close();
    } catch (const std::exception& e) {
        out.error = e.what();
        wire.abort();
    }
}

void check_cancel_then_reuse(const std::string& label, std::uint32_t P, std::uint32_t width, std::uint32_t nl,
                             std::uint32_t win, std::function<bool(unsigned)> make_cancel0,
                             std::function<bool(unsigned)> make_cancel1 = nullptr, bool expect_zero_runs0 = false) {
    Wire wire;
    std::atomic<unsigned> polls0{0}, polls1{0}, runs0{0};
    Result res[2]{{Toy(P, width, nl, win), {}, {}}, {Toy(P, width, nl, win), {}, {}}};
    auto c0 = [&]() -> bool { return make_cancel0 && make_cancel0(polls0.fetch_add(1U, std::memory_order_relaxed)); };
    auto c1 = [&]() -> bool { return make_cancel1 && make_cancel1(polls1.fetch_add(1U, std::memory_order_relaxed)); };
    std::thread a(cancel_ring_rank, std::ref(wire), 0U, 101ULL, width, c0, std::ref(res[0]), &runs0);
    std::thread b(cancel_ring_rank, std::ref(wire), 1U, 101ULL, width, c1, std::ref(res[1]), nullptr);
    a.join();
    b.join();
    expect(res[0].error.empty() && res[1].error.empty(), label + " cancel without error: " + res[0].error + " | " + res[1].error);
    expect(res[0].st.cancelled && res[1].st.cancelled, label + " both ranks observe cancelled");
    expect(!wire.aborted, label + " shared wire stays alive after cancel");
    if (expect_zero_runs0) expect(runs0.load() == 0U, label + " immediate cancel skips all run calls on rank 0");
    // Reuse the EXACT SAME wire for a full uncancelled ring prefill: proves LinkMux left the stream aligned with zero unread bytes.
    Toy ref(P, width, nl, win);
    const auto ws = layers::windows(P, width);
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
    Result after[2]{{Toy(P, width, nl, win), {}, {}}, {Toy(P, width, nl, win), {}, {}}};
    std::thread a2(ring_rank, std::ref(wire), 0U, 202ULL, width, std::ref(after[0]));
    std::thread b2(ring_rank, std::ref(wire), 1U, 202ULL, width, std::ref(after[1]));
    a2.join();
    b2.join();
    for (unsigned r = 0; r < 2U; ++r) {
        expect(after[r].error.empty(), label + " reuse rank " + std::to_string(r) + " error: " + after[r].error);
        expect(!after[r].st.cancelled, label + " reuse rank " + std::to_string(r) + " not cancelled");
        expect(after[r].toy.full == ref.full && after[r].toy.rng == ref.rng,
               label + " reuse rank " + std::to_string(r) + " caches match single rank");
    }
}

// Hybrid GDP/DeltaNet + Attention toy model (fixed-size FP32 recurrent state S + conv history on recurrent layers,
// by-position FP32 KV cache on attention layers). Simulates Nano-95B style layer mixes where recurrent layers carry
// fixed-size state across windows independent of window width, and attention layers carry position-indexed KV rows.
struct HybridToy {
    static constexpr std::uint32_t kDim = 4U;
    static constexpr std::uint32_t kConvK = 3U;  // conv history length (K-1 past samples, stored as K-1 floats per dim)
    static constexpr std::uint32_t kConvHist = kConvK - 1U;
    static constexpr std::size_t kRecFloats = std::size_t{kDim} * kDim + std::size_t{kConvHist} * kDim;

    std::uint32_t P = 0, layers_n = 0;
    std::vector<bool> is_attn;                  // true = attention layer, false = recurrent (GDP/DeltaNet) layer
    std::vector<float> x;                       // [P * kDim]
    std::vector<std::vector<float>> S;          // per layer: [kDim * kDim] (empty for attn)
    std::vector<std::vector<float>> conv;       // per layer: [kConvHist * kDim] (empty for attn)
    std::vector<std::vector<float>> K, V;       // per layer: [P * kDim] (empty for rec)

    HybridToy(std::uint32_t p, std::vector<bool> attn_mask)
        : P(p), layers_n(static_cast<std::uint32_t>(attn_mask.size())), is_attn(std::move(attn_mask)) {
        x.assign(std::size_t{P} * kDim, 0.0f);
        for (std::uint32_t i = 0; i < P; ++i) {
            for (std::uint32_t d = 0; d < kDim; ++d) {
                const std::uint64_t h = mix(std::uint64_t{i} * 31U + d, 12345ULL);
                x[std::size_t{i} * kDim + d] = static_cast<float>(static_cast<std::int64_t>(h & 0xFFULL) - 128) * 0.015625f;
            }
        }
        S.resize(layers_n);
        conv.resize(layers_n);
        K.resize(layers_n);
        V.resize(layers_n);
        for (std::uint32_t l = 0; l < layers_n; ++l) {
            if (is_attn[l]) {
                K[l].assign(std::size_t{P} * kDim, 0.0f);
                V[l].assign(std::size_t{P} * kDim, 0.0f);
            } else {
                S[l].assign(std::size_t{kDim} * kDim, 0.0f);
                conv[l].assign(std::size_t{kConvHist} * kDim, 0.0f);
            }
        }
    }

    void run(const layers::Window& w, std::uint32_t l) {
        const std::uint32_t p0 = w.start;
        const std::uint32_t p1 = w.start + w.rows;
        const float l_scale = 0.0625f * static_cast<float>(l + 1U);
        if (is_attn[l]) {
            for (std::uint32_t p = p0; p < p1; ++p) {
                for (std::uint32_t d = 0; d < kDim; ++d) {
                    const float v = x[std::size_t{p} * kDim + d];
                    K[l][std::size_t{p} * kDim + d] = v * (0.75f + l_scale) + static_cast<float>((p + d) & 3U) * 0.03125f;
                    V[l][std::size_t{p} * kDim + d] = v * (0.5f - l_scale) - static_cast<float>((p + l) & 3U) * 0.015625f;
                }
            }
            std::vector<float> nx(std::size_t{w.rows} * kDim, 0.0f);
            for (std::uint32_t p = p0; p < p1; ++p) {
                float denom = 1.0f;
                float out[kDim]{};
                for (std::uint32_t q = 0; q <= p; ++q) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < kDim; ++d)
                        dot += x[std::size_t{p} * kDim + d] * K[l][std::size_t{q} * kDim + d];
                    const float wgt = 1.0f / (1.0f + (dot < 0.0f ? -dot : dot));
                    denom += wgt;
                    for (std::uint32_t d = 0; d < kDim; ++d) out[d] += wgt * V[l][std::size_t{q} * kDim + d];
                }
                for (std::uint32_t d = 0; d < kDim; ++d)
                    nx[std::size_t{p - p0} * kDim + d] = x[std::size_t{p} * kDim + d] + out[d] / denom;
            }
            std::memcpy(x.data() + std::size_t{p0} * kDim, nx.data(), nx.size() * sizeof(float));
        } else {
            // Fixed-size recurrent layer: causal conv shift register + delta-rule-style S update.
            std::vector<float> nx(std::size_t{w.rows} * kDim, 0.0f);
            const float decay = 0.875f;
            for (std::uint32_t p = p0; p < p1; ++p) {
                float u[kDim]{};
                for (std::uint32_t d = 0; d < kDim; ++d) {
                    const float cur = x[std::size_t{p} * kDim + d];
                    const float c0 = conv[l][0U * kDim + d];
                    const float c1 = conv[l][1U * kDim + d];
                    u[d] = cur * 0.5f + c1 * 0.25f + c0 * 0.125f;
                    // Shift conv history forward
                    conv[l][0U * kDim + d] = c1;
                    conv[l][1U * kDim + d] = cur;
                }
                // Update S[i, j] = decay * S[i, j] + u[i] * (cur[j] + l_scale)
                for (std::uint32_t i = 0; i < kDim; ++i) {
                    float acc = 0.0f;
                    for (std::uint32_t j = 0; j < kDim; ++j) {
                        const float cur_j = x[std::size_t{p} * kDim + j];
                        float& s = S[l][std::size_t{i} * kDim + j];
                        s = decay * s + u[i] * (cur_j + l_scale);
                        acc += s * u[j];
                    }
                    nx[std::size_t{p - p0} * kDim + i] = x[std::size_t{p} * kDim + i] + acc * 0.125f;
                }
            }
            std::memcpy(x.data() + std::size_t{p0} * kDim, nx.data(), nx.size() * sizeof(float));
        }
    }

    std::size_t bytes(const layers::Window& w, std::uint32_t l) const {
        if (is_attn[l]) return std::size_t{w.rows} * kDim * 2U * sizeof(float);
        return kRecFloats * sizeof(float);  // fixed-size, independent of w.rows
    }

    void save(const layers::Window& w, std::uint32_t l, std::span<std::byte> out) const {
        if (is_attn[l]) {
            const std::size_t nbytes = std::size_t{w.rows} * kDim * sizeof(float);
            std::memcpy(out.data(), K[l].data() + std::size_t{w.start} * kDim, nbytes);
            std::memcpy(out.data() + nbytes, V[l].data() + std::size_t{w.start} * kDim, nbytes);
        } else {
            const std::size_t s_bytes = S[l].size() * sizeof(float);
            const std::size_t c_bytes = conv[l].size() * sizeof(float);
            std::memcpy(out.data(), S[l].data(), s_bytes);
            std::memcpy(out.data() + s_bytes, conv[l].data(), c_bytes);
        }
    }

    void load(const layers::Window& w, std::uint32_t l, std::span<const std::byte> in) {
        if (is_attn[l]) {
            const std::size_t nbytes = std::size_t{w.rows} * kDim * sizeof(float);
            std::memcpy(K[l].data() + std::size_t{w.start} * kDim, in.data(), nbytes);
            std::memcpy(V[l].data() + std::size_t{w.start} * kDim, in.data() + nbytes, nbytes);
        } else {
            const std::size_t s_bytes = S[l].size() * sizeof(float);
            const std::size_t c_bytes = conv[l].size() * sizeof(float);
            std::memcpy(S[l].data(), in.data(), s_bytes);
            std::memcpy(conv[l].data(), in.data() + s_bytes, c_bytes);
        }
    }
    // Verify 1-token post-prefill decode logits at position `P` using only this rank's local KV + recurrent state (0 B relayout).
    std::vector<float> decode_next_logits(std::uint32_t seed_tok) const {
        std::vector<float> cur(kDim, 0.0f);
        for (std::uint32_t d = 0; d < kDim; ++d) {
            const std::uint64_t h = mix(std::uint64_t{seed_tok} * 31U + d, 54321ULL);
            cur[d] = static_cast<float>(static_cast<std::int64_t>(h & 0xFFULL) - 128) * 0.015625f;
        }
        const std::uint32_t p = P;
        for (std::uint32_t l = 0; l < layers_n; ++l) {
            const float l_scale = 0.0625f * static_cast<float>(l + 1U);
            if (is_attn[l]) {
                float k_new[kDim]{}, v_new[kDim]{};
                for (std::uint32_t d = 0; d < kDim; ++d) {
                    k_new[d] = cur[d] * (0.75f + l_scale) + static_cast<float>((p + d) & 3U) * 0.03125f;
                    v_new[d] = cur[d] * (0.5f - l_scale) - static_cast<float>((p + l) & 3U) * 0.015625f;
                }
                float denom = 1.0f;
                float out[kDim]{};
                for (std::uint32_t q = 0; q <= p; ++q) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < kDim; ++d)
                        dot += cur[d] * (q < p ? K[l][std::size_t{q} * kDim + d] : k_new[d]);
                    const float wgt = 1.0f / (1.0f + (dot < 0.0f ? -dot : dot));
                    denom += wgt;
                    for (std::uint32_t d = 0; d < kDim; ++d)
                        out[d] += wgt * (q < p ? V[l][std::size_t{q} * kDim + d] : v_new[d]);
                }
                for (std::uint32_t d = 0; d < kDim; ++d) cur[d] += out[d] / denom;
            } else {
                float u[kDim]{};
                for (std::uint32_t d = 0; d < kDim; ++d) {
                    const float c0 = conv[l][0U * kDim + d];
                    const float c1 = conv[l][1U * kDim + d];
                    u[d] = cur[d] * 0.5f + c1 * 0.25f + c0 * 0.125f;
                }
                std::vector<float> next(kDim, 0.0f);
                const float decay = 0.875f;
                for (std::uint32_t i = 0; i < kDim; ++i) {
                    float acc = 0.0f;
                    for (std::uint32_t j = 0; j < kDim; ++j) {
                        const float s = decay * S[l][std::size_t{i} * kDim + j] + u[i] * (cur[j] + l_scale);
                        acc += s * u[j];
                    }
                    next[i] = cur[i] + acc * 0.125f;
                }
                cur = std::move(next);
            }
        }
        return cur;
    }
};

struct HybridResult {
    HybridToy toy;
    ring::Stats st;
    std::string error;
    std::size_t clobber_errors = 0;
};

struct SnapshotLog {
    std::mutex m;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::byte>> saved;
    void record(std::uint32_t w_start, std::uint32_t l, std::span<const std::byte> b) {
        std::lock_guard<std::mutex> g(m);
        saved[{w_start, l}] = std::vector<std::byte>(b.begin(), b.end());
    }
    bool matches(std::uint32_t w_start, std::uint32_t l, std::span<const std::byte> b) {
        std::lock_guard<std::mutex> g(m);
        auto it = saved.find({w_start, l});
        if (it == saved.end() || it->second.size() != b.size()) return false;
        return b.empty() || std::memcmp(it->second.data(), b.data(), b.size()) == 0;
    }
};

void hybrid_ring_rank(Wire& wire, unsigned r, std::uint64_t identity, std::uint32_t width, std::size_t max_queued, int send_delay_ms,
                      SnapshotLog* snaps, HybridResult& out) {
    try {
        strix::pair::LinkMux mux(
            [&wire, r, send_delay_ms](std::span<const std::byte> d) {
                if (send_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(send_delay_ms));
                wire.send(r, d);
            },
            [&wire, r](std::span<std::byte> d) { wire.receive(r, d); }, [&wire](const std::string&) { wire.abort(); }, 1U,
            std::size_t{64});
        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); }, [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                        [&mux](const std::string& why) { mux.abort(why); }};
        HybridToy& t = out.toy;
        ring::Ops ops;
        ops.run = [&t](std::size_t, const layers::Window& w, std::uint32_t l) { t.run(w, l); };
        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
        ops.save = [&t, snaps](const layers::Window& w, std::uint32_t l, std::span<std::byte> b) {
            t.save(w, l, b);
            if (snaps) snaps->record(w.start, l, b);
        };
        ops.load = [&t, snaps, &out](const layers::Window& w, std::uint32_t l, std::span<const std::byte> b) {
            if (snaps && !snaps->matches(w.start, l, b)) ++out.clobber_errors;
            t.load(w, l, b);
        };
        out.st = ring::prefill(layers::windows(t.P, width), t.layers_n, r, identity, link, ops, max_queued);
        mux.close();
    } catch (const std::exception& e) {
        out.error = e.what();
        wire.abort();
    }
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void check_hybrid_case(std::uint32_t P, std::uint32_t width, const std::vector<bool>& attn_mask, std::size_t max_queued = 2U,
                       int send_delay_ms = 0) {
    const auto ws = layers::windows(P, width);
    const std::string tag = "Hybrid P=" + std::to_string(P) + " R=" + std::to_string(width) + " W=" + std::to_string(ws.size()) +
                            " L=" + std::to_string(attn_mask.size()) + (send_delay_ms > 0 ? " delayed" : "");
    HybridToy ref(P, attn_mask);
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < ref.layers_n; ++l) ref.run(w, l);
    Wire wire;
    SnapshotLog snaps;
    HybridResult res[2]{{HybridToy(P, attn_mask), {}, {}, 0}, {HybridToy(P, attn_mask), {}, {}, 0}};
    std::thread a(hybrid_ring_rank, std::ref(wire), 0U, 99ULL, width, max_queued, send_delay_ms, &snaps, std::ref(res[0]));
    std::thread b(hybrid_ring_rank, std::ref(wire), 1U, 99ULL, width, max_queued, send_delay_ms, &snaps, std::ref(res[1]));
    a.join();
    b.join();
    for (unsigned r = 0; r < 2U; ++r) {
        expect(res[r].error.empty(), tag + " rank " + std::to_string(r) + " error: " + res[r].error);
        expect(res[r].clobber_errors == 0U, tag + " rank " + std::to_string(r) + " no stale/clobbered in-flight save/load");
        for (std::uint32_t l = 0; l < ref.layers_n; ++l) {
            if (attn_mask[l]) {
                expect(vec_bit_equal(res[r].toy.K[l], ref.K[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " K bit-exact");
                expect(vec_bit_equal(res[r].toy.V[l], ref.V[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " V bit-exact");
            } else {
                expect(vec_bit_equal(res[r].toy.S[l], ref.S[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " S bit-exact");
                expect(vec_bit_equal(res[r].toy.conv[l], ref.conv[l]),
                       tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " conv bit-exact");
            }
        }
        expect(res[r].st.windows_here == (ws.size() + 1U - r) / 2U, tag + " windows on rank " + std::to_string(r));
    }
    const auto& last = ws.back();
    const auto& own = res[ring::owner(ws.size() - 1U)].toy;
    const std::size_t off = std::size_t{last.start} * HybridToy::kDim;
    const std::size_t nbytes = std::size_t{last.rows} * HybridToy::kDim * sizeof(float);
    expect(std::memcmp(ref.x.data() + off, own.x.data() + off, nbytes) == 0, tag + " last window output rows bit-exact");
    expect(res[0].st.sent == res[1].st.received && res[1].st.sent == res[0].st.received, tag + " every sent byte received");
}

// Ordered in-memory 1D directed ring wire for arbitrary world >= 2:
// q[r] carries bytes sent by rank r to (r + 1) % world; rank r receives from q[(r + world - 1) % world].
struct RingWire {
    unsigned world = 2U;
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::deque<std::byte>> q;
    bool aborted = false;
    explicit RingWire(unsigned w) : world(w), q(w) {}
    void send(unsigned r, std::span<const std::byte> b) {
        std::lock_guard<std::mutex> g(m);
        if (aborted) throw std::runtime_error("ring wire aborted");
        q[r].insert(q[r].end(), b.begin(), b.end());
        cv.notify_all();
    }
    void receive(unsigned r, std::span<std::byte> b) {
        std::unique_lock<std::mutex> g(m);
        auto& in = q[(r + world - 1U) % world];
        for (auto& v : b) {
            cv.wait(g, [&] { return aborted || !in.empty(); });
            if (in.empty()) throw std::runtime_error("ring wire aborted");
            v = in.front();
            in.pop_front();
        }
    }
    void abort() {
        std::lock_guard<std::mutex> g(m);
        aborted = true;
        cv.notify_all();
    }
};

std::vector<layers::Window> windows_after_prefix(std::uint32_t P, std::uint32_t prefix, std::uint32_t width) {
    auto ws = layers::windows(P - prefix, width);
    for (auto& w : ws) w.start += prefix;
    return ws;
}

void ring_rank_n(RingWire& wire, unsigned r, unsigned world, std::uint64_t identity, const std::vector<layers::Window>& ws,
                 std::function<bool()> cancel_fn, Result& out, std::size_t max_queued = 2U) {
    try {
        strix::pair::LinkMux mux([&wire, r](std::span<const std::byte> d) { wire.send(r, d); },
                                 [&wire, r](std::span<std::byte> d) { wire.receive(r, d); },
                                 [&wire](const std::string&) { wire.abort(); }, 1U, std::size_t{64});
        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                        [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                        [&mux](const std::string& why) { mux.abort(why); }};
        Toy& t = out.toy;
        ring::Ops ops;
        ops.run = [&t](std::size_t, const layers::Window& w, std::uint32_t l) { t.run(w, l); };
        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
        ops.save = [&t](const layers::Window& w, std::uint32_t l, std::span<std::byte> b) {
            t.pieces(w, l, [&b](const std::uint64_t* src, std::size_t n, std::size_t at) {
                std::memcpy(b.data() + at * sizeof(std::uint64_t), src, n * sizeof(std::uint64_t));
            });
        };
        ops.load = [&t](const layers::Window& w, std::uint32_t l, std::span<const std::byte> b) {
            t.pieces(w, l, [&b](std::uint64_t* dst, std::size_t n, std::size_t at) {
                std::memcpy(dst, b.data() + at * sizeof(std::uint64_t), n * sizeof(std::uint64_t));
            });
        };
        ops.cancelled = std::move(cancel_fn);
        out.st = ring::prefill(ws, t.layers_n, r, identity, link, ops, max_queued, world);
        mux.close();
    } catch (const std::exception& e) {
        out.error = e.what();
        wire.abort();
    }
}

void check_case_world(unsigned world, std::uint32_t P, std::uint32_t prefix, std::uint32_t width, std::uint32_t nl,
                      std::uint32_t win) {
    const std::string tag = "W=" + std::to_string(world) + " P=" + std::to_string(P) + " pfx=" + std::to_string(prefix) +
                            " R=" + std::to_string(width) + " L=" + std::to_string(nl) + " win=" + std::to_string(win);
    Toy ref(P, width, nl, win);
    if (prefix > 0U) {
        for (const auto& w : layers::windows(prefix, width))
            for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
    }
    const auto ws = windows_after_prefix(P, prefix, width);
    std::vector<Result> res;
    res.reserve(world);
    for (unsigned r = 0; r < world; ++r) res.push_back({ref, {}, {}});  // start every rank with identical cached prefix
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
    const std::uint64_t ref_logit = ref.decode_next_logit(999U);

    RingWire wire(world);
    std::vector<std::thread> threads;
    for (unsigned r = 0; r < world; ++r)
        threads.emplace_back(ring_rank_n, std::ref(wire), r, world, 77ULL + world, std::cref(ws), std::function<bool()>{},
                             std::ref(res[r]), std::size_t{2});
    for (auto& th : threads) th.join();

    for (unsigned r = 0; r < world; ++r) {
        expect(res[r].error.empty(), tag + " rank " + std::to_string(r) + " error: " + res[r].error);
        expect(res[r].toy.full == ref.full, tag + " rank " + std::to_string(r) + " by-position caches equal world=1");
        expect(res[r].toy.rng == ref.rng, tag + " rank " + std::to_string(r) + " ring caches equal world=1");
        expect(res[r].toy.decode_next_logit(999U) == ref_logit,
               tag + " rank " + std::to_string(r) + " post-prefill decode logits equal world=1 (0 B relayout)");
        const std::size_t want_wins = r < ws.size() ? 1U + (ws.size() - 1U - r) / world : 0U;
        expect(res[r].st.windows_here == want_wins, tag + " windows on rank " + std::to_string(r));
        expect(res[r].st.sent == res[(r + 1U) % world].st.received,
               tag + " edge " + std::to_string(r) + "->" + std::to_string((r + 1U) % world) + " sent == received");
    }
    const auto& last = ws.back();
    const auto& own = res[ring::owner(ws.size() - 1U, world)].toy;
    expect(std::equal(ref.x.begin() + last.start, ref.x.begin() + last.start + last.rows, own.x.begin() + last.start),
           tag + " last window output rows equal world=1");
}

void hybrid_ring_rank_n(RingWire& wire, unsigned r, unsigned world, std::uint64_t identity, const std::vector<layers::Window>& ws,
                        std::size_t max_queued, int send_delay_ms, SnapshotLog* snaps, HybridResult& out) {
    try {
        strix::pair::LinkMux mux(
            [&wire, r, send_delay_ms](std::span<const std::byte> d) {
                if (send_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(send_delay_ms));
                wire.send(r, d);
            },
            [&wire, r](std::span<std::byte> d) { wire.receive(r, d); }, [&wire](const std::string&) { wire.abort(); }, 1U,
            std::size_t{64});
        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                        [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                        [&mux](const std::string& why) { mux.abort(why); }};
        HybridToy& t = out.toy;
        ring::Ops ops;
        ops.run = [&t](std::size_t, const layers::Window& w, std::uint32_t l) { t.run(w, l); };
        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
        ops.save = [&t, snaps](const layers::Window& w, std::uint32_t l, std::span<std::byte> b) {
            t.save(w, l, b);
            if (snaps) snaps->record(w.start, l, b);
        };
        ops.load = [&t, snaps, &out](const layers::Window& w, std::uint32_t l, std::span<const std::byte> b) {
            if (snaps && !snaps->matches(w.start, l, b)) ++out.clobber_errors;
            t.load(w, l, b);
        };
        out.st = ring::prefill(ws, t.layers_n, r, identity, link, ops, max_queued, world);
        mux.close();
    } catch (const std::exception& e) {
        out.error = e.what();
        wire.abort();
    }
}

void check_hybrid_case_world(unsigned world, std::uint32_t P, std::uint32_t prefix, std::uint32_t width,
                             const std::vector<bool>& attn_mask, std::size_t max_queued = 2U, int send_delay_ms = 0) {
    const auto ws = windows_after_prefix(P, prefix, width);
    const std::string tag = "Hybrid W=" + std::to_string(world) + " P=" + std::to_string(P) + " pfx=" + std::to_string(prefix) +
                            " R=" + std::to_string(width) + " wins=" + std::to_string(ws.size()) +
                            " L=" + std::to_string(attn_mask.size()) + (send_delay_ms > 0 ? " delayed" : "");
    HybridToy ref(P, attn_mask);
    if (prefix > 0U) {
        for (const auto& w : layers::windows(prefix, width))
            for (std::uint32_t l = 0; l < ref.layers_n; ++l) ref.run(w, l);
    }
    std::vector<HybridResult> res;
    res.reserve(world);
    for (unsigned r = 0; r < world; ++r) res.push_back({ref, {}, {}, 0});
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < ref.layers_n; ++l) ref.run(w, l);
    const auto ref_logits = ref.decode_next_logits(777U);

    RingWire wire(world);
    SnapshotLog snaps;
    std::vector<std::thread> threads;
    for (unsigned r = 0; r < world; ++r)
        threads.emplace_back(hybrid_ring_rank_n, std::ref(wire), r, world, 199ULL + world, std::cref(ws), max_queued,
                             send_delay_ms, &snaps, std::ref(res[r]));
    for (auto& th : threads) th.join();

    for (unsigned r = 0; r < world; ++r) {
        expect(res[r].error.empty(), tag + " rank " + std::to_string(r) + " error: " + res[r].error);
        expect(res[r].clobber_errors == 0U, tag + " rank " + std::to_string(r) + " no stale/clobbered in-flight save/load");
        for (std::uint32_t l = 0; l < ref.layers_n; ++l) {
            if (attn_mask[l]) {
                expect(vec_bit_equal(res[r].toy.K[l], ref.K[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " K bit-exact");
                expect(vec_bit_equal(res[r].toy.V[l], ref.V[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " V bit-exact");
            } else {
                expect(vec_bit_equal(res[r].toy.S[l], ref.S[l]), tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " S bit-exact");
                expect(vec_bit_equal(res[r].toy.conv[l], ref.conv[l]),
                       tag + " rank " + std::to_string(r) + " L" + std::to_string(l) + " conv bit-exact");
            }
        }
        expect(vec_bit_equal(res[r].toy.decode_next_logits(777U), ref_logits),
               tag + " rank " + std::to_string(r) + " post-prefill decode logits bit-exact (0 B relayout)");
        const std::size_t want_wins = r < ws.size() ? 1U + (ws.size() - 1U - r) / world : 0U;
        expect(res[r].st.windows_here == want_wins, tag + " windows on rank " + std::to_string(r));
        expect(res[r].st.sent == res[(r + 1U) % world].st.received,
               tag + " edge " + std::to_string(r) + "->" + std::to_string((r + 1U) % world) + " sent == received");
    }
    const auto& last = ws.back();
    const auto& own = res[ring::owner(ws.size() - 1U, world)].toy;
    const std::size_t off = std::size_t{last.start} * HybridToy::kDim;
    const std::size_t nbytes = std::size_t{last.rows} * HybridToy::kDim * sizeof(float);
    expect(std::memcmp(ref.x.data() + off, own.x.data() + off, nbytes) == 0, tag + " last window output rows bit-exact");
}

void check_cancel_then_reuse_world(unsigned world, const std::string& label, std::uint32_t P, std::uint32_t width,
                                   std::uint32_t nl, std::uint32_t win, unsigned cancel_rank, unsigned cancel_poll_threshold) {
    RingWire wire(world);
    const auto ws = layers::windows(P, width);
    std::atomic<unsigned> polls{0};
    std::vector<Result> res;
    res.reserve(world);
    for (unsigned r = 0; r < world; ++r) res.push_back({Toy(P, width, nl, win), {}, {}});
    std::vector<std::thread> threads;
    for (unsigned r = 0; r < world; ++r) {
        std::function<bool()> cancel_fn;
        if (r == cancel_rank)
            cancel_fn = [&polls, cancel_poll_threshold]() -> bool {
                return polls.fetch_add(1U, std::memory_order_relaxed) >= cancel_poll_threshold;
            };
        threads.emplace_back(ring_rank_n, std::ref(wire), r, world, 301ULL + world, std::cref(ws), cancel_fn, std::ref(res[r]),
                             std::size_t{2});
    }
    for (auto& th : threads) th.join();
    for (unsigned r = 0; r < world; ++r) {
        expect(res[r].error.empty(), label + " W=" + std::to_string(world) + " rank " + std::to_string(r) + " error: " + res[r].error);
        expect(res[r].st.cancelled, label + " W=" + std::to_string(world) + " rank " + std::to_string(r) + " observes cancelled");
    }
    expect(!wire.aborted, label + " W=" + std::to_string(world) + " shared ring wire stays alive after cancel");

    // Reuse the EXACT SAME RingWire for a full uncancelled prefill: proves every edge stayed aligned with zero unread bytes.
    Toy ref(P, width, nl, win);
    for (const auto& w : ws)
        for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
    std::vector<Result> after;
    after.reserve(world);
    for (unsigned r = 0; r < world; ++r) after.push_back({Toy(P, width, nl, win), {}, {}});
    threads.clear();
    for (unsigned r = 0; r < world; ++r)
        threads.emplace_back(ring_rank_n, std::ref(wire), r, world, 402ULL + world, std::cref(ws), std::function<bool()>{},
                             std::ref(after[r]), std::size_t{2});
    for (auto& th : threads) th.join();
    for (unsigned r = 0; r < world; ++r) {
        expect(after[r].error.empty(), label + " reuse W=" + std::to_string(world) + " rank " + std::to_string(r) + " error: " + after[r].error);
        expect(!after[r].st.cancelled, label + " reuse W=" + std::to_string(world) + " rank " + std::to_string(r) + " not cancelled");
        expect(after[r].toy.full == ref.full && after[r].toy.rng == ref.rng,
               label + " reuse W=" + std::to_string(world) + " rank " + std::to_string(r) + " caches match world=1");
    }
}

}  // namespace

int main() {
    constexpr auto width = [](std::uint32_t n) { return ring::pair_width(n, 4096U, 8U, 256U); };
    static_assert(width(2048) == 1024 && width(4096) == 2048 && width(6144) == 3072);
    static_assert(width(8192) == 4096 && width(12288) == 3072 && width(32768) == 4096);
    static_assert(width(10240) == 2560 && width(12384) == 3096);
    static_assert(width(20480) == 2560);  // Six windows cannot divide the prefix, eight can.
    static_assert(width(24272) == 4096);  // Avoid 74 windows of 328 rows.
    static_assert(width(2049) == 4096 && width(4104) == 4096 && width(12287) == 4096);
    static_assert(width(0) == 4096 && width(496) == 4096 && width(512) == 256);
    static_assert(ring::pair_width(6144, 2048, 8, 256) == 1536);
    static_assert(ring::pair_width(4096, 0, 8, 256) == 0);

    // slot_spans: by position; a ring without wrap; a ring that wraps; a range longer than the ring keeps its last rows
    {
        const auto a = cr::slot_spans({4U, 0U}, 10U, 30U);
        expect(a.count == 1U && a.span[0].slot == 10U && a.span[0].rows == 20U, "slot_spans by position");
        const auto b = cr::slot_spans({4U, 32U}, 32U, 48U);
        expect(b.count == 1U && b.span[0].slot == 0U && b.span[0].rows == 16U, "slot_spans ring no wrap");
        const auto c = cr::slot_spans({4U, 32U}, 24U, 40U);
        expect(c.count == 2U && c.span[0].slot == 24U && c.span[0].rows == 8U && c.span[1].slot == 0U && c.span[1].rows == 8U,
               "slot_spans ring wrap");
        const auto d = cr::slot_spans({4U, 16U}, 0U, 40U);
        expect(d.count == 2U && d.span[0].slot == 8U && d.span[0].rows == 8U && d.span[1].slot == 0U && d.span[1].rows == 8U,
               "slot_spans keeps the ring's last rows");
        expect(cr::slot_spans({4U, 16U}, 5U, 5U).count == 0U, "slot_spans empty");
    }
    check_case(32U, 16U, 3U, 8U);   // 2 windows (the 8K form)
    check_case(48U, 16U, 2U, 8U);   // 3 windows: the last on rank 0, rank 1 receives it at the end
    check_case(64U, 16U, 3U, 12U);  // 4 windows, the ring (32) holds two windows
    check_case(40U, 16U, 3U, 8U);   // short last window
    check_case(72U, 24U, 2U, 16U);  // ring 64 with 24-row windows: a window's ring slots wrap
    check_case(128U, 16U, 2U, 8U);  // 8 windows (the 32K form)
    expect(!ring::admits(16U, 16U) && ring::admits(17U, 16U), "admits needs two windows");
    {  // one window: refused before any message
        bool threw = false;
        try {
            ring::Link l{[](std::span<const std::byte>) {}, [](std::span<std::byte>) {}, [](const std::string&) {}};
            ring::Ops o{[](std::size_t, const layers::Window&, std::uint32_t) {}, [](const layers::Window&, std::uint32_t) { return std::size_t{0}; },
                        [](const layers::Window&, std::uint32_t, std::span<std::byte>) {},
                        [](const layers::Window&, std::uint32_t, std::span<const std::byte>) {}};
            (void)ring::prefill(layers::windows(16U, 16U), 2U, 0U, 1ULL, l, o);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "one window refused");
    }
    {  // identity disagreement: both ranks throw
        Wire wire;
        Result res[2]{{Toy(48U, 16U, 2U, 8U), {}, {}}, {Toy(48U, 16U, 2U, 8U), {}, {}}};
        std::thread a(ring_rank, std::ref(wire), 0U, 5ULL, 16U, std::ref(res[0]));
        std::thread b(ring_rank, std::ref(wire), 1U, 6ULL, 16U, std::ref(res[1]));
        a.join();
        b.join();
        expect(!res[0].error.empty() && !res[1].error.empty(), "identity disagreement fails both ranks");
    }
    // Mid-prefill cooperative cancellation (shared transport stays alive and aligned for subsequent requests)
    check_cancel_then_reuse("cancel before layer 0", 64U, 16U, 4U, 8U,
                            [](unsigned) { return true; }, nullptr, true);
    check_cancel_then_reuse("cancel mid-ring rank 0", 64U, 16U, 4U, 8U,
                            [](unsigned n) { return n >= 3U; });
    // Even window count (2 windows x 4 layers): rank 0 finishes window 0 (8 polls), then cancels during trailing receive
    // of window 1 after rank 1 may already have sent kDoneWindow.
    check_cancel_then_reuse("cancel during trailing receive", 32U, 16U, 4U, 8U,
                            [](unsigned n) { return n >= 10U; });
    check_cancel_then_reuse("simultaneous cancel both ranks", 64U, 16U, 4U, 8U,
                            [](unsigned n) { return n >= 2U; }, [](unsigned n) { return n >= 2U; });
    // Hybrid GDP/DeltaNet + Attention layer mix (Nano-95B style: recurrent layers + attention layers)
    {
        const std::vector<bool> nano_mix{false, false, true, false, false, true};  // 4 recurrent, 2 attention
        // Even window counts
        check_hybrid_case(32U, 16U, nano_mix);  // 2 windows
        check_hybrid_case(64U, 16U, nano_mix);  // 4 windows
        // Odd window counts
        check_hybrid_case(48U, 16U, nano_mix);  // 3 windows
        check_hybrid_case(80U, 16U, nano_mix);  // 5 windows
        // Short last window (even and odd window counts)
        check_hybrid_case(25U, 16U, nano_mix);  // 2 windows, last has 9 rows
        check_hybrid_case(40U, 16U, nano_mix);  // 3 windows, last has 8 rows
        check_hybrid_case(56U, 16U, nano_mix);  // 4 windows, last has 8 rows
        check_hybrid_case(67U, 16U, nano_mix);  // 5 windows, last has 3 rows
        // 1-row tail (< 2-row conv history): final conv state must preserve a row from the previous window
        check_hybrid_case(33U, 16U, nano_mix);  // 3 windows (odd), last has 1 row
        check_hybrid_case(49U, 16U, nano_mix);  // 4 windows (even), last has 1 row
        // All-recurrent mix with delayed sender and small queue (max_queued=1) to exercise backpressure and verify
        // recycled/queued send buffers are never clobbered by subsequent save/load calls.
        const std::vector<bool> all_rec{false, false, false, false};
        check_hybrid_case(80U, 16U, all_rec, 1U, 2);  // 5 windows, max_queued=1, 2 ms send delay
        // Degenerate single window: ring::admits is false and ring::prefill throws (single-window runs stay outside the ring).
        expect(!ring::admits(16U, 16U) && !ring::admits(12U, 16U), "hybrid single window not admitted by ring");
        {
            const auto ws = layers::windows(12U, 16U);
            expect(ws.size() == 1U, "single window count");
            HybridToy rank0(12U, nano_mix);
            bool threw = false;
            try {
                ring::Link l{[](std::span<const std::byte>) {}, [](std::span<std::byte>) {}, [](const std::string&) {}};
                ring::Ops o{[](std::size_t, const layers::Window&, std::uint32_t) {},
                            [&rank0](const layers::Window& w, std::uint32_t layer) { return rank0.bytes(w, layer); },
                            [&rank0](const layers::Window& w, std::uint32_t layer, std::span<std::byte> b) { rank0.save(w, layer, b); },
                            [&rank0](const layers::Window& w, std::uint32_t layer, std::span<const std::byte> b) { rank0.load(w, layer, b); }};
                (void)ring::prefill(ws, rank0.layers_n, 0U, 1ULL, l, o);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            expect(threw, "hybrid single window refused by ring::prefill");
        }
    }
    // Generalized world = 2, 3, 4 tests: Toy (by-position + sliding ring KV + final logits) and HybridToy (recurrent + attention),
    // both WITHOUT cached prefix (prefix=0) and WITH cached prefix (prefix>0), plus cancellation/reuse and error handling.
    {
        const std::vector<bool> nano_mix{false, false, true, false, false, true};
        for (unsigned world : {2U, 3U, 4U}) {
            expect(ring::admits(32U, 16U, world) && !ring::admits(16U, 16U, world),
                   "admits W=" + std::to_string(world));
            // Without cached prefix (including ws.size() < world, == world, > world, short tail, ring wrap)
            check_case_world(world, 32U, 0U, 16U, 3U, 8U);   // 2 windows (fewer than world for W=3,4)
            check_case_world(world, 48U, 0U, 16U, 3U, 8U);   // 3 windows
            check_case_world(world, 64U, 0U, 16U, 3U, 12U);  // 4 windows
            check_case_world(world, 88U, 0U, 16U, 3U, 10U);  // 6 windows with short last window (8 rows)
            check_case_world(world, 96U, 0U, 24U, 2U, 16U);  // ring wrap inside window
            // With cached prefix (prefix already populated on all ranks; ring prefills remaining suffix windows only)
            check_case_world(world, 64U, 32U, 16U, 3U, 8U);  // 2 suffix windows after 32-token cached prefix
            check_case_world(world, 96U, 32U, 16U, 3U, 12U); // 4 suffix windows after 32-token cached prefix
            check_case_world(world, 105U, 24U, 16U, 3U, 10U);// 6 suffix windows with 1-row short tail after 24-token prefix
            // Hybrid recurrent + attention without and with cached prefix
            check_hybrid_case_world(world, 32U, 0U, 16U, nano_mix);           // 2 windows
            check_hybrid_case_world(world, 83U, 0U, 16U, nano_mix);           // 6 windows, 3-row tail
            check_hybrid_case_world(world, 97U, 32U, 16U, nano_mix);          // 5 suffix windows, 1-row tail, 32-token prefix
            check_hybrid_case_world(world, 80U, 16U, 16U, {false, false, false, false}, 1U, 1);  // delayed backpressure + prefix
        }
        // Cooperative cancel + RingWire reuse for world = 3, 4 (including late cancel during trailing receive)
        for (unsigned world : {3U, 4U}) {
            check_cancel_then_reuse_world(world, "early cancel rank 0", 64U, 16U, 4U, 8U, 0U, 0U);
            check_cancel_then_reuse_world(world, "mid cancel rank 1", 80U, 16U, 4U, 8U, 1U, 3U);
            check_cancel_then_reuse_world(world, "late trailing cancel rank 0", 32U, 16U, 4U, 8U, 0U, 10U);
            // Identity disagreement on world >= 3 fails every rank cleanly
            RingWire wire(world);
            const auto ws = layers::windows(64U, 16U);
            std::vector<Result> res;
            for (unsigned r = 0; r < world; ++r) res.push_back({Toy(64U, 16U, 2U, 8U), {}, {}});
            std::vector<std::thread> threads;
            for (unsigned r = 0; r < world; ++r)
                threads.emplace_back(ring_rank_n, std::ref(wire), r, world, r == world - 1U ? 999ULL : 555ULL,
                                     std::cref(ws), std::function<bool()>{}, std::ref(res[r]), std::size_t{2});
            for (auto& th : threads) th.join();
            for (unsigned r = 0; r < world; ++r)
                expect(!res[r].error.empty(), "identity disagreement W=" + std::to_string(world) + " fails rank " + std::to_string(r));
        }
        {  // finish() makes the worker failure visible before the second push.
            bool freed = false, rejected = false;
            unsigned waits = 0;
            ring::BufferAllocator alloc;
            alloc.allocate = [](std::size_t n) { return new std::byte[n]; };
            alloc.deallocate = [&](std::byte* p) { freed = true; delete[] p; };
            ring::Link link{[](auto) { throw std::runtime_error("send failed"); }, {}, [](const auto&) {}};
            ring::detail::Sender sender(link, 1U, &alloc);
            sender.push({}, sender.acquire(0U));
            try { sender.finish(); } catch (const std::runtime_error&) {}
            try {
                sender.push({}, sender.acquire(1U), [&] {
                    expect(!freed, "rejected push waits before freeing slab");
                    ++waits;
                });
            } catch (const std::runtime_error&) { rejected = true; }
            expect(rejected && freed && waits == 1U, "failed sender completes rejected frame once");
        }
        for (unsigned layers_n : {1U, 2U}) {  // Final drain or reuse at queue depth one.
            unsigned layer = 0, waits = 0;
            ring::Link link{[](auto) {}, [&](std::span<std::byte> dst) {
                if (dst.size() == 1U) return;
                const ring::Header h = layer < layers_n
                    ? ring::Header{ring::kMagic, 1U, 0U, layer++, 1U}
                    : ring::Header{ring::kMagic, 1U, ring::kDoneWindow, 0U, 0U};
                std::memcpy(dst.data(), &h, sizeof(h));
            }, [](const auto&) {}};
            ring::Ops ops;
            ops.run = [](auto, const auto&, auto) {};
            ops.bytes = [](const auto&, auto) { return std::size_t{1}; };
            ops.save = [](const auto&, auto, auto) {};
            ops.load_async = [&](const auto&, auto, auto) {
                return [&] { ++waits; throw std::runtime_error("load failed"); };
            };
            bool failed = false;
            try { (void)ring::prefill(layers::windows(32U, 16U), layers_n, 1U, 1U, link, ops, 1U); }
            catch (const std::runtime_error&) { failed = true; }
            expect(failed && waits == 1U, "throwing load completion consumed once");
        }
        // Invalid world / rank refused before any message
        {
            ring::Link l{[](std::span<const std::byte>) {}, [](std::span<std::byte>) {}, [](const std::string&) {}};
            ring::Ops o{[](std::size_t, const layers::Window&, std::uint32_t) {},
                        [](const layers::Window&, std::uint32_t) { return std::size_t{0}; },
                        [](const layers::Window&, std::uint32_t, std::span<std::byte>) {},
                        [](const layers::Window&, std::uint32_t, std::span<const std::byte>) {}};
            const auto ws = layers::windows(32U, 16U);
            bool threw_world = false, threw_rank = false;
            try { (void)ring::prefill(ws, 2U, 0U, 1ULL, l, o, 2U, 1U); } catch (const std::invalid_argument&) { threw_world = true; }
            try { (void)ring::prefill(ws, 2U, 3U, 1ULL, l, o, 2U, 3U); } catch (const std::invalid_argument&) { threw_rank = true; }
            expect(threw_world && threw_rank && !ring::admits(32U, 16U, 1U), "invalid world or rank refused");
        }
        // Pooled BufferAllocator + save_async hook across world = 2, 3, 4: verifies slab reuse (bounded alloc count,
        // zero leaks) and bit-exactness when save_async completes asynchronously on a background thread.
        for (unsigned world : {2U, 3U, 4U}) {
            const std::uint32_t P = 96U, ring_w = 16U, nl = 6U, win = 12U;
            const auto ws = layers::windows(P, ring_w);
            Toy ref(P, ring_w, nl, win);
            for (const auto& w : ws)
                for (std::uint32_t l = 0; l < nl; ++l) ref.run(w, l);
            const std::uint64_t ref_logit = ref.decode_next_logit(321U);

            std::vector<Result> res;
            res.reserve(world);
            for (unsigned r = 0; r < world; ++r) res.push_back({Toy(P, ring_w, nl, win), {}, {}});
            std::vector<std::atomic<std::size_t>> allocs(world), frees(world), async_waits(world);
            for (unsigned r = 0; r < world; ++r) {
                allocs[r].store(0U);
                frees[r].store(0U);
                async_waits[r].store(0U);
            }
            RingWire wire(world);
            constexpr std::size_t kMaxQueued = 2U;
            std::vector<std::thread> threads;
            for (unsigned r = 0; r < world; ++r) {
                threads.emplace_back([&, r] {
                    try {
                        strix::pair::LinkMux mux([&wire, r](std::span<const std::byte> d) { wire.send(r, d); },
                                                 [&wire, r](std::span<std::byte> d) { wire.receive(r, d); },
                                                 [&wire](const std::string&) { wire.abort(); }, 1U, std::size_t{64});
                        ring::Link link{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                                        [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                                        [&mux](const std::string& why) { mux.abort(why); }};
                        Toy& t = res[r].toy;
                        std::size_t max_b = 0U;
                        for (const auto& w : ws)
                            for (std::uint32_t l = 0; l < nl; ++l) max_b = std::max(max_b, t.bytes(w, l));
                        ring::Ops ops;
                        ops.run = [&t](std::size_t, const layers::Window& w, std::uint32_t l) { t.run(w, l); };
                        ops.bytes = [&t](const layers::Window& w, std::uint32_t l) { return t.bytes(w, l); };
                        ops.save_async = [&t, &async_waits, r](const layers::Window& w, std::uint32_t l,
                                                               std::span<std::byte> b) -> std::function<void()> {
                            // Snapshot synchronously, then copy into `b` asynchronously so the test proves the sender
                            // thread waits for `ready()` before reading `b`.
                            std::vector<std::byte> snap(b.size());
                            t.pieces(w, l, [&snap](const std::uint64_t* src, std::size_t n, std::size_t at) {
                                std::memcpy(snap.data() + at * sizeof(std::uint64_t), src, n * sizeof(std::uint64_t));
                            });
                            auto worker = std::make_shared<std::thread>([snap = std::move(snap), b]() mutable {
                                std::this_thread::yield();
                                if (!snap.empty()) std::memcpy(b.data(), snap.data(), snap.size());
                            });
                            return [worker, &async_waits, r]() {
                                if (worker->joinable()) {
                                    worker->join();
                                    async_waits[r].fetch_add(1U, std::memory_order_relaxed);
                                }
                            };
                        };
                        ops.load_async = [&t](const layers::Window& w, std::uint32_t l,
                                              std::span<const std::byte> b) -> std::function<void()> {
                            t.pieces(w, l, [&b](std::uint64_t* dst, std::size_t n, std::size_t at) {
                                std::memcpy(dst, b.data() + at * sizeof(std::uint64_t), n * sizeof(std::uint64_t));
                            });
                            return []() {};
                        };
                        ops.allocator.allocate = [&allocs, r](std::size_t n) {
                            allocs[r].fetch_add(1U, std::memory_order_relaxed);
                            return new std::byte[n];
                        };
                        ops.allocator.deallocate = [&frees, r](std::byte* p) {
                            frees[r].fetch_add(1U, std::memory_order_relaxed);
                            delete[] p;
                        };
                        ops.allocator.min_slab_bytes = max_b;
                        res[r].st = ring::prefill(ws, t.layers_n, r, 707ULL + world, link, ops, kMaxQueued, world);
                        mux.close();
                    } catch (const std::exception& e) {
                        res[r].error = e.what();
                        wire.abort();
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (unsigned r = 0; r < world; ++r) {
                const std::string tag = "slab+async W=" + std::to_string(world) + " R" + std::to_string(r);
                expect(res[r].error.empty(), tag + " error: " + res[r].error);
                expect(res[r].toy.full == ref.full && res[r].toy.rng == ref.rng, tag + " caches bit-exact");
                expect(res[r].toy.decode_next_logit(321U) == ref_logit, tag + " decode logit bit-exact");
                expect(allocs[r].load() == frees[r].load(), tag + " zero slab leaks");
                expect(allocs[r].load() <= 2U * kMaxQueued + 4U,
                       tag + " pooled slabs bounded (allocs=" + std::to_string(allocs[r].load()) + ")");
                expect(async_waits[r].load() == res[r].st.windows_here * nl, tag + " every save_async waited");
            }
        }
    }
    if (failures == 0) std::printf("pair window ring tests: OK\n");
    return failures == 0 ? 0 : 1;
}
