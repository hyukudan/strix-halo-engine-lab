// N-rank layer pipeline (strix/pair/layer_pipeline.hpp) on a small CPU layer graph: every rank holds only its layers'
// sequence state (a recurrence like a GDN layer and a causal history like an attention layer), ranks run in threads
// connected by in-memory ordered links carrying the real shared seam pipe (strix/pair/pipe.hpp). Invariant: for any
// number of ranks and any cuts, the composed prefill logits and every decoded id equal the single-rank run byte for byte.
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "strix/pair/layer_pipeline.hpp"

namespace {
using namespace strix::pair;

static_assert(!layers::tp_prefill_split_refusal(true, false, 2, true));
static_assert(layers::tp_prefill_split_refusal(false, false, 2, true) != nullptr);
static_assert(layers::tp_prefill_split_refusal(true, true, 2, true) != nullptr);
static_assert(layers::tp_prefill_split_refusal(true, false, 1, true) != nullptr);
static_assert(std::string_view(layers::tp_prefill_split_refusal(true, false, 2, false)) == "missing-layer-state-handoff");
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

constexpr unsigned H = 8, V = 11;
struct Weights {
    unsigned layers;
    std::vector<float> w, embed, head;
    explicit Weights(unsigned l) : layers(l), w(std::size_t(l) * H * H), embed(std::size_t(V) * H), head(std::size_t(V) * H) {
        std::uint32_t s = 12345U;
        const auto next = [&] { s = s * 1664525U + 1013904223U; return float(int(s >> 9) % 2001 - 1000) / 1000.0F; };
        for (auto* v : {&w, &embed, &head}) for (auto& x : *v) x = next();
    }
};
// One rank's engine: owns layers [begin, end); state of other layers is never touched.
struct Toy {
    const Weights& m;
    unsigned begin, end;
    std::vector<float> rec, hist, x, logits;
    unsigned committed = 0;
    unsigned stage_end;   // windows commit at the stage end (a relay decoder owns more layers than its stage runs)
    Toy(const Weights& w, unsigned b, unsigned e, unsigned max_rows)
        : m(w), begin(b), end(e), rec(std::size_t(w.layers) * H), hist(std::size_t(w.layers) * H), x(std::size_t(max_rows) * H), logits(V), stage_end(e) {}
    void range(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned rows, bool head) {
        if (first < begin || last > end) throw std::logic_error("toy: layer outside the owned range");
        if (first == 0U)
            for (unsigned r = 0; r < rows; ++r) std::memcpy(&x[std::size_t(r) * H], &m.embed[std::size_t(tokens[r]) * H], H * 4U);
        for (unsigned l = first; l < last; ++l)
            for (unsigned r = 0; r < rows; ++r) {
                float* xr = &x[std::size_t(r) * H];
                float* re = &rec[std::size_t(l) * H];
                float* hi = &hist[std::size_t(l) * H];
                float y[H];
                for (unsigned j = 0; j < H; ++j) {
                    re[j] = 0.75F * re[j] + 0.25F * xr[j];
                    hi[j] += xr[j];
                    float acc = 0.0F;
                    for (unsigned i = 0; i < H; ++i) acc += m.w[(std::size_t(l) * H + j) * H + i] * xr[i];
                    y[j] = acc + 0.5F * re[j] + 0.25F * hi[j] / float(committed + r + 1U);
                }
                for (unsigned j = 0; j < H; ++j) xr[j] += 0.5F * std::tanh(y[j]);
            }
        if (head) {
            const float* xl = &x[std::size_t(rows - 1U) * H];
            for (unsigned v = 0; v < V; ++v) {
                float acc = 0.0F;
                for (unsigned j = 0; j < H; ++j) acc += m.head[std::size_t(v) * H + j] * xl[j];
                logits[v] = acc;
            }
        }
        if (last == stage_end) committed += rows;
    }
    // Layer state of [first, last): recurrent + history rows (the engine's export_state / import_state shape).
    std::vector<std::byte> save(unsigned first, unsigned last) const {
        std::vector<std::byte> b(std::size_t(last - first) * H * 8U);
        std::memcpy(b.data(), &rec[std::size_t(first) * H], std::size_t(last - first) * H * 4U);
        std::memcpy(b.data() + std::size_t(last - first) * H * 4U, &hist[std::size_t(first) * H], std::size_t(last - first) * H * 4U);
        return b;
    }
    void load(unsigned first, unsigned last, std::span<const std::byte> b) {
        if (first < begin || last > end || b.size() != std::size_t(last - first) * H * 8U) throw std::logic_error("toy: bad state load");
        std::memcpy(&rec[std::size_t(first) * H], b.data(), std::size_t(last - first) * H * 4U);
        std::memcpy(&hist[std::size_t(first) * H], b.data() + std::size_t(last - first) * H * 4U, std::size_t(last - first) * H * 4U);
    }
    std::uint32_t top() const {
        std::uint32_t best = 0;
        for (std::uint32_t v = 1; v < V; ++v) if (logits[v] > logits[best]) best = v;
        return best;
    }
};

// In-memory ordered duplex link; close() wakes every waiter and makes later calls throw (the pipe's abort).
struct Channel {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::byte> q[2];
    bool closed = false;
    void send(int dir, std::span<const std::byte> b) {
        std::lock_guard lock(mu);
        if (closed) throw std::runtime_error("link closed");
        q[dir].insert(q[dir].end(), b.begin(), b.end());
        cv.notify_all();
    }
    void receive(int dir, std::span<std::byte> b) {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] { return closed || q[dir].size() >= b.size(); });
        if (q[dir].size() < b.size()) throw std::runtime_error("link closed");
        std::copy(q[dir].begin(), q[dir].begin() + std::ptrdiff_t(b.size()), b.begin());
        q[dir].erase(q[dir].begin(), q[dir].begin() + std::ptrdiff_t(b.size()));
    }
    void close() { std::lock_guard lock(mu); closed = true; cv.notify_all(); }
};

struct Result {
    std::vector<float> logits, dec_logits;  // last prompt row / last decode step (head stage)
    std::vector<std::uint32_t> ids;
    std::string error;
    std::uint64_t guesses = 0, hits = 0;
};
// First-stage guess policies for pipelined speculation (DecodeOps::guess / rewind).
enum class Guess { off, oracle, wrong, alternate, none };

// Plain single-rank loop (not the driver): the reference.
Result reference(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen) {
    Toy t(m, 0, m.layers, width);
    Result r;
    for (const auto& w : layers::windows(prompt.size(), width))
        t.range(0, m.layers, prompt.data() + w.start, w.rows, w.start + w.rows == prompt.size());
    r.logits = t.logits;
    r.ids.push_back(t.top());
    for (unsigned s = 1; s < gen; ++s) {
        const auto tok = r.ids.back();
        t.range(0, m.layers, &tok, 1U, true);
        r.ids.push_back(t.top());
    }
    r.dec_logits = t.logits;
    return r;
}

std::vector<Result> run_chain(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen,
                              const std::vector<std::uint32_t>& cuts, std::uint64_t bad_identity_stage = ~0ULL,
                              std::uint32_t relay_decoder = ~0U, Guess guess = Guess::off,
                              const std::vector<std::uint32_t>* truth = nullptr, bool broken_rewind = false) {
    const unsigned stages = unsigned(cuts.size() - 1U);
    std::vector<std::unique_ptr<Channel>> links;
    for (unsigned i = 0; i + 1U < stages; ++i) links.push_back(std::make_unique<Channel>());
    std::vector<Result> out(stages);
    const auto count = layers::windows(prompt.size(), width).size();
    const std::size_t row_bytes = H * 4U;
    std::vector<std::thread> threads;
    for (unsigned s = 0; s < stages; ++s)
        threads.emplace_back([&, s] {
            try {
                layers::Placement p{cuts, s};
                const bool decoder = s == relay_decoder;   // relay: the decoder owns every layer, runs its stage
                Toy t(m, decoder ? 0U : cuts[s], decoder ? m.layers : cuts[s + 1U], width);
                t.stage_end = cuts[s + 1U];
                const std::uint64_t identity = s == bad_identity_stage ? 2U : 1U;
                std::unique_ptr<Pipe> in, outp;
                Channel* up = s ? links[s - 1U].get() : nullptr;      // dir 0: down the line, dir 1: up the line
                Channel* down = s + 1U < stages ? links[s].get() : nullptr;
                const auto options = [&](std::uint32_t cut) {
                    PipeOptions o; o.validate = layers::validator(identity, count, cut, width, row_bytes); return o; };
                if (up)
                    in = std::make_unique<Pipe>(1U, count, [up](std::span<const std::byte> b) { up->send(1, b); },
                        [up](std::span<std::byte> b) { up->receive(0, b); }, [up] { up->close(); }, options(cuts[s]));
                if (down)
                    outp = std::make_unique<Pipe>(0U, count, [down](std::span<const std::byte> b) { down->send(0, b); },
                        [down](std::span<std::byte> b) { down->receive(1, b); }, [down] { down->close(); }, options(cuts[s + 1U]));
                layers::StageOps ops;
                ops.row_bytes = row_bytes;
                ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
                    t.range(p.first(), p.last(), tok.data(), w.rows, head); };
                ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                    if (save) std::memcpy(f.payload.data(), t.x.data(), bytes); else std::memcpy(t.x.data(), f.payload.data(), bytes); };
                ops.fence = [] {};
                (void)layers::prefill(p, prompt, width, identity, in.get(), outp.get(), ops);
                if (p.head()) out[s].logits = t.logits;
                layers::Link lu, ld;
                if (up) { lu.send = [up](std::span<const std::byte> b) { up->send(1, b); }; lu.receive = [up](std::span<std::byte> b) { up->receive(0, b); }; }
                if (down) { ld.send = [down](std::span<const std::byte> b) { down->send(0, b); }; ld.receive = [down](std::span<std::byte> b) { down->receive(1, b); }; }
                layers::Placement dp = p;
                std::uint32_t first = p.head() ? t.top() : 0U;
                if (relay_decoder != ~0U) {
                    layers::RelayOps r;
                    r.save = [&](std::uint32_t layer) { return t.save(layer, layer + 1U); };
                    r.load = [&](std::uint32_t layer, std::span<const std::byte> b) { t.load(layer, layer + 1U, b); };
                    r.layer_bytes = [](std::uint32_t) { return std::uint64_t{H} * 8U; };
                    if (relay_decoder % 2U) r.checksum = [](std::span<const std::byte> b) {   // an injected checksum (odd decoders)
                        std::uint32_t h = 2166136261U; for (auto v : b) { h ^= std::to_integer<std::uint32_t>(v); h *= 16777619U; } return h; };
                    const auto rs = layers::relay_state(p, relay_decoder, first, up ? &lu : nullptr, down ? &ld : nullptr, r);
                    if (!decoder) return;
                    first = rs.token;
                    t.stage_end = m.layers;
                    dp = layers::Placement{{0U, m.layers}, 0U};
                    up = nullptr; down = nullptr;
                }
                layers::DecodeOps d;
                d.row_bytes = row_bytes;
                d.forward = [&](std::uint32_t tok, bool head) { t.range(dp.first(), dp.last(), &tok, 1U, head); };
                d.top = [&] { return t.top(); };
                d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), t.x.data(), row_bytes); };
                d.import_row = [&](std::span<const std::byte> b) { std::memcpy(t.x.data(), b.data(), row_bytes); };
                // The toy's state is recurrent (not position-indexed), so its rewind restores a snapshot taken before
                // every forward; broken_rewind keeps the guessed row's state (negative control: must be detected).
                std::vector<float> snap_rec, snap_hist;
                unsigned snap_committed = 0, calls = 0;
                if (s == 0U && guess != Guess::off) {
                    d.forward = [&](std::uint32_t tok, bool head) {
                        snap_rec = t.rec; snap_hist = t.hist; snap_committed = t.committed;
                        t.range(dp.first(), dp.last(), &tok, 1U, head);
                    };
                    d.guess = [&](std::uint32_t, std::uint32_t& next) {
                        const unsigned c = calls++;   // call c guesses ids[c + 1]
                        const std::uint32_t right = truth->at(c + 1U);
                        switch (guess) {
                        case Guess::oracle: next = right; return true;
                        case Guess::wrong: next = (right + 1U) % V; return true;
                        case Guess::alternate: next = c % 2U == 0U ? right : (right + 3U) % V; return true;
                        default: return false;
                        }
                    };
                    d.rewind = [&] { if (!broken_rewind) { t.rec = snap_rec; t.hist = snap_hist; t.committed = snap_committed; } };
                }
                const auto st = layers::decode(dp, first, gen, up ? &lu : nullptr, down ? &ld : nullptr, d);
                out[s].ids = st.ids;
                out[s].guesses = st.guesses;
                out[s].hits = st.hits;
                if (dp.head()) out[s].dec_logits = t.logits;
            } catch (const std::exception& e) {
                out[s].error = e.what();
                if (s) links[s - 1U]->close();
                if (s + 1U < stages) links[s]->close();
            }
        });
    for (auto& t : threads) t.join();
    return out;
}

// Two-stage prefill handed to a decode that runs on EVERY rank (share_state) with the head's per-window rows returned to
// stage 0 (return_rows): each rank then decodes alone with the whole model; ids, logits bytes and the returned rows must
// equal one rank's.
struct Shared {
    Result res[2];
    std::vector<std::byte> state[2];
    std::vector<unsigned> order[2];
    std::vector<float> head_rows, first_rows;   // the final rows of every window: computed on the head, received on stage 0
    std::uint64_t state_bytes[2]{}, tail_bytes[2]{};
};
Shared run_share(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen, std::uint32_t cut,
                 int corrupt = 0, bool duplex = false) {
    Shared out;
    const std::vector<std::uint32_t> cuts{0, cut, m.layers};
    Channel link;
    const auto wins = layers::windows(prompt.size(), width);
    const auto count = wins.size();
    const std::size_t row_bytes = H * 4U;
    std::atomic<bool> head_done{false};
    const std::size_t chunk = 48;   // not the 40 B message header: every payload (64 B per layer, 96+ B per window) needs several calls
    std::atomic<int> corrupt_left{corrupt};   // payload pieces to damage in flight (fault injection)
    std::vector<std::thread> threads;
    for (unsigned s = 0; s < 2U; ++s)
        threads.emplace_back([&, s] {
            try {
                layers::Placement p{cuts, s};
                Toy t(m, 0, m.layers, width);   // TP-style: every rank holds the whole model
                t.stage_end = cuts[s + 1U];
                PipeOptions po;
                po.validate = layers::validator(1U, count, cut, width, row_bytes);
                std::unique_ptr<Pipe> pipe;
                if (s == 1U)
                    pipe = std::make_unique<Pipe>(1U, count, [&](std::span<const std::byte> b) { link.send(1, b); },
                        [&](std::span<std::byte> b) { link.receive(0, b); }, [&] { link.close(); }, po);
                else
                    pipe = std::make_unique<Pipe>(0U, count, [&](std::span<const std::byte> b) { link.send(0, b); },
                        [&](std::span<std::byte> b) { link.receive(1, b); }, [&] { link.close(); }, po);
                std::vector<float> rows;   // head: the final rows of each window, in order
                layers::StageOps ops;
                ops.row_bytes = row_bytes;
                ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
                    t.range(p.first(), p.last(), tok.data(), w.rows, head);
                    if (p.head()) rows.insert(rows.end(), t.x.begin(), t.x.begin() + std::ptrdiff_t(w.rows * H));
                };
                ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                    if (save) std::memcpy(f.payload.data(), t.x.data(), bytes); else std::memcpy(t.x.data(), f.payload.data(), bytes); };
                ops.fence = [] {};
                (void)layers::prefill(p, prompt, width, 1U, p.embeds() ? nullptr : pipe.get(), p.head() ? nullptr : pipe.get(), ops);
                pipe.reset();
                layers::Link up, down;
                // after the pipes no single transport call may exceed the chunk (a transport that corrupts big writes)
                const auto capped = [&](int dir) { return [&, dir](std::span<const std::byte> b) {
                    if (b.size() > chunk) throw std::runtime_error("a single write above the chunk size");
                    if (b.size() == chunk && corrupt_left.fetch_sub(1) > 0) {
                        std::vector<std::byte> bad(b.begin(), b.end());
                        bad[7] ^= std::byte{0x10};
                        link.send(dir, bad);
                        return;
                    }
                    link.send(dir, b); }; };
                if (s == 1U) { up.send = capped(1); up.receive = [&](std::span<std::byte> b) { link.receive(0, b); }; }
                else { down.send = capped(0); down.receive = [&](std::span<std::byte> b) { link.receive(1, b); }; }
                // the hand-off waits for BOTH stages: the head finishes late, stage 0 must not pass the barrier before that
                if (p.head()) { std::this_thread::sleep_for(std::chrono::milliseconds(60)); head_done.store(true); }
                layers::line_barrier(s ? &up : nullptr, s ? nullptr : &down);
                if (!p.head() && !head_done.load()) out.res[s].error = "hand-off started before the head stage finished";
                const std::uint32_t first = p.head() ? t.top() : 0U;
                layers::RelayOps r;
                // Unequal wire lengths exercise both the duplex prefix and one-way suffix.
                r.save = [&](std::uint32_t layer) {
                    auto image = t.save(layer, layer + 1U);
                    image.resize(image.size() + layer, std::byte{0x5a});
                    return image;
                };
                r.layer_bytes = [](std::uint32_t layer) { return std::uint64_t{H} * 8U + layer; };
                r.load = [&](unsigned layer, std::span<const std::byte> b) {
                    out.order[s].push_back(layer);
                    t.load(layer, layer + 1U, b.first(H * 8U));
                };
                r.chunk_bytes = chunk;
                const auto& peer = s ? up : down;
                const auto exchange = [&](std::span<const std::byte> tx, std::span<std::byte> rx) {
                    if (tx.data() == rx.data() || tx.size() != rx.size()) throw std::runtime_error("exchange buffers");
                    peer.send(tx);
                    peer.receive(rx);
                };
                const auto rs = duplex ? layers::share_state_duplex(p, first, peer, r, exchange)
                                       : layers::share_state(p, first, s ? &up : nullptr, s ? nullptr : &down, r);
                out.state[s] = t.save(0, m.layers);
                out.state_bytes[s] = rs.bytes;
                layers::TailOps tail;
                tail.row_bytes = row_bytes;
                tail.chunk_bytes = chunk;
                tail.save = [&](std::uint32_t w, std::span<std::byte> b) {
                    std::size_t at = 0;
                    for (std::uint32_t i = 0; i < w; ++i) at += std::size_t(wins[i].rows) * H;
                    std::memcpy(b.data(), &rows[at], b.size());
                };
                std::vector<float> got;
                tail.load = [&](std::uint32_t, const layers::Window&, std::span<const std::byte> b) {
                    const auto n = got.size(); got.resize(n + b.size() / 4U); std::memcpy(&got[n], b.data(), b.size()); };
                out.tail_bytes[s] = layers::return_rows(p, prompt.size(), width, s ? &up : nullptr, s ? nullptr : &down, tail);
                if (s == 0U) out.first_rows = got; else out.head_rows = rows;
                // decode alone on the whole model (no links)
                t.stage_end = m.layers;
                layers::Placement dp{{0U, m.layers}, 0U};
                layers::DecodeOps d;
                d.row_bytes = row_bytes;
                d.forward = [&](std::uint32_t tok, bool head) { t.range(0, m.layers, &tok, 1U, head); };
                d.top = [&] { return t.top(); };
                d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), t.x.data(), row_bytes); };
                d.import_row = [&](std::span<const std::byte> b) { std::memcpy(t.x.data(), b.data(), row_bytes); };
                const auto st = layers::decode(dp, rs.token, gen, nullptr, nullptr, d);
                out.res[s].ids = st.ids;
                out.res[s].dec_logits = t.logits;
            } catch (const std::exception& e) {
                out.res[s].error = e.what();
                link.close();
            }
        });
    for (auto& t : threads) t.join();
    return out;
}

std::string text(const std::vector<std::uint32_t>& cuts) {
    std::string s;
    for (auto c : cuts) s += (s.empty() ? "" : ",") + std::to_string(c);
    return s;
}

// The shared two-stage session helpers (prefill_two_stage + link_of): one transport per rank end, the pipe built inside.
struct End {
    Channel* c;
    int out, in;
    bool aborted = false;
    void send(std::span<const std::byte> b) { c->send(out, b); }
    void receive(std::span<std::byte> b) { c->receive(in, b); }
    void abort(const std::string&) { aborted = true; c->close(); }
};
std::vector<Result> run_two_stage(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen,
                                  std::uint32_t cut, std::uint64_t bad_identity_stage = ~0ULL, bool warmup = false) {
    Channel link;
    std::vector<Result> out(2);
    std::vector<std::thread> threads;
    for (unsigned s = 0; s < 2U; ++s)
        threads.emplace_back([&, s] {
            End end{&link, s == 0U ? 0 : 1, s == 0U ? 1 : 0};
            try {
                const layers::Placement p{{0U, cut, m.layers}, s};
                Toy t(m, p.first(), p.last(), width);
                const std::uint32_t cuts[] = {0U, cut, m.layers};
                auto identity = layers::pipeline_identity("toy|" + std::to_string(width), cuts, prompt);
                if (s == bad_identity_stage) ++identity;
                layers::StageOps ops;
                ops.row_bytes = H * 4U;
                ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
                    t.range(p.first(), p.last(), tok.data(), w.rows, head); };
                ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                    if (save) std::memcpy(f.payload.data(), t.x.data(), bytes); else std::memcpy(t.x.data(), f.payload.data(), bytes); };
                ops.fence = [] {};
                (void)layers::warm_prefill_stage(warmup, p, prompt, width, ops,
                    [&](unsigned rows) { std::fill_n(t.x.begin(), rows * H, 0.0F); },
                    [&] {
                        std::ranges::fill(t.rec, 0.0F);
                        std::ranges::fill(t.hist, 0.0F);
                        t.committed = 0;
                    });
                (void)layers::prefill_two_stage(p, prompt, width, identity, end, ops, PipeOptions{});
                if (p.head()) out[s].logits = t.logits;
                const auto channel = layers::link_of(end);
                layers::DecodeOps d;
                d.row_bytes = H * 4U;
                d.forward = [&](std::uint32_t tok, bool head) { t.range(p.first(), p.last(), &tok, 1U, head); };
                d.top = [&] { return t.top(); };
                d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), t.x.data(), b.size()); };
                d.import_row = [&](std::span<const std::byte> b) { std::memcpy(t.x.data(), b.data(), b.size()); };
                out[s].ids = layers::decode(p, p.head() ? t.top() : 0U, gen, p.embeds() ? nullptr : &channel,
                                            p.head() ? nullptr : &channel, d).ids;
            } catch (const std::exception& e) {
                out[s].error = e.what();
                link.close();
            }
        });
    for (auto& t : threads) t.join();
    return out;
}
} // namespace

int main() {
    const Weights m(7);
    std::vector<std::uint32_t> prompt;
    for (unsigned i = 0; i < 10; ++i) prompt.push_back((i * 7U + 3U) % V);
    const unsigned width = 3, gen = 6;   // windows 3,3,3,1
    const auto ref = reference(m, prompt, width, gen);

    {
        // The warm-up owns one local forward and reset, with no seam traffic.
        unsigned clears = 0, forwards = 0, resets = 0;
        bool downstream = false;
        layers::StageOps ops;
        ops.forward = [&](std::span<const std::uint32_t> tokens, const layers::Window& window, bool head) {
            ++forwards;
            expect(tokens.size() == width && window.start == 0 && window.rows == width && head == downstream &&
                   clears == (downstream ? 1U : 0U) && tokens.front() == prompt.front(), "warm-up forward shape");
        };
        const auto clear = [&](std::uint32_t rows) {
            ++clears;
            expect(rows == width && forwards == 1U, "warm-up clears the downstream input before forward");
        };
        const auto reset = [&] {
            ++resets;
            expect(resets == forwards, "warm-up discards state after forward");
        };
        const layers::Placement first{{0, 3, 7}, 0};
        const layers::Placement second{{0, 3, 7}, 1};
        const layers::Placement solo{{0, 7}, 0};
        expect(layers::warm_prefill_stage(false, first, prompt, width, ops, clear, reset) == 0U &&
               layers::warm_prefill_stage(true, solo, prompt, width, ops, clear, reset) == 0U &&
               layers::warm_prefill_stage(true, second, std::span(prompt).first(width), width, ops, clear, reset) == 0U &&
               forwards == 0U && clears == 0U && resets == 0U, "warm-up declines off, one stage and one window");
        expect(layers::warm_prefill_stage(true, first, prompt, width, ops, clear, reset) == width, "warm first stage");
        downstream = true;
        expect(layers::warm_prefill_stage(true, second, prompt, width, ops, clear, reset) == width &&
               forwards == 2U && clears == 1U && resets == 2U, "warm downstream stage");
    }

    // windows partition the prompt in order
    const auto ws = layers::windows(10, 3);
    expect(ws.size() == 4 && ws[3].start == 9 && ws[3].rows == 1, "windows 10/3 = 3,3,3,1");

    // shared two-stage session helpers: every cut equals one rank byte for byte; a foreign identity is refused
    for (std::uint32_t cut = 1; cut < 7; ++cut) {
        const auto r = run_two_stage(m, prompt, width, gen, cut);
        for (unsigned s = 0; s < 2U; ++s) {
            expect(r[s].error.empty(), "two-stage cut " + std::to_string(cut) + " error: " + r[s].error);
            expect(r[s].ids == ref.ids, "two-stage cut " + std::to_string(cut) + " ids differ from one rank");
        }
        expect(r[1].logits.size() == ref.logits.size() &&
                   std::memcmp(r[1].logits.data(), ref.logits.data(), ref.logits.size() * 4U) == 0,
               "two-stage cut " + std::to_string(cut) + " logits bytes differ from one rank");
    }
    {
        const auto warm = run_two_stage(m, prompt, width, gen, 3U, ~0ULL, true);
        expect(warm[0].error.empty() && warm[1].error.empty() && warm[0].ids == ref.ids && warm[1].ids == ref.ids,
               "warm two-stage pipeline preserves tokens");
        expect(warm[1].logits.size() == ref.logits.size() &&
                   std::memcmp(warm[1].logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0,
               "warm two-stage pipeline preserves logit bits");
    }
    {
        const auto r = run_two_stage(m, prompt, width, gen, 3U, 1U);
        expect(!r[1].error.empty(), "two-stage: a foreign identity is refused by the consumer");
    }
    {
        const std::uint32_t cuts[] = {0U, 3U, 7U};
        const std::uint32_t ids[] = {4U, 5U};
        const auto want = layers::fnv(layers::fnv(layers::fnv(14695981039346656037ULL, "tag"), cuts), ids);
        expect(layers::pipeline_identity("tag", cuts, ids) == want, "pipeline_identity = fnv(fnv(fnv(tag), cuts), prompt)");
        const auto costs = layers::parse_window_costs("128:2.5,256:4", 512U, 128U);
        expect(costs.size() == 2U && costs[0].rows == 128U && costs[1].half_ms == 4.0, "parse_window_costs reads ROWS:MS");
        for (const std::string bad : {"100:1", "128:0", "128", "1024:1", "x:1", "-128:1"}) {
            bool refused = false;
            try { (void)layers::parse_window_costs(bad, 512U, 128U); } catch (const std::invalid_argument&) { refused = true; }
            expect(refused, "parse_window_costs refuses " + bad);
        }
        int sent = 0;
        struct Words { int& n; void send(std::span<const std::byte> b) { n += int(b.size()); } void receive(std::span<std::byte>) {} } w{sent};
        layers::send_value(w, std::uint64_t{7});
        expect(sent == 8, "send_value sends the value's bytes");
    }

    std::vector<std::vector<std::uint32_t>> plans{{0, 7}};
    for (std::uint32_t k = 1; k < 7; ++k) plans.push_back({0, k, 7});                     // N = 2, every cut
    for (std::uint32_t a = 1; a < 7; ++a) for (std::uint32_t b = a + 1U; b < 7; ++b) plans.push_back({0, a, b, 7});  // N = 3
    plans.push_back({0, 1, 2, 3, 7}); plans.push_back({0, 2, 4, 6, 7});                    // N = 4
    unsigned checked = 0;
    for (const auto& cuts : plans) {
        const auto r = run_chain(m, prompt, width, gen, cuts);
        for (std::size_t s = 0; s < r.size(); ++s) {
            expect(r[s].error.empty(), "cuts " + text(cuts) + " stage " + std::to_string(s) + " error: " + r[s].error);
            expect(r[s].ids == ref.ids, "cuts " + text(cuts) + " stage " + std::to_string(s) + " ids differ from one rank");
        }
        const auto& last = r.back().logits;
        expect(last.size() == ref.logits.size() && std::memcmp(last.data(), ref.logits.data(), last.size() * 4U) == 0,
               "cuts " + text(cuts) + " last-row logits bytes differ from one rank");
        ++checked;
    }
    // relay to one decoder (every stage of every plan): the decoder's ids equal one rank, the others decode nothing
    unsigned relayed = 0;
    for (const auto& cuts : plans) {
        for (std::uint32_t dec = 0; dec + 1U < cuts.size(); ++dec) {
            const auto r = run_chain(m, prompt, width, gen, cuts, ~0ULL, dec);
            for (std::size_t s = 0; s < r.size(); ++s) {
                expect(r[s].error.empty(), "relay cuts " + text(cuts) + " decoder " + std::to_string(dec) + " stage " + std::to_string(s) + " error: " + r[s].error);
                if (s == dec) expect(r[s].ids == ref.ids, "relay cuts " + text(cuts) + " decoder " + std::to_string(dec) + " ids differ from one rank");
                else expect(r[s].ids.empty(), "relay: a non-decoder stage decoded");
            }
            ++relayed;
        }
    }
    // two-stage prefill shared with a decode on every rank: both ranks' ids / decode logits equal one rank; the head's
    // per-window rows reach stage 0 byte for byte; the state moved is every layer once per direction
    const layers::WindowCost costs[]{{512, 10.0}, {256, 5.3}};
    expect(layers::two_stage_window_rows(2048, costs) == 256 &&
           layers::two_stage_window_rows(8192, costs) == 512 &&
           layers::two_stage_window_rows(32768, costs) == 512, "two-stage fill cost across prompt lengths");
    unsigned shared = 0;
    for (std::uint32_t k = 1; k < 7; ++k) {
        const auto r = run_share(m, prompt, width, gen, k);
        const std::string tag = "share cut " + std::to_string(k);
        for (unsigned s = 0; s < 2U; ++s) {
            expect(r.res[s].error.empty(), tag + " stage " + std::to_string(s) + " error: " + r.res[s].error);
            expect(r.res[s].ids == ref.ids, tag + " stage " + std::to_string(s) + " ids differ from one rank");
            expect(r.res[s].dec_logits.size() == ref.dec_logits.size() &&
                   std::memcmp(r.res[s].dec_logits.data(), ref.dec_logits.data(), ref.dec_logits.size() * 4U) == 0,
                   tag + " stage " + std::to_string(s) + " decode logits bytes differ from one rank");
        }
        expect(r.state_bytes[0] == 7U * H * 8U + 21U && r.state_bytes[1] == r.state_bytes[0],
               tag + " state bytes: every layer once per rank (sent own + received peer's)");
        expect(r.head_rows.size() == prompt.size() * H && r.first_rows == r.head_rows, tag + " returned rows differ from the head's");
        expect(r.tail_bytes[0] == prompt.size() * H * 4U && r.tail_bytes[1] == r.tail_bytes[0], tag + " tail bytes");
        const auto d = run_share(m, prompt, width, gen, k, k == 3 ? 1 : 0, true);
        for (unsigned s = 0; s < 2U; ++s) {
            expect(d.res[s].error.empty(), tag + " duplex: " + d.res[s].error);
            expect(d.order[s] == r.order[s] && d.state[s] == r.state[s] && d.state_bytes[s] == r.state_bytes[s],
                   tag + " duplex import order or state bytes");
            expect(d.res[s].ids == r.res[s].ids && d.first_rows == r.first_rows, tag + " duplex token or tail rows");
        }
        ++shared;
    }
    // a payload damaged in flight once is detected by its checksum and sent again: same ids, one resend counted by the
    // receiver; damaged on every attempt it is refused by name (and nothing hangs)
    {
        const auto r = run_share(m, prompt, width, gen, 3, 1);
        for (unsigned s = 0; s < 2U; ++s) {
            expect(r.res[s].error.empty(), "damaged once, stage " + std::to_string(s) + " error: " + r.res[s].error);
            expect(r.res[s].ids == ref.ids, "damaged once, stage " + std::to_string(s) + " ids differ from one rank");
        }
        const auto bad = run_share(m, prompt, width, gen, 3, 1 << 30);
        expect((bad.res[0].error + bad.res[1].error).find("checksum mismatch") != std::string::npos &&
                   (bad.res[0].error + bad.res[1].error).find("3 attempts") != std::string::npos,
               "damaged on every attempt refused: got '" + bad.res[0].error + "' / '" + bad.res[1].error + "'");
    }
    // pipelined speculation on the first stage: every guess policy gives the one-rank ids and decode logits bytes;
    // the stage-0 counters match the policy; a rewind that keeps the guessed state is detected.
    const unsigned sgen = 12;
    const auto sref = reference(m, prompt, width, sgen);
    std::vector<std::vector<std::uint32_t>> spec_plans;
    for (std::uint32_t k = 1; k < 7; ++k) spec_plans.push_back({0, k, 7});
    spec_plans.push_back({0, 2, 5, 7});
    unsigned spec_checked = 0;
    for (const auto& cuts : spec_plans)
        for (const auto g : {Guess::oracle, Guess::wrong, Guess::alternate, Guess::none}) {
            const auto r = run_chain(m, prompt, width, sgen, cuts, ~0ULL, ~0U, g, &sref.ids);
            const std::string tag = "spec cuts " + text(cuts) + " policy " + std::to_string(int(g));
            for (std::size_t s = 0; s < r.size(); ++s) {
                expect(r[s].error.empty(), tag + " stage " + std::to_string(s) + " error: " + r[s].error);
                expect(r[s].ids == sref.ids, tag + " stage " + std::to_string(s) + " ids differ from one rank");
            }
            const auto& dl = r.back().dec_logits;
            expect(dl.size() == sref.dec_logits.size() && std::memcmp(dl.data(), sref.dec_logits.data(), dl.size() * 4U) == 0,
                   tag + " last decode logits bytes differ from one rank");
            const std::uint64_t n = sgen - 2U;  // guesses: steps 1 .. sgen-2
            const std::uint64_t want_g = g == Guess::none ? 0U : n;
            const std::uint64_t want_h = g == Guess::oracle ? n : g == Guess::alternate ? (n + 1U) / 2U : 0U;
            expect(r[0].guesses == want_g && r[0].hits == want_h,
                   tag + " counters guesses " + std::to_string(r[0].guesses) + " hits " + std::to_string(r[0].hits));
            ++spec_checked;
        }
    {
        const auto r = run_chain(m, prompt, width, sgen, {0, 4, 7}, ~0ULL, ~0U, Guess::wrong, &sref.ids, true);
        const bool same = r.back().ids == sref.ids && r.back().dec_logits.size() == sref.dec_logits.size() &&
                          std::memcmp(r.back().dec_logits.data(), sref.dec_logits.data(), sref.dec_logits.size() * 4U) == 0;
        expect(!same, "negative control: a rewind that keeps the guessed row's state must change ids or logits");
    }
    // a stage with another model/plan identity is refused by name (and nothing hangs)
    const auto bad = run_chain(m, prompt, width, gen, {0, 3, 7}, 1U);
    expect(bad[1].error.find("seam header mismatch") != std::string::npos, "identity mismatch refused: got '" + bad[1].error + "'");
    // Line hello: same version passes; another version or a build without the hello (its first word is the line barrier
    // word) is refused by name on the new side, and nothing hangs (the refusing side closes the link).
    {
        const auto pair_run = [](const std::function<void(const layers::Link&)>& upper,
                                 const std::function<void(const layers::Link&)>& lower) {
            Channel ch;   // q[0]: upper -> lower, q[1]: lower -> upper
            layers::Link to_lower{[&](std::span<const std::byte> b) { ch.send(0, b); }, [&](std::span<std::byte> b) { ch.receive(1, b); }};
            layers::Link to_upper{[&](std::span<const std::byte> b) { ch.send(1, b); }, [&](std::span<std::byte> b) { ch.receive(0, b); }};
            std::string err[2];
            std::thread tu([&] { try { upper(to_lower); } catch (const std::exception& e) { err[0] = e.what(); ch.close(); } });
            std::thread tl([&] { try { lower(to_upper); } catch (const std::exception& e) { err[1] = e.what(); ch.close(); } });
            tu.join();
            tl.join();
            return std::pair{err[0], err[1]};
        };
        const auto hello_up = [](std::uint64_t v) { return [v](const layers::Link& l) { layers::line_hello(nullptr, &l, v); }; };
        const auto hello_low = [](std::uint64_t v) { return [v](const layers::Link& l) { layers::line_hello(&l, nullptr, v); }; };
        const auto same = pair_run(hello_up(layers::wire_version), hello_low(layers::wire_version));
        expect(same.first.empty() && same.second.empty(), "line hello, same version: '" + same.first + "' / '" + same.second + "'");
        const auto other = pair_run(hello_up(layers::wire_version), hello_low(layers::wire_version + 1U));
        const std::string want = "wire version mismatch: this build speaks version ";
        expect(other.first.find(want + std::to_string(layers::wire_version) + ", the downstream peer version " +
                                std::to_string(layers::wire_version + 1U)) != std::string::npos,
               "line hello, other version refused by the upper rank: got '" + other.first + "'");
        expect(other.second.find(want + std::to_string(layers::wire_version + 1U) + ", the upstream peer version " +
                                 std::to_string(layers::wire_version)) != std::string::npos,
               "line hello, other version refused by the lower rank: got '" + other.second + "'");
        const auto old_low = pair_run(hello_up(layers::wire_version), [](const layers::Link& l) { layers::line_barrier(&l, nullptr); });
        expect(old_low.first.find("downstream peer sent no wire hello") != std::string::npos,
               "line hello, a lower rank without the hello refused: got '" + old_low.first + "'");
        const auto old_up = pair_run([](const layers::Link& l) { layers::line_barrier(nullptr, &l); }, hello_low(layers::wire_version));
        expect(old_up.second.find("upstream peer sent no wire hello") != std::string::npos,
               "line hello, an upper rank without the hello refused: got '" + old_up.second + "'");
    }
    // A damaged message HEADER (length or layer) is a named protocol error before any payload is allocated or read.
    {
        const auto relay_error = [](std::uint64_t layer, std::uint64_t length, bool exact,
                                    std::uint64_t count = 3U, bool repeat = false, bool wrong_side = false) {
            Channel ch;
            const std::uint64_t header[5] = {layers::state_magic, layer, length, 0U, 1U};
            ch.send(0, std::as_bytes(std::span(&count, 1)));
            ch.send(0, std::as_bytes(std::span(header)));
            if (repeat) {
                const std::array<std::byte, 64> payload{};
                ch.send(0, payload);
                ch.send(0, std::as_bytes(std::span(header)));
            }
            ch.close();
            layers::Link from{[](std::span<const std::byte>) {}, [&](std::span<std::byte> b) { ch.receive(0, b); }};
            layers::Link down{[](std::span<const std::byte>) {}, [](std::span<std::byte>) {}};
            layers::RelayOps ops;
            ops.load = [](std::uint32_t, std::span<const std::byte>) {};
            if (exact) ops.layer_bytes = [](std::uint32_t) { return std::uint64_t{64}; };
            if (repeat) ops.checksum = [](std::span<const std::byte>) { return 0U; };
            try {
                const layers::Placement place{wrong_side ? std::vector<std::uint32_t>{0, 3, 7, 9}
                                                         : std::vector<std::uint32_t>{0, 3, 7}, 1};
                (void)layers::relay_state(place, wrong_side ? 2U : 1U, 0U, &from, wrong_side ? &down : nullptr, ops);
            } catch (const std::exception& e) { return std::string(e.what()); }
            return std::string("no error");
        };
        const auto huge = relay_error(0U, std::uint64_t{1} << 40, true);
        expect(huge.find("message length 1099511627776 bytes for layer 0, expected 64 (protocol error)") != std::string::npos,
               "relay header with a huge length refused before allocation: got '" + huge + "'");
        const auto unsized = relay_error(0U, 64U, false);
        expect(unsized.find("the decoder needs its layer state sizes") != std::string::npos,
               "a decoder without its layer sizes refused before reading: got '" + unsized + "'");
        const auto own = relay_error(3U, 64U, true);
        expect(own.find("message names layer 3 of the receiving stage itself (protocol error)") != std::string::npos,
               "relay header naming a layer of the decoder's own stage refused before allocation: got '" + own + "'");
        const auto wide = relay_error((std::uint64_t{1} << 32) + 1U, 64U, true);
        expect(wide.find("of a 7-layer plan (protocol error)") != std::string::npos,
               "relay header naming a layer past 32 bits refused: got '" + wide + "'");
        const auto off = relay_error(1U, 65U, true);
        expect(off.find("message length 65 bytes for layer 1, expected 64 (protocol error)") != std::string::npos,
               "relay header with a wrong layer length refused: got '" + off + "'");
        const auto layer = relay_error(9U, 64U, true);
        expect(layer.find("message names layer 9 of a 7-layer plan") != std::string::npos,
               "relay header naming a layer outside the plan refused: got '" + layer + "'");
        const auto wrong_count = relay_error(0U, 64U, true, 4U);
        expect(wrong_count.find("message count 4, expected 3") != std::string::npos,
               "relay count checked before the first layer header: got '" + wrong_count + "'");
        const auto repeat = relay_error(0U, 64U, true, 3U, true);
        expect(repeat.find("unexpected or repeated layer 0") != std::string::npos,
               "duplicate relay layer refused before its payload: got '" + repeat + "'");
        const auto wrong_side = relay_error(7U, 64U, false, 3U, false, true);
        expect(wrong_side.find("unexpected or repeated layer 7") != std::string::npos,
               "forwarder refuses a layer from the opposite side before its payload: got '" + wrong_side + "'");
        Channel ch;
        const std::uint64_t header[5] = {layers::tail_magic, 0U, std::uint64_t{1} << 40, 0U, 4U};
        ch.send(0, std::as_bytes(std::span(header)));
        layers::Link from{[&](std::span<const std::byte> b) { ch.send(1, b); }, [&](std::span<std::byte> b) { ch.receive(0, b); }};
        layers::TailOps tail;
        tail.row_bytes = 16U;
        tail.load = [](std::uint32_t, const layers::Window&, std::span<const std::byte>) {};
        std::string got = "no error";
        try {
            (void)layers::return_rows(layers::Placement{{0, 3, 7}, 0}, 10U, 4U, nullptr, &from, tail);
        } catch (const std::exception& e) { got = e.what(); }
        expect(got.find("tail rows: message does not match the window (window 0, length 1099511627776 bytes, expected 64)") !=
                   std::string::npos,
               "tail header with a damaged length refused before allocation: got '" + got + "'");
    }
    // Exact BF16 layer-pipeline seam (strix/pair/bf16_wire.hpp): when residual values are BF16-rounded, prefill + decode
    // (including pipelined speculation and interleaved StageMap) cut seam wire bytes in half and keep bitwise-identical
    // logits and decoded IDs; non-BF16 values and mismatched seam formats are refused fail-closed.
    {
        auto round_bf16 = [](float x) {
            std::uint32_t b = 0;
            std::memcpy(&b, &x, 4);
            b &= 0xFFFF0000U;
            std::memcpy(&x, &b, 4);
            return x;
        };
        auto run_bf16_case = [&](bool round_residuals, layers::SeamFormat format, bool use_guess,
                                 std::uint64_t& prefill_wire_bytes, std::uint64_t& decode_wire_bytes,
                                 std::vector<float>& out_logits, std::vector<float>& out_dec_logits,
                                 std::vector<std::uint32_t>& out_ids, std::string& out_error) {
            const std::vector<std::uint32_t> cuts{0, 2, 5};
            const unsigned stages = 2U;
            const std::vector<std::uint32_t> bf16_prompt{1, 4, 2, 9, 0, 7, 3, 5, 6, 8, 2};
            const unsigned bf16_width = 4U, bf16_gen = 6U;
            const std::size_t fp32_row_bytes = H * sizeof(float);
            const std::size_t wire_row_bytes = layers::seam_wire_bytes(fp32_row_bytes, format);
            const auto count = layers::windows(bf16_prompt.size(), bf16_width).size();
            Channel link;
            std::atomic<std::uint64_t> pf_bytes{0}, dec_bytes{0};
            std::string errs[2];
            std::vector<std::thread> threads;
            for (unsigned s = 0; s < stages; ++s) {
                threads.emplace_back([&, s] {
                    try {
                        layers::Placement p{cuts, s};
                        Toy t(m, cuts[s], cuts[s + 1U], bf16_width);
                        const auto run_range = [&](const std::uint32_t* tok, unsigned rows, bool head) {
                            t.range(p.first(), p.last(), tok, rows, head);
                            if (round_residuals && !p.head()) {
                                for (std::size_t i = 0; i < std::size_t{rows} * H; ++i) t.x[i] = round_bf16(t.x[i]);
                            }
                        };
                        PipeOptions po;
                        po.validate = layers::validator(77U, count, cuts[1], bf16_width, wire_row_bytes, format);
                        std::unique_ptr<Pipe> pipe;
                        if (s == 1U) {
                            pipe = std::make_unique<Pipe>(1U, count, [&](std::span<const std::byte> b) { link.send(1, b); },
                                [&](std::span<std::byte> b) { link.receive(0, b); }, [&] { link.close(); }, po);
                        } else {
                            pipe = std::make_unique<Pipe>(0U, count, [&](std::span<const std::byte> b) {
                                pf_bytes.fetch_add(b.size());
                                link.send(0, b);
                            }, [&](std::span<std::byte> b) { link.receive(1, b); }, [&] { link.close(); }, po);
                        }
                        layers::StageOps ops;
                        ops.row_bytes = wire_row_bytes;
                        ops.seam_format = format;
                        ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
                            run_range(tok.data(), w.rows, head);
                        };
                        ops.seam = layers::host_seam_io(
                            [&](std::size_t) { return std::as_writable_bytes(std::span<float>(t.x)); }, format);
                        ops.fence = [] {};
                        (void)layers::prefill(p, bf16_prompt, bf16_width, 77U, p.embeds() ? nullptr : pipe.get(),
                                              p.head() ? nullptr : pipe.get(), ops);
                        pipe.reset();
                        if (p.head()) out_logits = t.logits;
                        layers::Link lk;
                        if (s == 0U) {
                            lk.send = [&](std::span<const std::byte> b) { dec_bytes.fetch_add(b.size()); link.send(0, b); };
                            lk.receive = [&](std::span<std::byte> b) { link.receive(1, b); };
                        } else {
                            lk.send = [&](std::span<const std::byte> b) { link.send(1, b); };
                            lk.receive = [&](std::span<std::byte> b) { link.receive(0, b); };
                        }
                        layers::DecodeOps d;
                        d.row_bytes = fp32_row_bytes;
                        d.seam_format = format;
                        std::vector<float> snap_rec, snap_hist;
                        unsigned snap_committed = 0;
                        d.forward = [&](std::uint32_t tok, bool head) {
                            snap_rec = t.rec; snap_hist = t.hist; snap_committed = t.committed;
                            run_range(&tok, 1U, head);
                        };
                        d.top = [&] { return t.top(); };
                        d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), t.x.data(), fp32_row_bytes); };
                        d.import_row = [&](std::span<const std::byte> b) { std::memcpy(t.x.data(), b.data(), fp32_row_bytes); };
                        if (s == 0U && use_guess) {
                            d.guess = [](std::uint32_t last, std::uint32_t& next) { next = (last + 1U) % V; return true; };
                            d.rewind = [&] { t.rec = snap_rec; t.hist = snap_hist; t.committed = snap_committed; };
                        }
                        const auto dec = layers::decode(p, p.head() ? t.top() : 0U, bf16_gen,
                                                        s == 1U ? &lk : nullptr, s == 0U ? &lk : nullptr, d);
                        if (p.head()) {
                            out_ids = dec.ids;
                            out_dec_logits = t.logits;
                        }
                    } catch (const std::exception& e) {
                        errs[s] = e.what();
                        link.close();
                    }
                });
            }
            for (auto& th : threads) th.join();
            prefill_wire_bytes = pf_bytes.load();
            decode_wire_bytes = dec_bytes.load();
            out_error = !errs[0].empty() ? errs[0] : errs[1];
        };

        std::uint64_t pf_fp32 = 0, dec_fp32 = 0, pf_bf16 = 0, dec_bf16 = 0, pf_g = 0, dec_g = 0;
        std::vector<float> lg_fp32, d_lg_fp32, lg_bf16, d_lg_bf16, lg_g, d_lg_g;
        std::vector<std::uint32_t> ids_fp32, ids_bf16, ids_g;
        std::string err_fp32, err_bf16, err_g;

        run_bf16_case(true, layers::SeamFormat::fp32, false, pf_fp32, dec_fp32, lg_fp32, d_lg_fp32, ids_fp32, err_fp32);
        run_bf16_case(true, layers::SeamFormat::bf16_exact, false, pf_bf16, dec_bf16, lg_bf16, d_lg_bf16, ids_bf16, err_bf16);
        run_bf16_case(true, layers::SeamFormat::bf16_exact, true, pf_g, dec_g, lg_g, d_lg_g, ids_g, err_g);

        expect(err_fp32.empty(), "bf16 seam baseline fp32 ok: " + err_fp32);
        expect(err_bf16.empty(), "bf16 seam exact ok: " + err_bf16);
        expect(err_g.empty(), "bf16 seam exact + guess ok: " + err_g);
        expect(lg_bf16.size() == lg_fp32.size() &&
                   std::memcmp(lg_bf16.data(), lg_fp32.data(), lg_fp32.size() * sizeof(float)) == 0,
               "bf16 exact seam prefill logits bitwise equal to fp32");
        expect(d_lg_bf16.size() == d_lg_fp32.size() &&
                   std::memcmp(d_lg_bf16.data(), d_lg_fp32.data(), d_lg_fp32.size() * sizeof(float)) == 0,
               "bf16 exact seam decode logits bitwise equal to fp32");
        expect(ids_bf16 == ids_fp32, "bf16 exact seam decoded ids equal to fp32");
        expect(ids_g == ids_fp32 && d_lg_g.size() == d_lg_fp32.size() &&
                   std::memcmp(d_lg_g.data(), d_lg_fp32.data(), d_lg_fp32.size() * sizeof(float)) == 0,
               "bf16 exact seam with pipelined speculation bitwise equal to fp32");
        // Prefill payload shrinks by 11 rows * (32 - 16) = 176 B; decode payload shrinks by 5 steps * (32 - 16) = 80 B.
        expect(pf_fp32 - pf_bf16 == 11U * (H * sizeof(float) / 2U), "bf16 exact seam cuts prefill payload bytes in half");
        expect(dec_fp32 - dec_bf16 == 5U * (H * sizeof(float) / 2U), "bf16 exact seam cuts decode payload bytes in half");

        // Fail-closed: non-BF16 FP32 residuals must be refused.
        std::uint64_t pf_bad = 0, dec_bad = 0;
        std::vector<float> lg_bad, d_lg_bad;
        std::vector<std::uint32_t> ids_bad;
        std::string err_bad;
        run_bf16_case(false, layers::SeamFormat::bf16_exact, false, pf_bad, dec_bad, lg_bad, d_lg_bad, ids_bad, err_bad);
        expect(err_bad.find("not a bfloat16") != std::string::npos,
               "bf16 exact seam refuses non-BF16 FP32 residual: got '" + err_bad + "'");

        // Validator refuses mismatched seam format even when bytes match.
        {
            const auto check_bf16 = layers::validator(77U, 1U, 2U, 4U, 16U, layers::SeamFormat::bf16_exact);
            PipeHeader h{};
            h[layers::w_magic] = layers::seam_magic;
            h[1] = 0U; h[41] = 1U; h[layers::w_cut] = 2U; h[layers::w_identity] = 77U;
            h[layers::w_rows] = 2U; h[layers::w_bytes] = 32U;
            h[layers::w_format] = static_cast<std::uint64_t>(layers::SeamFormat::fp32);
            bool refused = false;
            try { (void)check_bf16(h, 0U); } catch (const std::runtime_error&) { refused = true; }
            expect(refused, "validator refuses mismatched seam format word");
            h[layers::w_format] = static_cast<std::uint64_t>(layers::SeamFormat::bf16_exact);
            expect(check_bf16(h, 0U) == 32U, "validator accepts matching bf16_exact seam format word");
        }
    }
    // stage/cut validation
    bool threw = false;
    try { layers::Placement{{0, 3, 3, 7}, 0}.check(); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "non-increasing cuts refused");
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("PASS: layer pipeline over N ranks (%u plans, N=1..4, ids and logits bytes equal to one rank; "
                "%u relayed decodes equal; %u shared-state decodes + tail rows equal; %u pipelined-speculation runs equal, "
                "negative control detected)\n",
                checked, relayed, shared, spec_checked);
    return 0;
}
