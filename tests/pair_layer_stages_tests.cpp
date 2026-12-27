// Interleaved virtual stages of the shared layer pipeline (include/strix/pair/layer_pipeline.hpp prefill / decode over a
// StageMap): ranks over loopback transports run interleaved stages of a toy engine whose every layer keeps its
// own sequence state; the head logits and the greedy ids must be BITWISE those of the single-rank loop at the same
// window width, for v = 1..3, uneven cuts and 1..9 chunks (more than one StagePipes group). Also: a half cut and a
// missing range hook are refused, and a seam from another model/plan identity stops both ranks.
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link_mux.hpp"

#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace strix::pair;
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

constexpr unsigned H = 8, V = 13;
struct Weights {
    unsigned layers;
    std::vector<float> w, embed, head;
    explicit Weights(unsigned l) : layers(l), w(std::size_t(l) * H * H), embed(std::size_t(V) * H), head(std::size_t(V) * H) {
        std::uint32_t s = 777U;
        const auto next = [&] { s = s * 1664525U + 1013904223U; return float(int(s >> 9) % 2001 - 1000) / 1000.0F; };
        for (auto* v : {&w, &embed, &head}) for (auto& x : *v) x = next();
    }
};
// One rank's engine: touches only the layers it owns; every layer keeps its own recurrent state and row count.
struct Toy {
    const Weights& m;
    std::vector<bool> owned;
    std::vector<float> rec, hist, x, logits;
    std::vector<unsigned> committed;
    Toy(const Weights& w, std::vector<bool> own, unsigned max_rows)
        : m(w), owned(std::move(own)), rec(std::size_t(w.layers) * H), hist(std::size_t(w.layers) * H),
          x(std::size_t(max_rows) * H), logits(V), committed(w.layers) {}
    void range(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned rows, bool head) {
        if (first == 0U)
            for (unsigned r = 0; r < rows; ++r) std::memcpy(&x[std::size_t(r) * H], &m.embed[std::size_t(tokens[r]) * H], H * 4U);
        for (unsigned l = first; l < last; ++l) {
            if (!owned[l]) throw std::logic_error("toy: layer not owned by this rank");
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
                    y[j] = acc + 0.5F * re[j] + 0.25F * hi[j] / float(committed[l] + r + 1U);
                }
                for (unsigned j = 0; j < H; ++j) xr[j] += 0.5F * std::tanh(y[j]);
            }
            committed[l] += rows;
        }
        if (head) {
            const float* xl = &x[std::size_t(rows - 1U) * H];
            for (unsigned v = 0; v < V; ++v) {
                float acc = 0.0F;
                for (unsigned j = 0; j < H; ++j) acc += m.head[std::size_t(v) * H + j] * xl[j];
                logits[v] = acc;
            }
        }
    }
    std::uint32_t top() const {
        std::uint32_t best = 0;
        for (std::uint32_t v = 1; v < V; ++v) if (logits[v] > logits[best]) best = v;
        return best;
    }
};

class Stream {   // one ordered byte stream of a loopback transport
public:
    void send(std::span<const std::byte> d) {
        std::lock_guard lock(mu_);
        if (aborted_) throw std::runtime_error("loopback aborted");
        q_.insert(q_.end(), d.begin(), d.end());
        cv_.notify_all();
    }
    void receive(std::span<std::byte> d) {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return aborted_ || q_.size() >= d.size(); });
        if (q_.size() < d.size()) throw std::runtime_error("loopback aborted");
        std::copy_n(q_.begin(), d.size(), d.begin());
        q_.erase(q_.begin(), q_.begin() + static_cast<std::ptrdiff_t>(d.size()));
    }
    void abort() { std::lock_guard lock(mu_); aborted_ = true; cv_.notify_all(); }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::byte> q_;
    bool aborted_ = false;
};
struct Channel {   // full duplex: side 0 sends on ab, side 1 on ba
    Stream ab, ba;
    void abort() { ab.abort(); ba.abort(); }
    PipeLink end(unsigned side) {
        auto& out = side == 0U ? ab : ba;
        auto& in = side == 0U ? ba : ab;
        return {[&out](std::span<const std::byte> d) { out.send(d); }, [&in](std::span<std::byte> d) { in.receive(d); },
            [this] { abort(); }};
    }
    layers::Link link(unsigned side) {
        auto& out = side == 0U ? ab : ba;
        auto& in = side == 0U ? ba : ab;
        return {[&out](std::span<const std::byte> d) { out.send(d); }, [&in](std::span<std::byte> d) { in.receive(d); }};
    }
};

struct Result {
    std::vector<float> logits, decode_logits;
    std::vector<std::uint32_t> ids;
    std::string error;
    std::uint64_t guesses = 0, hits = 0;
    std::vector<float> rec, hist;
    std::vector<unsigned> committed;
};

Result reference(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen) {
    Toy t(m, std::vector<bool>(m.layers, true), width);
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
    r.decode_logits = t.logits;
    r.rec = t.rec;
    r.hist = t.hist;
    r.committed = t.committed;
    return r;
}

// The step form of the same toy (StageOps::step, inline seams): the engine meets its seams inside its own step and
// writes the seam header words itself; the executor owns acquire / release and their order (load released before save).
void bind_inline_seams(layers::StageOps& ops, Toy& t, const StageMap& map, std::span<const std::uint32_t> prompt,
                       std::uint64_t identity, std::size_t row_bytes) {
    ops.range = nullptr;
    ops.seam = nullptr;
    ops.step = [&t, map, prompt, identity, row_bytes](const StageStep& step, const layers::Window& w, bool head,
                                                      const layers::StageSeamPort& port) {
        const auto tok = prompt.subspan(w.start, w.rows);
        const auto bytes = std::size_t(w.rows) * row_bytes;
        if (step.stage != 0U) port.load([&](PipeFrame& f) {
            if (f.header[layers::w_start] != w.start || f.header[layers::w_rows] != w.rows) throw std::runtime_error("inline seam window");
            std::memcpy(t.x.data(), f.payload.data(), bytes);
        });
        t.range(map.cuts[step.stage].layer, map.cuts[step.stage + 1U].layer, tok.data(), w.rows, head);
        if (step.stage + 1U < map.stages()) port.save([&](PipeFrame& f) {
            auto& h = f.header;
            h[layers::w_magic] = layers::seam_magic; h[layers::w_start] = w.start; h[layers::w_rows] = w.rows;
            h[layers::w_bytes] = bytes; h[layers::w_identity] = identity;
            h[layers::w_tokens] = layers::fnv(14695981039346656037ULL, tok); h[layers::w_cut] = map.cuts[step.stage + 1U].wire();
            f.resize(bytes);
            std::memcpy(f.payload.data(), t.x.data(), bytes);
        });
    };
}

// muxed: both directions of the stage pipes ride ONE link through strix::pair::LinkMux (channel 0 forward, 1 reverse,
// small pieces so frames are cut); after close() the decode runs on the same raw link.
std::vector<Result> run_pair(const Weights& m, const std::vector<std::uint32_t>& prompt, unsigned width, unsigned gen,
                             const StageMap& map, unsigned bad_identity_rank = 2U, bool muxed = false,
                             std::span<const std::uint32_t> guesses = {}, bool inline_seams = false) {
    Channel forward, reverse;
    std::vector<std::unique_ptr<Channel>> links;
    for (unsigned rank = 0; rank < map.world; ++rank) links.push_back(std::make_unique<Channel>());
    std::vector<Result> out(map.world);
    const auto chunks = layers::windows(prompt.size(), width).size();
    const std::size_t row_bytes = H * 4U;
    const auto body = [&](unsigned rank) {
        try {
            std::vector<bool> own(m.layers);
            for (unsigned l = 0; l < m.layers; ++l) own[l] = map.owns(rank, l);
            Toy t(m, own, width);
            const std::uint64_t identity = rank == bad_identity_rank ? 2U : 1U;
            PipeOptions options;
            options.validate = layers::stage_validator(identity, map, width, row_bytes);
            std::unique_ptr<strix::pair::LinkMux> mux;
            PipeLink fl = forward.end(rank), rl = reverse.end(rank);
            if (muxed) {
                const auto raw = forward.end(rank);
                mux = std::make_unique<strix::pair::LinkMux>(raw.send, raw.receive, [&](const std::string&) { forward.abort(); },
                                                             2U, std::size_t{24});
                for (std::uint32_t ch = 0; ch < 2U; ++ch) {
                    auto& l = ch == 0U ? fl : rl;
                    l.send = [&mux, ch](std::span<const std::byte> d) { mux->send(ch, d); };
                    l.receive = [&mux, ch](std::span<std::byte> d) { mux->receive(ch, d); };
                    l.abort = [&mux] { mux->abort("stage pipe abort"); };
                }
            }
            const auto previous = rank == 0U ? map.world - 1U : rank - 1U;
            auto pipes = map.world == 2U ? std::make_unique<StagePipes>(rank, map, chunks, fl, rl, options)
                : std::make_unique<StagePipes>(rank, map, chunks, StagePipeLinks{links[rank]->end(0U), links[previous]->end(1U)}, options);
            layers::StageOps ops;
            ops.row_bytes = row_bytes;
            ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
                t.range(a, b, tok.data(), w.rows, head); };
            ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                if (save) std::memcpy(f.payload.data(), t.x.data(), bytes); else std::memcpy(t.x.data(), f.payload.data(), bytes); };
            ops.fence = [] {};
            if (inline_seams) bind_inline_seams(ops, t, map, prompt, identity, row_bytes);
            (void)layers::prefill(map, rank, prompt, width, identity, *pipes, ops);
            pipes.reset();
            if (mux) mux->close();
            const bool head_rank = map.owner(map.stages() - 1U) == rank;
            if (head_rank) out[rank].logits = t.logits;
            layers::DecodeOps d;
            d.row_bytes = row_bytes;
            d.range = [&](std::uint32_t tok, std::uint32_t a, std::uint32_t b, bool head) { t.range(a, b, &tok, 1U, head); };
            d.top = [&] { return t.top(); };
            d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), t.x.data(), row_bytes); };
            d.import_row = [&](std::span<const std::byte> b) { std::memcpy(t.x.data(), b.data(), row_bytes); };
            unsigned cursor = 0;
            std::vector<float> rec, hist;
            std::vector<unsigned> committed;
            if (rank == map.owner(0U) && !guesses.empty()) {
                d.guess = [&](std::uint32_t, std::uint32_t& next) {
                    rec = t.rec;
                    hist = t.hist;
                    committed = t.committed;
                    next = guesses[cursor++];
                    return true;
                };
                d.rewind = [&] {
                    t.rec = rec;
                    t.hist = hist;
                    t.committed = committed;
                };
            }
            const auto up = links[previous]->link(1U), down = links[rank]->link(0U);
            const auto decoded = map.world == 2U ? layers::decode(map, rank, head_rank ? t.top() : 0U, gen, forward.link(rank), d)
                : layers::decode(map, rank, head_rank ? t.top() : 0U, gen, &up, &down, d);
            out[rank].ids = decoded.ids;
            out[rank].guesses = decoded.guesses;
            out[rank].hits = decoded.hits;
            if (head_rank) out[rank].decode_logits = t.logits;
            out[rank].rec = std::move(t.rec);
            out[rank].hist = std::move(t.hist);
            out[rank].committed = std::move(t.committed);
        } catch (const std::exception& e) {
            out[rank].error = e.what();
            forward.abort();
            reverse.abort();
            for (const auto& link : links) link->abort();
        }
    };
    std::vector<std::thread> ranks;
    for (unsigned rank = 0; rank < map.world; ++rank) ranks.emplace_back(body, rank);
    for (auto& rank : ranks) rank.join();
    return out;
}

std::vector<std::uint32_t> make_prompt(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint32_t> p(n);
    for (auto& t : p) { seed = seed * 22695477U + 1U; t = (seed >> 16) % V; }
    return p;
}
} // namespace

int main() {
    constexpr unsigned L = 12, gen = 6;
    const Weights m(L);
    for (const auto* cuts : {"0,4,8,12", "0,1,3,6,8,11,12"}) {
        const auto map = StageMap::parse(cuts, L, 3U);
        const auto prompt = make_prompt(37U, 9U);
        const auto ref = reference(m, prompt, 8U, gen);
        const auto got = run_pair(m, prompt, 8U, gen, map, map.world);
        for (const auto& rank : got) expect(rank.error.empty() && rank.ids == ref.ids, "three ranks match serial IDs");
        const auto& head = got.back();
        const auto equal = [](const auto& lhs, const auto& rhs) {
            return lhs.size() == rhs.size() && std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(float)) == 0;
        };
        expect(equal(head.logits, ref.logits) && equal(head.decode_logits, ref.decode_logits),
               "three ranks match serial prefill and decode logits bitwise");
        for (unsigned l = 0; l < L; ++l) {
            const auto& owner = got[map.owner(map.stage_of(l))];
            const auto bits = [offset = std::size_t(l) * H](const auto& a, const auto& b) {
                return a.size() == b.size() && std::memcmp(a.data() + offset, b.data() + offset, H * sizeof(float)) == 0;
            };
            expect(bits(owner.rec, ref.rec) && bits(owner.hist, ref.hist) && owner.committed[l] == ref.committed[l],
                   "three ranks preserve every owned layer's state bitwise");
        }
        // One-node local identity emulation (prefill_local) for world=3, both range and inline step forms.
        const auto ws = layers::windows(prompt.size(), 8U);
        for (const bool inline_form : {false, true}) {
            Toy local(m, std::vector<bool>(m.layers, true), 8U);
            layers::StageOps ops;
            ops.row_bytes = H * 4U;
            ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool run_head) {
                local.range(a, b, tok.data(), w.rows, run_head);
            };
            ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                if (save) std::memcpy(f.payload.data(), local.x.data(), bytes);
                else std::memcpy(local.x.data(), f.payload.data(), bytes);
            };
            if (inline_form) bind_inline_seams(ops, local, map, prompt, 1U, ops.row_bytes);
            std::string error;
            try { (void)layers::prefill_local(map, ws, prompt, 1U, ops); } catch (const std::exception& e) { error = e.what(); }
            expect(error.empty() && equal(local.logits, ref.logits),
                   std::string("world=3 prefill_local ") + (inline_form ? "step" : "range") + " matches single rank bitwise: " + error);
        }
    }
    const char* maps[] = {"0,6,12", "0,2,7,9,12", "0,1,3,6,8,11,12", "0,5,6,7,8,11,12"};
    struct Case { std::size_t prompt; unsigned width; };
    const Case cases[] = {{5, 8}, {37, 8}, {64, 16}, {70, 8}, {33, 4}};
    for (const char* text : maps) {
        const auto map = StageMap::parse(text, L);
        for (const auto& c : cases) {
            const auto prompt = make_prompt(c.prompt, static_cast<std::uint32_t>(c.prompt * 31U + c.width));
            const auto ref = reference(m, prompt, c.width, gen);
            const auto got = run_pair(m, prompt, c.width, gen, map);
            const std::string tag = std::string(text) + " prompt " + std::to_string(c.prompt) + " width " + std::to_string(c.width);
            expect(got[0].error.empty() && got[1].error.empty(), tag + ": ran (" + got[0].error + " | " + got[1].error + ")");
            expect(got[1].logits.size() == ref.logits.size() &&
                       std::memcmp(got[1].logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0,
                   tag + ": head logits bitwise == single rank");
            expect(got[0].ids == ref.ids && got[1].ids == ref.ids, tag + ": greedy ids == single rank on both ranks");
            auto guesses = std::vector<std::uint32_t>(ref.ids.begin() + 1, ref.ids.end() - 1);
            guesses[1] = (guesses[1] + 1U) % V;
            const auto guessed = run_pair(m, prompt, c.width, gen, map, 2U, false, guesses);
            expect(guessed[0].guesses == gen - 2U && guessed[0].hits == gen - 3U,
                   tag + ": copy hits and rewind both exercised");
            expect(guessed[0].ids == ref.ids && guessed[1].ids == ref.ids &&
                       guessed[1].decode_logits.size() == ref.decode_logits.size() &&
                       std::memcmp(guessed[1].decode_logits.data(), ref.decode_logits.data(),
                                   ref.decode_logits.size() * sizeof(float)) == 0,
                   tag + ": speculation preserves decode ids and logits");
            // Inline seams (the Qwen form: seams inside the engine step) over the shared executor, plain and muxed
            // (v = 3 over one muxed link is the shape that deadlocked when an input was held across acquire_out).
            for (const bool muxed : {false, true}) {
                const auto in = run_pair(m, prompt, c.width, gen, map, 2U, muxed, {}, true);
                const std::string itag = tag + (muxed ? " inline muxed" : " inline");
                expect(in[0].error.empty() && in[1].error.empty(), itag + ": ran (" + in[0].error + " | " + in[1].error + ")");
                expect(in[1].logits.size() == ref.logits.size() &&
                           std::memcmp(in[1].logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0 &&
                           in[0].ids == ref.ids && in[1].ids == ref.ids,
                       itag + ": head logits bitwise and ids == single rank");
            }
            // One node, every stage (prefill_local, the identity emulation), range and step forms.
            for (const bool inline_form : {false, true}) {
                std::vector<bool> all(m.layers, true);
                Toy t(m, all, c.width);
                layers::StageOps ops;
                ops.row_bytes = H * 4U;
                ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
                    t.range(a, b, tok.data(), w.rows, head); };
                ops.seam = [&](PipeFrame& f, bool save, std::size_t bytes) {
                    if (save) std::memcpy(f.payload.data(), t.x.data(), bytes); else std::memcpy(t.x.data(), f.payload.data(), bytes); };
                if (inline_form) bind_inline_seams(ops, t, map, prompt, 1U, ops.row_bytes);
                const auto ws = layers::windows(prompt.size(), c.width);
                std::string error;
                try { (void)layers::prefill_local(map, ws, prompt, 1U, ops); } catch (const std::exception& e) { error = e.what(); }
                expect(error.empty() && t.logits.size() == ref.logits.size() &&
                           std::memcmp(t.logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0,
                       tag + (inline_form ? " local step" : " local range") + ": head logits bitwise == single rank (" + error + ")");
            }
            const auto mux = run_pair(m, prompt, c.width, gen, map, 2U, true);
            expect(mux[0].error.empty() && mux[1].error.empty(), tag + " muxed: ran (" + mux[0].error + " | " + mux[1].error + ")");
            expect(mux[1].logits.size() == ref.logits.size() &&
                       std::memcmp(mux[1].logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0 &&
                       mux[0].ids == ref.ids && mux[1].ids == ref.ids,
                   tag + " muxed: one link carries both directions, logits bitwise and ids == single rank");
        }
    }
    {   // a seam from another identity stops both ranks (no hang)
        const auto map = StageMap::parse("0,2,7,9,12", L);
        const auto prompt = make_prompt(37, 5U);
        const auto got = run_pair(m, prompt, 8, gen, map, 1U);
        expect(!got[0].error.empty() && !got[1].error.empty(), "identity mismatch stops both ranks");
    }
    {   // the shared default map: v = 3 on uniform layers, v = 1 for one window, v lowered for few layers
        expect(strix::pair::default_stage_map(42U, 4U).text() == "0,7,14,21,28,35,42", "default 42 layers 4 windows = v3 uniform");
        expect(strix::pair::default_stage_map(42U, 1U).text() == "0,21,42", "default one window = two-stage cut");
        expect(strix::pair::default_stage_map(12U, 9U).virtual_stages() == 1U, "12 layers: stages of >= 4 layers -> v = 1");
        expect(strix::pair::default_stage_map(16U, 9U).virtual_stages() == 2U, "16 layers -> v = 2");
        // max_windows (k-pf2run): interleave only up to the measured crossover; Qwen4 40 layers binds 4.
        expect(strix::pair::default_stage_map(40U, 4U, 3U, 4U, 2U, 4U).virtual_stages() == 3U, "40 layers 4 windows, max 4 -> v = 3");
        expect(strix::pair::default_stage_map(40U, 16U, 3U, 4U, 2U, 4U).virtual_stages() == 1U, "40 layers 16 windows, max 4 -> v = 1");
        expect(strix::pair::default_stage_map(40U, 16U).virtual_stages() == 3U, "no max_windows: unchanged default");
    }
    {   // the shared planner: rows per window and v from the prompt length, the layer cost and the link cost
        using strix::pair::LayerPipeCost;
        const std::uint32_t chunks[] = {1024U, 2048U, 4096U};
        const std::uint32_t vs[] = {1U, 2U, 3U, 4U, 5U};
        const auto any = [](std::uint32_t) { return true; };
        const LayerPipeCost cost{270.0, 1.37, 2.3e-6, 30.0, 26.0 / 2048.0};
        const auto one = strix::pair::plan_stages(1024U, 42U, cost, chunks, any, vs);
        expect(one.choice.chunk == 0U && one.map.text() == "0,21,42", "plan: prompt of one window -> no window, two-stage cut");
        const auto p8 = strix::pair::plan_stages(8192U, 42U, cost, chunks, any, vs);
        expect(p8.choice.chunk != 0U && p8.map.virtual_stages() == p8.choice.virtual_stages && p8.map.virtual_stages() > 1U &&
                   p8.map.layers() == 42U,
               "plan 8K: windows, interleaved map with the chosen v");
        for (std::uint32_t s = 0; s < p8.map.stages(); ++s)
            expect(p8.map.cuts[s + 1U].layer - p8.map.cuts[s].layer >= 4U, "plan: every stage keeps >= 4 layers");
        const double w_plan = strix::pair::interleaved_wall_ms(8192U, p8.choice.chunk, p8.choice.virtual_stages, cost.at(8192U));
        for (const auto c : chunks)
            for (const auto v : vs)
                if (c < 8192U && 2U * v * 4U <= 42U)
                    expect(w_plan <= strix::pair::interleaved_wall_ms(8192U, c, v, cost.at(8192U)), "plan 8K: no candidate is faster");
        // The 1-vs-N comparison (G19): undeclared one-node cost -> pipeline, reported unproven; a one-node wall the
        // pipeline does not beat by min_gain -> the no-window shape, mode single; a declared slower one node -> proven.
        expect(p8.choice.mode == strix::pair::Mode::pipeline && p8.choice.reason.find("unproven") != std::string::npos,
               "plan: no one-node cost -> pipeline, unproven");
        LayerPipeCost vs_one = cost;
        vs_one.single_ms_per_row = 1.7;  // one node slower per row than the pair's two stages together
        const auto proven = strix::pair::plan_stages(8192U, 42U, vs_one, chunks, any, vs);
        expect(proven.choice.mode == strix::pair::Mode::pipeline && proven.choice.chunk == p8.choice.chunk &&
                   proven.choice.virtual_stages == p8.choice.virtual_stages && proven.choice.reason.find("unproven") == std::string::npos &&
                   proven.choice.alt_ms > proven.choice.pipeline_ms,
               "plan: a slower one node keeps the same pipeline, proven");
        vs_one.single_ms_per_row = 0.3;  // one node far faster than the pair: no pipeline
        const auto single = strix::pair::plan_stages(8192U, 42U, vs_one, chunks, any, vs);
        expect(single.choice.mode == strix::pair::Mode::single && single.choice.chunk == 0U && single.map.text() == "0,21,42" &&
                   single.choice.reason.find("min_gain") != std::string::npos,
               "plan: a faster one node -> no windows, mode single, reason min_gain");
        strix::pair::LayoutDecl split;
        split.weights = strix::pair::Residency::tensor_split;
        split.node_free_bytes = 1e9;
        split.whole_stage_extra_bytes = 8e9;
        split.reason = "test";
        vs_one.single_ms_per_row = 1.7;
        const auto tensor = strix::pair::plan_stages(8192U, 42U, vs_one, chunks, any, vs, {}, 4U, split);
        expect(tensor.choice.mode == strix::pair::Mode::tensor && tensor.choice.chunk == 0U,
               "plan: a tensor_split pack without room for whole stages stays on its tensor route");
        LayerPipeCost slow_link = cost;
        slow_link.hop_latency_ms = 5000.0;  // a hop dearer than a stage: interleaving loses, two stages remain
        expect(strix::pair::plan_stages(8192U, 42U, slow_link, chunks, any, vs).choice.virtual_stages == 1U, "plan: slow link -> v = 1");
        expect(strix::pair::plan_stages(8192U, 12U, cost, chunks, any, vs).choice.virtual_stages == 1U, "plan: 12 layers -> v = 1");
        expect(strix::pair::plan_stages(8192U, 42U, cost, chunks, [](std::uint32_t c) { return c == 2048U; }, vs).choice.chunk == 2048U,
               "plan: the engine's width rule binds");
        bool threw = false;
        const double short_costs[] = {1.0, 2.0};
        try { (void)strix::pair::plan_stages(8192U, 42U, cost, chunks, any, vs, short_costs); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "plan: one cost per layer");
        // The planned map runs bitwise like any map (12-layer model, width 8: v = 2 needs 16 layers at min 4 -> min 2).
        const std::uint32_t small_chunks[] = {8U, 16U};
        const LayerPipeCost small{1.0, 1.0, 0.0, 0.0, 0.0};
        const auto ps = strix::pair::plan_stages(64U, L, small, small_chunks, any, vs, {}, 2U);
        const auto prompt = make_prompt(64U, 77U);
        const auto ref = reference(m, prompt, ps.choice.chunk, gen);
        const auto got = run_pair(m, prompt, ps.choice.chunk, gen, ps.map);
        expect(ps.choice.chunk != 0U && ps.map.virtual_stages() > 1U && got[1].logits.size() == ref.logits.size() &&
                   std::memcmp(got[1].logits.data(), ref.logits.data(), ref.logits.size() * sizeof(float)) == 0 &&
                   got[0].ids == ref.ids && got[1].ids == ref.ids,
               "plan: the planned width and map give the single-rank bits (" + ps.map.text() + ")");
    }
    {   // refusals: half cut, missing range hook
        StageMap half;
        half.cuts = {StageCut(0U), StageCut(5U, true), StageCut(12U)};
        bool threw = false;
        try { layers::check_stage_map(half, 0U, true); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "half cut refused");
        threw = false;
        try { layers::check_stage_map(StageMap::parse("0,6,12", L), 0U, false); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "missing range hook refused");

        // StageMap decode refuses visit_token and allow_early_stop.
        const auto map2 = StageMap::parse("0,6,12", L);
        layers::Link dummy_link;
        layers::DecodeOps base_ops;
        base_ops.range = [](std::uint32_t, std::uint32_t, std::uint32_t, bool) {};
        {
            auto ops = base_ops;
            ops.visit_token = [](std::uint32_t&) { return true; };
            threw = false;
            try { (void)layers::decode(map2, 0U, 0U, 1U, nullptr, &dummy_link, ops); } catch (const std::invalid_argument&) { threw = true; }
            expect(threw, "StageMap decode refuses visit_token");
        }
        {
            auto ops = base_ops;
            ops.allow_early_stop = true;
            threw = false;
            try { (void)layers::decode(map2, 0U, 0U, 1U, nullptr, &dummy_link, ops); } catch (const std::invalid_argument&) { threw = true; }
            expect(threw, "StageMap decode refuses allow_early_stop");
        }
    }
    {   // refusals of the step form: both hooks bound, a skipped seam, a save before the load, a seam on the wrong stage
        const auto map = StageMap::parse("0,4,8,12", L, 3U);
        const auto prompt = make_prompt(9U, 3U);
        const auto ws = layers::windows(prompt.size(), 4U);
        const auto refused = [&](const std::function<void(const StageStep&, const layers::StageSeamPort&)>& body, bool also_range) {
            layers::StageOps ops;
            ops.step = [&body](const StageStep& s, const layers::Window&, bool, const layers::StageSeamPort& port) { body(s, port); };
            if (also_range) ops.range = [](std::span<const std::uint32_t>, const layers::Window&, std::uint32_t, std::uint32_t, bool) {};
            try { (void)layers::prefill_local(map, ws, prompt, 1U, ops); } catch (const std::logic_error&) { return true; }
            return false;
        };
        const auto none = [](PipeFrame&) {};
        const auto sized = [](PipeFrame& f) { f.resize(4U); };
        const auto good = [&](const StageStep& s, const layers::StageSeamPort& port) {
            if (s.stage) port.load(none);
            if (s.stage + 1U < map.stages()) port.save(sized);
        };
        expect(!refused(good, false), "step form: a well-formed step runs");
        expect(refused(good, true), "step form: range and step both bound refused");
        expect(refused([&](const StageStep& s, const layers::StageSeamPort& port) { if (s.stage) port.load(none); }, false),
               "step form: a skipped save refused");
        expect(refused([&](const StageStep& s, const layers::StageSeamPort& port) {
                   if (s.stage + 1U < map.stages()) port.save(sized);
                   if (s.stage) port.load(none);
               }, false), "step form: a save before the load refused");
        expect(refused([&](const StageStep& s, const layers::StageSeamPort& port) { good(s, port); port.load(none); }, false),
               "step form: a second load (or one on stage 0) refused");
    }
    {   // Interleaved StageMap exact BF16 seam: prefill_local + stage_validator + StageMap decode
        const auto map = StageMap::parse("0,3,6,9,12", L);
        const auto prompt = make_prompt(15U, 19U);
        const auto ws = layers::windows(prompt.size(), 4U);
        auto round_bf16 = [](float x) {
            std::uint32_t b = 0;
            std::memcpy(&b, &x, 4);
            b &= 0xFFFF0000U;
            std::memcpy(&x, &b, 4);
            return x;
        };
        auto run_local = [&](layers::SeamFormat fmt) {
            std::vector<bool> all(m.layers, true);
            Toy t(m, all, 4U);
            layers::StageOps ops;
            ops.seam_format = fmt;
            ops.row_bytes = layers::seam_wire_bytes(H * sizeof(float), fmt);
            ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
                t.range(a, b, tok.data(), w.rows, head);
                if (b < m.layers)
                    for (std::size_t i = 0; i < std::size_t{w.rows} * H; ++i) t.x[i] = round_bf16(t.x[i]);
            };
            ops.seam = layers::host_seam_io(
                [&](std::size_t) { return std::as_writable_bytes(std::span<float>(t.x)); }, fmt);
            (void)layers::prefill_local(map, ws, prompt, 99U, ops);
            return t.logits;
        };
        const auto lg_fp32 = run_local(layers::SeamFormat::fp32);
        const auto lg_bf16 = run_local(layers::SeamFormat::bf16_exact);
        expect(lg_bf16.size() == lg_fp32.size() &&
                   std::memcmp(lg_bf16.data(), lg_fp32.data(), lg_fp32.size() * sizeof(float)) == 0,
               "stage map bf16_exact prefill_local logits bitwise == fp32");
        const auto v_bf16 = layers::stage_validator(99U, map, 4U, H * sizeof(std::uint16_t), layers::SeamFormat::bf16_exact);
        PipeHeader h{};
        h[layers::w_magic] = layers::seam_magic;
        h[1] = 0U; h[43] = 0U; h[layers::w_cut] = map.cuts[1].wire(); h[layers::w_identity] = 99U;
        h[layers::w_rows] = 4U; h[layers::w_bytes] = 4U * H * sizeof(std::uint16_t);
        h[layers::w_format] = static_cast<std::uint64_t>(layers::SeamFormat::fp32);
        bool refused = false;
        try { (void)v_bf16(h, 0U); } catch (const std::runtime_error&) { refused = true; }
        expect(refused, "stage_validator refuses mismatched seam format word");
        h[layers::w_format] = static_cast<std::uint64_t>(layers::SeamFormat::bf16_exact);
        expect(v_bf16(h, 0U) == 4U * H * sizeof(std::uint16_t), "stage_validator accepts matching bf16_exact format word");
    }
    if (failures == 0) std::printf("PASS pair layer stages (4 maps x 5 prompt/width cases, separate and muxed links, range and inline-seam step forms, one-node local frames + identity + refusals)\n");
    return failures == 0 ? 0 : 1;
}
