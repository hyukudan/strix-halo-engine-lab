// Two-node Gemma 4 route (see pair.hpp). Transport, pipe, staging, session words and CLI are the shared pair modules
// (strix/pair/*.hpp, xport/hip_pipe_staging.hpp); this file only binds them to the coordinator.
#include "pair.hpp"
#include "gemma4/prefill/pair.hpp"
#include "gemma4/prefill/prefill.hpp"
#include "strix/dist/pipeline_timeline.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link.hpp"
#include "strix/pair/regime.hpp"
#include "strix/pair/wire_mode.hpp"
#include "xport/hip_pipe_staging.hpp"
#include "xport/pair_device_link.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string_view>

namespace strix::gemma4::engine {
static_assert(prefill::chunk_rows == pair_max_chunk_rows, "deployment staging bound follows the prefill chunk");
namespace {
using Json = strix::serve::Json;
using Clock = std::chrono::steady_clock;
constexpr std::string_view prefix = "STRIX_G4_PAIR";
constexpr std::uint16_t tcp_port = 29873;
// Session header: {magic, version, prompt rows (0 closes), cut, chunk rows, model identity, flags}, then the prompt
// ids. flags bit 0: rank 1 reads the tap rows (a drafter is attached), so the seam carries them (prefill/pair.hpp).
constexpr std::uint64_t session_magic = 0x4734504149525331ULL; // "G4PAIRS1"
struct Header { std::uint64_t magic = session_magic, version = 2, rows = 0, cut = 0, chunk = 0, model = 0, flags = 0; };
const std::vector<const char*> timeline_columns{"chunk", "d2h-wait", "crc", "wire", "ack-wait", "header-wait", "h2d-wait"};
double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
void add_breakdown(Json& pair_json) {
    const auto& ps = prefill::pair_stage;
    if (!strix::env_flag_default_off("STRIX_G4_PAIR_BREAKDOWN")) return;
    pair_json.set("linear_ms", ps.linear_ms); pair_json.set("attention_ms", ps.attention_ms); pair_json.set("other_ms", ps.other_ms);
}
// Layers a non-final prompt chunk runs (LAST_KV): up to the last layer that owns its K/V.
std::uint32_t live_layers(const ModelConfig& c) {
    std::uint32_t live = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) if (c.layer[l].producer == l) live = l + 1;
    return live;
}
// What both ranks hold for one process: backend, cut, chunk, model words, the link and the seam staging capacity.
struct Session {
    Backend& backend;
    unsigned rank, cut;
    std::size_t chunk, capacity;
    std::uint64_t model;
    pair::DeviceLink link;
    Clock::time_point linked;
    bool delivery_verified = false;  // agreed once per session with the transfer mode: both links verify delivery
    Session(const Runtime& runtime, unsigned r)
        : backend(*runtime.backend), rank(r), cut(pair_cut(runtime.backend->config().layers, live_layers(runtime.backend->config()))),
          chunk(runtime.backend->prefill_chunk_rows()),
          capacity(prefill::pair_seam_bytes(runtime.backend->config(), cut, unsigned(chunk))),
          model(pair::layers::fnv(14695981039346656037ULL, runtime.backend->identity().dump())),
          link(r, 0x50503447ULL /* "G4PP" */, pair::open_device_link(r, prefix, tcp_port), "g4-pair"),
          linked(Clock::now()) {
        if (!chunk) throw std::invalid_argument("pair route needs the device many-row prefill");
        delivery_verified = link.agree_link().crc_elided;
    }
    // Both ranks must run the same model, tables, profile and cut: their words go in every seam header.
    [[nodiscard]] std::uint64_t identity(std::size_t rows) const {
        return pair::layers::fnv(model, std::to_string(cut) + ":" + std::to_string(rows));
    }
    [[nodiscard]] Header header(std::size_t rows, bool taps = false) const {
        return {session_magic, 2, rows, cut, chunk, model, taps ? 1U : 0U};
    }
};
// The seam pipe of one prompt (the shared pair::Pipe with the Gemma seam validator and HIP staging).
std::unique_ptr<pair::Pipe> make_pipe(Session& s, std::size_t count, std::uint64_t identity, dist::PipelineTimeline& timeline,
                                      std::uint64_t prompt_rows, bool taps) {
    pair::PipeOptions o;
    o.profile_label = "g4-pair-profile";
    o.delivery_verified = s.delivery_verified;  // no second host CRC only when both links verify delivery
    o.profile = strix::env_flag_default_off("STRIX_G4_PAIR_PROFILE");
    const auto& config = s.backend.config();
    const auto chunk = s.chunk; const auto cut = s.cut;
    const bool seam_taps = taps; // tap rows travel only when rank 1's requests read them (a drafter is attached)
    o.validate = [&config, identity, count, cut, chunk, prompt_rows, seam_taps](const pair::PipeHeader& h, std::uint64_t sequence) {
        using W = prefill::PairWord;
        if (h[W::magic] != prefill::pair_seam_magic || h[1] != sequence || h[42] != 3U || h[41] != count ||
            h[W::cut] != cut || h[W::identity] != identity || h[W::rows] == 0U || h[W::rows] > chunk ||
            h[W::bytes] != prefill::pair_seam_bytes(config, cut, unsigned(h[W::rows]), h[W::start], prompt_rows, seam_taps))
            throw std::runtime_error("gemma4 pair seam header mismatch (model, profile, cut, prompt or chunk)");
        return std::size_t(h[W::bytes]);
    };
    // STRIX_PAIR_TIMING=1: per-chunk compute + seam phases on the shared timeline (same columns as Qwen).
    if (timeline.enabled()) { o.timeline = &timeline; o.timing = {1, 2, 3, 4, 5, 6}; }
    auto& link = s.link;
    const auto capacity = s.capacity;
    return std::make_unique<pair::Pipe>(s.rank, count,
        [&link](std::span<const std::byte> data) { link.send(data); },
        [&link](std::span<std::byte> data) { link.receive(data); },
        [&link] { link.abort("gemma4 pair prefill stopped"); }, std::move(o),
        [&link, capacity] {
            auto staging = pair::make_hip_pipe_staging(capacity, [] { return static_cast<hipStream_t>(prefill::pair_stage.queue); });
            link.bind_staging(*staging);
            return staging; },
        [](std::span<const std::byte> data) { return dist::crc32c(data); },
        [&link](bool sending, pair::PipeStaging& staging, std::size_t offset, std::size_t bytes) {
            return link.piece(sending, staging, offset, bytes); });
}
void arm_stage(const Session& s, pair::Pipe& pipe, std::uint64_t identity, std::uint64_t prompt_rows, bool taps) {
    prefill::pair_stage = {}; prefill::pair_stage.pipe = &pipe; prefill::pair_stage.rank = s.rank;
    prefill::pair_stage.cut = s.cut; prefill::pair_stage.identity = identity;
    prefill::pair_stage.prompt_rows = prompt_rows; prefill::pair_stage.taps = taps;
}
Json pair_json_of(const Session& s, const char* mode, std::size_t count) {
    auto j = Json::object();
    j.set("rank", std::uint64_t(s.rank)); j.set("cut", std::uint64_t(s.cut)); j.set("mode", std::string(mode));
    j.set("chunks", std::uint64_t(count)); j.set("seam_bytes_per_chunk", std::uint64_t(s.capacity));
    return j;
}
// Per-regime selection (shared): a prompt of one chunk has nothing to overlap, so it runs on rank 1 alone.
bool pipelined(std::size_t rows, std::size_t count) {
    return pair::choose({rows, count, 0, 0, true}, {}) == pair::Mode::pipeline;
}
} // namespace

bool pair_enabled() { return pair_route_selected(); }
std::size_t pair_chunk_count(std::size_t prompt, std::size_t chunk) {
    std::size_t count = 0, processed = 0;
    while (const auto n = prompt_chunk_rows(prompt, processed, processed, chunk)) { processed += n; ++count; }
    return count;
}

struct PairDecoder::Impl {
    Session session;
    std::optional<dist::PipelineTimeline> timeline;
    std::unique_ptr<pair::Pipe> pipe;
    std::size_t count = 0, seen = 0, prompts = 0;
    Clock::time_point started;
    Json last = Json::object();
    bool taps; // a drafter is attached: its requests may read the tap rows
    explicit Impl(const Runtime& runtime) : session(runtime, 1U), taps(bool(runtime.drafts)) {}
    bool begin(std::span<const std::uint32_t> prompt) {
        if (pipe) {  // the previous prompt stopped before its last chunk: rank 0 is still sending its seam
            session.link.abort("gemma4 pair prompt abandoned mid-prefill");
            throw std::runtime_error("gemma4 pair: a prompt stopped mid-prefill; the pair session is closed");
        }
        const auto chunks = pair_chunk_count(prompt.size(), session.chunk);
        if (!pipelined(prompt.size(), chunks)) { last = pair_json_of(session, "single", chunks); return false; }
        pair::layers::send_value(session.link, session.header(prompt.size(), taps));
        session.link.send(std::as_bytes(prompt));
        const auto identity = session.identity(prompt.size());
        timeline.reset();
        timeline.emplace("g4-prefill", 1U, timeline_columns);
        pipe = make_pipe(session, chunks, identity, *timeline, prompt.size(), taps);
        arm_stage(session, *pipe, identity, prompt.size(), taps);
        count = chunks; seen = 0; ++prompts; started = Clock::now();
        last = pair_json_of(session, "pipeline", chunks);
        return true;
    }
    void chunk() {
        if (!pipe || ++seen < count) return;
        pipe->finish(count);
        last.set("seam_wait_ms", prefill::pair_stage.wait_ms);
        { auto chunks = Json::array(); for (const auto v : prefill::pair_stage.chunk_ms) chunks.push(v); last.set("chunk_ms", chunks); }
        add_breakdown(last);
        last.set("prompt_ms", ms(Clock::now() - started));
        last.set("link_to_done_ms", ms(Clock::now() - session.linked));
        timeline->report(ms(Clock::now() - started));
        prefill::pair_stage = {};
        pipe.reset();
        std::cerr << "g4-pair: prompt " << prompts << ' ' << last.dump() << '\n';
    }
};
PairDecoder::PairDecoder(const Options& options, const Runtime& runtime) {
    if (options.streams != 1) throw std::invalid_argument("pair route decodes one stream (--streams 1 / one slot)");
    if (prompt_prefill_hook.begin) throw std::logic_error("one pair decoder per process");
    impl_ = std::make_unique<Impl>(runtime);
    auto* impl = impl_.get();
    prompt_prefill_hook.begin = [impl](std::span<const std::uint32_t> p) { return impl->begin(p); };
    prompt_prefill_hook.chunk = [impl] { impl->chunk(); };
    prompt_prefill_hook.engaged = [impl] { return bool(impl->pipe); };
}
PairDecoder::~PairDecoder() {
    prompt_prefill_hook = {};
    prefill::pair_stage = {};
    try {
        if (impl_->pipe) impl_->session.link.abort("gemma4 pair decoder closed mid-prefill");
        else { pair::layers::send_value(impl_->session.link, impl_->session.header(0)); impl_->session.link.finish(); }
    } catch (const std::exception& e) { std::cerr << "g4-pair: close: " << e.what() << '\n'; }
}
Json PairDecoder::last() const { return impl_->last; }

int run_pair_stage(const Options& options, const Runtime& runtime, std::span<const std::uint32_t> expect,
                   const std::function<void(Json)>& emit) {
    Session s(runtime, 0U);
    for (;;) {
        Header h;
        pair::layers::receive_value(s.link, h);
        const auto mine = s.header(h.rows, h.flags != 0U);
        if (h.magic != mine.magic || h.version != mine.version || h.cut != mine.cut || h.chunk != mine.chunk || h.model != mine.model ||
            h.flags > 1U)
            throw std::runtime_error("gemma4 pair session header mismatch (model, profile, cut or chunk)");
        if (!h.rows) break;
        if (h.rows > (1ULL << 24)) throw std::runtime_error("gemma4 pair session prompt length out of range");
        std::vector<std::uint32_t> prompt(h.rows);
        s.link.receive(std::as_writable_bytes(std::span(prompt)));
        if (!expect.empty() && !std::equal(prompt.begin(), prompt.end(), expect.begin(), expect.end()))
            throw std::runtime_error("gemma4 pair: rank 1 announced another prompt than this rank's --ids/--prompt");
        const auto count = pair_chunk_count(prompt.size(), s.chunk);
        if (!pipelined(prompt.size(), count)) throw std::runtime_error("gemma4 pair: announced prompt has nothing to pipeline");
        const auto identity = s.identity(prompt.size());
        dist::PipelineTimeline timeline("g4-prefill", 0U, timeline_columns);
        const bool taps = h.flags != 0U;
        auto pipe = make_pipe(s, count, identity, timeline, prompt.size(), taps);
        arm_stage(s, *pipe, identity, prompt.size(), taps);
        auto pair_json = pair_json_of(s, "pipeline", count);
        // Stage A: the coordinator's chunk schedule for this prompt, layers [0, cut) only. No decode.
        auto state = s.backend.create_stream(std::uint32_t(prompt.size() + options.request.max_tokens));
        const std::span<const std::uint32_t> ids(prompt);
        std::size_t processed = 0;
        auto chunks = Json::array();
        const auto start = Clock::now();
        std::uint64_t step = 0;
        while (const auto n = prompt_chunk_rows(prompt.size(), processed, state->frontier(), s.chunk)) {
            const auto begin = Clock::now();
            auto tx = state->begin();
            (void)s.backend.prefill_rows(*tx, ids.subspan(processed, n), HiddenDemand::none, false);
            tx->commit(n);
            processed += n;
            const auto end = Clock::now();
            chunks.push(ms(end - begin));
            if (timeline.enabled()) { timeline.add(step, 0, begin, end); timeline.mark(step, begin, end); }
            ++step;
        }
        pipe->finish(count);
        pair_json.set("stage_ms", ms(Clock::now() - start)); pair_json.set("chunk_ms", chunks);
        pair_json.set("seal_wait_ms", prefill::pair_stage.seal_ms);
        add_breakdown(pair_json);
        pair_json.set("link_to_done_ms", ms(Clock::now() - s.linked));
        timeline.report(ms(Clock::now() - start));
        prefill::pair_stage = {};
        pipe.reset();
        auto receipt = Json::object(); receipt.set("pair", pair_json); receipt.set("prompt_tokens", std::uint64_t(prompt.size()));
        emit(receipt);
    }
    s.link.finish();
    return 0;
}

int run_pair(const Options& options, const Runtime& runtime, std::span<const std::uint32_t> prompt,
             const std::function<void(std::span<const std::uint32_t>, strix::serve::Json)>& emit) {
    const auto chunk = runtime.backend->prefill_chunk_rows();
    if (!chunk || options.streams != 1) throw std::invalid_argument("pair route needs the device many-row prefill and --streams 1");
    const auto rank = pair::env_rank(prefix);
    const auto count = pair_chunk_count(prompt.size(), chunk);
    if (!pipelined(prompt.size(), count)) {
        // Nothing to overlap: rank 1 runs the request alone, rank 0 has no work (no link is opened).
        auto pair_json = Json::object();
        pair_json.set("rank", std::uint64_t(rank)); pair_json.set("mode", std::string("single")); pair_json.set("chunks", std::uint64_t(count));
        if (rank == 0U) { auto receipt = Json::object(); receipt.set("pair", pair_json); emit({}, receipt); return 0; }
        Coordinator coordinator(*runtime.backend, runtime.drafts);
        auto request = options.request; request.prompt.assign(prompt.begin(), prompt.end());
        const auto slot = coordinator.submit(std::move(request));
        coordinator.run();
        auto receipt = coordinator.receipt(slot); receipt.set("stream", std::uint64_t(slot)); receipt.set("pair", pair_json);
        emit(coordinator.result(slot).ids, receipt);
        return coordinator.result(slot).status == Status::failed ? 1 : 0;
    }
    if (rank == 0U) return run_pair_stage(options, runtime, prompt, [&](Json receipt) { emit({}, std::move(receipt)); });
    auto receipt = Json::object(), pair_json = Json::object();
    std::vector<std::uint32_t> ids;
    bool failed = false;
    {
        PairDecoder decoder(options, runtime);
        Coordinator coordinator(*runtime.backend, runtime.drafts);
        auto request = options.request; request.prompt.assign(prompt.begin(), prompt.end());
        const auto slot = coordinator.submit(std::move(request));
        coordinator.run();
        const auto& result = coordinator.result(slot);
        receipt = coordinator.receipt(slot); receipt.set("stream", std::uint64_t(slot));
        ids = result.ids; failed = result.status == Status::failed;
        pair_json = decoder.last();
    }
    receipt.set("pair", pair_json);
    emit(ids, receipt);
    return failed ? 1 : 0;
}
} // namespace strix::gemma4::engine
