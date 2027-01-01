// strix-glm5-serve: GLM-5.3-Flash TP2 HTTP server with continuous batched decode (both ranks run this binary).
//
//   strix-glm5-serve MODEL_DIR --world 2 --rank 0 --transport usb4-auto [--host H --port P] [options]   lead + HTTP
//   strix-glm5-serve MODEL_DIR --world 2 --rank 1 --transport usb4-auto [options]                        follower
//   strix-glm5-serve MODEL_DIR --world 1 [options]                                                       one node
//
// Rank 0 serves OpenAI chat/completions + completions (SSE), /health, /metrics through ApiService and runs the lead
// loop (glm/serve/glm_serve_lead.hpp): admission between steps into the lowest free slot, ONE Engine::step for every
// decoding request per iteration. Rank 1 replays rank 0's control blocks (hello, prefill, step, heartbeat, shutdown;
// glm/serve/glm_serve_control.hpp) over the Communicator's host path (control tag) and echoes its tokens, so a
// cross-rank disagreement aborts both ranks.
// Options (both ranks must pass the same engine options; hello refuses a mismatch):
//   --slots S (default 8) --capacity C (positions per slot, default 8192)
//   --serial or STRIX_GLM_SERVE_BATCH=0: serial admission (one request at a time; the OFF switch of batching)
//   --vision MMPROJ.gguf (rank 0; off by default): image parts of chat requests through the model's projector file.
//     The tower runs on the device (shared HIP vision::Encoder, class FAST) under --profile fast | turbo and on the
//     shared FP32 host reference under the exact profile, --baseline or STRIX_VISION_CPU=1; the startup line and
//     --print-effective-config state the placement and the arithmetic identity of the rows.
//   (clip.projector_type = glm5v). The tower runs on the host CPU; the rows reach rank 1 in an embed frame. Needs a
//   chunked prefill (with MTP: --prefill gemv). Image prompts skip the prefix cache and the RTX route.
//   --short-first on|off or STRIX_GLM_SERVE_SHORT_FIRST=0|1 (default on; flag > env): shortest waiting prompt admitted first
//   (shared 8-overtake starvation bound); off = FIFO. Reorders admission only, never changes tokens.
//   --prefill-chunk N (decode-first prefill interleave: while requests decode, one N-token chunk of a new prompt per
//   decode step, default 512; with nothing decoding the whole prompt in one call; 0 = always whole, the OFF switch) --prefill-chunk-mtp 0|1 (chunk MTP-bootstrap prompts too, default 1)
//   --heartbeat-ms MS (idle heartbeat, default 1000)
//   --identity / --prefill / --max-rows / --decode-xch / --baseline / --print-effective-config as strix-glm5-rank
//   --profile exact|fast|quality|turbo [--allow-pending]: product profile, as strix-glm5-rank (shared resolver); none:
//   the model's FAST preset (rd::with_model_preset), --baseline keeps the old path
//   rank 0: --host ADDR (127.0.0.1) --port P (8080) --model-id ID --max-tokens N (default max_tokens) --api-key-file F
//   rank 0: --selftest N [--selftest-tokens M] [--selftest-long L (multi-chunk prompt tokens, default 2048; 0 = skip the
//           interleave levels)] [--selftest-skip-basic (only the long-prompt reference and the staggered arms)]: no HTTP; N built-in prompts at once, then each alone (C=1), then the
//           first C together (C = 2, 4, 8): EXACT/FAIL per level with aggregate and per-stream tok/s; exit 0 EXACT, 3 FAIL
//   --prefix-cache-gib G: per-rank host LRU GiB (default 4, 0 = off); both ranks must agree.
//     Exact trunk restore and emitted tokens; MTP rows retain the existing chunk scheduling rule.
//     MTP snapshots are keyed by prompt tokens and restore at the prompt frontier.
//   --selftest-prefix: with --selftest N and cache ON, compare two-turn streams against cleared-cache replays
//           (--selftest-prefix-long L: first turns of ~L tokens, with warm vs cold timing lines), tokens and both ranks'
//           state digests after each prefill (trunk bitwise; the MTP layer reported, not gated).
//   --mtp-cycles N (verify cycles per control round on the C1 MTP path, default 1), --mtp-k K / --mtp-adaptive 0|1 /
//   --mtp-spec 0|1 as strix-glm5-rank; STRIX_GLM_SERVE_MTP=0 disables the C1 MTP path (plain decode at every C).
//   Batched self-speculation (G2, with MTP on): every decoding slot's window (anchor + adaptive drafts) in ONE multi-slot
//   verify of <= 8 rows when more than one request decodes; STRIX_GLM_SERVE_G2=0 = batched plain steps (the OFF switch).
//   Needs an attention seam with multi-slot verify (Engine::verify_multi_supported; off otherwise, said at startup).
//   --cohort: shared multi-request cohort. STRIX_GLM_SERVE_G2_BATCH_CATCHUP=1 packs its MTP catch-up and proposals per
//   depth, and STRIX_SERVE_PREFILL_GROUP=auto enables compatible prompt groups. Both qualify separately for defaults.
// RTX prefill import (route off unless --rtx-prefill is set on rank 0):
//   every rank: --import-listen IPV4:PORT (this rank's receiver, the address the RTX producer connects to)
//               --import-key FILE (32 raw bytes, the producer's key) --import-model-sha HEX (the producer's model_sha256:
//               an operator attestation compared with the producer's hand-off header, NOT computed from the tensors this
//               rank loaded; every rank must pass the same one, the hello refuses a mismatch)
//               [--import-node r1|r1b: must equal --identity; r1b-all cannot import]
//   rank 0: --rtx-prefill HOST:PORT (producer, POST /v1/prefill) --import-peer IPV4:PORT (= rank 1's --import-listen)
//           --import-min-tokens N (default 4096) --import-timeout-s S (default 120)
//   rank 0: --import-gate P.u32[,P2.u32] [--import-gate-tokens N (64)]: no HTTP; per prompt file and decode mode (plain,
//           + MTP when on) arm A imports from the RTX, arm B prefills itself; prints route, tokens, TTFT split, tok/s,
//           I1 (A tokens == B tokens) and I0 (per-rank state digests per component after the prefill); exit 0 EQUAL, 3 DIFF
// C1 MTP: with one request in flight (none waiting) it decodes through the engine's exact single-slot self-speculation
// (verify / commit / adaptive K, the CLI --decode route); rank 1 replays mtp_enter / mtp_run / mtp_leave. Any second
// request ends the decoder at a cycle boundary (deferred rows flushed) and batched plain steps follow.
#include "device/hip_cost_identity.hpp"
#include "strix/vision/image_scope.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/glm/pair_state.hpp"
#include "strix/pair/state_decls.hpp"
#include "strix/device/hip_gate.hpp"
#include "glm/load/glm_rank_defaults.hpp"
#include "glm_prefill_turbo.hpp"
#include "glm/prefill/glm_pf_wmma.hpp"
#include "glm_auto_rows.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/decline.hpp"
#include "strix/env_flags.hpp"
#include "glm_rank_startup.hpp"
#include "glm_pair_hello.hpp"
#include "glm_rank_transport.hpp"
#include "strix/levers.hpp"

#include "strix/dist/communicator_hip.hpp"
#include "glm_route_levers.hpp"
#include "strix/glm/engine.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "strix/serve/cohort_pair_hello.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/prefill_admission.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/cohort_draft_context_hip.hpp"
#include "strix/serve/pair_sampled_windows_hip.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/glm_chat.hpp"
#include "strix/serve/prefill_interleave.hpp"
#include "strix/session/speculation_default.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/native_loop_service.hpp"
#include "strix/serve/request_fields.hpp"
#include "strix/serve/startup_phases.hpp"

#include "glm/engine/glm_mem.hpp"
#include "glm/prefill/glm_pf_path.hpp"
#include "glm_deploy_owners.hpp"
#include "glm/load/glm_rank_plan.hpp"
#include "glm/xfer/glm_xfer_exchange.hpp"
#include "glm/rtxpf/import/glm_import_socket.hpp"
#include "glm/serve/glm_cohort_decoder.hpp"
#include "glm/serve/glm_serve_control.hpp"
#include "glm/serve/glm_serve_import.hpp"
#include "glm/serve/serve_entry.hpp"
#include "glm/serve/glm_serve_lead.hpp"
#include "glm/serve/glm_serve_selftest.hpp"
#include "glm/prefill/glm_pf_aux.hpp"
#include "glm/serve/glm_serve_vision.hpp"
#if defined(STRIX_GLM_VISION_HIP)
#include "strix/vision/hip_tower.hpp"
#endif
#include "strix/dist/communicator.hpp"
#include "glm/spec/glm_spec_run.hpp"

#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <iostream>
#include <chrono>
#include <exception>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace ge = strix::glm::engine;
namespace gs = strix::glm::serve;
namespace sv = strix::serve;
namespace rd = strix::glm::rank_defaults;
namespace sp = strix::glm::spec;
namespace gi = strix::glm::import;
#include "glm_deploy.inc"

using strix::glm::serve_prefill_interleave;  // apps/glm_route_levers.hpp: one definition for the live run and the dry run

std::atomic<bool> g_stop{false};
std::atomic<int> g_signal{0};
void on_signal(int sig) {
    g_signal.store(sig);
    g_stop.store(true);
}

// The engine calls of the control protocol (ge::Row and WireRow share their layout; converted field by field), the
// same on both ranks. The MTP state (drafter seed, open decoder, merged control state) lives here: every decision of
// the decoder comes from values merged across the ranks, so both ranks make the same engine calls.
// One blocking HTTP/1.1 POST (Connection: close) to the RTX producer; returns the status code (0 = no answer) and the
// response body in `reply` (when given).
int http_post(const std::string& host_port, const std::string& path, const std::string& body, int timeout_s,
              std::string* reply = nullptr) {
    const auto colon = host_port.rfind(':');
    if (colon == std::string::npos) throw std::invalid_argument("--rtx-prefill wants host:port");
    const std::string host = host_port.substr(0, colon), port = host_port.substr(colon + 1);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) return 0;
    const int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return 0; }
    timeval tv{timeout_s, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    const bool connected = connect(fd, res->ai_addr, res->ai_addrlen) == 0;
    freeaddrinfo(res);
    if (!connected) { close(fd); return 0; }
    const std::string req = "POST " + path + " HTTP/1.1\r\nHost: " + host + "\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    for (std::size_t off = 0; off < req.size();) {
        const auto n = send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) { close(fd); return 0; }
        off += static_cast<std::size_t>(n);
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        const auto n = recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
        if (resp.size() > (1U << 20)) break;
    }
    close(fd);
    if (resp.rfind("HTTP/1.", 0) != 0 || resp.size() < 12) return 0;
    if (reply) {
        const auto b = resp.find("\r\n\r\n");
        *reply = b == std::string::npos ? std::string() : resp.substr(b + 4);
    }
    return std::atoi(resp.c_str() + 9);
}

// FNV-1a over 64-bit words (the tail bytes as one more word), seeded with the size.
std::uint64_t fnv64_words(const std::uint8_t* p, std::size_t n) {
    std::uint64_t h = 14695981039346656037ULL ^ n;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211ULL;
    }
    if (i < n) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + i, n - i);
        h = (h ^ w) * 1099511628211ULL;
    }
    return h;
}

struct EngineOps {
    ge::Engine& eng;
    sp::DecodePolicy policy;           // kmax / adaptive / capacity of the CLI route
    sp::BootstrapPolicy bootstrap = sp::BootstrapPolicy::Chunked;
    sp::ControlState control;
    std::optional<sp::Seed> seed;      // fresh only until the next engine call
    std::uint32_t seed_slot = 0;
    std::unique_ptr<sp::GreedyDecoder> dec;
    std::uint32_t dec_slot = 0;
    // batched self-speculation: per slot drafter state; its drafter rows live in Engine::mtp_hidden(slot) row hp_row
    std::vector<gs::SlotSpec> spec;
    std::vector<unsigned> hp_row;
    static_assert(sv::kPairLaneSpecSlots <= 64U);
    std::uint64_t prefix_restored = 0, prefix_bootstrap_pending = 0;
    // per slot: the prompt tokens (both ranks see the same chunks), the shared arbiter's lookup context
    std::vector<std::vector<std::uint32_t>> context{};
    std::size_t sampling_vocab = 0;
    // Image input (--vision on rank 0): the table of the prompt in prefill and the pair's embed frames. A prompt chunk
    // with virtual ids becomes vocabulary ids plus the engine's splice for the prefill call that follows; a text chunk
    // comes back as it is and touches none of this.
    gs::PromptEmbeds embeds{&strix::dist::crc32c};
    std::vector<std::uint32_t> real_tokens{};
    bool batch_mtp_catchup = false;
    std::map<std::uint64_t, std::shared_ptr<const strix::session::EmbedTable>> cohort_embeds{};
    std::vector<std::shared_ptr<const strix::session::EmbedTable>> cohort_slot_embeds{};
    void bind_cohort_slot(std::uint32_t slot, std::uint64_t request, std::span<const std::uint32_t>) {
        if (control.rank != 0U) return;
        const auto found = cohort_embeds.find(request);
        cohort_slot_embeds.at(slot) = found == cohort_embeds.end() ? nullptr : found->second;
    }
    std::uint32_t cohort_prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens,
                                 std::uint64_t position, bool last, bool mtp) {
        if (!gs::PromptEmbeds::holds_virtual_ids(tokens))
            return mtp ? prefill_mtp(slot, tokens, position, last) : prefill(slot, tokens, position);
        std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
        if (control.rank == 0U) bind_embeds(cohort_slot_embeds.at(slot));
        if (!cohort_channel) throw std::logic_error("GLM cohort media: no control channel");
        gs::embed_frame_round(*this, *cohort_channel, ids, control.rank == 0U, policy.capacity,
                              policy.capacity - position - ids.size());
        return mtp ? prefill_mtp(slot, ids, position, last) : prefill(slot, ids, position);
    }
    sv::HipDraftContextRows draft_context_rows{};
    void bind_embeds(std::shared_ptr<const strix::session::EmbedTable> table) { embeds.bind(std::move(table)); }
    std::vector<std::byte> embed_frame(std::span<const std::uint32_t> ids) { return embeds.frame(ids); }
    void embed_frame_received(std::span<const std::byte> frame, std::vector<std::uint32_t>& ids) { embeds.received(frame, ids); }
    static constexpr std::uint32_t embed_row_width() noexcept { return gs::PromptEmbeds::row_width(); }
    std::span<const std::uint32_t> provide(std::span<const std::uint32_t> tokens, bool mtp) {
        if (!gs::PromptEmbeds::holds_virtual_ids(tokens)) return tokens;
        // The reference MTP bootstrap runs decode steps, where no row can be provided (startup refuses --vision with it).
        if (mtp && bootstrap != sp::BootstrapPolicy::Chunked) throw std::logic_error("image prompt: MTP needs the chunked bootstrap");
        auto run = embeds.resolve(tokens);
        real_tokens = std::move(run.tokens);
        eng.set_embed_rows(std::move(run.splice));
        return real_tokens;
    }
    void remember(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        if (!policy.spec_arbiter) return;
        auto& c = context.at(slot);
        if (pos0 == 0) c.clear();
        else if (c.size() > pos0) c.resize(static_cast<std::size_t>(pos0));
        c.insert(c.end(), tokens.begin(), tokens.end());
    }

    void plain_call() {
        if (dec) throw std::logic_error("engine call while an MTP decoder is open");
        seed.reset();
    }
    void reset(std::uint32_t slot) {
        plain_call();
        prefix_restored &= ~(std::uint64_t{1} << slot);
        prefix_bootstrap_pending &= ~(std::uint64_t{1} << slot);
        eng.reset(slot);
        spec.at(slot) = {};
        if (policy.spec_arbiter) context.at(slot).clear();  // the lookup index never carries another request's tokens
    }
    static std::uint64_t prefix_state_bound(std::uint64_t p) { return gs::prefix_snapshot_bound(p); }
    // Store rule of this rank: MemAvailable covers the snapshot bound and leaves the load admission's RAM margin.
    std::uint64_t ram_margin = ge::mem::Margins::from_env().ram;
    std::uint64_t prefix_pressure_bytes() const {
        return gs::prefix_pressure_shortfall(gs::prefix_memory_bytes(), ram_margin);
    }
    bool prefix_store_allowed(std::uint64_t bound) const {
        return gs::prefix_store_fits(gs::prefix_memory_bytes(), bound, ram_margin);
    }
    std::vector<std::uint8_t> state_bytes_upto(std::uint32_t slot, std::uint64_t p) {
        return eng.state_bytes_upto(slot, p);
    }
    void restore_state(std::uint32_t slot, const std::vector<std::uint8_t>& bytes, std::uint64_t p,
                       std::span<const std::uint32_t> restored_tokens = {}) {
        // reset() above has cleared SlotSpec and the old seed. pos0 > 0 does not reset bootstrap control.
        control.calibration = sp::Calibration{};
        control.cycle = control.step = 0;
        hp_row.at(slot) = 0;
        // Rebuild/preserve the cached prompt prefix tokens on both ranks so prompt lookup stays alive after prefix hits.
        if (policy.spec_arbiter) {
            auto& ctx = context.at(slot);
            ctx = strix::vision::key_vocabulary_rows(restored_tokens);
        }
        prefix_restored |= std::uint64_t{1} << slot;
        prefix_bootstrap_pending |= std::uint64_t{1} << slot;
        eng.restore_state(slot, bytes, p);
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        plain_call();
        spec.at(slot) = {};
        tokens = provide(tokens, false);
        remember(slot, tokens, pos0);
        return eng.prefill(slot, tokens, pos0);
    }
    void with_decode_overlap(sv::DecodeOverlap& overlap, const std::function<void()>& forward) {
        eng.with_decode_overlap(overlap, forward);
    }
    std::vector<std::uint32_t> step(std::span<const gs::WireRow> rows) {
        plain_call();
        std::vector<ge::Row> r(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            r[i] = ge::Row{rows[i].slot, rows[i].token, rows[i].pos};
            spec.at(rows[i].slot) = {};  // its drafter seed no longer follows the slot's frontier
        }
        return eng.step(r);
    }
    void sample_outputs(gs::Channel& ch, std::uint32_t mask, std::span<const sv::PairSamplingRow> choices,
                        std::span<std::uint32_t> out) {
        const std::size_t width = eng.vocab_slice();
        std::vector<float> local(width);
        std::uint64_t chunk = 0;
        sv::sample_pair_rows(mask, ch.rank() == 0, ch.paired() ? width : 0, sampling_vocab, choices, out,
            [&](std::size_t row) {
                const auto status = hipMemcpy(local.data(), eng.last_logits() + row * width,
                                              local.size() * sizeof(float), hipMemcpyDeviceToHost);
                if (status != hipSuccess) throw std::runtime_error(std::string("sampling logits: ") + hipGetErrorString(status));
                return std::span<const float>(local);
            },
            [&](std::span<const float> send, std::span<float> receive) {
                ch.exchange_sampling_logits(send, receive, chunk++);
            });
    }
    gs::Channel* cohort_channel = nullptr;
    sv::HipPairSampleScores cohort_scores{};
    [[nodiscard]] std::uint32_t cohort_vocabulary() const {
        return static_cast<std::uint32_t>(std::min<std::size_t>(sampling_vocab, cohort_scores.pitch()));
    }
    [[nodiscard]] bool cohort_device_sampling() const { return cohort_scores.samples_on_device(); }
    void begin_cohort_scores(std::size_t verify_rows, std::size_t score_rows) {
        cohort_scores.begin(verify_rows, score_rows);
    }
    void save_cohort_pass(std::uint32_t offset, std::uint32_t rows, std::span<const sv::ScoreRowCopy> copies) {
        cohort_scores.retain(eng.execution_stream(), eng.last_hidden(), eng.last_logits(), offset, rows, copies);
    }
    void finish_cohort_scores() { cohort_scores.finish(eng.execution_stream()); }
    [[nodiscard]] std::span<const float> cohort_score_row(std::uint32_t row) {
        return cohort_scores.row(row, cohort_vocabulary(), eng.execution_stream());
    }
    void sample_cohort_windows(std::span<sv::CohortSampleWindow> windows) {
        cohort_scores.sample(windows, cohort_vocabulary(), eng.execution_stream());
    }

    std::uint32_t sample_cohort_first(std::uint32_t slot, std::uint32_t greedy, strix::TokenSampler& sampler,
                                      std::uint64_t position) {
        auto& ch = *cohort_channel;
        const bool lead = ch.rank() == 0U;
        std::uint64_t chunk = 0;
        const auto result = sv::decide_pair_window(lead, ch.paired() ? eng.vocab_slice() : 0U, cohort_vocabulary(),
            lead ? &sampler : nullptr, position, {}, 1U,
            [&](std::uint32_t row) { return sample_row(row); },
            [&](std::span<const float> send, std::span<float> receive) { ch.exchange_sampling_logits(send, receive, chunk++); },
            [&](std::span<const std::uint32_t> send, std::span<std::uint32_t> receive) {
                ch.exchange_sampling_words(send, receive, chunk++);
            });
        const auto token = result.tokens.at(0);
        if (token != greedy) {
            // The prompt bootstrap put the greedy continuation in the last
            // MTP input. Replace that pair before proposing from this slot.
            auto c = control.next(2);
            const auto draft = eng.mtp(slot, eng.last_hidden(), {&token, 1U}, position - 1U, c);
            control.consume(c);
            const sp::Seed corrected{token, draft.id.at(0), draft.confidence, eng.mtp_hidden(), draft.flagged, position};
            seed_slot_spec(slot, corrected);
        }
        return token;
    }

    [[nodiscard]] const gs::SlotSpec& spec_state(std::uint32_t slot) const { return spec.at(slot); }
    void seed_slot_spec(std::uint32_t slot, const sp::Seed& s) {
        gs::SlotSpec& st = spec.at(slot);
        st = {};
        st.seeded = true;
        st.disabled = s.flagged;
        st.p = s.p;
        if (!s.flagged) {
            st.drafts.push_back(s.draft);
            st.conf.push_back(s.confidence);
        }
        hp_row.at(slot) = 0;  // the seed's drafter call had one row
    }
    // One more draft: the previous draft's hidden row and token, at
    // this slot's own MTP position. Inputs remain resident until the pass ends.
    ge::Engine::MtpWindow draft_window(std::uint32_t slot) const {
        const auto& st = spec.at(slot);
        if (!st.seeded || st.disabled || st.drafts.empty()) throw std::logic_error("spec_draft: no drafter chain for the slot");
        return {slot, eng.mtp_hidden(slot) + std::size_t{hp_row.at(slot)} * 4096,
                {&st.drafts.back(), 1}, st.p + st.drafts.size() - 1};
    }

    std::uint32_t finish_draft(std::uint32_t slot, const ge::Engine::MtpOut& m) {
        auto& st = spec.at(slot);
        if (m.flagged) {
            st.disabled = true;
            return 0;
        }
        st.drafts.push_back(m.id.at(0));
        st.conf.push_back(m.confidence);
        hp_row[slot] = 0;
        return st.drafts.back();
    }

    std::uint32_t spec_draft(std::uint32_t slot) {
        plain_call();
        const auto w = draft_window(slot);
        auto c = control.next(3);
        const auto m = eng.mtp(w.slot, w.hidden, w.tokens, w.pos, c);
        control.consume(c);
        return finish_draft(slot, m);
    }

    struct PackedMtpStats {
        std::uint64_t catchups = 0, proposals = 0, rows = 0;
        std::size_t max_slots = 0;
    } packed_mtp_stats{};

    std::vector<ge::Engine::MtpOut> packed_mtp(std::span<const ge::Engine::MtpWindow> windows, unsigned kind) {
        std::array<ge::Exchange::MergeCtl, ge::Engine::kMtpRows> controls{};
        auto active = std::span(controls).first(windows.size());
        for (auto& c : active) c = control.next(kind);
        auto out = eng.mtp_batch(windows, active);
        for (const auto& c : active) control.consume(c);
        if (kind == 2U) ++packed_mtp_stats.catchups;
        else ++packed_mtp_stats.proposals;
        for (const auto& w : windows) packed_mtp_stats.rows += w.tokens.size();
        packed_mtp_stats.max_slots = std::max(packed_mtp_stats.max_slots, windows.size());
        return out;
    }

    void report_packed_mtp() const {
        std::printf("rank %u: packed-mtp catchup-passes=%llu proposal-passes=%llu rows=%llu max-slots=%zu\n",
                    control.rank, static_cast<unsigned long long>(packed_mtp_stats.catchups),
                    static_cast<unsigned long long>(packed_mtp_stats.proposals),
                    static_cast<unsigned long long>(packed_mtp_stats.rows), packed_mtp_stats.max_slots);
    }

    void spec_draft_batch(std::span<const std::uint32_t> slots) {
        plain_call();
        std::array<ge::Engine::MtpWindow, ge::Engine::kMtpRows> windows{};
        for (std::size_t i = 0; i < slots.size(); ++i) windows.at(i) = draft_window(slots[i]);
        const auto out = packed_mtp(std::span(windows).first(slots.size()), 3);
        for (std::size_t i = 0; i < slots.size(); ++i) (void)finish_draft(slots[i], out[i]);
    }
    void catchup_seed(const ge::Engine::MtpWindow& w, const ge::Engine::MtpOut& m) {
        auto& st = spec.at(w.slot);
        st.seeded = true;
        st.disabled = st.disabled || m.flagged;
        st.p = w.pos + w.tokens.size();
        if (!st.disabled) {
            st.drafts.push_back(m.id.at(w.tokens.size() - 1));
            st.conf.push_back(m.confidence);
        }
        hp_row.at(w.slot) = static_cast<unsigned>(w.tokens.size() - 1);
    }
    // ONE verify of every window, then per window: greedy acceptance (decode_greedy's rule, the window's budget),
    // commit, and the drafter catch-up from the window's verify rows. Out per window: count, tokens.
    // The two halves (spec_stage, spec_keep) are also the shared cohort decoder's mixed pass (glm_cohort_decoder.hpp).
    std::vector<std::uint32_t> spec_verify(std::span<const gs::WireRow> rows, std::span<const std::uint32_t> budgets) {
        const auto win = gs::windows_of(rows, static_cast<std::uint32_t>(spec.size()), policy.capacity);
        const auto v = spec_stage(rows);
        std::vector<std::uint32_t> out;
        std::vector<gs::SpecKeep> keeps;
        if (batch_mtp_catchup) keeps.reserve(win.size());
        for (std::size_t i = 0; i < win.size(); ++i) {
            const auto& w = win[i];
            std::vector<std::uint32_t> drafts, target(v.id.begin() + w.row0, v.id.begin() + w.row0 + w.n);
            for (std::uint32_t j = 1; j < w.n; ++j) drafts.push_back(rows[w.row0 + j].token);
            unsigned first_flag = sp::kNoFlag;
            for (std::uint32_t j = 0; j < w.n; ++j)
                if (v.flag.at(w.row0 + j) != 0 && first_flag == sp::kNoFlag) first_flag = j;
            // the lead alone knows the request's stop ids: a flagged row after accepted drafts is held to the next window
            const auto acc = sp::accept_greedy_held(drafts, target, first_flag, sp::Terminal{sp::kNoFlag, budgets[i]});
            if (acc.abort) throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
            std::vector<std::uint32_t> emitted(drafts.begin(), drafts.begin() + acc.m);
            if (acc.has_bonus) emitted.push_back(acc.bonus);
            out.push_back(static_cast<std::uint32_t>(emitted.size()));
            out.insert(out.end(), emitted.begin(), emitted.end());
            // catch-up: pairs (h_j, x_{j+1}) of the committed rows, as decode_greedy (none when the request stops)
            std::vector<std::uint32_t> cu;
            if (!acc.stop) {
                cu.assign(drafts.begin(), drafts.begin() + acc.m);
                if (acc.has_bonus) cu.push_back(acc.bonus);  // held: the committed rows' own pairs, no bonus
            }
            if (batch_mtp_catchup) keeps.push_back({w.slot, w.row0, rows[w.row0].pos, acc.rows, std::move(cu)});
            else spec_keep(w.slot, w.row0, rows[w.row0].pos, acc.rows, cu);
        }
        if (!keeps.empty()) spec_keep_batch(keeps);
        return out;
    }
    // ONE Engine::verify_multi of the windows (rows sorted by slot, consecutive positions per slot): per-row merged ids
    // and non-finite flags.
    gs::SpecStageOut spec_stage(std::span<const gs::WireRow> rows) {
        plain_call();
        std::vector<ge::Row> r(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) r[i] = ge::Row{rows[i].slot, rows[i].token, rows[i].pos};
        auto cv = control.next(1);
        auto v = eng.verify_multi(r, cv);
        control.consume(cv);
        if (v.replay_flag) throw std::runtime_error("non-finite committed KDA row (replay)");
        return gs::SpecStageOut{std::move(v.id), std::move(v.flag)};
    }
    // The window of `slot` staged at verify row `row0` (position p) keeps `kept` rows: Engine::commit, then the drafter
    // catch-up over the kept rows (`cu`: the accepted drafts, then the target's pick after them; empty = none, the
    // request stops), which seeds the slot's next chain at p + kept.
    void spec_keep(std::uint32_t slot, std::uint32_t row0, std::uint64_t p, std::uint32_t kept,
                   std::span<const std::uint32_t> cu, bool retained = false) {
        plain_call();
        keep_target(slot, kept, p, !cu.empty());
        if (cu.empty()) return;
        const auto w = catchup_window(slot, row0, p, cu, retained);
        auto c = control.next(2);
        const auto m = eng.mtp(w.slot, w.hidden, w.tokens, w.pos, c);
        control.consume(c);
        catchup_seed(w, m);
    }

    void keep_target(std::uint32_t slot, std::uint32_t kept, std::uint64_t pos, bool catchup) {
        eng.commit(slot, kept, pos);
        auto& st = spec.at(slot);
        const bool disabled = st.disabled;
        st = {};
        st.disabled = catchup && disabled;
    }

    ge::Engine::MtpWindow catchup_window(std::uint32_t slot, std::uint32_t row0, std::uint64_t pos,
                                         std::span<const std::uint32_t> tokens, bool retained = false) {
        const auto* hidden = retained ? cohort_scores.hidden(row0) : eng.last_hidden() + std::size_t{row0} * 4096U;
        return {slot, hidden, tokens, pos};
    }

    void keep_deferred_draft_context(const gs::WireRow& target, std::uint32_t row, std::size_t destination) {
        draft_context_rows.retain(eng.execution_stream(), destination, eng.last_hidden() + std::size_t{row} * 4096U);
        keep_target(target.slot, 1U, target.pos, true);
    }

    void reseed_draft_context(std::uint32_t slot, std::size_t source, std::uint64_t pos,
                             std::span<const std::uint32_t> tokens) {
        plain_call();
        sv::for_each_row_tile(static_cast<unsigned>(tokens.size()), ge::Engine::kMtpRows,
            [&](unsigned first, unsigned count) {
                const ge::Engine::MtpWindow window{slot, draft_context_rows.row(source + first),
                                                  tokens.subspan(first, count), pos + first};
                auto c = control.next(2);
                const auto seed_out = eng.mtp(slot, window.hidden, window.tokens, window.pos, c);
                control.consume(c);
                auto& state = spec.at(slot);
                state.drafts.clear();
                state.conf.clear();
                catchup_seed(window, seed_out);
            });
    }

    void spec_keep_batch(std::span<const gs::SpecKeep> keeps) {
        const auto live = std::ranges::count_if(keeps, [](const auto& k) { return !k.catch_up.empty(); });
        if (!batch_mtp_catchup || live < 2) {
            for (const auto& k : keeps) spec_keep(k.slot, k.row0, k.pos, k.keep, k.catch_up, k.retained_pass_end != 0U);
            return;
        }
        plain_call();
        std::array<ge::Engine::MtpWindow, ge::Engine::kMtpRows> windows{};
        std::size_t count = 0;
        for (const auto& k : keeps) {
            keep_target(k.slot, k.keep, k.pos, !k.catch_up.empty());
            if (k.catch_up.empty()) continue;
            windows.at(count++) = catchup_window(k.slot, k.row0, k.pos, k.catch_up, k.retained_pass_end != 0U);
        }
        const auto result = packed_mtp(std::span(windows).first(count), 2);
        for (std::size_t i = 0; i < count; ++i) catchup_seed(windows[i], result[i]);
    }
    bool skip_unused_draft = false;
    bool turbo_prefill_pair = false;
    strix::dist::Communicator* idle_communicator = nullptr;
    void quiesce_idle() {
        if (!idle_communicator || !idle_communicator->device_exchange())
            throw std::logic_error("idle transport quiesce requires live GPU-direct");
        idle_communicator->quiesce(nullptr);
    }
    std::function<bool(std::uint64_t, unsigned, bool, unsigned, unsigned)> turbo_prefill_policy{};
    bool select_turbo_prefill(std::uint64_t tokens, unsigned generated, bool fresh,
                              unsigned lanes = 1U, unsigned rows = 0U) const {
        return tokens >= rd::kPrefillMinPrompt && turbo_prefill_policy &&
               turbo_prefill_policy(tokens, generated, fresh, lanes, rows);
    }

    // The CLI bootstrap: exact chunked prompt + MTP layer (or reference rows), seed for the slot's first cycle. A
    // chunk of a longer prompt (pos0 > 0 or not last) runs Engine::prefill_mtp on the chunk at pos0 in R1, as the
    // bootstrap does for the whole prompt: same trunk rows; the drafter pair at each chunk's last row takes the chunk's
    // greedy token instead of the next prompt token (drafts only; output exactness never depends on the drafter).
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        plain_call();
        if ((prefix_bootstrap_pending >> slot) & 1U) {
            // Admission may have decoded other slots since restore: reset at this request's first suffix call too.
            control.calibration = sp::Calibration{};
            control.cycle = control.step = 0;
            spec.at(slot) = {};
            hp_row.at(slot) = 0;
            prefix_bootstrap_pending &= ~(std::uint64_t{1} << slot);
        }
        tokens = provide(tokens, true);
        remember(slot, tokens, pos0);
        if (pos0 == 0 && last) {
            seed = sp::bootstrap(eng, slot, tokens, bootstrap, control);
            seed_slot = slot;
            seed_slot_spec(slot, *seed);
            return seed->y0;
        }
        if (bootstrap != sp::BootstrapPolicy::Chunked) {
            if (((prefix_restored >> slot) & 1U) == 0) throw std::logic_error("chunked MTP prefill needs the exact chunked prefill path");
            // Reference bootstrap indexes the complete prompt at pos0; only its suffix is read.
            std::vector<std::uint32_t> prompt(static_cast<std::size_t>(pos0), 0);
            prompt.insert(prompt.end(), tokens.begin(), tokens.end());
            const auto sd = sp::bootstrap(eng, slot, prompt, bootstrap, control, pos0);
            if (last) {
                seed = sd;
                seed_slot = slot;
                seed_slot_spec(slot, sd);
            }
            return sd.y0;
        }
        if (pos0 == 0) {  // a new prompt: as sp::bootstrap
            control.calibration = sp::Calibration{};
            control.cycle = control.step = 0;
        }
        const auto saved = eng.identity_mode();
        eng.set_identity_mode(ge::IdentityMode::kR1);
        ge::Engine::MtpPrefillOut b;
        try {
            const bool seed_needed = last || !skip_unused_draft;
            auto c = control.next(2);
            b = eng.prefill_mtp(slot, tokens, pos0, c, seed_needed);
            if (seed_needed) control.consume(c);
        } catch (...) {
            eng.set_identity_mode(saved);
            throw;
        }
        eng.set_identity_mode(saved);
        if (last) {
            sp::Seed sd;
            sd.y0 = b.y0;
            sd.draft = b.mtp.id.at(0);
            sd.confidence = b.mtp.confidence;
            sd.hp = b.hp;
            sd.flagged = b.mtp.flagged;
            sd.p = pos0 + tokens.size();
            seed = sd;
            seed_slot = slot;
            seed_slot_spec(slot, sd);
        }
        return b.y0;
    }
    // Grouped whole prompts (the cohort's prefill_group, GlmCohortDecoder::prefill_group_first): per member the
    // bookkeeping of prefill_mtp(slot, tokens, 0, true) on the chunked bootstrap (sp::bootstrap: R1, a fresh control per
    // prompt), the trunk passes as ONE Engine::prefill_mtp_group. Text prompts only; the last member's seed stays fresh,
    // as after the same prompts admitted one by one.
    [[nodiscard]] bool prefill_group_supported() const {
        return bootstrap == sp::BootstrapPolicy::Chunked && eng.prefill_mtp_group_supported();
    }
    [[nodiscard]] unsigned prefill_pipeline() const { return eng.prefill_pipeline(); }
    [[nodiscard]] std::uint64_t prefill_group_rows() const { return eng.prefill_max_rows(); }
    void prefill_mtp_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                           std::span<std::uint32_t> firsts) {
        plain_call();
        if (!prefill_group_supported()) throw std::logic_error("grouped prompts need the exact chunked MTP bootstrap");
        if (prompts.size() != slots.size() || firsts.size() != slots.size())
            throw std::invalid_argument("grouped prompts: slots, prompts and firsts differ in size");
        std::vector<ge::Engine::GroupPrompt> members(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const std::uint32_t slot = slots[i];
            if (gs::PromptEmbeds::holds_virtual_ids(prompts[i])) throw std::logic_error("grouped prompts: image rows run alone");
            if (((prefix_bootstrap_pending >> slot) & 1U) != 0U) {
                spec.at(slot) = {};
                hp_row.at(slot) = 0;
                prefix_bootstrap_pending &= ~(std::uint64_t{1} << slot);
            }
            remember(slot, prompts[i], 0);
            members[i] = ge::Engine::GroupPrompt{slot, prompts[i]};
        }
        control.calibration = sp::Calibration{};  // every new prompt starts with the same virtual observations
        control.cycle = control.step = 0;
        const auto saved = eng.identity_mode();
        eng.set_identity_mode(ge::IdentityMode::kR1);
        std::vector<ge::Engine::MtpPrefillOut> outs;
        try {
            auto c = control.next(2);
            outs = eng.prefill_mtp_group(members, c);
            control.consume(c);
        } catch (...) {
            eng.set_identity_mode(saved);
            throw;
        }
        eng.set_identity_mode(saved);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            sp::Seed sd;
            sd.y0 = outs[i].y0;
            sd.draft = outs[i].mtp.id.at(0);
            sd.confidence = outs[i].mtp.confidence;
            sd.hp = outs[i].hp;
            sd.flagged = outs[i].mtp.flagged;
            sd.p = prompts[i].size();
            seed_slot_spec(slots[i], sd);
            firsts[i] = sd.y0;
            seed = sd;  // only the last member's hp is current (Engine::prefill_mtp_group)
            seed_slot = slots[i];
        }
    }
    // Prefill units (STRIX_GLM_SERVE_PREFILL_UNITS=1): the chunked bootstrap above as one prefill_mtp session over
    // [pos0, pos0 + tokens) paused at layer boundaries. `start` begins it (tokens sent once), every call runs at most
    // `units` layer units; the call that completes the prompt seeds the slot as the `last` chunk does and returns y0,
    // the others gs::kPrefillPending. Same pieces as the whole-prompt call, so its trunk rows and drafter pairs are the
    // idle run's. `units` 0: cancel the session (a cancelled request).
    std::uint64_t units_end = 0;  // the session's prompt end (the seed's position)
    std::uint32_t prefill_units(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool start,
                                std::uint32_t units) {
        if (units == 0) {
            eng.prefill_mtp_cancel();
            return gs::kPrefillPending;
        }
        plain_call();
        if (start) {
            if (bootstrap != sp::BootstrapPolicy::Chunked) throw std::logic_error("prefill units need the chunked MTP bootstrap");
            if ((prefix_bootstrap_pending >> slot) & 1U) {
                control.calibration = sp::Calibration{};
                control.cycle = control.step = 0;
                spec.at(slot) = {};
                hp_row.at(slot) = 0;
                prefix_bootstrap_pending &= ~(std::uint64_t{1} << slot);
            }
            if (pos0 == 0) {  // a new prompt: as sp::bootstrap
                control.calibration = sp::Calibration{};
                control.cycle = control.step = 0;
            }
            tokens = provide(tokens, true);
            remember(slot, tokens, pos0);
            eng.prefill_mtp_begin(slot, tokens, pos0);
            units_end = pos0 + tokens.size();
        }
        const std::uint64_t at = eng.prefill_units_done(), total = eng.prefill_units_total();
        const bool finishing = at + units >= total;
        const auto saved = eng.identity_mode();
        eng.set_identity_mode(ge::IdentityMode::kR1);
        ge::Engine::MtpPrefillOut b;
        bool done = false;
        try {
            if (finishing) {
                auto c = control.next(2);
                done = eng.prefill_mtp_advance(units, c, b);
                control.consume(c);
            } else {
                ge::Exchange::MergeCtl unused{};  // read only by the call that completes the prompt
                done = eng.prefill_mtp_advance(units, unused, b);
            }
        } catch (...) {
            eng.set_identity_mode(saved);
            throw;
        }
        eng.set_identity_mode(saved);
        if (done != finishing) throw std::logic_error("prefill units: completion differs from the unit arithmetic");
        if (!done) return gs::kPrefillPending;
        sp::Seed sd;
        sd.y0 = b.y0;
        sd.draft = b.mtp.id.at(0);
        sd.confidence = b.mtp.confidence;
        sd.hp = b.hp;
        sd.flagged = b.mtp.flagged;
        sd.p = units_end;
        seed = sd;
        seed_slot = slot;
        seed_slot_spec(slot, sd);
        return b.y0;
    }
    // import: the payload staged under `id` (the RTX producer's per-rank state at frontier P = |tokens| - 1, the
    // Engine::restore_state layout), then the last prompt token through the same call the slot's own prefill makes for
    // it (prefill at P, or the MTP bootstrap from P with its seed kept). Returns the first generated token.
    std::function<std::span<const std::uint8_t>(std::uint32_t id)> staged{};
    std::unique_ptr<gs::ImportStager> stager{};  // --import-listen: this rank's RTX hand-offs (off: imports refused)
    std::uint32_t import_last = 0;
    unsigned world = 2;                                   // state component sizes (import and prefix gates)
    bool digest_mtp_loaded = false;
    double last_restore_ms = 0, last_token_ms = 0;        // this rank's last import_state: restore / last-token prefill
    // Import gate (I0): per component of state_bytes_upto(slot, frontier): fnv64 lo/hi, size lo/hi. Reads only.
    std::vector<std::uint32_t> state_digest(std::uint32_t slot, std::uint64_t frontier) {
        const auto b = eng.state_bytes_upto(slot, frontier);
        std::optional<unsigned> shard;
        if (eng.kv_shard_enabled()) shard.emplace(control.rank);
        auto comps = gs::state_digest_components(b.size(), world, frontier, shard, digest_mtp_loaded);
        if (comps.empty()) comps.push_back({"all", b.size(), false});
        std::vector<std::uint32_t> out;
        std::size_t o = 0;
        for (const auto& c : comps) {
            const std::uint64_t h = fnv64_words(b.data() + o, c.bytes), z = c.bytes;
            out.insert(out.end(), {static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(h >> 32), static_cast<std::uint32_t>(z),
                                   static_cast<std::uint32_t>(z >> 32)});
            o += c.bytes;
        }
        return out;
    }
    std::optional<gs::ImportReport> import_done{};  // import_state's outcome for import_last (restored / failed + token)
    // Never throws (a rank that cannot stage reports failed; the lead falls back on both ranks).
    void import_expect(std::uint32_t id, std::span<const std::uint32_t> tokens) {
        if (stager && import_last != 0 && import_last != id) stager->drop(import_last);  // a fallen-back import's leftovers
        import_last = id;
        import_done.reset();
        try {
            if (!stager) throw std::runtime_error("this rank has no --import-listen");
            // host-memory admission of the staging (the receive assembles this rank's full restore payload in RAM)
            if (state_layout && import_mem_guard != 0 && tokens.size() >= 2) {
                std::uint64_t need = 0;
                for (const auto& c : state_layout(tokens.size() - 1, tokens.size())) need += c.bytes;
                const auto avail = mem_available();
                if (avail && *avail < need + import_mem_guard)
                    throw std::runtime_error("host memory: " + std::to_string(*avail >> 20) + " MiB available, staging needs " +
                                             std::to_string(need >> 20) + " MiB + the guard");
            }
            stager->expect(id, std::vector<std::uint32_t>(tokens.begin(), tokens.end()));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "rank %u: import %u refused: %s\n", control.rank, id, e.what());
            import_done = gs::ImportReport{id, static_cast<std::uint32_t>(gs::ImportStatus::failed), 0};
        }
    }
    gs::ImportReport import_report() const {
        if (import_done && import_done->id == import_last) return *import_done;
        return {import_last, stager ? static_cast<std::uint32_t>(stager->status(import_last)) : 0U, 0};
    }
    // 'DSA once' (--import-dsa-once on every rank): the receivers expect hand-off version 2 and import_state relays rank
    // 0's DSA components to rank 1 (relay: one pair exchange; layout: the full per-rank component list at frontier P).
    bool dsa_once = false;
    // Index tail (--import-index-tail on every rank: hand-off v3/v4): the DSA index key / gate arrive as the open pool
    // block only and restore_state leaves the closed blocks' rows at their reset value (never read).
    strix::state::RawRows index_rows = strix::state::RawRows::full;
    std::function<void(std::span<const std::byte> local, std::span<std::byte> remote, std::uint64_t seq)> relay{};
    std::function<std::vector<gs::StateComponent>(std::uint64_t frontier, std::uint64_t total)> state_layout{};
    std::size_t relay_chunk = 0;
    gs::RelayStats last_relay{};
    // Host-memory admission (staging, and the bytes the relay / merge still allocate on this rank): refused when
    // MemAvailable minus them would drop below import_mem_guard (0 = no check). Only MISSING telemetry skips the check
    // (no /proc/meminfo, or no MemAvailable line); a measured MemAvailable of 0 is refused like any short one.
    std::uint64_t import_mem_guard = std::uint64_t{4} << 30;
    static std::optional<std::uint64_t> mem_available() {
        std::ifstream f("/proc/meminfo");
        std::string k, unit;
        std::uint64_t v = 0;
        while (f >> k >> v >> unit)
            if (k == "MemAvailable:") return v * 1024ULL;
        return std::nullopt;
    }
    std::function<gs::Binding(std::uint32_t id)> staged_binding{};
    // The pair vote / relay exchange (the communicator's host path, its own control layers; empty with one rank).
    std::function<void(std::span<const std::byte> local, std::span<std::byte> remote, std::uint64_t seq)> vote{};
    std::uint32_t import_state(std::uint32_t slot, std::uint32_t id, std::span<const std::uint32_t> tokens, bool mtp, bool dsa) {
        plain_call();
        // Prepare (local): staged under the announced id, the relay mode both ranks were started with, the binding the
        // hand-off was authenticated under, and host memory for what the relay still allocates. The vote makes both
        // ranks abort together on any of them (gs::import_transaction).
        bool prepared = true;
        std::string why;
        gs::Binding binding{};
        std::span<const std::uint8_t> mine;
        std::vector<gs::StateComponent> comps;
        const std::uint64_t p = tokens.size() >= 2 ? tokens.size() - 1 : 0;
        try {
            if (!staged || !staged_binding) throw std::runtime_error("no staging on this rank");
            if (id != import_last) throw std::runtime_error("not the announced import");
            if (tokens.size() < 2) throw std::runtime_error("prompt shorter than two tokens");
            if (dsa != dsa_once) throw std::runtime_error(dsa ? "the lead asked for the DSA relay, this rank staged a v1 hand-off"
                                                              : "this rank staged a 'DSA once' hand-off, the lead did not ask for the relay");
            if (dsa && (!relay || !state_layout)) throw std::runtime_error("no pair relay on this rank");
            mine = staged(id);
            binding = staged_binding(id);
            std::uint64_t need = 0;
            if (dsa) {
                comps = state_layout(p, tokens.size());
                const auto d = gs::component_bytes(comps, true);
                need = control.rank == 0 ? d : d + mine.size() + d;  // rank 1: DSA buffer + merged payload
            }
            if (import_mem_guard != 0 && need != 0) {
                const auto avail = mem_available();
                if (avail && *avail < need + import_mem_guard)
                    throw std::runtime_error("host memory: " + std::to_string(*avail >> 20) + " MiB available, the relay needs " +
                                             std::to_string(need >> 20) + " MiB + the guard");
            }
        } catch (const std::exception& e) {
            prepared = false;
            why = e.what();
        }
        last_relay = {};
        std::vector<std::uint8_t> merged;  // rank 1 with the relay: its KDA payload + rank 0's DSA components
        std::uint32_t y0 = 0;
        std::chrono::steady_clock::time_point t0, t1;
        y0 = gs::import_transaction(
            prepared, why, binding, p, vote,
            [&] {
                if (!dsa) return;
                merged = gs::dsa_relay(control.rank, true, mine, comps, relay_chunk, relay, &last_relay);
                std::printf("rank %u: import %u DSA relay %s %llu bytes in %llu chunks, %.1f ms\n", control.rank, id,
                            control.rank == 0 ? "sent" : "received", static_cast<unsigned long long>(last_relay.bytes),
                            static_cast<unsigned long long>(last_relay.chunks), last_relay.ms);
            },
            [&] {
                t0 = std::chrono::steady_clock::now();
                if (!merged.empty()) eng.restore_state(slot, merged, p, index_rows);
                else eng.restore_state(slot, mine, p, index_rows);
                t1 = std::chrono::steady_clock::now();
            },
            [&]() -> std::uint32_t {
                if (stager) stager->drop(id);  // both ranks restored: the engine holds the state now
                std::vector<std::uint8_t>().swap(merged);  // release the merged copy (the engine holds the state now)
                remember(slot, tokens, 0);
                if (mtp) {
                    seed = sp::bootstrap(eng, slot, tokens, bootstrap, control, p);
                    seed_slot = slot;
                    seed_slot_spec(slot, *seed);  // batched self-speculation starts from the same seed as after its own prefill
                    return seed->y0;
                }
                spec.at(slot) = {};
                return eng.prefill(slot, tokens.subspan(static_cast<std::size_t>(p)), p);
            });
        last_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        last_token_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::printf("rank %u: import %u restored P=%llu rows (slot %u), last-token prefill pos %llu token %u%s -> first token %u"
                    " (restore %.1f ms, last token %.1f ms)\n",
                    control.rank, id, static_cast<unsigned long long>(p), slot, static_cast<unsigned long long>(p), tokens[p],
                    mtp ? " (MTP bootstrap)" : "", y0, last_restore_ms, last_token_ms);
        std::fflush(stdout);
        import_done = gs::ImportReport{id, static_cast<std::uint32_t>(gs::ImportStatus::restored), y0};
        return y0;
    }
    // import_drop (both ranks): forget the hand-off staged / still being received under `id` (fallback, cancel).
    void import_drop(std::uint32_t id) {
        if (stager) stager->drop(id);
        if (import_last == id) import_done = gs::ImportReport{id, static_cast<std::uint32_t>(gs::ImportStatus::failed), 0};
    }
    // import_state failed on this rank (replay caught it): the slot is reset and the failure reported; a failing reset
    // propagates (the engine is unusable).
    void import_abort(std::uint32_t slot, std::uint32_t id, const std::string& why) {
        if (dec) throw std::logic_error("import_abort while an MTP decoder is open");
        seed.reset();
        if (stager) stager->drop(id);
        eng.reset(slot);
        spec.at(slot) = {};
        import_done = gs::ImportReport{id, static_cast<std::uint32_t>(gs::ImportStatus::failed), 0};
        strix::pair::state::log_import_fallback(control.rank, slot, id, why.c_str());
    }
    // Sampled drafts (kRunSampleDrafts): the seed draft is drawn from the drafter row of the seed call.
    void mtp_enter(std::uint32_t r, const gs::WireRow& row, bool from_seed, gs::SampledRun run) {
        if (from_seed || (run.flags & gs::kRunSampleDrafts) == 0) throw std::logic_error("mtp_enter: sampled seeds come from a step row");
        mtp_enter(r, row, false);
        sample_run = run;
        sample_chunk = 0;
        kept_drafts.clear();
        if (!seed->flagged) seed->draft = pick_draft_row(0, seed->p + 1, 0);
    }
    // Seed from the last step's row r (it produced row.token at row.pos): the drafter pair (h_r, token) at row.pos,
    // as decode_greedy's catch-up does after a verify.
    // from_seed: the C1 decoder takes over the slot's batched-spec drafter seed (its first draft, h' row hp_row).
    void mtp_enter(std::uint32_t r, const gs::WireRow& row, bool from_seed) {
        plain_call();
        if (from_seed) {
            gs::SlotSpec& st = spec.at(row.slot);
            if (!st.seeded || st.disabled || st.drafts.size() != 1 || st.p != row.pos)
                throw std::logic_error("mtp_enter: no fresh batched-spec seed for the slot");
            sp::Seed s;
            s.y0 = row.token;
            s.draft = st.drafts[0];
            s.confidence = st.conf[0];
            s.hp = eng.mtp_hidden(row.slot) + static_cast<std::size_t>(hp_row.at(row.slot)) * 4096;
            s.p = row.pos;
            seed = s;
            seed_slot = row.slot;
            st = {};
            return;
        }
        spec.at(row.slot) = {};
        auto c = control.next(2);
        const auto m = eng.mtp(row.slot, eng.last_hidden() + static_cast<std::size_t>(r) * 4096, {&row.token, 1}, row.pos, c);
        control.consume(c);
        sp::Seed s;
        s.y0 = row.token;
        s.draft = m.id.at(0);
        s.confidence = m.confidence;
        s.hp = eng.mtp_hidden();
        s.flagged = m.flagged;
        s.p = row.pos + 1;
        seed = s;
        seed_slot = row.slot;
    }
    // Up to `cycles` verify cycles; the first call opens the decoder from the fresh seed (budget includes the seed's y0,
    // already emitted). Returns the tokens after the ones already returned.
    std::vector<std::uint32_t> mtp_run(std::uint32_t slot, std::uint32_t budget, std::uint32_t cycles) {
        return mtp_run(slot, budget, cycles, gs::SampledRun{});
    }
    // Sampled MTP (kRunSample): the decoder's verify rows are decided by the lead's sampler over full rows assembled from
    // both ranks' slices (strix::serve::decide_pair_window, the round's sampling exchanges). A decoder keeps the flags it
    // was opened with; the channel and the lead's sampler are this round's.
    gs::SampledRun sample_run{};
    std::uint32_t dec_flags = 0;
    std::uint64_t sample_chunk = 0;
    std::vector<float> sample_local{};
    // Lead only, kRunSampleDrafts: the drafts of the open window as drawn (with their distributions), by index.
    std::vector<strix::TokenDraft> kept_drafts{};
    bool sample_lead() const {
        const bool lead = sample_run.sampler != nullptr;
        if (lead != (control.rank == 0) || sample_run.ch == nullptr) throw std::logic_error("sampled MTP: the lead holds the sampler");
        return lead;
    }
    // This rank's logits slice of row `row` of the last engine call (verify rows, or the drafter rows after mtp()).
    std::span<const float> sample_row(std::size_t row) {
        const std::size_t width = eng.vocab_slice();
        sample_local.resize(width);
        const auto status = hipMemcpy(sample_local.data(), eng.last_logits() + row * width, width * sizeof(float), hipMemcpyDeviceToHost);
        if (status != hipSuccess) throw std::runtime_error(std::string("sampling logits: ") + hipGetErrorString(status));
        return std::span<const float>(sample_local);
    }
    // Draft `index` of the window, drawn from drafter row `row` of the last mtp() call (pick_pair_draft).
    std::uint32_t pick_draft_row(unsigned row, std::uint64_t position, unsigned index) {
        const bool lead = sample_lead();
        auto& ch = *sample_run.ch;
        strix::TokenDraft kept;
        const auto token = sv::pick_pair_draft(lead, ch.paired() ? eng.vocab_slice() : 0U, sampling_vocab, sample_run.sampler, position,
            [&] { return sample_row(row); },
            [&](std::span<const float> send, std::span<float> receive) { ch.exchange_sampling_logits(send, receive, sample_chunk++); },
            [&](std::span<const std::uint32_t> send, std::span<std::uint32_t> receive) {
                ch.exchange_sampling_words(send, receive, sample_chunk++);
            },
            lead ? &kept : nullptr);
        if (lead) {
            kept_drafts.resize(index);
            kept_drafts.push_back(std::move(kept));
        }
        return token;
    }
    // Decides the window's rows into ids[0 .. n) and returns how many leading drafts the acceptance rule accepted
    // (the commit follows that count, not token equality: a rejected row's token can equal its draft).
    // A window ending at a stop id of the request (the lead's stop list, kPairWindowStop on the follower) returns it:
    // the cycle commits nothing after that row and the decoder ends, on both ranks.
    sp::DecodePolicy::Picked pick_window(std::span<const std::uint32_t> drafts, unsigned rows, std::uint64_t first,
                                          std::span<std::uint32_t> ids) {
        const bool lead = sample_lead();
        auto& ch = *sample_run.ch;
        const std::size_t width = eng.vocab_slice();
        std::vector<strix::TokenDraft> td(drafts.size());
        for (std::size_t i = 0; i < drafts.size(); ++i) {
            if (lead && (dec_flags & gs::kRunRejection) != 0) {  // rejection reads the distribution each draft came from
                if (i >= kept_drafts.size() || kept_drafts[i].token != drafts[i] || kept_drafts[i].position != first + i)
                    throw std::logic_error("sampled MTP: a rejection window's draft was not drawn by the sampler");
                td[i] = kept_drafts[i];
                continue;
            }
            td[i].position = first + i;  // coupled: only the draft token is read
            td[i].token = drafts[i];
        }
        const auto window = sv::decide_pair_window(lead, ch.paired() ? width : 0, sampling_vocab, sample_run.sampler, first,
            std::span<const strix::TokenDraft>(td), rows, sample_run.stops,
            [&](std::size_t row) { return sample_row(row); },
            [&](std::span<const float> send, std::span<float> receive) { ch.exchange_sampling_logits(send, receive, sample_chunk++); },
            [&](std::span<const std::uint32_t> send, std::span<std::uint32_t> receive) {
                ch.exchange_sampling_words(send, receive, sample_chunk++);
            });
        const auto& tokens = window.tokens;
        // The decided span is exact: rows 0 .. accepted - 1 accepted, row `accepted` decided the last token, or every one
        // of `rows` rows accepted (no bonus row is read then). Anything else would leave a verify row's greedy id in
        // place of a decision.
        if (tokens.empty() || tokens.size() > rows || tokens.size() > ids.size() || window.accepted > drafts.size() ||
            window.accepted > tokens.size() || window.accepted + 1U < tokens.size() ||
            (window.accepted == tokens.size() && tokens.size() != rows && !window.stop))
            throw std::logic_error("sampled MTP: the window decided no row, too many, or left a required row undecided");
        std::copy(tokens.begin(), tokens.end(), ids.begin());
        return {window.accepted, window.stop ? tokens.back() : sp::kNoFlag};
    }
    std::vector<std::uint32_t> mtp_run(std::uint32_t slot, std::uint32_t budget, std::uint32_t cycles, gs::SampledRun run) {
        if (dec && dec_flags != run.flags) throw std::logic_error("mtp_run: the open decoder was opened with other sampling flags");
        sample_run = run;
        sample_chunk = 0;
        if (!dec) {
            if (!seed || seed_slot != slot) throw std::logic_error("mtp_run without a fresh drafter seed");
            auto pol = policy;
            if (pol.spec_arbiter) pol.context = &context.at(slot);
            if ((run.flags & gs::kRunSample) != 0)
                pol.pick_targets = [this](std::span<const std::uint32_t> drafts, unsigned rows, std::uint64_t first,
                                          std::span<std::uint32_t> ids) { return pick_window(drafts, rows, first, ids); };
            if ((run.flags & gs::kRunSampleDrafts) != 0)
                pol.pick_draft = [this](unsigned row, std::uint64_t position, unsigned index) { return pick_draft_row(row, position, index); };
            if ((run.flags & gs::kRunRejection) != 0) pol.spec_arbiter = false;  // lookup drafts carry no distribution
            dec_flags = run.flags;
            dec = std::make_unique<sp::GreedyDecoder>(eng, slot, *seed, pol, budget, control);
            dec_slot = slot;
            seed.reset();
            spec.at(slot) = {};
        } else if (dec_slot != slot) {
            throw std::logic_error("mtp_run on another slot than the open decoder");
        }
        const std::size_t before = dec->result().tokens.size();
        for (std::uint32_t i = 0; i < cycles && !dec->done(); ++i) {
            (void)dec->cycle();
            if (dec->held()) break;  // the lead may end the request at a stop id among the tokens returned now
        }
        const auto& t = dec->result().tokens;
        return {t.begin() + static_cast<std::ptrdiff_t>(before), t.end()};
    }
    void mtp_leave(std::uint32_t slot) {
        seed.reset();
        spec.at(slot) = {};
        if (dec) {
            if (dec_slot != slot) throw std::logic_error("mtp_leave of another slot than the open decoder");
            if (policy.spec_arbiter) {  // the next decoder of this request indexes what this one emitted
                const auto& emitted = dec->result().tokens;
                context.at(slot).insert(context.at(slot).end(), emitted.begin(), emitted.end());
            }
            dec->finish();
            dec_flags = 0;
            sample_run = {};
            kept_drafts.clear();
            if (control.rank == 0 && !dec->result().spec_stats.empty())
                std::fprintf(stderr, "strix-spec-stats %s\n", dec->result().spec_stats.c_str());
            dec.reset();
        } else {
            eng.flush(slot);
        }
    }
    // Fatal owner cleanup only: no new collective against an unknown peer.
    // ImportStager cancels and joins its receivers before physical engine teardown.
    // Tentative device state is abandoned with the failing engine, never reused.
    void owner_abandon() {
        dec.reset();
        dec_flags = 0;
        sample_run = {};
        kept_drafts.clear();
        seed.reset();
        stager.reset();
    }
};

// Metadata only (no tensor payload): config.json bytes, then every *.json / *.safetensors name and size, sorted.
std::uint64_t model_hash(const std::string& dir) {
    std::vector<std::pair<std::string, std::uint64_t>> files;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const auto ext = e.path().extension().string();
        if (ext == ".json" || ext == ".safetensors") files.emplace_back(e.path().filename().string(), e.file_size());
    }
    std::sort(files.begin(), files.end());
    std::uint64_t h = 14695981039346656037ULL;
    std::ifstream f(dir + "/config.json", std::ios::binary);
    const std::string cfg{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    h = gs::fnv1a64(cfg, h);
    for (const auto& [name, size] : files) {
        h = gs::fnv1a64(name, h);
        h = gs::fnv1a64(&size, sizeof size, h);
    }
    return h;
}

std::string file_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("read " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Built-in self-test prompts (varied lengths: rows of one step sit at different positions).
std::vector<std::vector<std::uint32_t>> selftest_prompts(const sv::BpeTokenizer& tok, unsigned n) {
    static const char* texts[] = {
        "What is the capital of France? Answer in one sentence.",
        "Write a short poem about the sea at night.",
        "Explain in three bullet points why the sky is blue.",
        "List the first ten prime numbers and explain how you found them.",
        "Translate to Spanish: The quick brown fox jumps over the lazy dog, and then it runs into the forest to find its "
        "friends, who are waiting near the old oak tree by the river.",
        "Write a Python function that returns the n-th Fibonacci number iteratively, then explain its complexity.",
        "Summarize the plot of a heist story in which a group of retired engineers tries to steal a famous painting from a "
        "museum, but everything goes wrong because one of them forgot the date of the exhibition change. Keep it short.",
        "Give me a recipe for a simple tomato soup with exact quantities.",
    };
    std::vector<std::vector<std::uint32_t>> out;
    for (unsigned i = 0; i < n; ++i) {
        std::string text = texts[i % std::size(texts)];
        if (i >= std::size(texts)) text += " (variant " + std::to_string(i / std::size(texts)) + ")";
        sv::ChatTemplateInput in;
        in.messages = sv::Json::array();
        sv::Json m = sv::Json::object();
        m.set("role", sv::Json("user"));
        m.set("content", sv::Json(text));
        in.messages.push(std::move(m));
        out.push_back(tok.encode(sv::render_glm_chat(in), true));
    }
    return out;
}

// Multi-chunk self-test prompts (prefill interleave): a user message of about `tokens` tokens, the built-in texts
// repeated (each prompt starts at another text).
std::vector<std::vector<std::uint32_t>> selftest_long_prompts(const sv::BpeTokenizer& tok, unsigned n, std::size_t tokens) {
    static const char* texts[] = {
        "The capital of France is Paris, a city on the Seine known for its museums and cafes.",
        "The sea at night reflects the moon; waves roll slowly toward the dark shore.",
        "The sky looks blue because air molecules scatter short wavelengths of sunlight more strongly.",
        "The first ten primes are 2, 3, 5, 7, 11, 13, 17, 19, 23 and 29; each has exactly two divisors.",
        "An iterative Fibonacci function keeps two running values and updates them n times.",
        "A group of retired engineers planned to borrow a painting, but they forgot the exhibition date.",
        "A simple tomato soup needs tomatoes, onion, garlic, olive oil, stock, salt and pepper.",
        "The quick brown fox jumps over the lazy dog and runs into the forest by the river.",
    };
    std::vector<std::vector<std::uint32_t>> out;
    for (unsigned i = 0; i < n; ++i) {
        std::string text = "Read the following notes, then answer the last question in two sentences.\n";
        for (unsigned k = 0; tok.encode(text, false).size() + 64 < tokens; ++k)
            text += "Note " + std::to_string(k) + ": " + texts[(i + k) % std::size(texts)] + "\n";
        text += "Question: which note mentions a river, and what happens there?";
        sv::ChatTemplateInput in;
        in.messages = sv::Json::array();
        sv::Json m = sv::Json::object();
        m.set("role", sv::Json("user"));
        m.set("content", sv::Json(text));
        in.messages.push(std::move(m));
        out.push_back(tok.encode(sv::render_glm_chat(in), true));
    }
    return out;
}

}  // namespace

// --import-gate with no prompt file after parsing (e.g. ","): nothing would be qualified, so the verdict is FAIL.
static int import_gate_empty(const std::string& list) {
    std::printf("rank 0: import-gate: no prompt files in '%s', coverage FAIL, verdict FAIL, STOPPED\n", list.c_str());
    return 4;
}

int strix::glm::serve::run_serve(int argc, char** argv, const strix::serve::ServiceFactory::ServeScoped* scoped) {
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared one and prints the "device:" receipt line. Without a declaration the single integrated
    // GPU of a node keeps working (declared=implicit).
    sv::measure_startup("hip_device_gate", [&] { strix::device::bind_hip_main(argc, argv); });
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        namespace kvp = strix::session::kv_precision;
        const auto kv_request = kvp::extract(argc, argv);
        if (argc < 2) {
            std::fprintf(stderr, "usage: %s MODEL_DIR --world 1|2 [--rank R --transport T] [--slots S] [--capacity C] [--serial] "
                                 "[--host H] [--port P] [--profile exact|fast|quality|turbo] [--deploy FILE|auto] [--deploy-check] [--prefix-cache-gib G] [--selftest N [--selftest-tokens M] [--selftest-prefix [--selftest-prefix-long L]]] "
                                 "[--import-listen IP:PORT --import-key FILE --import-model-sha HEX (operator attestation of the producer's "
                                 "model, compared with its hand-off header, not computed from the loaded tensors)]\n", argv[0]);
            return 2;
        }
        const auto t_start = std::chrono::steady_clock::now();
        ge::Options opt;
        GlmDeployment deployment;
        opt.model_dir = argv[1];
        opt.slots = 8;
        bool host_given = false, port_given = false;  // explicit bind flags override the listener defaults of a hosting shell
        std::string transport_spec, host = "127.0.0.1", model_id = "glm-5.3-flash", api_key_file;
        unsigned port = 8080, selftest = 0, selftest_tokens = 128, heartbeat_ms = 1000, mtp_cycles = 1;
        // --prefill-chunk: resolved after the engine options (strix::glm::record_prefill_chunk, the shared resolver).
        unsigned prefill_chunk = strix::glm::pf::dense_policy::kServeChunk;
        bool prefill_chunk_explicit = false;
        std::uint64_t prefix_cache_bytes = 4ULL << 30;  // default 4 GiB per rank; --prefix-cache-gib 0 = off
        bool prefix_cache_pinned = false;                // named by the operator: a deployment plan must hold it
        bool selftest_prefix = false;
        unsigned selftest_long = 2048, selftest_prefix_long = 0;
        bool prefill_chunk_mtp = true, selftest_skip_basic = false;
        bool serve_mtp = true;
        std::uint32_t max_tokens = 4096;
        bool serial = false, print_config = false, short_first = true;
        // --cohort (or STRIX_GLM_SERVE_COHORT=1, both ranks): serve through the shared multi-request decoder
        // (glm_cohort_decoder.hpp) instead of the lead's own scheduler. Text requests, with sampling on G2 MTP.
        // Import and self-test use the lead route. Media and prefix snapshots also bind the shared cohort.
        bool cohort_route = false;
        int short_first_flag = -1;  // --short-first on|off (-1: unset); overrides STRIX_GLM_SERVE_SHORT_FIRST
        // RTX prefill route: every rank receives its hand-off on --import-listen; rank 0 asks the RTX producer
        // (--rtx-prefill host:port) for prompts of >= --import-min-tokens and names rank 1's --import-peer endpoint.
        std::string vision_file;  // --vision: image input on the HTTP front door (rank 0; empty: off)
        std::string import_listen, import_key_file, import_model_sha, import_node, rtx_prefill, import_peer;
        std::uint64_t import_min_tokens = 4096;
        double import_timeout_s = 120.0;
        std::string import_gate;              // rank 0: PROMPT.u32[,PROMPT2.u32] (I0 / I1 gate, no HTTP)
        bool import_gate_on = false;          // --import-gate given (an empty list is a gate that FAILs, not serving)
        unsigned import_gate_tokens = 64;
        bool import_dsa_once = false;         // every rank: hand-off v2, rank 0 relays the DSA components to rank 1
        int import_dsa_once_cli = -1;         // --import-dsa-once 1 / --no-import-dsa-once 0; resolved below
        bool import_index_tail = false;       // every rank: hand-off v3/v4, DSA index key/gate as the open pool block only
        std::vector<std::string> rank_args;  // the options the rank defaults depend on (rd::scan)
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--deploy") deployment.file = next();
            else if (a == "--deploy-check") deployment.check = true;
            else if (a == "--world") { rank_args.push_back(a); rank_args.push_back(next()); opt.world = static_cast<std::uint32_t>(std::stoul(rank_args.back())); }
            else if (a == "--identity" || a == "--prefill" || a == "--max-rows" || a == "--decode-xch" || a == "--mtp-k" ||
                     a == "--mtp-adaptive" || a == "--mtp-spec") {
                rank_args.push_back(a);
                rank_args.push_back(next());
            }
            else if (a == "--baseline") rank_args.push_back(a);
            // Product profile: resolved by the shared resolver in rd::scan, the same rule as strix-glm5-rank.
            else if (a == "--allow-pending") rank_args.push_back(a);
            else if (const std::string key = a.substr(0, a.find('='));
                     key == strix::profile::turbo::kWeightsOption || key == strix::profile::turbo::kBitsOption ||
                     key == strix::profile::turbo::kPackOption) {  // the same weight toggle as strix-glm5-rank
                // Both spellings, as strix::profile::take_options reads them: "--opt VALUE" and "--opt=VALUE".
                rank_args.push_back(a);
                if (key.size() == a.size()) rank_args.push_back(next());
            }
            else if (a == "--profile" || a.rfind("--profile=", 0) == 0) {
                const std::string name = a == "--profile" ? next() : a.substr(10);
                if (!strix::profile::is_name(name))
                    throw std::invalid_argument("--profile must be exact, fast, quality or turbo (default) (got '" + name + "')");
                rank_args.push_back("--profile");
                rank_args.push_back(name);
            }
            else if (a == "--print-effective-config") { rank_args.push_back(a); print_config = true; }
            else if (a == "--rank") opt.rank = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--transport") transport_spec = next();
            else if (a == "--slots") opt.slots = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--capacity") opt.capacity = std::stoull(next());
            else if (a == "--serial") serial = true;
            else if (a == "--cohort") cohort_route = true;
            else if (a == "--vision") vision_file = next();
            else if (a == "--short-first") {
                const std::string v = next();
                if (v != "on" && v != "off") throw std::invalid_argument("--short-first must be on|off");
                short_first_flag = v == "on" ? 1 : 0;
            }
            else if (a == "--mtp-cycles") mtp_cycles = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--prefill-chunk") { prefill_chunk = static_cast<unsigned>(std::stoul(next())); prefill_chunk_explicit = true; }
            else if (a == "--prefill-chunk-mtp") prefill_chunk_mtp = std::stoul(next()) != 0;
            else if (a == "--prefix-cache-gib") {
                prefix_cache_bytes = gs::prefix_budget_bytes(next());
                prefix_cache_pinned = true;
            }
            else if (a == "--selftest-prefix") selftest_prefix = true;
            else if (a == "--selftest-prefix-long") selftest_prefix_long = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--selftest-long") selftest_long = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--selftest-skip-basic") selftest_skip_basic = true;
            else if (a == "--heartbeat-ms") heartbeat_ms = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--host") { host = next(); host_given = true; }
            else if (a == "--port") { port = static_cast<unsigned>(std::stoul(next())); port_given = true; }
            else if (a == "--model-id") model_id = next();
            else if (a == "--max-tokens") max_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--api-key-file") api_key_file = next();
            else if (a == "--selftest") selftest = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--selftest-tokens") selftest_tokens = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--import-listen") import_listen = next();
            else if (a == "--import-key") import_key_file = next();
            else if (a == "--import-model-sha") import_model_sha = next();
            else if (a == "--import-node") import_node = next();
            else if (a == "--rtx-prefill") rtx_prefill = next();
            else if (a == "--import-peer") import_peer = next();
            else if (a == "--import-min-tokens") import_min_tokens = std::stoull(next());
            else if (a == "--import-timeout-s") import_timeout_s = std::stod(next());
            else if (a == "--import-gate") {
                import_gate = next();
                import_gate_on = true;
            }
            else if (a == "--import-gate-tokens") import_gate_tokens = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--import-dsa-once") import_dsa_once_cli = 1;
            else if (a == "--no-import-dsa-once") import_dsa_once_cli = 0;
            else if (a == "--import-index-tail") import_index_tail = true;
            else if (strix::session::speculation_opt_out_argument(a)) serve_mtp = false;
            else throw std::invalid_argument("unknown option " + a);
        }
        if (const char* b = ::strix::levers::raw("STRIX_GLM_SERVE_BATCH"); b != nullptr && std::string(b) == "0") serial = true;
        if (strix::envcfg::flag("STRIX_GLM_SERVE_COHORT", false, strix::EnvFlagMatch::exact)) cohort_route = true;
        if (const char* s = ::strix::levers::raw("STRIX_GLM_SERVE_SHORT_FIRST"); s != nullptr && *s != '\0') short_first = std::string(s) != "0";
        if (short_first_flag >= 0) short_first = short_first_flag != 0;
        if (const char* m = ::strix::levers::raw("STRIX_GLM_SERVE_MTP"); m != nullptr && std::string(m) == "0") serve_mtp = false;
        if (strix::session::speculation_environment_off(strix::envcfg::lookup_unrecorded(strix::session::speculation_environment))) serve_mtp = false;
        bool serve_g2 = true;
        if (const char* g = ::strix::levers::raw("STRIX_GLM_SERVE_G2"); g != nullptr && std::string(g) == "0") serve_g2 = false;
        const bool sparse_g2 = strix::glm::pf::aux::enabled("STRIX_GLM_SERVE_G2_SPARSE");
        if (mtp_cycles == 0 || mtp_cycles > gs::kMaxMtpCycles) throw std::invalid_argument("--mtp-cycles 1..64");
        if (opt.capacity == 0 || opt.capacity % 4 != 0) throw std::invalid_argument("--capacity must be a positive multiple of 4");
        if (opt.world != 1 && opt.world != 2) throw std::invalid_argument("--world 1|2");
        if (opt.rank >= opt.world) throw std::invalid_argument("--rank must be < --world");
        {
            // One resolver for the hand-off owners (strix/pair/state_owners.hpp, GLM declaration in glm/pair_state.hpp): the
            // flag, then STRIX_HANDOFF_SHARED_ONCE, then the family default (DSA once, v2: the same bytes, relayed). The
            // automatic default applies where v2 runs (import receiver on, a pair); an explicit request elsewhere refuses below.
            namespace ps = strix::pair::state;
            const ps::Resolved owners = ps::resolve(ps::decl::glm, import_dsa_once_cli, -1);
            import_dsa_once = import_dsa_once_cli == 1 || (owners.shared_once && import_dsa_once_cli != 0 && !import_listen.empty() && opt.world == 2);
            if (owners.prefix_first && !import_listen.empty())
                std::printf("serve import: STRIX_HANDOFF_PREFIX_FIRST is not bound on the GLM import route yet (imports skip the prefix cache)\n");
        }
        if (import_gate_on && import_gate.find_first_not_of(',') == std::string::npos)
            return import_gate_empty(import_gate);  // --import-gate "" or ",": an explicit empty suite FAILs before loading
        if (import_gate_on && (opt.rank != 0 || rtx_prefill.empty()))  // before the follower dispatch: rank 1 must not exit 0
            throw std::invalid_argument("--import-gate: rank 0 with --rtx-prefill (arm A imports, arm B prefills itself)");
        if (selftest_prefix && (!selftest || !prefix_cache_bytes || selftest_tokens == 0))
            throw std::invalid_argument("--selftest-prefix needs --selftest N, --selftest-tokens > 0 and --prefix-cache-gib > 0");
        if (selftest_prefix_long > 0 && !selftest_prefix) throw std::invalid_argument("--selftest-prefix-long L needs --selftest-prefix");
        if (selftest > 32) throw std::invalid_argument("--selftest N: 1..32");

        // Engine configuration: the rank app's resolution of a normal decode (MTP self-speculation and its exact chunked
        // bootstrap when the model has a complete MTP head; STRIX_GLM_SERVE_MTP=0 resolves as --mtp-spec 0). Automatic
        // max-rows runs the CLI's load-time admission (rd::admit_auto_rows) and a row merge between the two ranks.
        // No tier word: the model preset (FAST), the same rule as strix-glm5-rank (--baseline keeps the old path).
        rank_args = rd::with_model_preset(std::move(rank_args), rd::process_env());
        const auto request = rd::with_bound_device(rd::scan(rd::serve_request_args(rank_args, serve_mtp)));
        auto eff = rd::resolve(request, rd::process_env(), rd::probe_model_mtp(argv[1]));
        const auto tier = eff.product ? eff.product->profile : strix::profile::Name::standard;
        kvp::emit_receipt(kvp::resolve(tier, kv_request, rd::kKvCaps));
        // --vision on rank 0: where the image tower runs (the shared rule of strix/vision/tower_backend.hpp), judged
        // from the projector header before anything loads, so the load admission below holds the device tower's bytes.
        // The device tower is class FAST: the exact profile, the quality profile and a baseline run keep the FP32 host
        // reference.
        strix::vision::TowerRequest vision_tower_request;
#if defined(STRIX_GLM_VISION_HIP)
        vision_tower_request.device_linked = true;
#endif
        vision_tower_request.reference_tier =
            eff.baseline || !(tier == strix::profile::Name::fast || tier == strix::profile::Name::turbo);
        gs::VisionTowerPlan vision_tower;
        if (!vision_file.empty() && opt.rank == 0) {
            vision_tower_request.cpu = strix::vision::tower_cpu_from_env();
            vision_tower = gs::plan_vision_tower(vision_file, vision_tower_request);
        }
        // Sampled MTP is resolved and admitted inside that resolution (row serve_sampled_mtp; coupled under any profile,
        // rejection fast / turbo only); execution and the receipt read eff.sampled_mtp only. The sampler options are
        // validated here, before any rank connects or the model loads, with the acceptance rule the row resolved (off:
        // the shared default, as on main).
        const auto sampler_options = strix::validate_sampling_startup_environment(eff.sampled_mtp.acceptance());
        const bool mtp_on = eff.mtp_spec.value == "1" && (eff.prefill == "gemv" || eff.prefill == "ref");
        // Lane speculation follows the shared regime (on while the cohort is at most kLaneSpecRegimeMaxLive wide) when
        // served G2 MTP can draft; STRIX_GLM_SERVE_LANE_SPEC=0 / plain / 1 stay explicit. When unset, keep modes that
        // --cohort rejects (--selftest, --serial, --import-listen, --import-gate) on the legacy route.
        const bool lane_spec_explicit = !sv::lane_spec_by_regime("STRIX_GLM_SERVE_LANE_SPEC");
        const bool legacy_only_mode = !import_listen.empty() || selftest > 0 || import_gate_on || serial;
        const auto lane_spec = gs::resolve_glm_lane_spec(
            strix::envcfg::text("STRIX_GLM_SERVE_LANE_SPEC"), mtp_on, serve_g2, legacy_only_mode);
        const bool wide_cohort = lane_spec != sv::PairLaneSpec::legacy;
        if (wide_cohort) cohort_route = true;
        const bool batch_mtp_catchup = lane_spec == sv::PairLaneSpec::speculate ||
            strix::glm::pf::aux::enabled("STRIX_GLM_SERVE_G2_BATCH_CATCHUP");
        const bool wide_targets = wide_cohort && sv::wide_cohort_rows_enabled();
        const auto slot_limit = wide_cohort ? sv::kPairLaneSpecSlots : gs::kMaxRows;
        if (opt.slots == 0 || opt.slots > slot_limit)
            throw std::invalid_argument("--slots must be 1.." + std::to_string(slot_limit));
        if (!deployment.file.empty() || deployment.check) {
            opt.mtp = mtp_on; opt.spec = mtp_on;
            std::string refusal;
            if (!import_listen.empty() || !rtx_prefill.empty())
                refusal = "GLM deployment: import peak owners not sized; disable those routes";
            deployment.prefix_keep = prefix_cache_bytes; deployment.prefix_keep_pinned = prefix_cache_pinned;
            deployment.prepare(opt, eff, transport_spec, refusal);
            if (deployment.check || print_config) return deployment.inspect(opt.rank);
        }
        if (print_config) {
            std::fputs(rd::print(eff).c_str(), stdout);
            {   // Dry run: the shared chunk and interleave resolvers over the resolved (not yet applied) environment,
                // so app-set values (STRIX_GLM_PF_EXACT_X, STRIX_GLM_PF_PIPELINE) count as in the live run.
                const auto apply_pending = [&](const std::function<void(const char*, const char*)>& set) { rd::apply_env(eff, set); };
                const unsigned rows = static_cast<unsigned>(std::stoul(eff.max_rows.value));
                const auto chunk = strix::glm::pending_prefill_chunk(prefill_chunk_explicit, prefill_chunk, opt.world, rows, eff.prefill,
                                                                     apply_pending);
                std::fputs(strix::glm::pf::dense_policy::chunk_line(chunk).c_str(), stdout);
                prefill_chunk = chunk.tokens;
                const strix::glm::PendingEnv pending(apply_pending);
                const unsigned pipeline = strix::glm::xfer::prefill_pipeline(opt.pf_pipeline, pending("STRIX_GLM_PF_PIPELINE"));
                std::fputs(("effective serve-" + serve_prefill_interleave(eff.prefill, rows, pipeline, pending).describe(prefill_chunk) + "\n").c_str(),
                           stdout);
            }
            std::printf("serve slots=%u capacity=%llu batch=%s short-first=%s prefill-chunk=%u (mtp %d) c1-mtp=%s kmax=%u adaptive=%d cycles/round=%u\n",
                        opt.slots, static_cast<unsigned long long>(opt.capacity), serial ? "serial" : "on", short_first ? "on" : "off", prefill_chunk,
                        prefill_chunk_mtp ? 1 : 0,
                        mtp_on ? "on" : "off", eff.kmax, eff.adaptive ? 1 : 0, mtp_cycles);
            std::printf("serve route=%s packed-mtp=%s (STRIX_GLM_SERVE_G2_BATCH_CATCHUP, requires G2)\n",
                        cohort_route ? "cohort" : "lead", batch_mtp_catchup && serve_g2 && mtp_on ? "requested" : "off");
            // Sampled requests through MTP at C1 use the resolved acceptance rule.
            std::printf("serve sampled-mtp=%s (STRIX_GLM_SERVE_SAMPLED_MTP, identity %s) sampled-accept=%s\n",
                        eff.sampled_mtp.on() ? (mtp_on ? eff.sampled_mtp.name() : "off (MTP off)") : "off",
                        eff.sampled_mtp.identity(),
                        sampler_options.acceptance == strix::SampledAcceptance::rejection ? "rejection" : "coupled");
            // The RTX import route (FAST identity glm-pf-rtx-native-v1: imported prompts are not bitwise the pair's own
            // prefill; off unless --rtx-prefill / --import-listen are given).
            std::printf("serve import-route=%s import-listen=%s wire=v%u index-rows=%s identity=%s\n", rtx_prefill.empty() ? "off" : "rtx",
                        import_listen.empty() ? "off" : "on", gi::wire_version(import_dsa_once, import_index_tail),
                        import_index_tail ? "open_tail" : "full",
                        rtx_prefill.empty() && import_listen.empty() ? "exact" : "exact+FAST(glm-pf-rtx-native-v1, imported prompts)");
            if (!vision_file.empty() && opt.rank == 0)
                std::printf("serve vision-tower=%s (%s) arithmetic=%s device-bytes=%llu (STRIX_VISION_CPU=1 = host reference)\n",
                            vision_tower.choice.device ? "device" : "host", vision_tower.choice.reason.c_str(),
                            vision_tower.arithmetic.c_str(), static_cast<unsigned long long>(vision_tower.device_bytes));
            return 0;
        }
        rd::apply_env(eff, strix::levers::publish_if_unset);
        // Drafter content identity (r94): read once here, named by the receipt and by the pair identity (print()).
        if (eff.mtp_spec.value == "1") eff.head.mtp_digest = rd::mtp_payload_digest(eff.head);
        std::fputs(rd::mtp_decode_line(eff).c_str(), stderr);
        opt.mtp = mtp_on;
        opt.spec = mtp_on;
        opt.max_rows = static_cast<unsigned>(std::stoul(eff.max_rows.value));
        opt.auto_rows = rd::max_rows_auto(eff);
        // As the CLI: the exchange starts at the fallback and grows once the 8192-row candidate is admitted on both ranks.
        opt.exchange_rows = opt.auto_rows ? rd::kFallbackMaxRows : opt.max_rows;
        opt.step_rows = sv::pair_step_rows(wide_targets, gs::kMaxRows, opt.slots,
            lane_spec == sv::PairLaneSpec::speculate ? eff.kmax + 1U : 1U, opt.exchange_rows, sv::cohort_startup_step_limits());
        // Prefill units (rd::resolve, serving-only): the decode row window is reserved at load, before admission.
        opt.prefill_units = mtp_on && eff.prefill == "gemv" && eff.prefill_units.value == "1";
        const std::string& id = eff.identity.value;
        if (id != "r1" && id != "r1b" && id != "r1b-all") throw std::invalid_argument("--identity r1|r1b|r1b-all");
        opt.identity = id == "r1" ? ge::IdentityMode::kR1 : id == "r1b" ? ge::IdentityMode::kR1b : ge::IdentityMode::kR1bAll;
        opt.decode_xfer = eff.decode_xch.value == "xfer";
        opt.decode_xfer_explicit = eff.decode_xch.source == "explicit";
        opt.split_frame_mode = static_cast<unsigned>(eff.split_policy.mode);
        opt.split_frame_crossover = static_cast<unsigned>(eff.split_policy.crossover);
        opt.decode_wire_format = static_cast<std::uint32_t>(eff.decode_wire.format);
        opt.decode_wire_identity = eff.decode_wire.identity;
        opt.pair_run_ahead = eff.pair_run_ahead.on;
        std::string prefill_mode = eff.prefill;
        if (prefill_mode != "ref" && prefill_mode != "gemv" && prefill_mode != "wmma")
            throw std::invalid_argument("prefill must resolve to ref, gemv or wmma");
        const char* oom = ::strix::levers::raw("STRIX_GLM_OOM_SCORE_ADJ");
        if (!(oom != nullptr && std::string(oom) == "keep") && !ge::mem::set_oom_score_adj(oom ? std::atoi(oom) : 1000))
            std::fprintf(stderr, "warning: could not set oom_score_adj\n");
        std::printf("rank %u: pid %d, slots %u capacity %llu max-rows %u prefill %s identity %s batch %s\n", opt.rank,
                    static_cast<int>(::getpid()), opt.slots, static_cast<unsigned long long>(opt.capacity), opt.max_rows,
                    prefill_mode.c_str(), id.c_str(), serial ? "serial" : "on");

        std::unique_ptr<strix::dist::Communicator> comm;
        bool turbo_prefill_device = false;
        std::string_view pair_link = rd::kMeasuredPrefillLayouts[0];  // the negotiated layout (execution key)
        std::string pair_link_desc;                                  // diagnostic link description (may include mixed rates)
        if (opt.world == 2) {
            if (transport_spec.empty()) throw std::invalid_argument("--world 2 needs --transport");
            (void)::setenv("STRIX_DIST_USB4_TIMEOUT_MS", "600000", 0);
            (void)::setenv("STRIX_DIST_WAIT_TIMEOUT_MS", "600000", 0);
            auto opened = strix::dist::open_pair(transport_spec, opt.rank);
            if (opened.direct != nullptr) {
                rd::apply_direct_route(eff, true, [](const char* k, const char* v) { (void)strix::levers::publish_and_export(k, v); });
                opt.decode_xfer = eff.decode_xch.value == "xfer";
                opt.decode_xfer_explicit = eff.decode_xch.source == "explicit";
                opt.decode_wire_format = static_cast<std::uint32_t>(eff.decode_wire.format);
                opt.decode_wire_identity = eff.decode_wire.identity;
                opt.pair_run_ahead = eff.pair_run_ahead.on;
            }
            pair_link_desc = opened.link_layout.describe();
            pair_link = rd::prefill_link(opened.link_layout);
            turbo_prefill_device = rd::ordinary_lossy_prefill(request, eff) && rd::measured_prefill_pair(opened.link_layout);
            auto transport = std::move(opened.host);
            const auto& receipt = opened.receipt;
            if (deployment.provider) {
                deployment.resolve_live(opt, *transport);
                prefix_cache_bytes = deployment.prefix_keep;  // the plan grant (elastic: may be smaller, or 0 = off)
            }
            const std::uint64_t serving_contract = (serial ? 1U : 0U) | (serve_g2 ? 2U : 0U) |
                (prefill_chunk_mtp ? 4U : 0U) | (!import_listen.empty() ? 8U : 0U) |
                (import_dsa_once ? 16U : 0U) | (import_index_tail ? 32U : 0U) | (cohort_route ? 64U : 0U) |
                (batch_mtp_catchup ? 128U : 0U) | (sparse_g2 ? 256U : 0U) |
                (static_cast<std::uint64_t>(lane_spec) << 9U) |
                (sv::pair_forward_graph_enabled() ? (1ULL << 16U) : 0U) |
                (std::uint64_t{mtp_cycles} << 32U);
            turbo_prefill_device = rd::agree_glm_pair(*transport, opt, eff, true, opened.direct != nullptr,
                strix::dist::all_transport_capabilities, 0U, serving_contract, turbo_prefill_device);
            if (!receipt.empty()) std::printf("transport: %s\n", receipt.c_str());
            comm = strix::glm::rank_transport::make_communicator(opt.rank, std::move(transport), std::move(opened.direct), opt.exchange_rows);
            std::printf("connected: rank %u transport %s %.1f s\n", opt.rank, comm->transport_name().c_str(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        }
        opt.host_budget = prefix_cache_bytes;  // the prefix snapshots are this process's RSS: not a watchdog breach
        opt.prefill_hc_wmma = eff.prefill_hc_wmma;
        opt.prefill_hc_bank = eff.prefill_hc_bank;
        if (opt.prefill_hc_wmma)
            std::printf("rank %u configured prefill mHC projection %s\n", opt.rank, rd::kHcWmmaIdentity.data());
        opt.prefill_iu4 = rd::prefill_iu4(eff, rd::process_env());
        opt.kv_shard_fast = eff.kv_shard_fast;
        opt.prefill_wire_qualification = eff.wire_bf16_qualification;
        if (opt.prefill_iu4 && prefill_mode != "gemv")
            throw std::invalid_argument("STRIX_GLM_PF_IU4=1 requires --prefill gemv with STRIX_GLM_PF_WMMA=1");
        std::future<std::shared_ptr<const sv::BpeTokenizer>> pending_tokenizer;
        if (opt.rank == 0U) {
            pending_tokenizer = sv::startup_overlap([path = opt.model_dir + "/tokenizer.json"] {
                return sv::measure_startup("tokenizer", [&] { return sv::BpeTokenizer::load_hf_json(path); });
            });
        }
        const auto take_tokenizer = [&] {
            const strix::dist::PairAbortOnUnwind abort_on_failure(comm ? &comm->transport() : nullptr, opt.rank);
            return pending_tokenizer.get();
        };
        ge::Engine eng(opt, comm.get());
        const auto pf_tier = prefill_mode == "gemv" ? strix::glm::pf::TierB::gemv : strix::glm::pf::TierB::wmma;
        rd::PrefillLoad prefill_load{{opt.rank, opt.world, opt.capacity, opt.mtp, prefill_mode == "ref", pf_tier, opt.prefill_iu4}};
        sv::PrefillAdmission prefill_admission;
        const auto lr = prefill_load.load(eng, opt, [&](const ge::mem::LoadAdmission& admission) {
            // A device image tower (rank 0, --vision) is built after this load and shares the device with the language
            // model: its planned bytes stay free on top of the margin (zero for the host reference and on rank 1).
            prefill_load.margin = std::max(strix::glm::pf::admission_margin_bytes(), admission.margins.ram) + vision_tower.device_bytes;
            if (!opt.auto_rows) return opt.max_rows;
            // The CLI's margins: the 8 GiB OS/peer/runtime headroom at both checks.
            prefill_load.margin = std::max({strix::glm::pf::admission_margin_bytes(), admission.margins.ram, rd::kMaxRowsSafetyBytes}) +
                                  vision_tower.device_bytes;
            const rd::AutoRowsPlan plan{opt.rank, opt.world, opt.capacity, opt.mtp, prefill_mode == "ref", pf_tier, opt.prefill_iu4};
            opt.max_rows = rd::admit_auto_rows(eff, admission, plan, prefill_load.margin, [&](std::uint32_t fits) {
                const sv::PrefillRowVote local{fits, admission.snapshot.mem_available};
                auto peer = local;
                if (comm) {
                    comm->exchange_host(std::as_bytes(std::span{&local, 1}), std::as_writable_bytes(std::span{&peer, 1}),
                        {static_cast<std::uint32_t>(strix::dist::TagKind::raw_slots), 0xFFFFFFFBU, admission.recheck ? 1U : 0U});
                    const auto rows = [](std::uint64_t value) { return value == 1U ? rd::kAutoMaxRows : rd::kFallbackMaxRows; };
                    prefill_admission.ranks[opt.rank] = {rows(local.value), local.mem_available};
                    prefill_admission.ranks[1U - opt.rank] = {rows(peer.value), peer.mem_available};
                    prefill_admission.requested = rd::kAutoMaxRows;
                }
                if (peer.value > 2U) throw std::runtime_error("glm capacity: invalid row probe vote");
                return static_cast<std::uint32_t>(peer.value);
            }, [&](unsigned rows) {
                return rd::recheck_rows(rows, comm != nullptr,
                    [&](auto* proposal, unsigned n, auto& ctl) { eng.exchange()->merge(proposal, n, ctl, nullptr); });
            });
            if (comm) comm->resize_bytes(std::size_t{opt.max_rows} * 4096 * sizeof(float) + 4096);
            std::fprintf(stderr, "rank %u max-rows=%u (%s)\n", opt.rank, opt.max_rows, eff.max_rows.source.c_str());
            return opt.max_rows;
        });
        std::printf("rank %u: load %.1f s, %.1f GiB read, device %.1f GiB, identity %s, decode-xch %s, prefill %s pipeline %u\n",
                    opt.rank, lr.seconds, lr.gib_read, lr.device_gib, ge::identity_mode_name(eng.identity_mode()),
                    opt.world == 1 ? "local" : eng.decode_xfer_enabled() ? "xfer" : "comm", prefill_mode.c_str(), eng.prefill_pipeline());

        // Control channel: the Communicator's host path, control tag. Between engine calls only: every step / prefill has
        // returned (Xfer drained by the step's argmax, prefill completed), so the transport is idle.
        gs::Channel::Wire wire;
        if (comm) {
            wire = [&comm](std::span<const std::byte> out, std::span<std::byte> in, std::uint32_t layer, std::uint64_t req) {
                strix::dist::Tag tag;
                tag.kind = static_cast<std::uint32_t>(strix::dist::TagKind::control);
                tag.layer = 0x474C0000U | layer;
                tag.request = req;
                comm->exchange_host(out, in, tag);
                comm->transport().note_peer_response();
            };
        }
        std::atomic<bool> turn_failed{false};  // set by the channel when a control turn fails
        gs::Channel ch(std::move(wire), opt.rank, [&](const char* reason) {
            turn_failed.store(true);
            if (comm) comm->cancel_pending(reason);
        });
        gs::Hello hello;
        hello.prefix_cache_bytes = prefix_cache_bytes;
        hello.model_hash = model_hash(opt.model_dir);
        {
            // Device peers may mount the same model pack under different paths.
            std::string ident = rd::print(eff, /*include_asset_receipt=*/false);
            ident += std::string("engine identity ") + ge::identity_mode_name(eng.identity_mode()) + " decode-xfer " +
                     (eng.decode_xfer_enabled() ? "1" : "0") + " prefill " + prefill_mode + " pipeline " +
                     std::to_string(eng.prefill_pipeline()) + " mtp " + std::to_string(mtp_on ? 1 : 0) + " g2 " + std::to_string(serve_g2 ? 1 : 0) +
                     " kmax " + std::to_string(eff.kmax) + " adaptive " + std::to_string(eff.adaptive ? 1 : 0) + "\n";
            // Post-load effective hybrid rot-lut identity (verified SHA-256 content, role, wide route, replaced layers,
            // or "declined"): path-independent for rank pairing and content-addressed for prefix-cache invalidation.
            if (const std::string hy_head = eng.hybrid_head_identity(); hy_head != "none")
                ident += "hybrid_rot_lut_head " + hy_head + "\n";
            if (const std::string hy_routed = eng.hybrid_routed_identity(); hy_routed != "none")
                ident += "hybrid_rot_lut_routed " + hy_routed + "\n";
            hello.identity_hash = gs::fnv1a64(ident);
            if (deployment.plan) hello.identity_hash = gs::fnv1a64(deployment.plan->hash(), hello.identity_hash);
        }
        {
            // Shared route receipt: the same lever keys as the rank CLI. The fingerprint rides in the hello, so two
            // ranks on different numerical routes refuse to pair.
            strix::glm::record_hybrid_head_lever(eng.hybrid_identity());
            const std::uint64_t fp = strix::glm::record_route_levers("http", opt.rank, eff.prefill, prefill_mode,
                                                                     ge::identity_mode_name(eng.identity_mode()), opt.max_rows,
                                                                     {opt.mtp, eng.kv_shard_enabled()});
            // One resolver for the interleave chunk: both ranks print the value and what its dense calls take, and a
            // declined route says why here instead of disappearing under load.
            const auto chunk = strix::glm::record_prefill_chunk("http", prefill_chunk_explicit, prefill_chunk, opt.world, opt.max_rows, prefill_mode);
            prefill_chunk = chunk.tokens;
            std::printf("rank %u %s", opt.rank, strix::glm::pf::dense_policy::chunk_line(chunk).c_str());
            if (opt.rank == 0)
                std::printf("rank 0 effective serve-%s\n",
                            serve_prefill_interleave(prefill_mode, opt.max_rows, eng.prefill_pipeline()).describe(prefill_chunk).c_str());
            hello.identity_hash = gs::fnv1a64(&fp, sizeof fp, hello.identity_hash);
            std::printf("rank %u: route fingerprint %016llx\n", opt.rank, static_cast<unsigned long long>(fp));
        }
        hello.capacity = opt.capacity;
        hello.slots = opt.slots;
        hello.max_rows = opt.max_rows;
        hello.step_rows = eng.max_step_rows();
        hello.world = opt.world;
        hello.mtp = mtp_on ? 1U : 0U;
        hello.mtp_kmax = eff.kmax;
        const bool g2_on = mtp_on && serve_g2 && eng.verify_multi_supported();
        if (lane_spec == sv::PairLaneSpec::speculate && !g2_on)
            throw std::invalid_argument(lane_spec_explicit
                ? "STRIX_GLM_SERVE_LANE_SPEC=1 requires served G2 MTP"
                : "lane speculation (default on) requires served G2 MTP with multi-slot verify: "
                  "set STRIX_GLM_SERVE_LANE_SPEC=0 for this attention path");
        if (mtp_on && serve_g2 && !g2_on)
            std::printf("rank %u: batched self-speculation off (the attention seam verifies one slot per call)\n", opt.rank);
        // Bit 3 identifies the packed MTP result frame. Older peers
        // advertising batched catch-up alone must fail the startup hello.
        hello.g2 = g2_on ? (1U | (batch_mtp_catchup ? (2U | 8U) : 0U) | (sparse_g2 ? 4U : 0U)) : 0U;
        const bool cohort_draft_lookahead = cohort_route && g2_on && lane_spec == sv::PairLaneSpec::speculate &&
            batch_mtp_catchup && sv::speculative_graph_lookahead_enabled();
        if (cohort_draft_lookahead) hello.g2 |= 16U;  // both ranks must enter the same follow-up collectives

        if (g2_on && (sparse_g2 || batch_mtp_catchup))
            std::printf("glm g2: sparse=%u batched-catch-up=%u\n", sparse_g2 ? 1U : 0U, batch_mtp_catchup ? 1U : 0U);
        if (!vision_file.empty()) {
            if (opt.rank != 0) {
                std::fprintf(stderr, "--vision: ignored on rank %u (rank 0 holds the image tower)\n", opt.rank);
                vision_file.clear();
            } else if (prefill_mode == "ref") {
                throw std::invalid_argument("--vision needs a chunked prefill (--prefill gemv|wmma): the reference prefill runs decode steps");
            } else if (mtp_on && prefill_mode != "gemv") {
                throw std::invalid_argument("--vision with MTP needs --prefill gemv (the chunked MTP bootstrap), or --mtp-spec 0");
            }
        }
        EngineOps ops{eng, {eff.kmax, eff.adaptive, eff.kmax, opt.capacity},
                      prefill_mode == "gemv" ? sp::BootstrapPolicy::Chunked : sp::BootstrapPolicy::Reference, {}, {}, 0, {}, 0, {}, {}};
        ops.control.rank = opt.rank;
        ops.batch_mtp_catchup = batch_mtp_catchup;
        ops.spec.assign(opt.slots, {});
        ops.hp_row.assign(opt.slots, 0);
        ops.cohort_slot_embeds.resize(opt.slots);
        ops.world = opt.world;
        ops.digest_mtp_loaded = opt.mtp;
        ops.idle_communicator = comm.get();
        const bool turbo_candidate = turbo_prefill_device && rd::measured_prefill_layout(eng.prefill_pipeline()) &&
            !deployment.plan && !serial && rtx_prefill.empty() && import_listen.empty();
        // The promotion scope (device product, pack content identity, route, ranks): read once, only when this
        // server spells the promotion key (a sealed pf_wmma row or STRIX_PROMOTION_KEY=1).
        prefill_admission.admitted = opt.max_rows;
        if (!turbo_prefill_device || deployment.plan || serial || !rtx_prefill.empty() || !import_listen.empty())
            prefill_admission.requested = 0U;
        const auto prefill_capabilities = [prefill_admission](sv::Json& out) {
            prefill_admission.record_decline(out, "pf_wmma");
        };
        const bool promotion_wanted = rd::promotion_key_wanted(rd::process_env());
        const auto promotion = strix::profile::promotion_scope(promotion_wanted,
            promotion_wanted ? strix::device::hip_cost_device_identity() : std::string{}, opt.model_dir, "serve",
            opt.world);
        const auto probe = rd::serve_prefill_work(turbo_candidate, true, rd::kPrefillProbePrompt, opt.capacity, opt.max_rows,
                                                  rd::kTurboPrefillGenerated, rd::routed_prefill_scratch(), pair_link, promotion);
        ops.turbo_prefill_pair = rd::select_prefill_wmma(request, eff, rd::process_env(), probe);
        if (rd::ordinary_lossy_prefill(request, eff) && !strix::glm::pf::wmma_x::enabled()) {
            ops.turbo_prefill_policy = [&](std::uint64_t prompt, unsigned generated, bool fresh, unsigned lanes, unsigned rows) {
                const auto work = rd::serve_prefill_work(ops.turbo_prefill_pair, fresh, prompt, opt.capacity,
                                                         rows != 0U ? std::min(rows, opt.max_rows) : opt.max_rows,
                                                         generated, rd::routed_prefill_scratch(), pair_link, promotion, lanes);
                const bool selected = rd::select_prefill_wmma(request, eff, rd::process_env(), work);
                rd::report_prefill_wmma(opt.rank, request, eff, rd::process_env(), work, selected, pair_link_desc);
                return selected;
            };
        } else if ((request.product.profile == strix::profile::Name::fast ||
                    request.product.profile == strix::profile::Name::turbo) &&
                   !eff.baseline && !strix::glm::pf::wmma_x::enabled()) {
            const auto work = rd::serve_prefill_work(false, false, 0U, opt.capacity, opt.max_rows,
                                                     0U, rd::routed_prefill_scratch(), pair_link, promotion);
            rd::report_prefill_wmma(opt.rank, request, eff, rd::process_env(), work, false, pair_link_desc);
        }
        if (!import_listen.empty()) {
            if (import_key_file.empty() || import_model_sha.empty())
                throw std::invalid_argument("--import-listen needs --import-key and --import-model-sha (the RTX producer's model)");
            // The hand-off's node identity is this engine's: r1 and r1b prefill prompts in R1 (the RTX producer's
            // state); r1b-all prefills in R1b, so its state would differ: refused. --import-node, if given, must agree.
            if (id != "r1" && id != "r1b")
                throw std::invalid_argument("--import-listen: identity " + id + " cannot import RTX prefill state (r1 / r1b only)");
            if (!import_node.empty() && import_node != id)
                throw std::invalid_argument("--import-node " + import_node + " differs from this engine's identity " + id);
            import_node = id;
            const auto key = gi::read_key(import_key_file);
            const auto model = gi::unhex(import_model_sha);
            const unsigned rank = opt.rank;
            const std::string ep = import_listen, node = import_node;
            const unsigned version = gi::wire_version(import_dsa_once, import_index_tail);
            // One hand-off per import_expect: the header must equal this rank's expectation (model, prompt hash,
            // frontier, layout, rank, node); the frames' payloads, in order, are the Engine::restore_state bytes.
            ops.stager = std::make_unique<gs::ImportStager>([key, model, rank, ep, node, version](std::uint32_t iid, std::span<const std::uint32_t> t,
                                                                                                const std::atomic<bool>& cancel,
                                                                                                const std::function<void()>& listening) {
                gi::Begin b;
                b.version = version;
                b.rank = rank;
                b.frontier = t.size() - 1;
                b.total = t.size();
                b.model = model;
                b.prompt = gi::hash(std::as_bytes(t));
                b.producer = "glm-pf-rtx-native-v1";
                b.node = node;
                try {
                    auto st = gi::receive(ep, key, b, &cancel, listening);
                    std::vector<std::uint8_t> out;
                    out.reserve(static_cast<std::size_t>(st->raw_bytes));
                    st->apply([&](const gi::Frame&, std::span<const std::uint8_t> p) { out.insert(out.end(), p.begin(), p.end()); });
                    // the authenticated Begin's common fields (transaction included, rank excluded): both ranks compare
                    // it before either applies its state
                    const auto d = gi::hash(st->begin.encode(true));
                    gs::Binding binding{};
                    std::copy(std::begin(d.bytes), std::end(d.bytes), binding.begin());
                    return gs::StagedPayload(std::move(out), binding);
                } catch (const std::exception& e) {
                    if (!cancel.load()) std::fprintf(stderr, "rank %u: import %u not staged: %s\n", rank, iid, e.what());
                    throw;
                }
            });
            ops.staged = [&ops](std::uint32_t iid) { return ops.stager->payload(iid); };
            ops.staged_binding = [&ops](std::uint32_t iid) { return ops.stager->binding(iid); };
            if (!mtp_on || !opt.mtp)
                throw std::invalid_argument("--import-listen needs the engine loaded with its MTP layer (46 layers): the RTX hand-off "
                                            "carries the MTP state; this engine resolved MTP off");
            if (comm) {  // import commit votes: the communicator's host path, their own control layer ("GV")
                ops.vote = [&comm](std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t seq) {
                    strix::dist::Tag tag;
                    tag.kind = static_cast<std::uint32_t>(strix::dist::TagKind::control);
                    tag.layer = 0x47560000U;
                    tag.request = seq;
                    comm->exchange_host(out, in, tag);
                };
            }
            ops.dsa_once = import_dsa_once;
            ops.index_rows = gi::index_form(version);
            // The full per-rank component list of a v1 hand-off (= this rank's restore_state layout) at frontier P.
            ops.state_layout = [rank, tail = import_index_tail](std::uint64_t frontier, std::uint64_t total) {
                gi::Begin b;
                b.version = gi::wire_version(false, tail);  // every component of this rank, index tail when on
                b.rank = rank;
                b.frontier = frontier;
                b.total = total;
                std::vector<gs::StateComponent> out;
                for (const auto& c : gi::layout(b)) out.push_back({c.id >= 2, c.rows * c.stride});
                return out;
            };
            if (import_dsa_once) {
                if (!comm) throw std::invalid_argument("--import-dsa-once needs the pair (--world 2)");
                // The relay rides the communicator's host path (its own control layer) inside import_state's replay:
                // between engine calls, so the transport is idle. Chunks fit the communicator's buffers.
                ops.relay_chunk = std::min<std::size_t>(comm->max_bytes(), std::size_t{32} << 20);
                ops.relay = [&comm](std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t seq) {
                    strix::dist::Tag tag;
                    tag.kind = static_cast<std::uint32_t>(strix::dist::TagKind::control);
                    tag.layer = 0x47440000U;  // "GD": import DSA relay
                    tag.request = seq;
                    comm->exchange_host(out, in, tag);
                };
            }
            std::printf("rank %u: import receiver on %s (node identity %s%s)\n", rank, ep.c_str(), node.c_str(),
                        import_dsa_once ? ", DSA once: rank 0 relays the DSA components" : "");
        }
        ops.policy.spec_arbiter = eff.spec_arbiter;
        ops.context.assign(opt.slots, {});

        // RTX import settings every rank must share: a mismatch refuses at hello, before serving.
        if (!import_listen.empty()) {
            hello.import_flags = 1U | (import_dsa_once ? 2U : 0U) | (import_index_tail ? 4U : 0U);
            hello.import_wire = gi::wire_version(import_dsa_once, import_index_tail);
            hello.import_model_hash = gs::attested_model_hash(import_model_sha);  // canonical: the parsed 32 bytes
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::signal(SIGPIPE, SIG_IGN);
        // Score dumps reuse the final-logits buffer before the serving call returns.
        const char* score_last = ::strix::levers::raw("STRIX_GLM_PF_SCORE_LAST");
        const bool sampling_vote = (!score_last || !*score_last) && sv::pair_sampling_replays_seeds();
        ops.skip_unused_draft = strix::envcfg::flag("STRIX_GLM_SKIP_UNUSED_DRAFT", false, strix::EnvFlagMatch::exact);
        // Both ranks must agree before omitting the intermediate seed merge.
        if (ops.skip_unused_draft && comm)
            hello.identity_hash = gs::fnv1a64(std::string{"skip-unused-draft-v1"}, hello.identity_hash);
        // Retain target rows for replay if the cohort shrinks back into the speculation regime.
        const auto defer_regime = (sv::defer_wide_draft_context_enabled() || ops.skip_unused_draft)
                                      ? sv::lane_spec_regime_max_live() : 0U;
        if (!cohort_route && defer_regime != 0U) sv::report_draft_context({0U, 0U, "shared-cohort-required"});
        if (cohort_route) {
            // The shared multi-request decoder (CohortDecoder) over the GLM decoder adapter; on a pair rank 0 replicates
            // every backend call to rank 1 (ReplicatedCohort / follow_cohort): every engine call is collective.
            if (!import_listen.empty() || selftest > 0 || import_gate_on || serial)
                throw std::invalid_argument("--cohort does not support --import-listen, --selftest, "
                                            "--import-gate or --serial on this route");
            gs::CohortDecoderConfig cc;
            cc.slots = opt.slots;
            cc.capacity = opt.capacity;
            cc.mtp = g2_on;  // drafts need the multi-slot verify (Engine::verify_multi)
            cc.kmax = g2_on && lane_spec != sv::PairLaneSpec::plain ? eff.kmax : 0U;
            cc.lane_spec = lane_spec;
            cc.lane_spec_regime = !lane_spec_explicit;
            cc.sparse_drafts = sparse_g2;
            cc.batch_mtp = batch_mtp_catchup;
            const bool price_g2_seed = strix::envcfg::flag("STRIX_GLM_SERVE_G2_PRICE_SEED", true,
                                                         strix::EnvFlagMatch::exact);
            cc.draft_lookahead = cohort_draft_lookahead;
            cc.prefill_chunk = prefill_chunk;
            // Solo-prefill parity (strix/serve/solo_prefill.hpp): a prompt read while no other lane decodes runs in the
            // rank CLI's geometry; STRIX_SERVE_SOLO_WHOLE_PROMPT=0 restores one chunk per call for every prompt. The
            // follower cuts its calls by the same rule, so the pair hello carries the switch (a mismatch is refused).
            cc.solo_whole_prompt = strix::envcfg::flag("STRIX_SERVE_SOLO_WHOLE_PROMPT", true, strix::EnvFlagMatch::exact);
            cc.prefix_mode_key = strix::envcfg::flag("STRIX_GLM_PREFIX_MODE_KEY", false, strix::EnvFlagMatch::exact);
            cc.media = !vision_file.empty();
            if (comm) {
                if (cc.prefix_mode_key)
                    hello.identity_hash = gs::fnv1a64(gs::kWmmaPrefixVariant.data(), gs::kWmmaPrefixVariant.size(), hello.identity_hash);
                const auto solo_whole = static_cast<std::uint8_t>(cc.solo_whole_prompt ? 1U : 0U);
                hello.identity_hash = gs::fnv1a64(&solo_whole, sizeof solo_whole, hello.identity_hash);
            }
            if (defer_regime != 0U && comm)
                hello.identity_hash = gs::fnv1a64(&defer_regime, sizeof defer_regime, hello.identity_hash);
            cc.sampled_windows = ch.hello(hello, sampling_vote && cc.mtp && eff.sampled_mtp.on(),
                                          &ops.turbo_prefill_pair);
            cc.draft_context = sv::DraftContextPolicy::resolve(
                defer_regime, opt.world == 2U, cc.lane_spec == sv::PairLaneSpec::speculate &&
                    cc.lane_spec_regime && cc.kmax != 0U,
                cc.sampled_windows, cc.slots, cc.capacity, 4096U * sizeof(float));
            if (cc.draft_context.rows_per_slot != 0U) {
                const auto rows = std::size_t{cc.slots} * cc.draft_context.rows_per_slot;
                const bool local_ready = ops.draft_context_rows.reserve(rows, 4096U);
                const strix::dist::Tag tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4743U, 0U};
                if (!comm->agree_exchange(local_ready, 1U, 1U, tag)) {
                    ops.draft_context_rows.reset();
                    cc.draft_context = {0U, 0U, local_ready ? "peer-draft-context-capacity" : "draft-context-allocation"};
                }
            }
            if (defer_regime != 0U) sv::report_draft_context(cc.draft_context);
            // Rejection sampling can use different draws when the window shape changes.
            const bool rejection_windows = cc.sampled_windows &&
                sampler_options.acceptance == strix::SampledAcceptance::rejection;
            cc.price_seeded_drafts = price_g2_seed && cc.batch_mtp && cc.draft_context.rows_per_slot == 0U &&
                !rejection_windows;
            // Per-request lookup in the cohort (default ON when spec_arbiter && adaptive, matching Lead; set
            // STRIX_GLM_COHORT_LOOKUP=0 to disable): the CLI arbiter's context arm, bound to the shared cohort lane
            // drafter. Rank 0 owns the index; rank 1 replays the verified windows.
            const auto lookup_raw = strix::envcfg::text("STRIX_GLM_COHORT_LOOKUP");
            const auto lookup = gs::resolve_glm_cohort_lookup(
                lookup_raw, eff.spec_arbiter, eff.adaptive, cc.kmax, rejection_windows);
            strix::envcfg::record("STRIX_GLM_COHORT_LOOKUP", lookup_raw, lookup.enabled ? "1" : "0");
            cc.context_lookup = lookup.enabled;
            if (cc.context_lookup) std::fprintf(stderr, "glm cohort lookup: on\n");
            else if (lookup.asked && lookup.explicit_env)
                static_cast<void>(strix::profile::record_decline(
                    {"STRIX_GLM_COHORT_LOOKUP", "1", "0", strix::profile::DeclineOrigin::conflict, {},
                     !eff.spec_arbiter ? "STRIX_SPEC_ARBITER=0"
                     : !eff.adaptive ? "adaptive off"
                     : cc.kmax == 0U ? "no drafts"
                     : "rejection-sampled windows"},
                    std::cerr));
            ops.cohort_channel = &ch;
            if (cc.sampled_windows) {
                ops.cohort_scores.bind(comm.get(), eng.vocab_slice(), 4096U,
                    sv::device_sampled_windows_candidate(tier) && strix::device_token_sampling_enabled({}));
                ops.sampling_vocab = ops.cohort_scores.pitch();
            }
            cc.step_rows = eng.max_step_rows();
            cc.mtp_rows = ge::Engine::kMtpRows;
            auto local = gs::make_glm_cohort(ops, cc);
            // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
            const auto phase = sv::co_forward_phase_program(tier, {});
            local->set_phase_program(phase);
            sv::print_co_forward_receipt(stderr, "glm", phase, local->forward_prompt_rows().phase_programs);
            sv::ReplicaOptions replica;
            // commit is rank-local bookkeeping: its engine work (kept rows + drafter catch-up) is settled by the next
            // engine call, which both ranks make (rank 1 applies the commit record carried by that call's frame)
            replica.local_ops = true;
            replica.collective_reads = true;  // propose runs drafter forwards on both ranks
            replica.window_scores_on_lead = cc.sampled_windows;
            replica.lane_state_budget_bytes = prefix_cache_bytes;
            const bool gpu_direct = comm && comm->device_exchange();
            if (gpu_direct) replica.on_keepalive = [&ops] { ops.quiesce_idle(); };
            std::printf("rank %u: cohort route (shared decoder) slots %u kmax %u chunk %u mtp %d packed-mtp %s "
                        "solo-prefill=%s\n",
                        opt.rank, cc.slots, cc.kmax, cc.prefill_chunk, cc.mtp ? 1 : 0,
                        g2_on && cc.batch_mtp ? "on" : "off",
                        sv::SoloPrefill{cc.prefill_chunk, cc.capacity, cc.solo_whole_prompt}.binds()
                            ? "whole (CLI geometry while no other lane decodes; chunk only beside decoding lanes)"
                            : "chunked (every prompt in chunks)");
            if (cc.sampled_windows)
                std::printf("rank %u: GLM cohort sampling-v1 %s (%s)\n", opt.rank, eff.sampled_mtp.name(),
                            ops.cohort_device_sampling() ? "device candidate" : "host");
            if (wide_cohort)
                std::printf("rank %u: GLM lane-spec=%s round-rows=%u verify-pass-rows=%u\n", opt.rank,
                            sv::pair_lane_spec_name(lane_spec), local->rows_per_round(), local->rows_per_forward());
            if (opt.rank != 0) {
                if (!comm) throw std::logic_error("--cohort: rank 1 without a link");
                const auto rounds = sv::follow_cohort(*local, comm->transport(), replica);
                ops.report_packed_mtp();
                std::printf("rank %u: STOPPED after %llu cohort messages\n", opt.rank, static_cast<unsigned long long>(rounds));
                return 0;
            }
            std::unique_ptr<sv::ReplicatedCohort> pair;
            sv::CohortBackend* served = local.get();
            if (comm) {
                pair = std::make_unique<sv::ReplicatedCohort>(*local, comm->transport(), replica);
                served = pair.get();
            }
            const auto tokenizer = take_tokenizer();
            ops.sampling_vocab = tokenizer->vocab_size();
            sv::GenerationQueue queue(64);
            sv::CohortSessionHooks hooks;
            hooks.embed_rows = !vision_file.empty();
            // The call rows a prompt may run in before its regime is known: the solo (CLI) geometry when the
            // solo-prefill policy binds, which is the geometry that can admit the WMMA identity.
            const unsigned prepare_rows = sv::SoloPrefill{cc.prefill_chunk, cc.capacity, cc.solo_whole_prompt}.binds()
                ? 0U : cc.prefill_chunk;
            hooks.prepare = [&ops, enabled = cc.sampled_windows, sampler_options, prepare_rows, mode_key = cc.prefix_mode_key]
                (const sv::GenerationJob& job, sv::CohortRequest& req) {
                // Explicit arithmetic overrides stay cold. Profile selection predicts the lookup
                // mode only. The decoder reports the actual mode at capture after scheduling.
                if (strix::glm::pf::wmma_x::enabled()) {
                    req.reuse = req.retain = false;
                } else if (ops.select_turbo_prefill(job.prompt.size(), job.max_tokens, true,
                                                    gs::kPromptPrefillLanes, prepare_rows)) {
                    if (mode_key) req.prefill_variant = gs::kWmmaPrefixVariant;
                    else req.reuse = req.retain = false;
                }
                // Direct lane forks bypass the snapshot identity check.
                if (mode_key) req.fork_frontier.reset();
                if (job.embeds) {
                    req.reuse = req.retain = false;  // virtual handles belong to this media request only
                    ops.cohort_embeds[req.id] = job.embeds;
                }
                if (job.sampling.temperature == 0.0 && !job.sampling.history) return;
                if (!enabled) throw std::invalid_argument("temperature requires a GLM cohort with sampled G2 MTP");
                req.sampler_options = sampler_options;
            };
            hooks.withdraw = [&ops](std::uint64_t req_id) { ops.cohort_embeds.erase(req_id); };
            hooks.annotate = [&ops](const sv::GenerationJob&, const sv::CohortResult& result, sv::GenerationStats&) {
                ops.cohort_embeds.erase(result.id);
                if (result.lane < ops.cohort_slot_embeds.size()) ops.cohort_slot_embeds[result.lane].reset();
            };
            if (prefix_cache_bytes != 0U) {
                hooks.retention.identity = {std::to_string(hello.model_hash), std::to_string(hello.identity_hash),
                                             "glm-prompt-trunk-v1", 1U};  // the replica owns both rank shares
                hooks.retention.policy.max_bytes = prefix_cache_bytes;
                hooks.retention.policy.max_entries = 64U;
            }
            if (pair) {
                hooks.idle = [&pair, &ops, gpu_direct] {
                    pair->keepalive();
                    if (gpu_direct) ops.quiesce_idle();
                };
            }
            auto scheduling = gs::glm_cohort_scheduling(cc, short_first);
            if (cc.lane_spec == sv::PairLaneSpec::speculate) {
                std::string caps;
                for (const auto depth : scheduling.max_draft_by_live) {
                    if (!caps.empty()) caps += ',';
                    caps += std::to_string(depth);
                }
                std::printf("rank %u: G2 draft pricing requested=%s effective=%s depth-by-live=%s\n", opt.rank,
                            price_g2_seed ? "on" : "off",
                            cc.price_seeded_drafts ? "catch-up-seed" : "incumbent", caps.c_str());
            }
            // The shared policy groups short prompts whenever the loaded bootstrap offers the same bits as solo.
            scheduling.prompt_group = sv::PrefillGroupPolicy::from_env(
                [](const char* k) -> std::string {
                    const char* v = strix::envcfg::text(k);
                    return v ? std::string(v) : std::string();
                },
                scheduling.prompt_group.mode, scheduling.prompt_group.short_rows);
            std::printf("rank %u: %s", opt.rank, scheduling.prompt_group.describe().c_str());
            // STRIX_GLM_SERVE_COHORT_TRACE=1: one stderr line per scheduler step (diagnostic; no schedule or bits change)
            scheduling.trace_steps = strix::envcfg::flag("STRIX_GLM_SERVE_COHORT_TRACE", false, strix::EnvFlagMatch::exact);
            if (wide_cohort && scheduling.trace_steps)
                hooks.finished = [](const sv::GenerationJob& job, const sv::CohortResult& result) {
                    sv::trace_pair_lane_ids(job.prompt, result);
                };
            sv::CohortSession cohort(queue, *served, std::move(scheduling), std::move(hooks));
            std::unique_ptr<gs::VisionStack> cohort_vision;
            sv::ApiConfig config;
            if (comm) config.pair_transport = &comm->transport();
            if (!vision_file.empty()) {
                cohort_vision = gs::make_vision_stack(vision_file,
                    [&tokenizer](const std::string& text) { return tokenizer->encode(text, true); }, config.vision.media.limits);
                config.vision.adapters = {cohort_vision->bridge};
                config.vision.on_epoch = [](std::uint64_t) {};
            }
            config.model_id = model_id;
            config.default_max_tokens = max_tokens;
            config.http_slots = opt.slots;
            config.default_thinking = true;  // the GLM generation prompt ends inside <think>
            config.sampling_policy = cc.sampled_windows ? "sampling-v1" : "reject";
            config.chat_renderer = [](const sv::ChatTemplateInput& in) { return sv::render_glm_chat(in); };
            config.output_parser = [](const std::string& t, bool thinking, const sv::Json& tools) {
                return sv::parse_glm_output(t, thinking, tools);
            };
            config.tool_call_marker = sv::glm_tool_marker;
            config.stop_tokens.assign(sv::glm_stop_tokens.begin(), sv::glm_stop_tokens.end());
            config.engine_description = "GLM-5.3-Flash TP2 (" + std::to_string(opt.world) + " ranks), " +
                                        std::to_string(opt.slots) + " slots, shared multi-request decoder" +
                                        (cc.kmax != 0U ? ", MTP drafts in the batch" : "") +
                                        (cc.sampled_windows ? ", sampling-v1" : ", greedy, exact per request");
            if (!api_key_file.empty()) {
                auto key = file_text(api_key_file);
                while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
                if (key.empty()) throw std::invalid_argument("--api-key-file is empty");
                config.api_key = key;
            }
            cohort.configure_api(config);
            config.capabilities_extra = [existing = std::move(config.capabilities_extra), prefill_capabilities](sv::Json& out) {
                if (existing) existing(out);
                prefill_capabilities(out);
            };
            sv::ApiService api(config, tokenizer, queue, opt.capacity, cc.sampled_windows);
            std::atomic<bool> done{false};
            std::thread stopper;
            std::once_flag retire_once;
            // The queue closes once the run ended or a stop was requested; the stopper is retired before the listener stops.
            const auto retire_stopper = [&] {
                std::call_once(retire_once, [&] {
                    done.store(true);
                    if (stopper.joinable()) stopper.join();
                });
            };
            sv::NativeLoopService::Bindings bindings;
            bindings.handle = [&](const sv::HttpRequest& r, sv::HttpResponseWriter& w) { api.handle(r, w); };
            bindings.configure = [&](sv::HttpServerConfig& hc) {
                if (host_given) hc.bind_address = host;
                if (port_given) hc.port = static_cast<std::uint16_t>(port);
            };
            bindings.listening = [&](const sv::HttpServerConfig& hc, std::uint16_t bound) {
                stopper = std::thread([&] {
                    while (!done.load() && !g_stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    queue.shutdown();
                });
                api.set_state("ready");
                std::printf("READY rank 0 http://%s:%u model %s slots %u context %llu route cohort\n", hc.bind_address.c_str(), bound,
                            model_id.c_str(), opt.slots, static_cast<unsigned long long>(opt.capacity));
            };
            bindings.shutdown = retire_stopper;
            bindings.failed = [&] {
                api.set_state("failed");
                retire_stopper();
            };
            sv::NativeLoopService service(cohort.runtime(), std::move(bindings));
            sv::HttpServerConfig serve_defaults;
            serve_defaults.bind_address = host;
            serve_defaults.port = static_cast<std::uint16_t>(port);
            try {
                sv::serve_native_loop(serve_defaults, service, scoped);
            } catch (...) {
                retire_stopper();
                throw;
            }
            retire_stopper();
            if (pair) pair->close();
            ops.report_packed_mtp();
            std::printf("rank 0: STOPPED (cohort route)\n");
            return 0;
        }
        if (opt.rank != 0) {
            std::printf("rank %u: following (model %016llx identity %016llx)\n", opt.rank,
                        static_cast<unsigned long long>(hello.model_hash), static_cast<unsigned long long>(hello.identity_hash));
            const strix::dist::PairAbortOnUnwind abort_on_failure(comm ? &comm->transport() : nullptr, opt.rank);
            gs::follow(ops, ch, hello, opt.slots, opt.capacity, sampling_vote, &ops.turbo_prefill_pair);
            std::printf("rank %u: STOPPED after %llu rounds\n", opt.rank, static_cast<unsigned long long>(ch.round()));
            return 0;
        }
        const bool sampling = ch.hello(hello, sampling_vote, &ops.turbo_prefill_pair);
        std::printf("rank 0: hello OK (model %016llx identity %016llx)\n", static_cast<unsigned long long>(hello.model_hash),
                    static_cast<unsigned long long>(hello.identity_hash));

        const auto tokenizer = take_tokenizer();
        ops.sampling_vocab = tokenizer->vocab_size();
        sv::GenerationQueue queue(64);
        gs::LeadConfig lc;
        lc.slots = opt.slots;
        lc.capacity = opt.capacity;
        lc.batch = !serial;
        lc.short_first = short_first;
        lc.prefix_cache_bytes = prefix_cache_bytes;
        lc.host_available = [] { return gs::prefix_memory_bytes(); };  // pressure rule: the store rule's margin
        lc.host_floor = ops.ram_margin;
        // Reply-end snapshots (opt-in, exactly "1"; plain decode only: refused under MTP). Rank 1 follows the lead.
        lc.prefix_reply_store = strix::envcfg::flag("STRIX_GLM_SERVE_REPLY_KEEP", false, strix::EnvFlagMatch::exact);
        // Root store at the system prompt (default on; "0" off). Rank 1 follows the lead.
        lc.prefix_root = strix::envcfg::flag("STRIX_GLM_SERVE_PREFIX_ROOT", true, strix::EnvFlagMatch::exact);
        lc.prefix_identity = gs::fnv1a64(&hello.model_hash, sizeof(hello.model_hash), hello.identity_hash);
        lc.prefill_chunk = prefill_chunk;
        lc.interleave = serve_prefill_interleave(prefill_mode, opt.max_rows, eng.prefill_pipeline());
        lc.prefill_chunk_cap = opt.max_rows;
        if (prefill_mode == "gemv") {
            // Request-fixed dense core (glm_pf_dense_policy.hpp pin_*): under FAST WMMA with the auto core, a chunk of a
            // prompt ends only where every row keeps the core the rank CLI gives it, whatever the traffic.
            const auto pin = strix::glm::pf::dense_policy::pin_shape(0, opt.max_rows, eng.prefill_pipeline(), strix::envcfg::text);
            if (pin.active) {
                lc.pin_chunk = [pin](std::size_t prompt, std::size_t done, std::size_t tokens) {
                    auto shape = pin; shape.prompt = prompt;
                    return strix::glm::pf::dense_policy::pin_chunk(shape, done, tokens);
                };
                lc.pin_admits = [pin](std::size_t prompt, std::size_t done, std::size_t end) {
                    auto shape = pin; shape.prompt = prompt;
                    return strix::glm::pf::dense_policy::pin_admits(shape, done, end);
                };
                lc.pin_root = [pin](std::size_t prompt, std::size_t done, std::size_t end) {
                    auto shape = pin; shape.prompt = prompt;
                    return strix::glm::pf::dense_policy::pin_root_admits(shape, done, end);
                };
            }
            if (opt.rank == 0)
                std::printf("rank 0 effective prefill-core-pin=%s (the dense core of a prompt row is the rank CLI's for that prompt: "
                            "chunk ends move to calls that keep it; max_rows=%u floor=%u rows)\n",
                            pin.active ? "on" : "off", opt.max_rows, pin.min_rows);
        }
        lc.prefill_timeline = static_cast<unsigned>(std::max(0, strix::envcfg::integer("STRIX_SERVE_PREFILL_TIMELINE", 0)));
        lc.prefill_chunk_mtp = prefill_chunk_mtp;
        lc.prefill_units_rows = opt.prefill_units && prefill_chunk_mtp ? opt.max_rows : 0U;  // max_rows after admission
        lc.prefill_units_layers = opt.layers;
        lc.prefill_units_even = eng.prefill_pieces_even();
        lc.prefill_units_admit = [&eng](std::uint64_t rows) { return eng.prefill_units_admit(rows); };
        lc.mtp = mtp_on;
        lc.sampling = sampling;
        lc.sampled_mtp = eff.sampled_mtp.on();  // the resolved row (rd::resolve_sampled_mtp), nothing else
        if (const char* decline = rd::sampled_mtp_decline(eff.sampled_mtp, mtp_on, sampling))
            (void)strix::profile::all_on::engaged("STRIX_GLM_SERVE_SAMPLED_MTP", false, decline, std::cerr);
        lc.sampler_options = sampler_options;
        lc.mtp_cycles = mtp_cycles;
        lc.g2 = g2_on;
        lc.g2_sparse = sparse_g2;
        lc.spec_lookup = eff.spec_arbiter && eff.adaptive;
        lc.kmax = eff.kmax;
        lc.heartbeat_seconds = heartbeat_ms / 1000.0;
        lc.quiesce_idle_transport = comm && comm->device_exchange();
        struct RtxState { std::mutex m; std::set<std::uint32_t> ids; std::string last_reply; };
        auto rtx_state = std::make_shared<RtxState>();  // failed RTX requests; the producer's last receipt (gate)
        // --selftest-prefix on the pair also digests every request's state after its prefill: warm (restored) vs
        // cleared-cache, per rank (Lead::digest_state splits the words per rank, so one node has no digest check).
        lc.state_digest = import_gate_on || (selftest_prefix && opt.world == 2);
        if (!rtx_prefill.empty()) {
            if (import_listen.empty() || import_peer.empty())
                throw std::invalid_argument("--rtx-prefill needs --import-listen (this rank) and --import-peer (rank 1's endpoint)");
            if (opt.world != 2) throw std::invalid_argument("--rtx-prefill needs --world 2 (the hand-off is the TP2 per-rank state)");
            const auto key = gi::read_key(import_key_file);
            static const char* hexd = "0123456789abcdef";
            std::string key_hex;
            for (const auto b : key) { key_hex += hexd[(static_cast<unsigned>(b) >> 4) & 15U]; key_hex += hexd[static_cast<unsigned>(b) & 15U]; }
            auto failed = rtx_state;
            const std::string rtx = rtx_prefill, ep0 = import_listen, ep1 = import_peer, node = import_node;
            // The RTX producer prefills and sends each rank its state (POST /v1/prefill, the hand-off of service.cpp);
            // it answers only after both ranks sealed, so the call runs off the lead's thread. Any non-200 marks the
            // import failed and the slot prefills itself at once.
            lc.rtx_prefill = [failed, rtx, ep0, ep1, node, key_hex, dsa_once = import_dsa_once,
                              index_tail = import_index_tail](std::span<const std::uint32_t> prompt, std::uint32_t iid) {
                std::string body = "{\"tokens\":[";
                for (std::size_t i = 0; i < prompt.size(); ++i) body += (i ? "," : "") + std::to_string(prompt[i]);
                body += "],\"identity\":\"glm-pf-rtx-native-v1\",\"handoff\":{\"rank0\":\"" + ep0 + "\",\"rank1\":\"" + ep1 + "\",\"key\":\"" +
                        key_hex + "\",\"node_identity\":\"" + node + "\"" + (dsa_once ? ",\"dsa_once\":true" : "") +
                        (index_tail ? ",\"index_tail\":true" : "") + "}}";
                std::thread([failed, rtx, body, iid] {
                    int status = 0;
                    std::string reply;
                    try { status = http_post(rtx, "/v1/prefill", body, 600, &reply); } catch (...) {}
                    {
                        std::lock_guard<std::mutex> l(failed->m);
                        failed->last_reply = reply;
                    }
                    if (status != 200) {
                        std::fprintf(stderr, "import %u: RTX /v1/prefill answered %d; falling back to the pair prefill\n", iid, status);
                        std::lock_guard<std::mutex> l(failed->m);
                        failed->ids.insert(iid);
                    }
                }).detach();
                return true;
            };
            lc.rtx_failed = [failed](std::uint32_t iid) { std::lock_guard<std::mutex> l(failed->m); return failed->ids.count(iid) != 0; };
            lc.import_min_tokens = import_min_tokens;
            lc.import_timeout_s = import_timeout_s;
            lc.import_dsa_once = import_dsa_once;
            std::printf("rank 0: RTX prefill route via %s for prompts >= %llu tokens\n", rtx.c_str(),
                        static_cast<unsigned long long>(import_min_tokens));
        }
        auto lead = sv::measure_startup("session_prefix_setup", [&] {
            return gs::Lead<EngineOps>(ops, ch, queue, lc, g_stop);
        });
        if (selftest > 0) lead.set_trace(true);

        if (import_gate_on) {
            // Import gate: per prompt file (raw little-endian u32 token ids), per decode mode (plain; MTP when on), arm A
            // through the RTX import and arm B with its own prefill, one at a time. I1: A's tokens == B's. I0: right after
            // each arm's prefill both ranks digest the slot's state (per component); A == B on each rank.
            std::vector<std::string> files;
            for (std::size_t a = 0, b; a <= import_gate.size(); a = b + 1) {
                b = import_gate.find(',', a);
                if (b == std::string::npos) b = import_gate.size();
                if (b > a) files.push_back(import_gate.substr(a, b - a));
            }
            if (files.empty()) return import_gate_empty(import_gate);  // a suite of zero prompts qualifies nothing
            bool all_equal = true, gate_covered = true;
            unsigned gate_arms = 0;  // completed, covered A/B arm pairs (the verdict needs at least one)
            std::string driver_error;
            auto fnv_tokens = [](const std::vector<std::uint32_t>& t) { return gs::fnv1a64(t.data(), t.size() * 4); };
            auto print_coverage = [](const std::string& f, bool mtp, bool covered, const std::string& route_a, const std::string& fallback_a,
                                     std::uint64_t imported_a, std::size_t want, const std::string& route_b) {
                std::printf("import-gate %s %s coverage %s (arm A route %s fallback %s imported %llu of %zu, arm B route %s)\n",
                            f.c_str(), mtp ? "mtp" : "plain", covered ? "OK" : "FAIL", route_a.c_str(), fallback_a.c_str(),
                            static_cast<unsigned long long>(imported_a), want, route_b.c_str());
            };
            std::thread driver([&] {
                try {
                    for (const auto& f : files) {
                        std::ifstream in(f, std::ios::binary);
                        if (!in) throw std::runtime_error("--import-gate: cannot open " + f);
                        std::string raw((std::istreambuf_iterator<char>(in)), {});
                        if (raw.size() % 4 != 0 || raw.size() < 8) throw std::runtime_error("--import-gate: " + f + " is not u32 tokens");
                        std::vector<std::uint32_t> prompt(raw.size() / 4);
                        std::memcpy(prompt.data(), raw.data(), raw.size());
                        if (prompt.size() + import_gate_tokens + 1 >= opt.capacity)
                            throw std::runtime_error("--import-gate: " + f + " + tokens does not fit --capacity");
                        if (prompt.size() < lc.import_min_tokens)
                            throw std::runtime_error("--import-gate: " + f + " is shorter than --import-min-tokens");
                        std::vector<bool> modes{false};
                        if (mtp_on) modes.push_back(true);
                        for (const bool mtp : modes) {
                            lead.set_mtp(mtp);
                            struct Arm {
                                std::vector<std::uint32_t> tokens;
                                std::vector<std::uint32_t> d0, d1;
                                std::uint64_t frontier = 0;
                            } arm[2];
                            std::string arm_route[2] = {"-", "-"}, arm_fallback[2] = {"-", "-"};
                            std::uint64_t arm_imported[2] = {0, 0};
                            bool arm_ok[2] = {false, false};
                            for (int k = 0; k < 2; ++k) {
                                const bool routed = k == 0;
                                lead.set_route(routed);
                                {
                                    std::lock_guard<std::mutex> l(rtx_state->m);
                                    rtx_state->last_reply.clear();
                                }
                                (void)lead.take_digests();
                                sv::GenerationJob j;
                                j.prompt = prompt;
                                j.max_tokens = import_gate_tokens;
                                auto t = queue.submit(std::move(j));
                                bool done = false;
                                while (!done) {
                                    auto g = t->wait(std::chrono::milliseconds(200), done);
                                    arm[k].tokens.insert(arm[k].tokens.end(), g.begin(), g.end());
                                }
                                const auto st = t->stats();
                                for (auto& d : lead.take_digests()) {
                                    arm[k].d0 = std::move(d.rank0);
                                    arm[k].d1 = std::move(d.rank1);
                                    arm[k].frontier = d.frontier;
                                }
                                std::string route = "{}";
                                for (const auto& [name, value] : st.engine_extra)
                                    if (name == "prefill_route") route = value;
                                const auto rj = sv::parse_json(route);
                                auto num = [](const sv::Json& o, const char* key) {
                                    const auto* v = o.is_object() ? o.find(key) : nullptr;
                                    return v && v->is_number() ? v->as_double() : -1.0;
                                };
                                auto str = [](const sv::Json& o, const char* key) {
                                    const auto* v = o.is_object() ? o.find(key) : nullptr;
                                    return v && v->is_string() ? v->as_string() : std::string("-");
                                };
                                arm_route[k] = str(rj, "route");
                                arm_fallback[k] = str(rj, "fallback");
                                arm_imported[k] = st.imported_tokens;
                                arm_ok[k] = st.error_code.empty() && st.finish != "cancelled" && st.finish != "error";
                                const auto& tk = arm[k].tokens;
                                std::string first8;
                                for (std::size_t i = 0; i < tk.size() && i < 8; ++i) first8 += (i ? "," : "") + std::to_string(tk[i]);
                                const double tps = st.decode_ms > 0 && tk.size() > 1 ? 1000.0 * static_cast<double>(tk.size() - 1) / st.decode_ms : 0.0;
                                std::printf("import-gate %s %s arm %s (%s): route %s fallback %s, tokens %zu fnv64 %016llx first8 [%s], "
                                            "TTFT %.1f ms, decode %.2f tok/s\n",
                                            f.c_str(), mtp ? "mtp" : "plain", routed ? "A" : "B", routed ? "rtx import" : "own prefill",
                                            str(rj, "route").c_str(), str(rj, "fallback").c_str(), tk.size(),
                                            static_cast<unsigned long long>(fnv_tokens(tk)), first8.c_str(), st.prefill_ms, tps);
                                if (str(rj, "route") == "rtx") {
                                    std::string reply;
                                    {
                                        std::lock_guard<std::mutex> l(rtx_state->m);
                                        reply = rtx_state->last_reply;
                                    }
                                    sv::Json pj;
                                    try { pj = sv::parse_json(reply); } catch (...) {}
                                    const double prod = num(pj, "producer_ms"), total = num(pj, "total_ms");
                                    std::printf("import-gate   TTFT split: announce->listening %.1f ms, rtx prefill %.1f ms, transfer tail %.1f ms "
                                                "(staged both %.1f ms after the request), restore %.1f ms, last-token prefill %.1f ms (rank 0), "
                                                "commit round %.1f ms, wire %.0f bytes\n",
                                                num(rj, "listen_ms"), prod, prod >= 0 && total >= 0 ? total - prod : -1.0, num(rj, "staged_ms"),
                                                ops.last_restore_ms, ops.last_token_ms, num(rj, "commit_ms"), num(pj, "wire_bytes"));
                                } else {
                                    std::printf("import-gate   TTFT split: own prefill %.1f ms\n", st.prefill_ms);
                                }
                            }
                            // Coverage: arm A must really have imported (RTX route, no fallback, every prompt token but the
                            // last restored, the request completed); otherwise A == B would only compare two own prefills.
                            const bool covered = arm_route[0] == "rtx" && arm_fallback[0] == "-" &&
                                                 arm_imported[0] == prompt.size() - 1 && arm_ok[0] && !arm[0].tokens.empty() &&
                                                 arm_route[1] != "rtx" && arm_ok[1] && !arm[1].tokens.empty();
                            print_coverage(f, mtp, covered, arm_route[0], arm_fallback[0], arm_imported[0], prompt.size() - 1, arm_route[1]);
                            gate_covered = gate_covered && covered;
                            if (covered) ++gate_arms;
                            const bool i1 = arm[0].tokens == arm[1].tokens && !arm[0].tokens.empty();
                            std::printf("import-gate %s %s I1 %s\n", f.c_str(), mtp ? "mtp" : "plain", i1 ? "EQUAL" : "DIFF");
                            // I0: per rank, A's components vs B's
                            const auto comps = [&] {
                                std::size_t total = 0;
                                for (std::size_t i = 2; i + 1 < arm[1].d0.size(); i += 4)
                                    total += static_cast<std::size_t>(arm[1].d0[i]) | (static_cast<std::size_t>(arm[1].d0[i + 1]) << 32);
                                const auto shard = eng.kv_shard_enabled() ? std::optional<unsigned>{0} : std::nullopt;
                                auto c = gs::state_digest_components(total, opt.world, arm[1].frontier, shard, opt.mtp);
                                if (c.empty()) c.push_back({"all", total, false});
                                return c;
                            }();
                            bool i0 = true;
                            for (int r = 0; r < 2; ++r) {
                                const auto& a = r == 0 ? arm[0].d0 : arm[0].d1;
                                const auto& b = r == 0 ? arm[1].d0 : arm[1].d1;
                                std::string first = "none";
                                unsigned ndiff = 0, mtp_diff = 0;
                                const bool shape = !a.empty() && a.size() == b.size() && a.size() == comps.size() * 4 &&
                                                   arm[0].frontier == arm[1].frontier;
                                for (std::size_t c = 0; shape && c < comps.size(); ++c) {
                                    const auto o = static_cast<std::ptrdiff_t>(4 * c);
                                    if (std::equal(a.begin() + o, a.begin() + o + 4, b.begin() + o)) continue;
                                    // a plain own prefill does not write the MTP layer: compared, reported, not gating
                                    if (comps[c].mtp && !mtp) {
                                        ++mtp_diff;
                                        continue;
                                    }
                                    if (ndiff++ == 0) first = comps[c].name;
                                }
                                const bool eq = shape && ndiff == 0;
                                i0 = i0 && eq;
                                std::printf("import-gate %s %s I0 rank %d: %s (%zu components, frontier %llu, %u differ, first %s%s)\n",
                                            f.c_str(), mtp ? "mtp" : "plain", r, eq ? "EQUAL" : "DIFF", comps.size(),
                                            static_cast<unsigned long long>(arm[0].frontier), ndiff, shape ? first.c_str() : "digest shape mismatch",
                                            mtp_diff ? (", MTP layer differs: " + std::to_string(mtp_diff) + " components, not gating in plain mode").c_str() : "");
                            }
                            std::printf("import-gate %s %s I0 %s\n", f.c_str(), mtp ? "mtp" : "plain", i0 ? "EQUAL" : "DIFF");
                            all_equal = all_equal && i0 && i1;
                        }
                    }
                } catch (const std::exception& e) {
                    driver_error = e.what();
                    all_equal = false;
                }
                g_stop.store(true);
            });
            try {
                lead.loop();
            } catch (...) {
                queue.shutdown();
                driver.join();
                throw;
            }
            queue.shutdown();
            driver.join();
            if (!driver_error.empty()) std::printf("import-gate error: %s\n", driver_error.c_str());
            // FAIL (exit 4) whenever an arm A did not import: equality alone is not a qualification of the import.
            const bool pass = gate_covered && gate_arms > 0 && driver_error.empty();
            std::printf("rank 0: import-gate %s, coverage %s, verdict %s, STOPPED\n", all_equal ? "EQUAL" : "DIFF",
                        gate_covered ? "OK" : "FAIL", !pass ? "FAIL" : all_equal ? "PASS" : "DIFF");
            return !pass ? 4 : all_equal ? 0 : 3;
        }

        if (selftest > 0) {
            const auto prompts = selftest_prompts(*tokenizer, selftest);
            gs::SelftestResult result;
            std::string driver_error;
            std::thread driver([&] {
                try {
                    gs::SelftestHooks hooks;
                    if (mtp_on) hooks.set_mtp = [&lead](bool on) { lead.set_mtp(on); };
                    if (g2_on) hooks.set_g2 = [&lead](bool on) { lead.set_g2(on); };
                    hooks.take_trace = [&lead] { return lead.take_trace(); };
                    hooks.set_prefill_chunk = [&lead](unsigned c) { lead.set_prefill_chunk(c); };
                    hooks.progress = [&lead] { return lead.progress(); };
                    hooks.prefill_chunk = prefill_chunk;
                    hooks.extra_chunks = {256U};
                    hooks.skip_basic = selftest_skip_basic;
                    // interleave levels: up to 4 multi-chunk prompts (batched mode, chunking on, room in the context)
                    const std::uint64_t room = opt.capacity > selftest_tokens + 64U ? opt.capacity - selftest_tokens - 64U : 0U;
                    const std::size_t long_tokens = static_cast<std::size_t>(std::min<std::uint64_t>(selftest_long, room));
                    if (!serial && prefill_chunk > 0 && selftest_long > 0 && long_tokens > prefill_chunk)
                        hooks.long_prompts = selftest_long_prompts(*tokenizer, std::min(4U, opt.slots), long_tokens);
                    for (const auto& lp : hooks.long_prompts)
                        if (lp.size() + selftest_tokens >= opt.capacity) throw std::runtime_error("selftest: long prompt does not fit");
                    if (!hooks.long_prompts.empty())
                        std::printf("selftest long prompts: %zu x ~%zu tokens (chunk %u)\n", hooks.long_prompts.size(),
                                    hooks.long_prompts[0].size(), prefill_chunk);
                    if (selftest_prefix) {
                        // --selftest-prefix-long L: multi-chunk first turns (L tokens each) so the timing lines measure a real restore.
                        const auto prefix_prompts =
                            selftest_prefix_long > 0 ? selftest_long_prompts(*tokenizer, std::min(selftest, opt.slots), selftest_prefix_long) : prompts;
                        // Per request: both ranks' component digests (Ops::state_digest), MTP layer marked from the
                        // rank-0 layout. Both ranks have the same component order, even with DSA sharding.
                        const auto shard = eng.kv_shard_enabled() ? std::optional<unsigned>{0} : std::nullopt;
                        const auto take = [&lead, world = opt.world, shard, mtp_loaded = opt.mtp] {
                            std::vector<gs::SelftestDigest> d;
                            for (auto& g : lead.take_digests()) {
                                std::size_t total = 0;
                                for (std::size_t w = 2; w + 1 < g.rank0.size(); w += 4)
                                    total += static_cast<std::size_t>(g.rank0[w] | (std::uint64_t{g.rank0[w + 1]} << 32));
                                std::vector<bool> mtp;
                                for (const auto& c : gs::state_digest_components(total, world, g.frontier, shard, mtp_loaded))
                                    mtp.push_back(c.mtp);
                                if (mtp.size() != g.rank0.size() / 4) mtp.clear();
                                d.push_back({g.key, g.frontier, std::move(g.rank0), std::move(g.rank1), std::move(mtp)});
                            }
                            return d;
                        };
                        result.exact = gs::run_prefix_selftest(queue, prefix_prompts, selftest_tokens, gs::default_stop_ids(), tokenizer->encode("\nPlease continue briefly.", false),
                            [&lead] { lead.clear_prefix_cache(); }, [&lead] { return lead.stats().prefix_hits; },
                            [](const std::string& line) { std::printf("%s\n", line.c_str()); }, lc.prefix_reply_store && !lc.mtp,
                            lc.state_digest ? std::function<std::vector<gs::SelftestDigest>()>(take) : nullptr);
                    } else result = gs::run_selftest(queue, prompts, selftest_tokens, gs::default_stop_ids(), serial ? 1U : opt.slots,
                                              [](const std::string& line) { std::printf("%s\n", line.c_str()); }, hooks);
                } catch (const std::exception& e) {
                    driver_error = e.what();
                    result.exact = false;
                }
                g_stop.store(true);
            });
            try {
                lead.loop();
            } catch (...) {
                queue.shutdown();
                driver.join();
                throw;
            }
            queue.shutdown();
            driver.join();
            if (!driver_error.empty()) std::printf("selftest error: %s\n", driver_error.c_str());
            if (g_signal.load() != 0) std::printf("selftest interrupted by signal %d\n", g_signal.load());
            const auto st = lead.stats();
            std::printf("selftest engine: steps %llu rows %llu (R1..8: %llu %llu %llu %llu %llu %llu %llu %llu) gap steps %llu, "
                        "prefills %llu (%llu tokens in %llu calls, %.2f s), step time %.2f s, rounds %llu\n",
                        static_cast<unsigned long long>(st.steps), static_cast<unsigned long long>(st.rows),
                        static_cast<unsigned long long>(st.rows_hist[1]), static_cast<unsigned long long>(st.rows_hist[2]),
                        static_cast<unsigned long long>(st.rows_hist[3]), static_cast<unsigned long long>(st.rows_hist[4]),
                        static_cast<unsigned long long>(st.rows_hist[5]), static_cast<unsigned long long>(st.rows_hist[6]),
                        static_cast<unsigned long long>(st.rows_hist[7]), static_cast<unsigned long long>(st.rows_hist[8]),
                        static_cast<unsigned long long>(st.gap_steps), static_cast<unsigned long long>(st.prefills),
                        static_cast<unsigned long long>(st.prefill_tokens), static_cast<unsigned long long>(st.prefill_chunks),
                        st.prefill_seconds, st.step_seconds,
                        static_cast<unsigned long long>(st.rounds));
            std::printf("selftest c1-mtp: %s, bootstraps %llu, enters %llu, leaves %llu, rounds %llu, tokens %llu in %.2f s (%.2f tok/s on "
                        "the MTP path)\n", mtp_on ? "on" : "off", static_cast<unsigned long long>(st.mtp_bootstraps),
                        static_cast<unsigned long long>(st.mtp_enters), static_cast<unsigned long long>(st.mtp_leaves),
                        static_cast<unsigned long long>(st.mtp_rounds), static_cast<unsigned long long>(st.mtp_tokens), st.mtp_seconds,
                        st.mtp_seconds > 0 ? static_cast<double>(st.mtp_tokens) / st.mtp_seconds : 0.0);
            std::printf("selftest g2: %s, cycles %llu rows %llu (%.2f rows/cycle, %llu windows), drafts %llu accepted %llu, drafter "
                        "extension calls %llu, tokens %llu in %.2f s (%.2f tok/s on the batched-spec path), handover plain steps "
                        "%llu, re-seeds %llu\n",
                        g2_on ? "on" : "off", static_cast<unsigned long long>(st.g2_cycles), static_cast<unsigned long long>(st.g2_rows),
                        st.g2_cycles ? static_cast<double>(st.g2_rows) / static_cast<double>(st.g2_cycles) : 0.0,
                        static_cast<unsigned long long>(st.g2_windows), static_cast<unsigned long long>(st.g2_drafts),
                        static_cast<unsigned long long>(st.g2_accepted), static_cast<unsigned long long>(st.g2_draft_calls),
                        static_cast<unsigned long long>(st.g2_tokens), st.g2_seconds,
                        st.g2_seconds > 0 ? static_cast<double>(st.g2_tokens) / st.g2_seconds : 0.0,
                        static_cast<unsigned long long>(st.g2_plain), static_cast<unsigned long long>(st.g2_reseeds));
            std::printf("rank 0: selftest %s, STOPPED\n", result.exact ? "EXACT" : "FAIL");
            return result.exact ? 0 : 3;
        }

        // --vision: declared before `config` and `api`, which refer to it; destroyed after them.
        std::unique_ptr<gs::VisionStack> vision_stack;
        sv::ApiConfig config;
        if (comm) config.pair_transport = &comm->transport();
        if (!vision_file.empty()) {
            strix::vision::DeviceTowerFactory device_tower;
#if defined(STRIX_GLM_VISION_HIP)
            device_tower = strix::vision::make_hip_tower;
#endif
            vision_stack = gs::make_vision_stack(vision_file, [&tokenizer](const std::string& text) { return tokenizer->encode(text, true); },
                                                 config.vision.media.limits, vision_tower_request, device_tower);
            config.vision.adapters = {vision_stack->bridge};
            config.vision.on_epoch = [&lead](std::uint64_t) { lead.clear_prefix_cache(); };
            std::fprintf(stderr, "strix serve: image input on, tower on the %s: %s, arithmetic %s (vision %s)\n",
                         vision_stack->tower.device ? "device" : "host CPU", vision_stack->tower.reason.c_str(),
                         vision_stack->encoder->arithmetic(), vision_stack->adapter->identity().c_str());
        }
        config.model_id = model_id;
        config.default_max_tokens = max_tokens;
        config.http_slots = serial ? 1U : opt.slots;
        if (deployment.plan) {
            config.deployment.deployment_json = [p = deployment.plan] { return p->to_json(); };
            config.deployment.deployment_id = [p = deployment.plan] { return p->hash(); };
        }
        config.deployment.capacity_provider = [&lead, &queue, slots = config.http_slots] {
            const auto q = queue.snapshot();
            return sv::ServeCapacity{slots, lead.stats().active, std::nullopt, q.queued};
        };
        {
            // Replica router admission: the pair hello's own identity (model pack metadata hash and the hash of the
            // resolved configuration both ranks agree on), so two workers admit each other only on equal routes.
            char weights[17], levers[24];
            std::snprintf(weights, sizeof weights, "%016llx", static_cast<unsigned long long>(hello.model_hash));
            std::snprintf(levers, sizeof levers, "cfg=%016llx", static_cast<unsigned long long>(hello.identity_hash));
            sv::bind_worker_execution_identity(config.deployment, "glm", weights,
                eff.product ? strix::profile::name(eff.product->profile) : "default", levers);
        }
        config.default_thinking = true;  // the GLM generation prompt ends inside <think>
        config.sampling_policy = lead.supports_sampling() ? "sampling-v1" : "reject";
        config.prepare_job = [](const sv::HttpRequest&, const sv::Json& body, sv::GenerationJob& job) {
            const auto* session = body.find("session");
            if (job.sampling.temperature > 0.0 && session && !session->is_null())
                throw sv::RequestFieldError("temperature", "sessions require greedy selection");
        };
        config.chat_renderer = [](const sv::ChatTemplateInput& in) { return sv::render_glm_chat(in); };
        config.output_parser = [](const std::string& t, bool thinking, const sv::Json& tools) { return sv::parse_glm_output(t, thinking, tools); };
        config.tool_call_marker = sv::glm_tool_marker;
        config.stop_tokens.assign(sv::glm_stop_tokens.begin(), sv::glm_stop_tokens.end());
        config.engine_description = "GLM-5.3-Flash TP2 (" + std::to_string(opt.world) + " ranks), " + std::to_string(opt.slots) +
                                    " slots, " + (serial ? "serial" : "batched") + " decode" +
                                    (mtp_on ? ", MTP self-speculation at C1" : "") +
                                    (g2_on ? " and in the batch" : "") + ", greedy, exact per request" +
                                    (lead.supports_sampling() ? (lc.sampled_mtp && mtp_on ? (lc.sampler_options.acceptance == strix::SampledAcceptance::coupled
                                                                 ? "; sampling-v1 through MTP at C1 (coupled, tokens of plain sampling)"
                                                                 : "; sampling-v1 through MTP at C1 (rejection, exact in distribution)")
                                                              : "; sampling-v1 uses plain decode") : "") +
                                    (rtx_prefill.empty() ? std::string()
                                                         : std::string("; prompts of >= ") + std::to_string(import_min_tokens) +
                                                               " tokens may take the RTX prefill route (FAST identity glm-pf-rtx-native-v1, wire v" +
                                                               std::to_string(gi::wire_version(import_dsa_once, import_index_tail)) + ", not bitwise the pair's own prefill; "
                                                               "each response's prefill_route names its route)");
        if (!api_key_file.empty()) {
            auto key = file_text(api_key_file);
            while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
            if (key.empty()) throw std::invalid_argument("--api-key-file is empty");
            config.api_key = key;
        }
        config.capabilities_extra = prefill_capabilities;
        config.status_extra = [&lead, &opt, serial](sv::Json& status) {
            const auto st = lead.stats();
            sv::Json g = sv::Json::object();
            g.set("slots", sv::Json(static_cast<std::uint64_t>(opt.slots)));
            g.set("batch", sv::Json(!serial));
            g.set("active", sv::Json(st.active));
            g.set("steps", sv::Json(st.steps));
            g.set("gap_steps", sv::Json(st.gap_steps));
            status.set("glm_serve", std::move(g));
        };
        config.metrics_extra = [&lead, prefix_cache_bytes]() {
            const auto st = lead.stats();
            std::ostringstream m;
            auto counter = [&](const char* name, const char* help, auto v) {
                m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << " counter\n" << name << ' ' << v << '\n';
            };
            counter("strix_glm_serve_steps_total", "Decode steps (one Engine::step for every decoding request).", st.steps);
            counter("strix_glm_serve_rows_total", "Rows of the decode steps.", st.rows);
            counter("strix_glm_serve_gap_steps_total", "Steps whose slots were not consecutive (per-row KDA path).", st.gap_steps);
            counter("strix_glm_serve_prefills_total", "Prompt prefills (each stalls decode for its duration).", st.prefills);
            counter("strix_glm_serve_prefill_tokens_total", "Prompt tokens prefilled.", st.prefill_tokens);
            counter("strix_glm_serve_prefill_seconds_total", "Wall time of the prefills.", st.prefill_seconds);
            counter("strix_glm_serve_step_seconds_total", "Wall time of the decode steps.", st.step_seconds);
            counter("strix_glm_serve_control_rounds_total", "Control rounds with rank 1.", st.rounds);
            counter("strix_glm_serve_mtp_rounds_total", "C1 MTP control rounds (verify cycles of the only request).", st.mtp_rounds);
            counter("strix_glm_serve_mtp_tokens_total", "Tokens emitted on the C1 MTP path.", st.mtp_tokens);
            counter("strix_glm_serve_mtp_seconds_total", "Wall time on the C1 MTP path.", st.mtp_seconds);
            counter("strix_glm_serve_mtp_enters_total", "Entries into the MTP path from plain steps.", st.mtp_enters);
            counter("strix_glm_serve_mtp_bootstraps_total", "Entries into the MTP path seeded by the request's own MTP prefill.",
                    st.mtp_bootstraps);
            counter("strix_glm_serve_mtp_leaves_total", "Exits from the MTP path (decoder closed at a cycle boundary).", st.mtp_leaves);
            counter("strix_glm_serve_g2_cycles_total", "Batched self-speculation cycles (one multi-slot verify each).", st.g2_cycles);
            counter("strix_glm_serve_g2_rows_total", "Rows of the batched self-speculation verifies.", st.g2_rows);
            counter("strix_glm_serve_g2_drafts_total", "Drafts verified in batched self-speculation.", st.g2_drafts);
            counter("strix_glm_serve_g2_accepted_total", "Drafts accepted in batched self-speculation.", st.g2_accepted);
            counter("strix_glm_serve_g2_lookup_drafts_total", "Lookup drafts verified in batched self-speculation.", st.g2_lookup_drafts);
            counter("strix_glm_serve_g2_lookup_accepted_total", "Lookup drafts accepted in batched self-speculation.", st.g2_lookup_accepted);
            if (prefix_cache_bytes) {
                counter("strix_glm_serve_prefix_hits_total", "Prefix cache hits.", st.prefix_hits);
                counter("strix_glm_serve_prefix_misses_total", "Prefix cache misses.", st.prefix_misses);
                counter("strix_glm_serve_prefix_stores_total", "Paired prefix stores.", st.prefix_stores);
                counter("strix_glm_serve_prefix_refused_total", "Paired prefix stores refused (reason on stderr).", st.prefix_refused);
                counter("strix_glm_serve_prefix_root_stores_total", "Paired root stores at the system prompt (in prefix_stores).",
                        st.prefix_root_stores);
                counter("strix_glm_serve_prefix_root_refused_total", "Paired root stores refused (in prefix_refused).",
                        st.prefix_root_refused);
                counter("strix_glm_serve_prefix_evictions_total", "Prefix LRU evictions.", st.prefix_evictions);
                m << "# TYPE strix_glm_serve_prefix_bytes gauge\nstrix_glm_serve_prefix_bytes " << st.prefix_bytes << '\n';
            }
            counter("strix_glm_serve_imports_total", "Prompts restored from the RTX prefill state (per request: strix.prefill_route).", st.imports);
            counter("strix_glm_serve_import_fallbacks_total", "RTX imports abandoned for the pair's own prefill.", st.import_fallbacks);
            counter("strix_glm_serve_imported_tokens_total", "Prompt tokens restored from the RTX prefill state.", st.imported_tokens);
            counter("strix_glm_serve_import_wait_seconds_total", "Announce to both ranks staged, imported prompts.", st.import_wait_seconds);
            m << "# HELP strix_glm_serve_active Requests holding a slot.\n# TYPE strix_glm_serve_active gauge\nstrix_glm_serve_active "
              << st.active << '\n';
            return m.str();
        };
        sv::ApiService api(config, tokenizer, queue, opt.capacity, lead.supports_sampling());
        // A failed control turn is noticed by the channel inside the turn (before the runtime unwinds it). The teardown
        // runs once, ahead of the listener stop (Bindings.shutdown), so the failed health answer can still be served.
        std::exception_ptr lead_failure;
        std::once_flag teardown_once;
        const auto teardown_failed = [&] {
            std::call_once(teardown_once, [&] {
                if (comm) comm->transport().abort_pair({opt.rank, strix::pair::FailureReason::worker}, "GLM leader failed");
                api.set_state("failed");
                queue.shutdown();
                api.wait_for_failed_health(std::chrono::seconds(2));
            });
        };
        sv::NativeLoopService::Bindings bindings;
        bindings.handle = [&](const sv::HttpRequest& r, sv::HttpResponseWriter& w) { api.handle(r, w); };
        bindings.configure = [&](sv::HttpServerConfig& hc) {
            if (host_given) hc.bind_address = host;
            if (port_given) hc.port = static_cast<std::uint16_t>(port);
        };
        bindings.listening = [&](const sv::HttpServerConfig& hc, std::uint16_t bound) {
            api.set_state("ready");
            std::printf("READY rank 0 http://%s:%u model %s slots %u context %llu batch %s short-first %s\n", hc.bind_address.c_str(), bound, model_id.c_str(),
                        opt.slots, static_cast<unsigned long long>(opt.capacity), serial ? "serial" : "on", short_first ? "on" : "off");
            lead.begin_serving();
        };
        bindings.shutdown = [&] {
            if (turn_failed.load() || lead.failing()) teardown_failed();
            queue.shutdown();
        };
        bindings.failed = teardown_failed;
        sv::NativeLoopService service(lead.runtime(), std::move(bindings));
        sv::HttpServerConfig serve_defaults;
        serve_defaults.bind_address = host;
        serve_defaults.port = static_cast<std::uint16_t>(port);
        try {
            sv::serve_native_loop(serve_defaults, service, scoped);
        } catch (...) {
            lead_failure = std::current_exception();
        }
        if (lead_failure) teardown_failed();
        queue.shutdown();
        if (lead_failure) std::rethrow_exception(lead_failure);
        std::printf("rank 0: STOPPED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-glm5-serve error: %s\n", e.what());
        return 2;
    }
}

// Engine row of the shared serve shell: the same entry strix-glm5-serve runs, hosted under the shell's lifecycle.
void strix::glm::serve::install_session_service(strix::serve::ServiceFactories& factories) {
    factories.install("glm5", strix::serve::native_entry_factory("strix-glm5-serve", run_serve, {}, strix::SampledAcceptance::rejection));
}
