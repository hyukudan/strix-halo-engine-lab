#include "strix/serve/pair_sampling.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/route_receipt.hpp"
#include "core/trellis_tile_policy.hpp"
#include "strix/prefill_headless.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/env_flags.hpp"
#include "strix/dist/open_transport.hpp"
// strix-minimax-rank: one rank of the MiniMax M3.1 Flash TP2 engine (both ranks run the same command line).
// The DS bench roles in one binary: teacher-forced gates, single-user sessions (TTFT, prefill tok/s, decode tok/s) and
// batched decode N = 1..8 with the per-row "batch == alone" check.
//
// usage: strix-minimax-rank MODEL_DIR RANK TRANSPORT OUT_DIR [options]
//   TRANSPORT: usb4-auto | usb4gpu (DS production: GPU-direct streams + host path, size routes) | tcp-listen:PORT |
//              tcp-connect:HOST:PORT
//   STRIX_MM_STAGING=fused: exchanged partials written / read in the communicator's pinned buffers (host-path routes)
// STRIX_MM_PFX=off|load|on (default on): prefill exchange module (src/minimax/pfx) constructed
//                                  and switched off (load) / on; STRIX_MM_PF_INTERLEAVE (default on; =0 serial, =comm
//                                  communicator even with the module on) interleaves the max_rows chunks of a prompt;
//                                  STRIX_MM_STATE_FNV=0 skips the state hash prints
//   --gate ORACLE_DIR --gate-layers N [--gold DIR]  residual after layer N-1 over ORACLE_DIR/tokens.u32 (G4 smoke form:
//                                                     same fnv as strix-hip-minimax-g4; metrics vs DIR/h{N-1}.f32)
//   --tf ORACLE_DIR [--tf-write]                     full teacher-forced logits of ORACLE_DIR/rows.u32 (G4 form): fnv,
//                                                     top-1 vs the real next token; --tf-write saves logits_pair.f32
//   --session NAME:PROMPT.u32:STEPS                  prefill + STEPS greedy decode steps (repeatable)
//   --timing-profile NAME:PROMPT.u32:STEPS           the same with synchronised per-phase times (slower); the old
//                                                    spelling --profile NAME:PROMPT.u32:STEPS stays accepted (notice)
//   --profile default|fast|quality|turbo             product profile (strix-minimax-serve takes the same switch)
//   --turbo-weights native|onfly|converted           TURBO weight source (+ --turbo-weight-bits, --turbo-weights-pack)
//   --batch PROMPT.u32:STEPS:N1,N2,...               batched decode (rows = prefixes of the prompt), checked vs alone
//   --verify-trace NAME:PROMPT.u32:REPS:R1,R2,...    verify-shaped steps (one slot, R rows) timed by R (xfer on/off
//                                                     ABA) + per-phase GPU trace and distinct routed experts per layer
//   --ab FLAG:PROMPT.u32:BLOCK                       ABA x3 of a runtime flag (staging | shared | attn | linears | xfer | attnpf | index | idxdec | idxattn | idxconc | xbwait | xbinplace | xbboth | xbprep | xbfold | xbpub | xbwarm | xbwarmo | moegrid | moepipe | xbilp | xbset | pfx | pfil | pfxip | pfattn4 | pfmsa | pfheadless | pfdensemlp | pfmsarework | mtfit | core8 | pfpipe | pfpair | pftails | pftab | pfgufuse | pfrouter | pfrouterrows | core8v2 | pfidxconc | pfkvtile | pftiled | pfidx | pftxuc | pfall | pfi4): TTFT and decode blocks
//                                                    (pfidxconc: 0 vs STRIX_MM_AB_IDXCONC=1|2, default 2; 7 hashed prefills)
//                                                    (pfkvtile: STRIX_MM_AB_KVTILE=A,B, or B for off vs B; default off,auto; 7 hashed prefills)
//                                                    (pftxuc: PFX copy-to-host-coherent vs producer-to-uncached TX; 7 hashed prefills)
//   --sel-check PROMPT.u32:K:N[:v]               selection-once check: decode logits with STRIX_MM_SELECT_ONCE off / on bitwise equal at >= 16K (STRIX_MM_SEL_CHECK_LEN)
//   --xb-check PROMPT.u32:K:N[:v]                exchange boundary check: decode logits of the 4 (wait, inplace) configurations bitwise == 00 (N slots, or :v one N-row verify window)
//                                                    (pfgufuse: single-split gate/up fusion off/on; 7 prefills with state and final-row hashes)
//                                                    (pftails: MoE tail classes on the caller's stream vs beside MT8 on a side stream; 7 hashed prefills)
//                                                    (pfgpre: token-major MoE gather serial vs prefetched pairs; 7 hashed prefills)
//                                                    (pfpair: paired MT8 PIPE bands off vs auto (calls >= 2048 rows); 7 hashed prefills)
//                                                    (pftab: pinned prefill MoE tables off/on; 7 prefills with state and final-row hashes)
//                                                    (mtfit: v4 row tiles, off/on; 7 prefills with state and final-row hashes)
//                                                    (pfpipe: production vs STRIX_MM_AB_PIPE=1|2, default 2; 7 hashed prefills)
//                                                    (core8: v4 MT8, 0 vs STRIX_MM_AB_CORE8, default 1; forces mtfit; 7 hashed prefills)
//   --spec NAME:PROMPT.u32:STEPS:POLICY              speculative decode with the DSpark draft (POLICY fixed:K | auto);
//                                                     auto: structural-v1 admission, prose stays plain; --dspark-prior unqualified-v1 restores plain; auto:legacy restores the former controller
//                                                     tokens compared with the --session of the same NAME (exactness)
//   --dspark DIR                                     draft checkpoint (default MODEL_DIR/dspark)
//   --dspark-exl3 DIR                                draft linears from an EXL3 requant (strix-trellis gemv), rest from --dspark
//   --dspark-head DIR (repeatable)                   draft-only head: EXL3 requant of the lm_head (ref/quant_head.py); the target's
//                                                    head stays for decode / verify (STRIX_MM_DRAFT_HEAD=lib|sched|sched:V;
//                                                    STRIX_MM_DRAFT_HEAD_AB: per prompt the spec runs rotate target,
//                                                    head 0, head 1, ...; otherwise the last one attached)
//   --decode-check PROMPT.u32:K                      decode steps (true tokens) vs teacher-forced logits, last K rows
//   --decode-dump PROMPT.u32:K                       K true-token decode steps, raw FP32 logits per rank
//                                                     STRIX_MM_QUALITY_OUT selects the output prefix
//   --deadline SECONDS                               skip later parts once rank 0 has run this long
//   --slots S --capacity C --max-rows R              engine sizes (defaults 8 / 8256 / 4096)
//   --unit-chunks N                                  prefill unit cap in chunks (0 = STRIX_MM_PF_GROUP, 1 = chunk-serial)
// --offload NAME:PROMPT.u32:STEPS RTX-prefill reference form: prefill rows
//                                                     [0, P-1), export this rank's state rows to
//                                                     OUT_DIR/state-NAME-rank<r>.bin, then the last prompt row as a decode
//                                                     step + STEPS greedy steps
//   --offload-import NAME:PROMPT.u32:STATE_PREFIX:STEPS  the same from STATE_PREFIX-rank<r>.bin (an RTX PRO prefill)
//                                                     instead of the local prefill; tokens compared with --offload NAME
//   --offload-listen NAME:PROMPT.u32:PORT:STEPS:COUNT  live hand-off from mm-rtx-prefill --send: rank r listens on
//                                                     PORT + r; per request the layers arrive as they finish and are
//                                                     imported at once; rank 0 returns the last row's token to the
//                                                     sender (its TTFT clock); repeated COUNT times (one connection each)
//   --layercut-listen NAME:PROMPT.u32:PORT:STEPS:COUNT --cut K [--cut-block C] [--cut-act relay|direct]
//   --cut-relay HOST:PORT (rank 0) / --cut-relay-listen PORT (rank 1): activation-only relay
#include "strix/dist/gpu_direct.hpp"
#include "strix/minimax/engine.hpp"
#include "strix/minimax/model_assets.hpp"
#include "../src/minimax/model_graph.hpp"
#include "minimax/engine/mm_common.hpp"
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/serve/minimax_dspark_policy.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "xport/borrowed_transport.hpp"
#include "strix/bp_codec.hpp"
#include "strix/pair/state_relay.hpp"
#include "strix/pair/state_commit.hpp"
#include "strix/handoff_transaction.hpp"
#include "strix/minimax_layercut.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <limits>
#include <climits>
#include "minimax/moe/mmx_prefill.hpp"
#include "minimax/xfer/minimax_xfer.hpp"
#include "minimax/pfx/pf_startup.hpp"
#include "minimax/attn/msa_select_dump.hpp"
#include "hip_minimax_dspark.hpp"
#include "minimax/dspark/minimax_auto.hpp"
#include "minimax/serve/minimax_tokenizer.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "minimax/serve/minimax_device_draft.hpp"
#include "minimax/serve/minimax_speculation.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "markov_cand.hpp"
#include "minimax/dspark/markov_form.hpp"
#include "minimax/session/runtime.hpp"
#include "strix/minimax/session_startup.hpp"
#include "minimax_ngram.hpp"
#include "strix/levers.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mm = strix::minimax::engine;
namespace kv_tile = strix::core::trellis_tile;
namespace ds = strix::minimax::dspark;
namespace ms = strix::minimax::serve;
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr std::size_t kHidden = 6144, kVocab = 200064;

std::uint64_t fnv(const void* p, std::size_t bytes, std::uint64_t h = 14695981039346656037ULL) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

std::vector<std::uint32_t> read_u32(const std::string& path);
class RankSampler;
std::vector<double> decode_session_tail(mm::Engine& eng, std::span<const std::uint32_t> prompt, int steps,
                                        bool speculate, ds::DeviceDrafter* drafter, std::vector<std::uint32_t>& gen,
                                        RankSampler* sampler = nullptr);
#include "minimax_layercut.inc"

// The transport shared in turn by the communicator and the exchange module (shared exchange form).
using Borrowed = strix::xport::BorrowedTransport<
    strix::xport::BorrowedAbort::forward, strix::xport::BorrowedState::base_default>;

std::vector<std::uint32_t> read_u32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("read " + path);
    std::vector<std::uint32_t> v(static_cast<std::size_t>(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    return v;
}
std::vector<float> read_f32(const std::string& path, std::size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
    if (!f) throw std::runtime_error("read " + path);
    return v;
}

struct Metrics {
    double rel_l2, tok_p50, tok_p99, tok_max;
};
Metrics compare(const std::vector<float>& a, const std::vector<float>& ref, std::size_t t, std::size_t d) {  // as G4
    double num = 0, den = 0;
    std::vector<double> tok(t);
    for (std::size_t i = 0; i < t; ++i) {
        double n2 = 0, d2 = 0;
        for (std::size_t j = 0; j < d; ++j) {
            const double x = a[i * d + j], r = ref[i * d + j];
            n2 += (x - r) * (x - r);
            d2 += r * r;
        }
        num += n2;
        den += d2;
        tok[i] = std::sqrt(n2 / std::max(d2, 1e-300));
    }
    std::sort(tok.begin(), tok.end());
    return {std::sqrt(num / den), (tok[(t - 1) / 2] + tok[t / 2]) / 2.0, tok[std::min(t - 1, t * 99 / 100)], tok[t - 1]};
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

// Synchronised per-phase times between two snapshots of the engine's cumulative profile, divided by `per` and scaled
// by `scale` (prefill: s per prompt; decode: ms per token).
void print_profile(const mm::Engine& eng, const char* what, const mm::Profile& a, const mm::Profile& b, double per, double scale,
                   const char* unit) {
    if (b.ffn == a.ffn) return;  // profiling was off
    auto d = [&](double mm::Profile::*f) { return (b.*f - a.*f) / per * scale; };
    const double total = d(&mm::Profile::embed) + d(&mm::Profile::attn_proj) + d(&mm::Profile::msa) + d(&mm::Profile::o_proj) +
                         d(&mm::Profile::exchange) + d(&mm::Profile::ffn) + d(&mm::Profile::route_host) + d(&mm::Profile::head);
    const double total2 = total + d(&mm::Profile::post) + d(&mm::Profile::dense);
    std::printf("rank %u profile %s (%s): embed %.3f attn_proj %.3f msa %.3f o_proj %.3f exchange %.3f post %.3f ffn(moe) %.3f "
                "dense %.3f route_host %.3f head %.3f | sum %.3f\n", eng.rank(), what, unit, d(&mm::Profile::embed),
                d(&mm::Profile::attn_proj), d(&mm::Profile::msa), d(&mm::Profile::o_proj), d(&mm::Profile::exchange),
                d(&mm::Profile::post), d(&mm::Profile::ffn), d(&mm::Profile::dense), d(&mm::Profile::route_host),
                d(&mm::Profile::head), total2);
    std::uint64_t pairs = 0;
    for (std::size_t i = 0; i < 8; ++i) pairs += b.rows_per_expert[i] - a.rows_per_expert[i];
    if (pairs != 0) {
        static const char* const kB[8] = {"0", "1-8", "9-16", "17-32", "33-64", "65-128", "129-256", ">256"};
        std::printf("rank %u profile %s: (MoE layer, expert) pairs by routed rows:", eng.rank(), what);
        for (std::size_t i = 0; i < 8; ++i)
            std::printf(" %s:%llu", kB[i], static_cast<unsigned long long>(b.rows_per_expert[i] - a.rows_per_expert[i]));
        std::printf("\n");
    }
}

// Set when an A/B run's arms differ (tokens, state or final rows): the process exits 4.
bool g_exact_fail = false;
// The prefill exchange module of this process (stats prints), or null.
strix::minimax::pfx::Exchanger* g_pfx = nullptr;
bool state_fnv_on() {
    const char* v = ::strix::levers::raw("STRIX_MM_STATE_FNV");
    return v == nullptr || v[0] != '0';
}

class RankSampler {
public:
    RankSampler(mm::Engine& engine, const strix::TokenSamplingPolicy& policy, std::size_t vocabulary)
        : engine_(engine), vocabulary_(vocabulary) {
        if (engine_.rank() == 0U)
            sampler_.emplace(policy, strix::TokenSamplerOptions{.acceptance = strix::SampledAcceptance::coupled});
    }

    void select(std::vector<std::uint32_t>& picks, std::span<const std::uint32_t> drafts, std::uint64_t position) {
        const auto local = engine_.last_logits(picks.size());
        const std::size_t width = engine_.vocab_range().second;
        constexpr std::size_t follower_width = mm::detail::kVocab - mm::detail::kVocabPad;
        std::vector<strix::TokenDraft> proposals(drafts.size());
        for (std::size_t i = 0; i < drafts.size(); ++i) {
            proposals[i].position = position + i;
            proposals[i].token = drafts[i];
        }
        const auto exchange = [&](auto send, auto receive) {
            engine_.exchange_bytes(send.data(), receive.data(), send.size_bytes());
        };
        const auto sampled = strix::serve::decide_pair_window(engine_.rank() == 0U, follower_width,
            vocabulary_, sampler_ ? &*sampler_ : nullptr, position, proposals,
            static_cast<std::uint32_t>(picks.size()), {},
            [&](std::size_t row) { return std::span(local).subspan(row * width, width); }, exchange, exchange);
        std::ranges::copy(sampled.tokens, picks.begin());
    }

private:
    mm::Engine& engine_;
    std::size_t vocabulary_;
    std::optional<strix::TokenSampler> sampler_;
};

// Prefill then `steps` decode steps in slot 0. The first generated ID comes from prefill.
class RankSessionTarget final : public strix::spec::VerifyTarget {
public:
    RankSessionTarget(mm::Engine& engine, ds::DeviceDrafter* drafter, std::uint64_t position,
                      std::vector<std::uint32_t>& output, RankSampler* sampler)
        : engine_(engine), drafter_(drafter), position_(position), output_(output), sampler_(sampler) {}

    [[nodiscard]] std::uint32_t anchor() const { return output_.back(); }
    [[nodiscard]] std::uint64_t position() const { return position_; }

    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        std::array<mm::Row, ds::block + 1> buffer{};
        if (tokens.empty() || tokens.size() > buffer.size() || !pending_.empty())
            throw std::logic_error("rank session: invalid verify window");
        auto rows = std::span(buffer).first(tokens.size());
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = {0, tokens[i], position_ + i};
        greedy = engine_.step(rows);
        if (sampler_) sampler_->select(greedy, tokens.subspan(1), position_ + 1U);
        pending_ = greedy;
        input_ = rows.front();
    }
    void commit(std::uint32_t k) override {
        if (k == 0 || k > pending_.size())
            throw std::logic_error("rank session: invalid commit");
        if (drafter_) ms::append_draft_taps(*drafter_, input_, engine_.last_taps(), k, true);
        position_ += k;
        output_.insert(output_.end(), pending_.begin(), pending_.begin() + k);
        pending_.clear();
    }

private:
    mm::Engine& engine_;
    ds::DeviceDrafter* drafter_;
    std::uint64_t position_;
    std::vector<std::uint32_t>& output_;
    RankSampler* sampler_;
    mm::Row input_{};
    std::vector<std::uint32_t> pending_;
};

void shared_session_decode(mm::Engine& eng, ds::DeviceDrafter* drafter, std::span<const std::uint32_t> prompt,
                           std::uint32_t steps, std::vector<std::uint32_t>& gen, std::vector<double>& dt,
                           RankSampler* sampler, bool speculate) try {
    namespace pair = strix::spec::pair_round;
    RankSessionTarget target(eng, drafter, prompt.size(), gen, sampler);
    const pair::Exchange wire = [&](const std::uint8_t* out, std::uint8_t* in) {
        eng.exchange_bytes(out, in, pair::kMessageBytes);
    };
    const auto position = [&] { return target.position(); };
    ms::BlockChain chain([&](std::uint32_t, std::uint64_t, std::uint32_t k, std::vector<std::uint32_t>& out) {
        const auto ids = ms::draft_block(eng, *drafter, 0, target.anchor(), target.position(), k);
        out.assign(ids.begin(), ids.begin() + k);
    });
    if (eng.rank() != 0) {
        const auto begin = Clock::now();
        const auto result = pair::pair_follow(target, wire, position, drafter ? &chain : nullptr);
        if (result.committed != steps) throw std::logic_error("rank session: unexpected continuation length");
        dt.assign(steps, secs(begin, Clock::now()) / steps);
        return;
    }
    pair::PairVerifyLeader lead(target, wire, position);
    constexpr std::uint32_t rows_max = static_cast<std::uint32_t>(ms::draft_data::block) + 1;
    ms::SpecLane speculator(ms::spec_lane_config(rows_max, speculate && ms::draft_data::lookup,
                                                static_cast<std::uint32_t>(ms::draft_data::lookup_tokens)),
                            drafter ? &lead.chain(chain) : nullptr);
    speculator.start(prompt, target.anchor());
    std::uint32_t drafted = 0, accepted = 0, copied = 0, copy_accepted = 0;
    for (auto remaining = steps; remaining != 0;) {
        const auto begin = Clock::now();
        const auto pos = target.position();
        const auto tokens = speculator.prepare({remaining, rows_max, pos},
                                                drafter && pos + ds::block + 1 < eng.capacity());
        std::vector<std::uint32_t> greedy, emitted;
        const auto verify_begin = Clock::now();
        lead.verify(tokens, greedy);
        const auto record = speculator.finish(greedy, {}, secs(verify_begin, Clock::now()) * 1000.0, emitted);
        lead.commit(record.accepted + 1);
        dt.insert(dt.end(), record.emitted, secs(begin, Clock::now()) / record.emitted);
        remaining -= record.emitted;
        if (record.source == strix::spec::Source::model) {
            drafted += record.proposed;
            accepted += record.accepted;
        } else if (record.source == strix::spec::Source::lookup) {
            copied += record.proposed;
            copy_accepted += record.accepted;
        }
    }
    lead.finish();
    std::printf("rank 0 speculation: block %u/%u accepted, lookup %u/%u accepted, switches %llu\n",
                accepted, drafted, copy_accepted, copied,
                static_cast<unsigned long long>(speculator.selector().switches()));
} catch (...) {
    eng.abort("rank session: speculation failure");
    throw;
}

std::vector<double> decode_session_tail(mm::Engine& eng, std::span<const std::uint32_t> prompt, int steps,
                                        bool speculate, ds::DeviceDrafter* drafter, std::vector<std::uint32_t>& gen,
                                        RankSampler* sampler) {
    std::vector<double> dt;
    if (steps <= 0) return dt;
    if (prompt.size() > eng.capacity() || static_cast<std::uint64_t>(steps) > eng.capacity() - prompt.size())
        throw std::invalid_argument("rank session: continuation exceeds capacity");
    const auto begin = Clock::now();
    if (speculate || sampler) {
        shared_session_decode(eng, drafter, prompt, static_cast<std::uint32_t>(steps), gen, dt, sampler, speculate);
    } else {
        for (int s = 0; s < steps; ++s) {
            const auto t0 = Clock::now();
            const mm::Row row{0, gen.back(), prompt.size() + gen.size() - 1};
            gen.push_back(eng.step({&row, 1})[0]);
            dt.push_back(secs(t0, Clock::now()));
        }
    }
    const auto wall = secs(begin, Clock::now());
    std::printf("rank %u decode: %d tokens %.3f s %.2f tok/s\n", eng.rank(), steps, wall, steps / wall);
    return dt;
}

std::vector<std::uint32_t> session(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, int steps,
                                   const std::string& out_dir, bool speculate = false,
                                   ds::DeviceDrafter* drafter = nullptr,
                                   const strix::TokenSamplingPolicy& sampling = {}, std::size_t sampling_vocab = 0U) {
    if (steps < 0 || prompt.empty() || prompt.size() > eng.capacity() ||
        static_cast<std::uint64_t>(steps) > eng.capacity() - prompt.size())
        throw std::invalid_argument("rank session: prompt or steps exceed capacity");
    eng.set_taps(drafter != nullptr);
    if (drafter) {
        drafter->reset_context(0);
        eng.set_prefill_tap_sink([drafter](const float* taps, std::size_t n, std::uint32_t slot, std::uint64_t pos) {
            drafter->append(slot, taps, n, pos, nullptr);
        });
    }
    const auto st0 = eng.comm_stats();
    const mm::Profile pf0 = eng.profile();
    const auto t0 = Clock::now();
    // STRIX_MM_QUALITY_SELECT=1 with STRIX_MM_QUALITY_OUT=PREFIX: the block ids every sparse prefill batch selected,
    // as PREFIX-<name>-sel-r<rank>.u32 (msa_select_dump.hpp; synchronizes each batch: quality runs only).
    const char* const qsel = ::strix::levers::raw("STRIX_MM_QUALITY_SELECT");
    const char* const qsel_out = ::strix::levers::raw("STRIX_MM_QUALITY_OUT");
    const bool sel_dump = qsel != nullptr && std::strcmp(qsel, "1") == 0 && qsel_out != nullptr && *qsel_out != '\0';
    if (sel_dump)
        strix::minimax::msa::fused::set_select_dump(
            (std::string(qsel_out) + "-" + name + "-sel-r" + std::to_string(eng.rank()) + ".u32").c_str());
    std::vector<std::uint32_t> gen{eng.prefill(0, prompt, 0)};
    std::optional<RankSampler> sampler;
    if (strix::token_sampling_enabled(sampling)) {
        sampler.emplace(eng, sampling, sampling_vocab);
        sampler->select(gen, {}, prompt.size());
    }
    if (drafter) eng.set_prefill_tap_sink({});
    if (sel_dump) strix::minimax::msa::fused::set_select_dump(nullptr);
    const double ttft = secs(t0, Clock::now());
    const mm::Profile pf1 = eng.profile();
    const auto st1 = eng.comm_stats();
    std::printf("rank %u %s: prompt %zu tokens, TTFT %.3f s, prefill %.1f tok/s (exchange %.3f s, %llu exchanges)\n", eng.rank(),
                name.c_str(), prompt.size(), ttft, static_cast<double>(prompt.size()) / ttft, st1.seconds - st0.seconds,
                static_cast<unsigned long long>(st1.exchanges - st0.exchanges));
    std::printf("rank %u %s: communicator split (s): stage %.3f wire %.3f check %.3f overlap %.3f finish_wait %.3f\n", eng.rank(),
                name.c_str(), st1.stage - st0.stage, st1.wire - st0.wire, st1.check - st0.check, st1.overlap - st0.overlap,
                st1.finish_wait - st0.finish_wait);
    if (g_pfx != nullptr) {
        static strix::minimax::pfx::Stats last{};
        const auto px = g_pfx->stats();
        std::printf("rank %u %s: prefill module (cumulative delta): %llu exchanges, %.1f MB, producer_wait %.3f s, wire %.3f s, tail %.3f s\n",
                    eng.rank(), name.c_str(), static_cast<unsigned long long>(px.exchanges - last.exchanges),
                    static_cast<double>(px.bytes - last.bytes) / 1e6, px.producer_wait - last.producer_wait, px.wire - last.wire,
                    px.tail - last.tail);
        last = px;
    }
    // STRIX_MM_QUALITY_OUT=PREFIX: the prefill's head logits (this rank's vocabulary slice) and its last final normed row
    // as raw FP32 files PREFIX-<name>-{logits,row}-r<rank>.f32 (quality comparisons between payload formats).
    if (const char* qo = ::strix::levers::raw("STRIX_MM_QUALITY_OUT"); qo != nullptr && *qo != '\0') {
        const auto lg = eng.last_logits(1);
        const auto rows = eng.prefill_out_rows();
        const std::string base = std::string(qo) + "-" + name + "-";
        const auto put = [&](const std::string& what, const float* p, std::size_t n) {
            std::ofstream f(base + what + "-r" + std::to_string(eng.rank()) + ".f32", std::ios::binary);
            f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n * sizeof(float)));
            if (!f) throw std::runtime_error("STRIX_MM_QUALITY_OUT: cannot write " + base + what);
        };
        put("logits", lg.data(), lg.size());
        if (rows.size() >= kHidden) put("row", rows.data() + rows.size() - kHidden, kHidden);
        // STRIX_MM_QUALITY_ROWS=N (default 0): also the head logits of the last N prompt positions (this rank's slice,
        // [N][slice]) as PREFIX-<name>-tf-r<rank>.f32, for teacher-forced per-token KL / NLL / top-1 (mq.py).
        if (const char* qr = ::strix::levers::raw("STRIX_MM_QUALITY_ROWS"); qr != nullptr && *qr != '\0') {
            const auto tf = eng.prefill_out_logits(std::stoul(qr));
            put("tf", tf.data(), tf.size());
        }
    }
    if (state_fnv_on())
        std::printf("rank %u %s: state fnv %016llx (slot 0, %zu positions, K/V/index key, 60 layers), final rows fnv %016llx\n",

                    eng.rank(), name.c_str(), static_cast<unsigned long long>(eng.state_fnv(0, prompt.size())), prompt.size(),
                    static_cast<unsigned long long>(eng.prefill_out_fnv()));
    std::fflush(stdout);
    const auto dt = decode_session_tail(eng, prompt, steps, speculate, drafter, gen, sampler ? &*sampler : nullptr);
    if (drafter) eng.set_taps(false);
    const auto st2 = eng.comm_stats();
    if (steps > 0) {
        const std::size_t from = std::min<std::size_t>(15, dt.size() - 1);
        const std::vector<double> tail(dt.begin() + static_cast<long>(from), dt.end());
        const double med = median(tail);
        std::printf("rank %u %s: decode %d steps at ctx %zu: median(steps %zu-%d) %.2f ms/token = %.2f tok/s; mean %.2f ms; "
                    "min %.2f max %.2f; exchange %.2f ms/token (%llu exchanges/token)\n",
                    eng.rank(), name.c_str(), steps, prompt.size(), from + 1, steps, med * 1e3, 1.0 / med,
                    std::accumulate(dt.begin(), dt.end(), 0.0) / steps * 1e3, *std::min_element(tail.begin(), tail.end()) * 1e3,
                    *std::max_element(tail.begin(), tail.end()) * 1e3, (st2.seconds - st1.seconds) / steps * 1e3,
                    static_cast<unsigned long long>((st2.exchanges - st1.exchanges) / static_cast<std::uint64_t>(steps)));
    }
    std::printf("rank %u %s: tokens fnv %016llx ids:", eng.rank(), name.c_str(), static_cast<unsigned long long>(fnv(gen.data(), gen.size() * 4)));
    for (auto t : gen) std::printf(" %u", t);
    std::printf("\n");
    print_profile(eng, (name + " prefill").c_str(), pf0, pf1, 1.0, 1.0, "s per prompt");
    if (steps > 0) print_profile(eng, (name + " decode").c_str(), pf1, eng.profile(), steps, 1e3, "ms per token");
    std::fflush(stdout);
    std::ofstream o(out_dir + "/gen-" + name + "-rank" + std::to_string(eng.rank()) + ".u32", std::ios::binary);
    o.write(reinterpret_cast<const char*>(gen.data()), static_cast<std::streamsize>(gen.size() * 4));
    return gen;
}

// RTX-prefill hand-off form: rows [0, P-1) come from the local prefill (and are exported) or from
// an imported state blob (Engine::export_rows layout); the last prompt row runs as a decode step, then `steps` greedy
// steps. Returns the generated ids (first = the last row's token). The time to first token covers prefill or import +
// the last row.
std::vector<std::uint32_t> offload_session(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, int steps,
                                           const std::string& out_dir, const std::string& import_prefix, bool speculate) {
    if (prompt.size() < 2) throw std::invalid_argument("offload: prompt needs >= 2 tokens");
    const std::size_t rows = prompt.size() - 1;
    std::vector<std::uint8_t> blob(rows * mm::Engine::kStateRowBytes);
    const std::string rk = "-rank" + std::to_string(eng.rank()) + ".bin";
    double t_load = 0;
    if (!import_prefix.empty()) {
        std::ifstream f(import_prefix + rk, std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(blob.size())))
            throw std::runtime_error("offload: cannot read " + import_prefix + rk);
    }
    (void)eng.agree(0);
    const auto t0 = Clock::now();
    if (import_prefix.empty()) {
        (void)eng.prefill(0, std::span<const std::uint32_t>(prompt.data(), rows), 0);
        t_load = secs(t0, Clock::now());
        eng.export_rows(0, 0, rows, blob.data());
    } else {
        eng.import_rows(0, 0, rows, blob.data());
        t_load = secs(t0, Clock::now());
    }
    const auto t1 = Clock::now();
    const mm::Row last{0, prompt.back(), rows};
    std::vector<std::uint32_t> gen{eng.step({&last, 1})[0]};
    const double t_last = secs(t1, Clock::now());
    (void)decode_session_tail(eng, prompt, steps, speculate, nullptr, gen);
    std::printf("rank %u offload%s %s: prompt %zu tokens, %s %.3f s, last row %.3f s, state %.1f MB fnv %016llx; tokens fnv %016llx ids:",
                eng.rank(), import_prefix.empty() ? "" : "-import", name.c_str(), prompt.size(), import_prefix.empty() ? "prefill" : "import",
                t_load, t_last, static_cast<double>(blob.size()) / 1e6, static_cast<unsigned long long>(fnv(blob.data(), blob.size())),
                static_cast<unsigned long long>(fnv(gen.data(), gen.size() * 4)));
    for (auto t : gen) std::printf(" %u", t);
    std::printf("\n");
    std::fflush(stdout);
    if (import_prefix.empty()) {
        std::ofstream o(out_dir + "/state-" + name + rk, std::ios::binary);
        o.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    std::ofstream o(out_dir + "/gen-offload" + (import_prefix.empty() ? "" : "-import") + "-" + name + rk.substr(0, rk.size() - 4) + ".u32",
                    std::ios::binary);
    o.write(reinterpret_cast<const char*>(gen.data()), static_cast<std::streamsize>(gen.size() * 4));
    return gen;
}

// Live hand-off receiver: one TCP connection per request from mm-rtx-prefill --send. Frames:
// {u32 magic 'MMRX', u32 layer, u64 rows, u64 bytes} + bytes (one layer's state block, Engine::import_layer layout);
// layer 0xffffffff = end of the prompt; magic 'MMRB': the bytes are one bp-v1 frame of the block (lossless, XXH64 per
// block, decoded on a worker pool). Rank 0 answers with the last row's token (u32). Returns the generated ids.
void read_full(int fd, void* p, std::size_t n) {
    auto* b = static_cast<std::uint8_t*>(p);
    while (n) {
        const ssize_t r = ::recv(fd, b, n, 0);
        if (r <= 0) throw std::runtime_error("offload-listen: connection closed");
        b += r;
        n -= static_cast<std::size_t>(r);
    }
}
int listen_on(std::uint16_t port) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(s, 4) != 0) throw std::runtime_error("offload-listen: bind/listen");
    return s;
}
// relay(local, remote, seq): one symmetric host exchange with the peer rank (remote empty = not wanted).
using RelayX = std::function<void(std::span<const std::byte>, std::span<std::byte>, std::uint64_t)>;

// Frames 'MMRX' / 'MMRB' carry the rank's whole K/V/IK block; with index keys once (strix/pair/state_owners.hpp, the
// producer's --ik-once) 'MMRI' / 'MMRJ': rank 0 gets the whole block and relays the IK part to rank 1 on the pair link
// (strix/pair/state_relay.hpp, hash checked), rank 1 gets the K/V head only. Both ranks agree on the mode at the first
// frame. The imported bytes are the same in both modes; "state digest" folds every imported block to show it.
std::vector<std::uint32_t> listen_session(mm::Engine& eng, int lfd, const std::string& name, const std::vector<std::uint32_t>& prompt, int steps,
                                          const std::string& out_dir, unsigned req, const RelayX& relay, std::size_t relay_chunk, bool speculate) {
    if (prompt.size() < 2U || prompt.size() > eng.capacity())
        throw std::invalid_argument("offload-listen: prompt must fit the state and leave a final row");
    const std::size_t rows = prompt.size() - 1;
    std::printf("rank %u offload-listen %s #%u: waiting\n", eng.rank(), name.c_str(), req);
    std::fflush(stdout);
    const int fd = ::accept(lfd, nullptr, nullptr);
    if (fd < 0) throw std::runtime_error("offload-listen: accept");
    struct ClosePeer {
        int fd;
        void close() { if (fd >= 0) ::close(std::exchange(fd, -1)); }
        ~ClosePeer() { close(); }
    } close_peer{fd};
    const int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf = 32 << 20;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
    std::vector<std::uint8_t> block(rows * strix::minimax::kv::layer_row_bytes), wire;
    static strix::bp_codec::WorkerPool pool(4);
    const auto t0 = Clock::now();
    double t_first = -1, t_import = 0, t_decode = 0;
    std::uint64_t wire_bytes = 0, digest = 0, seq = 1;
    unsigned layers = 0;
    strix::handoff::OrderedImportPieces pieces(static_cast<std::uint32_t>(strix::minimax::kv::pieces[strix::minimax::kv::key].layers));
    int mode = -1;  // -1 = not agreed yet, 0 = per-rank copies, 1 = index keys once
    double t_relay = 0;
    const std::size_t kv = rows * (strix::minimax::kv::pieces[strix::minimax::kv::key].bytes + strix::minimax::kv::pieces[strix::minimax::kv::value].bytes);
    const auto prompt_hash = strix::pair::state::state_hash(reinterpret_cast<const std::uint8_t*>(prompt.data()), prompt.size() * sizeof(prompt[0]));
    const auto name_hash = strix::pair::state::state_hash(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (;;) {
        std::uint32_t hdr32[2];
        std::uint64_t hdr64[2];
        read_full(fd, hdr32, 8);
        read_full(fd, hdr64, 16);
        const std::uint32_t m = hdr32[0];
        const bool bp = m == 0x42524d4dU || m == 0x4A524d4dU, once = m == 0x49524d4dU || m == 0x4A524d4dU;
        if (m != 0x58524d4dU && m != 0x42524d4dU && !once) throw std::runtime_error("offload-listen: bad frame");
        const bool end = hdr32[1] == 0xffffffffU;
        if (mode < 0) {  // both ranks at their first frame: the same mode or both refuse
            if (once && !relay) throw std::runtime_error("offload-listen: index keys once needs the pair link");
            const std::uint64_t mine[1] = {once ? 1U : 0U};
            std::uint64_t peer[1] = {2};
            if (relay) relay(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)), seq++);
            if (relay && peer[0] != mine[0])
                throw std::runtime_error("offload-listen: the ranks got different hand-off modes (index keys once on one rank only)");
            mode = once ? 1 : 0;
        } else if (!end && (mode == 1) != once) {
            throw std::runtime_error("offload-listen: hand-off mode changed inside a session");
        }
        if (mode == 1)
            strix::pair::state::relay_agree({req, prompt_hash, hdr32[1], 0, hdr64[0], name_hash}, relay, seq++);
        if (end) {
            pieces.finish(hdr64[1]);
            if (hdr64[0] != rows) throw std::runtime_error("offload-listen: end row count differs from the prompt");
            break;
        }
        pieces.accept(hdr32[1]);
        // Plain bytes this rank receives: the whole block, or the K/V head on rank 1 with index keys once.
        const std::size_t plain = once && eng.rank() == 1 ? kv : block.size();
        if (hdr64[0] != rows || (bp ? hdr64[1] == 0U || hdr64[1] > strix::handoff::legacy_bp_piece_limit(plain) : hdr64[1] != plain))
            throw std::runtime_error("offload-listen: frame length or row count differs from the prompt");
        wire_bytes += hdr64[1];
        const std::span<std::uint8_t> dst(block.data(), plain);
        if (bp) {
            wire.resize(hdr64[1]);
            read_full(fd, wire.data(), wire.size());
            const auto d0 = Clock::now();
            if (strix::bp_codec::decoded_size(wire) != plain) throw std::runtime_error("offload-listen: bp-v1 size differs");
            strix::bp_codec::decode(wire, dst, &pool);
            t_decode += secs(d0, Clock::now());
        } else {
            read_full(fd, dst.data(), dst.size());
        }
        if (t_first < 0) t_first = secs(t0, Clock::now());
        if (once) {  // rank 0 -> rank 1: the IK part of the block, [rows * 1024, rows * 1280)
            const auto r0 = Clock::now();
            seq = strix::pair::state::relay_piece(eng.rank() == 0, true, std::span<std::uint8_t>(block.data() + kv, block.size() - kv),
                                                  relay_chunk, relay, strix::pair::state::state_hash, seq);
            t_relay += secs(r0, Clock::now());
        }
        digest = (digest * 0x100000001B3ULL) ^ strix::pair::state::state_hash(block.data(), block.size());
        const auto a = Clock::now();
        eng.import_layer(0, hdr32[1], 0, rows, block.data());
        t_import += secs(a, Clock::now());
        ++layers;
    }
    const double t_recv = secs(t0, Clock::now());
    // Publish the slot to the step only after both ranks restored the complete request.
    strix::pair::state::ImportBinding binding{};
    const std::uint64_t identity[] = {prompt_hash, name_hash, req};
    std::memcpy(binding.data(), identity, sizeof identity);
    strix::pair::state::import_vote("restore", true, {}, binding, rows, relay, seq++);
    const auto t1 = Clock::now();
    const mm::Row last{0, prompt.back(), rows};
    std::vector<std::uint32_t> gen{eng.step({&last, 1})[0]};
    const double t_last = secs(t1, Clock::now());
    if (eng.rank() == 0) {
        const std::uint32_t tok = gen[0];
        if (::send(fd, &tok, 4, 0) != 4) throw std::runtime_error("offload-listen: reply");
    }
    close_peer.close();
    (void)decode_session_tail(eng, prompt, steps, speculate, nullptr, gen);
    std::printf("rank %u offload-listen %s #%u: %u layers, mode %s, %.1f MB on the wire (%.3f of plain), first frame %.3f s, all received "
                "%.3f s after accept, decode %.3f s, relay %.3f s, import %.3f s, last row %.3f s; state digest %016llx; tokens fnv %016llx ids:",
                eng.rank(), name.c_str(), req, layers, mode == 1 ? "ik-once" : "per-rank", static_cast<double>(wire_bytes) / 1e6,
                static_cast<double>(wire_bytes) / static_cast<double>(std::max<std::size_t>(1, layers * block.size())), t_first, t_recv, t_decode,
                t_relay, t_import, t_last, static_cast<unsigned long long>(digest),
                static_cast<unsigned long long>(fnv(gen.data(), gen.size() * 4)));
    for (auto t : gen) std::printf(" %u", t);
    std::printf("\n");
    std::fflush(stdout);
    std::ofstream o(out_dir + "/gen-listen-" + name + "-" + std::to_string(req) + "-rank" + std::to_string(eng.rank()) + ".u32", std::ios::binary);
    o.write(reinterpret_cast<const char*>(gen.data()), static_cast<std::streamsize>(gen.size() * 4));
    return gen;
}

// Speculative decoding with the DSpark draft (src/minimax/dspark, qualification notes): prefill (taps of every
// chunk appended to the draft context), then cycles of draft (block pass on both ranks, head on this rank's vocabulary
// half, 7 Markov steps with one 8-byte candidate exchange each) -> verify window of k + 1 rows of slot 0 in ONE step()
// -> greedy acceptance -> the accepted rows' taps appended. policy: fixed:K (K = 0..7 DSpark drafts per cycle), auto
// (DSpark window by confidence and measured verify costs), ngram:K (copy drafter only: prompt lookup, no forward pass),
// hybrid:K (copy drafts when the copy drafter agrees on >= 4 tokens, else DSpark fixed:K), chain:K (
// copy INSIDE the DSpark chain - after each neural draft token, a 3-token lookup over history + drafts; a match of >= 12
// fills the rest of the block with the continuation; once a copy is established (its whole window accepted) the next
// cycle tries the copy first with >= 5 and skips the neural draft). Returns the generated ids
// (first = the prefill's token), `steps` + 1 of them.
// DSpark Markov chain form. STRIX_MM_MARKOV=cand (default; STRIX_MM_BASELINE=1 -> full): ds::CandMarkov, top-C per
// half + |H| high-norm W2 rows, one payload exchange per draft, chain on device; X1: acceptance only, verify unchanged |
// full (the former default: 7 x (half-vocabulary step + 8-byte exchange)) | ab (alternates full, cand, ... per spec session,
// for ABA in one load). STRIX_MM_MARKOV_CHECK=0 skips the cross-rank chain hash.
// STRIX_MM_MARKOV_TOPC=v2 (default; baseline v1) | v1: the cand form's top-C selection kernels (same canonical set, same picks).
// STRIX_MM_MARKOV_C / STRIX_MM_MARKOV_H: candidate-set size of the cand form (default 4096 / 8192; larger sets agree with the
// full chain more often, offline res/approx1-K3.json: C4096/H8192 0 acceptance changes on 1857 anchors).
bool mm_baseline();
// The form, C / |H|, exchange and check: the shared resolver (minimax/dspark/markov_form.hpp), the one strix-minimax-serve
// binds; read once (the mm_defaults table exports the values before any reader runs).
const ds::MarkovConfig& markov_config() {
    static const ds::MarkovConfig config =
        ds::process_markov(mm_baseline(), true);
    return config;
}
bool markov_xchg_device() { return markov_config().device_exchange; }
// STRIX_MM_DSPARK_DESKEW=1 (diagnostic, only with STRIX_MM_DSPARK_PROFILE): an 8-byte peer rendezvous after the head lap so
// arrival skew between the ranks is reported as 'rendezvous' instead of landing in the first Markov exchange (full and cand alike).
bool dspark_deskew() {
    static const bool on = ::strix::levers::raw("STRIX_MM_DSPARK_DESKEW") != nullptr && ::strix::levers::raw("STRIX_MM_DSPARK_DESKEW")[0] == '1';
    return on;
}
// Defaults ON: the cand form at C 4096 / |H| 8192 with top-C v2 (measured: acceptance unchanged, verify exact).
// STRIX_MM_MARKOV=full, or the master STRIX_MM_BASELINE=1 (an explicit STRIX_MM_MARKOV wins), restores the full chain.
// The four STRIX_MM_MARKOV* items live in the mm_defaults table: print_or_apply() exports their resolved values (explicit
// env > STRIX_MM_BASELINE > default) before any reader runs, so the fallbacks below only matter without apply().
bool mm_baseline() { return strix::minimax::defaults::baseline([](const char* n) { return strix::envcfg::lookup_unrecorded(n); }); }
bool markov_cand_session() {
    static int n = 0;
    const auto form = markov_config().form;
    return form == ds::MarkovForm::cand || (form == ds::MarkovForm::ab && (n++ % 2) == 1);
}
std::unique_ptr<ds::CandMarkov> g_cand;
// The candidate set (H by W2 row norms over the whole vocabulary, host sort) and the device buffers, built once per process.
// Called right after the drafter loads (prewarm: no spec session pays it) and, as a fallback, by the first cand session.
// Local to the rank (no peer exchange), so the call site does not change the ranks' lockstep.
void ensure_cand(mm::Engine& eng, ds::DeviceDrafter& dd) {
    if (g_cand) return;
    const auto t0 = Clock::now();
    const auto [v0, vn] = eng.vocab_range();
    const auto& w = dd.device_weights();
    const unsigned C = markov_config().candidates, nh = markov_config().high_norm;
    g_cand = std::make_unique<ds::CandMarkov>(w.markov_w1, w.markov_w2, ds::vocab, v0, vn, C, nh);
    // STRIX_MM_MARKOV_DEVICE_GATE=1: admission on the device (same picks; one host wait per block instead of three).
    const auto gate = ds::markov_gate_form(markov_config());
    g_cand->set_device_gate(gate.form == strix::spec::dspark::markov_gate::Form::device);
    std::printf("rank %u: markov cand ready (C %u, |H| %u, exchange %s, gate %s (%s), topc %s, %u candidates, payload %.1f KB, "
                "setup %.1f ms)\n",
                eng.rank(), C, nh, markov_xchg_device() ? "device" : "host", strix::spec::dspark::markov_gate::name(gate.form),
                gate.reason, g_cand->topc() == ds::CandMarkov::TopC::v2 ? "v2" : "v1", g_cand->candidates(),
                static_cast<double>(g_cand->payload_bytes()) / 1024.0, secs(t0, Clock::now()) * 1e3);
}

ds::Prior g_auto_prior = ds::Prior::structural_v1;
std::string g_auto_model;
std::shared_ptr<const strix::minimax::serve::MinimaxTokenizer> g_auto_tokenizer;

struct SpecStats {
    std::size_t cycles = 0, drafted = 0, accepted = 0, emitted = 0, copy_cycles = 0, copy_accepted = 0, copy_drafted = 0;
    std::size_t n_markov_fallback = 0;
    std::array<std::size_t, 8> hist{};
    std::array<std::size_t, 7> depth_try{}, depth_ok{};
    double t_draft = 0, t_verify = 0, t_append = 0, wall = 0;
    double t_fwd = 0, t_head = 0, t_markov = 0, t_conf = 0;  // STRIX_MM_DSPARK_PROFILE=1 (synchronised)
    // markov detail (always; host clock reads at existing syncs only): cand chain-hash exchange; full path steps executed,
    // their apply_transition_bias_host (step incl. its sync) and peer2 + combine (exchange) time
    double t_hash = 0, t_fstep = 0, t_fx = 0;
    double t_rdv = 0;  // STRIX_MM_DSPARK_DESKEW=1 (with PROFILE): rendezvous after the head lap, reported apart
    std::uint64_t draft_fnv = 14695981039346656037ULL;  // every cycle's verify inputs (window size + drafted tokens)
    std::size_t n_full_steps = 0, n_full_drafts = 0;
    std::size_t n_neural = 0;
    std::array<double, 9> t_rows{};
    std::array<std::size_t, 9> n_rows{};
};

std::vector<std::uint32_t> spec_session(mm::Engine& eng, ds::DeviceDrafter& dd, const std::string& name,
                                        const std::vector<std::uint32_t>& prompt, int steps, const std::string& policy,
                                        const std::string& out_dir) {
    if (policy == "auto") {
        ds::AutoRequest automatic;
        if (eng.rank() == 0) {
            ds::Features f;
            if (g_auto_prior != ds::Prior::unqualified_v1 && prompt.size() < ds::long_prompt_tokens) {
                if (!g_auto_tokenizer) g_auto_tokenizer = strix::minimax::serve::MinimaxTokenizer::load(g_auto_model + "/tokenizer.json");
                f = ds::features(g_auto_tokenizer->decode(prompt, true));
            }
            automatic.admit({ds::Mode::automatic, true, 0, false, prompt.size(), prompt.size(),
                             static_cast<std::uint64_t>(std::max(0, steps)), true, g_auto_prior, f, true});
            std::printf("rank %u %s: dspark auto %s prior %s\n", eng.rank(), name.c_str(), automatic.reason, ds::prior_name(g_auto_prior));
        }
        const auto action = eng.agree(automatic.state == ds::AutoRequest::State::active ? 1U : 0U);
        if (action > 1) throw std::runtime_error("auto: unsupported agreed action");
        if (action == 1) return spec_session(eng, dd, name, prompt, steps, "auto:legacy", out_dir);
        eng.set_taps(false);
        eng.set_prefill_tap_sink({});
        dd.drop_staged(0);
        const auto gen = session(eng, name, prompt, steps, out_dir);
        std::ofstream output(out_dir + "/spec-" + name + "-rank" + std::to_string(eng.rank()) + ".u32", std::ios::binary);
        output.write(reinterpret_cast<const char*>(gen.data()), static_cast<std::streamsize>(gen.size() * 4));
        return gen;
    }
    const bool dump_y = ::strix::levers::raw("STRIX_MM_DSPARK_DUMP_Y") != nullptr && eng.rank() == 0;
    std::ofstream ydump;
    if (dump_y) ydump.open(out_dir + "/y-" + name + "-" + std::to_string(steps) + ".f32", std::ios::binary | std::ios::app);
    // auto:legacy = the original SurvivalController + DraftGate; auto:nogate = the window controller alone
    // probe = M12's stride-1 matched-continuation diagnostic: a full draft (7 Markov steps + confidences) at EVERY token
    // position, verified with k = 0 (plain greedy decoding plus the draft's cost); afterwards each position's drafts are
    // compared with the greedy continuation -> uncensored accepted length 0..7 per position (out_dir/probe-NAME.tsv), so
    // any causal gate / window policy can be replayed offline at token positions
    const bool probe = policy == "probe";
    const bool gated = policy == "auto:legacy", autop = gated || policy == "auto:nogate", ngram = policy.rfind("ngram:", 0) == 0,
               hybrid = policy.rfind("hybrid:", 0) == 0, chain = policy.rfind("chain:", 0) == 0;
    const std::uint32_t fixed_k =
        autop || probe ? 7U : static_cast<std::uint32_t>(std::stoul(policy.substr(policy.find(':') + 1)));
    if ((!autop && !probe && !ngram && !hybrid && !chain && policy.rfind("fixed:", 0) != 0) || fixed_k > ds::block)
        throw std::invalid_argument("spec policy: fixed:K | auto | auto:legacy | auto:nogate | probe | ngram:K | hybrid:K | chain:K (K <= 7)");
    struct ProbeRow {
        std::array<std::uint32_t, ds::block> d;
        std::array<float, ds::block> conf;
        double draft_ms;
    };
    std::vector<ProbeRow> probes;
    bool copy_established = false;
    ds::CopyDrafter copier(8);
    copier.append(prompt);
    eng.set_taps(true);
    dd.drop_staged(0);  // rows staged by a previous sequence's paused cycles do not belong to this one
    eng.set_prefill_tap_sink([&](const float* taps, std::size_t n, std::uint32_t slot, std::uint64_t pos0) {
        dd.append(slot, taps, n, pos0, nullptr);
    });
    const auto t0 = Clock::now();
    std::vector<std::uint32_t> gen{eng.prefill(0, prompt, 0)};
    const double ttft = secs(t0, Clock::now());
    eng.set_prefill_tap_sink({});
    const auto [v0, vn] = eng.vocab_range();
    SpecStats st;
    const bool use_cand = markov_cand_session();
    const bool markov_check = markov_config().check;
    if (use_cand) ensure_cand(eng, dd);
    const ds::CandMarkov::Stats cs0 = g_cand ? g_cand->stats() : ds::CandMarkov::Stats{};
    std::vector<double> cost(ds::block + 1, 0.0);  // cost[k] = draft (k > 0) + verify of k + 1 rows, measured online
    // auto: window by ds::SurvivalController on measured costs (verify EMA per row count; unmeasured row counts scaled from
    // the measured ones by 1 + 0.12 (R - 1), the measurement slope; draft EMA)
    ds::SurvivalController survival(16);
    const bool profile = ::strix::levers::raw("STRIX_MM_DSPARK_PROFILE") != nullptr;
    const auto lin0 = dd.linear_seconds();  // per-session deltas (the drafter is shared by the sessions of a load)
    const auto app0 = dd.append_linear_seconds();
    // per-cycle trace on rank 0 (gate / controller design on real sequences)
    // (STRIX_MM_DSPARK_TRACE=1; repeated sessions of one prompt and policy append, each starting with its header)
    std::FILE* trace = eng.rank() == 0 && ::strix::levers::raw("STRIX_MM_DSPARK_TRACE") != nullptr
                           ? std::fopen((out_dir + "/trace-" + name + "-" + policy + ".tsv").c_str(), "a")
                           : nullptr;
    if (trace) std::fputs("cycle\tdrafted\tk\taccepted\temitted\tdraft_ms\tverify_ms\tappend_ms\tconf0\tconf1\tconf2\tconf3\tconf4\tconf5\tconf6\td1ok\n", trace);
    ds::DraftGate gate(1.0, 12, true);  // agreed form: the pause is agreed once per drafting cycle with the window
    std::array<double, ds::block + 2> vcost{};
    double dcost = 0;
    std::array<float, ds::block> conf_now{};
    // Unmeasured row counts: least-squares line a + b (R - 1) through the measured ones (perf review: the
    // old 1 + 0.12 (R - 1) scaling priced R2 at ~83 ms on prose-es against 70 measured). One measured point: b = 0.267 a
    // (s6-s11: ~14.7 ms per extra row on a 55 ms step); none: 55 + 14.7 (R - 1) ms.
    const auto verify_cost = [&](std::uint32_t R) {
        if (vcost[R] > 0) return vcost[R];
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (std::uint32_t r = 1; r <= ds::block + 1; ++r)
            if (vcost[r] > 0) {
                const double x = r - 1.0;
                n += 1;
                sx += x;
                sy += vcost[r];
                sxx += x * x;
                sxy += x * vcost[r];
            }
        const double x = R - 1.0;
        if (n == 0) return 0.055 + 0.0147 * x;
        if (n == 1 || n * sxx - sx * sx <= 0) {
            const double a = sy / n / (1.0 + 0.267 * sx / n);
            return a * (1.0 + 0.267 * x);
        }
        const double b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n;
        return std::max(a + b * x, 0.5 * a);
    };
    std::uint64_t P = prompt.size();
    std::uint32_t anchor = gen[0];
    copier.append(anchor);
    const auto t_loop = Clock::now();
    while (gen.size() < static_cast<std::size_t>(steps) + 1) {
        std::uint32_t k = std::min<std::uint32_t>(fixed_k, static_cast<std::uint32_t>(steps + 1 - gen.size()));
        std::array<std::uint32_t, ds::block> d{};
        auto a = Clock::now();
        bool via_copy = false;
        if (gated && k > 0 && !gate.draft()) k = 0;  // local: the pause length was agreed when it was decided
        std::uint32_t pause = 0;
        const bool drafted = k > 0;
        if (chain && copy_established && k > 0) {  // resumed copy: >= 5, the neural draft skipped
            const auto c = copier.continuation({}, k, 5);
            if (c.size() == k) {
                via_copy = true;
                std::copy(c.begin(), c.end(), d.begin());
            }
        }
        if ((ngram || hybrid) && k > 0) {
            const auto c = copier.propose(k);
            if (ngram || c.size() >= 4) {
                via_copy = true;
                k = static_cast<std::uint32_t>(c.size());
                std::copy(c.begin(), c.end(), d.begin());
            }
        }
        if (k > 0 && !via_copy) {
            auto p0 = Clock::now();
            const auto lap = [&](double& acc) {
                if (!profile) return;
                ds::DeviceDrafter::device_synchronize();
                const auto now = Clock::now();
                acc += secs(p0, now);
                p0 = now;
            };
            ++st.n_neural;
            dd.forward_block(0, eng.embed_row(anchor), eng.embed_row(ds::noise_token), P, nullptr);
            lap(st.t_fwd);
            const float* logits = eng.head_logits(dd.y(), ds::block);
            if (dump_y) {  // STRIX_MM_DSPARK_DUMP_Y: the head's 7 input rows of every neural draft (rank 0; draft-only head calibration)
                std::vector<float> y(static_cast<std::size_t>(ds::block) * ds::hidden);
                if (hipMemcpy(y.data(), dd.y(), y.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
                    throw std::runtime_error("dump y: hipMemcpy");
                ydump.write(reinterpret_cast<const char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(float)));
            }
            lap(st.t_head);
            if (profile && dspark_deskew()) {  // diagnostic: both ranks rendezvous after the head, Markov timer restarts after it
                const auto r0 = Clock::now();
                (void)eng.peer(0);
                p0 = Clock::now();
                st.t_rdv += secs(r0, p0);
            }
            std::array<std::uint32_t, ds::block> prev{};
            std::uint32_t t = anchor;
            const std::uint32_t n_steps = autop || probe ? ds::block : k;  // auto needs every row's confidence
            bool cand_done = false;
            if (use_cand && !chain) {  // chain:K keeps the per-step copy continuation of the full form
                std::array<std::uint32_t, ds::block> ct{};
                cand_done = markov_xchg_device()
                                ? g_cand->draft(logits, anchor,
                                                ds::CandMarkov::DeviceExchange([&](const void* o, void* in, std::size_t b, hipStream_t s) {
                                                    eng.exchange_device(o, in, b, s);
                                                }),
                                                ct, nullptr)
                                : g_cand->draft(logits, anchor,
                                                ds::CandMarkov::Exchange([&](const void* o, void* in, std::size_t b) {
                                                    eng.exchange_bytes(o, in, b);
                                                }),
                                                ct, nullptr);
                if (cand_done && markov_check) {  // both ranks must hold the same chain (one 8-byte exchange)
                    const std::uint64_t h = fnv(ct.data(), ct.size() * 4);
                    const auto h0 = Clock::now();
                    const auto th = eng.peer2(static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(h >> 32U));
                    st.t_hash += secs(h0, Clock::now());
                    if (th[0] != static_cast<std::uint32_t>(h) || th[1] != static_cast<std::uint32_t>(h >> 32U))
                        throw std::runtime_error("markov cand: ranks disagree on the draft chain");
                }
                if (cand_done) {
                    for (std::uint32_t i = 0; i < n_steps; ++i) {
                        prev[i] = t;
                        t = ct[i];
                        d[i] = t;
                    }
                } else {
                    ++st.n_markov_fallback;
                }
            }
            if (!cand_done) ++st.n_full_drafts;
            for (std::uint32_t i = 0; i < n_steps && !cand_done; ++i) {
                prev[i] = t;
                const auto f0 = Clock::now();
                const ds::Candidate mine = dd.apply_transition_bias_host(t, logits + static_cast<std::size_t>(i) * vn, v0, v0 + vn, nullptr);
                const auto f1 = Clock::now();
                const auto theirs = eng.peer2(__builtin_bit_cast(std::uint32_t, mine.value), mine.id);
                t = ds::combine(mine, ds::Candidate{__builtin_bit_cast(float, theirs[0]), theirs[1]}).id;
                st.t_fstep += secs(f0, f1);
                st.t_fx += secs(f1, Clock::now());
                ++st.n_full_steps;
                d[i] = t;
                if (chain && i + 1 < k) {  // copy inside the chain: fill the rest of the block on a >= 12 match
                    const auto c = copier.continuation(std::span<const std::uint32_t>(d.data(), i + 1), k - i - 1, 12);
                    if (!c.empty()) {
                        std::copy(c.begin(), c.end(), d.begin() + i + 1);
                        via_copy = true;
                        break;
                    }
                }
            }
            lap(st.t_markov);
            if (autop) {
                conf_now = dd.confidence_host(prev, nullptr);
                std::vector<double> cst(k + 1);
                // the draft is already paid: every window, k = 0 included, carries it (this cycle's throughput)
                for (std::uint32_t j = 0; j <= k; ++j) cst[j] = (dcost > 0 ? dcost : 0.017) + verify_cost(j + 1);
                // both ranks hold the same confidences; costs are measured per rank, so rank 0's choice is agreed
                // one agreement carries the window (bits 0-7) and the gate's pause after this cycle (bits 8+)
                const std::uint32_t agreed =
                    eng.agree(survival.choose(std::span<const float>(conf_now.data(), k), cst) | (gated ? gate.proposal() << 8 : 0U));
                k = agreed & 0xFFU;
                pause = agreed >> 8;
            }
            if (probe) {
                conf_now = dd.confidence_host(prev, nullptr);
                probes.push_back({d, conf_now, secs(a, Clock::now()) * 1e3});
                k = 0;  // decode exactly as plain greedy
            }
            lap(st.t_conf);
        }
        const double td = secs(a, Clock::now());
        std::vector<mm::Row> rows{{0, anchor, P}};
        for (std::uint32_t i = 0; i < k; ++i) rows.push_back({0, d[i], P + 1 + i});
        st.draft_fnv = fnv(&k, sizeof k, st.draft_fnv);  // verify inputs of this cycle: window size + drafted tokens
        st.draft_fnv = fnv(d.data(), std::size_t{k} * 4, st.draft_fnv);
        a = Clock::now();
        const auto g = eng.step(rows);
        const double tv = secs(a, Clock::now());
        const ds::Verdict v = ds::verify_greedy(std::span<const std::uint32_t>(d.data(), k), g);
        a = Clock::now();
        if (gated && !drafted)
            dd.append_deferred(0, eng.last_taps(), v.accepted + 1, P, nullptr);  // batched at the next draft
        else
            dd.append(0, eng.last_taps(), v.accepted + 1, P, nullptr);
        const double ta = secs(a, Clock::now());
        if (trace) {
            std::fprintf(trace, "%zu\t%d\t%u\t%u\t%zu\t%.3f\t%.3f\t%.3f", st.cycles, drafted ? 1 : 0, k, v.accepted, v.emitted.size(),
                         td * 1e3, tv * 1e3, ta * 1e3);
            for (const float c : conf_now) std::fprintf(trace, "\t%.4f", drafted ? c : -1.0F);
            std::fprintf(trace, "\t%d\n", drafted ? (d[0] == g[0] ? 1 : 0) : -1);  // depth-1 outcome, also when k = 0
        }
        for (auto t : v.emitted) gen.push_back(t);
        copier.append(v.emitted);
        copy_established = chain && via_copy && v.accepted == k;
        if (via_copy) {
            ++st.copy_cycles;
            st.copy_drafted += k;
            st.copy_accepted += v.accepted;
        }
        anchor = g[v.accepted];
        P += v.accepted + 1;
        ++st.cycles;
        st.drafted += k;
        st.accepted += v.accepted;
        st.emitted += v.emitted.size();
        ++st.hist[v.accepted];
        for (std::uint32_t i = 0; i < k; ++i) {
            ++st.depth_try[i];
            if (i < v.accepted) ++st.depth_ok[i];
            if (i >= v.accepted) break;
        }
        st.t_draft += td;
        st.t_verify += tv;
        st.t_append += ta;
        st.t_rows[k + 1] += tv;
        ++st.n_rows[k + 1];
        // a transient stall (s11 prose-story: one verify of 702 ms) must not reprice windows or feed the gate
        const bool stall = (vcost[k + 1] > 0 && tv > 3 * vcost[k + 1]) || (drafted && dcost > 0 && td > 3 * dcost);
        if (autop) {
            if (drafted && k == 0)  // the draft was paid and verify gave the next token: depth 1 is observed anyway
                survival.observe(std::span<const float>(conf_now.data(), 1), 1, d[0] == g[0] ? 1U : 0U);
            else
                survival.observe(std::span<const float>(conf_now.data(), k), k, v.accepted);
            if (!stall) {
                vcost[k + 1] = vcost[k + 1] <= 0 ? tv : 0.8 * vcost[k + 1] + 0.2 * tv;
                if (drafted && !via_copy) dcost = dcost <= 0 ? td : 0.8 * dcost + 0.2 * td;  // neural drafts only
            }
        }
        if (gated) {
            if (!stall) gate.observe(drafted, static_cast<std::uint32_t>(v.emitted.size()), td + tv + ta, verify_cost(1));
            gate.pause(pause);
        }
        const double c_new = (k > 0 ? td : 0.0) + tv;
        cost[k] = cost[k] <= 0 ? c_new : 0.8 * cost[k] + 0.2 * c_new;
        if (k == 0) cost[0] = cost[0] <= 0 ? tv : 0.8 * cost[0] + 0.2 * tv;
    }
    st.wall = secs(t_loop, Clock::now());
    if (trace) std::fclose(trace);
    if (probe && eng.rank() == 0) {
        // cycle i drafted from anchor gen[i]; its depth-j draft is right iff it equals gen[i + 1 + j] (k = 0: one token per cycle)
        std::FILE* pf = std::fopen((out_dir + "/probe-" + name + ".tsv").c_str(), "w");
        if (pf) {
            std::fputs("pos\taccepted\tdraft_ms\tconf0\tconf1\tconf2\tconf3\tconf4\tconf5\tconf6\n", pf);
            for (std::size_t i = 0; i < probes.size(); ++i) {
                std::uint32_t acc = 0;
                while (acc < ds::block && i + 1 + acc < gen.size() && probes[i].d[acc] == gen[i + 1 + acc]) ++acc;
                // decided: all 7 matched, or a mismatch was seen inside the available continuation (probe 1)
                const bool complete = acc == ds::block || i + 1 + acc < gen.size();
                std::fprintf(pf, "%zu\t%d\t%.3f", i, complete ? static_cast<int>(acc) : -1, probes[i].draft_ms);
                for (const float c : probes[i].conf) std::fprintf(pf, "\t%.9g", static_cast<double>(c));
                std::fputc('\n', pf);
            }
            std::fclose(pf);
        }
    }
    gen.resize(static_cast<std::size_t>(steps) + 1);
    eng.set_taps(false);
    const double tau = static_cast<double>(st.emitted) / static_cast<double>(std::max<std::size_t>(1, st.cycles));
    std::printf("rank %u spec %s (%s): prompt %zu, TTFT %.3f s; %d tokens in %.3f s = %.2f tok/s; cycles %zu, tau %.3f "
                "(emitted/cycle), drafted %zu accepted %zu (%.1f %%); per cycle draft %.2f ms verify %.2f ms append %.2f ms\n",
                eng.rank(), name.c_str(), policy.c_str(), prompt.size(), ttft, steps, st.wall, steps / st.wall, st.cycles, tau, st.drafted,
                st.accepted, 100.0 * static_cast<double>(st.accepted) / static_cast<double>(std::max<std::size_t>(1, st.drafted)),
                st.t_draft / static_cast<double>(st.cycles) * 1e3, st.t_verify / static_cast<double>(st.cycles) * 1e3,
                st.t_append / static_cast<double>(st.cycles) * 1e3);
    std::printf("rank %u spec %s: drafts fnv %016llx (verify inputs of all %zu cycles)\n", eng.rank(), name.c_str(),
                static_cast<unsigned long long>(st.draft_fnv), st.cycles);
    if (st.n_neural > 0) {
        const ds::CandMarkov::Stats cs1 = g_cand ? g_cand->stats() : ds::CandMarkov::Stats{};
        const std::size_t cd = cs1.drafts - cs0.drafts, fd = std::max<std::size_t>(1, st.n_full_drafts);
        const double cn = static_cast<double>(std::max<std::size_t>(1, cd)) / 1e3;
        std::printf("rank %u spec %s: markov detail: cand drafts %zu (ms each) select %.3f exchange %.3f (%.2f chunks, payload %zu B) "
                    "chain %.3f hash %.3f | full drafts %zu steps %.2f each, step %.3f exchange %.3f ms each draft | "
                    "cand host waits %zu refused %zu\n",
                    eng.rank(), name.c_str(), cd, (cs1.select - cs0.select) / cn, (cs1.exchange - cs0.exchange) / cn,
                    static_cast<double>(cs1.exchanges - cs0.exchanges) / static_cast<double>(std::max<std::size_t>(1, cd)),
                    g_cand ? g_cand->payload_bytes() : std::size_t{0}, (cs1.chain - cs0.chain) / cn, st.t_hash / cn, st.n_full_drafts,
                    static_cast<double>(st.n_full_steps) / static_cast<double>(fd), st.t_fstep * 1e3 / static_cast<double>(fd),
                    st.t_fx * 1e3 / static_cast<double>(fd), cs1.waits - cs0.waits, cs1.refused - cs0.refused);
    }
    if (profile && st.n_neural > 0) {
        const double n = static_cast<double>(st.n_neural) / 1e3;
        std::printf("rank %u spec %s: draft attribution over %zu neural drafts (ms each): block %.2f head %.2f markov+exchange %.2f "
                    "confidence+choose %.2f rendezvous %.2f\n",
                    eng.rank(), name.c_str(), st.n_neural, st.t_fwd / n, st.t_head / n, st.t_markov / n, st.t_conf / n,
                    st.t_rdv / n);
        const auto& ls = dd.linear_seconds();
        double lin = 0;
        for (int i = 0; i < 7; ++i) lin += ls[i] - lin0[i];
        std::printf("rank %u spec %s: block linears %.2f ms each (q %.2f k %.2f v %.2f o %.2f gate %.2f up %.2f down %.2f), rest of "
                    "the block %.2f; context appends (fc + k/v linears) %.2f ms per cycle\n",
                    eng.rank(), name.c_str(), lin / n, (ls[0] - lin0[0]) / n, (ls[1] - lin0[1]) / n, (ls[2] - lin0[2]) / n,
                    (ls[3] - lin0[3]) / n, (ls[4] - lin0[4]) / n, (ls[5] - lin0[5]) / n, (ls[6] - lin0[6]) / n,
                    st.t_fwd / n - lin / n, [&] {
                        const auto& as = dd.append_linear_seconds();
                        double s = 0;
                        for (int i = 0; i < 8; ++i) s += as[i] - app0[i];
                        return s / static_cast<double>(st.cycles) * 1e3;
                    }());
    }
    if (gated) std::printf("rank %u spec %s: draft gate paused %u cycles\n", eng.rank(), name.c_str(), gate.paused_cycles());
    std::printf("rank %u spec %s: markov %s (fallbacks %zu)\n", eng.rank(), name.c_str(), use_cand ? "cand" : "full", st.n_markov_fallback);
    std::printf("rank %u spec %s: copy-drafter cycles %zu (drafted %zu accepted %zu)\n", eng.rank(), name.c_str(), st.copy_cycles,
                st.copy_drafted, st.copy_accepted);
    std::printf("rank %u spec %s: accepted histogram", eng.rank(), name.c_str());
    for (auto h : st.hist) std::printf(" %zu", h);
    std::printf("; depth acceptance");
    for (std::size_t i = 0; i < 7; ++i)
        if (st.depth_try[i]) std::printf(" %.3f", static_cast<double>(st.depth_ok[i]) / static_cast<double>(st.depth_try[i]));
    std::printf("; verify ms by rows");
    for (std::size_t r = 1; r <= 8; ++r)
        if (st.n_rows[r]) std::printf(" R%zu=%.2f(x%zu)", r, st.t_rows[r] / static_cast<double>(st.n_rows[r]) * 1e3, st.n_rows[r]);
    std::printf("\nrank %u spec %s: tokens fnv %016llx ids:", eng.rank(), name.c_str(), static_cast<unsigned long long>(fnv(gen.data(), gen.size() * 4)));
    for (auto t : gen) std::printf(" %u", t);
    std::printf("\n");
    std::fflush(stdout);
    std::ofstream o(out_dir + "/spec-" + name + "-rank" + std::to_string(eng.rank()) + ".u32", std::ios::binary);
    o.write(reinterpret_cast<const char*>(gen.data()), static_cast<std::streamsize>(gen.size() * 4));
    return gen;
}

// ABA x3 of one runtime flag (A = off, B = on; staging = STRIX_MM_STAGING fused, shared = STRIX_MM_SHARED_FIRST) within
// one load: prefill TTFT A B A B A B, then one continuing greedy
// sequence decoded in blocks of `block` steps A B A B A B (the arms are bitwise equal, so the sequence is the same as
// one arm alone). Prints per-arm medians and every cell.
// Tokens of the last plain session per prompt path (the reference an ABA run's sequence must reproduce).
std::map<std::string, std::vector<std::uint32_t>> g_session_tokens;

// local trellis build with the tiled WMMA core switch (qualification notes);
// weak, so binaries linked against a library without it still link (`--ab pftiled` then refuses).
extern "C" void strix_trellis_lab_set_wmma_tiled(int on) __attribute__((weak));

// A/B evidence is local to this engine and each completed prefill, never inferred from equal hashes.
struct FlashKeysAB {
    mm::Engine* eng;
    unsigned saved;
    bool msa_flash;
    std::array<std::uint64_t, 7> before{};
    FlashKeysAB(mm::Engine& engine, bool active, bool flash)
        : eng(active || flash ? &engine : nullptr), saved(engine.prefill_flash_keys()), msa_flash(flash) {
        if (active && eng->prefill_flash_mode() == 0)
            throw std::invalid_argument("--ab pfflashkeys: NOT EXERCISED (flash admission disabled)");
    }
    void restore() {
        if (eng != nullptr) {
            eng->set_prefill_flash_keys(saved);
            eng = nullptr;
        }
    }
    // Unwinding restore never throws (a throw here would terminate and hide the original error); restore() still throws.
    ~FlashKeysAB() {
        try {
            restore();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "--ab pfflashkeys: restoring the flash key schedule failed: %s\n", e.what());
        }
    }
    void begin() { if (eng != nullptr) before = eng->prefill_flash_launches(); }
    void finish(int arm, std::uint64_t state, std::uint64_t out) const {
        if (eng == nullptr) return;
        auto counts = eng->prefill_flash_launches();
        for (std::size_t i = 0; i < counts.size(); ++i) counts[i] -= before[i];
        if (msa_flash) {
            const unsigned mode = eng->prefill_msa_flash(), rows = eng->prefill_rg_rows();
            const auto launches = mode == 1 ? counts[3] : mode == 2 ? counts[4] : mode == 3 ?
                                  (rows == 4 ? counts[5] : rows == 8 ? counts[6] : counts[5] + counts[6]) : 0;
            const bool exercised = mode == 0 || launches != 0;
            std::printf("rank %u ab-pfmsaflash: arm %c mode=%u rows=%u launches=%llu row-groups[4,8]=%llu,%llu %s\n",
                        eng->rank(), arm % 2 == 1 ? 'B' : 'A', mode, rows,
                        static_cast<unsigned long long>(launches), static_cast<unsigned long long>(counts[5]),
                        static_cast<unsigned long long>(counts[6]), mode == 0 ? "OFF" : exercised ? "EXERCISED" : "NOT EXERCISED");
            if (!exercised) g_exact_fail = true;
            return;
        }
        const unsigned expected = arm % 2 == 0 ? 0U : 2U;
        const unsigned schedule = eng->prefill_flash_keys();
        const unsigned mode = eng->prefill_flash_mode();
        const bool exercised = mode != 0 && schedule == expected && counts[expected] != 0 &&
                               counts[1] == 0 && counts[2U - expected] == 0;
        std::printf("rank %u ab-pfflashkeys: arm %d schedule=%u flash=%u launches[0,1,2]=%llu,%llu,%llu "
                    "state=%016llx final-rows=%016llx %s\n", eng->rank(), arm, schedule, mode,
                    static_cast<unsigned long long>(counts[0]), static_cast<unsigned long long>(counts[1]),
                    static_cast<unsigned long long>(counts[2]), static_cast<unsigned long long>(state),
                    static_cast<unsigned long long>(out), exercised ? "EXERCISED" : "NOT EXERCISED");
        if (!exercised) g_exact_fail = true;
    }
};

std::uint64_t ab_flag(mm::Engine& eng, const std::string& flag, const std::vector<std::uint32_t>& prompt, int block,
                      const std::vector<std::uint32_t>* reference) {
    FlashKeysAB flash_keys(eng, flag == "pfflashkeys", flag == "pfmsaflash");
    const int pipe0 = strix::minimax::moe::opt::prefill_pipe_override();
    struct RestorePipe {
        bool active;
        int value;
        ~RestorePipe() { if (active) strix::minimax::moe::opt::set_prefill_pipe(value); }
    } restore_pipe{flag == "pfpipe", pipe0};
    const int kv_tile0 = eng.prefill_kv_tile();
    const int idx_conc0 = eng.prefill_index_concurrent();
    kv_tile::Arms kv_tiles{kv_tile::kOff, kv_tile::kAuto};
    if (flag == "pfkvtile") {
        if (const char* value = ::strix::levers::raw("STRIX_MM_AB_KVTILE"))
            kv_tiles = kv_tile::parse_arms(value, "STRIX_MM_AB_KVTILE");
    }
    int idx_conc_b = 2;
    if (flag == "pfidxconc") {
        if (const char* value = ::strix::levers::raw("STRIX_MM_AB_IDXCONC")) {
            const std::string mode(value);
            if (mode != "1" && mode != "2") throw std::invalid_argument("STRIX_MM_AB_IDXCONC must be 1 or 2");
            idx_conc_b = mode == "1" ? 1 : 2;
        }
    }
    const unsigned rework0 = eng.prefill_msa_rework();
    const bool fused_prefill0 = eng.fused_prefill_attention();
    unsigned rework_mode = 1U, rework_base = 0U;
    if (flag == "pfmsarework") {
        if (const char* mode = ::strix::levers::raw("STRIX_MM_AB_REWORK")) {
            if (std::string(mode) != "10" && (std::string(mode).size() != 1 || mode[0] < '1' || mode[0] > '9'))
                throw std::invalid_argument("STRIX_MM_AB_REWORK must be 1..10");
            rework_mode = std::string(mode) == "10" ? 10U : std::string(mode) == "9" ? 9U : std::string(mode) == "8" ? 8U : std::string(mode) == "7" ? 7U : std::string(mode) == "6" ? 6U : std::string(mode) == "5" ? 5U : std::string(mode) == "4" ? 4U : std::string(mode) == "3" ? 3U : std::string(mode) == "2" ? 2U : 1U;
        }
        if (const char* base = ::strix::levers::raw("STRIX_MM_AB_REWORK_BASE")) {
            const std::string mode = base;
            if (mode != "10" && (mode.size() != 1 || mode[0] < '0' || mode[0] > '9'))
                throw std::invalid_argument("STRIX_MM_AB_REWORK_BASE must be 0..10");
            rework_base = mode == "10" ? 10U : static_cast<unsigned>(mode[0] - '0');
        }
        std::printf("pfmsarework modes A=%u B=%u\n", rework_base, rework_mode);
    }
    // pfmsaflash: arms STRIX_MM_AB_FLASH_A / _B = MODE[rROWS] (FAST flash mode 0..3 of the flash layers, row-group rows
    // 0 auto / 4 / 8), default A = 1 (key split), B = 3 (row groups, auto rows); restored after the A/B.
    struct FlashArm { unsigned mode, rows; };
    const auto flash_arm = [](const char* name, const char* dflt) {
        const char* e = strix::envcfg::lookup_unrecorded(name);
        const std::string t = e != nullptr ? e : dflt;
        FlashArm x{0U, 0U};
        if (t.empty() || t[0] < '0' || t[0] > '3' || (t.size() != 1 && t != std::string(1, t[0]) + "r4" && t != std::string(1, t[0]) + "r8" &&
                                                     t != std::string(1, t[0]) + "r0"))
            throw std::invalid_argument(std::string(name) + " must be MODE[r0|r4|r8], MODE 0..3");
        x.mode = static_cast<unsigned>(t[0] - '0');
        x.rows = t.size() == 1 ? 0U : static_cast<unsigned>(t[2] - '0');
        return x;
    };
    const FlashArm fa = flag == "pfmsaflash" ? flash_arm("STRIX_MM_AB_FLASH_A", "1") : FlashArm{0U, 0U};
    const FlashArm fb = flag == "pfmsaflash" ? flash_arm("STRIX_MM_AB_FLASH_B", "3") : FlashArm{0U, 0U};
    const unsigned flash0 = eng.prefill_msa_flash(), rg_rows0 = eng.prefill_rg_rows();
    if (flag == "pfmsaflash") std::printf("pfmsaflash arms A=%u r%u B=%u r%u\n", fa.mode, fa.rows, fb.mode, fb.rows);
    const std::string pipe_on = ::strix::levers::raw("STRIX_MM_AB_PIPE") != nullptr ? ::strix::levers::raw("STRIX_MM_AB_PIPE") : "2";  // moepipe B form
    const char* pipe_env = ::strix::levers::raw("STRIX_MMX_MOE_PIPE");  // restored after the A/B
    const std::string moe_pipe0 = pipe_env != nullptr ? pipe_env : "";
    const bool had_moe_pipe = pipe_env != nullptr;
    auto set = [&](bool on) {
        if (flag == "staging") eng.set_fused_staging(on);
        else if (flag == "shared") eng.set_shared_first(on);
        else if (flag == "attn") eng.set_fused_attention(on);
        else if (flag == "linears") eng.set_linears_opt(on);
        else if (flag == "xfer") eng.set_xfer(on);
        else if (flag == "attnpf") eng.set_fused_prefill_attention(on);
        else if (flag == "index") eng.set_index_tiled(on);
        else if (flag == "idxdec") eng.set_index_decode(on);
        else if (flag == "idxattn") eng.set_index_attn(on);
        else if (flag == "idxconc") eng.set_index_concurrent(on);
        else if (flag == "xbwait") { eng.set_xb_wait(on); eng.set_xb_inplace(false); }  // companion pinned off
        else if (flag == "xbinplace") { eng.set_xb_inplace(on); eng.set_xb_wait(false); }
        else if (flag == "xbboth") { eng.set_xb_wait(on); eng.set_xb_inplace(on); }
        else if (flag == "xbprep") eng.set_xb_prep(on);
        else if (flag == "xbfold") eng.set_xb_fold(on);  // needs the process STRIX_MMX_FOLD=rows (fold slots)
        else if (flag == "xbpub") eng.set_xb_publish(on);  // on top of the process XB_INPLACE (env)
        else if (flag == "xbilp") eng.set_xb_postilp(on);
        else if (flag == "xbset") {  // a whole flag set: STRIX_MM_AB_XBSET letters w i p u m l (B) vs all six off (A)
            const char* e = ::strix::levers::raw("STRIX_MM_AB_XBSET");
            const std::string t = e != nullptr ? e : "wim";  // default: the ON-eligible set (X1, X2, X5)
            auto has = [&](char x) { return on && t.find(x) != std::string::npos; };
            const char* m = ::strix::levers::raw("STRIX_MM_AB_WARM");
            eng.set_xb_wait(has('w'));
            eng.set_xb_inplace(has('i'));
            eng.set_xb_prep(has('p'));
            eng.set_xb_publish(has('u'));
            eng.set_xb_warm(has('m') ? (m != nullptr ? static_cast<unsigned>(std::strtoul(m, nullptr, 10)) : 8U) : 0U);
            eng.set_xb_postilp(has('l'));
        }
        else if (flag == "xbwarm") {  // exchange-wait warm: 0 vs STRIX_MM_AB_WARM MB (default 8)
            const char* m = ::strix::levers::raw("STRIX_MM_AB_WARM");
            eng.set_xb_warm(on ? (m != nullptr ? static_cast<unsigned>(std::strtoul(m, nullptr, 10)) : 8U) : 0U);
        }  // the other xb flags keep the process setting (env)
        else if (flag == "moegrid") setenv("STRIX_MMX_MOE_TIGHT_GRID", on ? "1" : "0", 1);  // MoE v4 grids: 33 slot rows (A) vs 4 N + 1 (B)
        else if (flag == "moepipe") setenv("STRIX_MMX_MOE_PIPE", on ? pipe_on.c_str() : "0", 1);  // routed gate/up + down one launch
        else if (flag == "xbwarmo") {  // MSA-window o_proj warm: 0 vs STRIX_MM_AB_WARM_O MB (default 8)
            const char* m = ::strix::levers::raw("STRIX_MM_AB_WARM_O");
            eng.set_xb_warm_o(on ? (m != nullptr ? static_cast<unsigned>(std::strtoul(m, nullptr, 10)) : 8U) : 0U);
        }
        else if (flag == "pfx") eng.set_prefill_xchg(on);
        else if (flag == "pfidx") {
            eng.set_prefill_msa_batch(true);  // isolate index tiling in both arms
            eng.set_prefill_index_tile(on);
        }
        else if (flag == "pfmsarework") {
            eng.set_fused_prefill_attention(true);
            eng.set_prefill_msa_batch(true);  // isolate scheduling in both arms
            eng.set_prefill_msa_rework(on ? rework_mode : rework_base);
        }
        else if (flag == "pftxuc") {
            const char* mode = ::strix::levers::raw("STRIX_MM_PF_INTERLEAVE");
            if (mode != nullptr && std::string(mode) == "comm")
                throw std::invalid_argument("--ab pftxuc requires the PFX backend (STRIX_MM_PF_INTERLEAVE != comm)");
            eng.set_prefill_xchg(true);
            eng.set_prefill_inplace(false);
            eng.set_prefill_tx_uncached(on);
        }
        else if (flag == "pfmsa") eng.set_prefill_msa_batch(on);
        else if (flag == "pfdensemlp") eng.set_prefill_dense_mlp(on);  // layers 0-2 dense MLP: strix_gemm (A) / v4 core (B)
        else if (flag == "x16fmt") eng.set_prefill_exchange_f16(on);  // TP2 prefill exchange: FP32 (A) / binary16 (B), FAST
        else if (flag == "pfflashkeys") eng.set_prefill_flash_keys(on ? 2U : 0U);
        else if (flag == "pfmsaflash") {
            eng.set_prefill_msa_flash(on ? fb.mode : fa.mode);
            eng.set_prefill_rg_rows(on ? fb.rows : fa.rows);
        }  // FAST flash: incumbent loads (A) / key halves (B)
        else if (flag == "pfheadless") eng.set_prefill_headless(on);  // last layer of headless chunks: full (A) / cache-only (B)
        else if (flag == "pfattn4") eng.set_prefill_attend4(on);
        else if (flag == "pfidxconc") eng.set_prefill_index_concurrent(on ? idx_conc_b : 0);
        else if (flag == "pfkvtile") eng.set_prefill_kv_tile(on ? kv_tiles.b : kv_tiles.a);
        else if (flag == "pfrouter") eng.set_prefill_router_batch(on);
        else if (flag == "pfrouterrows") {  // batch router: 8 rows (A) vs STRIX_MM_AB_ROUTER_ROWS (B, default 32 = tiled)
            const char* e = ::strix::levers::raw("STRIX_MM_AB_ROUTER_ROWS");
            const unsigned rows = e != nullptr ? static_cast<unsigned>(std::strtoul(e, nullptr, 10)) : 32U;
            eng.set_prefill_router_batch(true);
            eng.set_prefill_router_rows(on ? rows : 8U);
        }
        else if (flag == "core8v2") {  // production MT8 (A: process PIPE/core8) vs PIPE 0 + core8 STRIX_MM_AB_CORE8 (B, default 2)
            const char* e = ::strix::levers::raw("STRIX_MM_AB_CORE8");
            const std::string value = e != nullptr ? e : "2";
            if (value != "1" && value != "2") throw std::invalid_argument("STRIX_MM_AB_CORE8 must be 1 or 2");
            eng.set_prefill_mtfit(1);
            eng.set_prefill_pipe(on ? 0 : -1);
            eng.set_prefill_core8(on ? (value == "1" ? 1 : 2) : -1);
        }
        else if (flag == "pftab") eng.set_prefill_table_ring(on ? 1 : 0);
        else if (flag == "pfgufuse") eng.set_prefill_gufuse(on ? 1 : 0);
        else if (flag == "pftails") strix::minimax::moe::opt::set_prefill_tail_stream(on ? 1 : 0);
        else if (flag == "pfgpre") strix::minimax::moe::opt::set_prefill_gather_prefetch(on ? 1 : 0);
        else if (flag == "pfpair") strix::minimax::moe::opt::set_prefill_pipe_pair(on ? 2 : 0);
        else if (flag == "pfil") eng.set_prefill_interleave(on);
        else if (flag == "pfxip") eng.set_prefill_inplace(on);
        else if (flag == "pfpipe") {
            const char* e = ::strix::levers::raw("STRIX_MM_AB_PIPE");
            const std::string value = e == nullptr ? "2" : e;
            if (value != "1" && value != "2") throw std::invalid_argument("STRIX_MM_AB_PIPE must be 1 or 2");
            eng.set_prefill_pipe(on ? (value == "1" ? 1 : 2) : 0);
        }
        else if (flag == "core8") {
            const char* e = ::strix::levers::raw("STRIX_MM_AB_CORE8");
            const std::string value = e != nullptr ? e : "1";
            if (value != "1" && value != "2") throw std::invalid_argument("STRIX_MM_AB_CORE8 must be 1 or 2");
            eng.set_prefill_mtfit(1);
            eng.set_prefill_core8(on ? (value == "1" ? 1 : 2) : 0);
        }
        else if (flag == "mtfit") {
            eng.set_prefill_mtfit(on ? 1 : 0);
        }
        else if (flag == "pfi4") strix::minimax::moe::opt::set_prefill_iu4(on ? 1 : 0);  // FAST_I4 layers: EXL3 (A) / W4A4 IU4 (B), lossy
        else if (flag == "pftiled") {  // dense prefill strix_gemm tiled core off (A) / on (B)
            if (strix_trellis_lab_set_wmma_tiled == nullptr) throw std::invalid_argument("--ab pftiled: trellis library without the lab switch");
            strix_trellis_lab_set_wmma_tiled(on ? 1 : 0);
        }
        else if (flag == "pfall") {  // every prefill item together (msa batch, attend v4, router batch, mtfit, tiled)
            if (strix_trellis_lab_set_wmma_tiled == nullptr) throw std::invalid_argument("--ab pfall: trellis library without the lab switch");
            eng.set_prefill_msa_batch(on);
            eng.set_prefill_attend4(on);
            eng.set_prefill_router_batch(on);
            eng.set_prefill_mtfit(on ? 1 : 0);
            strix_trellis_lab_set_wmma_tiled(on ? 1 : 0);
        } else throw std::invalid_argument("--ab: unknown flag " + flag);
    };
    const bool start_arm = flag == "staging" ? eng.fused_staging() : flag == "attn" ? eng.fused_attention()
                         : flag == "linears" ? eng.linears_opt() : flag == "xfer" ? eng.xfer()
                         : flag == "attnpf" ? eng.fused_prefill_attention() : flag == "index" ? eng.index_tiled()
                         : flag == "idxdec" ? eng.index_decode() : flag == "idxattn" ? eng.index_attn()
                         : flag == "idxconc" ? eng.index_concurrent()
                         : flag == "xbwait" ? eng.xb_wait() : flag == "xbinplace" ? eng.xb_inplace()
                         : flag == "xbboth" ? eng.xb_wait() : flag == "xbprep" ? eng.xb_prep() : flag == "xbfold" ? eng.xb_fold() : flag == "xbpub" ? eng.xb_publish() : flag == "xbwarm" ? eng.xb_warm() != 0 : flag == "xbwarmo" ? eng.xb_warm_o() != 0 : flag == "moegrid" ? true : flag == "moepipe" ? false : flag == "xbilp" ? eng.xb_postilp() : flag == "xbset" ? eng.xb_wait()
                         : flag == "pfx" ? eng.prefill_xchg() : flag == "pfil" ? eng.prefill_interleave()
                         : flag == "pfidx" ? eng.prefill_index_tile()
                         : flag == "pftxuc" ? eng.prefill_tx_uncached()
                         : flag == "pfmsa" ? eng.prefill_msa_batch()
                         : flag == "x16fmt" ? eng.prefill_exchange_f16()
                         : flag == "pfheadless" ? eng.prefill_headless()
                         : flag == "pfdensemlp" ? eng.prefill_dense_mlp()
                         : flag == "pfattn4" ? eng.prefill_attend4()
                         : flag == "pfidxconc" ? eng.prefill_index_concurrent() != 0
                         : flag == "pfrouter" ? eng.prefill_router_batch()
                         : flag == "pfxip" ? eng.prefill_inplace()
                         : eng.shared_first();
    const bool pfx0 = eng.prefill_xchg(), pfxip0 = eng.prefill_inplace();
    const bool msa0 = eng.prefill_msa_batch(), att0 = eng.prefill_attend4(), rtr0 = eng.prefill_router_batch();  // pfall restores these
    const unsigned router_rows0 = eng.prefill_router_rows();  // pfrouterrows restores it
    const bool xb = flag == "xbwait" || flag == "xbinplace" || flag == "xbboth" || flag == "xbprep" || flag == "xbfold" || flag == "xbpub" || flag == "xbwarm" || flag == "xbwarmo" || flag == "moegrid" || flag == "moepipe" || flag == "xbilp" || flag == "xbset";
    const bool xb_w0 = eng.xb_wait(), xb_i0 = eng.xb_inplace(), xb_p0 = eng.xb_prep(), xb_u0 = eng.xb_publish();
    const unsigned xb_m0 = eng.xb_warm(), xb_o0 = eng.xb_warm_o();
    const auto xb_oc0 = eng.xb_warm_o_count();
    const char* grid_env = ::strix::levers::raw("STRIX_MMX_MOE_TIGHT_GRID");
    const std::string grid0 = grid_env != nullptr ? grid_env : "";
    const bool xb_l0 = eng.xb_postilp();
    const auto xb_lc0 = eng.xb_postilp_count();
    const auto xb_pc0 = eng.xb_prep_count(), xb_uc0 = eng.xb_publish_count(), xb_mc0 = eng.xb_warm_count();  // decode: both flags restored as they were (saved before any set())
    const auto xb_c0 = eng.xb_counts();
    std::vector<double> ttft[2], step_ms[2];
    std::vector<std::uint32_t> first(6);
    std::vector<std::uint64_t> states, outs;  // per arm: K/V/IK state FNV, final-rows FNV (this rank only; never in the cross-rank hash)
    const bool hash_state = ((flag == "pfattn4" || flag == "pfmsa" || flag == "pfheadless" || flag == "x16fmt" || flag == "pfdensemlp" || flag == "pfflashkeys" || flag == "pfmsaflash" || flag == "pfmsarework" || flag == "mtfit" || flag == "core8" || flag == "pftab" || flag == "pfgufuse" || flag == "pftails" || flag == "pfgpre" || flag == "pfpair" || flag == "pfidx" || flag == "pftxuc" || flag == "pfpipe" || flag == "pfrouter" || flag == "pfrouterrows" || flag == "core8v2" || flag == "pfidxconc" || flag == "pfkvtile" || flag == "pftiled" || flag == "pfall")) || (state_fnv_on() && (flag == "pfx" || flag == "pfil" || flag == "pfxip" || ::strix::levers::raw("STRIX_MM_AB_STATE") != nullptr));
    // pfattn4 / pfmsa / pfmsarework / mtfit / core8 / pftab / pfgufuse / pfidx / pftxuc / pfrouter / pfidxconc / pfkvtile / pftiled: A B A B A B A (every B bracketed by two A prefills); the other prefill flags: A B A B A B
    const int prefills = flag == "attn" || flag == "linears" || flag == "xfer" || flag == "idxdec" || flag == "idxconc" || flag == "xbfold" || flag == "xbwait" || flag == "xbinplace" || flag == "xbboth" || flag == "xbprep" || flag == "xbpub" || flag == "xbwarm" || flag == "xbwarmo" || flag == "moegrid" || flag == "moepipe" || flag == "xbilp" || flag == "xbset" ? 1 : (flag == "pfattn4" || flag == "pfmsa" || flag == "pfmsarework" || flag == "mtfit" || flag == "core8" || flag == "pftab" || flag == "pfgufuse" || flag == "pftails" || flag == "pfgpre" || flag == "pfpair" || flag == "pfidx" || flag == "pftxuc" || flag == "pfpipe" || flag == "pfrouter" || flag == "pfrouterrows" || flag == "core8v2" || flag == "pfidxconc" || flag == "pfkvtile" || flag == "pftiled" || flag == "pfall" || flag == "pfi4") ? 7 : 6;  // idxattn: both  // decode-only flags: one prefill, no TTFT cells
    first.resize(static_cast<std::size_t>(prefills));
    std::vector<std::uint64_t> dense_mlp_calls;
    for (int r = 0; r < prefills; ++r) {
        set(r % 2 == 1);
        flash_keys.begin();
        const auto [kv_requested_before, kv_applied_before] = flag == "pfkvtile"
            ? eng.prefill_kv_tile_counts() : std::array<std::uint64_t, 2>{};
        const auto dense_before = eng.prefill_dense_mlp_count();
        const auto headless_before = eng.prefill_headless_chunks();
        const auto t0 = Clock::now();
        first[static_cast<std::size_t>(r)] = eng.prefill(0, prompt, 0);
        ttft[r % 2].push_back(secs(t0, Clock::now()));
        dense_mlp_calls.push_back(eng.prefill_dense_mlp_count() - dense_before);
        if (flag == "pfkvtile") {
            const auto [requested, applied] = eng.prefill_kv_tile_counts();
            const auto before = kv_tile::Witness{kv_requested_before, kv_applied_before};
            const bool qualified = before.verifies(eng.prefill_kv_tile(), {requested, applied});
            std::printf("rank %u ab-pfkvtile: prefill %d arm %c applied %llu/%llu K/V pairs: %s\n",
                        eng.rank(), r, r % 2 == 1 ? 'B' : 'A',
                        static_cast<unsigned long long>(applied - kv_applied_before),
                        static_cast<unsigned long long>(requested - kv_requested_before),
                        qualified ? "activation verified" : "UNQUALIFIED (tile not verified)");
            if (!qualified) g_exact_fail = true;
        }
        if (flag == "pfheadless") {
            const auto headless_after = eng.prefill_headless_chunks();
            const auto expected = eng.prefill_headless_expected(prompt.size());
            const bool qualified = strix::prefill_headless::qualified_arm(r % 2 == 1, headless_before, headless_after, expected);
            std::printf("rank %u ab-pfheadless: prefill %d arm %c cache-only chunks %llu expected %zu: %s\n",
                        eng.rank(), r, r % 2 == 1 ? 'B' : 'A',
                        static_cast<unsigned long long>(headless_after - headless_before), r % 2 == 1 ? expected : 0,
                        qualified ? "activation verified" : "UNQUALIFIED (inactive or unexpected activation)");
            if (!qualified) g_exact_fail = true;  // matching hashes alone cannot qualify this run
        }
        if (hash_state) {
            states.push_back(eng.state_fnv(0, prompt.size()));
            outs.push_back(eng.prefill_out_fnv());
            flash_keys.finish(r, states.back(), outs.back());
        }
    }
    // xb flags: A B A B A B A (every B bracketed), and matched replay: every block re-decodes the SAME positions with
    // the tokens of block 0 (teacher-forced from block 0's greedy output), so each arm does identical work (context,
    // routed experts); every replayed step must reproduce block 0's next token.
    const int blocks = xb ? 7 : 6;
    std::vector<std::uint32_t> gen{first[0]};
    std::vector<double> cell[7];
    std::size_t replay_diff = 0;
    for (int b = 0; b < blocks; ++b) {
        set(b % 2 == 1);
        for (int s = 0; s < block; ++s) {
            const auto a = Clock::now();
            if (xb && b > 0) {
                const mm::Row row{0, gen[static_cast<std::size_t>(s)], prompt.size() + static_cast<std::size_t>(s)};
                replay_diff += eng.step({&row, 1})[0] != gen[static_cast<std::size_t>(s) + 1] ? 1U : 0U;
            } else {
                const mm::Row row{0, gen.back(), prompt.size() + gen.size() - 1};
                gen.push_back(eng.step({&row, 1})[0]);
            }
            cell[b].push_back(secs(a, Clock::now()) * 1e3);
        }
    }
    if (xb) {
        std::printf("rank %u ab-%s: matched replay: %zu of %d replayed steps differ from block 0%s" "\n", eng.rank(), flag.c_str(), replay_diff,
                    (blocks - 1) * block, replay_diff == 0 ? " (IDENTICAL)" : " (DIFFER)");
        if (replay_diff != 0) g_exact_fail = true;
        for (int b = 0; b < blocks; ++b) {
            std::printf("rank %u ab-%s: cells block %d %c:", eng.rank(), flag.c_str(), b, b % 2 ? 'B' : 'A');
            for (double v : cell[b]) std::printf(" %.3f", v);
            std::printf("\n");
        }
    }
    if (flag == "pfmsaflash") {
        eng.set_prefill_msa_flash(flash0);
        eng.set_prefill_rg_rows(rg_rows0);
    }
    else if (flag == "pfmsarework") {
        eng.set_prefill_msa_rework(rework0);
        eng.set_prefill_msa_batch(msa0);
        eng.set_fused_prefill_attention(fused_prefill0);
    }
    else if (flag == "pftxuc") {
        eng.set_prefill_tx_uncached(start_arm);
        eng.set_prefill_inplace(pfxip0);
        eng.set_prefill_xchg(pfx0);
    }
    else if (flag == "pftab") eng.set_prefill_table_ring(-1);
    else if (flag == "pfgufuse") eng.set_prefill_gufuse(-1);
    else if (flag == "pftails") strix::minimax::moe::opt::set_prefill_tail_stream(-1);
    else if (flag == "pfgpre") strix::minimax::moe::opt::set_prefill_gather_prefetch(-1);
    else if (flag == "pfpair") strix::minimax::moe::opt::set_prefill_pipe_pair(-1);
    else if (flag == "pfrouterrows") {
        eng.set_prefill_router_batch(rtr0);
        eng.set_prefill_router_rows(router_rows0);
    }
    else if (flag == "core8v2") {
        eng.set_prefill_core8(-1);
        eng.set_prefill_pipe(-1);
        eng.set_prefill_mtfit(-1);
    }
    else if (flag == "pfpipe") eng.set_prefill_pipe(pipe0);
    else if (flag == "core8") {
        eng.set_prefill_core8(-1);
        eng.set_prefill_mtfit(-1);
    }
    else if (flag == "mtfit") {
        eng.set_prefill_mtfit(-1);
    }
    else if (flag == "pfidx") {
        eng.set_prefill_index_tile(start_arm);
        eng.set_prefill_msa_batch(msa0);
    }
    else if (flag == "pfkvtile") eng.set_prefill_kv_tile(kv_tile0);
    else if (flag == "pfidxconc") eng.set_prefill_index_concurrent(idx_conc0);
    else if (flag == "pftiled") strix_trellis_lab_set_wmma_tiled(-1);
    else if (flag == "pfheadless") eng.set_prefill_headless(start_arm);
    else if (flag == "pfdensemlp") eng.set_prefill_dense_mlp(start_arm);
    else if (flag == "pfflashkeys") flash_keys.restore();
    else if (flag == "pfi4") strix::minimax::moe::opt::set_prefill_iu4(-1);
    else if (flag == "pfall") {
        eng.set_prefill_msa_batch(msa0);
        eng.set_prefill_attend4(att0);
        eng.set_prefill_router_batch(rtr0);
        eng.set_prefill_mtfit(-1);
        strix_trellis_lab_set_wmma_tiled(-1);
    }
    else if (xb) {
        eng.set_xb_wait(xb_w0);
        eng.set_xb_inplace(xb_i0);
        eng.set_xb_prep(xb_p0);
        eng.set_xb_publish(xb_u0);
        eng.set_xb_warm(xb_m0);
        eng.set_xb_warm_o(xb_o0);
        if (flag == "moepipe") {
            if (had_moe_pipe) setenv("STRIX_MMX_MOE_PIPE", moe_pipe0.c_str(), 1);
            else unsetenv("STRIX_MMX_MOE_PIPE");
        }
        if (flag == "moegrid") {  // the process setting as it was
            if (grid0.empty()) unsetenv("STRIX_MMX_MOE_TIGHT_GRID");
            else setenv("STRIX_MMX_MOE_TIGHT_GRID", grid0.c_str(), 1);
        }
        eng.set_xb_postilp(xb_l0);
        std::printf("rank %u ab-%s: prep fold %llu layers, self-publish %llu exchanges, warm %llu, post-ilp %llu\n", eng.rank(), flag.c_str(),
                    static_cast<unsigned long long>(eng.xb_prep_count() - xb_pc0), static_cast<unsigned long long>(eng.xb_publish_count() - xb_uc0),
                    static_cast<unsigned long long>(eng.xb_warm_count() - xb_mc0), static_cast<unsigned long long>(eng.xb_postilp_count() - xb_lc0));
        const char* wo = ::strix::levers::raw("STRIX_MM_AB_WARM_O");
        std::printf("rank %u ab-%s: o_proj warms %llu (B = %s MB)\n", eng.rank(), flag.c_str(),
                    static_cast<unsigned long long>(eng.xb_warm_o_count() - xb_oc0), wo != nullptr ? wo : "8");
        const auto c1 = eng.xb_counts();
        std::printf("rank %u ab-%s: path activation: in-kernel wait %llu, in-place producer %llu exchanges\n", eng.rank(), flag.c_str(),
                    static_cast<unsigned long long>(c1.first - xb_c0.first), static_cast<unsigned long long>(c1.second - xb_c0.second));
    } else set(start_arm);
    if (reference != nullptr && !reference->empty()) {
        const std::size_t m = std::min(reference->size(), gen.size());
        const bool same = std::equal(gen.begin(), gen.begin() + static_cast<long>(m), reference->begin());
        std::printf("rank %u ab-%s: first %zu tokens vs the plain session: %s\n", eng.rank(), flag.c_str(), m,
                    same ? "IDENTICAL" : "DIFFER");
        if (!same) g_exact_fail = true;
    }
    bool same_first = true;
    for (auto f : first) same_first &= f == first[0];
    std::printf("rank %u ab-%s: prompt %zu, TTFT off", eng.rank(), flag.c_str(), prompt.size());
    for (double t : ttft[0]) std::printf(" %.3f", t);
    std::printf(" s | on");
    for (double t : ttft[1]) std::printf(" %.3f", t);
    std::printf(" s; prefill tokens identical across arms: %s\n", same_first ? "yes" : "NO");
    if (!states.empty()) {
        bool same_state = true, same_out = true;
        for (auto st : states) same_state &= st == states[0];
        for (auto o : outs) same_out &= o == outs[0];
        std::printf("rank %u ab-%s: prefill state fnv per arm (A B A B ...):", eng.rank(), flag.c_str());
        for (auto st : states) std::printf(" %016llx", static_cast<unsigned long long>(st));
        std::printf(" -> identical: %s\n", same_state ? "yes" : "NO");
        std::printf("rank %u ab-%s: prefill final-rows fnv per arm (A B A B ...):", eng.rank(), flag.c_str());
        for (auto o : outs) std::printf(" %016llx", static_cast<unsigned long long>(o));
        std::printf(" -> identical: %s\n", same_out ? "yes" : "NO");
        if (!same_state || !same_out) g_exact_fail = true;
    }
    if (!same_first) g_exact_fail = true;
    if (flag == "pfdensemlp") {
        bool covered = true;
        std::printf("rank %u ab-%s: candidate calls per prefill (A B A B ...):", eng.rank(), flag.c_str());
        for (std::size_t i = 0; i < dense_mlp_calls.size(); ++i) {
            const auto calls = dense_mlp_calls[i];
            std::printf(" %llu", static_cast<unsigned long long>(calls));
            covered &= i % 2 == 0 ? calls == 0 : calls > 0;
        }
        std::printf(" -> %s\n", covered ? "COVERED (A=0, B>0)" : "UNQUALIFIED (requires A=0 and B>0 on every prefill; fallback equality only)");
        if (!covered) g_exact_fail = true;
    }
    std::printf("rank %u ab-%s: decode ms/token median per block (A=off, B=on):", eng.rank(), flag.c_str());
    for (int b = 0; b < blocks; ++b) {
        // drop the block's first 2 steps (arm switch)
        std::vector<double> v(cell[b].begin() + std::min<long>(2, static_cast<long>(cell[b].size()) - 1), cell[b].end());
        std::printf(" %c %.2f", b % 2 ? 'B' : 'A', median(v));
    }
    std::printf("\nrank %u ab-%s: tokens fnv %016llx\n", eng.rank(), flag.c_str(), static_cast<unsigned long long>(fnv(gen.data(), gen.size() * 4)));
    std::fflush(stdout);
    return fnv(gen.data(), gen.size() * 4, fnv(first.data(), first.size() * 4));
}

// Decode vs teacher-forced (equivalence check): the logits of decode step t (prefill of the first L - K tokens, then steps
// fed with the TRUE tokens) must match the teacher-forced logits of row t (one prefill of all L tokens, G4 form).
// Identities differ (decode strix_gemv, prefill strix_gemm), so the rows agree to rounding, not bitwise; a decode-path
// bug shows as a large relative difference and argmax disagreements. Rank 0 compares its vocabulary half.
void decode_check(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, std::size_t k) {
    const std::size_t L = prompt.size();
    if (k == 0 || k >= L) throw std::invalid_argument("--decode-check: 0 < K < prompt length");
    std::vector<std::uint32_t> rows(k);
    for (std::size_t j = 0; j < k; ++j) rows[j] = static_cast<std::uint32_t>(L - k + j);
    const auto full = eng.gate_logits(prompt, rows);  // rank 0: [k][vocab]
    const auto [id0, vn] = eng.vocab_range();
    (void)eng.prefill(0, std::span(prompt).first(L - k), 0);
    double worst = 0, sum = 0;
    std::size_t agree = 0, agree_tf_text = 0, agree_dec_text = 0;
    std::printf("rank %u decode-check %s: L %zu K %zu (rank 0 half: ids [%u, %u))\n", eng.rank(), name.c_str(), L, k, id0, id0 + vn);
    for (std::size_t j = 0; j < k; ++j) {
        const std::uint64_t pos = L - k + j;
        const mm::Row row{0, prompt[pos], pos};
        const std::uint32_t dec = eng.step({&row, 1})[0];
        const auto half = eng.last_logits(1);
        if (eng.rank() != 0) continue;
        const float* tf = full.data() + j * 200064;
        double num = 0, den = 0, mx = 0;
        for (std::uint32_t i = 0; i < vn; ++i) {
            const double d = static_cast<double>(half[i]) - tf[id0 + i];
            num += d * d;
            den += static_cast<double>(tf[id0 + i]) * tf[id0 + i];
            mx = std::max(mx, std::fabs(d));
        }
        const auto tf_arg = static_cast<std::uint32_t>(std::max_element(tf, tf + 200064) - tf);
        const double rel = std::sqrt(num / std::max(den, 1e-300));
        worst = std::max(worst, rel);
        sum += rel;
        agree += dec == tf_arg ? 1U : 0U;
        const std::uint32_t text = pos + 1 < L ? prompt[pos + 1] : 0xFFFFFFFFU;
        agree_tf_text += tf_arg == text ? 1U : 0U;
        agree_dec_text += dec == text ? 1U : 0U;
        std::printf("rank 0 decode-check %s: pos %llu rel_l2 %.3e max_abs %.3e argmax decode %u tf %u text %u\n", name.c_str(),
                    static_cast<unsigned long long>(pos), rel, mx, dec, tf_arg, text);
    }
    if (eng.rank() == 0)
        std::printf("rank 0 decode-check %s: SUMMARY rel_l2 mean %.3e max %.3e; argmax decode == tf %zu/%zu; top-1 == text: tf %zu, decode %zu\n",
                    name.c_str(), sum / static_cast<double>(k), worst, agree, k, agree_tf_text, agree_dec_text);
    std::fflush(stdout);
}

// The quality gate reads the raw vocabulary slice of each true-token decode step.
void decode_dump(mm::Engine& eng, const std::string& spec) {
    const auto split = spec.rfind(':');
    std::size_t count = 0;
    if (split == std::string::npos || split == 0U) throw std::invalid_argument("--decode-dump expects PROMPT.u32:K");
    const auto end = spec.data() + spec.size();
    const auto parsed = std::from_chars(spec.data() + split + 1U, end, count);
    if (parsed.ec != std::errc{} || parsed.ptr != end || count == 0U)
        throw std::invalid_argument("--decode-dump expects a positive K");

    const auto path = spec.substr(0, split);
    const auto name = path.substr(path.find_last_of("/\\") + 1U);
    const auto prompt = read_u32(path);
    if (count >= prompt.size()) throw std::invalid_argument("--decode-dump: K must be smaller than the prompt length");
    const char* prefix = strix::envcfg::text("STRIX_MM_QUALITY_OUT");
    const bool has_prefix = prefix != nullptr && *prefix != '\0';
    const std::string output = has_prefix ? std::string(prefix) + "-" + name + "-tf-r" +
        std::to_string(eng.rank()) + ".f32" : std::string{};
    std::ofstream dump;
    if (has_prefix) dump.open(output, std::ios::binary);
    const bool ready = has_prefix && dump.is_open();
    const auto peer_ready = eng.peer(ready ? 1U : 0U);
    if (!ready || peer_ready == 0U)
        throw std::runtime_error("--decode-dump: both ranks need a writable STRIX_MM_QUALITY_OUT prefix");

    const auto prefill_rows = prompt.size() - count;
    (void)eng.prefill(0, std::span(prompt).first(prefill_rows), 0);
    for (std::size_t pos = prefill_rows; pos < prompt.size(); ++pos) {
        const mm::Row row{0, prompt[pos], pos};
        (void)eng.step({&row, 1});
        const auto logits = eng.last_logits(1);
        dump.write(reinterpret_cast<const char*>(logits.data()),
                   static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }
    dump.close();
    const auto peer_written = eng.peer(dump ? 1U : 0U);
    if (!dump || peer_written == 0U) throw std::runtime_error("--decode-dump: output write failed on at least one rank");
    std::printf("rank %u decode-dump %s: %zu rows -> %s\n", eng.rank(), name.c_str(), count, output.c_str());
}

// Split-producer chunk frames A/B in one process (--split-ab PROMPT.u32:STEPS:R1,R2,...): per R, R slots (copies of the prompt's
// prefill, one row each) and 7 blocks A B A B A B A (A = Engine::set_split_frame(0), B = 1) of STEPS R-row decode steps.
// Block 0 decodes greedily; blocks 1..6 re-decode the SAME positions teacher-forced with block 0's tokens and must
// reproduce its next tokens (every row). Both ranks run the same schedule, so the override flips at the same step.
void split_ab(mm::Engine& eng, const std::vector<std::uint32_t>& prompt, int steps, const std::vector<unsigned>& rs, std::uint32_t slots) {
    if (steps < 2 || prompt.empty()) throw std::invalid_argument("--split-ab: STEPS >= 2 and a non-empty prompt");
    const std::size_t P = prompt.size();
    for (unsigned R : rs) {
        if (R == 0 || R > slots) throw std::invalid_argument("--split-ab: 1 <= R <= slots");
        eng.set_split_frame(0);
        const auto t0 = Clock::now();
        const std::uint32_t first = eng.prefill(0, prompt, 0);
        const double pf = secs(t0, Clock::now());
        for (unsigned i = 1; i < R; ++i) eng.copy_slot(i, 0, P);
        std::printf("rank %u split-ab R=%u: prefill %.3f s (%zu tokens)\n", eng.rank(), R, pf, P);
        std::vector<std::vector<std::uint32_t>> gen(R, std::vector<std::uint32_t>{first});  // per row: input token, then outputs
        std::vector<double> cell[7];
        std::size_t diff = 0;
        std::vector<mm::Row> rows(R);
        for (int b = 0; b < 7; ++b) {
            eng.set_split_frame(b % 2 == 1 ? 1 : 0);
            for (int k = 0; k < steps; ++k) {
                for (unsigned r = 0; r < R; ++r) rows[r] = {r, gen[r][static_cast<std::size_t>(k)], P + static_cast<std::size_t>(k)};
                const auto a = Clock::now();
                const auto out = eng.step(rows);
                cell[b].push_back(secs(a, Clock::now()) * 1e3);
                for (unsigned r = 0; r < R; ++r) {
                    if (b == 0) gen[r].push_back(out[r]);
                    else diff += out[r] != gen[r][static_cast<std::size_t>(k) + 1] ? 1U : 0U;
                }
            }
        }
        eng.set_split_frame(-1);
        double m[7];
        for (int b = 0; b < 7; ++b) m[b] = median(std::vector<double>(cell[b].begin() + 1, cell[b].end()));
        const double a = median({m[0], m[2], m[4], m[6]}), bb = median({m[1], m[3], m[5]});
        if (eng.rank() == 0)
            std::printf("split-ab R=%u ctx=%zu A %.3f B %.3f delta %+.3f (%+.2f%%) A-blocks %.3f,%.3f,%.3f,%.3f B-blocks %.3f,%.3f,%.3f replay-diff %zu\n",
                        R, P, a, bb, bb - a, (bb - a) / a * 100.0, m[0], m[2], m[4], m[6], m[1], m[3], m[5], diff);
        std::printf("rank %u split-ab R=%u: matched replay %zu differences%s\n", eng.rank(), R, diff, diff == 0 ? " (IDENTICAL)" : " (DIFFER)");
        if (diff != 0) g_exact_fail = true;
        std::fflush(stdout);
    }
    eng.set_split_frame(-1);
}

// Batched decode: row i starts at position L - 8 i (teacher-forced first input = prompt[L - 8 i]) in slot i, whose
// cache holds positions < L - 8 i (one prefill of the prompt in slot 0, copied). Each row's tokens in an N-row step
// must equal the same row run alone (batch invariance).
// Per-row cost of a speculative verify: verify-shaped steps = one slot, R consecutive rows (a
// fully accepted DSpark window, as spec_session's step(rows)). After the prefill, 8 plain greedy steps give the true
// tokens gen[0..8] at positions P..P+7 and their logits; a window of R rows (tokens gen[0..R-1]) must return gen[1..R]
// (tokens == plain greedy) and is timed in alternating rounds with the exchange module on / off (when loaded). Then one
// traced pass per arm (StepTrace: GPU time per phase summed over layers, routed experts per MoE layer -> distinct
// experts per layer, i.e. the expert slices read). Writes OUT/vtrace-NAME-rank<r>.tsv (one line per traced step and layer).
std::uint64_t verify_trace(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, int reps,
                           const std::vector<unsigned>& rs, const std::string& out_dir) {
    const std::uint64_t P = prompt.size();
    std::vector<std::uint32_t> gen{eng.prefill(0, prompt, 0)};
    std::vector<std::uint64_t> alone_fnv;  // logits of each plain step (row alone)
    const auto vr = eng.vocab_range();
    for (int i = 0; i < 8; ++i) {
        const mm::Row row{0, gen.back(), P + gen.size() - 1};
        gen.push_back(eng.step({&row, 1})[0]);
        const auto lg = eng.last_logits(1);
        alone_fnv.push_back(fnv(lg.data(), lg.size() * 4));
    }
    std::uint64_t h = fnv(gen.data(), gen.size() * 4);
    std::size_t mismatched = 0, windows = 0;
    std::map<unsigned, std::uint64_t> win_fnv;   // logits of the R-row window (untraced), for the traced == untraced check
    std::map<unsigned, std::size_t> alone_same;  // rows of the window whose logits are bitwise those of the row alone
    auto window = [&](unsigned R) {
        std::vector<mm::Row> rows;
        for (unsigned i = 0; i < R; ++i) rows.push_back({0, gen[i], P + i});
        const auto a = Clock::now();
        const auto g = eng.step(rows);
        const double ms = secs(a, Clock::now()) * 1e3;
        ++windows;
        for (unsigned i = 0; i < R; ++i) mismatched += g[i] != gen[i + 1] ? 1U : 0U;
        return ms;
    };
    auto logits_fnv = [&](unsigned R) {
        const auto lg = eng.last_logits(R);
        std::size_t same = 0;
        for (unsigned i = 0; i < R; ++i) same += fnv(lg.data() + i * vr.second, vr.second * 4) == alone_fnv[i] ? 1U : 0U;
        alone_same[R] = same;
        return fnv(lg.data(), lg.size() * 4);
    };
    const bool can_ab = eng.xfer();
    const int arms = can_ab ? 2 : 1;
    std::map<std::pair<int, unsigned>, std::vector<double>> cell;  // (arm: 0 = the load's state, 1 = xfer off), R -> ms
    for (unsigned R : rs) {  // warm every shape once, and the reference logits
        window(R);
        win_fnv[R] = logits_fnv(R);
    }
    for (int round = 0; round < 3 * arms; ++round) {  // A B A B A B (A = the load's state)
        const int arm = round % arms;
        if (can_ab) eng.set_xfer(arm == 0);
        for (std::size_t j = 0; j < rs.size(); ++j) {  // ascending on even rounds of an arm, descending on odd ones
            const unsigned R = (round / arms) % 2 == 0 ? rs[j] : rs[rs.size() - 1 - j];
            for (int k = 0; k < reps; ++k) cell[{arm, R}].push_back(window(R));
        }
    }
    if (can_ab) eng.set_xfer(true);
    const double r1 = rs.empty() ? 0.0 : median(cell[{0, rs[0]}]);
    for (int arm = 0; arm < arms; ++arm)
        for (unsigned R : rs) {
            const auto& c = cell[{arm, R}];
            const double m = median(c);
            std::printf("rank %u vt %s: R=%u %s median %.2f ms (min %.2f, max %.2f, n %zu); vs R=%u %+.2f ms = %+.2f ms/extra row\n",
                        eng.rank(), name.c_str(), R, arm == 0 ? (can_ab ? "xfer=on " : "start   ") : "xfer=off", m,
                        *std::min_element(c.begin(), c.end()), *std::max_element(c.begin(), c.end()), c.size(), rs[0],
                        m - r1, R > rs[0] ? (m - r1) / (R - rs[0]) : 0.0);
        }
    std::ofstream tsv(out_dir + "/vtrace-" + name + "-rank" + std::to_string(eng.rank()) + ".tsv");
    tsv << "arm\tR\tlayer\tattn_proj\tmsa\to_proj\tx_attn\tffn\tx_ffn\tdistinct_experts\n";
    eng.set_trace(true);
    for (int arm = 0; arm < arms; ++arm) {
        if (can_ab) eng.set_xfer(arm == 0);
        for (unsigned R : rs) {
            window(R);  // two traced steps: the second one is reported
            window(R);
            const auto lf = logits_fnv(R);
            const mm::StepTrace& t = eng.last_trace();
            constexpr unsigned NP = mm::StepTrace::kPhases;
            std::array<double, NP> sum{};
            double ffn_dense = 0;
            std::size_t slices = 0, dmin = 1000, dmax = 0, moe_layers = 0;
            const std::size_t layers = t.layer_ms.size() / NP;
            for (std::size_t L = 0; L < layers; ++L) {
                for (unsigned p = 0; p < NP; ++p) sum[p] += t.layer_ms[L * NP + p];
                std::array<bool, 128> seen{};
                std::size_t d = 0;
                for (std::size_t i = 0; i < std::size_t{R} * 4; ++i) {
                    const std::uint32_t e = t.routes[L * R * 4 + i];
                    if (e < 128 && !seen[e]) {
                        seen[e] = true;
                        ++d;
                    }
                }
                const bool moe = L >= 3;
                if (moe) {
                    slices += d;
                    dmin = std::min(dmin, d);
                    dmax = std::max(dmax, d);
                    ++moe_layers;
                } else {
                    ffn_dense += t.layer_ms[L * NP + 4];
                }
                tsv << (arm == 0 ? (can_ab ? "on" : "start") : "off") << '\t' << R << '\t' << L;
                for (unsigned p = 0; p < NP; ++p) tsv << '\t' << t.layer_ms[L * NP + p];
                tsv << '\t' << (moe ? d : 0) << '\n';
            }
            std::printf("rank %u vt %s trace R=%u %s: GPU %.2f ms = attn_proj %.2f msa %.2f o_proj %.2f x_attn %.2f ffn %.2f "
                        "(dense %.2f, moe %.2f) x_ffn %.2f head %.2f; distinct experts/MoE layer %.2f (min %zu max %zu), "
                        "%zu expert slices; logits %s untraced, rows == alone %zu/%u\n",
                        eng.rank(), name.c_str(), R, arm == 0 ? (can_ab ? "xfer=on " : "start   ") : "xfer=off", t.total_ms, sum[0],
                        sum[1], sum[2], sum[3], sum[4], ffn_dense, sum[4] - ffn_dense, sum[5], t.head_ms,
                        static_cast<double>(slices) / static_cast<double>(std::max<std::size_t>(moe_layers, 1)), dmin, dmax, slices,
                        lf == win_fnv[R] ? "==" : "!=", alone_same[R], R);
            // logits are this rank's vocabulary half: only the per-rank verdicts enter the cross-rank hash
            const std::size_t verdict = (lf == win_fnv[R] ? 1U : 0U) + 2U * alone_same[R];
            h = fnv(&verdict, sizeof(verdict), h);
        }
    }
    eng.set_trace(false);
    if (can_ab) eng.set_xfer(true);
    std::printf("rank %u vt %s: %zu windows, %zu rows != plain greedy -> tokens %s\n", eng.rank(), name.c_str(), windows,
                mismatched, mismatched == 0 ? "IDENTICAL" : "DIFFER");
    std::fflush(stdout);
    h = fnv(&mismatched, sizeof(mismatched), h);
    return h;
}

std::uint64_t batch(mm::Engine& eng, const std::vector<std::uint32_t>& prompt, int steps, const std::vector<unsigned>& ns,
                    std::uint32_t slots) {
    const unsigned nmax = *std::max_element(ns.begin(), ns.end());
    if (nmax > slots || nmax > 8) throw std::invalid_argument("batch N > slots");
    const std::size_t L = prompt.size() - 1;
    (void)eng.prefill(0, std::span(prompt).first(L), 0);  // slot i keeps positions < L - 8 i of it
    for (unsigned i = 1; i < nmax; ++i) eng.copy_slot(i, 0, L);
    auto run = [&](const std::vector<unsigned>& which, std::vector<double>& dt) {
        std::vector<std::vector<std::uint32_t>> toks(which.size());
        std::vector<mm::Row> rows(which.size());
        for (std::size_t r = 0; r < which.size(); ++r) rows[r] = {which[r], prompt[L - 8 * which[r]], L - 8 * which[r]};
        for (int s = 0; s < steps; ++s) {
            const auto a = Clock::now();
            const auto out = eng.step(rows);
            dt.push_back(secs(a, Clock::now()));
            for (std::size_t r = 0; r < rows.size(); ++r) {
                toks[r].push_back(out[r]);
                rows[r].token = out[r];
                ++rows[r].pos;
            }
        }
        return toks;
    };
    std::vector<std::vector<std::uint32_t>> alone(nmax);
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned i = 0; i < nmax; ++i) {
        std::vector<double> dt;
        alone[i] = run({i}, dt)[0];
        h = fnv(alone[i].data(), alone[i].size() * 4, h);
    }
    bool all_ok = true;
    for (unsigned n : ns) {
        std::vector<unsigned> which(n);
        std::iota(which.begin(), which.end(), 0U);
        std::vector<double> dt;
        const auto toks = run(which, dt);
        unsigned same = 0;
        for (unsigned i = 0; i < n; ++i) same += toks[i] == alone[i] ? 1U : 0U;
        all_ok &= same == n;
        const std::size_t from = std::min<std::size_t>(7, dt.size() - 1);
        const double med = median(std::vector<double>(dt.begin() + static_cast<long>(from), dt.end()));
        std::printf("rank %u batch N=%u: %d steps at ctx ~%zu: median %.2f ms/step = %.2f tok/s aggregate (%.2f per row); "
                    "rows == alone: %u/%u\n", eng.rank(), n, steps, L, med * 1e3, n / med, 1.0 / med, same, n);
        std::uint64_t hn = 14695981039346656037ULL;  // this N's tokens, every row (cross-process comparisons)
        for (const auto& t : toks) hn = fnv(t.data(), t.size() * 4, hn);
        std::printf("rank %u batch N=%u: tokens fnv %016llx\n", eng.rank(), n, static_cast<unsigned long long>(hn));
        std::fflush(stdout);
    }
    std::printf("rank %u batch: alone tokens fnv %016llx\n", eng.rank(), static_cast<unsigned long long>(h));
    std::printf("rank %u batch: batch invariance %s\n", eng.rank(), all_ok ? "IDENTICAL" : "DIFFER");
    return h;
}

}  // namespace

// decode exchange boundary exactness (--xb-check PROMPT.u32:K:N[:v]): teacher-forced decode of K steps with N rows per step,
// once per flag configuration (in-kernel wait, in-place producer) = 00, 10, 01, 11; this rank's logits of every step
// must be bitwise those of configuration 00 (same process, same state). Rows: N slots with staggered prefixes
// (slot i prefilled with the first L - K - i tokens), or with ':v' one slot and N consecutive positions per step (a
// verify window). Prints the activation counts of each configuration (the paths really ran).
void xb_check(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, std::size_t k, unsigned n, bool verify) {
    const std::size_t L = std::min<std::size_t>(prompt.size(), 192);  // short prefixes: configurations x N prefills per check
    const std::size_t need = verify ? k * n + 1 : k + n + 1;
    if (n == 0 || n > 8 || L <= need) throw std::invalid_argument("--xb-check: 1 <= N <= 8 and the prompt must be longer than the window");
    const bool w0 = eng.xb_wait(), i0 = eng.xb_inplace(), p0x = eng.xb_prep(), u0 = eng.xb_publish();
    const unsigned m0 = eng.xb_warm();
    const bool l0 = eng.xb_postilp();
    const char* cw = ::strix::levers::raw("STRIX_MM_XB_CHECK_WARM");  // MB used by the warm configurations (default 8)
    const unsigned warm_mb = cw != nullptr ? static_cast<unsigned>(std::strtoul(cw, nullptr, 10)) : 8U;
    const unsigned o0 = eng.xb_warm_o();
    const char* co = ::strix::levers::raw("STRIX_MM_XB_CHECK_WARM_O");  // MB used by the o_proj warm configurations (default 8)
    const unsigned warm_o_mb = co != nullptr ? static_cast<unsigned>(std::strtoul(co, nullptr, 10)) : 8U;
    const char* grid_env = ::strix::levers::raw("STRIX_MMX_MOE_TIGHT_GRID");
    const std::string grid0 = grid_env != nullptr ? grid_env : "";
    // Configurations: STRIX_MM_XB_CHECK_SET = comma list of flag sets (w wait, i inplace, p prep, u self-publish, m warm;
    // o o_proj warm, g tight MoE grid, f routed gate/up + down pipeline (form STRIX_MM_XB_CHECK_PIPE, default 2); '-' none; the first one is the reference), e.g. "-,w,i,iu,p,m,ip,wiupm";
    // unset: the 4 (wait, inplace) sets.
    const std::string pipe_form = ::strix::levers::raw("STRIX_MM_XB_CHECK_PIPE") != nullptr ? ::strix::levers::raw("STRIX_MM_XB_CHECK_PIPE") : "2";
    const char* xpipe_env = ::strix::levers::raw("STRIX_MMX_MOE_PIPE");
    const std::string xpipe0 = xpipe_env != nullptr ? xpipe_env : "";
    const bool had_xpipe = xpipe_env != nullptr;
    struct Cfg { std::string label; bool w, i, p, u, m, l, o, g, f; };
    std::vector<Cfg> cfgs;
    std::string set_list = ::strix::levers::raw("STRIX_MM_XB_CHECK_SET") != nullptr ? ::strix::levers::raw("STRIX_MM_XB_CHECK_SET") : "";
    const bool legacy = set_list.empty();
    if (legacy) set_list = "-,w,i,wi";
    for (std::size_t pos = 0; pos <= set_list.size();) {
        const std::size_t c = std::min(set_list.find(',', pos), set_list.size());
        const std::string t = set_list.substr(pos, c - pos);
        auto has = [&](char x) { return t.find(x) != std::string::npos; };
        if (!t.empty()) cfgs.push_back({t, has('w'), has('i'), has('p'), has('u'), has('m'), has('l'), has('o'), has('g'), has('f')});
        pos = c + 1;
    }
    std::uint64_t ref = 0;
    bool all_same = true;
    for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
        const Cfg& g = cfgs[ci];
        eng.set_xb_wait(g.w);
        eng.set_xb_inplace(g.i);
        eng.set_xb_prep(g.p);
        eng.set_xb_publish(g.u);
        eng.set_xb_warm(g.m ? warm_mb : 0U);
        eng.set_xb_postilp(g.l);
        eng.set_xb_warm_o(g.o ? warm_o_mb : 0U);
        setenv("STRIX_MMX_MOE_TIGHT_GRID", g.g ? "1" : "0", 1);
        setenv("STRIX_MMX_MOE_PIPE", g.f ? pipe_form.c_str() : "0", 1);
        const auto co0 = eng.xb_warm_o_count();
        const auto cl0 = eng.xb_postilp_count();
        const auto c0 = eng.xb_counts();
        const auto cp0 = eng.xb_prep_count(), cu0 = eng.xb_publish_count(), cm0 = eng.xb_warm_count();
        std::uint64_t h = 14695981039346656037ULL;
        std::vector<mm::Row> rows(n);
        if (verify) {
            const std::size_t p0 = L - k * n;
            (void)eng.prefill(0, std::span(prompt).first(p0), 0);
            for (std::size_t j = 0; j < k; ++j) {
                for (unsigned r = 0; r < n; ++r) {
                    const std::size_t pos = p0 + j * n + r;
                    rows[r] = mm::Row{0, prompt[pos], pos};
                }
                (void)eng.step(rows);
                const auto lg = eng.last_logits(n);
                h = fnv(lg.data(), lg.size() * 4, h);
            }
        } else {
            for (unsigned i = 0; i < n; ++i) (void)eng.prefill(i, std::span(prompt).first(L - k - i), 0);
            for (std::size_t j = 0; j < k; ++j) {
                for (unsigned i = 0; i < n; ++i) {
                    const std::size_t pos = L - k - i + j;
                    rows[i] = mm::Row{i, prompt[pos], pos};
                }
                (void)eng.step(rows);
                const auto lg = eng.last_logits(n);
                h = fnv(lg.data(), lg.size() * 4, h);
            }
        }
        const auto c1 = eng.xb_counts();
        if (ci == 0) ref = h;
        all_same &= h == ref;
        char label[64];
        if (legacy) std::snprintf(label, sizeof label, "wait=%u inplace=%u", g.w ? 1U : 0U, g.i ? 1U : 0U);
        else std::snprintf(label, sizeof label, "set=%s", g.label.c_str());
        std::printf("rank %u xb-check %s N%u%s K%zu cfg %s: logits fnv %016llx %s (in-kernel wait %llu, in-place %llu exchanges, prep %llu layers, self-publish %llu exchanges, warm %llu, post-ilp %llu)\n",
                    eng.rank(), name.c_str(), n, verify ? " verify" : "", k, label, static_cast<unsigned long long>(h),
                    h == ref ? "== cfg 00" : "DIFFER", static_cast<unsigned long long>(c1.first - c0.first),
                    static_cast<unsigned long long>(c1.second - c0.second), static_cast<unsigned long long>(eng.xb_prep_count() - cp0),
                    static_cast<unsigned long long>(eng.xb_publish_count() - cu0), static_cast<unsigned long long>(eng.xb_warm_count() - cm0),
                    static_cast<unsigned long long>(eng.xb_postilp_count() - cl0));
        if (g.o || g.g)
            std::printf("rank %u xb-check %s N%u%s K%zu cfg %s: o_proj warms %llu, tight grid %u\n", eng.rank(), name.c_str(), n,
                        verify ? " verify" : "", k, label, static_cast<unsigned long long>(eng.xb_warm_o_count() - co0), g.g ? 1U : 0U);
    }
    eng.set_xb_warm_o(o0);
    if (grid0.empty()) unsetenv("STRIX_MMX_MOE_TIGHT_GRID");
    else setenv("STRIX_MMX_MOE_TIGHT_GRID", grid0.c_str(), 1);
    if (had_xpipe) setenv("STRIX_MMX_MOE_PIPE", xpipe0.c_str(), 1);
    else unsetenv("STRIX_MMX_MOE_PIPE");
    eng.set_xb_postilp(l0);
    eng.set_xb_prep(p0x);
    eng.set_xb_publish(u0);
    eng.set_xb_warm(m0);
    eng.set_xb_wait(w0);
    eng.set_xb_inplace(i0);
    std::printf("rank %u xb-check %s N%u%s: %s\n", eng.rank(), name.c_str(), n, verify ? " verify" : "", all_same ? "ALL IDENTICAL" : "EXACTNESS FAILURE");
    std::fflush(stdout);
    if (!all_same) g_exact_fail = true;
}

// selection-once exactness at long context (--sel-check PROMPT.u32:K:N[:v]): per arm (STRIX_MM_SELECT_ONCE off, then on)
// one prefill of slot 0 with the first P tokens (P = STRIX_MM_SEL_CHECK_LEN, default 17000, so every row is past the
// route's 16K threshold), slots 1..N-1 = copies of its first P - i positions, then K teacher-forced decode steps of N rows
// (or ':v' one slot, an N-row verify window per step); this rank's logits of every step must be bitwise equal across arms.
void sel_check(mm::Engine& eng, const std::string& name, const std::vector<std::uint32_t>& prompt, std::size_t k, unsigned n, bool verify) {
    const char* lenv = ::strix::levers::raw("STRIX_MM_SEL_CHECK_LEN");
    const std::size_t want = lenv != nullptr ? std::strtoull(lenv, nullptr, 10) : 17000;
    const std::size_t need = verify ? k * n : k + n;
    const std::size_t P = std::min(want, prompt.size() > need ? prompt.size() - need : 0);
    if (n == 0 || n > 8 || P < n) throw std::invalid_argument("--sel-check: 1 <= N <= 8 and the prompt must be longer than the window");
    const bool s0 = eng.select_once();
    std::uint64_t ref = 0;
    bool same = true;
    for (int arm = 0; arm < 2; ++arm) {
        eng.set_select_once(arm == 1);
        const std::uint64_t c0 = eng.select_once_count();
        (void)eng.prefill(0, std::span(prompt).first(P), 0);
        if (!verify)
            for (unsigned i = 1; i < n; ++i) eng.copy_slot(i, 0, P - i);
        std::uint64_t h = 14695981039346656037ULL;
        std::vector<mm::Row> rows(n);
        for (std::size_t j = 0; j < k; ++j) {
            for (unsigned i = 0; i < n; ++i) {
                const std::size_t pos = verify ? P + j * n + i : P - i + j;
                rows[i] = mm::Row{verify ? 0U : i, prompt[pos], pos};
            }
            (void)eng.step(rows);
            const auto lg = eng.last_logits(n);
            h = fnv(lg.data(), lg.size() * 4, h);
        }
        if (arm == 0) ref = h;
        same &= h == ref;
        std::printf("rank %u sel-check %s N%u%s K%zu P%zu select_once=%d: logits fnv %016llx %s (selection-once calls %llu)\n",
                    eng.rank(), name.c_str(), n, verify ? " verify" : "", k, P, arm, static_cast<unsigned long long>(h),
                    h == ref ? "== off" : "DIFFER", static_cast<unsigned long long>(eng.select_once_count() - c0));
    }
    eng.set_select_once(s0);
    std::printf("rank %u sel-check %s N%u%s: %s\n", eng.rank(), name.c_str(), n, verify ? " verify" : "", same ? "ALL IDENTICAL" : "EXACTNESS FAILURE");
    std::fflush(stdout);
    if (!same) g_exact_fail = true;
}

int main(int argc, char** argv) {
    // Start gate: resolves the declared device (--devices FILE, --device-id ID, STRIX_DEVICES, STRIX_DEVICE), refuses an
    // excluded or undeclared one and prints the "device:" receipt line. Without a declaration the single integrated
    // GPU of a node keeps working (declared=implicit).
    strix::device::bind_hip_main(argc, argv);
    // Defaults-on resolver before anything reads a switch; --print-effective-config prints the resolved configuration.
    try {
    namespace kvp = strix::session::kv_precision;
    const auto kv_request = kvp::extract(argc, argv);
    // The product profile word and --baseline reach the environment before cut_arguments(): its pair identity runs
    // prefill_policy(), which must see '--profile fast' (STRIX_MOE_EXPERT_GEMM=w4a4 refused it otherwise, and the
    // layer-cut identity named the exact prefill policies while the engine ran the FAST ones).
    (void)strix::minimax::defaults::export_cli_words(argc, argv);
    (void)strix::minimax::defaults::apply_implicit_profile("rank", argc, argv);  // no --profile: the model's preset
    const auto cut_args = cut_arguments(argc, argv);
    const bool print_config = strix::minimax::defaults::print_or_apply("rank", argc, argv);
    const auto kv = strix::minimax::defaults::rank_kv_resolution(kv_request, strix::envcfg::text);
    kvp::emit_receipt(kv);
    if (print_config) {
        std::printf("%s", cut_args.config.lines.c_str()); return 0;
    }
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL_DIR RANK TRANSPORT OUT_DIR [options] [--print-model-graph] [--print-plan]\n", argv[0]);
        return 2;
    }
        const auto t_start = Clock::now();
        strix::minimax::session::RunOptions session_options;
        mm::Options opt;
        opt.model_dir = argv[1];
        g_auto_model = opt.model_dir;
        const auto auto_cli = strix::minimax::defaults::parse_cli("rank", std::vector<std::string>(argv + 1, argv + argc));
        g_auto_prior = ds::serve_prior(auto_cli.dspark_prior.empty() ? ::strix::levers::raw("STRIX_MM_DSPARK_PRIOR") : auto_cli.dspark_prior.c_str(),
                                     strix::minimax::serve::serve_baseline([](const char* key) { return ::strix::levers::raw(key); }));
        opt.rank = static_cast<std::uint32_t>(std::stoul(argv[2]));
        opt.slots = 8;
        const std::string out_dir = argv[4];
        std::string gate_dir, gold_dir, tf_dir;
        unsigned gate_layers = 6;
        bool tf_write = false, session_hash_only = false;
        bool speculate = !strix::session::speculation_environment_requested_off();
        strix::serve::SamplingCli sampling;
        double deadline = 1e9;
        std::vector<std::string> sessions, batches, split_abs, ab_runs, specs, dchecks, ddumps, vtraces, offloads, offload_imports, offload_listens, xbchecks, selchecks;
        const auto& cut_cfg = cut_args.config;
        const auto& layercut_listens = cut_args.listens;
        const auto& cut_relay = cut_args.relay;
        const auto cut_relay_port = cut_args.relay_port;
        std::vector<std::string> session_hash_files;
        auto packaged_draft = strix::minimax::assets::discover_draft_dir(argv[1]);
        std::string dspark_dir = packaged_draft.string(), dspark_exl3;
        std::vector<std::string> dspark_heads;
        bool print_graph = strix::minimax::graph::requested("STRIX_PRINT_MODEL_GRAPH");
        bool print_plan = strix::minimax::graph::requested("STRIX_PRINT_EXEC_PLAN");
        for (int i = 5; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (sampling.read(a, next)) continue;
            if (a == "--print-model-graph") print_graph = true;
            else if (a == "--print-plan") print_plan = true;
            else if (a == "--gate") gate_dir = next();
            else if (a == "--gate-layers") gate_layers = static_cast<unsigned>(std::stoul(next()));
            else if (a == "--gold") gold_dir = next();
            else if (a == "--tf") tf_dir = next();
            else if (a == "--tf-write") tf_write = true;
            else if (a == "--session") sessions.push_back(next());
            else if (strix::session::speculation_opt_out_argument(a)) speculate = false;
            else if (a == "--offload") offloads.push_back(next());
            else if (a == "--offload-import") offload_imports.push_back(next());
            else if (a == "--offload-listen") offload_listens.push_back(next());
            else if (a == "--layercut-listen" || a == "--cut-relay" || a == "--cut-relay-listen" ||
                     a == "--split" || a == "--cut" || a == "--cut-block" || a == "--cut-act") (void)next();
            else if (std::string timing; strix::minimax::defaults::product_option(a, next, &timing)) {
                if (!timing.empty()) sessions.push_back("@" + timing);  // a session with per-phase timing
            }
            else if (a == "--batch") batches.push_back(next());
            else if (a == "--split-ab") split_abs.push_back(next());
            else if (a == "--verify-trace") vtraces.push_back(next());
            else if (a == "--ab") ab_runs.push_back(next());
            else if (a == "--dspark-prior") (void)next();
            else if (a == "--decode-check") dchecks.push_back(next());
            else if (a == "--decode-dump") ddumps.push_back(next());
            else if (a == "--xb-check") xbchecks.push_back(next());
            else if (a == "--sel-check") selchecks.push_back(next());
            else if (a == "--spec") specs.push_back(next());
            else if (a == "--session-hash-file") session_hash_files.push_back(next());
            else if (a == "--session-hash-only") session_hash_only = true;
            else if (a == "--dspark") dspark_dir = next();
            else if (a == "--dspark-exl3") dspark_exl3 = next();
            else if (a == "--dspark-head") dspark_heads.push_back(next());
            else if (a == "--deadline") deadline = std::stod(next());
            else if (a == "--slots") opt.slots = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--capacity") opt.capacity = std::stoull(next());
            else if (a == "--max-rows") opt.max_rows = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--unit-chunks") opt.unit_chunks = static_cast<std::uint32_t>(std::stoul(next()));  // prefill unit cap (bit-neutral)
            else if (strix::minimax::session::parse_option(session_options,a,next)) {}
            else throw std::invalid_argument("unknown option " + a);
        }
        const auto sampling_policy = sampling.policy();
        if (strix::token_sampling_enabled(sampling_policy) && (sessions.empty() || !specs.empty() ||
            !offloads.empty() || !offload_imports.empty() || !offload_listens.empty() || !layercut_listens.empty()))
            throw std::invalid_argument("sampling applies to the native --session generation path");
        if (!layercut_listens.empty()) {
            if (cut_cfg.split != lc::chain::Split::layer_cut || opt.rank >= 2 || cut_relay_port > 65535)
                throw std::invalid_argument("--layercut-listen needs layer-cut policy, rank 0/1 and valid relay port");
            // A chunk-dependent pair identity keeps the pair-alone chunk rows (the resolver made the block a multiple of
            // them) and caps unit width at a block; group width may cap it further or grouping may be disabled.
            // Units may cross block boundaries. The row-invariant FP32 identity may shrink its chunks to the block.
            if (cut_cfg.grain != 0) {
                if (cut_cfg.grain != opt.max_rows || cut_cfg.block % opt.max_rows != 0)
                    throw std::logic_error("layercut: block / pair chunk identity grain mismatch");
                opt.unit_chunks = cut_cfg.block / opt.max_rows;
            } else {
                opt.max_rows = std::min(opt.max_rows, cut_cfg.block);
                opt.unit_chunks = 1;
            }
            std::printf("%s", cut_cfg.lines.c_str());
        } else if (cut_cfg.split != lc::chain::Split::device_only)
            throw std::invalid_argument("--split: pair split execution needs --layercut-listen");
        if (dspark_dir.empty() && (!specs.empty() || session_options.draft || !dspark_exl3.empty()))
            dspark_dir = (std::filesystem::path(argv[1]) / ms::draft_data::asset_dir).string();
        const bool default_draft = speculate && !sessions.empty() && !dspark_dir.empty();
        const strix::minimax::graph::Attachments graph_attachments{
            default_draft || !specs.empty() || session_options.draft || !dspark_heads.empty() || !dspark_exl3.empty(),
            !dspark_exl3.empty(), static_cast<std::uint32_t>(dspark_heads.size())};
        if (strix::minimax::graph::inspect_or_check(opt.model_dir, opt.rank, graph_attachments, print_graph, print_plan)) return 0;
        if(!session_options.save.empty() && !session_options.load.empty()) throw std::invalid_argument("choose session save or load");
        if (session_hash_only) {
            // CPU only: no transport, HIP runtime query, engine or drafter.
            const auto warm = strix::minimax::session::prewarm(opt.model_dir,
                session_options.draft ? dspark_dir : "", dspark_exl3, "/proc/self/exe", session_hash_files);
            std::printf("session prewarm rank %u wall_s %.6f second_s %.6f cache_hits %llu cache_misses 0 all_hits=1\n",
                opt.rank, warm.wall_seconds, warm.second_seconds,
                static_cast<unsigned long long>(warm.hits));
            return 0;
        }
        // Host-path defaults (transport timeouts, prefill table ring): the one table both entry points apply
        // (mm_defaults host_defaults(); --print-effective-config prints the rows). An explicit value wins.
        strix::minimax::defaults::apply_host_defaults("rank");
        const auto capabilities = strix::minimax::defaults::transport_capabilities(
            argv[3], [](const char* key) { return strix::envcfg::lookup_unrecorded(key); });
        const auto pair_model_identity = mm::Engine::pair_model_identity(opt.model_dir);
        const auto sampling_vocab = strix::token_sampling_enabled(sampling_policy)
            ? strix::minimax::serve::MinimaxTokenizer::load(opt.model_dir + "/tokenizer.json")->vocab_size()
            : 0U;
        auto opened = strix::dist::open_pair(argv[3], opt.rank, {std::chrono::seconds(180), capabilities});
        auto transport = std::move(opened.host);
        if (!opened.receipt.empty()) std::printf("transport: %s\n", opened.receipt.c_str());
        strix::dist::Group group;
        group.transport_capabilities = capabilities;
        group.rank = opt.rank;
        group.world = opt.world;
        group.plan = 0x4d4d4531ULL;  // "MME1"
        const std::size_t max_bytes = std::max<std::size_t>(std::size_t{opt.max_rows} * kHidden, 256 * 782 * 128) * sizeof(float);
        // STRIX_MM_XFER=load|on: exchange module for decode steps (shares the host transport).
        // When a direct DeviceExchange (usb4gpu) is open, default off so decode routes through Communicator::device_exchange()
        // unless STRIX_MM_XFER explicitly opts in.
        namespace md = strix::minimax::defaults;
        const bool direct_open = opened.direct != nullptr;
        const auto xfer_mode = md::decode_exchange([](const char* key) { return strix::envcfg::lookup_unrecorded(key); }, direct_open);
        const bool xfer_load = xfer_mode != md::DecodeExchange::off;
        std::unique_ptr<strix::minimax::xfer::Exchanger> exchanger;
        if (xfer_load) {
            strix::minimax::xfer::Options xo;
            xo.rank = opt.rank;
            xo.capacity = strix::minimax::xfer::MmSchedule::row_bytes(8);
            xo.stream = nullptr;
            xo.from_env();
            exchanger = std::make_unique<strix::minimax::xfer::Exchanger>(std::make_unique<Borrowed>(*transport), xo);
            std::printf("rank %u: exchange module %s\n", opt.rank, exchanger->name().c_str());
        }
        // Unset loads the module and enables it on USB4 outside baseline mode (the resolver's baseline rule, shared
        // with the server: any STRIX_MM_BASELINE value but 0, or STRIX_BASELINE=1). When a direct DeviceExchange is
        // open, default PFX off so prefill routes through Communicator::device_exchange() unless STRIX_MM_PFX opts in.
        const bool pfx_default_on = strix::minimax::defaults::rank_pfx_default(argv[3]) && !direct_open;
        const char* raw_pfx = strix::envcfg::lookup_unrecorded("STRIX_MM_PFX");
        const bool pfx_active = raw_pfx != nullptr ? std::string_view(raw_pfx) == "on" : pfx_default_on;
        md::decline_direct_profile_wires(direct_open, xfer_mode == md::DecodeExchange::active, pfx_active);
        auto [pfx, pfx_on] = strix::minimax::pfx::open(*transport, opt.rank, opt.max_rows, !direct_open, pfx_default_on);
        if (pfx) {
            g_pfx = pfx.get();
            std::printf("rank %u: prefill exchange module %s, %s, interleave %s\n", opt.rank, pfx->name().c_str(),
                        pfx_on ? "on" : "loaded (off)",
                        ::strix::levers::raw("STRIX_MM_PF_INTERLEAVE") != nullptr && ::strix::levers::raw("STRIX_MM_PF_INTERLEAVE")[0] == '1' ? "on" : "off");
        }
        const bool borrow = xfer_load || pfx != nullptr;
        // Keep the host owner alive for both modules even when direct is present.
        // Engine module entry retires communicator work before handing it over.
        const bool lend = opened.direct != nullptr || borrow;
        auto comm_owner = std::make_unique<strix::dist::Communicator>(
            group, lend ? std::unique_ptr<strix::dist::Transport>(std::make_unique<Borrowed>(*transport)) : std::move(transport),
            std::move(opened.direct), max_bytes);
        strix::dist::Communicator& comm = *comm_owner;
        std::printf("connected: rank %u transport %s routes %s %.1f s\n", opt.rank, comm.transport_name().c_str(),
                    comm.route_text().c_str(), secs(t_start, Clock::now()));
        std::fflush(stdout);
        mm::Engine eng(opt, comm);
        if (exchanger) eng.set_exchanger(exchanger.get(), xfer_mode == md::DecodeExchange::active);
        if (pfx) eng.set_prefill_exchanger(pfx.get(), pfx_on);
        const auto lr = eng.load();
        const bool shared_tail = speculate && (!sessions.empty() || !offloads.empty() || !offload_imports.empty() ||
                                                !offload_listens.empty() || !layercut_listens.empty());
        auto decode_protocol = shared_tail ? (0x4d4d0500U | (default_draft ? 1U : 0U)) : 0U;
        if (sampling_vocab != 0U) {
            const std::uint64_t fields[]{strix::token_sampling_policy_identity(sampling_policy), sampling_policy.seed,
                                         sampling_vocab, decode_protocol};
            decode_protocol = 0x80000000U | (static_cast<std::uint32_t>(fnv(fields, sizeof fields)) & 0x7fffffffU);
        }
        eng.agree_pair(pair_model_identity, false, decode_protocol);
        std::printf("rank %u: load %.1f s, %.1f GiB read (%s), device used %.1f GiB\n", opt.rank, lr.seconds, lr.gib_read,
                    lr.direct_io ? "O_DIRECT" : "buffered", lr.device_gib);
        std::fflush(stdout);
        const bool session_cli = !session_options.prompt.empty() || !session_options.load.empty();
        if(session_cli) {
            strix::minimax::defaults::Cli cli; cli.slots=opt.slots; cli.capacity=opt.capacity; cli.max_rows=opt.max_rows;
            strix::minimax::defaults::SessionConfig config;
            try {
                config = strix::minimax::defaults::session_config(cli, [](const char* key) { return strix::envcfg::lookup_unrecorded(key); }, UINT64_MAX, true,
                    !session_options.save.empty() ? session_options.save : !session_options.load.empty() ? session_options.load : session_options.directory);
                if ((!session_options.save.empty() || !session_options.load.empty()) && !config.disk) {
                    config.enabled = false; config.reason = config.disk_reason;
                }
            } catch (const std::exception& e) { config.enabled = false; config.reason = e.what(); }
            if (!session_options.budget) session_options.budget=config.ram_bytes;
            session_options.directory=config.directory;
            session_options.max_parked=config.max_parked;
            session_options.disk_budget=config.disk_bytes;
            session_options.disk_enabled=config.disk;
            std::unique_ptr<ds::DraftFile> sf; std::unique_ptr<ds::DeviceDrafter> sd;
            auto runtime = strix::minimax::session::admit_runtime_pair({config.enabled, true, config.reason}, eng.rank(),
                [&](const strix::minimax::session::StartupVote& vote) { return strix::minimax::session::exchange_startup(eng, vote); }, [&] {
                std::fprintf(stderr, "session cache admission: ram_bytes=%llu disk_bytes=%llu disk=%s\n",
                    static_cast<unsigned long long>(session_options.budget), static_cast<unsigned long long>(session_options.disk_budget),
                    session_options.disk_enabled ? "on" : "off");
                if (session_options.draft) {
                    sf = ds::DraftFile::open(dspark_dir, dspark_exl3.empty());
                    ds::DeviceDrafter::Options so;
                    so.slots = opt.slots; so.capacity = opt.capacity;
                    sd = std::make_unique<ds::DeviceDrafter>(sf->weights(), so);
                    if (!dspark_exl3.empty()) eng.attach_draft_exl3(dspark_exl3, *sd);
                }
                return std::make_unique<strix::minimax::session::Runtime>(eng,sd.get(),opt,"/proc/self/exe",session_options,dspark_dir,dspark_exl3,sf ? sf->loader_snapshot() : strix::LoaderSnapshot{});
            }, [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); });
            strix::minimax::session::run_cli(*runtime,session_options); return 0;
        }
        std::uint64_t hs = 14695981039346656037ULL;
        auto in_time = [&]() { return eng.agree(secs(t_start, Clock::now()) < deadline ? 1U : 0U) != 0; };

        if (!gate_dir.empty()) {
            const auto tokens = read_u32(gate_dir + "/tokens.u32");
            const auto t0 = Clock::now();
            const auto res = eng.gate_residual(tokens, gate_layers);
            const std::uint64_t rf = fnv(res.data(), res.size() * 4);
            hs = fnv(&rf, 8, hs);
            std::printf("rank %u gate: residual after layer %u fnv %016llx (T %zu, %.1f s)\n", opt.rank, gate_layers - 1,
                        static_cast<unsigned long long>(rf), tokens.size(), secs(t0, Clock::now()));
            if (!gold_dir.empty()) {
                const std::size_t T = tokens.size();
                const auto ref = read_f32(gold_dir + "/h" + std::to_string(gate_layers - 1) + ".f32", T * kHidden);
                const Metrics m = compare(res, ref, T, kHidden);
                std::printf("rank %u gate: layer %u vs oracle rel_l2 %.3e tok_p50 %.3e tok_p99 %.3e tok_max %.3e\n", opt.rank,
                            gate_layers - 1, m.rel_l2, m.tok_p50, m.tok_p99, m.tok_max);
            }
            std::fflush(stdout);
        }
        if (!tf_dir.empty() && in_time()) {
            const auto tokens = read_u32(tf_dir + "/tokens.u32");
            const auto rows = read_u32(tf_dir + "/rows.u32");
            const auto t0 = Clock::now();
            const auto full = eng.gate_logits(tokens, rows);
            if (opt.rank == 0) {
                bool finite = true;
                for (float f : full) finite &= std::isfinite(f);
                std::size_t scored = 0, hit = 0;
                for (std::size_t s = 0; s < rows.size(); ++s) {
                    if (rows[s] + 1 >= tokens.size()) continue;
                    const float* l = full.data() + s * kVocab;
                    const auto best = static_cast<std::uint32_t>(std::max_element(l, l + kVocab) - l);
                    ++scored;
                    hit += best == tokens[rows[s] + 1] ? 1U : 0U;
                }
                const std::uint64_t lf = fnv(full.data(), full.size() * 4);
                std::printf("rank 0 tf: logits fnv %016llx finite %s; top-1 == real next token %zu/%zu (%.1f %%); %.1f s\n",
                            static_cast<unsigned long long>(lf), finite ? "yes" : "NO", hit, scored,
                            100.0 * static_cast<double>(hit) / static_cast<double>(std::max<std::size_t>(scored, 1)), secs(t0, Clock::now()));
                if (tf_write) {
                    std::ofstream o(out_dir + "/logits_pair.f32", std::ios::binary);
                    o.write(reinterpret_cast<const char*>(full.data()), static_cast<std::streamsize>(full.size() * 4));
                }
            } else {
                std::printf("rank 1 tf: %.1f s\n", secs(t0, Clock::now()));
            }
            std::fflush(stdout);
        }
        std::map<std::string, std::vector<std::uint32_t>> plain;  // greedy ids of each --session, by name
        // decode: activation receipts of the exchange boundary paths (deltas per session / spec, totals at the end)
        auto xb_now = [&] {
            const auto c = eng.xb_counts();
            return std::array<std::uint64_t, 6>{c.first, c.second, eng.xb_prep_count(), eng.xb_publish_count(), eng.xb_warm_count(), eng.xb_postilp_count()};
        };
        auto xb_receipt = [&](const std::string& what, const std::array<std::uint64_t, 6>& a0) {
            const auto a1 = xb_now();
            std::printf("rank %u %s: xb activation: in-kernel wait %llu, in-place %llu exchanges, prep %llu layers, self-publish %llu exchanges, warm %llu, post-ilp %llu\n",
                        opt.rank, what.c_str(), static_cast<unsigned long long>(a1[0] - a0[0]), static_cast<unsigned long long>(a1[1] - a0[1]),
                        static_cast<unsigned long long>(a1[2] - a0[2]), static_cast<unsigned long long>(a1[3] - a0[3]),
                        static_cast<unsigned long long>(a1[4] - a0[4]), static_cast<unsigned long long>(a1[5] - a0[5]));
            std::fflush(stdout);
        };
        const auto xb_start = xb_now();
        std::unique_ptr<ds::DraftFile> default_draft_file;
        std::unique_ptr<ds::DeviceDrafter> default_drafter;
        for (const auto& s : sessions) {
            if (!in_time()) {
                std::printf("rank %u: session %s skipped (deadline)\n", opt.rank, s.c_str());
                continue;
            }
            const auto xb_s0 = xb_now();
            const auto c1 = s.find(':'), c2 = s.rfind(':');
            const bool prof = s[0] == '@';
            const std::string name = s.substr(prof ? 1 : 0, c1 - (prof ? 1 : 0)), path = s.substr(c1 + 1, c2 - c1 - 1);
            eng.set_profiling(prof || ::strix::levers::raw("STRIX_MM_PROFILE") != nullptr);
            const int steps = std::stoi(s.substr(c2 + 1));
            if (default_draft && steps > 0 && !default_drafter) {
                default_draft_file = ds::DraftFile::open(dspark_dir, dspark_exl3.empty());
                ds::DeviceDrafter::Options options;
                options.slots = 1;
                options.capacity = opt.capacity;
                default_drafter = std::make_unique<ds::DeviceDrafter>(default_draft_file->weights(), options);
                if (!dspark_exl3.empty()) eng.attach_draft_exl3(dspark_exl3, *default_drafter);
            }
            const auto prompt = read_u32(path);
            // The grouped prefill above one chunk keeps its original target route.
            auto* drafter = steps > 2 && prompt.size() <= opt.max_rows ? default_drafter.get() : nullptr;
            const auto g = session(eng, name, prompt, steps, out_dir, speculate, drafter, sampling_policy, sampling_vocab);
            if (!prof) g_session_tokens[path] = g;
            plain[name] = g;
            hs = fnv(g.data(), g.size() * 4, hs);
            xb_receipt("session " + name, xb_s0);
        }
        default_drafter.reset();
        default_draft_file.reset();
        // RTX-prefill hand-off: reference form (local prefill + export), then imports compared with it by NAME.
        std::map<std::string, std::vector<std::uint32_t>> offloaded;
        for (const auto& s : offloads) {
            const auto c1 = s.find(':'), c2 = s.rfind(':');
            const std::string name = s.substr(0, c1);
            offloaded[name] = offload_session(eng, name, read_u32(s.substr(c1 + 1, c2 - c1 - 1)), std::stoi(s.substr(c2 + 1)), out_dir, "", speculate);
            hs = fnv(offloaded[name].data(), offloaded[name].size() * 4, hs);
        }
        for (const auto& s : offload_imports) {
            const auto c1 = s.find(':'), c2 = s.find(':', c1 + 1), c3 = s.rfind(':');
            const std::string name = s.substr(0, c1);
            const auto g = offload_session(eng, name, read_u32(s.substr(c1 + 1, c2 - c1 - 1)), std::stoi(s.substr(c3 + 1)), out_dir,
                                           s.substr(c2 + 1, c3 - c2 - 1), speculate);
            const auto it = offloaded.find(name);
            if (it != offloaded.end()) {
                std::size_t first = 0;
                while (first < std::min(it->second.size(), g.size()) && it->second[first] == g[first]) ++first;
                const bool same = it->second.size() == g.size() && first == g.size();
                std::printf("rank %u offload-import %s: tokens == local offload session: %s", opt.rank, name.c_str(), same ? "YES" : "NO");
                if (!same) std::printf(" (first difference at %zu)", first);
                std::printf("\n");
                std::fflush(stdout);
            }
            hs = fnv(g.data(), g.size() * 4, hs);
        }
        // The pair link for the hand-off relay (index keys once): the communicator's host path on its own control tag
        // space ("MI"), between engine calls, so the transport is idle. Chunks fit the communicator's buffers.
        const std::size_t relay_chunk = std::min<std::size_t>(comm.max_bytes(), std::size_t{32} << 20);
        const RelayX relay = [&comm](std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t seq) {
        strix::dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(strix::dist::TagKind::control);
        tag.layer = 0x4D490000U;  // "MI": hand-off relay
        tag.request = seq;
        comm.exchange_host(out, in, tag);
        };
        for (const auto& s : offload_listens) {  // NAME:PROMPT:PORT:STEPS:COUNT
            std::vector<std::string> f;
            for (std::size_t p = 0, q; p <= s.size(); p = q + 1) {
                q = s.find(':', p);
                if (q == std::string::npos) q = s.size();
                f.push_back(s.substr(p, q - p));
            }
            if (f.size() != 5) throw std::invalid_argument("--offload-listen NAME:PROMPT:PORT:STEPS:COUNT");
            const auto prompt = read_u32(f[1]);
            const int lfd = listen_on(static_cast<std::uint16_t>(std::stoi(f[2]) + static_cast<int>(opt.rank)));
            for (unsigned i = 0; i < static_cast<unsigned>(std::stoi(f[4])); ++i) {
                std::vector<std::uint32_t> g;
                try {
                    g = listen_session(eng, lfd, f[0], prompt, std::stoi(f[3]), out_dir, i, relay, relay_chunk, speculate);
                } catch (const std::exception& error) {
                    ::close(lfd);
                    eng.abort(error.what());
                    throw;
                }
                const auto it = offloaded.find(f[0]);
                if (it != offloaded.end()) {
                    std::size_t first = 0;
                    while (first < std::min(it->second.size(), g.size()) && it->second[first] == g[first]) ++first;
                    const bool same = it->second.size() == g.size() && first == g.size();
                    std::printf("rank %u offload-listen %s #%u: tokens == local offload session: %s", opt.rank, f[0].c_str(), i, same ? "YES" : "NO");
                    if (!same) std::printf(" (first difference at %zu)", first);
                    std::printf("\n");
                    std::fflush(stdout);
                }
                hs = fnv(g.data(), g.size() * 4, hs);
            }
            ::close(lfd);
        }
        for (const auto& s : layercut_listens) {
            const auto f = cut_fields(s);
            const auto prompt = read_u32(f[1]);
            const auto port = lc::number(f[2], "--layercut-listen PORT");
            const auto steps = lc::number(f[3], "--layercut-listen STEPS");
            const auto count = lc::number(f[4], "--layercut-listen COUNT");
            if (port == 0 || port + opt.rank > 65535 || count == 0 || steps > INT_MAX ||
                prompt.empty() || prompt.size() + steps > opt.capacity)
                throw std::invalid_argument("--layercut-listen port/count/prompt/capacity");
            strix::handoff::Listener listener(static_cast<std::uint16_t>(port + opt.rank));
            std::unique_ptr<strix::handoff::Listener> relay_listener;
            if (opt.rank == 1 && cut_relay_port != 0)
                relay_listener = std::make_unique<strix::handoff::Listener>(static_cast<std::uint16_t>(cut_relay_port));
            for (unsigned i = 0; i < count; ++i) {
                const auto g = layercut_session(eng, listener, relay_listener.get(), cut_relay, cut_cfg, prompt,
                    static_cast<int>(steps), f[0], out_dir, i, speculate);
                hs = fnv(g.data(), g.size() * 4, hs);
            }
        }
        // DSpark speculative sessions: same prompt and length as the --session of the same NAME must give the same ids.
        std::unique_ptr<ds::DraftFile> draft_file;
        std::unique_ptr<ds::DeviceDrafter> drafter;
        std::map<std::string, std::size_t> spec_count;
        for (const auto& sp : specs) {
            if (!in_time()) {
                std::printf("rank %u: spec %s skipped (deadline)\n", opt.rank, sp.c_str());
                continue;
            }
            const auto xb_p0 = xb_now();
            if (!drafter) {
                const auto t0 = Clock::now();
                // with --dspark-exl3 the block linears come from the EXL3 pack: the MXFP8 ones are not read (1.66 GB)
                draft_file = ds::DraftFile::open(dspark_dir, dspark_exl3.empty());
                ds::DeviceDrafter::Options dopt;
                dopt.capacity = opt.capacity;
                // drafter attention kernels (1..3 gated bit-identical to 0, 4 / 5 not gated): STRIX_MM_DSPARK_ATTN=0..5 (DeviceDrafter::Options::attn_variant, default 2; 0 = the d4 kernels)
                if (const char* e = ::strix::levers::raw("STRIX_MM_DSPARK_ATTN")) dopt.attn_variant = static_cast<std::uint32_t>(std::atoi(e));
                // STRIX_MM_DSPARK_TP2 (resolver default all; 0 = replicated): output-split drafter over the pair, as strix-minimax-serve binds it
                // (strix/spec/dspark/output_split.hpp; same drafts bit for bit). Spec sessions run their block passes on
                // both ranks in lockstep; the ranks agree the placement before the upload.
                namespace osplit = strix::spec::dspark::output_split;
                const auto split = osplit::resolve(osplit::parse(::strix::levers::raw("STRIX_MM_DSPARK_TP2"), "STRIX_MM_DSPARK_TP2"),
                                                   opt.world, ds::DeviceDrafter::kSplitWorld, true, dspark_exl3.empty(), mm_baseline());
                const auto split_peer = eng.peer2(osplit::agreement_word(split.set), 0U);
                if (split_peer[0] != osplit::agreement_word(split.set))
                    throw std::runtime_error("STRIX_MM_DSPARK_TP2 resolves differently on the two ranks");
                dopt.split = split.set;
                dopt.split_rank = opt.rank;
                drafter = std::make_unique<ds::DeviceDrafter>(draft_file->weights(), dopt);
                if (split.set != osplit::Set::none)
                    drafter->set_output_gather([&eng](const void* local, void* remote, std::size_t bytes, hipStream_t stream) {
                        eng.exchange_device(local, remote, bytes, stream);
                    });
                std::printf("rank %u: dspark tp2 %s (%s)\n", opt.rank, osplit::name(split.set), split.reason);
                if (!dspark_exl3.empty()) eng.attach_draft_exl3(dspark_exl3, *drafter);
                for (const std::string& h : dspark_heads) eng.attach_draft_head(h);
                drafter->set_profile(::strix::levers::raw("STRIX_MM_DSPARK_PROFILE") != nullptr);
                if (markov_config().form != ds::MarkovForm::full) ensure_cand(eng, *drafter);  // prewarm (cand or ab)
                std::printf("rank %u: dspark %s loaded in %.1f s (%.2f GB device, ring %.0f MB)\n", opt.rank, dspark_dir.c_str(),
                            secs(t0, Clock::now()), static_cast<double>(drafter->weight_bytes()) / 1e9,
                            static_cast<double>(drafter->ring_bytes()) / 1e6);
                std::fflush(stdout);
            }
            const std::string spec_name = sp.substr(0, sp.find(':'));
            const std::size_t spec_index = spec_count[spec_name]++;  // per prompt name: each prompt's sessions run A B A B ...
            if (::strix::levers::raw("STRIX_MM_DRAFT_AB") != nullptr) {  // with STRIX_MM_DRAFT_LIN=load (A = strix_gemv)
                const bool on = spec_index % 2 == 1;
                eng.set_draft_linears_opt(on);
                // STRIX_MM_DSPARK_ATTN_B=N: attention follows the same A/B (A = STRIX_MM_DSPARK_ATTN or 2, B = N)
                if (const char* att = ::strix::levers::raw("STRIX_MM_DSPARK_ATTN_B")) {
                    const char* a0 = ::strix::levers::raw("STRIX_MM_DSPARK_ATTN");
                    drafter->set_attn_variant(static_cast<std::uint32_t>(std::atoi(on ? att : (a0 ? a0 : "2"))));
                }
                std::printf("rank %u: spec %s #%zu drafter %s\n", opt.rank, spec_name.c_str(), spec_index,
                            on ? "B (enqueue_linears_scheduled, attention B)" : "A (strix_gemv, attention A)");
            }
            if (::strix::levers::raw("STRIX_MM_DRAFT_HEAD_AB") != nullptr) {  // with H x --dspark-head: per prompt the spec runs rotate
                const int h = static_cast<int>(spec_index % static_cast<std::size_t>(eng.draft_heads() + 1)) - 1;  // -1 = target
                eng.set_draft_head(h);
                std::printf("rank %u: spec %s #%zu head %d (%s)\n", opt.rank, spec_name.c_str(), spec_index, h,
                            h < 0 ? "target" : dspark_heads[static_cast<std::size_t>(h)].c_str());
            }
            const auto c1 = sp.find(':'), c2 = sp.find(':', c1 + 1), c3 = sp.find(':', c2 + 1);
            const std::string name = sp.substr(0, c1);
            const int steps = std::stoi(sp.substr(c2 + 1, c3 - c2 - 1));
            const auto policy = sp.substr(c3 + 1);
            std::uint32_t policy_hash = 2166136261U;
            for (const char ch : policy)
                policy_hash = (policy_hash ^ static_cast<unsigned char>(ch)) * 16777619U;
            const auto peer_spec = eng.peer2(policy_hash, static_cast<std::uint32_t>(steps));
            if (peer_spec[0] != policy_hash || peer_spec[1] != static_cast<std::uint32_t>(steps))
                throw std::runtime_error("MiniMax ranks disagree on --spec policy or steps");
            const auto g = spec_session(eng, *drafter, name, read_u32(sp.substr(c1 + 1, c2 - c1 - 1)), steps, policy, out_dir);
            const auto it = plain.find(name);
            if (it != plain.end()) {
                const auto& ref = it->second;
                std::size_t first = 0;
                while (first < std::min(ref.size(), g.size()) && ref[first] == g[first]) ++first;
                const bool same = ref.size() == g.size() && first == g.size();
                std::printf("rank %u spec %s: tokens == plain greedy session: %s", opt.rank, name.c_str(), same ? "YES" : "NO");
                if (!same) std::printf(" (first difference at %zu of %zu)", first, std::min(ref.size(), g.size()));
                std::printf("\n");
                std::fflush(stdout);
            }
            hs = fnv(g.data(), g.size() * 4, hs);
            xb_receipt("spec " + sp.substr(0, sp.find(':')), xb_p0);
        }
        for (const auto& d : dchecks) {
            if (!in_time()) continue;
            const auto c = d.rfind(':');
            const std::string path = d.substr(0, c);
            decode_check(eng, path.substr(path.rfind('/') + 1), read_u32(path), std::stoul(d.substr(c + 1)));
        }
        for (const auto& d : ddumps) {
            if (in_time()) decode_dump(eng, d);
        }
        for (const auto& x : xbchecks) {  // PROMPT.u32:K:N[:v]
            if (!in_time()) {
                std::printf("rank %u: xb-check %s skipped (deadline)\n", opt.rank, x.c_str());
                continue;
            }
            const bool v = x.size() > 2 && x.compare(x.size() - 2, 2, ":v") == 0;
            const std::string y = v ? x.substr(0, x.size() - 2) : x;
            const auto cn = y.rfind(':'), ck = y.rfind(':', cn - 1);
            const std::string path = y.substr(0, ck);
            xb_check(eng, path.substr(path.rfind('/') + 1), read_u32(path), std::stoul(y.substr(ck + 1, cn - ck - 1)),
                     static_cast<unsigned>(std::stoul(y.substr(cn + 1))), v);
        }
        for (const auto& x : selchecks) {  // PROMPT.u32:K:N[:v]
            if (!in_time()) {
                std::printf("rank %u: sel-check %s skipped (deadline)\n", opt.rank, x.c_str());
                continue;
            }
            const bool v = x.size() > 2 && x.compare(x.size() - 2, 2, ":v") == 0;
            const std::string y = v ? x.substr(0, x.size() - 2) : x;
            const auto cn = y.rfind(':'), ck = y.rfind(':', cn - 1);
            const std::string path = y.substr(0, ck);
            sel_check(eng, path.substr(path.rfind('/') + 1), read_u32(path), std::stoul(y.substr(ck + 1, cn - ck - 1)),
                      static_cast<unsigned>(std::stoul(y.substr(cn + 1))), v);
        }
        for (const auto& b : ab_runs) {
            if (g_exact_fail && b.rfind("xb", 0) == 0) {  // decode: no exchange boundary timing after an exactness failure
                std::printf("rank %u: ab %s skipped (exactness failure earlier in this process)" "\n", opt.rank, b.c_str());
                continue;
            }
            if (!in_time()) {
                std::printf("rank %u: ab %s skipped (deadline)\n", opt.rank, b.c_str());
                continue;
            }
            const auto c0 = b.find(':'), c = b.rfind(':');
            const std::string ppath = b.substr(c0 + 1, c - c0 - 1);
            const auto ref = g_session_tokens.find(ppath);
            std::string name = b.substr(0, c0);
            const char* wo_env = ::strix::levers::raw("STRIX_MM_AB_WARM_O");
            const std::string wo0 = wo_env != nullptr ? wo_env : "";
            const bool wo_set = name.rfind("xbwarmo=", 0) == 0;
            if (wo_set) {  // xbwarmo=MB: this run's B value (several sizes in one process); the env is restored below
                setenv("STRIX_MM_AB_WARM_O", name.substr(8).c_str(), 1);
                name = "xbwarmo";
            }
            // pfmsaflash=A,B: this run's arms (STRIX_MM_AB_FLASH_A / _B, several pairs in one process); unset again below
            const bool fl_set = name.rfind("pfmsaflash=", 0) == 0;
            if (fl_set) {
                const std::string arms = name.substr(11);
                const auto comma = arms.find(',');
                if (comma == std::string::npos) throw std::invalid_argument("--ab pfmsaflash=A,B");
                setenv("STRIX_MM_AB_FLASH_A", arms.substr(0, comma).c_str(), 1);
                setenv("STRIX_MM_AB_FLASH_B", arms.substr(comma + 1).c_str(), 1);
                name = "pfmsaflash";
            }
            const std::uint64_t ah = ab_flag(eng, name, read_u32(ppath), std::stoi(b.substr(c + 1)),
                                             ref == g_session_tokens.end() ? nullptr : &ref->second);
            if (fl_set) {
                unsetenv("STRIX_MM_AB_FLASH_A");
                unsetenv("STRIX_MM_AB_FLASH_B");
            }
            if (wo_set) {
                if (wo_env == nullptr) unsetenv("STRIX_MM_AB_WARM_O");
                else setenv("STRIX_MM_AB_WARM_O", wo0.c_str(), 1);
            }
            hs = fnv(&ah, 8, hs);
        }
        for (const auto& v : vtraces) {
            if (!in_time()) {
                std::printf("rank %u: verify-trace %s skipped (deadline)\n", opt.rank, v.c_str());
                continue;
            }
            const auto c1 = v.find(':'), c2 = v.find(':', c1 + 1), c3 = v.find(':', c2 + 1);
            std::vector<unsigned> rs;
            for (std::size_t p = c3 + 1; p < v.size();) {
                const auto e = v.find(',', p);
                rs.push_back(static_cast<unsigned>(std::stoul(v.substr(p, e - p))));
                p = e == std::string::npos ? v.size() : e + 1;
            }
            for (unsigned R : rs)
                if (R == 0 || R > 8) throw std::invalid_argument("--verify-trace: R in 1..8");
            const std::uint64_t vh = verify_trace(eng, v.substr(0, c1), read_u32(v.substr(c1 + 1, c2 - c1 - 1)),
                                                  std::stoi(v.substr(c2 + 1, c3 - c2 - 1)), rs, out_dir);
            hs = fnv(&vh, 8, hs);
        }
        for (const auto& b : batches) {
            if (!in_time()) {
                std::printf("rank %u: batch %s skipped (deadline)\n", opt.rank, b.c_str());
                continue;
            }
            const auto c1 = b.find(':'), c2 = b.find(':', c1 + 1);
            const auto prompt = read_u32(b.substr(0, c1));
            const int steps = std::stoi(b.substr(c1 + 1, c2 - c1 - 1));
            std::vector<unsigned> ns;
            for (std::size_t p = c2 + 1; p < b.size();) {
                const auto e = b.find(',', p);
                ns.push_back(static_cast<unsigned>(std::stoul(b.substr(p, e - p))));
                p = e == std::string::npos ? b.size() : e + 1;
            }
            const std::uint64_t bh = batch(eng, prompt, steps, ns, opt.slots);
            hs = fnv(&bh, 8, hs);
        }
        for (const auto& b : split_abs) {  // --split-ab PROMPT.u32:STEPS:R1,R2,...
            if (!in_time()) {
                std::printf("rank %u: split-ab %s skipped (deadline)\n", opt.rank, b.c_str());
                continue;
            }
            const auto c1 = b.find(':'), c2 = b.find(':', c1 + 1);
            const auto prompt = read_u32(b.substr(0, c1));
            const int steps = std::stoi(b.substr(c1 + 1, c2 - c1 - 1));
            std::vector<unsigned> rs;
            for (std::size_t p = c2 + 1; p < b.size();) {
                const auto e = b.find(',', p);
                rs.push_back(static_cast<unsigned>(std::stoul(b.substr(p, e - p))));
                p = e == std::string::npos ? b.size() : e + 1;
            }
            split_ab(eng, prompt, steps, rs, opt.slots);
        }
        // Both ranks must have produced the same tokens / residuals: compare the hashes through rank 0.
        const auto mine = static_cast<std::uint32_t>(hs ^ (hs >> 32U));
        const std::uint32_t other = eng.peer(mine);
        std::printf("rank %u: result hash %08x, peer %08x -> ranks %s\n", opt.rank, mine, other, mine == other ? "AGREE" : "DIFFER");
        const auto& st = comm.stats();
        std::printf("rank %u: exchanges %llu, %.1f MB sent, %.2f s in exchange; total %.1f s\n", opt.rank,
                    static_cast<unsigned long long>(st.exchanges), static_cast<double>(st.bytes_sent) / 1e6, st.seconds,
                    secs(t_start, Clock::now()));
        xb_receipt("process totals", xb_start);
        if (g_exact_fail) std::printf("rank %u: EXACTNESS FAILURE across A/B arms (see the ab lines)\n", opt.rank);
        g_cand.reset();  // device buffers go while the HIP runtime is still up (not in static teardown)
        return mine != other ? 3 : g_exact_fail ? 4 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-minimax-rank error: %s\n", e.what());
        return 2;
    }
}
