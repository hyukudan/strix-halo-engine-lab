// strix-hy4-rank: Hy4-flash on one HIP node (src/hy4/hip Forward over shared entries). Correctness tool of the first
// device wave: feeds the prompt position by position, then greedy tokens, and prints the same per-position lines as
// strix-hy4-ref (pos / in / argmax / top-K / FNV) so a receipt compares line by line with the CPU oracle.
//   strix-hy4-rank PART1.gguf PART2.gguf --ids-file F [--gen N] [--layers D] [--context C] [--top K] [--timing]
//   --teacher F: feed these ids after the prompt instead of the device's own greedy ids (the oracle's ids: a
//                divergence then shows per position instead of cascading).
// Pair (two stages of the shared layer pipeline strix/pair/layer_pipeline.hpp, one link):
//   strix-hy4-rank PARTS --rank 0|1 [--peer HOST] [--transport usb4auto|tcp] --ids-file F --prompt-rows R [--gen N]
//                  [--cut K] [--repeat K] [--port P] [--context C]
//   Rank 0 runs layers [0, K) with the embedding, rank 1 [K, depth) with the head (K default hy4_hip_plan pair_cut);
//   each loads only its layers. The prompt crosses as the X rows of each window (pair::Pipe), decode as one X row per
//   token with the token relayed back: the same work as one node, so the ids and logits equal the one-node run.
#include "strix/cli/binary_io.hpp"
#include "strix/cli/token_input.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "strix/pair/wire_mode.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "hy4/hip/hy4_hip_prime.hpp"
#include "strix/profile/split_phase_cost.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_rot_lut.hpp"
#include "hy4/hy4_speculation.hpp"
#include "device/hip_cost_identity.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/hy4/tp_layout.hpp"
#include "strix/hy4/placement_policy.hpp"
#include "strix/hy4/profile_options.hpp"
#include "strix/option_value.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/weight_pack.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/pair/tp_inputs.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "xport/tp_gather_hip.hpp"
#include "strix/pair/link.hpp"
#include "strix/pair/link_flags.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/placement_inputs.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/spec/block_parallel.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#include "strix/spec/selector/drafting.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "xport/hip_pipe_staging.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// --window-costs ROWS:MS[,ROWS:MS...]: half-window ms per pair window width, measured on this deployment (the warm
// prefill ms / (windows + 1) of a pair run with --prompt-rows ROWS); the pair picks its width from these, nothing compiled in.
std::vector<strix::hy4::hipbind::PairWindowCost> parse_window_costs(const std::string& text) {
    std::vector<strix::hy4::hipbind::PairWindowCost> costs;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        const auto colon = item.find(':');
        if (colon == std::string::npos) throw std::invalid_argument("--window-costs ROWS:MS[,ROWS:MS...]");
        costs.push_back({static_cast<std::uint32_t>(std::stoul(item.substr(0, colon))), std::stod(item.substr(colon + 1))});
    }
    return costs;
}

// --gate-ref: the BASE reference of a long teacher-forced document, in pieces (FAST gate v2 of the prompt windows past
// what one ticket can reference). forward_rows chunks of --verify-rows R (each row bitwise step(): class BASE) run from
// the state image --state-in (else position 0) over the --ids-file document up to --until; the logits rows of the
// --score A:B ranges ([A, B) positions) go to --dump-logits F with their positions in F.pos; state images are written at
// every --save-at P:FILE and at the stop (--state-out). --budget S stops at the first chunk boundary after S seconds of
// rows (the ticket wall). The route tap (STRIX_MOE_ROUTES_OUT / _IN / STRIX_MOE_ROUTE_NULL) sees the chunks' router
// calls like any run: a reference records, a null replays + nudges.
struct GateRef {
    bool on = false;
    std::string state_in, state_out;
    std::uint32_t until = 0;  // 0: the document's end
    double budget_s = 0.0;    // 0: no budget
    std::vector<std::pair<std::uint32_t, std::uint32_t>> score;
    std::vector<std::pair<std::uint32_t, std::string>> save_at;
};

std::pair<std::uint32_t, std::uint32_t> parse_range(const std::string& v) {
    const auto colon = v.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("--score A:B (positions [A, B))");
    const auto a = static_cast<std::uint32_t>(std::stoul(v.substr(0, colon)));
    const auto b = static_cast<std::uint32_t>(std::stoul(v.substr(colon + 1)));
    if (b <= a) throw std::invalid_argument("--score A:B needs A < B");
    return {a, b};
}

int run_gate_ref(strix::hy4::hipbind::Forward& fwd, const std::vector<std::uint32_t>& doc, std::uint32_t rows, const GateRef& g,
                 const std::string& dump_path) {
    using clock = std::chrono::steady_clock;
    if (rows == 0U) throw std::invalid_argument("--gate-ref needs --verify-rows R (1..8)");
    if (!g.state_in.empty()) fwd.load_state(g.state_in);
    const std::uint32_t p0 = fwd.position();
    const auto& hist = fwd.token_history();
    if (p0 > doc.size() || hist.size() != p0 || !std::equal(hist.begin(), hist.end(), doc.begin()))
        throw std::runtime_error("--gate-ref: the state image's token history is not a prefix of the --ids-file document");
    const auto end = static_cast<std::uint32_t>(g.until != 0U ? std::min<std::size_t>(g.until, doc.size()) : doc.size());
    if (p0 > end) throw std::invalid_argument("--gate-ref: the image is past --until");
    auto saves = g.save_at;
    std::sort(saves.begin(), saves.end());
    std::ofstream dump, dpos;
    if (!dump_path.empty()) {
        dump.open(dump_path, std::ios::binary | std::ios::trunc);
        dpos.open(dump_path + ".pos", std::ios::trunc);
        if (!dump || !dpos) throw std::runtime_error("cannot open " + dump_path);
    }
    const auto scored = [&g](std::uint32_t q) {
        for (const auto& [a, b] : g.score)
            if (q >= a && q < b) return true;
        return false;
    };
    std::size_t si = 0, dumped = 0;
    std::uint64_t digest = 0xcbf29ce484222325ULL;
    const auto save_due = [&](std::uint32_t at) {
        for (; si < saves.size() && saves[si].first <= at; ++si) {
            if (saves[si].first < at) {
                std::cout << "gate-ref: save point " << saves[si].first << " is behind the start " << at << ", skipped\n";
                continue;
            }
            fwd.save_state(saves[si].second);
            std::cout << "gate-ref: state image at " << at << " -> " << saves[si].second << "\n" << std::flush;
        }
    };
    const auto t0 = clock::now();
    std::uint32_t p = p0;
    bool stopped = false;
    while (p < end) {
        save_due(p);
        if (g.budget_s > 0.0 && std::chrono::duration<double>(clock::now() - t0).count() > g.budget_s) {
            stopped = true;
            break;
        }
        std::uint32_t R = std::min(rows, end - p);
        if (si < saves.size()) R = std::min(R, saves[si].first - p);
        bool want = false;
        for (std::uint32_t r = 0; r < R && !want; ++r) want = scored(p + r);
        fwd.forward_rows(std::span<const std::uint32_t>(doc.data() + p, R), want);
        if (want) {
            const auto& L = fwd.rows_logits();
            const std::size_t V = L.size() / R;
            for (std::uint32_t r = 0; r < R; ++r) {
                if (!scored(p + r)) continue;
                const float* row = L.data() + std::size_t{r} * V;
                const auto* bytes = reinterpret_cast<const unsigned char*>(row);
                for (std::size_t b = 0; b < V * sizeof(float); ++b) digest = (digest ^ bytes[b]) * 0x100000001b3ULL;
                if (dump) {
                    dump.write(reinterpret_cast<const char*>(row), static_cast<std::streamsize>(V * sizeof(float)));
                    dpos << (p + r) << '\n';
                }
                ++dumped;
            }
        }
        fwd.commit_rows(R);
        p += R;
    }
    if (!stopped) save_due(p);
    if (!g.state_out.empty()) fwd.save_state(g.state_out);
    const double s = std::chrono::duration<double>(clock::now() - t0).count();
    std::cout << "gate-ref positions " << p0 << ".." << p << " of " << end << (stopped ? " STOPPED (budget)" : " done") << " rows=" << rows
              << " s=" << std::fixed << std::setprecision(1) << s << " ms_per_pos=" << std::setprecision(2)
              << (p > p0 ? 1000.0 * s / static_cast<double>(p - p0) : 0.0) << " scored_rows=" << dumped << " logits_fnv64 " << std::hex
              << digest << std::dec << (g.state_out.empty() ? std::string() : " state_out " + g.state_out) << "\n" << std::flush;
    return 0;
}

std::uint32_t greedy(const std::vector<float>& logits) {  // first max, lowest token on ties (the host rule of run())
    std::uint32_t best = 0;
    for (std::uint32_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

void print_top(std::size_t p, std::uint32_t token, const std::vector<float>& logits, std::uint32_t top) {
    std::vector<std::uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0U);
    const auto k = std::min<std::size_t>(std::max<std::size_t>(top, 1U), order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                      [&logits](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
    std::cout << "pos " << p << " in " << token << " argmax " << order.front() << " top";
    for (std::size_t j = 0; j < k; ++j) std::cout << ' ' << order[j] << ':' << std::setprecision(4) << logits[order[j]];
    std::cout << " fnv " << std::hex << strix::cli::logits_fnv(logits) << std::dec << "\n";
}

void agree_hy4_pair(strix::dist::Transport& transport, unsigned rank,
                    const strix::profile::multi_device::PlacementVote& vote, std::uint64_t profile,
                    const strix::ModelContentIdentity& model, const strix::hy4::hipbind::ForwardOptions& o,
                    std::span<const std::uint32_t> prompt,
                    std::uint32_t gen, std::uint32_t repeat, std::uint64_t layout, std::uint64_t flags,
                    double trip_us = 0.0, std::span<const double> rates = {}, std::span<const std::uint32_t> teacher = {}) {
    try {
        auto hello = strix::pair::native_hello(0x32593448U, rank);  // "H4Y2"
        hello.model_sha256 = model.bytes;
        hello.profile = profile;
        hello.placement = vote.form;
        hello.placement_reference = vote.reference;
        hello.context = o.context;
        hello.slots = 1U;
        hello.max_rows = o.prompt_rows;
        hello.route = layout;
        hello.contract = {strix::pair::layers::fnv(14695981039346656037ULL, prompt),
            (std::uint64_t{gen} << 32U) | repeat, o.depth, o.verify_rows, static_cast<std::uint32_t>(o.nextn_head),
            flags | (strix::envcfg::flag("STRIX_HY4_HIP_TAIL_VERIFY", false) ? 1ULL << 60U : 0U) |
                (o.prefill_expert_a8 ? 1ULL << 61U : 0U) |
                (o.nextn ? 1ULL << 62U : 0U) | (o.head_q8 ? 1ULL << 63U : 0U),
            std::bit_cast<std::uint64_t>(trip_us),
            rates.empty() ? 0U : std::bit_cast<std::uint64_t>(rates[0]),
            rates.empty() ? 0U : std::bit_cast<std::uint64_t>(rates[1]),
            strix::pair::layers::fnv(14695981039346656037ULL, teacher)};
        constexpr std::array<std::string_view, 10> fields{"prompt IDs", "generation or repeat count", "depth", "verify rows",
            "next-token head", "wire or execution flags", "TP trip cost", "rank-zero split rate", "rank-one split rate", "teacher IDs"};
        (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { transport.exchange(out, in); }, fields);
    } catch (const std::exception& e) {
        transport.abort_pair({rank, strix::pair::FailureReason::protocol}, e.what());
        throw;
    }
}

// Two stages of the shared layer pipeline over one link (pair/link.hpp: HY4_RANK / HY4_PEER / HY4_TRANSPORT).
int run_pair(strix::hy4::hipbind::ForwardOptions o, const std::vector<std::uint32_t>& prompt, std::uint32_t gen, std::uint32_t cut,
             std::uint32_t repeat, std::uint16_t port, bool rows_explicit, bool pipe_guess,
             const std::vector<strix::hy4::hipbind::PairWindowCost>& window_costs,
             const strix::profile::multi_device::PlacementVote& vote, std::uint64_t profile,
             const strix::ModelContentIdentity& model) {
    namespace layers = strix::pair::layers;
    using clock = std::chrono::steady_clock;
    const auto ms_since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
    const unsigned rank = strix::pair::env_rank("HY4");
    // The width changes no bit: with a calibration (--window-costs) the flow-shop picker chooses it (hy4_hip_plan).
    if (const std::uint32_t picked = strix::hy4::hipbind::pair_window_rows(prompt.size(), window_costs); !rows_explicit && picked != 0U) {
        o.prompt_rows = picked;
        std::cout << "pair window rows " << o.prompt_rows << " (from --window-costs, " << prompt.size() << " tokens)" << '\n';
    }
    if (o.prompt_rows == 0U) throw std::invalid_argument("the pair runs the prompt in windows: --prompt-rows R");
    const auto full = strix::hy4::load_hy4_config(o.parts.front());
    const std::uint32_t depth = o.depth != 0U ? o.depth : full.layers;
    const auto rank_devices = strix::plan::rank_devices(strix::device::resolved_process_topology());
    const auto legacy_cut = strix::hy4::hipbind::pair_cut(depth);
    if (cut == 0U && (strix::plan::asymmetric_bandwidth(rank_devices) || strix::plan::asymmetric_capacity(rank_devices))) {
        if (depth > full.layers) throw std::invalid_argument("hy4 pair: depth exceeds model layers");
        std::array<strix::plan::LayerMemory, 2> fixed{};
        std::vector<strix::plan::LayerMemory> memory(depth);
        const auto rows = strix::hy4::hipbind::rows::cache_rows(o.prompt_rows, o.verify_rows);
        for (std::uint32_t layer = 0; layer < depth; ++layer)
            memory[layer].slot_bytes = strix::hy4::hipbind::layer_caches(full, layer, o.context, rows).bytes();
        const auto source = strix::hy4::open_hy4_tensor_source(o.parts);
        for (const auto& tensor : source->tensors()) {
            const auto layer = strix::pair::place::block_of(tensor.name);
            if (layer >= 0 && static_cast<std::uint32_t>(layer) < depth)
                memory[static_cast<std::size_t>(layer)].resident_bytes += tensor.byte_size;
            else if (tensor.name == "token_embd.weight") fixed[0].resident_bytes += tensor.byte_size;
            else if (depth == full.layers && tensor.name.starts_with("output")) fixed[1].resident_bytes += tensor.byte_size;
        }
        cut = strix::plan::rank_cut(depth, legacy_cut, rank_devices,
            [&](std::uint32_t at) { return strix::plan::layer_cut_fits(rank_devices, fixed, memory, at); });
    }
    const auto place = layers::pair_placement(depth, rank, legacy_cut, rank_devices, cut);
    cut = place.cuts[1];
    o.first = place.first();
    o.last = place.last();
    const auto t_load = clock::now();
    strix::hy4::hipbind::Forward fwd(o);
    const auto& lr = fwd.load_report();
    std::cout << "hy4 rank " << rank << " ready layers [" << o.first << ", " << o.last << ") embed=" << int(place.embeds())
              << " head=" << int(place.head()) << " rows=" << o.prompt_rows << "\nload tensors=" << lr.tensors << " GiB=" << std::fixed
              << std::setprecision(3) << static_cast<double>(lr.bytes) / 1073741824.0 << " s=" << std::setprecision(2)
              << ms_since(t_load) / 1000.0 << "\n" << std::flush;
    auto link = strix::pair::open_link(rank, "HY4", port);
    strix::dist::Transport* t = link.get();
    const auto seam_format = fwd.seam_format();
    agree_hy4_pair(*t, rank, vote, profile, model, o, prompt, gen, repeat, cut,
                   (pipe_guess ? 1U : 0U) | (seam_format == layers::SeamFormat::bf16_exact ? 4U : 0U));
    const std::size_t row_bytes = fwd.seam_row_bytes();
    const std::size_t fp32_row_bytes = fwd.seam_fp32_row_bytes();
    auto stream = static_cast<hipStream_t>(fwd.stream_handle());
    const std::uint32_t W = o.prompt_rows;
    const std::uint64_t identity = layers::fnv(
        layers::fnv(14695981039346656037ULL, "hy4|" + std::to_string(strix::hy4::hy4_model_content_bytes(o.parts)) + "|" +
                                                 std::to_string(depth) + "|" + std::to_string(cut) + "|" + std::to_string(W)),
        std::span<const std::uint32_t>(prompt));
    const auto count = layers::windows(prompt.size(), W).size();
    const auto make_pipe = [&](unsigned role) {
        strix::pair::PipeOptions po;
        po.validate = layers::validator(identity, count, cut, W, row_bytes, seam_format);
        po.profile_label = "hy4-pair-profile";
        po.delivery_verified = strix::pair::agreed_delivery_verified(*t);  // no second host CRC when both links verify
        return std::make_unique<strix::pair::Pipe>(
            role, count, [t](std::span<const std::byte> d) { t->send(d); }, [t](std::span<std::byte> d) { t->receive(d); },
            [t] { t->abort("hy4 pair prefill stopped"); }, std::move(po),
            [&] { return strix::pair::make_hip_pipe_staging(std::size_t{W} * row_bytes, [stream] { return stream; }); });
    };
    const auto barrier = [&] {  // both stages start each timed phase together (load skew stays out of the timing)
        std::uint64_t w = 0x52524142ULL;
        if (rank == 0U) {
            t->receive(std::as_writable_bytes(std::span(&w, 1)));
            t->send(std::as_bytes(std::span(&w, 1)));
        } else {
            t->send(std::as_bytes(std::span(&w, 1)));
            t->receive(std::as_writable_bytes(std::span(&w, 1)));
        }
    };
    std::vector<float> head_logits;
    layers::StageOps ops;
    ops.row_bytes = row_bytes;
    ops.seam_format = seam_format;
    ops.forward = [&](std::span<const std::uint32_t> tok, const layers::Window& w, bool head) {
        const auto& l = fwd.prefill_window(tok, w.start, head);
        if (head) head_logits = l;
    };
    ops.seam = [&](strix::pair::PipeFrame& f, bool save, std::size_t bytes) { f.staging->copy(save, 0, fwd.seam_rows(), bytes); };
    ops.fence = [&] { fwd.sync(); };
    std::uint32_t first_token = 0;
    std::uint64_t digest0 = 0;
    for (std::uint32_t pass = 0; pass < repeat; ++pass) {
        if (pass != 0U) fwd.reset();
        fwd.sync();
        barrier();  // before the pipes: their progress threads read the same transport
        auto pin = rank == 1U ? make_pipe(1U) : nullptr;
        auto pout = rank == 0U ? make_pipe(0U) : nullptr;
        const auto t0 = clock::now();
        const auto st = layers::prefill(place, prompt, W, identity, pin.get(), pout.get(), ops);
        fwd.sync();
        const double wall = ms_since(t0);
        pin.reset();
        pout.reset();
        const std::uint64_t digest = place.head() ? strix::cli::logits_fnv(head_logits) : 0U;
        if (pass == 0U) digest0 = digest;
        std::cout << "prefill tokens=" << prompt.size() << " rows=" << W << " stage " << rank << " run " << pass << " ("
                  << (pass == 0U ? "cold" : "warm") << ") ms=" << std::setprecision(1) << wall << " tok_s="
                  << 1000.0 * static_cast<double>(prompt.size()) / wall << " seam_wait_ms=" << st.wait_ms << " seal_ms=" << st.seal_ms
                  << " windows=" << st.window_ms.size() << (pass != 0U && digest != digest0 ? " REPEAT_DIGEST_DIFFERS" : "") << "\n";
        if (place.head()) {
            first_token = greedy(head_logits);
            print_top(prompt.size() - 1U, prompt.back(), head_logits, 5U);
            std::cout << "hy4 prefill run " << pass << ": " << prompt.size() << " tokens wall " << std::setprecision(1) << wall
                      << " ms logits_fnv64 " << std::hex << std::setw(16) << std::setfill('0') << digest << std::dec << std::setfill(' ')
                      << "\n" << std::flush;
            std::cerr << "prefill-wall-ms=" << wall << "\n";
        }
    }
    {  // link counter for the decode hop: round trips of one decode message (header + one row) down and a token back
        std::vector<std::byte> big(32U + row_bytes), small(32U);
        std::vector<double> rtt;
        for (int i = 0; i < 21; ++i) {
            if (rank == 0U) {
                const auto t1 = clock::now();
                t->send(big);
                t->receive(small);
                if (i != 0) rtt.push_back(ms_since(t1));
            } else {
                t->receive(big);
                t->send(small);
            }
        }
        if (!rtt.empty()) {
            std::sort(rtt.begin(), rtt.end());
            std::cout << "link ping " << big.size() << " B down + 32 B back: median " << std::setprecision(3) << rtt[rtt.size() / 2U]
                      << " ms min " << rtt.front() << " max " << rtt.back() << "\n";
        }
    }
    std::vector<float> state(fp32_row_bytes / sizeof(float));
    std::uint32_t next = 0;
    layers::DecodeOps d;
    d.row_bytes = fp32_row_bytes;
    d.seam_format = seam_format;
    std::vector<double> fms;  // decode counter: this stage's forward (enqueue to its own sync) per token
    d.forward = [&](std::uint32_t tok, bool head) {
        const auto f0 = clock::now();
        if (head) next = fwd.step_greedy(tok, state);
        else (void)fwd.step(tok, state);
        fms.push_back(ms_since(f0));
    };
    d.top = [&] { return next; };
    d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), state.data(), fp32_row_bytes); };
    d.import_row = [&](std::span<const std::byte> b) {
        state.resize(fp32_row_bytes / sizeof(float));
        std::memcpy(state.data(), b.data(), fp32_row_bytes);
    };
    // --pipe-guess copy: pipelined speculation on stage 0 (layer_pipeline.hpp DecodeOps::guess / rewind) with the shared
    // copy proposer over prompt + confirmed ids; a miss rewinds the guessed row (Forward::rewind). Bits unchanged.
    strix::spec::ContextProposer proposer;
    strix::spec::Proposal proposal;
    if (pipe_guess && rank == 0U) {
        proposer.commit(prompt);
        d.guess = [&](std::uint32_t last, std::uint32_t& guess) {
            return strix::spec::copy_next(proposer, proposal, last, guess);
        };
        d.rewind = [&] { fwd.rewind(); };
    }
    layers::Link lk;
    lk.send = [t](std::span<const std::byte> b) { t->send(b); };
    lk.receive = [t](std::span<std::byte> b) { t->receive(b); };
    barrier();
    const auto dec = layers::decode(place, first_token, gen, rank == 1U ? &lk : nullptr, rank == 0U ? &lk : nullptr, d);
    std::cout << "ids";
    for (const auto id : dec.ids) std::cout << ' ' << id;
    const double steps = gen > 1U ? static_cast<double>(gen - 1U) : 0.0;
    std::cout << "\ntime gen_ms=" << std::setprecision(1) << dec.total_ms << " decode_tok_s=" << std::setprecision(2)
              << (dec.total_ms > 0 ? 1000.0 * steps / dec.total_ms : 0.0) << " stage " << rank << "\n";
    if (d.guess) std::cout << "pipe guess copy: guesses " << dec.guesses << " hits " << dec.hits << " of " << (gen > 1U ? gen - 1U : 0U) << " steps\n";
    if (!fms.empty()) {
        std::sort(fms.begin(), fms.end());
        std::cout << "decode stage " << rank << " forward ms median " << std::setprecision(2) << fms[fms.size() / 2U] << " min "
                  << fms.front() << " max " << fms.back() << " n " << fms.size() << "\n";
    }
    return 0;
}

// Interleaved virtual stages of the shared layer pipeline (--stage-map CUTS, e.g. 0,10,21,32,42; strix/pair/stage_map.hpp,
// layers::prefill / decode over a StageMap): stage s runs on rank s % 2. This rank builds one Forward per stage it owns
// (a layer range of the same pack: the weights and caches of those layers only, as a two-stage rank holds its half), so
// the pipe fills and drains in one stage (P / 2v) instead of one half-pass (P / 2). Both seam directions ride the one pair
// link through the shared LinkMux; the decode then runs on the raw link (2v hops per token). Bits: every layer sees the
// same windows in prompt order (the shared stage-map invariant), so the head logits equal the two-stage and the one-node
// prefill at the same width.
int run_pair_stages(strix::hy4::hipbind::ForwardOptions o, const std::vector<std::uint32_t>& prompt, std::uint32_t gen,
                    const std::string& map_text, std::uint32_t repeat, std::uint16_t port, bool pipe_guess,
                    const strix::profile::multi_device::PlacementVote& vote, std::uint64_t profile,
                    const strix::ModelContentIdentity& model) {
    namespace layers = strix::pair::layers;
    using Forward = strix::hy4::hipbind::Forward;
    using clock = std::chrono::steady_clock;
    const auto ms_since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
    const unsigned rank = strix::pair::env_rank("HY4");
    if (o.prompt_rows == 0U) throw std::invalid_argument("the pair runs the prompt in windows: --prompt-rows R");
    const auto full = strix::hy4::load_hy4_config(o.parts.front());
    const std::uint32_t depth = o.depth != 0U ? o.depth : full.layers;
    const auto map = strix::pair::StageMap::parse(map_text, depth);
    layers::check_stage_map(map, rank, true);
    struct Owned {
        std::uint32_t stage = 0, first = 0, last = 0;
        std::unique_ptr<Forward> fwd;
        double ms = 0;  // this pass: the forward calls of every chunk of the stage
    };
    std::vector<Owned> own;
    const auto t_load = clock::now();
    std::uint64_t load_bytes = 0;
    std::uint32_t load_tensors = 0;
    for (std::uint32_t s = 0; s < map.stages(); ++s) {
        if (map.owner(s) != rank) continue;
        auto so = o;
        so.first = map.cuts[s].layer;
        so.last = map.cuts[s + 1U].layer;
        own.push_back({s, so.first, so.last, std::make_unique<Forward>(so), 0.0});
        load_bytes += own.back().fwd->load_report().bytes;
        load_tensors += own.back().fwd->load_report().tensors;
    }
    std::cout << "hy4 rank " << rank << " stage map " << map.text() << " (v=" << map.virtual_stages() << ") stages";
    for (const auto& w : own) std::cout << ' ' << w.stage << ":[" << w.first << ',' << w.last << ')';
    std::cout << " rows=" << o.prompt_rows << "\nload tensors=" << load_tensors << " GiB=" << std::fixed << std::setprecision(3)
              << static_cast<double>(load_bytes) / 1073741824.0 << " s=" << std::setprecision(2) << ms_since(t_load) / 1000.0
              << "\n" << std::flush;
    const auto by_range = [&own](std::uint32_t a, std::uint32_t b) -> Owned& {
        for (auto& w : own)
            if (w.first == a && w.last == b) return w;
        throw std::logic_error("hy4 stage map: a range this rank does not own");
    };
    const auto by_stage = [&own](std::uint32_t s) -> Owned& {
        for (auto& w : own)
            if (w.stage == s) return w;
        throw std::logic_error("hy4 stage map: a stage this rank does not own");
    };
    auto link = strix::pair::open_link(rank, "HY4", port);
    strix::dist::Transport* t = link.get();
    const auto seam_format = own.front().fwd->seam_format();
    agree_hy4_pair(*t, rank, vote, profile, model, o, prompt, gen, repeat,
                   layers::fnv(14695981039346656037ULL, map.text()),
                   2U | (pipe_guess ? 1U : 0U) | (seam_format == layers::SeamFormat::bf16_exact ? 4U : 0U));
    const std::size_t row_bytes = own.front().fwd->seam_row_bytes();
    const std::size_t fp32_row_bytes = own.front().fwd->seam_fp32_row_bytes();
    const std::uint32_t W = o.prompt_rows;
    const std::uint64_t identity = layers::fnv(
        layers::fnv(14695981039346656037ULL, "hy4|" + std::to_string(strix::hy4::hy4_model_content_bytes(o.parts)) + "|" +
                                                 std::to_string(depth) + "|" + map.text() + "|" + std::to_string(W)),
        std::span<const std::uint32_t>(prompt));
    const auto chunks = layers::windows(prompt.size(), W).size();
    const auto barrier = [&] {  // both ranks start each timed phase together (load skew stays out of the timing)
        std::uint64_t w = 0x52524142ULL;
        if (rank == 0U) {
            t->receive(std::as_writable_bytes(std::span(&w, 1)));
            t->send(std::as_bytes(std::span(&w, 1)));
        } else {
            t->send(std::as_bytes(std::span(&w, 1)));
            t->receive(std::as_writable_bytes(std::span(&w, 1)));
        }
    };
    // The seam copies run on the stream of the stage that produces (save, after its range) or consumes (load, before its
    // range) the rows: prefill(map) calls seam(load) for step k before range(k), so `step` indexes the pipes' order.
    Owned* cur = &own.front();
    strix::pair::StagePipes* pipes_now = nullptr;
    std::size_t step = 0;
    std::vector<float> head_logits;
    layers::StageOps ops;
    ops.row_bytes = row_bytes;
    ops.seam_format = seam_format;
    ops.range = [&](std::span<const std::uint32_t> tok, const layers::Window& w, std::uint32_t a, std::uint32_t b, bool head) {
        auto& st = by_range(a, b);
        cur = &st;
        const auto r0 = clock::now();
        const auto& l = st.fwd->prefill_window(tok, w.start, head);
        if (head) head_logits = l;
        st.ms += ms_since(r0);
        ++step;
    };
    ops.seam = [&](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
        if (!save) cur = &by_stage(pipes_now->order().at(step).stage);
        f.staging->copy(save, 0, cur->fwd->seam_rows(), bytes);
    };
    ops.fence = [&] { cur->fwd->sync(); };
    std::uint32_t first_token = 0;
    std::uint64_t digest0 = 0;
    const bool head_rank = rank == map.owner(map.stages() - 1U);
    for (std::uint32_t pass = 0; pass < repeat; ++pass) {
        for (auto& w : own) {
            if (pass != 0U) w.fwd->reset();
            w.fwd->sync();
            w.ms = 0;
        }
        barrier();  // before the pipes: their progress threads read the same transport
        const bool delivery_verified = strix::pair::agreed_delivery_verified(*t);  // negotiate raw before LinkMux starts its reader
        strix::pair::LinkMux mux([t](std::span<const std::byte> d) { t->send(d); }, [t](std::span<std::byte> d) { t->receive(d); },
                                 [t](const std::string& why) { t->abort(why); }, 2U, std::size_t{16} << 20U);
        const auto channel = [&mux](std::uint32_t ch) {
            return strix::pair::PipeLink{[&mux, ch](std::span<const std::byte> d) { mux.send(ch, d); },
                                         [&mux, ch](std::span<std::byte> d) { mux.receive(ch, d); },
                                         [&mux] { mux.abort("hy4 stage pipe stopped"); }};
        };
        strix::pair::PipeOptions po;
        po.validate = layers::stage_validator(identity, map, W, row_bytes, seam_format);
        po.profile_label = "hy4-stage-profile";
        po.delivery_verified = delivery_verified;  // negotiated, both ranks the same
        auto pipes = std::make_unique<strix::pair::StagePipes>(
            rank, map, chunks, channel(0U), channel(1U), std::move(po), [&cur, W, row_bytes] {
                return strix::pair::make_hip_pipe_staging(std::size_t{W} * row_bytes,
                                                          [&cur] { return static_cast<hipStream_t>(cur->fwd->stream_handle()); });
            });
        pipes_now = pipes.get();
        step = 0;
        const auto t0 = clock::now();
        const auto st = layers::prefill(map, rank, prompt, W, identity, *pipes, ops);
        for (auto& w : own) w.fwd->sync();
        const double wall = ms_since(t0);
        pipes.reset();
        pipes_now = nullptr;
        mux.close();
        const std::uint64_t digest = head_rank ? strix::cli::logits_fnv(head_logits) : 0U;
        if (pass == 0U) digest0 = digest;
        double busy = 0;
        for (const auto& w : own) busy += w.ms;
        std::cout << "prefill tokens=" << prompt.size() << " rows=" << W << " map " << map.text() << " rank " << rank << " run "
                  << pass << " (" << (pass == 0U ? "cold" : "warm") << ") ms=" << std::setprecision(1) << wall << " tok_s="
                  << 1000.0 * static_cast<double>(prompt.size()) / wall << " seam_wait_ms=" << st.wait_ms << " seal_ms="
                  << st.seal_ms << " busy_ms=" << busy << " windows=" << chunks
                  << (pass != 0U && digest != digest0 ? " REPEAT_DIGEST_DIFFERS" : "") << "\n";
        std::cout << "stage ms per window:";
        for (const auto& w : own)
            std::cout << ' ' << w.stage << ":[" << w.first << ',' << w.last << ")=" << w.ms / static_cast<double>(chunks);
        std::cout << "\n";
        if (head_rank) {
            first_token = greedy(head_logits);
            print_top(prompt.size() - 1U, prompt.back(), head_logits, 5U);
            std::cout << "hy4 prefill run " << pass << ": " << prompt.size() << " tokens wall " << std::setprecision(1) << wall
                      << " ms logits_fnv64 " << std::hex << std::setw(16) << std::setfill('0') << digest << std::dec << std::setfill(' ')
                      << "\n" << std::flush;
            std::cerr << "prefill-wall-ms=" << wall << "\n";
        }
    }
    // Greedy decode over the same map on the raw link: the row visits the 2v stages, the head rank relays the token.
    std::vector<float> state(fp32_row_bytes / sizeof(float));
    std::uint32_t next = 0;
    layers::DecodeOps d;
    d.row_bytes = fp32_row_bytes;
    d.seam_format = seam_format;
    d.range = [&](std::uint32_t tok, std::uint32_t a, std::uint32_t b, bool head) {
        auto& st = by_range(a, b);
        if (head) next = st.fwd->step_greedy(tok, state);
        else (void)st.fwd->step(tok, state);
    };
    d.top = [&] { return next; };
    d.export_row = [&](std::span<std::byte> b) { std::memcpy(b.data(), state.data(), fp32_row_bytes); };
    d.import_row = [&](std::span<const std::byte> b) {
        state.resize(fp32_row_bytes / sizeof(float));
        std::memcpy(state.data(), b.data(), fp32_row_bytes);
    };
    strix::spec::ContextProposer proposer;
    strix::spec::Proposal proposal;
    if (pipe_guess && rank == map.owner(0U)) {
        proposer.commit(prompt);
        d.guess = [&](std::uint32_t last, std::uint32_t& guess) {
            return strix::spec::copy_next(proposer, proposal, last, guess);
        };
        d.rewind = [&] { by_range(map.cuts[0].layer, map.cuts[1].layer).fwd->rewind(); };
    }
    layers::Link lk;
    lk.send = [t](std::span<const std::byte> b) { t->send(b); };
    lk.receive = [t](std::span<std::byte> b) { t->receive(b); };
    barrier();
    const auto dec = layers::decode(map, rank, first_token, gen, lk, d);
    std::cout << "ids";
    for (const auto id : dec.ids) std::cout << ' ' << id;
    const double steps = gen > 1U ? static_cast<double>(gen - 1U) : 0.0;
    std::cout << "\ntime gen_ms=" << std::setprecision(1) << dec.total_ms << " decode_tok_s=" << std::setprecision(2)
              << (dec.total_ms > 0 ? 1000.0 * steps / dec.total_ms : 0.0) << " rank " << rank << "\n";
    if (d.guess) std::cout << "pipe guess copy: guesses " << dec.guesses << " hits " << dec.hits << '\n';
    return 0;
}

int run(int argc, char** argv) {
    const auto kept = strix::pair::strip_flags(argc, argv, "HY4", false);  // --rank / --peer / --transport -> HY4_*
    (void)kept;
    namespace md = strix::profile::multi_device;
    strix::hy4::hipbind::ForwardOptions o;
    std::vector<std::uint32_t> prompt, teacher;
    std::uint32_t gen = 0, top = 5, cut = 0, repeat = 1;
    std::uint16_t port = 29755;
    bool timing = false, rows_explicit = false;
    std::optional<bool> pipe_guess;
    std::string stage_map;  // --stage-map CUTS|auto: interleaved virtual stages (pair or single-node local emulation)
    unsigned stage_world = 2U;  // --stage-world W (>= 2): rank world for --stage-map (world 3 supported for local emulation)
    // Exact tensor-parallel decode over 2 whole-model ranks (Forward::enable_tp; the shared gather link and planner, as the
    // Qwen dense TP binding): --tp-rank 0|1 [--tp-transport usb4auto|tcp-listen:PORT|tcp-connect:HOST:PORT]
    // --tp-rates GB/s,GB/s [--tp-trip-us U] [--tp-force] [--prefill-route auto|one|stages|ring]. Each rank loads the whole
    // pack; the batched prompt primes both ranks as the shared pair prime (hy4_hip_prime.hpp: auto = the context-parallel
    // window ring where the shared rule relayout::stage_prime_wins holds, else every rank prefills alone; bits = the
    // one-node prime either way); the decode steps run on both ranks with this rank's shares; the plan refuses the pair
    // when it does not win (unless forced).
    int tp_rank = -1;
    std::string tp_spec = "usb4auto";
    std::vector<double> tp_rates;
    double tp_trip_us = 0.0;
    bool tp_force = false, measured_tp = false, pair_expected = false;
    std::string deploy_file;  // --deploy FILE|auto: shared pair admission before any device owner; --deploy-check prints it only
    bool deploy_check = false;
    std::string prefill_route = "auto";
    std::string phase_cost_file;
    std::string pair_receipt = strix::envcfg::text("STRIX_PLACEMENT_RECEIPT") ?
        strix::envcfg::text("STRIX_PLACEMENT_RECEIPT") : "";
    std::string pair_model = STRIX_HY4_MODEL_DESCRIPTION;
    bool pair_model_explicit = false;
    std::optional<md::Form> pair_placement;
    std::vector<double> verify_seeds;
    GateRef gref;           // --gate-ref (long BASE reference in pieces)
    bool head_explicit = false;
    bool print_config = false;
    // Exact speculative decode (src/hy4/hy4_speculation.hpp): --mtp forces it, --no-mtp / STRIX_MTP=0 opt out; the
    // EXACT prompt runs as verify rows of --prompt-vrows R (1..8, 0 = one step per position; each row bitwise the step).
    // The model supplies the default DFly2 sidecar and lookup alongside bundled MTP.
    std::string dfly_arm, dfly_text;
    std::uint32_t dfly_block = 0;
    std::uint32_t prompt_vrows = strix::hy4::hipbind::rows::kMaxVerifyRows;
    std::string dump_path;  // --dump-logits F: every host logits row (FP32, vocab floats per step) appended to F
    std::vector<strix::hy4::hipbind::PairWindowCost> window_costs;  // --window-costs ROWS:MS,... (pair calibration)
    // The shared profile and Hy4 option bindings preserve explicit overrides for both the receipt and execution.
    std::vector<std::string> args(argv + 1, argv + argc);
    strix::profile::Inputs inputs;
    const auto profile_overrides = strix::hy4::take_profile_options(args, inputs);
    rows_explicit = profile_overrides.prompt_rows.has_value();
    head_explicit = profile_overrides.head_q8.has_value();
    o.prompt_rows = profile_overrides.prompt_rows.value_or(o.prompt_rows);
    o.head_q8 = profile_overrides.head_q8.value_or(o.head_q8);
    strix::serve::SamplingCli sampling;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const bool more = i + 1 < args.size();
        if (a == "--print-effective-config") print_config = true;
        else if (a == "--ids-file" && more) prompt = strix::cli::read_digit_run_ids(args[++i]);
        else if (a == "--teacher" && more) teacher = strix::cli::read_digit_run_ids(args[++i]);
        else if (a == "--gen" && more) gen = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (sampling.read(a, strix::cli::value_after(args, i))) {}
        else if (a == "--layers" && more) o.depth = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--context" && more) o.context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--top" && more) top = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (strix::session::speculation_opt_out_argument(a)) {}  // read by speculation_run_from_arguments
        else if (a == "--mtp") {}  // read by speculation_run_from_arguments
        else if (a == "--dfly" && more) dfly_text = args[++i];
        else if (a == "--dfly-format" && more) o.dfly_format = args[++i];
        else if (a == "--dfly-block" && more) dfly_block = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--dfly-arm" && more) dfly_arm = args[++i];
        else if (a == "--prompt-vrows" && more) {
            prompt_vrows = static_cast<std::uint32_t>(std::stoul(args[++i]));
            if (prompt_vrows > strix::hy4::hipbind::rows::kMaxVerifyRows) throw std::invalid_argument("--prompt-vrows 0..8");
        }
        else if (a == "--timing") timing = true;
        else if (a == "--gate-ref") gref.on = true;
        else if (a == "--verify-rows" && more) o.verify_rows = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--state-in" && more) gref.state_in = args[++i];
        else if (a == "--state-out" && more) gref.state_out = args[++i];
        else if (a == "--until" && more) gref.until = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--budget" && more) gref.budget_s = std::stod(args[++i]);
        else if (a == "--score" && more) gref.score.push_back(parse_range(args[++i]));
        else if (a == "--save-at" && more) {
            const std::string v = args[++i];
            const auto colon = v.find(':');
            if (colon == std::string::npos) throw std::invalid_argument("--save-at P:FILE");
            gref.save_at.emplace_back(static_cast<std::uint32_t>(std::stoul(v.substr(0, colon))), v.substr(colon + 1));
        }
        else if (a == "--dump-logits" && more) dump_path = args[++i];
        else if (a == "--window-costs" && more) window_costs = parse_window_costs(args[++i]);
        else if (a == "--cut" && more) cut = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--stage-map" && more) stage_map = args[++i];
        else if (a == "--stage-world" && more) {
            stage_world = static_cast<unsigned>(std::stoul(args[++i]));
            if (stage_world < 2U) throw std::invalid_argument("--stage-world must be >= 2");
        }
        else if (a == "--repeat" && more) repeat = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--port" && more) port = static_cast<std::uint16_t>(std::stoul(args[++i]));
        else if (a == "--pair-expected") pair_expected = true;
        else if (a == "--pair-model" && more) { pair_model = args[++i]; pair_model_explicit = true; }
        else if (a == "--pair-receipt" && more) pair_receipt = args[++i];
        else if (a == "--pair-placement" && more) {
            pair_placement = md::parse_form(args[++i]);
            if (pair_placement != md::Form::layers && pair_placement != md::Form::tensor &&
                pair_placement != md::Form::ring)
                throw std::invalid_argument("--pair-placement layers|tensor|ring");
        }
        else if (a == "--verify-ms" && more) verify_seeds = strix::hy4::hipbind::rows::parse_verify_seeds(args[++i]);
        else if (a == "--tp-rank" && more) tp_rank = static_cast<int>(std::stoul(args[++i]));
        else if (a == "--tp-transport" && more) tp_spec = args[++i];
        else if (a == "--tp-trip-us" && more) tp_trip_us = std::stod(args[++i]);
        else if (a == "--tp-force") tp_force = true;
        else if (a == "--deploy" && more) deploy_file = args[++i];
        else if (a == "--deploy-check") deploy_check = true;
        else if (a == "--prefill-route" && more) {
            prefill_route = args[++i];
            if (!strix::hy4::hipbind::prime::valid_route(prefill_route)) throw std::invalid_argument("--prefill-route auto|one|stages|ring");
        }
        else if (a == "--phase-costs" && more) phase_cost_file = args[++i];
        else if (a == "--tp-rates" && more) {
            std::stringstream ss(args[++i]);
            for (std::string v; std::getline(ss, v, ',');) tp_rates.push_back(std::stod(v));
        }
        else if (a == "--pipe-guess" && more) {
            const std::string v = args[++i];
            if (v != "copy" && v != "off") throw std::invalid_argument("--pipe-guess copy|off");
            pipe_guess = v == "copy";
        }
        else if (!a.empty() && a[0] != '-') o.parts.emplace_back(a);
        else throw std::invalid_argument("unknown argument " + a);
    }
    const auto row_rule = sampling.row_rule();
    const bool samples = row_rule.sampled();
    if (samples && (tp_rank >= 0 || strix::envcfg::text("HY4_RANK") || !deploy_file.empty() ||
                    !teacher.empty() || gref.on))
        throw std::invalid_argument("Hy4 CLI sampling requires single-rank generation without teacher or reference capture");
    if (o.parts.size() == 1U && !strix::hy4::is_hf_checkpoint_path(o.parts.front())) {
        const auto parts = strix::weight_pack::gguf_parts(o.parts.front().string());
        o.parts.assign(parts.begin(), parts.end());
    }
    if (deploy_check && deploy_file.empty()) throw std::invalid_argument("--deploy-check needs --deploy FILE|auto");
    bool layer_pair = strix::envcfg::text("HY4_RANK") != nullptr;
    std::optional<strix::deploy::Spec> deployment;
    if (!deploy_file.empty()) {
        if (o.parts.empty()) throw std::invalid_argument("--deploy requires a GGUF pack");
        if (!deploy_check && !layer_pair && tp_rank < 0)
            throw std::invalid_argument("--deploy requires --rank or --tp-rank for pair execution");
        deployment = strix::deploy::load_spec(deploy_file);
        if (layer_pair && !pair_placement) {
            if (deployment->topology == "pipeline") pair_placement = md::Form::layers;
            if (deployment->topology == "tp2") pair_placement = md::Form::tensor;
        }
    }
    namespace hp = strix::hy4::profile;
    namespace hr = strix::hy4::hipbind::rows;
    hipDeviceProp_t prop{};
    int hip_device = 0;
    if (hipGetDevice(&hip_device) == hipSuccess) (void)hipGetDeviceProperties(&prop, hip_device);
    const auto arch = hp::device_of(prop.gcnArchName);
    if (layer_pair && tp_rank >= 0)
        throw std::invalid_argument("--tp-rank replaces --rank and the automatic pair planner");
    if ((pair_placement || pair_expected) && !layer_pair && tp_rank < 0)
        throw std::invalid_argument("--pair-placement needs --rank or a two-node topology");

    const bool stage_route = stage_map.empty() && cut == 0U && !pipe_guess.value_or(false) && window_costs.empty();
    // The route the argument list spells (hy4_speculation.hpp); the pack and the topology complete it.
    auto spec_run = strix::hy4::speculation_run_from_arguments(
        args, strix::envcfg::text(strix::session::speculation_environment), {!teacher.empty(), !dump_path.empty()});
    if (!o.parts.empty() && (!print_config || deployment || (layer_pair && !pair_receipt.empty())))
        spec_run.block_in_pack = strix::hy4::load_hy4_config(o.parts.front()).nextn > 0U;
    spec_run.whole_model = o.depth == 0U;
    const bool spec_room = prompt.size() + gen + hr::kMaxVerifyRows <= o.context;
    std::optional<strix::serve::Json> placement_config;
    // The decision both ranks must share; an explicit --tp-rank is the tensor form without a measured reference.
    auto pair_vote = md::placement_vote(tp_rank >= 0 ? md::Form::tensor : md::Form::layers, {});
    bool placement_ring = false;
    if (layer_pair) {
        const auto rank = strix::pair::env_rank("HY4");
        const auto* transport = strix::envcfg::text("HY4_TRANSPORT");
        const auto& topology = strix::device::process_topology(static_cast<int>(rank), transport ? transport : "usb4auto");
        const auto native = hp::resolve({arch, hp::Topology::one_node, prompt.size()}, inputs);
        const auto* width = native->find("prompt_rows");
        const auto rows = rows_explicit ? o.prompt_rows : width && strix::profile::applied(width->status) ?
            static_cast<std::uint32_t>(std::stoul(width->value)) : 0U;
        const bool compatible = stage_route && repeat == 1U && gen > 1U && spec_room && !spec_run.per_step_route &&
            strix::hy4::speculation(spec_run).enabled && rows != 0U && (o.verify_rows == 0U || o.verify_rows == hr::kMaxVerifyRows) &&
            tp_trip_us == 0.0 && !tp_force && verify_seeds.empty() && tp_rates.empty() &&
            strix::envcfg::flag("STRIX_TP_CHANNEL", true) && strix::envcfg::flag("STRIX_HY4_TP_JOIN_BF16", true) &&
            strix::envcfg::flag("STRIX_HY4_TP_DRAFT", true) && hr::expert_union_enabled();
        std::optional<md::BandReceipt> receipt;
        if (!pair_receipt.empty()) receipt = md::load_band_receipt(pair_receipt);
        const auto layout = compatible ? strix::hy4::tensor_layout(native->resolution, rows) : std::string{};
        auto q = strix::hy4::pair_query(topology, native->resolution.profile, prompt.size(), o.context, gen,
                                         transport ? transport : "usb4auto", hp::device_name(arch), layout,
                                         receipt ? &*receipt : nullptr);
        q.placement = pair_placement;
        q.rank_executor = true;
        const auto description = strix::model_description::load(pair_model);
        const auto policy = md::parse_policy(description);
        auto decision = strix::hy4::resolve_pair_placement(description, q);
        if (!pair_placement && (!stage_route || o.depth != 0 || rows == 0U) && decision.form == md::Form::ring &&
            policy.forms.contains(md::Form::layers)) {
            q.placement = md::Form::layers;
            decision = strix::hy4::resolve_pair_placement(description, q);
        }
        placement_config = decision.json(policy, q);
        pair_vote = md::placement_vote(decision.form, decision.ladder_reference);
        if (!print_config && !deploy_check) std::cout << "pair placement " << placement_config->dump() << '\n';
        if ((decision.form == md::Form::tensor || decision.form == md::Form::ring) && (!print_config || deployment)) {
            if (!stage_route || o.depth != 0 || rows == 0U)
                throw std::invalid_argument("tensor/ring placement needs a whole model, windows and no stage overrides");
            if (tp_rates.empty()) for (const auto& node : topology.nodes) tp_rates.push_back(node.memory_gbytes_ps);
            // A topology without read rates (the default two-node declaration): the form's equal expert shares.
            if (std::any_of(tp_rates.begin(), tp_rates.end(), [](double g) { return !(g > 0.0); })) tp_rates.assign(2U, 1.0);
            (void)strix::pair::tp::rank_rates({}, tp_rates, 2U);
            layer_pair = false;
            tp_rank = static_cast<int>(rank);
            tp_spec = transport ? transport : "usb4auto";
            measured_tp = !decision.ladder_reference.empty();
            placement_ring = decision.form == md::Form::ring;
        }
    }
    // A pair width picked from --window-costs is a prompt_rows setting like --prompt-rows: the resolver stamps it.
    // On the interleaved pair route (no two-stage option) the shared planner picks the width from the prompt
    // length and the measured pair cost (hy4_hip_plan.hpp pair_stage_plan); the width changes no bit. The pair always runs
    // in windows, so the pick does not wait for a profile width: a profile whose prompt_rows lever is pending leaves 0 here.
    if (layer_pair && !rows_explicit) {
        std::uint32_t picked = strix::hy4::hipbind::pair_window_rows(prompt.size(), window_costs);
        if (picked == 0U && stage_route && !o.parts.empty() && !prompt.empty()) {
            const std::uint32_t depth = o.depth != 0U ? o.depth : strix::hy4::load_hy4_config(o.parts.front()).layers;
            picked = strix::hy4::hipbind::pair_stage_plan(prompt.size(), depth).choice.chunk;
        }
        if (picked != 0U && picked != o.prompt_rows) {
            o.prompt_rows = picked;
            inputs.cli.emplace_back("prompt_rows", std::to_string(picked));
        }
    }
    // The timing key of this run (strix/profiles/hy4.hpp rank_execution) is spelled only on the route it names: one node,
    // the whole model, device greedy ids, the default drafter, no dumps, timers, replays or calibration seeds. The promotion
    // key adds the content identity of the GGUF parts (file names as the pack's names), read only when a sealed row or
    // STRIX_PROMOTION_KEY=1 asks for it. Other runs keep an empty execution: no timing row decides them.
    const bool keyed_route = !print_config && !layer_pair && tp_rank < 0 && stage_route && o.depth == 0U && top == 0U &&
        gen > 0U && !o.parts.empty() && dump_path.empty() && teacher.empty() && !timing && !gref.on && verify_seeds.empty() &&
        dfly_arm.empty() && (dfly_text.empty() || dfly_text == "off") &&
        (o.verify_rows == 0U || o.verify_rows == hr::kMaxVerifyRows);
    const std::string device_product = keyed_route ? strix::device::hip_cost_device_identity() : std::string{};
    const std::string pack_name = keyed_route ? [&] {
        auto p = o.parts.front().lexically_normal();
        auto name = p.filename().string();
        if (name.empty()) name = p.parent_path().filename().string();
        return name;
    }() : std::string{};
    const bool mtp_decode = strix::hy4::speculation(spec_run).enabled && gen > 1U && spec_room;
    const hp::RankExecution rank_run{device_product, pack_name, static_cast<std::uint32_t>(prompt.size()), o.context, gen,
                                     std::max(repeat, 1U), mtp_decode ? "mtp" : "plain"};
    const std::string execution = keyed_route ? hp::rank_execution(rank_run, inputs) : std::string{};
    const char* promotion_request = strix::profile::environment(inputs.env, "STRIX_PROMOTION_KEY");
    strix::profile::PromotionScope promotion;
    if (!execution.empty() && hp::promotion_key_wanted(promotion_request != nullptr ? promotion_request : "")) {
        std::vector<strix::ModelContentFile> files;
        if (o.parts.size() == 1U && strix::hy4::is_hf_checkpoint_path(o.parts.front())) {
            files = strix::hy4::hy4_model_content_files(o.parts);
        } else {
            for (const auto& part : o.parts) files.push_back({part.filename().string(), part});
        }
        promotion = {device_product, strix::model_content_identity_hex(strix::build_model_content_identity(files)),
                     std::string(hp::kRankRoute), 1U};
    }
    const std::string promotion_execution = hp::rank_promotion_execution(rank_run, inputs, promotion);
    // The regime (device, topology, this prompt's length) selects the qualified FAST cells (strix/profiles/hy4.hpp).
    const hp::Regime regime{arch, layer_pair ? hp::Topology::pair : hp::Topology::one_node, prompt.size(), execution,
                            promotion_execution, tp_rank >= 0};
    const auto resolved = hp::resolve(regime, inputs);
    const auto& profile = resolved->resolution;
    const auto load_profile = strix::hy4::forward_profile(profile);
    if (!rows_explicit) o.prompt_rows = load_profile.prompt_rows.value_or(o.prompt_rows);
    if (deployment) {
        // Check the final executor and its resolved prompt width before creating a device owner.
        // Inspection without a rank can still request an explicit pair inventory.
        if (profile.profile == strix::profile::Name::turbo)
            throw std::invalid_argument("--deploy: Hy4 TURBO iu4 images are not in the pair census");
        const auto source = strix::hy4::open_hy4_tensor_source(o.parts);
        const auto& cfg = source->config();
        std::vector<strix::hy4::hipbind::TensorSize> sizes;
        sizes.reserve(source->tensors().size());
        for (const auto& tensor : source->tensors()) sizes.push_back({tensor.name, tensor.byte_size});
        const unsigned rank = tp_rank >= 0 ? static_cast<unsigned>(tp_rank) : layer_pair ? strix::pair::env_rank("HY4") : 0U;
        const auto* transport = strix::envcfg::text("HY4_TRANSPORT");
        const bool tensor = tp_rank >= 0 || (!layer_pair && deployment->topology == "tp2");
        auto inv = strix::hy4::hipbind::deploy_inventory(cfg, sizes, o.prompt_rows ? o.prompt_rows : 4096U,
            std::max(o.verify_rows, hr::kMaxVerifyRows), cut, tensor ? tp_spec : (transport ? transport : "usb4auto"));
        inv.profile = profile.word();
        const auto devices = strix::deploy::inspection_devices(*deployment, rank, strix::deploy::probe_device());
        const auto plan = strix::deploy::resolve_bound_layer_pair(*deployment, devices, inv, tensor ? "tp2" : "pipeline", o.context);
        std::cout << plan.to_json() << '\n';
        if (deploy_check) return plan.refused ? 1 : 0;
        strix::deploy::require_plan(plan);
    }
    // STRIX_ROT_LUT_PACK (opt-in; unset: nothing is read): the pack is verified against the GGUF; the forward consumes
    // the head class and the other stage classes are declined by name (hy4/hy4_rot_lut.hpp).
    if (!print_config) {
        o.rot_lut = strix::hy4::forward_rot_lut_pack(o.parts, profile.profile, std::cerr);
        if (tp_rank >= 0 && o.rot_lut && !strix::hy4::rot_lut_route(o.rot_lut.get()).empty())
            throw std::invalid_argument("--tp-rank does not bind STRIX_ROT_LUT_PACK: one node or the layer pair");
    }
    // The other shared multipliers (paged KV, burst gear, paged lookup) have no binding here: refused or recorded.
    if (!print_config) strix::hy4::require_unbound_levers(profile.profile, std::cerr);
    o.prompt_q8_f16 = load_profile.prompt_q8_f16;
    o.pf_router_wmma = load_profile.pf_router_wmma;
    o.prefill_expert_a8 = resolved->prefill_expert_a8;
    o.prefill_moe_w4a4 = resolved->prefill_moe_w4a4;
    // A run that spells the promotion key prints its profile receipt (levers.LEVER.promotion_reference), the evidence a
    // promotion seal reads.
    if (!promotion_execution.empty()) std::cout << profile.json() << '\n';
    if (print_config) {
        auto config = strix::serve::parse_json(profile.json());
        if (o.prefill_expert_a8) config.set("prefill_expert_a8", strix::serve::Json(true));
        if (o.prefill_moe_w4a4) config.set("prefill_moe_w4a4", strix::serve::Json("rot-g32-image-stream-unqualified"));
        if (placement_config) config.set("multi_device", std::move(*placement_config));
        if (!phase_cost_file.empty()) config.set("phase_costs", strix::serve::Json("pending runtime admission"));
        std::cout << config.dump() << '\n';
        return 0;
    }
    if (!head_explicit) o.head_q8 = load_profile.head_q8.value_or(o.head_q8);
    o.decode_iu4 = load_profile.decode_iu4;
    o.decode_q6 = load_profile.decode_q6;
    o.moe_route_bf16 = load_profile.moe_route_bf16;
    strix::profile::apply(profile);  // environment levers the profile sets (pf_mha), before any forward reads them
    std::cout << profile.describe() << "regime " << hp::device_name(regime.device) << " / " << hp::topology_name(regime.topology)
              << " / prompt " << regime.prompt_tokens << "\n" << std::flush;
    for (const auto& line : profile.receipt_lines()) std::cerr << line << '\n';
    for (const auto& n : profile.notices()) std::cerr << n << '\n';
    for (const auto& e : profile.entries)
        if (!e.reason.empty()) std::cerr << e.lever->name << ": " << e.reason << '\n';
    if (o.parts.empty() || prompt.empty())
        throw std::invalid_argument("usage: strix-hy4-rank PART1.gguf [PART2.gguf] --ids-file F [--gen N] [--teacher F] [--layers D] "
                                    "[--context C] [--top K] [--timing] [--prompt-rows R] [--dump-logits F] [--profile exact|fast|turbo] [--dfly-arm sel|only [--dfly FILE|off]] "
                                    "[--rank 0|1 --cut K | --stage-map C0,C1,..,L|off --repeat K --port P --pipe-guess copy|off --window-costs ROWS:MS,...] [--deploy FILE|auto [--deploy-check]]");
    // The whole-model route can verify drafts on one node or both tensor ranks.
    // The layer split instead uses the shared pipeline's copy hook.
    spec_run.whole_model = !layer_pair && spec_run.whole_model;
    const auto spec_decision = strix::hy4::speculation(spec_run);
    const bool spec_on = spec_decision.enabled && gen > 1U && spec_room && o.verify_rows != 1U &&
                         (o.prompt_rows != 0U || prompt_vrows != 0U);
    if (!dfly_arm.empty() && dfly_arm != "sel" && dfly_arm != "only") throw std::invalid_argument("--dfly-arm sel|only");
    const bool dfly_tp_want = tp_rank >= 0 && hr::tp_dfly_shard_enabled();
    const bool dfly_drafts = spec_on && (tp_rank != 1 || dfly_tp_want);
    const auto dfly_policy = (!pair_model_explicit && !o.parts.empty() &&
                              strix::hy4::is_hf_checkpoint_path(o.parts.front()))
        ? strix::hy4::block_drafter_policy(strix::model_data::hy4_1_flash_int4::name)
        : (!pair_model.empty() &&
           (pair_model != STRIX_HY4_MODEL_DESCRIPTION || std::filesystem::exists(pair_model)))
        ? strix::hy4::block_drafter_policy(strix::model_description::load(pair_model))
        : strix::hy4::BlockDrafterPolicy{};
    const auto dfly_file = strix::hy4::resolve_block_drafter(dfly_text, o.parts.front(), dfly_drafts, dfly_policy);
    if (dfly_drafts && !dfly_file.enabled() && (dfly_arm == "only" || dfly_text == "beside"))
        throw std::invalid_argument(dfly_policy.block
            ? "DFly2 requested without a sidecar beside the pack"
            : "DFly2 automatic/beside discovery is disabled by this model's drafter policy (block=false)");
    o.dfly = dfly_file.path;
    if (dfly_drafts)
        std::cout << strix::spec::drafter_receipt("hy4-dfly", dfly_file) << '\n';
    const bool rows_prompt = o.prompt_rows == 0U && prompt_vrows > 0U && spec_run.whole_model && tp_rank < 0 && !gref.on &&
                             dump_path.empty() && !timing;
    if ((spec_on || rows_prompt) && o.verify_rows == 0U) o.verify_rows = hr::kMaxVerifyRows;
    if (rows_prompt) prompt_vrows = std::min(prompt_vrows, o.verify_rows);
    // The next-token workspace also holds the prompt hidden rows (Forward::set_prompt_hidden) that the DFly2 source reads, so
    // `--dfly-arm only` keeps it (without it the prompt pass throws "prompt hidden rows need ForwardOptions::nextn"); only
    // the MTP source itself is skipped for that arm.
    o.nextn = o.nextn || (spec_on && strix::hy4::draft_data::mtp && spec_run.block_in_pack);
    o.prompt_hidden = o.prompt_hidden || (spec_on && tp_rank >= 0 && o.prompt_rows != 0U && prefill_route != "one");
    std::cout << "decode " << (spec_on ? "speculative (verify rows emit the greedy ids)" : "plain steps")
              << " [" << spec_decision.source
              << (spec_decision.enabled && !spec_on ? (gen <= 1U ? ", one id" : ", context holds no verify pass") : "") << "]"
              << (rows_prompt ? "; prompt as verify rows of " + std::to_string(prompt_vrows) : std::string()) << "\n" << std::flush;
    // Pair default: the shared interleaved stage map with v from the shared planner at this width (strix/pair/stage_map.hpp
    // plan_stages over the measured pair cost; bitwise equal to the two-stage cut, measured faster); --stage-map off, --cut,
    // --pipe-guess or --window-costs keep the two-stage route. The measured interleaving assumes symmetric ranks.
    const auto rank_devices = strix::plan::rank_devices(strix::device::resolved_process_topology());
    if (layer_pair && stage_route && o.prompt_rows != 0U &&
        !strix::plan::asymmetric_bandwidth(rank_devices) && !strix::plan::asymmetric_capacity(rank_devices)) {
        const std::uint32_t depth = o.depth != 0U ? o.depth : strix::hy4::load_hy4_config(o.parts.front()).layers;
        const auto plan = strix::hy4::hipbind::pair_stage_plan(prompt.size(), depth, o.prompt_rows);
        std::cout << "pair plan rows " << o.prompt_rows << " map " << plan.map.text() << " (" << plan.choice.reason << ")\n";
        if (plan.map.virtual_stages() > 1U) stage_map = plan.map.text();
    }
    std::optional<md::PhaseMeasurements> phase_costs;
    std::string phase_cost_text;
    if (!phase_cost_file.empty()) {
        if (tp_rank < 0 || prefill_route != "auto" || gref.on || !dump_path.empty())
            throw std::invalid_argument("--phase-costs requires TP2 and --prefill-route auto");
        std::ifstream input(phase_cost_file);
        if (!input) throw std::runtime_error("cannot open " + phase_cost_file);
        std::ostringstream data;
        data << input.rdbuf();
        phase_cost_text = data.str();
        phase_costs = md::parse_phase_measurements(phase_cost_text);
    }
    if (stage_map == "off") stage_map.clear();
    strix::ModelContentIdentity pair_model_identity;
    if (layer_pair || tp_rank >= 0) {
        const auto parts = strix::hy4::hy4_model_content_files(o.parts);
        // The identity hashes every byte of the model on a cold hash cache (minutes): say so, the pair prints nothing else
        // until the weights are loaded.
        std::uint64_t id_bytes = 0;
        for (const auto& part : parts) id_bytes += static_cast<std::uint64_t>(std::filesystem::file_size(part.path));
        std::cout << "pair model identity: hashing " << std::fixed << std::setprecision(1) << static_cast<double>(id_bytes) / 1073741824.0
                  << " GiB (cached after the first run)\n" << std::flush;
        const auto id_t0 = std::chrono::steady_clock::now();
        pair_model_identity = strix::build_model_content_identity(parts);
        std::cout << "pair model identity: done in " << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - id_t0).count() << " s\n" << std::flush;
    }
    auto copy_route = spec_run;
    copy_route.whole_model = strix::hy4::draft_data::lookup;
    copy_route.block_in_pack = false;
    copy_route.explicit_mtp = pipe_guess.value_or(false);
    const bool layer_copy = pipe_guess.value_or(true) && strix::hy4::speculation(copy_route).enabled;
    if (layer_pair && !stage_map.empty()) {
        if (stage_world != 2U)
            throw std::invalid_argument("hy4 rank: multi-node --stage-map requires --stage-world 2 (use single-node --stage-map --stage-world 3 for local emulation)");
        if (cut != 0U || pipe_guess.value_or(false) || !window_costs.empty())
            throw std::invalid_argument("--stage-map replaces --cut; --pipe-guess and --window-costs are two-stage options");
        return run_pair_stages(o, prompt, gen, stage_map, std::max(repeat, 1U), port, layer_copy, pair_vote, profile.fingerprint(), pair_model_identity);
    }
    if (layer_pair)  // the placement decision: a pair resolved to tensor placement runs the TP path below
        return run_pair(o, prompt, gen, cut, std::max(repeat, 1U), port, rows_explicit, layer_copy, window_costs,
                        pair_vote, profile.fingerprint(), pair_model_identity);
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    strix::hy4::hipbind::Forward fwd(o);
    fwd.set_timing(timing);
    const auto& c = fwd.config();
    const auto& lr = fwd.load_report();
    std::cout << "config layers=" << c.layers << " hidden=" << c.hidden << " vocab=" << c.vocab << " context=" << o.context
              << "\nload tensors=" << lr.tensors << " GiB=" << std::fixed << std::setprecision(3)
              << static_cast<double>(lr.bytes) / 1073741824.0 << " s=" << std::setprecision(2) << lr.seconds << " GiB/s="
              << (lr.seconds > 0 ? static_cast<double>(lr.bytes) / 1073741824.0 / lr.seconds : 0.0) << "\n"
              << lr.queue_line << std::flush;
    if (gref.on) return run_gate_ref(fwd, prompt, o.verify_rows, gref, dump_path);
    const bool tp_turbo = profile.profile == strix::profile::Name::turbo;
    const bool tp_fast = profile.profile == strix::profile::Name::fast || tp_turbo;
    const bool dfly_tp_active =
        tp_rank >= 0 && spec_on && !o.dfly.empty() && hr::tp_dfly_shard_enabled() && fwd.dfly_supports_tp_shard();
    std::unique_ptr<strix::xport::tp_gather::HipPairGather> tpg;
    if (tp_rank >= 0) {  // after the load: the peer may load slower; open_pair waits up to its timeout
        if (tp_rank > 1 || o.prompt_rows == 0U || tp_rates.size() != 2U)
            throw std::invalid_argument("--tp-rank 0|1 needs --prompt-rows (each rank prefills alone) and --tp-rates A,B (GB/s)");
        auto opened = strix::dist::open_pair(tp_spec, static_cast<std::uint32_t>(tp_rank));
        if (!opened.receipt.empty()) std::cout << "tp transport: " << opened.receipt << "\n";
        const bool channel = strix::envcfg::flag("STRIX_TP_CHANNEL", true);
        const std::uint64_t flags = (spec_on ? 4U : 0U) | (channel ? 8U : 0U) |
            (strix::envcfg::flag("STRIX_HY4_TP_JOIN_BF16", true) ? 16U : 0U) |
            (hr::tp_int8_wire_enabled(tp_turbo) ? 2048U : 0U) |
            (strix::envcfg::flag("STRIX_HY4_TP_DRAFT", true) ? 32U : 0U) |
            (hr::expert_union_enabled() ? 64U : 0U) |
            (tp_force ? 128U : 0U) | (opened.direct ? 256U : 0U) | (!dump_path.empty() ? 512U : 0U) |
            (!verify_seeds.empty() ? 1024U : 0U) |
            (hr::tp_verify_split_head_enabled() ? 4096U : 0U) |
            (hr::tp_engram_shard_enabled() ? 8192U : 0U) |
            (strix::envcfg::flag("STRIX_HY4_ENGRAM_ASYNC", true) ? 16384U : 0U) |
            (strix::engram::cache_i8_bf16_enabled() ? 32768U : 0U) |
            (timing ? 65536U : 0U) |
            (strix::q6p::kernels_enabled() ? 131072U : 0U) |
            (hr::tp_allreduce85_enabled(tp_fast) ? 262144U : 0U) |
            (dfly_tp_active ? 524288U : 0U) |
            (hr::tp_ep2_enabled() ? 1048576U : 0U) |
            (strix::hy4::hipbind::prime::ring_auto_width() ? 1ULL << 21U : 0ULL);  // both ranks agree on verify split head, engram TP shard, async/i8 format, timing, Q6P kernel gate, ar85, effective dfly TP shard, EP2, and pricing probe bypass
        const auto route_agreement = md::phase_route_fingerprint(prefill_route, phase_cost_text);
        agree_hy4_pair(*opened.host, static_cast<std::uint32_t>(tp_rank), pair_vote, profile.fingerprint(), pair_model_identity, o, prompt,
                       gen, repeat, route_agreement, flags, tp_trip_us, tp_rates, teacher);
        // largest gather: half the logits row (vocab / 2 FP32); the link probe sizes fit in 1 MiB; speculative decode: a
        // verify pass's MoE join at 8 rows (8 x (8 slot rows x 1536 + shared / 2) FP32) < 2 MiB
        // route: the shared policy (pair::select_route); the device-waited channel unless STRIX_TP_CHANNEL=0 (staged)
        tpg = std::make_unique<strix::xport::tp_gather::HipPairGather>(std::move(opened), static_cast<std::uint32_t>(tp_rank),
                                                                       spec_on ? std::size_t{2} << 20 : std::size_t{1} << 20,
                                                                       static_cast<hipStream_t>(fwd.stream_handle()),
                                                                       channel);
    }
    const strix::dist::PairAbortOnUnwind abort_on_failure(tpg ? &tpg->host_transport() : nullptr, static_cast<std::uint32_t>(tp_rank));
    if (measured_tp && tpg->link().route() != strix::pair::GatherRoute::channel)
        throw std::runtime_error("the pair did not open the measured channel route");
    std::ofstream dump;
    if (!dump_path.empty()) {
        dump.open(dump_path, std::ios::binary | std::ios::trunc);
        if (!dump) throw std::runtime_error("cannot open " + dump_path);
    }
    std::vector<std::uint32_t> generated;
    std::vector<float> state;
    std::uint32_t token = prompt.front();
    const std::size_t steps = prompt.size() + gen - (gen > 0 ? 1U : 0U);
    double prompt_ms = 0, gen_ms = 0;
    std::size_t p0 = 0;
    std::vector<float> prompt_logits;
    const std::vector<float> no_logits;
    // The next-token block's teacher pass rides on the prompt (MtpSource installed before it): this rank drafts (one node,
    // TP rank 0) or replays rank 0's draft rounds on its own block (TP rank 1 with STRIX_HY4_TP_DRAFT on, the default).
    const bool draft_tp = tp_rank >= 0 && strix::envcfg::flag("STRIX_HY4_TP_DRAFT", true);
    const bool defer_prime = strix::spec::mtp_defer::decode_phase_priming();
    std::unique_ptr<hr::MtpSource<strix::hy4::hipbind::Forward>> mtp;
    if (spec_on && o.nextn && dfly_arm != "only" && (tp_rank != 1 || draft_tp)) mtp = std::make_unique<hr::MtpSource<strix::hy4::hipbind::Forward>>(fwd, defer_prime);
    // --dfly: the DFly2 source; with the selector one prompt pass feeds both drafters (ArmsFeed)
    std::unique_ptr<hr::DflySource<strix::hy4::hipbind::Forward>> dfly;
    std::unique_ptr<hr::ArmsFeed<strix::hy4::hipbind::Forward>> arms;
    if (!o.dfly.empty()) {
        dfly = std::make_unique<hr::DflySource<strix::hy4::hipbind::Forward>>(fwd, dfly_block);
        if (mtp) arms = std::make_unique<hr::ArmsFeed<strix::hy4::hipbind::Forward>>(fwd, *mtp, *dfly);
    }
    hr::PromptFeed* const prompt_feed = arms   ? static_cast<hr::PromptFeed*>(arms.get())
                                 : dfly ? static_cast<hr::PromptFeed*>(dfly.get())
                                        : static_cast<hr::PromptFeed*>(mtp.get());
    // EXACT prompt as verify rows (rows_prompt): forward_rows over prompt_vrows positions, committed; the last row's logits
    // are the prompt's; with the block the rows' hidden are staged (the block's flush reuses the verify workspace) and fed.
    const auto vrows_prompt = [&](bool feed) { return hr::prefill_verify_rows(fwd, prompt, prompt_vrows, feed); };
    // --repeat K (batched prompt): K - 1 earlier passes, each followed by reset() (bit-reproducing), so the last pass is
    // the warm figure and the first the cold one; their last-position digests must equal the final pass's.
    for (std::uint32_t r = 1; (o.prompt_rows != 0U || rows_prompt) && r < repeat; ++r) {
        const auto s0 = clock::now();
        const std::uint64_t digest = strix::cli::logits_fnv(rows_prompt ? vrows_prompt(false) : fwd.prefill(prompt));
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - s0).count();
        std::cout << "prefill run " << r << " of " << repeat << " tokens=" << prompt.size() << " ms=" << std::setprecision(1) << ms
                  << " tok_s=" << 1000.0 * static_cast<double>(prompt.size()) / ms << " logits_fnv64 " << std::hex << digest << std::dec
                  << "\n";
        fwd.reset();
    }
    if (rows_prompt) {  // EXACT prompt: same bits as the position-by-position steps; the last position printed like a step
        const auto s0 = clock::now();
        if (prompt_feed) prompt_feed->install(prompt);
        prompt_logits = vrows_prompt(prompt_feed != nullptr);
        prompt_ms = std::chrono::duration<double, std::milli>(clock::now() - s0).count();
        std::cout << "prefill tokens=" << prompt.size() << " verify_rows=" << prompt_vrows << " ms=" << std::setprecision(1) << prompt_ms
                  << " tok_s=" << std::setprecision(1) << 1000.0 * static_cast<double>(prompt.size()) / prompt_ms
                  << " logits_fnv64 " << std::hex << strix::cli::logits_fnv(prompt_logits) << std::dec << " [position-by-position bits]\n";
        p0 = prompt.size() - 1U;
    }
    // The pair prime of the batched prompt (TP pair): the route of the shared rule, both ranks decide alike (same prompt,
    // rows and word, agreed in the pair hello); a routed prime installs the drafters' prompt itself.
    namespace hpr = strix::hy4::hipbind::prime;
    hpr::PairPrime pair_prime;
    hpr::Route prime_route = hpr::Route::one;
    bool measured_phase_admitted = false;
    if (tpg && o.prompt_rows != 0U && !gref.on && dump_path.empty()) {
        pair_prime.gather = tpg.get();
        pair_prime.rank = static_cast<unsigned>(tp_rank);
        pair_prime.route = prefill_route;
        pair_prime.pack = strix::model_content_identity_hex(pair_model_identity);
        pair_prime.rows = o.prompt_rows;
        const std::uint32_t pw = fwd.window_rows(static_cast<std::uint32_t>(prompt.size()));
        if (placement_ring && prefill_route == "auto") {
            prime_route = strix::pair::ring::admits(pw, hpr::ring_width(pw, pair_prime.rows)) ? hpr::Route::ring : hpr::Route::one;
        } else {
            prime_route = hpr::route_for(fwd, prompt.size(), pair_prime);
        }
        if (phase_costs) {
            const auto count = static_cast<std::uint32_t>(prompt.size());
            const auto prefix = fwd.window_rows(count);
            if (prefix == 0U) {
                std::cout << "split_phase_refused: placement=stages reason=\"no full prefill window\"\n";
            } else {
                std::vector<std::uint64_t> cache(c.layers);
                for (std::uint32_t layer = 0; layer < c.layers; ++layer) cache[layer] = fwd.cache_bytes(layer, prefix);
                const auto teacher_bytes = spec_on ? std::uint64_t{prefix} * c.hidden * sizeof(float) : 0U;
                const auto logits_bytes = count == prefix ? std::uint64_t{c.vocab} * sizeof(float) : 0U;
                const auto handoff = md::replicated_relayout_cost(cache, teacher_bytes, logits_bytes);
                const md::PhaseShape shape{count, o.context, o.prompt_rows, gen, hpr::route_name(prime_route)};
                const auto phase = md::measured_layer_tensor(*phase_costs, shape, handoff, tp_rates, true);
                std::cout << phase.line << '\n';
                measured_phase_admitted = phase.admissible;
                if (measured_phase_admitted) prime_route = hpr::Route::stages;
            }
        }
        std::cout << "prefill route " << hpr::route_name(prime_route) << " (--prefill-route " << prefill_route
                  << (phase_costs ? "; calibrated phase selection"
                      : placement_ring && prefill_route == "auto"
                          ? "; placement ring when admitted (>= 2 windows), else one"
                          : "; auto: window ring when the shared stage_prime_wins holds, else one")
                  << ")\n";
    }
    if (o.prompt_rows != 0U) {  // batched prompt: one call; the last prompt position is printed like a step
        const auto s0 = clock::now();
        if (prime_route != hpr::Route::one) {
            prompt_logits = hpr::run(prime_route, fwd, prompt, prompt_feed, pair_prime).logits;
        } else if (!stage_map.empty() && tp_rank < 0) {
            const auto local_map = stage_map == "auto"
                ? strix::hy4::hipbind::pair_stage_plan(prompt.size(), c.layers, o.prompt_rows, stage_world).map
                : strix::pair::StageMap::parse(stage_map, c.layers, stage_world);
            prompt_logits = hpr::prime_stages_local(fwd, prompt, prompt_feed, local_map, o.prompt_rows).logits;
        } else {
            if (prompt_feed) prompt_feed->install(prompt);  // prefill() feeds every prompt row's hidden to the drafters
            prompt_logits = fwd.prefill(prompt);
        }
        prompt_ms = std::chrono::duration<double, std::milli>(clock::now() - s0).count();
        const auto& t = fwd.times();
        std::cout << "prefill tokens=" << prompt.size() << " rows=" << o.prompt_rows << " ms=" << std::setprecision(1) << prompt_ms
                  << " tok_s=" << std::setprecision(1) << 1000.0 * static_cast<double>(prompt.size()) / prompt_ms << " [windows embed "
                  << t.embed << " engram " << t.engram << " attn " << t.attention << " ffn " << t.ffn << " head " << t.head << " total "
                  << t.total << "] logits_fnv64 " << std::hex << strix::cli::logits_fnv(prompt_logits) << std::dec << '\n';
        p0 = prompt.size() - 1U;
    }
    // tp placement, decided once from measurements: both ranks first run kTpCalib decode-form steps one node (each holds
    // the whole pack, so the ids are the split form's ids), the smaller of the last two is this rank's one-node pass,
    // agreed max over the ranks; the planner prices the stage model's residual as fixed work on every rank
    // (split::with_measured_single), the trip comes from the start-up probe of the route the decode runs. One node wins ->
    // both ranks keep decoding one node (the same ids); --tp-force runs the split anyway.
    constexpr std::size_t kTpCalib = 3U;
    std::vector<double> tp_calib_ms;
    bool tp_placed = !tpg, tp_on = false;
    double tp_ms = 0.0;
    std::size_t tp_steps = 0;
    if (measured_phase_admitted && !spec_on) {
        fwd.enable_tp(static_cast<std::uint32_t>(tp_rank), {&tpg->link(), &strix::xport::tp_gather::HipPairGather::Link::fn,
                                                            &strix::xport::tp_gather::HipPairGather::Link::hint}, tp_turbo, tp_fast);
        tp_placed = tp_on = true;
        std::cout << fwd.tp_receipt() << "\n" << std::flush;
    }
    const auto tp_place = [&] {
        namespace psp = strix::pair::split;
        const bool want_ar85 = hr::tp_allreduce85_enabled(tp_fast);
        const bool want_i8 = hr::tp_int8_wire_enabled(tp_turbo);
        auto stages = want_ar85
            ? strix::hy4::tp::decode_stages_allreduce_85(c, [&](const std::string& n) { return fwd.tensor_bytes(n); }, hr::tp_ep2_enabled(), want_i8)
            : strix::hy4::tp::decode_stages(c, [&](const std::string& n) { return fwd.tensor_bytes(n); });
        std::vector<double> bpms;
        for (const double g : tp_rates) bpms.push_back(g * 1e6);  // GB/s -> bytes/ms
        const auto n = tp_calib_ms.size();
        const double one_ms = tpg->agree_max(std::min(tp_calib_ms[n - 1U], tp_calib_ms[n - 2U]));
        const auto cal = psp::with_measured_single(stages, psp::Pass{}, *std::min_element(bpms.begin(), bpms.end()), one_ms);
        // trip cost measured now over the gather form the decode runs, agreed by both ranks (identical bits)
        const auto lc = tpg->measure_link();
        const auto trip = strix::pair::tp::trip_cost(lc, tp_trip_us);
        const auto plan = psp::plan(stages, psp::Pass{}, psp::Costs{bpms, trip, 0.0, want_ar85});
        const bool wins = plan.tensor.admissible && plan.tensor.ms < plan.single.ms;
        std::cout << "tp calibration: one node pass " << std::setprecision(1) << one_ms << " ms measured (" << kTpCalib
                  << " one-node steps, agreed max), stage model " << cal.model_ms << " ms, fixed residual " << cal.fixed_ms << " ms\n"
                  << "tp link cost: " << lc.describe() << "; trip " << trip.latency_ms * 1000.0 << " us"
                  << (tp_trip_us > 0.0 ? " (--tp-trip-us)" : " (measured)") << ", " << strix::pair::gather_route_name(tpg->link().route())
                  << "\ntp placement: one rank " << plan.single.ms << " ms/pass, 2 ranks " << plan.tensor.ms << " ms/pass (compute "
                  << plan.tensor.compute_ms << " + " << plan.tensor.trips << " trips " << plan.tensor.link_ms << ") -> "
                  << (wins ? "decode on all ranks" : tp_force ? "group loses, forced" : "decode stays on one node (both ranks)") << "\n";
        if (!wins && !tp_force) return;
        fwd.enable_tp(static_cast<std::uint32_t>(tp_rank), {&tpg->link(), &strix::xport::tp_gather::HipPairGather::Link::fn,
                                                            &strix::xport::tp_gather::HipPairGather::Link::hint}, tp_turbo, tp_fast);
        if (want_ar85 == fwd.tp_allreduce85_active() && plan.tensor.trips != fwd.tp_gathers_per_step())
            throw std::logic_error("tp: planner trips differ from the step's gathers");
        tpg->link().reset_counters();
        tp_on = true;
        std::cout << fwd.tp_receipt() << "\n" << std::flush;
    };
    if (!verify_seeds.empty() && !spec_on) throw std::invalid_argument("--verify-ms requires speculative decode");
    if (spec_on) {  // exact speculative decode (strix-hy4-rows --mtp, the record route): the ids of plain greedy decode
        const auto anchor = samples ? row_rule.row_token(prompt_logits, prompt.size()) :
            static_cast<std::uint32_t>(std::max_element(prompt_logits.begin(), prompt_logits.end()) - prompt_logits.begin());
        const auto prime_start = clock::now();
        if (prompt_feed) prompt_feed->finish_prompt(anchor);
        double prime_ms = 0.0;
        if (mtp && defer_prime) {
            mtp->chain().settle_prompt();
            fwd.sync();
            prime_ms = std::chrono::duration<double, std::milli>(clock::now() - prime_start).count();
            std::cout << "mtp prompt settle_ms=" << prime_ms << '\n';
        }
        strix::spec::pair_round::Exchange pair_ex;
        double trip_ms = 0.0;
        if (tpg) {  // tensor-parallel pair: every verify pass (and draft round with the block on both ranks) on both ranks
            const auto rank = static_cast<std::uint32_t>(tp_rank);
            // trip cost measured over the gather form the passes run, agreed by both ranks (prices the seeds below)
            const auto lc = tpg->measure_link();
            trip_ms = strix::pair::tp::trip_cost(lc, tp_trip_us).latency_ms;
            fwd.enable_tp(rank, {&tpg->link(), &strix::xport::tp_gather::HipPairGather::Link::fn,
                                 &strix::xport::tp_gather::HipPairGather::Link::hint}, tp_turbo, tp_fast);
            std::cout << fwd.tp_receipt() << "\ntp link cost: " << lc.describe() << "\n";
            // the round message is host control on the pair link, after the last pass (no device copy, shared form)
            auto* gather = tpg.get();
            pair_ex = [gather](const std::uint8_t* mine, std::uint8_t* peer) {
                gather->exchange_control(mine, peer, strix::spec::pair_round::kMessageBytes, 0U);
            };
        }
        const auto step_ms = strix::spec::probe_verify_step(fwd, anchor, verify_seeds);
        const bool dfly_tp = dfly_tp_active && dfly != nullptr;
        if (tp_rank == 1) {  // rank 1: rank 0's rounds until its end message (position checked)
            const auto s0 = clock::now();
            const auto fr = mtp ? hr::spec_follow(fwd, pair_ex, *mtp, dfly_tp) : hr::spec_follow(fwd, pair_ex, dfly_tp);
            gen_ms = prime_ms + std::chrono::duration<double, std::milli>(clock::now() - s0).count();
            tpg->finish();
            std::cout << "spec follow rounds " << fr.rounds << " passes " << fr.passes << " rows " << fr.rows << " committed " << fr.committed
                      << " drafts " << fr.drafts
                      << ((mtp || dfly_tp) ? " (drafter on both ranks, draft ids cross-checked)" : "") << "\nids (rank 0 emits)\n"
                      << std::setprecision(1) << "time prompt_ms=" << prompt_ms << " gen_ms=" << gen_ms
                      << " total_ms=" << std::chrono::duration<double, std::milli>(clock::now() - t0).count() << "\n";
            return 0;
        }
        hr::SpecOptions so;
        so.row_rule = row_rule;
        so.max_rows = o.verify_rows;
        // Arbiter seeds: the shared routed-MoE pass model over this topology's plain step (one node = moe_verify_seed_ms;
        // TP: every rank reads half of every weight, plus the pass's gathers at the measured trip)
        hr::seed_spec_options(so, step_ms.value_or(0.0), tpg ? 2U : 1U, trip_ms, tpg ? fwd.tp_gathers_per_step() : 0U,
                              verify_seeds, fwd.has_int4_experts(), /*online_fit=*/true);
        if (dfly && dfly->chain().policy().logit_correction) dfly->chain().enable_logit_offset();
        so.draft_tp = draft_tp;
        so.dfly_tp = dfly_tp;
        if (!verify_seeds.empty()) std::cout << "spec verify seeds explicit\n";
        const auto dso = hr::block_options(so);
        const auto* pex = tpg ? &pair_ex : nullptr;
        const auto res = arms   ? hr::spec_decode(fwd, prompt, anchor, gen, so, dso, *mtp, *dfly, pex)
                         : dfly ? hr::spec_decode(fwd, prompt, anchor, gen, dso, *dfly, pex)
                         : mtp  ? hr::spec_decode(fwd, prompt, anchor, gen, so, *mtp, pex)
                                : hr::spec_decode(fwd, prompt, anchor, gen, so, pex);
        if (tpg) tpg->finish();
        generated = res.ids;
        gen_ms = res.wall_ms + prime_ms;
        const auto passes = std::max<std::size_t>(res.steps.size(), 1U);
        std::cout << "spec passes " << res.steps.size() << " E " << std::setprecision(3)
                  << static_cast<double>(gen - 1U) / static_cast<double>(passes) << " proposed " << res.proposed << " accepted "
                  << res.accepted << " rows";
        for (std::size_t r = 1; r < res.rows_hist.size(); ++r) std::cout << " R" << r << ':' << res.rows_hist[r];
        if (step_ms) std::cout << std::setprecision(2) << "; plain step " << *step_ms << " ms";
        else std::cout << "; plain step skipped (--verify-ms)";
        std::cout << "; block calls " << res.chain_calls << " drafts "
                  << res.chain_drafts << "; wall verify " << std::setprecision(1) << res.verify_ms << " draft " << res.chain_ms + res.dfly_ms
                  << " other " << res.wall_ms - res.verify_ms - res.chain_ms - res.dfly_ms << " ms" << (tpg ? (draft_tp ? " (tp, block tp)" : " (tp, block rank 0)") : "")
                  << "\nids";
        for (const auto id : generated) std::cout << ' ' << id;
        if (res.selector)
            std::cout << "\nspec selector mtp passes " << res.arms[0].passes << " tokens " << res.arms[0].tokens << " | dfly passes "
                      << res.arms[1].passes << " tokens " << res.arms[1].tokens << " probes " << res.arms[1].probes << " wins " << res.arms[1].wins
                      << " blocks " << res.dfly_calls << " | switches " << res.switches << " fallbacks " << res.fallbacks << " probe ledger "
                      << std::setprecision(1) << res.probe_ledger_ms << " ms | start " << (res.block_first ? "dfly" : "mtp")
                      << " mtp probes " << res.arms[0].probes << " wins " << res.arms[0].wins;
        else if (dfly)
            std::cout << "\nspec drafter dfly blocks " << res.chain_calls << " | lookup passes " << res.arms[1].passes;
        std::cout << "\n" << std::setprecision(1) << "time prompt_ms=" << prompt_ms << " gen_ms=" << gen_ms
                  << " total_ms=" << std::chrono::duration<double, std::milli>(clock::now() - t0).count() << " decode_tok_s="
                  << std::setprecision(2) << (gen_ms > 0 ? 1000.0 * (gen - 1U) / gen_ms : 0.0) << "\n";
        if (tpg) std::cout << fwd.tp_receipt() << "\n";
        return 0;
    }
    for (std::size_t p = p0; p < steps; ++p) {
        if (p < prompt.size()) token = prompt[p];
        if (!tp_placed && tp_calib_ms.size() >= kTpCalib) {
            tp_place();
            tp_placed = true;
        }
        const auto s0 = clock::now();
        const bool batched = (o.prompt_rows != 0U || rows_prompt) && p + 1U == prompt.size();
        const bool device = top == 0U && !batched && !samples;
        const std::uint32_t device_next = device ? fwd.step_greedy(token) : 0U;
        const auto& logits = device ? no_logits : batched ? prompt_logits : fwd.step(token, state);
        const double step_ms = batched ? 0.0 : std::chrono::duration<double, std::milli>(clock::now() - s0).count();
        if (dump && !logits.empty())
            dump.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        (p < prompt.size() ? prompt_ms : gen_ms) += step_ms;
        if (!tp_placed && !batched) tp_calib_ms.push_back(step_ms);
        if (tp_on && !batched) {
            tp_ms += step_ms;
            ++tp_steps;
        }
        std::vector<std::uint32_t> order(logits.size());
        std::iota(order.begin(), order.end(), 0U);
        const auto k = std::min<std::size_t>(std::max<std::size_t>(top, 1U), order.size());
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                          [&logits](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
        const auto next = samples && p + 1U >= prompt.size() ? row_rule.row_token(logits,p + 1U) :
            device ? device_next : order.front();
        std::cout << "pos " << p << " in " << token
                  << (samples && p + 1U >= prompt.size() ? " sample " : " argmax ") << next;
        if (!device) {
            std::cout << " top";
            for (std::size_t j = 0; j < k; ++j) std::cout << ' ' << order[j] << ':' << std::setprecision(4) << logits[order[j]];
            std::cout << " fnv " << std::hex << strix::cli::logits_fnv(logits) << std::dec;
        }
        std::cout << " ms " << std::setprecision(1) << step_ms;
        if (timing) {
            const auto& t = fwd.times();
            std::cout << " [embed " << t.embed << " engram " << t.engram << " attn " << t.attention << " ffn " << t.ffn << " head "
                      << t.head << "]";
        }
        std::cout << "\n" << std::flush;
        if (p + 1U >= prompt.size() && generated.size() < gen) {
            generated.push_back(next);
            const auto g = generated.size() - 1U;
            token = g < teacher.size() ? teacher[g] : next;
        }
    }
    if (tpg) tpg->finish();  // the channel's last gathers are checked before any result is printed
    std::cout << "ids";
    for (const auto id : generated) std::cout << ' ' << id;
    const auto gen_steps = gen > 1U ? gen - 1U : 0U;
    std::cout << "\n" << std::setprecision(1) << "time prompt_ms=" << prompt_ms << " gen_ms=" << gen_ms
              << " total_ms=" << std::chrono::duration<double, std::milli>(clock::now() - t0).count() << " decode_tok_s="
              << std::setprecision(2) << (gen_ms > 0 ? 1000.0 * gen_steps / gen_ms : 0.0) << "\n";
    if (tpg)
        std::cout << fwd.tp_receipt() << "\ntp link: " << tpg->link().calls() << " gathers, host time in the exchange "
                  << std::setprecision(1) << tpg->link().link_ms() << " ms (" << std::setprecision(3)
                  << (tp_steps > 0 ? tpg->link().link_ms() / static_cast<double>(tp_steps) : 0.0) << " ms/step); split steps "
                  << tp_steps << " decode_tok_s=" << std::setprecision(2)
                  << (tp_ms > 0 ? 1000.0 * static_cast<double>(tp_steps) / tp_ms : 0.0) << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        // No --profile: the model preset (FAST), spelled once here so the KV tier word and the profile resolver agree.
        std::vector<std::string> words(argv, argv + argc);
        strix::hy4::apply_model_preset(words);
        std::vector<char*> word_pointers;
        word_pointers.reserve(words.size() + 1U);
        for (auto& word : words) word_pointers.push_back(word.data());
        word_pointers.push_back(nullptr);
        int word_count = static_cast<int>(words.size());
        // --kv through the shared KV form registry (bf16 latent native; other forms refused with their table state).
        (void)strix::session::kv_forms::bind_main(word_count, word_pointers.data(), strix::session::kv_forms::Engine::hy4,
                                                  strix::session::kv_forms::Backend::hip);
        return run(word_count, word_pointers.data());
    } catch (const std::exception& error) {
        std::cerr << "strix-hy4-rank: " << error.what() << "\n";
        return 1;
    }
}
