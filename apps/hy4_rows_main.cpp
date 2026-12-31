// strix-hy4-rows: Hy4-flash verify rows on one node (hy4_rows).
//   bench (default): plain steps at G = 8 positions (logits digests), rewind, then forward_rows(R) for R = 1, 2, 4, 8 over
//     the same tokens: every row's logits digest and greedy id must equal the plain step's (ROWS_BITWISE n/15); then the
//     median wall of verify(R) and of one plain step at that position.
//   --spec N: plain greedy N ids (timed), reset, the same prompt again, speculative decode N ids through the shared
//     strix::spec layer (copy proposer + Arbiter, rows <= --max-rows): SPEC ids_equal, tok/s both, accepted per pass.
//   --mtp (with --prompt-rows): the pack's next-token block is loaded and drafts as the shared MtpChain (chain + hybrid
//     arms of the Arbiter, the copy source kept unless --mtp-copy 0); --chain-ms STEP,FLUSH seeds its walls, --survival
//     c1,c2,... its stated confidence (default: the host oracle's prose conditionals). MTP line: block calls / rows / wall.
//   --mtp-head full|q8|q4: the drafts' head (default q4; full = the BF16 head; q8 / q4 = the shared MTP draft head over a Q8_0 /
//     Q4_0 copy of output.weight). The taps run prints MTPHEAD: the three forms on the same block rows (agreement, ms).
//   --mtp-taps DIR (with --mtp, first content): prompt + --taps-gen N greedy ids through verify rows of 1 (bitwise the
//     step), the target hidden (output_norm) of every fed position written as a taps run of strix-hy4-dfly mtp; then the
//     oracle's acceptance protocol on the device block (teacher at every position, chains of --depth D at every greedy
//     anchor): MTPACC P(run >= k) / E(d), and nextn_top.txt / nextn_logits.f32 for strix-hy4-dfly mtp's device check.
//   --dfly SHARD (with --mtp): the publisher's DFly2 block drafter (model.dfly_layers.*) on the device (Forward::dfly_block)
//     as the chain arm of the shared BlockDrafter (ParallelBlockDrafter over the Hy4 BlockForward); per content the MTP arm
//     and the DFly2 arm alternate --dfly-reps times (SPEC / DFLY lines labelled content:mtp / content:dfly). --dfly-format
//     q8|bf16 (pack Linears), --dfly-block N (rows incl. the anchor, <= 8; default the preset), --dfly-ms S,F (Arbiter seeds).
//     --arms LIST (with --dfly; default mtp,dfly): the arms of each rep in order; sel (opt-in) = both drafters under the
//     shared per-regime selector (spec::ArmSelector; SEL line: passes / tokens / wall per arm, probes, switches).
// strix-hy4-rows PART.gguf... --ids-file F [--context N] [--prompt-rows N] [--reps K] [--spec N] [--max-rows R]
//   [--verify-ms a,b,...] [--gbps G] [--mtp [--mtp-head full|q8|q4] [--mtp-copy 0|1] [--chain-ms S,F] [--survival c,...] [--mtp-taps DIR
//   [--taps-gen N] [--depth D]]]; --content LABEL=PATH (repeatable) instead of --ids-file: one spec run per content
//   --head-q8 0|1: the FAST decode head copy (weights.head.q8_0@1) in the steps and the verify rows (ROWS_BITWISE checks both)
//   [--tp-rank 0|1 [--tp-transport usb4auto|tcp-listen:PORT|tcp-connect:HOST:PORT]]: the same run on a tensor-parallel
//     pair (each rank loads the whole pack): bench rows / plain steps on both ranks with their shares; --spec: rank 0
//     drafts and decides, rank 1 replays its verify passes (FOLLOW line), ids compared with plain greedy on rank 0.
//     [--prefill-route auto|stages|one|ring]: how the pair primes a prompt. stages: the layer-stage pipeline of the shared
//     StageMap (default_stage_map) over the pair link on each rank's whole-model forward, the caches re-laid out for the
//     TP decode (strix/pair/relayout.hpp), the drafter's teacher rows replayed, the tail as TP steps (one process, KV in
//     place; bits = the one-node prime). one: every rank primes the whole prompt one-node (the previous form). auto
//     (default): ring when relayout::stage_prime_wins (>= 2 full windows of >= 256 rows), else one. STAGES line: the split of the prime.
//     ring: the context-parallel window ring (strix/pair/window_ring.hpp: window k on rank k % 2, every layer, the peer's
//     cache rows of window k-1 before each layer; both ranks end with every row, no relayout; bits = the one-node prime;
//     needs two windows). RING line: run / wait / load / save split and the bytes moved.
#include "strix/cli/binary_io.hpp"
#include "strix/cli/token_input.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_prime.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/spec/block_parallel.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/relayout.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/pair/tp_inputs.hpp"
#include "strix/pair/window_ring.hpp"
#include "xport/hip_pipe_staging.hpp"
#include "xport/tp_gather_hip.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace hb = strix::hy4::hipbind;

std::vector<double> read_list(const std::string& text) {
    std::vector<double> v;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) v.push_back(std::stod(item));
    return v;
}
std::uint32_t argmax(const float* v, std::size_t n) {  // first max, lowest token on ties (the device greedy rule)
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return static_cast<std::uint32_t>(best);
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2U];
}
namespace hp = strix::hy4::hipbind::prime;  // the pair prime adapter

// The prompt into a fresh forward: position by position (class BASE) or the batched prompt windows (--prompt-rows).
// Returns the anchor = greedy id after the last prompt token. sp (TP pair): --prefill-route (prime_stages).
std::uint32_t prime(hb::Forward& f, const std::vector<std::uint32_t>& prompt, bool batched,
                    hb::rows::PromptFeed* mtp = nullptr, const hp::PairPrime* sp = nullptr) {
    if (batched && sp) {  // the shared route rule of the pair prime (hy4_hip_prime.hpp route_for)
        if (const auto r = hp::route_for(f, prompt.size(), *sp); r != hp::Route::one) {
            const auto p = hp::run(r, f, prompt, mtp, *sp);
            if (mtp) mtp->finish_prompt(p.anchor);
            return p.anchor;
        }
    }
    f.reset();
    if (batched) {
        if (mtp) mtp->install(prompt);  // the prompt rows' hidden feed the next-token block's teacher pass
        const auto& logits = f.prefill(prompt);
        const auto anchor = argmax(logits.data(), logits.size());
        if (mtp) mtp->finish_prompt(anchor);
        return anchor;
    }
    if (mtp) throw std::invalid_argument("--mtp needs --prompt-rows (the prompt rows' hidden come from prefill)");
    std::uint32_t next = 0;
    for (const auto t : prompt) next = f.step_greedy(t);
    return next;
}

// --mtp-taps: a taps run of the device target (prompt + gen greedy ids) and the host oracle's acceptance protocol on the
// device next-token block (apps/hy4_dfly_main.cpp mtp: teacher step at every fed position p = token ids[p + 1] with the
// target hidden at p; at every greedy anchor a chain of up to `depth` drafts fed with its own argmax and its own
// shared_head_norm output, compared with the target's greedy ids; rejected positions are rewritten by the next teacher).
const char* head_name(hb::NextnHead head) { return head == hb::NextnHead::q8 ? "q8" : head == hb::NextnHead::q4 ? "q4" : "full"; }

int mtp_taps(hb::Forward& f, const std::vector<std::uint32_t>& prompt, const std::string& dir, std::uint32_t gen, std::uint32_t depth,
             hb::NextnHead head) {
    const std::size_t h = f.config().hidden;
    const auto P0 = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t P = P0 + gen;  // fed positions
    float* hid = f.alloc_f32(std::size_t{P} * h);
    float* carry = f.alloc_f32(h);
    f.reset();
    f.set_prompt_hidden([&](const float* rows, std::uint32_t p0, std::uint32_t n) { f.copy_f32_async(hid + std::size_t{p0} * h, rows, std::size_t{n} * h); });
    const auto& logits = f.prefill(prompt);
    f.set_prompt_hidden({});
    std::vector<std::uint32_t> ids(prompt);
    ids.push_back(argmax(logits.data(), logits.size()));
    for (std::uint32_t g = 0; g < gen; ++g) {  // verify rows of 1 = the step, bitwise; its hidden rows stay readable
        const std::uint32_t tok = ids.back();
        f.forward_rows(std::span<const std::uint32_t>(&tok, 1), false);
        ids.push_back(f.rows_greedy()[0]);
        f.copy_f32_async(hid + std::size_t{P0 + g} * h, f.rows_hidden(), h);
        f.commit_rows(1);
    }
    std::vector<float> host(std::size_t{P} * h);
    f.read_f32(hid, host.size(), host.data());
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(std::filesystem::path(dir) / "manifest.txt");
        m << "positions " << P << "\nprompt " << P0 << "\nhidden " << h << "\nvocab " << f.config().vocab << "\nsource device\n";
        std::ofstream t(std::filesystem::path(dir) / "ids.txt");
        for (const auto id : ids) t << id << '\n';
        std::ofstream b(std::filesystem::path(dir) / "hidden_post.f32", std::ios::binary);
        b.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(host.size() * sizeof(float)));
    }
    {  // the drafter's taps (apps/hy4_dfly_main.cpp accept): the latent rows [kv_lora | qk_rope] of its shared KV layers
       // (config.json dfly_target_kv_layers), the cached BF16 rows widened to FP32; the first cache piece = the latent rows.
        const std::size_t width = std::size_t{f.config().kv_lora} + f.config().qk_rope;
        std::ofstream lat(std::filesystem::path(dir) / "latents.f32", std::ios::binary);
        for (const std::uint32_t layer : {25U, 29U, 33U, 37U, 41U}) {
            std::vector<std::byte> raw(static_cast<std::size_t>(f.cache_bytes(layer, P)));
            if (raw.size() < std::size_t{P} * width * sizeof(std::uint16_t)) throw std::runtime_error("mtp taps: latent rows of layer " + std::to_string(layer));
            f.export_cache(layer, P, raw);
            std::vector<float> rows(std::size_t{P} * width);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, raw.data() + i * sizeof(bits), sizeof(bits));
                const std::uint32_t wide = std::uint32_t{bits} << 16U;
                std::memcpy(&rows[i], &wide, sizeof(wide));
            }
            lat.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
        }
        std::ofstream m(std::filesystem::path(dir) / "manifest.txt", std::ios::app);
        m << "latent " << width << std::endl;
    }
    {  // rows form vs the per-row loop of the next-token block (Forward::nextn_rows) over the first fed positions: the
       // teacher's calls, bitwise (hidden_pre, hidden_post, the last row's greedy id); walls of the second run of each form.
       // The teacher loop below rewrites every block cache row from position 0.
        const std::uint32_t n = std::min<std::uint32_t>(hb::Forward::kNextnRows, P - 1U);
        std::vector<float> pre[2], post[2];
        std::uint32_t top[2]{};
        double wall[2]{};
        for (int form = 0; form < 2; ++form) {
            f.set_nextn_row_loop(form == 0);
            for (int rep = 0; rep < 2; ++rep) {
                const double t0 = now_ms();
                const auto o = f.nextn_rows(ids.data() + 1, hid, n, 0U, true);
                f.read_ids(o.top + (n - 1U), 1U, &top[form]);
                wall[form] = now_ms() - t0;
                pre[form].resize(std::size_t{n} * h);
                post[form].resize(std::size_t{n} * h);
                f.read_f32(o.hidden_pre, pre[form].size(), pre[form].data());
                f.read_f32(o.hidden_post, post[form].size(), post[form].data());
            }
        }
        f.set_nextn_row_loop(false);
        const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        std::printf("MTPROWS rows %u pre_equal %d post_equal %d top %u %u | row loop %.2f ms rows form %.2f ms (%.3f vs %.3f ms/row)\n", n,
                    same(pre[0], pre[1]) ? 1 : 0, same(post[0], post[1]) ? 1 : 0, top[0], top[1], wall[0], wall[1], wall[0] / n, wall[1] / n);
    }
    if (P >= 3U) {  // KV-only rows (outputs = 1, the flush's form) vs the per-row loop computing every row: the last row's
                    // pre / post / greedy id, then one chained step at position n over the n cache rows (its pre / post / id);
                    // walls of the second run of each form (the n-row call alone)
        const std::uint32_t n = std::min<std::uint32_t>(hb::Forward::kNextnRows, P - 2U);
        std::vector<float> pre[2], post[2], spre[2], spost[2];
        std::uint32_t top[2]{}, stop[2]{};
        double wall[2]{};
        for (int form = 0; form < 2; ++form) {
            f.set_nextn_row_loop(form == 0);
            for (int rep = 0; rep < 2; ++rep) {
                const double t0 = now_ms();
                const auto o = f.nextn_rows(ids.data() + 1, hid, n, 0U, true, 1U);
                f.read_ids(o.top + (n - 1U), 1U, &top[form]);
                wall[form] = now_ms() - t0;
                pre[form].resize(h);
                post[form].resize(h);
                f.read_f32(o.hidden_pre + std::size_t{n - 1U} * h, h, pre[form].data());
                f.read_f32(o.hidden_post + std::size_t{n - 1U} * h, h, post[form].data());
                f.copy_f32_async(carry, o.hidden_post + std::size_t{n - 1U} * h, h);
                const auto so = f.nextn_rows(&ids[n + 1U], carry, 1U, n, true);
                f.read_ids(so.top, 1U, &stop[form]);
                spre[form].resize(h);
                spost[form].resize(h);
                f.read_f32(so.hidden_pre, h, spre[form].data());
                f.read_f32(so.hidden_post, h, spost[form].data());
            }
        }
        f.set_nextn_row_loop(false);
        const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        std::printf("MTPKV rows %u last pre_equal %d post_equal %d top %u %u | step pre_equal %d post_equal %d top %u %u | "
                    "row loop %.2f ms kv-only %.2f ms\n",
                    n, same(pre[0], pre[1]) ? 1 : 0, same(post[0], post[1]) ? 1 : 0, top[0], top[1], same(spre[0], spre[1]) ? 1 : 0,
                    same(spost[0], spost[1]) ? 1 : 0, stop[0], stop[1], wall[0], wall[1]);
    }
    if (P >= 3U) {  // the drafts' head forms on the same block rows (one-row teacher calls at positions 0 .. m-1, input token ids[r + 1],
       // hidden row r; top predicts ids[r + 2]): top agreement with the full BF16 head, correct tops, and ms per call (the
       // second pass of each form; the first builds the q8 / q4 copy). Every form rewrites the same cache rows in order.
        const std::uint32_t m = P - 2U;
        constexpr hb::NextnHead forms[3]{hb::NextnHead::full, hb::NextnHead::q8, hb::NextnHead::q4};
        std::vector<std::uint32_t> tops[3];
        double ms[3]{};
        for (int k = 0; k < 3; ++k) {
            f.set_nextn_head(forms[k]);
            tops[k].assign(m, 0U);
            for (int rep = 0; rep < 2; ++rep) {
                const double t0 = now_ms();
                for (std::uint32_t r = 0; r < m; ++r) {
                    const auto o = f.nextn_rows(&ids[r + 1U], hid + std::size_t{r} * h, 1U, r, true);
                    f.read_ids(o.top, 1U, &tops[k][r]);
                }
                ms[k] = (now_ms() - t0) / m;
            }
        }
        f.set_nextn_head(head);
        std::uint32_t agree[3]{}, correct[3]{};
        for (int k = 0; k < 3; ++k)
            for (std::uint32_t r = 0; r < m; ++r) {
                agree[k] += tops[k][r] == tops[0][r] ? 1U : 0U;
                correct[k] += tops[k][r] == ids[r + 2U] ? 1U : 0U;
            }
        std::printf("MTPHEAD rows %u agree q8 %u q4 %u | correct full %u q8 %u q4 %u | ms/call full %.3f q8 %.3f q4 %.3f (head saves q8 %.3f q4 %.3f)\n",
                    m, agree[1], agree[2], correct[0], correct[1], correct[2], ms[0], ms[1], ms[2], ms[0] - ms[1], ms[0] - ms[2]);
    }
    constexpr std::uint32_t kLogitRows = 8;
    const std::uint32_t logits_from = P > kLogitRows ? P - kLogitRows : 0U;
    std::vector<std::uint32_t> teacher(P, 0U);
    std::vector<float> lrows;
    std::vector<std::uint64_t> eligible(depth + 1U, 0U), reached(depth + 1U, 0U);
    double ms = 0.0;
    std::uint64_t calls = 0;
    const auto run = [&](std::uint32_t token, const float* hidden, std::uint32_t pos) {
        const double t0 = now_ms();
        const auto o = f.nextn_rows(&token, hidden, 1U, pos, true);
        std::uint32_t top = 0;
        f.read_ids(o.top, 1U, &top);
        f.copy_f32_async(carry, o.hidden_post, h);
        ms += now_ms() - t0;
        ++calls;
        return top;
    };
    for (std::uint32_t p = 0; p < P && p + 1U < ids.size(); ++p) {
        std::uint32_t cur = run(ids[p + 1U], hid + std::size_t{p} * h, p);  // teacher: the block's K/V at p
        teacher[p] = cur;
        if (p >= logits_from) {
            const auto& lg = f.nextn_logits();
            lrows.insert(lrows.end(), lg.begin(), lg.end());
        }
        if (p + 1U < P0 || p + 2U >= ids.size()) continue;  // anchors: the greedy region
        for (std::uint32_t k = 1; k <= depth && p + 1U + k < ids.size(); ++k) {
            ++eligible[k];
            if (cur != ids[p + 1U + k]) {
                for (std::uint32_t r = k + 1U; r <= depth && p + 1U + r < ids.size(); ++r) ++eligible[r];
                break;
            }
            ++reached[k];
            if (k == depth || p + 2U + k >= ids.size()) break;
            cur = run(cur, carry, p + k);  // chained draft: own argmax, own shared_head_norm output
        }
    }
    {
        std::ofstream t(std::filesystem::path(dir) / "nextn_top.txt");
        for (const auto id : teacher) t << id << '\n';
        std::ofstream b(std::filesystem::path(dir) / "nextn_logits.f32", std::ios::binary);
        b.write(reinterpret_cast<const char*>(lrows.data()), static_cast<std::streamsize>(lrows.size() * sizeof(float)));
        std::ofstream m(std::filesystem::path(dir) / "manifest.txt", std::ios::app);
        m << "logits_from " << logits_from << "\nlogits_rows " << (P - logits_from) << '\n';
    }
    f.free_f32(carry);
    f.free_f32(hid);
    std::printf("MTPACC device prompt %u gen %u P(run>=k)", P0, gen);
    double e = 1.0;
    std::string es;
    for (std::uint32_t k = 1; k <= depth; ++k) {
        const double pk = eligible[k] ? static_cast<double>(reached[k]) / static_cast<double>(eligible[k]) : 0.0;
        e += pk;
        std::printf(" %.3f", pk);
        es += " " + std::to_string(e).substr(0, 5);
    }
    std::printf(" | E(d=1..%u)%s | %llu block calls %.2f ms/call\n", depth, es.c_str(), static_cast<unsigned long long>(calls),
                calls ? ms / static_cast<double>(calls) : 0.0);
    std::fflush(stdout);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        hb::ForwardOptions o;
        o.context = 2048;
        o.verify_rows = hb::rows::kMaxVerifyRows;
        std::vector<std::pair<std::string, std::vector<std::uint32_t>>> contents;  // (label, prompt ids)
        std::uint32_t reps = 10, spec_n = 0, max_rows = hb::rows::kMaxVerifyRows;
        bool union_ab = false;  // bench: rows check + strict ABAB verify timing, expert union off / on (one load)
        std::vector<double> verify_ms;
        double gbps = hb::rows::kVerifySeedGbps;
        bool gbps_explicit = false;
        bool mtp = false, mtp_copy = true;
        std::vector<double> chain_ms, survival, dfly_ms;
        std::uint32_t dfly_block = 0, dfly_reps = 1;
        std::string arms_text = "mtp,dfly";  // sel only when named (the selector is opt-in)
        bool arms_explicit = false;
        std::string taps_dir;
        std::uint32_t taps_gen = 128, depth = 6;
        // tensor-parallel pair (Forward::enable_tp on both ranks, each holding the whole pack): rank 0 drafts and decides,
        // both ranks run every verify pass with their shares (strix/spec/pair_round.hpp); bench mode runs on both ranks
        int tp_rank = -1;
        double tp_trip_ms = 0.0;
        std::string tp_spec = "usb4auto";
        std::string prefill_route = "auto";
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const bool more = i + 1 < argc;
            if (a == "--ids-file" && more) contents.emplace_back("prompt", strix::cli::read_digit_run_ids(argv[++i]));
            else if (a == "--content" && more) {  // LABEL=PATH
                const std::string v = argv[++i];
                const auto eq = v.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--content LABEL=PATH");
                contents.emplace_back(v.substr(0, eq), strix::cli::read_digit_run_ids(v.substr(eq + 1U)));
            }
            else if (a == "--context" && more) o.context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--layers" && more) o.depth = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--prompt-rows" && more) o.prompt_rows = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--reps" && more) reps = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--spec" && more) spec_n = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--max-rows" && more) max_rows = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--verify-ms" && more) verify_ms = read_list(argv[++i]);
            else if (a == "--gbps" && more) { gbps = std::stod(argv[++i]); gbps_explicit = true; }
            else if (a == "--union-ab") union_ab = true;
            else if (a == "--mtp") mtp = true;
            else if (a == "--dfly" && more) o.dfly = argv[++i];
            else if (a == "--dfly-format" && more) o.dfly_format = argv[++i];
            else if (a == "--dfly-block" && more) dfly_block = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--dfly-reps" && more) dfly_reps = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--dfly-ms" && more) dfly_ms = read_list(argv[++i]);
            else if (a == "--arms" && more) { arms_text = argv[++i]; arms_explicit = true; }
            else if (a == "--head-q8" && more) o.head_q8 = std::stoul(argv[++i]) != 0UL;
            else if (a == "--decode-q6" && more) {
                const std::string v = argv[++i];
                o.decode_q6 = (v == "turbo" || v == "1") ? std::string(strix::hy4::profile::kTurboDecodeQ6Set)
                            : (v == "off" || v == "0")   ? std::string{}
                                                         : v;
            }
            else if (a == "--tp-rank" && more) tp_rank = static_cast<int>(std::stoul(argv[++i]));
            else if (a == "--tp-transport" && more) tp_spec = argv[++i];
            else if (a == "--prefill-route" && more) {
                prefill_route = argv[++i];
                if (!hp::valid_route(prefill_route))
                    throw std::invalid_argument("--prefill-route auto|stages|one|ring");
            }
            else if (a == "--mtp-head" && more) {
                const std::string v = argv[++i];
                if (v == "full") o.nextn_head = hb::NextnHead::full;
                else if (v == "q8") o.nextn_head = hb::NextnHead::q8;
                else if (v == "q4") o.nextn_head = hb::NextnHead::q4;
                else throw std::invalid_argument("--mtp-head full|q8|q4");
            }
            else if (a == "--mtp-copy" && more) mtp_copy = std::stoul(argv[++i]) != 0UL;
            else if (a == "--chain-ms" && more) chain_ms = read_list(argv[++i]);
            else if (a == "--survival" && more) survival = read_list(argv[++i]);
            else if (a == "--mtp-taps" && more) taps_dir = argv[++i];
            else if (a == "--taps-gen" && more) taps_gen = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (a == "--depth" && more) depth = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            else if (!a.empty() && a[0] != '-') o.parts.emplace_back(a);
            else throw std::invalid_argument("unknown argument " + a);
        }
        if (o.parts.empty() || contents.empty() || contents.front().second.empty())
            throw std::invalid_argument("usage: strix-hy4-rows PART.gguf... --ids-file F | --content L=F ... [...]");
        const auto& prompt = contents.front().second;
        if (mtp && o.prompt_rows == 0U) throw std::invalid_argument("--mtp needs --prompt-rows");
        if (!o.dfly.empty() && (o.prompt_rows == 0U || !taps_dir.empty() || dfly_reps == 0U))
            throw std::invalid_argument("--dfly needs --prompt-rows (the prompt rows' hidden workspace), not --mtp-taps; --dfly-reps >= 1");
        if (!o.dfly.empty() && !mtp && !arms_explicit) arms_text = "dfly";
        if (!dfly_ms.empty() && dfly_ms.size() != 2U) throw std::invalid_argument("--dfly-ms STEP,FLUSH");
        if (!taps_dir.empty() && !mtp) throw std::invalid_argument("--mtp-taps needs --mtp");
        if (!chain_ms.empty() && chain_ms.size() != 2U) throw std::invalid_argument("--chain-ms STEP,FLUSH");
        const bool has_dfly_arg = !o.dfly.empty();
        const bool draft_tp = tp_rank >= 0 && mtp && strix::envcfg::flag("STRIX_HY4_TP_DRAFT", true);
        const bool want_dfly_tp_shard = tp_rank >= 0 && has_dfly_arg && hb::rows::tp_dfly_shard_enabled();
        if (tp_rank == 1 && !want_dfly_tp_shard) o.dfly.clear();
        o.nextn = mtp;
        o.prompt_hidden = o.prompt_hidden || (tp_rank >= 0 && o.prompt_rows != 0U && prefill_route != "one");
        if (tp_rank >= 0 && o.prompt_rows == 0U && hb::rows::tp_ep2_enabled()) o.tp_ep2_rank = tp_rank;
        const double t_load = now_ms();
        hb::Forward f(o);
        std::printf("load %.1f s, %u verify rows, prompt %zu ids (%s), context %u, draft head %s\n", (now_ms() - t_load) / 1000.0,
                    o.verify_rows, prompt.size(), o.prompt_rows ? "batched" : "position by position", o.context, head_name(o.nextn_head));
        const auto vocab = static_cast<std::size_t>(f.config().vocab);
        std::unique_ptr<strix::xport::tp_gather::HipPairGather> tpg;
        strix::spec::pair_round::Exchange pair_ex;
        if (tp_rank >= 0) {
            if (tp_rank > 1 || !taps_dir.empty()) throw std::invalid_argument("--tp-rank 0|1 (bench or --spec; not with --mtp-taps)");
            const auto rank = static_cast<std::uint32_t>(tp_rank);
            auto opened = strix::dist::open_pair(tp_spec, rank);
            if (!opened.receipt.empty()) std::printf("tp transport: %s\n", opened.receipt.c_str());
            // largest gather: a verify pass's MoE join at 8 rows (8 x (8 slot rows x 1536 + shared / 2) FP32) < 2 MiB
            const auto stream = static_cast<hipStream_t>(f.stream_handle());
            tpg = std::make_unique<strix::xport::tp_gather::HipPairGather>(std::move(opened), rank, std::size_t{2} << 20, stream,
                                                                           strix::envcfg::flag("STRIX_TP_CHANNEL", true));
            // trip cost measured over the gather form the passes run, agreed by both ranks (prices the verify seeds, as the rank)
            tp_trip_ms = strix::pair::tp::trip_cost(tpg->measure_link()).latency_ms;
            const bool tp_turbo = !o.decode_q6.empty();
            const bool tp_fast = o.head_q8 || tp_turbo;
            f.enable_tp(rank, {&tpg->link(), &strix::xport::tp_gather::HipPairGather::Link::fn,
                               &strix::xport::tp_gather::HipPairGather::Link::hint}, tp_turbo, tp_fast);
            const bool local_dfly_tp = want_dfly_tp_shard && f.dfly_supports_tp_shard();
            const std::uint32_t local_tp_cfg =
                (want_dfly_tp_shard ? 1U : 0U) |
                (local_dfly_tp ? 2U : 0U) |
                (f.tp_allreduce85_active() ? 4U : 0U) |
                (f.tp_int8_wire_active() ? 8U : 0U) |
                (f.tp_ep2_active() ? 16U : 0U) |
                (hp::ring_auto_width() ? 32U : 0U) |
                (draft_tp ? 64U : 0U);
            std::uint32_t peer_tp_cfg = 0U;
            tpg->exchange_control(&local_tp_cfg, &peer_tp_cfg, sizeof(local_tp_cfg), 0U);
            if (local_tp_cfg != peer_tp_cfg) {
                std::ostringstream oss;
                oss << "hy4_rows tp2: asymmetric rank configuration (local=0x" << std::hex << local_tp_cfg
                    << " vs peer=0x" << peer_tp_cfg
                    << "); both ranks must agree on STRIX_HY4_TP_DFLY_SHARD/--dfly, "
                       "STRIX_HY4_TP_ALLREDUCE85/--head-q8, STRIX_TP2_WIRE_INT8/--decode-q6, STRIX_HY4_RING_AUTO_WIDTH and STRIX_HY4_TP_DRAFT";
                throw std::runtime_error(oss.str());
            }
            std::printf("%s\n", f.tp_receipt().c_str());
            // the round message rides the same gather: [2][kSlot] bytes on the device, stream-ordered after the last pass
            constexpr std::size_t kSlot = 128;
            static_assert(strix::spec::pair_round::kMessageBytes <= kSlot);
            auto* slots = reinterpret_cast<std::uint8_t*>(f.alloc_f32(2U * kSlot / 4U));
            auto* glink = &tpg->link();
            pair_ex = [stream, slots, glink, rank](const std::uint8_t* mine, std::uint8_t* peer) {
                constexpr std::size_t B = strix::spec::pair_round::kMessageBytes;
                const auto ok = [](hipError_t e, const char* what) {
                    if (e != hipSuccess) throw std::runtime_error(std::string("spec pair round: ") + what + ": " + hipGetErrorString(e));
                };
                ok(hipMemcpyAsync(slots + std::size_t{rank} * kSlot, mine, B, hipMemcpyHostToDevice, stream), "message upload");
                strix::xport::tp_gather::HipPairGather::Link::fn(glink, stream, slots, kSlot, kSlot);
                ok(hipMemcpyAsync(peer, slots + std::size_t{1U - rank} * kSlot, B, hipMemcpyDeviceToHost, stream), "message read");
                ok(hipStreamSynchronize(stream), "message sync");
            };
        }
        const bool follower = tp_rank == 1;
        const bool batched = o.prompt_rows != 0U;
        hp::PairPrime stage_prime;  // TP pair only: the prompt as layer stages + state re-layout (--prefill-route)
        const hp::PairPrime* sp = nullptr;
        if (tpg) {
            stage_prime.gather = tpg.get();
            stage_prime.rank = static_cast<unsigned>(tp_rank);
            stage_prime.route = prefill_route;
            stage_prime.pack = std::to_string(strix::hy4::hy4_model_content_bytes(o.parts));
            stage_prime.rows = o.prompt_rows;
            sp = &stage_prime;
            std::printf("prefill route %s (pair auto: window ring when >= 2 full windows, else one)\n", prefill_route.c_str());
        }
        if (!taps_dir.empty()) return mtp_taps(f, prompt, taps_dir, taps_gen, depth, o.nextn_head);
        const double prime_b0 = now_ms();
        const std::uint32_t anchor = prime(f, prompt, batched, nullptr, sp);
        std::printf("PRIME first prompt %zu ids %.1f ms anchor %u\n", prompt.size(), now_ms() - prime_b0, anchor);
        if (spec_n == 0U) {
            // ---- bench: plain digests at G positions, rows of the same tokens
            constexpr std::uint32_t G = hb::rows::kMaxVerifyRows;
            std::vector<double> curve;
            std::vector<std::uint32_t> t{anchor};
            std::vector<std::uint64_t> plain_fnv;
            std::vector<float> state;
            for (std::uint32_t i = 0; i < G; ++i) {
                const auto& logits = f.step(t[i], state);
                plain_fnv.push_back(strix::cli::logits_fnv(logits));
                t.push_back(argmax(logits.data(), logits.size()));
            }
            {  // the plain steps after the prime: compared across prime routes (bits of the primed state)
                std::uint64_t all = 1469598103934665603ULL;
                for (const auto v : plain_fnv) all = (all ^ v) * 1099511628211ULL;
                std::printf("PLAIN_STEPS fnv %016llx ids", static_cast<unsigned long long>(all));
                for (std::uint32_t i = 1; i <= G; ++i) std::printf(" %u", t[i]);
                std::printf("\n");
            }
            for (std::uint32_t i = 0; i < G; ++i) f.rewind();
            std::uint32_t equal = 0, total = 0;
            const std::vector<int> arms = union_ab ? std::vector<int>{0, 1} : std::vector<int>{-1};
            for (const int arm : arms) {
            for (const std::uint32_t R : {1U, 2U, 4U, 8U}) {
                if (arm >= 0) f.set_rows_expert_union(arm == 1);
                f.forward_rows(std::span<const std::uint32_t>(t.data(), R), true);
                const auto& lg = f.rows_logits();
                const auto g = f.rows_greedy();
                std::uint32_t bits = 0, ids = 0;
                for (std::uint32_t r = 0; r < R; ++r) {
                    const auto h = strix::cli::logits_fnv({lg.data() + r * vocab, vocab});
                    bits += h == plain_fnv[r] ? 1U : 0U;
                    ids += g[r] == t[r + 1U] ? 1U : 0U;
                    if (h != plain_fnv[r]) std::printf("  R%u row %u fnv %016llx plain %016llx\n", R, r, static_cast<unsigned long long>(h),
                                                       static_cast<unsigned long long>(plain_fnv[r]));
                }
                f.commit_rows(0);
                equal += bits;
                total += R;
                std::printf("ROWS%s R%u logits_bitwise %u/%u greedy %u/%u\n", arm < 0 ? "" : arm == 1 ? " union" : " perrow", R, bits, R, ids,
                            R);
            }
            }
            std::printf("ROWS_BITWISE %u/%u\n", equal, total);
            std::vector<double> step_ms;
            for (std::uint32_t k = 0; k < reps; ++k) {
                const double t0 = now_ms();
                (void)f.step_greedy(t[0]);
                step_ms.push_back(now_ms() - t0);
                f.rewind();
            }
            std::printf("step median %.2f ms (min %.2f)\n", median(step_ms), *std::min_element(step_ms.begin(), step_ms.end()));
            for (const std::uint32_t R : {1U, 2U, 4U, 8U}) {
                std::vector<double> ms, ms_off;  // union_ab: strict ABAB per rep (off, on); ms = the arm the seeds use (on)
                for (std::uint32_t k = 0; k < reps; ++k)
                    for (const int arm : arms) {
                        if (arm >= 0) f.set_rows_expert_union(arm == 1);
                        const double t0 = now_ms();
                        f.forward_rows(std::span<const std::uint32_t>(t.data(), R), false);
                        (arm == 0 ? ms_off : ms).push_back(now_ms() - t0);
                        f.commit_rows(0);
                    }
                if (union_ab)
                    std::printf("verify R%u perrow median %.2f ms union median %.2f ms (min %.2f / %.2f) delta %.2f ms\n", R, median(ms_off),
                                median(ms), *std::min_element(ms_off.begin(), ms_off.end()), *std::min_element(ms.begin(), ms.end()),
                                median(ms) - median(ms_off));
                std::printf("verify R%u median %.2f ms (min %.2f) = %.2f ms/row\n", R, median(ms), *std::min_element(ms.begin(), ms.end()),
                            median(ms) / R);
                curve.push_back(median(ms));
            }
            // Arbiter seeds R = 1..8 from the measured R = 1, 2, 4, 8 (linear between them): --verify-ms of the spec ticket
            const double s1 = curve[0], s2 = curve[1], s4 = curve[2], s8 = curve[3];
            std::printf("seed --verify-ms %.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", s1, s2, (s2 + s4) / 2.0, s4, s4 + (s8 - s4) / 4.0,
                        s4 + (s8 - s4) / 2.0, s4 + 3.0 * (s8 - s4) / 4.0, s8);
            return equal == total ? 0 : 2;
        }
        // ---- spec, per content: plain greedy reference, then the speculative decode from the same prompt state
        int rc = 0;
        // --dfly: per content the arms of --arms alternate (dfly_reps rounds, same process, same prompt state)
        enum Arm : int { kMtp = 0, kDfly = 1, kSel = 2 };
        std::vector<int> arm_list{kMtp};
        if (has_dfly_arg) {
            std::vector<int> round;
            std::string_view rest(arms_text);
            while (!rest.empty()) {
                const auto comma = rest.find(',');
                const auto t = rest.substr(0, comma);
                if (t == "mtp") {
                    if (!mtp) throw std::invalid_argument("--arms mtp requires --mtp");
                    round.push_back(kMtp);
                } else if (t == "dfly") round.push_back(kDfly);
                else if (t == "sel") {
                    if (!mtp) throw std::invalid_argument("--arms sel requires --mtp");
                    round.push_back(kSel);
                } else throw std::invalid_argument("--arms takes mtp, dfly and sel");
                if (comma == std::string_view::npos) break;
                rest.remove_prefix(comma + 1U);
            }
            if (round.empty()) throw std::invalid_argument("--arms is empty");
            arm_list.clear();
            for (std::uint32_t r = 0; r < dfly_reps; ++r) arm_list.insert(arm_list.end(), round.begin(), round.end());
        }
        if (tpg) {
            std::uint64_t digest = (14695981039346656037ULL ^ dfly_reps) * 1099511628211ULL;
            for (const int arm : arm_list)
                digest = (digest ^ static_cast<std::uint32_t>(arm)) * 1099511628211ULL;
            std::uint64_t peer_digest = 0;
            tpg->exchange_control(&digest, &peer_digest, sizeof(digest), 1U);
            if (digest != peer_digest)
                throw std::runtime_error("hy4_rows tp2: ranks disagree on --arms or --dfly-reps");
        }
        const auto arm_label = [has_dfly_arg](const std::string& l, int arm) {
            return !has_dfly_arg ? l : l + (arm == kDfly ? ":dfly" : arm == kSel ? ":sel" : ":mtp");
        };
        for (std::size_t ci = 0; ci < contents.size(); ++ci) {
            const auto& [clabel, ids] = contents[ci];
            const std::uint32_t first_id = ci == 0U ? anchor : prime(f, ids, batched, nullptr, sp);
            std::vector<std::uint32_t> plain{first_id};
            const double p0 = now_ms();
            while (plain.size() < spec_n) plain.push_back(f.step_greedy(plain.back()));
            const double plain_ms = now_ms() - p0;
            const double step_ms = plain_ms / static_cast<double>(spec_n - 1U);
            hb::rows::SpecOptions so;
            so.max_rows = max_rows;
            if (!verify_ms.empty()) so.verify_ms = verify_ms;
            else if (tpg || !gbps_explicit) {
                hb::rows::seed_spec_options(so, step_ms, tpg ? 2U : 1U, tpg ? tp_trip_ms : 0.0,
                                            tpg ? f.tp_gathers_per_step() : 0U, {}, f.has_int4_experts(), /*online_fit=*/true);
            } else {
                const auto vbytes = f.has_int4_experts() ? strix::spec::hy4_int4_verify_bytes() : strix::spec::hy4_verify_bytes();
                so.verify_ms = strix::spec::moe_verify_seed_ms(vbytes, step_ms, gbps, max_rows);
            }
            std::uint64_t plain_fnv = 1469598103934665603ULL;  // the plain ids (compared across one node / pair runs)
            for (const auto id : plain) plain_fnv = (plain_fnv ^ id) * 1099511628211ULL;
            // tensor-parallel drafter (both ranks; STRIX_HY4_TP_DRAFT=0: rank 0 alone, one-node block): both ranks must agree
            so.draft_tp = draft_tp;
            so.dfly_tp = want_dfly_tp_shard && f.dfly_supports_tp_shard();
            if (follower) {  // rank 1: the same prompt pass (with the block / dfly when sharded), then rank 0's rounds
                for (const int arm : arm_list) {
                const std::string label = arm_label(clabel, arm);
                const bool arm_mtp_tp = so.draft_tp && arm != kDfly;
                const bool arm_dfly_tp = so.dfly_tp && (arm == kDfly || arm == kSel);
                std::unique_ptr<hb::rows::MtpSource<hb::Forward>> fsrc;
                std::unique_ptr<hb::rows::DflySource<hb::Forward>> fdsrc;
                std::unique_ptr<hb::rows::ArmsFeed<hb::Forward>> fboth;
                if (arm_mtp_tp) fsrc = std::make_unique<hb::rows::MtpSource<hb::Forward>>(f);
                if (arm_dfly_tp) fdsrc = std::make_unique<hb::rows::DflySource<hb::Forward>>(f, dfly_block);
                if (fsrc && fdsrc) fboth = std::make_unique<hb::rows::ArmsFeed<hb::Forward>>(f, *fsrc, *fdsrc);
                hb::rows::PromptFeed* const ffeed = fboth ? static_cast<hb::rows::PromptFeed*>(fboth.get())
                                                  : fdsrc ? static_cast<hb::rows::PromptFeed*>(fdsrc.get())
                                                          : static_cast<hb::rows::PromptFeed*>(fsrc.get());
                const double prime_t1 = now_ms();
                if (prime(f, ids, batched, ffeed, sp) != first_id) throw std::runtime_error("repeat prompt anchor differs (" + label + ")");
                std::printf("PRIME %s prompt %zu ids %.1f ms (tp rank 1%s%s)\n", label.c_str(), ids.size(), now_ms() - prime_t1,
                            fsrc ? ", with the block" : "", fdsrc ? ", dfly tp-shard" : "");
                const double t1 = now_ms();
                const auto fr = fsrc ? hb::rows::spec_follow(f, pair_ex, *fsrc, arm_dfly_tp)
                                     : hb::rows::spec_follow(f, pair_ex, arm_dfly_tp);
                const double wall = now_ms() - t1;
                std::printf("FOLLOW %s rounds %llu passes %llu rows %llu committed %llu drafts %llu wall %.1f ms (position checked%s)\n",
                            label.c_str(), static_cast<unsigned long long>(fr.rounds), static_cast<unsigned long long>(fr.passes),
                            static_cast<unsigned long long>(fr.rows), static_cast<unsigned long long>(fr.committed),
                            static_cast<unsigned long long>(fr.drafts), wall,
                            (fsrc || arm_dfly_tp) ? ", draft ids cross-checked" : "");
                std::printf("PLAIN %s tp rank 1 %.2f tok/s (%.2f ms/token) ids_fnv %016llx\n", label.c_str(), 1000.0 / step_ms, step_ms,
                            static_cast<unsigned long long>(plain_fnv));
                std::fflush(stdout);
                }
                continue;
            }
            const hb::rows::SpecOptions so_base = so;
            for (const int arm : arm_list) {
            const std::string label = arm_label(clabel, arm);
            const bool dfly_arm = arm == kDfly, sel_arm = arm == kSel;
            so = so_base;
            hb::rows::SpecOptions dso = hb::rows::block_options(so_base);  // the selector's DFly2 arm (clears MTP chain_survival)
            if (!survival.empty()) dso.chain_survival = survival;
            std::unique_ptr<hb::rows::MtpSource<hb::Forward>> source;
            std::unique_ptr<hb::rows::DflySource<hb::Forward>> dsrc;
            std::unique_ptr<hb::rows::ArmsFeed<hb::Forward>> both;
            if (dfly_arm || sel_arm) {  // the block drafter as a chain arm: flush = the block pass, step = one chain slot
                dsrc = std::make_unique<hb::rows::DflySource<hb::Forward>>(f, dfly_block);
                if (dsrc->chain().policy().logit_correction) dsrc->chain().enable_logit_offset();
                dso.copy = mtp_copy;
                dso.chain_step_ms = dfly_ms.empty() ? hb::rows::kDflySeedStepMs : dfly_ms[0];
                dso.chain_flush_ms = dfly_ms.empty() ? hb::rows::kDflySeedFlushMs : dfly_ms[1];
                if (dfly_arm) so = dso;
            }
            if (mtp && !dfly_arm) {
                source = std::make_unique<hb::rows::MtpSource<hb::Forward>>(f);
                so.copy = mtp_copy;
                if (!chain_ms.empty()) {
                    so.chain_step_ms = chain_ms[0];
                    so.chain_flush_ms = chain_ms[1];
                }
                // the host oracle's prose conditionals (hy4_recipe: P(run>=k) .714 .452 .197 .133 .034 .017)
                so.chain_survival = survival.empty() ? std::vector<double>(hb::rows::kChainSurvival.begin(), hb::rows::kChainSurvival.end())
                                                     : survival;
            }
            const double prime_t0 = now_ms();  // the spec path's prompt pass (with the block: its teacher flushes when the ring fills)
            if (sel_arm) both = std::make_unique<hb::rows::ArmsFeed<hb::Forward>>(f, *source, *dsrc);
            hb::rows::PromptFeed* const feed = both ? static_cast<hb::rows::PromptFeed*>(both.get())
                                               : dsrc ? static_cast<hb::rows::PromptFeed*>(dsrc.get())
                                                      : source.get();
            if (prime(f, ids, batched, feed, sp) != first_id) throw std::runtime_error("repeat prompt anchor differs (" + label + ")");
            std::printf("PRIME %s prompt %zu ids %.1f ms%s\n", label.c_str(), ids.size(), now_ms() - prime_t0, source ? " (with the block)" : "");
            const auto* pex = tp_rank == 0 ? &pair_ex : nullptr;
            const auto res = both     ? hb::rows::spec_decode(f, ids, first_id, spec_n, so, dso, *source, *dsrc, pex)
                             : dsrc     ? hb::rows::spec_decode(f, ids, first_id, spec_n, so, *dsrc, pex)
                             : source ? hb::rows::spec_decode(f, ids, first_id, spec_n, so, *source, pex)
                                      : hb::rows::spec_decode(f, ids, first_id, spec_n, so, pex);
            std::printf("PLAIN %s %s %.2f tok/s (%.2f ms/token) ids_fnv %016llx\n", label.c_str(), tp_rank == 0 ? "tp rank 0" : "one node",
                        1000.0 / step_ms, step_ms, static_cast<unsigned long long>(plain_fnv));
            std::size_t first_bad = std::min(res.ids.size(), plain.size());
            for (std::size_t i = 0; i < first_bad; ++i)
                if (res.ids[i] != plain[i]) {
                    first_bad = i;
                    break;
                }
            const bool equal = res.ids == plain;
            const double gen = static_cast<double>(spec_n - 1U);
            std::printf("%s seeds", label.c_str());
            for (const double v : so.verify_ms) std::printf(" %.1f", v);
            std::printf(" ms; rows histogram");
            for (std::size_t r = 1; r < res.rows_hist.size(); ++r) std::printf(" R%zu:%llu", r, static_cast<unsigned long long>(res.rows_hist[r]));
            std::printf("\nSPEC %s ids_equal %d (first diff %zu) plain %.2f tok/s (%.2f ms/token) spec %.2f tok/s passes %zu E %.3f proposed %llu accepted %llu\n",
                        label.c_str(), equal ? 1 : 0, first_bad, 1000.0 * gen / plain_ms, step_ms, 1000.0 * gen / res.wall_ms, res.steps.size(),
                        res.steps.empty() ? 0.0 : gen / static_cast<double>(res.steps.size()), static_cast<unsigned long long>(res.proposed),
                        static_cast<unsigned long long>(res.accepted));
            if (res.selector)
                std::printf("SEL %s mtp passes %llu tokens %llu wall %.1f ms | dfly passes %llu tokens %llu wall %.1f ms probes %llu "
                            "probe passes %llu wins %llu | switches %llu fallbacks %llu probe ledger %.1f ms | dfly blocks %llu %.1f ms | mtp drafts %llu "
                            "%.1f ms | dfly seeds step %.2f flush %.1f\n",
                            label.c_str(), static_cast<unsigned long long>(res.arms[0].passes),
                            static_cast<unsigned long long>(res.arms[0].tokens), res.arms[0].ms,
                            static_cast<unsigned long long>(res.arms[1].passes), static_cast<unsigned long long>(res.arms[1].tokens),
                            res.arms[1].ms, static_cast<unsigned long long>(res.arms[1].probes),
                            static_cast<unsigned long long>(res.arms[1].probe_passes), static_cast<unsigned long long>(res.arms[1].wins),
                            static_cast<unsigned long long>(res.switches), static_cast<unsigned long long>(res.fallbacks),
                            res.probe_ledger_ms,
                            static_cast<unsigned long long>(res.dfly_calls), res.dfly_ms, static_cast<unsigned long long>(res.chain_drafts),
                            res.chain_ms, dso.chain_step_ms, dso.chain_flush_ms);
            if (dsrc && !res.selector)
                std::printf("DFLY %s blocks %llu draft wall %.1f ms (%.2f ms/block) block rows %u format %s seeds step %.2f flush %.1f%s%s\n",
                            label.c_str(), static_cast<unsigned long long>(res.chain_calls), res.chain_ms,
                            res.chain_calls ? res.chain_ms / static_cast<double>(res.chain_calls) : 0.0, dsrc->chain().policy().block,
                            o.dfly_format.c_str(), so.chain_step_ms, so.chain_flush_ms, so.copy ? " +copy+hybrid" : "",
                            so.dfly_tp ? " dfly tp-shard" : "");
            if (mtp && !dfly_arm)
                std::printf("MTP %s block calls %llu rows %llu drafts %llu id reads %llu draft wall %.1f ms (%.2f ms/draft) chain %s seeds step %.1f flush %.1f%s\n",
                            label.c_str(), static_cast<unsigned long long>(res.chain_calls), static_cast<unsigned long long>(res.chain_rows),
                            static_cast<unsigned long long>(res.chain_drafts), static_cast<unsigned long long>(res.chain_reads), res.chain_ms,
                            res.chain_drafts ? res.chain_ms / static_cast<double>(res.chain_drafts) : 0.0, so.copy ? "+copy+hybrid" : "only",
                            so.chain_step_ms, so.chain_flush_ms, so.draft_tp ? " block tp" : (tp_rank == 0 ? " block rank 0" : ""));
            if ((mtp && !dfly_arm) || dsrc) {  // where a pass's wall goes: verify passes, drafters (flush + chain, DFly2 blocks), the rest
                const double draft = res.chain_ms + res.dfly_ms;
                const double passes = static_cast<double>(std::max<std::size_t>(res.steps.size(), 1U));
                std::printf("WALL %s total %.1f ms verify %.1f draft %.1f other %.1f (per pass %.2f / %.2f / %.2f)\n", label.c_str(), res.wall_ms,
                            res.verify_ms, draft, res.wall_ms - res.verify_ms - draft, res.verify_ms / passes, draft / passes,
                            (res.wall_ms - res.verify_ms - draft) / passes);
            }
            std::fflush(stdout);
            if (!equal) rc = 3;
            }
        }
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hy4-rows: %s\n", e.what());
        return 1;
    }
}
