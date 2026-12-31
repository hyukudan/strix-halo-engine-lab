// strix-ernie-rank: ERNIE 5.5 Flash Preview native device forward, one rank of the 22 / 21 pair (HIP gfx1151).
//   rank 0: embedding (BF16 rows on four streams) + layers [0, 22); sends the four streams of each row (65,536 B, FP32)
//           over the pair link and receives the picked id.
//   rank 1: layers [22, 43) + head (mHC closure, final RMS, BF16 lm_head, MultiMax); greedy pick (first maximum).
// Each layer = attention site (ResidualSite collapse -> AttentionLayer -> expand) then FFN site (-> FfnLayer). Every
// operator is a shared family binding (src/ernie/hip/*); this file is the rank loop, the seam and the receipts.
//
// Usage (both ranks start together; ERNIE_TRANSPORT = usb4auto (default) or tcp with ERNIE_PEER on rank 1):
//   strix-ernie-rank --rank R --model RANK_COPY_DIR [--port P] [--generate N] [--prefill-window ROWS]
//                    [--chat PROMPT.u32[:EXPECT.u32[:HIDDEN.tsv]]]...  (same list on both ranks; rank 1 uses only
//                    HIDDEN.tsv: the host run's per position / layer RMS + sha256 of the streams: the trace)
// Prints per chat: prefill rows, TTFT, decode tok/s, ids and the count equal to EXPECT (host ids), and the seam
// digest (sum / sum of squares of the FP32 seam rows of the first prompt window) on both ranks.
#include "ernie/hip/rank_device.hpp"
#include "ernie/hip/rot_lut_device.hpp"
#include "strix/option_value.hpp"
#include "strix/serve/sampling_cli.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "ernie/hip/dspark/ernie_dspark_binding.hpp"
#include "ernie/hip/tp_pair_link.hpp"
#include "ernie/hip/tp_rank.hpp"
#include "strix/ernie/tp_speculation.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "xport/pair_device_link.hpp"
#include "xport/tp_gather_hip.hpp"
#include "core/sha256.hpp"
#include "strix/ernie/inventory.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/pair/link.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <span>
#include <sstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dev = strix::ernie::device;
using clock_type = std::chrono::steady_clock;

namespace pr = strix::ernie::pair;
using dev::RankForward;
using strix::exec::Phase;

double ms_since(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

std::vector<std::uint32_t> read_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
    if (bytes.empty() || bytes.size() % 4U != 0U) throw std::runtime_error("expected nonempty u32 ids: " + path);
    std::vector<std::uint32_t> ids(bytes.size() / 4U);
    std::memcpy(ids.data(), bytes.data(), bytes.size());
    return ids;
}

struct Digest {
    double sum = 0, squares = 0;
    std::size_t count = 0;
    void add(std::span<const float> v) {
        for (const float x : v) sum += x, squares += double(x) * x, ++count;
    }
};

struct Chat {
    std::vector<std::uint32_t> prompt, expect;
    std::string hidden;
};

// Host trace (apps/ernie_cpu_main.cpp RunFiles::layer): RMS over the 16,384 FP32 stream values and sha256 of their bytes.
struct HostRow {
    double attention_rms = 0, rms = 0;
    std::string attention_sha, sha;
};
std::map<std::pair<unsigned, unsigned>, HostRow> read_hidden(const std::string& path) {
    std::map<std::pair<unsigned, unsigned>, HostRow> out;
    if (path.empty()) return out;
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::istringstream in(line);
        unsigned position = 0, layer = 0;
        HostRow r;
        if (in >> position >> layer >> r.attention_rms >> r.rms >> r.attention_sha >> r.sha) out[{position, layer}] = r;
    }
    return out;
}

// Compares device layer outputs with the host trace: one line per layer of the prompt step, one line per decode step
// (worst layer).
class Tracer {
public:
    Tracer(const std::string& path, unsigned chat) : host_(read_hidden(path)), chat_(chat) {}
    [[nodiscard]] bool active() const { return !host_.empty(); }
    void step(unsigned position, bool prompt) {
        position_ = position;
        prompt_ = prompt;
        worst_ = 0;
        worst_layer_ = 0;
        sha_equal_ = sha_total_ = 0;
    }
    void layer(unsigned layer, const float* attention, const float* block, unsigned rows) {
        const std::size_t n = std::size_t{rows} * dev::kFlat;
        std::vector<float> a(n), b(n);
        dev::check(hipDeviceSynchronize(), "trace sync");
        dev::check(hipMemcpy(a.data(), attention, n * sizeof(float), hipMemcpyDeviceToHost), "trace a");
        dev::check(hipMemcpy(b.data(), block, n * sizeof(float), hipMemcpyDeviceToHost), "trace b");
        double worst = 0;
        unsigned equal = 0, total = 0;
        for (unsigned r = 0; r < rows; ++r) {
            const auto it = host_.find({position_ + r, layer});
            if (it == host_.end()) continue;
            const auto ra = std::span(a).subspan(std::size_t{r} * dev::kFlat, dev::kFlat);
            const auto rb = std::span(b).subspan(std::size_t{r} * dev::kFlat, dev::kFlat);
            const double da = rms(ra), db = rms(rb);
            worst = std::max({worst, std::abs(da / it->second.attention_rms - 1.0), std::abs(db / it->second.rms - 1.0)});
            equal += unsigned(strix::core::sha256_hex(ra.data(), ra.size_bytes()) == it->second.attention_sha) +
                     unsigned(strix::core::sha256_hex(rb.data(), rb.size_bytes()) == it->second.sha);
            total += 2U;
        }
        if (prompt_)
            std::printf("trace chat %u layer %u rows %u rms_rel_diff_max %.3e sha_equal %u/%u\n", chat_, layer, rows, worst,
                        equal, total);
        if (worst >= worst_) {
            worst_ = worst;
            worst_layer_ = layer;
        }
        sha_equal_ += equal;
        sha_total_ += total;
    }
    void end_step() const {
        if (!prompt_)
            std::printf("trace chat %u position %u rms_rel_diff_max %.3e at layer %u sha_equal %u/%u\n", chat_, position_,
                        worst_, worst_layer_, sha_equal_, sha_total_);
    }

private:
    static double rms(std::span<const float> v) {
        double squares = 0;
        for (const float x : v) squares += double(x) * x;
        return std::sqrt(squares / double(v.size()));
    }
    std::map<std::pair<unsigned, unsigned>, HostRow> host_;
    unsigned chat_, position_ = 0, worst_layer_ = 0, sha_equal_ = 0, sha_total_ = 0;
    bool prompt_ = false;
    double worst_ = 0;
};

// Layer identity against host boundaries (the host oracle's --save-layers files: layer-B.f32 = all rows of the stream
// state entering layer B, [rows][4][4096] FP32). Two passes over the rank's layers on the first ROWS rows (one prefill
// step at position 0): "isolated" feeds every device layer the host boundary B and compares its output with host
// boundary B+1 (the per-layer identity, no inherited difference); "chain" feeds only the rank's first boundary and
// compares every later output (the accumulated curve). Per layer: worst / mean relative RMS of the elementwise
// difference, bitwise-equal fraction, relative bias sum((d-h)h)/sum(h^2), largest difference in BF16 ulps of the host
// value, and the old trace metric max |rms(d)/rms(h)-1|.
struct LayerDiff {
    double worst_rel = 0, mean_rel = 0, equal = 0, bias = 0, max_ulp = 0, rms_ratio = 0;
};

LayerDiff diff_rows(const std::vector<float>& d, const std::vector<float>& h, unsigned rows) {
    LayerDiff out;
    std::size_t same = 0;
    double bias_num = 0, energy_all = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double energy = 0, err = 0, dev_energy = 0;
        for (std::size_t i = std::size_t{r} * dev::kFlat; i < std::size_t{r + 1U} * dev::kFlat; ++i) {
            const double a = d[i], b = h[i];
            energy += b * b;
            dev_energy += a * a;
            err += (a - b) * (a - b);
            bias_num += (a - b) * b;
            same += std::memcmp(&d[i], &h[i], sizeof(float)) == 0 ? 1U : 0U;
            if (b != 0) out.max_ulp = std::max(out.max_ulp, std::fabs(a - b) / std::ldexp(1.0, std::ilogb(b) - 7));
        }
        energy_all += energy;
        const double rel = energy > 0 ? std::sqrt(err / energy) : 0;
        out.worst_rel = std::max(out.worst_rel, rel);
        out.mean_rel += rel / rows;
        if (energy > 0) out.rms_ratio = std::max(out.rms_ratio, std::fabs(std::sqrt(dev_energy / energy) - 1.0));
    }
    out.equal = double(same) / (double(rows) * dev::kFlat);
    out.bias = energy_all > 0 ? bias_num / energy_all : 0;
    return out;
}

std::vector<float> read_boundary(const std::string& dir, unsigned layer, unsigned rows) {
    const auto path = dir + "/layer-" + std::to_string(layer) + ".f32";
    std::ifstream f(path, std::ios::binary);
    std::vector<float> v(std::size_t{rows} * dev::kFlat);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!f) throw std::runtime_error("replay: cannot read " + std::to_string(rows) + " rows of " + path);
    return v;
}

int replay(RankForward& forward, const std::string& dir, unsigned rows, hipStream_t s) {
    if (rows > 126U) throw std::invalid_argument("replay: rows must be 0..126 (dense HCA window; 0 = timing only)");
    const auto bytes = std::size_t{rows} * dev::kFlat * sizeof(float);
    std::vector<float> got(std::size_t{rows} * dev::kFlat);
    const auto download = [&] {
        dev::check(hipMemcpyAsync(got.data(), forward.streams(), bytes, hipMemcpyDeviceToHost, s), "replay download");
        dev::check(hipStreamSynchronize(s), "replay sync");
    };
    const auto upload = [&](unsigned layer, unsigned count_rows) {
        const auto in = read_boundary(dir, layer, count_rows);
        dev::check(hipMemcpyAsync(forward.streams(), in.data(), in.size() * sizeof(float), hipMemcpyHostToDevice, s),
                   "replay upload");
        dev::check(hipStreamSynchronize(s), "replay upload sync");
    };
    const auto report = [&](const char* mode, unsigned layer) {
        const auto d = diff_rows(got, read_boundary(dir, layer + 1U, rows), rows);
        std::printf("replay %s layer %u rows %u worst_rel %.3e mean_rel %.3e equal %.4f bias %+.3e max_ulp %.1f "
                    "rms_ratio %.3e\n", mode, layer, rows, d.worst_rel, d.mean_rel, d.equal, d.bias, d.max_ulp,
                    d.rms_ratio);
        std::fflush(stdout);
    };
    const unsigned count = forward.last() - forward.first();
    for (unsigned i = 0; rows != 0U && i < count; ++i) {  // isolated: every layer from the host's own input
        upload(forward.first() + i, rows);
        forward.reset();
        forward.layer(i, rows, 0U, Phase::prefill, s);
        download();
        report("isolated", forward.first() + i);
    }
    // Timing (decode form: one row at position 0, host input of the layer): per layer the attention site (collapse,
    // attention, expand) and the FFN site (collapse, FFN incl. its route round trip, expand), wall from the host around
    // a synchronised call, median of 5 after one warm call.
    double sum_att = 0, sum_ffn = 0;
    for (unsigned i = 0; i < count; ++i) {
        upload(forward.first() + i, 1U);
        const auto timed = [&](auto&& f) {
            std::vector<double> t;
            for (unsigned k = 0; k < 6U; ++k) {
                const auto t0 = clock_type::now();
                f();
                dev::check(hipStreamSynchronize(s), "replay timing sync");
                if (k != 0U) t.push_back(ms_since(t0));
            }
            std::ranges::sort(t);
            return t[t.size() / 2U];
        };
        const double a = timed([&] { forward.reset(); forward.attention_site(i, 1U, 0U, Phase::decode, s); });
        const double b = timed([&] { forward.ffn_site(i, 1U, s); });
        sum_att += a, sum_ffn += b;
        std::printf("replay timing layer %u rows 1 attention_site_ms %.3f ffn_site_ms %.3f\n", forward.first() + i, a, b);
    }
    std::printf("replay timing rank layers %u rows 1 attention_sites_ms %.2f ffn_sites_ms %.2f total_ms %.2f\n", count,
                sum_att, sum_ffn, sum_att + sum_ffn);
    if (rows == 0U) return 0;
    upload(forward.first(), rows);  // chain: only the rank's first input comes from the host
    forward.reset();
    for (unsigned i = 0; i < count; ++i) {
        forward.layer(i, rows, 0U, Phase::prefill, s);
        download();
        report("chain", forward.first() + i);
    }
    return 0;
}

// --step-timing: prefill of a synthetic prompt of each length on this rank's layers alone (no peer, no head), in pieces of
// kMaxRows rows, with the per-step clock on. Synthetic stream rows: small deterministic pseudo-normal values, the same
// rows every piece (timing does not depend on the values). One uncounted warm piece of kWarmRows rows, then reset. Events
// are recorded without host synchronisation and drained once at the end of the prompt.
int step_timing(RankForward& forward, unsigned rank, const std::vector<unsigned>& lengths, unsigned context, hipStream_t s) {
    constexpr unsigned kWarmRows = 128U;
    std::vector<float> host(std::size_t{dev::kMaxRows} * dev::kFlat);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto uniform = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(state >> 40U) / 16777216.0F;
    };
    for (auto& v : host) v = (uniform() + uniform() + uniform() + uniform() - 2.0F) * 1.7320508F * 0.05F;  // ~N(0, 0.05^2)
    dev::StepClock steps;
    const auto run_prompt = [&](unsigned length, bool timed) {
        forward.reset();
        dev::check(hipStreamSynchronize(s), "step-timing reset sync");
        forward.set_clock(timed ? &steps : nullptr);
        for (unsigned position = 0; position < length; position += dev::kMaxRows) {
            const unsigned rows = std::min(dev::kMaxRows, length - position);
            dev::check(hipMemcpyAsync(forward.streams(), host.data(), std::size_t{rows} * dev::kFlat * sizeof(float),
                                      hipMemcpyHostToDevice, s), "step-timing upload");
            forward.layers(rows, position, Phase::prefill, s);
        }
        if (timed) steps.drain(s);
        else dev::check(hipStreamSynchronize(s), "step-timing sync");
        forward.set_clock(nullptr);
    };
    for (const unsigned length : lengths) {
        if (length == 0U || length > context) throw std::invalid_argument("--step-timing length must be 1..--ctx");
        run_prompt(std::min(kWarmRows, length), false);  // warm: one short piece at position 0 (not the whole prompt)
        steps.clear();
        const auto t0 = clock_type::now();
        run_prompt(length, true);
        const double wall = ms_since(t0);
        const unsigned pieces = (length + dev::kMaxRows - 1U) / dev::kMaxRows;
        double sum = 0.0;
        for (unsigned k = 0; k < dev::StepClock::kSteps; ++k) sum += steps.ms(static_cast<dev::Step>(k));
        std::printf("steptime len %u rank %u layers %u..%u pieces %u wall_ms %.2f tok_s %.1f\n", length, rank, forward.first(),
                    forward.last() - 1U, pieces, wall, static_cast<double>(length) / (wall / 1000.0));
        for (unsigned k = 0; k < dev::StepClock::kSteps; ++k) {
            const double ms = steps.ms(static_cast<dev::Step>(k));
            std::printf("steptime len %u step %s ms %.2f ms_per_row %.4f share %.4f\n", length,
                        dev::StepClock::name(static_cast<dev::Step>(k)), ms, ms / static_cast<double>(length),
                        sum > 0.0 ? ms / sum : 0.0);
        }
        std::printf("steptime len %u attention hca_ms %.2f mla_ms %.2f step_sum_ms %.2f\n", length,
                    steps.hca_ms(), steps.mla_ms(), sum);
        std::fflush(stdout);
    }
    return 0;
}

// --decode-timing: the decode step of this rank alone (no peer). For each length: a synthetic prompt of that length
// (untimed, pieces of kMaxRows rows), then kSteps one-row steps (the serial decode step: one row uploaded, the layers, on
// rank 1 the head on the row and the logits download, one stream synchronisation per step), then verify-shaped calls of
// 2, 4, 8 and 16 rows (rewound to the same position before each call; on rank 1 the head on every row). The step clock is on
// for the timed calls; the head is timed with its own event pair. Values are synthetic (timing does not depend on them).
// After each width: the batch-invariance check of that verify window (one call vs the same rows one by one).
int decode_timing(dev::HipRank& device, const std::vector<unsigned>& lengths, unsigned context) {
    constexpr unsigned kSteps = 16U, kWarm = 4U, kCalls = 4U;
    constexpr unsigned kWidths[] = {2U, 4U, 8U, 16U};
    RankForward& forward = device.forward();
    const hipStream_t s = device.stream();
    dev::Head* const head = device.head();
    std::vector<float> host(std::size_t{dev::kMaxRows} * dev::kFlat);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (auto& v : host) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        v = (static_cast<float>(state >> 40U) / 16777216.0F - 0.5F) * 0.1F;
    }
    std::vector<float> logits(head ? head->vocab() : 0U);
    hipEvent_t h0{}, h1{};
    dev::check(hipEventCreate(&h0), "head event");
    dev::check(hipEventCreate(&h1), "head event");
    dev::StepClock steps;
    // One call of `rows` rows at `position`: upload, layers, head (rank 1), logits download, synchronisation.
    const auto call = [&](unsigned rows, unsigned position, bool timed, double& head_ms) {
        dev::check(hipMemcpyAsync(forward.streams(), host.data(), std::size_t{rows} * dev::kFlat * sizeof(float),
                                  hipMemcpyHostToDevice, s), "decode-timing upload");
        forward.set_clock(timed ? &steps : nullptr);
        forward.layers(rows, position, rows == 1U ? Phase::decode : Phase::verify, s);
        forward.set_clock(nullptr);
        if (head) {
            dev::check(hipEventRecord(h0, s), "head event record");
            dev::check(head->rows(forward.streams(), rows, s), "decode-timing head");
            dev::check(hipEventRecord(h1, s), "head event record");
            dev::check(hipMemcpyAsync(logits.data(), head->logits(), logits.size() * sizeof(float), hipMemcpyDeviceToHost, s),
                       "decode-timing logits");
        }
        if (timed) steps.drain(s);
        else dev::check(hipStreamSynchronize(s), "decode-timing sync");
        if (head && timed) {
            float ms = 0.0F;
            dev::check(hipEventElapsedTime(&ms, h0, h1), "head elapsed");
            head_ms += static_cast<double>(ms);
        }
    };
    const auto report = [&](unsigned length, unsigned rows, unsigned calls, double wall, double head_ms) {
        double sum = 0.0;
        for (unsigned k = 0; k < dev::StepClock::kSteps; ++k) sum += steps.ms(static_cast<dev::Step>(k));
        const double n = static_cast<double>(calls);
        std::printf("dectime len %u rows %u rank %u layers %u..%u calls %u wall_ms_per_call %.3f step_sum_ms %.3f head_ms %.3f"
                    " hca_ms %.3f mla_ms %.3f\n", length, rows, device.rank(), forward.first(), forward.last() - 1U, calls,
                    wall / n, sum / n, head_ms / n, steps.hca_ms() / n, steps.mla_ms() / n);
        for (unsigned k = 0; k < dev::StepClock::kSteps; ++k)
            std::printf("dectime len %u rows %u step %s ms %.4f\n", length, rows, dev::StepClock::name(static_cast<dev::Step>(k)),
                        steps.ms(static_cast<dev::Step>(k)) / n);
        std::fflush(stdout);
    };
    // Batch invariance of a verify window: `rows` rows in one call vs the same rows as one-row calls in order (same inputs,
    // same positions, rewound between): bit patterns of this rank's output rows and, on rank 1, of every row's logits.
    const auto identity = [&](unsigned length, unsigned rows, unsigned position) {
        const std::size_t flat = dev::kFlat, vocab = logits.size();
        std::vector<float> serial(rows * flat), batched(rows * flat), serial_logits(rows * vocab), batched_logits(rows * vocab);
        const auto run_rows = [&](unsigned first, unsigned count, float* out, float* out_logits) {
            dev::check(hipMemcpyAsync(forward.streams(), host.data() + first * flat, count * flat * sizeof(float),
                                      hipMemcpyHostToDevice, s), "identity upload");
            forward.layers(count, position + first, Phase::verify, s);
            dev::check(hipMemcpyAsync(out, forward.streams(), count * flat * sizeof(float), hipMemcpyDeviceToHost, s),
                       "identity rows");
            if (head) {
                dev::check(head->rows(forward.streams(), count, s), "identity head");
                dev::check(hipMemcpyAsync(out_logits, head->logits(), count * vocab * sizeof(float), hipMemcpyDeviceToHost, s),
                           "identity logits");
            }
            dev::check(hipStreamSynchronize(s), "identity sync");
        };
        device.rewind(position);
        for (unsigned r = 0; r < rows; ++r) run_rows(r, 1U, serial.data() + r * flat, serial_logits.data() + r * vocab);
        device.rewind(position);
        run_rows(0U, rows, batched.data(), batched_logits.data());
        const auto differ = [](const std::vector<float>& a, const std::vector<float>& b) {
            std::size_t n = 0;
            for (std::size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
            return n;
        };
        std::size_t argmax_differ = 0;
        for (unsigned r = 0; r < rows && vocab != 0U; ++r) {
            const auto first = serial_logits.begin() + static_cast<std::ptrdiff_t>(r * vocab);
            const auto other = batched_logits.begin() + static_cast<std::ptrdiff_t>(r * vocab);
            argmax_differ += std::max_element(first, first + static_cast<std::ptrdiff_t>(vocab)) - first !=
                             std::max_element(other, other + static_cast<std::ptrdiff_t>(vocab)) - other;
        }
        std::printf("dectime len %u rows %u identity rows_differ %zu/%zu logits_differ %zu/%zu argmax_differ %zu\n", length, rows,
                    differ(serial, batched), serial.size(), differ(serial_logits, batched_logits), serial_logits.size(),
                    argmax_differ);
        std::fflush(stdout);
    };
    for (const unsigned length : lengths) {
        if (length == 0U || length + kWarm + kSteps + 16U > context)
            throw std::invalid_argument("--decode-timing length + 36 must fit --ctx");
        forward.reset();
        dev::check(hipStreamSynchronize(s), "decode-timing reset sync");
        for (unsigned position = 0; position < length; position += dev::kMaxRows) {
            const unsigned rows = std::min(dev::kMaxRows, length - position);
            dev::check(hipMemcpyAsync(forward.streams(), host.data(), std::size_t{rows} * dev::kFlat * sizeof(float),
                                      hipMemcpyHostToDevice, s), "decode-timing prompt upload");
            forward.layers(rows, position, Phase::prefill, s);
        }
        dev::check(hipStreamSynchronize(s), "decode-timing prompt sync");
        double head_ms = 0.0;
        unsigned position = length;
        for (unsigned i = 0; i < kWarm; ++i) call(1U, position++, false, head_ms);
        steps.clear();
        auto t0 = clock_type::now();
        for (unsigned i = 0; i < kSteps; ++i) call(1U, position++, true, head_ms);
        report(length, 1U, kSteps, ms_since(t0), head_ms);
        for (const unsigned rows : kWidths) {
            device.rewind(position);
            call(rows, position, false, head_ms);  // warm this width
            steps.clear();
            head_ms = 0.0;
            double wall = 0.0;
            for (unsigned i = 0; i < kCalls; ++i) {
                device.rewind(position);
                dev::check(hipStreamSynchronize(s), "decode-timing rewind sync");
                t0 = clock_type::now();
                call(rows, position, true, head_ms);
                wall += ms_since(t0);
            }
            report(length, rows, kCalls, wall, head_ms);
            identity(length, rows, position);
        }
    }
    (void)hipEventDestroy(h0);
    (void)hipEventDestroy(h1);
    return 0;
}

// The tensor-parallel pair (src/ernie/hip/tp_rank.hpp) runs the lead's requests on both ranks (each node holds the
// whole checkpoint in --model). The pair transport opens after the load (STRIX_TP_TRANSPORT, default usb4auto; the
// device-waited channel route unless STRIX_TP_CHANNEL=0). Per chat: prompt in pieces of 16 rows, greedy decode of
// --generate tokens. Prints per rank: load, prefill ms, decode ms per token, joins per token, ids equal to EXPECT, and
// whether both ranks picked the same ids.
// With the drafter (the pair's --draft resolver, default on; --draft off / --draft-depth 0: plain rounds above): the head
// whole on both ranks (the drafter reads the whole lm_head), DSpark on rank 0, the shared cohort on rank 0 over the shared
// speculative pair round and pair_follow on rank 1 (include/strix/ernie/tp_speculation.hpp). Same ids as plain greedy.
using dev::LateGather;  // the gather callback bound once the pair transport is open (ernie/hip/tp_pair_link.hpp)

int tp_run(const pr::Settings& settings, const std::vector<Chat>& chats, unsigned generate,
           const pr::RankOptions& plan, strix::dist::OpenedTransport opened,
           const strix::TokenSamplingPolicy& sampling) {
    const unsigned rank = settings.rank;
    hipStream_t stream = nullptr;
    dev::check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "tp stream");
    LateGather late;
    const std::string draft_mode(settings.draft_depth == 0U ? std::string_view("off") : pr::draft_mode(settings));
    const bool pair_rounds = plan.speculate;
    const bool speculate = rank == strix::ernie::kTpDrafterRank && draft_mode != "off";
    const bool witness = strix::envcfg::flag("STRIX_ERNIE_TP_PREFILL_WITNESS", false);
    if (witness && pair_rounds) throw std::invalid_argument("TP prefill witness requires greedy decode with --draft off");
    const auto t_load = clock_type::now();
    const unsigned prefill_rows = dev::TpRank::prefill_rows_from_env();
    dev::TpRank device(rank, settings.model, settings.context,
                       strix::pair::GatherFn{&late, &LateGather::fn, &LateGather::hint}, stream,
                       speculate, plan.wide_prefill, plan.split_head, settings.prompt_e4m3_f16, prefill_rows,
                       settings.decoded_tile, settings.index_bf16, settings.schedule);
    dev::StepClock prefill_clock;
    const bool profile_prefill = strix::env_flag_default_off("STRIX_ERNIE_PAIR_PROFILE");
    if (profile_prefill) device.profile_prefill(&prefill_clock);
    std::optional<dev::RankDsparkBinding<dev::TpRank>> draft;
    if (speculate && rank == strix::ernie::kTpDrafterRank) draft.emplace(device, draft_mode);
    std::printf("rank%u tp load_s=%.1f device_GiB=%.2f experts=[%u,%u)\n", rank, ms_since(t_load) / 1000.0,
                static_cast<double>(device.weights().device_bytes()) / 1073741824.0, device.kept_first(), device.kept_end());
    std::fflush(stdout);
    if (!opened.receipt.empty()) std::printf("rank%u tp transport: %s\n", rank, opened.receipt.c_str());
    auto tpg = std::make_unique<strix::xport::tp_gather::HipPairGather>(std::move(opened), rank,
        dev::TpRank::gather_bytes(plan.wide_prefill, prefill_rows), stream, plan.channel);
    late.gather = tpg.get();
    std::uint64_t control = std::uint64_t{1} << 32U;  // one control sequence for every host message of the pair
    dev::agree_tp_prefill_rows(*tpg, control, prefill_rows);
    const strix::dist::PairAbortOnUnwind abort_on_failure(&tpg->host_transport(), rank);
    std::printf("rank%u tp route: %s draft=%s prefill=%s\n", rank, strix::pair::gather_route_name(tpg->link().route()),
                rank == 0U ? draft_mode.c_str() : pair_rounds ? "follow" : "off", plan.wide_prefill ? "wide" : "small");
    const strix::spec::pair_round::Exchange exchange = [&](const std::uint8_t* mine, std::uint8_t* peer) {
        tpg->exchange_control(mine, peer, strix::spec::pair_round::kMessageBytes, control++);
    };
    const auto print_prefill = [&](std::size_t chat) {
        const auto& stats = device.prefill_stats();
        std::printf("rank%u tp prefill chat=%zu piece_rows=%u joins=%llu sent_bytes=%llu\n", rank, chat, stats.piece_rows,
                    static_cast<unsigned long long>(stats.joins), static_cast<unsigned long long>(stats.wire_bytes));
        if (profile_prefill) {
            std::printf("rank%u tp prefill stages chat=%zu", rank, chat);
            for (unsigned i = 0; i < dev::StepClock::kSteps; ++i) {
                const auto stage = static_cast<dev::Step>(i);
                std::printf(" %s_ms=%.2f", dev::StepClock::name(stage), prefill_clock.ms(stage));
            }
            std::printf("\n");
        }
    };
    unsigned all_equal = 0, agreed = 0, with_expect = 0;
    std::size_t c = 0;
    for (;; ++c) {
        Chat incoming;
        auto& host = tpg->host_transport();
        const auto chat_id = static_cast<unsigned>(c);
        if (rank == 0U) {
            if (c == chats.size()) {
                pr::lead_done(host);
                break;
            }
            pr::send_tp_prompt(host, chat_id, chats[c].prompt, generate);
        } else if (!pr::receive_tp_prompt(host, chat_id, settings.context, incoming.prompt, generate)) {
            break;
        }
        const auto& chat = rank == 0U ? chats[c] : incoming;
        if (pair_rounds) {  // the rounds check that both ranks end at the same position (pair_follow's end message)
            std::vector<std::uint32_t> ids;
            const auto joins0 = device.joins();
            strix::receipt::TargetWitness target;
            std::uint64_t mine = 0, peer = 0;
            if (rank == 0U) {
                pr::LeadRequest request;
                request.prompt = chat.prompt;
                request.max_tokens = generate;
                request.sampling = sampling;
                request.chat = chat_id;
                request.context = settings.context;
                request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
                const auto r = pr::tp_generate(device, exchange, draft ? draft->hooks() : pr::FollowerDraft{}, request, draft_mode,
                                               settings.draft_depth, &target);
                mine = target.digest(ids.size(), r.finish);
                const unsigned steps = r.generated > 1U ? r.generated - 1U : 1U;
                const double decode_ms = r.total_ms - r.ttft_ms;
                const auto check = strix::receipt::compare_tokens(ids, chat.expect);
                with_expect += !chat.expect.empty();
                all_equal += check.equal();
                std::printf("rank0 tp spec chat %zu prompt=%zu ttft_ms=%.1f generated=%u passes=%llu ms_per_token=%.2f "
                            "tok_s=%.2f joins_per_token=%.1f ids_equal=%zu/%zu expected=%zu %s finish=%s\n",
                            c, chat.prompt.size(), r.ttft_ms, r.generated, static_cast<unsigned long long>(r.cycles),
                            decode_ms / steps, 1000.0 * steps / decode_ms,
                            static_cast<double>(device.joins() - joins0 - device.prefill_stats().joins) / steps,
                            check.common, check.actual, check.expected, check.verdict(), r.finish.c_str());
                if (!r.speculation.empty()) std::printf("rank0 tp spec chat %zu speculation %s\n", c, r.speculation.c_str());
                std::printf("rank0 tp ids");
                for (const auto token : ids) std::printf(" %u", token);
                std::printf("\n");
            } else {
                const auto f = pr::tp_follow(device, exchange, chat.prompt, &target);
                // The CLI has a fixed budget and no stop list. The prompt
                // supplies the first pick, then one per committed input.
                mine = target.digest(f.committed + 1U, "length");
                std::printf("rank1 tp follow chat %zu rounds=%llu passes=%llu rows=%llu committed=%llu\n", c,
                            static_cast<unsigned long long>(f.rounds), static_cast<unsigned long long>(f.passes),
                            static_cast<unsigned long long>(f.rows), static_cast<unsigned long long>(f.committed));
            }
            tpg->exchange_control(&mine, &peer, sizeof(mine), control++);
            if (mine == peer) ++agreed;
            std::printf("rank%u tp target chat=%zu raw_picks_and_commits=%016llx ranks_agree=%s selection=%s\n",
                        rank, c, static_cast<unsigned long long>(mine), mine == peer ? "yes" : "NO",
                        strix::token_sampling_enabled(sampling) ? "leader-sampled" : "greedy");
            print_prefill(c);
            std::fflush(stdout);
            continue;
        }
        device.reset();
        std::vector<std::uint32_t> ids;
        const auto t0 = clock_type::now();
        std::uint32_t id = device.step(chat.prompt, 0U, Phase::prefill);
        const double prefill_ms = ms_since(t0);
        print_prefill(c);
        if (witness) {
            const auto hashes = device.prefill_witness(static_cast<unsigned>(chat.prompt.size()));
            std::printf("rank%u tp witness chat=%zu state=%016llx scores=%016llx\n", rank, c,
                        static_cast<unsigned long long>(hashes.state), static_cast<unsigned long long>(hashes.scores));
        }
        ids.push_back(id);
        const auto joins0 = device.joins();
        const auto t1 = clock_type::now();
        for (unsigned g = 1; g < generate; ++g) {
            id = device.step(std::span(&id, 1), static_cast<unsigned>(chat.prompt.size() + g - 1U), Phase::decode);
            ids.push_back(id);
        }
        const double decode_ms = ms_since(t1);
        const unsigned steps = generate > 1U ? generate - 1U : 1U;
        const auto check = strix::receipt::compare_tokens(ids, chat.expect);
        with_expect += !chat.expect.empty();
        all_equal += check.equal();
        std::uint64_t mine = 1469598103934665603ULL;  // FNV-1a of the ids: both ranks must pick the same tokens
        for (const auto v : ids) mine = (mine ^ v) * 1099511628211ULL;
        std::uint64_t peer = 0;
        tpg->exchange_control(&mine, &peer, sizeof(mine), control++);
        if (mine == peer) ++agreed;
        std::printf("rank%u tp chat %zu prompt=%zu prefill_ms=%.1f decode_tokens=%u ms_per_token=%.2f tok_s=%.2f "
                    "joins_per_token=%.1f ids_equal=%zu/%zu expected=%zu %s ranks_agree=%s\n",
                    rank, c, chat.prompt.size(), prefill_ms, steps, decode_ms / steps, 1000.0 * steps / decode_ms,
                    static_cast<double>(device.joins() - joins0) / steps, check.common, check.actual, check.expected,
                    rank == 0U ? check.verdict() : "leader-reference", mine == peer ? "yes" : "NO");
        if (rank == 0U) {
            std::printf("rank0 tp ids");
            for (const auto token : ids) std::printf(" %u", token);
            std::printf("\n");
        }
        std::fflush(stdout);
    }
    tpg->finish();
    std::printf("RESULT tp chats=%zu ids_equal_chats=%u ranks_agree=%u\n", c, all_equal, agreed);
    tpg.reset();
    (void)hipStreamDestroy(stream);
    return agreed == c && (with_expect == 0U || all_equal == c) ? 0 : 3;
}

int run(int argc, char** argv) {
    constexpr auto usage =
        "usage: --rank 0|1 --model DIR [--profile exact|fast|turbo] [--kv native|bf16] [--expert-pack FILE]"
        " [--tp|--layer-cut] [--seam-witness] [--hca-group-sweep 0|1] [--compact-head 0|1]"
        " [--draft auto|off|lookup|dspark] [--generate N] [--chat P.u32[:E.u32]]...";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts(usage);
        return 0;
    }
    namespace kvp = strix::session::kv_precision;
    namespace kvf = strix::session::kv_forms;
    kvp::Request kv_request;
    strix::serve::SamplingCli sampling;
    auto layout = pr::RankLayout::automatic;
    unsigned generate = 16;
    pr::Settings settings;
    bool print_effective_config = false;
    std::string replay_dir;
    unsigned replay_rows = 0;
    bool seam_witness = false;
    std::vector<unsigned> step_lengths;    // --step-timing LEN[,LEN...]
    std::vector<unsigned> decode_lengths;  // --decode-timing LEN[,LEN...]
    std::vector<Chat> chats;
    std::vector<std::string> args(argv + 1, argv + argc);
    pr::resolve_profile(args, settings);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto value = strix::cli::value_after(args, i, strix::cli::MissingValue::missing);
        if (kvp::take(a, value, kv_request)) continue;
        if (a == "--seam-witness") { seam_witness = true; continue; }
        if (a == "--tp" || a == "--layer-cut") {
            const auto requested = a == "--tp" ? pr::RankLayout::tensor : pr::RankLayout::layer_cut;
            if (layout != pr::RankLayout::automatic && layout != requested)
                throw std::invalid_argument("--tp conflicts with --layer-cut");
            layout = requested;
            continue;
        }
        if (pr::take_pair_option(args, i, settings)) continue;
        if (a == "--replay") {
            const auto spec = value();
            const auto colon = spec.rfind(':');
            if (colon == std::string::npos) throw std::invalid_argument("--replay DIR:ROWS");
            replay_dir = spec.substr(0, colon);
            replay_rows = static_cast<unsigned>(std::stoul(spec.substr(colon + 1)));
        } else if (a == "--step-timing") {
            std::istringstream list(value());
            for (std::string item; std::getline(list, item, ',');) step_lengths.push_back(static_cast<unsigned>(std::stoul(item)));
            if (step_lengths.empty()) throw std::invalid_argument("--step-timing LEN[,LEN...]");
        } else if (a == "--decode-timing") {
            std::istringstream list(value());
            for (std::string item; std::getline(list, item, ',');) decode_lengths.push_back(static_cast<unsigned>(std::stoul(item)));
            if (decode_lengths.empty()) throw std::invalid_argument("--decode-timing LEN[,LEN...]");
        } else if (a == "--generate") generate = static_cast<unsigned>(std::stoul(value()));
        else if (sampling.read(a, value)) {}
        else if (a == "--print-effective-config") print_effective_config = true;
        else if (a == "--chat") {
            const auto spec = value();
            const auto colon = spec.find(':');
            Chat c{read_ids(spec.substr(0, colon)), {}, {}};
            if (colon != std::string::npos) {
                const auto rest = spec.substr(colon + 1);
                const auto second = rest.find(':');
                c.expect = read_ids(rest.substr(0, second));
                if (second != std::string::npos) c.hidden = rest.substr(second + 1);
            }
            chats.push_back(std::move(c));
        } else throw std::invalid_argument("unknown argument " + a);
    }
    const bool trace = std::ranges::any_of(chats, [](const Chat& chat) { return !chat.hidden.empty(); });
    seam_witness = seam_witness || trace;
    const auto kv = kvf::resolve(kvf::Engine::ernie, kvf::Backend::hip, settings.product.profile, kv_request);
    pr::resolve_prefill_iu4(settings);
    kvp::emit_receipt(kv);
    if (print_effective_config) {
        auto config = pr::profile_json(settings);
        config.pop_back();
        config += ",\"prefill_program\":\"" + std::to_string(pr::prompt_program(settings)) + "\"";
        config += ",\"seam_witness\":" + std::string(seam_witness ? "true" : "false");
        config += ",\"rank_layout_requested\":\"" + std::string(pr::rank_layout_name(layout)) + "\",\"kv\":" + kv.json() + "}";
        std::printf("%s\n", config.c_str());
        return 0;
    }
    const auto sampling_policy = sampling.policy();
    const unsigned rank = settings.rank;
    if (rank > 1U || settings.model.empty() || (rank == 0U && chats.empty() && replay_dir.empty() && step_lengths.empty() && decode_lengths.empty()) || generate == 0U)
        throw std::invalid_argument(usage);

    // STRIX_ROT_LUT_PACK (opt-in; unset: nothing is read): the pack is verified against this rank's checkpoint. The head
    // stage binds on the rank that owns the whole head (ernie/hip/rot_lut_device.hpp); the other stage classes, and
    // every class on the tensor-parallel pair, are declined by name (strix/ernie/rot_lut.hpp).
    const auto rot_lut = strix::ernie::bind_rot_lut_pack(settings.model, settings.product.profile, std::cerr);
    // The other shared multipliers (paged KV, burst gear, paged lookup) have no binding here: refused or recorded.
    strix::ernie::require_unbound_levers(settings.product.profile, std::cerr);
    if (const auto notice = pr::prefill_ladder_fallback_notice(settings); !notice.empty())
        std::cerr << notice << '\n';
    pr::resolve_settings(settings);
    for (const auto& c : chats)
        if (c.prompt.empty() || c.prompt.size() + generate > settings.context)
            throw std::invalid_argument("chat too long for --ctx " + std::to_string(settings.context));
    const bool offline = !replay_dir.empty() || !step_lengths.empty() || !decode_lengths.empty();
    if (offline && layout == pr::RankLayout::tensor)
        throw std::invalid_argument("--tp requires a paired chat run");
    std::unique_ptr<strix::pair::DeviceLink> link;
    if (!offline) {
        // A provisional FAST default has no TP qualification. Keep explicit numerical requests on the layer cut.
        const bool use_decoded_tile = settings.decoded_tile &&
            (settings.product.allow_pending || settings.product.find("decoded_tile")->status != strix::profile::Status::provisional);
        const char* tp_transport = layout == pr::RankLayout::tensor ? strix::envcfg::text("STRIX_TP_TRANSPORT") : nullptr;
        const auto t_link = clock_type::now();
        auto opened = tp_transport ? strix::dist::open_pair(tp_transport, rank)
                                   : strix::pair::open_device_link(rank, "ERNIE", settings.port);
        const pr::RankOptions options{
            .layout = layout,
            .tensor_supported = !seam_witness && settings.expert_pack.empty() && !settings.prefill_iu4.any() && !use_decoded_tile &&
                                !settings.window_given && settings.window_costs.empty(),
            .wide_prefill = strix::envcfg::flag("STRIX_ERNIE_TP_PREFILL_WIDE", true),
            .channel = pr::tp_channel_requested(opened.direct != nullptr),
            // Sampling uses the same pair round with a complete head, even with no drafter.
            .speculate = strix::token_sampling_enabled(sampling_policy) ||
                         (settings.draft_depth != 0U && pr::draft_mode(settings) != "off"),
            .split_head = strix::envcfg::flag("STRIX_ERNIE_TP_HEAD_SPLIT", true),
            .context = settings.context,
            // Prompt program, resolved prefill tiles and the bound rot-lut pack: ranks that differ refuse the hello.
            .prompt_program = pr::pair_arithmetic(settings, rot_lut.enabled() ? std::string_view(rot_lut.summary.tag)
                                                                              : std::string_view{}),
        };
        const auto plan = pr::agree_rank_layout(*opened.host, rank, options);
        std::printf("rank%u pair layout=%s link_s=%.1f\n", rank, pr::rank_layout_name(plan.layout).data(),
                    ms_since(t_link) / 1000.0);
        if (plan.layout == pr::RankLayout::tensor) {
            // The TP pair has no qualification of a prefill tile admitted as a provisional tier cell: both ranks decline
            // the same cells (they resolved the same profile) and run the checkpoint-order rows. An explicit
            // --prompt-e4m3-f16 1 keeps its TP binding.
            const bool program_before = settings.prompt_e4m3_f16;
            (void)pr::decline_provisional_prefill(settings, "the tensor-parallel pair runs the checkpoint-order rows",
                                                  std::cerr);
            // The line states what TpRank is handed below (the resolved cells), not the environment.
            std::printf("rank%u pair arithmetic=%s%s%s%s\n", rank,
                        settings.decoded_tile ? "decoded-tile" : "checkpoint-order",
                        settings.decoded_tile && settings.index_bf16 ? " index=bf16" : "",
                        program_before && !settings.prompt_e4m3_f16 ? " provisional_prefill=incumbent" : "",
                        settings.prompt_e4m3_f16 ? " prompt=e4m3-prompt-f16-v1" : "");
            dev::decline_rot_lut_route(rot_lut, "the tensor-parallel pair has no rot-lut stage form", std::cerr);
            return tp_run(settings, chats, generate, plan, std::move(opened), sampling_policy);
        }
        link = std::make_unique<strix::pair::DeviceLink>(rank, 0x45524E50ULL /* "ERNP" */, std::move(opened), "ernie-pair");
        const auto agreed = link->agree_link();
        std::fprintf(stderr, "ernie-pair link agreed: transfer=%s device_crc=%d crc_elided=%d\n",
                     strix::pair::transfer_mode_name(static_cast<std::uint64_t>(agreed.transfer)),
                     agreed.device_crc ? 1 : 0, agreed.crc_elided ? 1 : 0);
    }

    // Probes of the native rank: host trace per layer, seam digest of the prompt rows.
    std::unique_ptr<Tracer> tracer;
    Digest digest;
    dev::Probe probe;
    if (trace) {
        probe.begin = [&](const pr::StepInfo& info) {
            if (info.first()) tracer = std::make_unique<Tracer>(
                info.chat < chats.size() ? chats[info.chat].hidden : std::string(), info.chat);
            if (tracer) tracer->step(info.position, info.phase == Phase::prefill);
        };
        probe.observer = [&](unsigned l, const float* a, const float* b, unsigned n) {
            if (tracer && tracer->active()) tracer->layer(l, a, b, n);
        };
        probe.end = [&] { if (tracer && tracer->active()) tracer->end_step(); };
    }
    if (seam_witness) {
        probe.seam = [&](const pr::StepInfo& info, std::span<const float> rows) {
            if (!info.first()) return;
            digest = Digest{};
            digest.add(rows);
            if (rank == 1U)
                std::printf("rank1 chat %u seam_digest sum=%.9g sumsq=%.9g n=%zu\n",
                            info.chat, digest.sum, digest.squares, digest.count);
        };
    }
    // Flow-shop timeline of each prompt (host clock, per window): wait = idle on the input frame, sync = seam load + fence
    // (consumer) or seal (producer), enqueue = the forward call.
    probe.prefill = [&](const strix::pair::layers::PrefillStats& s) {
        std::printf("rank%u prefill windows=%zu total_ms=%.1f wait_ms=%.1f seal_ms=%.1f", rank, s.window_ms.size(), s.total_ms,
                    s.wait_ms, s.seal_ms);
        for (std::size_t w = 0; w < s.window_ms.size(); ++w)
            std::printf(" w%zu=%.1f/%.1f/%.1f", w, s.wait_window_ms[w], s.sync_window_ms[w], s.enqueue_window_ms[w]);
        std::printf("\n");
    };

    std::fprintf(stderr, "ernie profile %s\n", pr::profile_json(settings).c_str());
    std::fprintf(stderr, "ernie prefill_program=%llu\n", static_cast<unsigned long long>(pr::prompt_program(settings)));
    const auto t_load = clock_type::now();
    dev::HipRank device(settings, std::move(probe));
    const dev::RankRotLut rot_lut_device(device, rot_lut, std::cerr);
    std::printf("ernie rank %u expert_storage %s\n", rank, settings.expert_pack.empty() ? "checkpoint" : "sp2");
    std::printf("ernie rank %u ready layers [%u, %u) device GiB=%.2f load s=%.1f epoch_ms=%lld\n", rank, device.first(), device.last(),
                double(device.weights().device_bytes()) / 1073741824.0, ms_since(t_load) / 1000.0,
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()));
    std::fflush(stdout);

    if (!replay_dir.empty()) return replay(device.forward(), replay_dir, replay_rows, device.stream());

    if (!step_lengths.empty()) return step_timing(device.forward(), rank, step_lengths, settings.context, device.stream());
    if (!decode_lengths.empty()) return decode_timing(device, decode_lengths, settings.context);

    const std::string draft_mode(settings.draft_depth == 0U ? std::string_view("off") : pr::draft_mode(settings));
    dev::DsparkBinding draft(device, draft_mode);
    if (rank == 0U) {
        unsigned all_equal = 0, with_expect = 0;
        for (std::size_t c = 0; c < chats.size(); ++c) {
            const auto& chat = chats[c];
            std::vector<std::uint32_t> ids;
            pr::LeadRequest request;
            request.prompt = chat.prompt;
            request.max_tokens = generate;
            request.sampling = sampling_policy;
            request.chat = static_cast<unsigned>(c);
            request.context = settings.context;
            request.window = pr::prompt_window(settings, chat.prompt.size());
            request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
            const auto result = pr::generate(device, *link, request, draft_mode, settings.draft_depth);
            const auto check = strix::receipt::compare_tokens(ids, chat.expect);
            with_expect += !chat.expect.empty();
            all_equal += check.equal();
            std::printf("chat %zu prompt=%zu ttft_ms=%.1f decode_tok_s=%.3f ids_equal=%zu/%zu expected=%zu %s",
                        c, chat.prompt.size(), result.ttft_ms,
                        generate > 1U ? double(generate - 1U) / ((result.total_ms - result.ttft_ms) / 1000.0) : 0.0,
                        check.common, check.actual, check.expected, check.verdict());
            if (seam_witness)
                std::printf(" seam_digest sum=%.9g sumsq=%.9g n=%zu", digest.sum, digest.squares, digest.count);
            std::printf("\nids");
            for (const auto id : ids) std::printf(" %u", id);
            std::printf("\n");
            if (!result.speculation.empty()) std::printf("chat %zu speculation %s\n", c, result.speculation.c_str());
            std::fflush(stdout);
        }
        pr::lead_done(*link);
        link->finish();
        std::printf("RESULT first-token chats=%zu ids_equal_chats=%u\n", chats.size(), all_equal);
        return with_expect == 0U || all_equal == chats.size() ? 0 : 3;
    }

    (void)pr::follow(device, *link, draft.hooks());
    link->finish();
    std::printf("rank1 done\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-ernie-rank: %s\n", e.what());
        return 1;
    }
}
