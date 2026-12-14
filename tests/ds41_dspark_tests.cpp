// DSpark drafter, CPU tests: scalar formats, declared operations against double-precision oracles,
// the greedy verify protocol and a speculative decode simulation whose tokens must equal plain
// greedy decoding for every window policy.

#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "ds41_dspark_model.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/session/stream_readback.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strix::ds41::dspark;
int failures = 0;
void expect(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

struct FakeReadback {
    using Stream = unsigned;
    struct Copy {
        void* dst;
        const void* src;
        std::size_t bytes;
    };
    static inline std::array<Copy, 2U> queued{};
    static inline std::size_t count = 0U;
    static inline unsigned pins = 0U, releases = 0U, waits = 0U;
    static inline bool refuse_pin = false, reject_second_copy = false;

    static void* try_pin(std::size_t bytes) {
        ++pins;
        return refuse_pin ? nullptr : ::operator new(bytes);
    }
    static void unpin(void* memory) {
        ++releases;
        ::operator delete(memory);
    }
    static void copy_to_host(void* dst, const void* src, std::size_t bytes, Stream stream, const char*) {
        if (stream != 7U) throw std::logic_error("copy on the wrong stream");
        if (reject_second_copy && count == 1U) throw std::runtime_error("copy submission failed");
        queued.at(count) = {dst, src, bytes};
        ++count;
    }
    static void wait(Stream stream, const char*) {
        if (stream != 7U) throw std::logic_error("wait on the wrong stream");
        ++waits;
        (void)drain(stream);
    }
    static bool drain(Stream) noexcept {
        for (std::size_t i = 0; i < queued.size(); ++i)  // copy_to_host bounds count (queued.at)
            if (i < count) std::memcpy(queued[i].dst, queued[i].src, queued[i].bytes);
        count = 0U;
        return true;
    }
};

void test_draft_readback() {
    struct Reply {
        decltype(Draft::tokens) tokens;
        decltype(Draft::confidence) confidence;
    };
    const decltype(Draft::confidence) confidence{
        1.0F, -3.0F, -0.0F, std::bit_cast<float>(0x7fc00011U), 0.625F};
    auto tokens = decltype(Draft::tokens){7U, 5U, 3U, 0U, 99U, 1U};
    for (const auto refuse_pin : {false, true}) {
        FakeReadback::refuse_pin = refuse_pin;
        const auto start_pins = FakeReadback::pins;
        const auto start_releases = FakeReadback::releases;
        const auto start_waits = FakeReadback::waits;
        {
            strix::session::StreamReadback<Reply, FakeReadback> staging;
            const auto read = [&] {
                return staging.receive(7U, [&](auto& reply, auto copy) {
                    copy(std::span(reply.tokens), tokens.data(), "test token copy");
                    copy(std::span(reply.confidence), confidence.data(), "test confidence copy");
                }, "test reply completion");
            };
            const auto first = read();
            expect(first.tokens == tokens, "readback preserves every token");
            const auto saved_confidence = std::bit_cast<std::array<std::uint32_t, block_size>>(first.confidence);
            expect(saved_confidence == std::bit_cast<std::array<std::uint32_t, block_size>>(confidence),
                   "readback preserves every confidence bit");
            const auto buffer = FakeReadback::queued[0].dst;
            ++tokens[0];
            const auto second = read();
            expect(second.tokens == tokens && first.tokens[0] + 1U == second.tokens[0], "readback returns independent snapshots");
            expect(buffer == FakeReadback::queued[0].dst, "readback reuses the same host slot");
            expect(FakeReadback::waits == start_waits + 2U, "two replies use exactly two stream fences");
            FakeReadback::reject_second_copy = true;
            bool rejected = false;
            try { (void)read(); }
            catch (const std::runtime_error&) { rejected = true; }
            FakeReadback::reject_second_copy = false;
            expect(rejected && FakeReadback::count == 0U, "failed second submission retires the first copy");
            expect(read().tokens == tokens, "readback can be reused after the failing reply retires");
        }
        expect(FakeReadback::pins == start_pins + 1U, "readback pins once at setup");
        expect(FakeReadback::releases == start_releases + (refuse_pin ? 0U : 1U), "readback releases pinned storage once");
    }
}

void test_pinned_reply_record() {
    struct Reply { std::array<std::uint32_t, 2U> ids; };
    const auto record = [](bool refuse_pin) {
        FakeReadback::refuse_pin = refuse_pin;
        strix::session::StreamReadback<Reply, FakeReadback> staging;
        std::ostringstream out;
        strix::session::record_pinned_reply(staging, out);
        FakeReadback::refuse_pin = false;
        return out.str();
    };
#ifdef _MSC_VER
    (void)_putenv_s("STRIX_ALL_ON_LEVERS", "hip_pinned_replies:STRIX_HIP_PINNED_REPLIES");
#else
    (void)::setenv("STRIX_ALL_ON_LEVERS", "hip_pinned_replies:STRIX_HIP_PINNED_REPLIES", 1);
#endif
    expect(record(false).empty(), "a pinned reply prints no all-on line");
    expect(record(true) == "all-on: lever hip_pinned_replies source=all-on applied=no reason=pinning was refused: "
                           "pageable staging storage\n", "a refused pin prints the exact all-on line");
#ifdef _MSC_VER
    (void)_putenv_s("STRIX_ALL_ON_LEVERS", "");
#else
    (void)::unsetenv("STRIX_ALL_ON_LEVERS");
#endif
    expect(record(true).empty(), "a switch the user set by hand stays silent");
}

void test_f16() {
    std::size_t bad = 0;
    for (std::uint32_t b = 0; b < 65536U; ++b) {
        const auto bits = static_cast<std::uint16_t>(b);
        const std::uint32_t e = (b >> 10U) & 31U, m = b & 1023U;
        double v = e == 0U ? std::ldexp(static_cast<double>(m), -24) : std::ldexp(1.0 + static_cast<double>(m) / 1024.0, static_cast<int>(e) - 15);
        if ((b & 0x8000U) != 0U) v = -v;
        const float got = f16_value(bits);
        if (e == 31U) bad += m == 0U ? !std::isinf(got) : !std::isnan(got);
        else bad += static_cast<double>(got) != v || std::signbit(got) != ((b & 0x8000U) != 0U);
    }
    expect(bad == 0U, "F16 decode is exact for every code (" + std::to_string(bad) + " differ)");
}

void test_e4m3() {
    std::size_t bad = 0;
    for (std::uint32_t c = 0; c < 256U; ++c) {
        const auto code = static_cast<std::uint8_t>(c);
        if ((c & 0x7fU) == 0x7fU) {
            bad += !std::isnan(decode_e4m3(code));
            continue;
        }
        const auto back = encode_e4m3(decode_e4m3(code));
        bad += back != code && !(c == 0x80U && back == 0x80U);
    }
    expect(bad == 0U, "E4M3 encode(decode(c)) == c for every finite code");
    expect(encode_e4m3(1000.0F) == 0x7eU && encode_e4m3(-1000.0F) == 0xfeU, "E4M3 saturates to +-448");
    expect(encode_e4m3(1.0625F) == 0x38U, "E4M3 tie 1.0625 rounds to even (1.0)");
    expect(encode_e4m3(1.1875F) == 0x3aU, "E4M3 tie 1.1875 rounds to even (1.25)");
    expect(encode_e4m3(0.0009765625F) == 0x00U && encode_e4m3(0.0029296875F) == 0x02U, "E4M3 subnormal ties to even");
    // FP8 scale: 2^ceil(log2(amax / 448)).
    expect(scale_value(fp8_scale_code(448.0F)) == 1.0F && scale_value(fp8_scale_code(449.0F)) == 2.0F, "FP8 scale is a ceiling power of two");
    expect(scale_value(fp8_scale_code(0.0F)) == std::ldexp(1.0F, -22), "FP8 scale floors amax at 1e-4");
    // Entries: every value within half an E4M3 step of the scaled input.
    std::mt19937 random(5);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> x(head_dim);
    for (auto& v : x) v = normal(random);
    x[7] = 0.0F; x[40] = 1e-30F;
    std::vector<std::uint8_t> entry(entry_bytes);
    fp8_entry(x, entry);
    double worst = 0.0;
    for (std::uint32_t i = 0; i < head_dim; ++i) {
        const double s = scale_value(entry[head_dim + i / 32U]);
        worst = std::max(worst, std::fabs(static_cast<double>(entry_value(entry, i)) - x[i]) / (s * 448.0));
    }
    expect(worst <= 1.0 / 16.0 + 1e-9, "FP8 entry error within half an E4M3 step of the group range");
}

void test_wave_sum() {
    std::mt19937 random(3);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<float> a(20480);
    for (auto& v : a) v = u(random);
    double exact = 0.0;
    for (const float v : a) exact += v;
    const float got = wave_sum(20480U, [&](std::uint32_t i) { return a[i]; });
    expect(std::fabs(got - exact) < 1e-3, "wave_sum close to the double sum");
    // The order is the declared one: lane partial sums then the butterfly.
    float lanes[32] = {};
    for (std::uint32_t i = 0; i < 20480U; ++i) lanes[i % 32U] += a[i];
    for (std::uint32_t d = 16; d; d /= 2U) {
        float next[32];
        for (std::uint32_t l = 0; l < 32U; ++l) next[l] = lanes[l] + lanes[l ^ d];
        std::copy(next, next + 32, lanes);
    }
    expect(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(lanes[0]), "wave_sum is the declared order");
}

void test_sinkhorn() {
    std::mt19937 random(11);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> scale{0.7F, 1.3F, 2.1F}, base(mix_count);
    for (auto& b : base) b = normal(random);
    double worst = 0.0, worst_oracle = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, mix_count> m{};
        for (auto& v : m) v = 2.0F * normal(random);
        const auto out = sinkhorn_split(m, scale, base);
        // Double-precision oracle of the same algorithm.
        double c[4][4], pre[4], post[4];
        for (int j = 0; j < 4; ++j) {
            pre[j] = 1.0 / (1.0 + std::exp(-(static_cast<double>(m[j]) * scale[0] + base[j]))) + 1e-6;
            post[j] = 2.0 / (1.0 + std::exp(-(static_cast<double>(m[4 + j]) * scale[1] + base[4 + j])));
            for (int k = 0; k < 4; ++k) c[j][k] = static_cast<double>(m[8 + 4 * j + k]) * scale[2] + base[8 + 4 * j + k];
        }
        for (int j = 0; j < 4; ++j) {
            double mx = c[j][0], sum = 0.0;
            for (int k = 1; k < 4; ++k) mx = std::max(mx, c[j][k]);
            for (int k = 0; k < 4; ++k) sum += c[j][k] = std::exp(c[j][k] - mx);
            for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / sum + 1e-6;
        }
        for (int it = 0; it < 20; ++it) {
            if (it)
                for (int j = 0; j < 4; ++j) {
                    const double sum = c[j][0] + c[j][1] + c[j][2] + c[j][3];
                    for (int k = 0; k < 4; ++k) c[j][k] /= sum + 1e-6;
                }
            for (int k = 0; k < 4; ++k) {
                const double sum = c[0][k] + c[1][k] + c[2][k] + c[3][k];
                for (int j = 0; j < 4; ++j) c[j][k] /= sum + 1e-6;
            }
        }
        for (int j = 0; j < 4; ++j) {
            worst_oracle = std::max({worst_oracle, std::fabs(out[static_cast<std::size_t>(j)] - pre[j]),
                                     std::fabs(out[static_cast<std::size_t>(4 + j)] - post[j])});
            double column = 0.0;
            for (int k = 0; k < 4; ++k) {
                worst_oracle = std::max(worst_oracle, std::fabs(out[static_cast<std::size_t>(8 + 4 * j + k)] - c[j][k]));
                column += out[static_cast<std::size_t>(8 + 4 * k + j)];
            }
            worst = std::max(worst, std::fabs(column - 1.0)); // ends with a column pass
        }
    }
    expect(worst < 2e-3, "Sinkhorn comb columns sum to 1 within 2e-3 (" + std::to_string(worst) + ")");
    expect(worst_oracle < 1e-5, "Sinkhorn split within 1e-5 of the double oracle (" + std::to_string(worst_oracle) + ")");
}

void test_rope() {
    const auto row = rope_row(1000);
    double worst = 0.0;
    for (std::uint32_t i = 0; i < 32U; ++i) {
        const double a = 1000.0 / std::pow(10000.0, 2.0 * i / 64.0);
        worst = std::max({worst, std::fabs(row.c[i] - std::cos(a)), std::fabs(row.s[i] - std::sin(a))});
    }
    expect(worst < 1e-7, "RoPE table is the rounded double table");
    std::mt19937 random(2);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> x(2U * 512U), y;
    for (auto& v : x) v = normal(random);
    y = x;
    apply_rope(y, 2, 512, 77, false);
    double changed = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) changed = std::max(changed, static_cast<double>(std::fabs(x[i] - y[i])));
    apply_rope(y, 2, 512, 77, true);
    double back = 0.0, untouched = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        back = std::max(back, static_cast<double>(std::fabs(x[i] - y[i])));
        if (i % 512U < 448U) untouched = std::max(untouched, static_cast<double>(std::fabs(x[i] - y[i])));
    }
    expect(changed > 0.1 && back < 1e-5 && untouched == 0.0, "RoPE rotates only the last 64 dims and inverts");
}

// Block attention against a double-precision softmax-with-sink over the same decoded keys.
void test_block_attention() {
    std::mt19937 random(9);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (const std::uint64_t first : {0ULL, 5ULL, 140ULL}) {
        Ring ring;
        std::vector<float> v(head_dim);
        for (std::uint64_t p = 0; p < first; ++p) {
            for (auto& x : v) x = normal(random);
            fp8_entry(v, std::span<std::uint8_t>(ring.entries).subspan((p % window) * entry_bytes, entry_bytes));
        }
        ring.next = first;
        const std::uint32_t rows = block_size;
        std::vector<std::uint8_t> block(static_cast<std::size_t>(rows) * entry_bytes);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (auto& x : v) x = normal(random);
            fp8_entry(v, std::span<std::uint8_t>(block).subspan(static_cast<std::size_t>(r) * entry_bytes, entry_bytes));
        }
        std::vector<float> q(static_cast<std::size_t>(rows) * q_width), sinks(heads);
        for (auto& x : q) x = 3.0F * normal(random);
        for (auto& x : sinks) x = normal(random);
        const auto o = block_attention(q, rows, ring, block, sinks, first);
        // Oracle.
        const std::uint64_t oldest = first > window ? first - window : 0U;
        std::vector<const std::uint8_t*> keys;
        for (std::uint64_t p = oldest; p < first; ++p) keys.push_back(ring.entries.data() + (p % window) * entry_bytes);
        for (std::uint32_t r = 0; r < rows; ++r) keys.push_back(block.data() + static_cast<std::size_t>(r) * entry_bytes);
        std::vector<double> ref(o.size());
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t h = 0; h < heads; ++h) {
                const float* qh = q.data() + (static_cast<std::size_t>(r) * heads + h) * head_dim;
                std::vector<double> s(keys.size());
                double mx = -1e300;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    double dot = 0.0;
                    for (std::uint32_t d = 0; d < head_dim; ++d)
                        dot += static_cast<double>(qh[d]) * entry_value(std::span<const std::uint8_t>(keys[j], entry_bytes), d);
                    s[j] = dot / std::sqrt(512.0);
                    mx = std::max(mx, s[j]);
                }
                double sum = std::exp(static_cast<double>(sinks[h]) - mx);
                for (auto& x : s) sum += x = std::exp(x - mx);
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (std::size_t j = 0; j < keys.size(); ++j)
                        acc += s[j] * entry_value(std::span<const std::uint8_t>(keys[j], entry_bytes), d);
                    ref[(static_cast<std::size_t>(r) * heads + h) * head_dim + d] = acc / sum;
                }
            }
        // Inverse RoPE of the oracle in double.
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t h = 0; h < heads; ++h)
                for (std::uint32_t i = 0; i < 32U; ++i) {
                    const double a = static_cast<double>(first + r) / std::pow(10000.0, 2.0 * i / 64.0);
                    double& x0 = ref[(static_cast<std::size_t>(r) * heads + h) * head_dim + 448U + 2U * i];
                    double& x1 = ref[(static_cast<std::size_t>(r) * heads + h) * head_dim + 449U + 2U * i];
                    const double p = x0, b = x1;
                    x0 = p * std::cos(a) + b * std::sin(a);
                    x1 = b * std::cos(a) - p * std::sin(a);
                }
        double worst = 0.0, scale = 0.0;
        for (std::size_t i = 0; i < o.size(); ++i) {
            worst = std::max(worst, std::fabs(o[i] - ref[i]));
            scale = std::max(scale, std::fabs(ref[i]));
        }
        expect(worst <= 1e-5 * std::max(1.0, scale), "block attention (next " + std::to_string(first) + ") within 1e-5 of the double oracle (" +
                                                          std::to_string(worst) + ")");
    }
}

void test_verify() {
    const std::vector<std::uint32_t> d{4, 5, 6};
    expect(verify_greedy(d, std::vector<std::uint32_t>{4, 5, 6, 7}).accepted == 3U &&
               verify_greedy(d, std::vector<std::uint32_t>{4, 5, 6, 7}).next_token == 7U,
           "all drafts accepted gives the bonus token");
    const auto partial = verify_greedy(d, std::vector<std::uint32_t>{4, 9, 6, 7});
    expect(partial.accepted == 1U && partial.committed_rows == 2U && partial.next_token == 9U, "first mismatch stops acceptance");
    const auto none = verify_greedy(std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{3});
    expect(none.accepted == 0U && none.next_token == 3U, "a one-row window is a plain target step");
    const std::array<float, 5> high{4, 4, 4, 4, 4}, low{-4, -4, -4, -4, -4};
    const std::array<float, 6> flat{1, 1, 1, 1, 1, 1}, steep{1.0F, 1.3F, 1.6F, 1.9F, 2.2F, 2.5F};
    expect(choose_drafts(high, steep, 0) == 5U, "confident drafts fill the window");
    expect(choose_drafts(low, steep, 0) == 0U, "unconfident drafts are not verified");
    expect(choose_drafts(low, steep, 2) == 2U && choose_drafts(high, flat, 0) == 5U, "the minimum is honoured; free confident drafts fill the window");
}

// Toy speculative decoding: the target is a deterministic function of the last three tokens; the
// drafter guesses with errors. Every policy must reproduce plain greedy decoding exactly.
std::uint32_t toy_target(const std::vector<std::uint32_t>& seq, std::size_t end) {
    const std::uint32_t a = seq[end - 1U], b = end > 1U ? seq[end - 2U] : 0U, c = end > 2U ? seq[end - 3U] : 0U;
    return (a * 2654435761U ^ b * 40503U ^ c * 97U) % 61U;
}
void test_speculative_simulation() {
    std::vector<std::uint32_t> greedy{1, 2, 3};
    while (greedy.size() < 400U) greedy.push_back(toy_target(greedy, greedy.size()));
    for (int policy = 0; policy < 4; ++policy) {
        std::mt19937 random(static_cast<unsigned>(policy) + 100U);
        std::uniform_real_distribution<float> u(0.0F, 1.0F);
        std::vector<std::uint32_t> seq{1, 2, 3, 0};
        seq.back() = toy_target(seq, 3); // first generated token (the prefill's output)
        std::uint64_t drafter_next = 3, windows = 0, appended = 0; // drafter holds rows for positions < next
        while (seq.size() < 400U) {
            const std::size_t p = seq.size() - 1U; // position of the last committed token t
            expect(drafter_next == p, "drafter rows end right before the last token");
            // Draft: block from t at p; guesses for p + 1 .. p + 5, correct with probability 0.7.
            std::vector<std::uint32_t> guess(seq), drafts;
            std::array<float, 5> confidence{};
            for (std::uint32_t j = 0; j < block_size; ++j) {
                std::uint32_t g = toy_target(guess, guess.size());
                if (u(random) > 0.7F) g = (g + 1U) % 61U;
                guess.push_back(g);
                drafts.push_back(g);
                confidence[j] = u(random) * 4.0F - 1.0F;
            }
            const std::array<float, 6> cost{1.0F, 1.2F, 1.4F, 1.6F, 1.8F, 2.0F};
            const std::uint32_t k = policy == 3 ? choose_drafts(confidence, cost, 0) : static_cast<std::uint32_t>(policy * 2 + 1);
            drafts.resize(std::min<std::uint32_t>(k, block_size));
            // Target window: rows t, d_1..d_k; target[j] = greedy token after row j.
            std::vector<std::uint32_t> window_seq(seq.begin(), seq.end()), target;
            for (std::size_t j = 0; j <= drafts.size(); ++j) {
                target.push_back(toy_target(window_seq, window_seq.size()));
                if (j < drafts.size()) window_seq.push_back(drafts[j]);
            }
            const auto v = verify_greedy(drafts, target);
            for (std::uint32_t j = 0; j < v.accepted; ++j) seq.push_back(drafts[j]);
            seq.push_back(v.next_token);
            drafter_next += v.committed_rows; // main rows of window rows 0..accepted
            appended += v.committed_rows;
            ++windows;
        }
        seq.resize(400U);
        expect(seq == greedy, "policy " + std::to_string(policy) + ": speculative tokens equal plain greedy");
        expect(appended + 3U == drafter_next, "drafter rows are appended exactly once");
        std::cout << "speculative simulation, policy " << policy << ": " << windows << " windows for 396 tokens, tokens identical\n";
    }
}

// The speculative driver with a toy target (its position-indexed history is the target state) and a
// toy drafter that guesses with errors: tokens equal generate_greedy, rows are appended once each.
struct ToyTarget final : SpeculativeTarget {
    std::vector<std::uint32_t> seq;
    std::uint32_t step(std::uint32_t token) override {
        seq.push_back(token);
        return toy_target(seq, seq.size());
    }
    void main_hidden(std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0F);
        out[0] = static_cast<float>(seq.size() - 1U); // the row's position
        out[1] = static_cast<float>(seq.back());
    }
};
struct ToyDrafter final : Drafter {
    std::vector<std::uint32_t> history; // tokens of the appended rows, in position order
    std::mt19937 random{7};
    bool rows_ok = true;
    void append(std::span<const float> rows, std::uint32_t count) override {
        for (std::uint32_t r = 0; r < count; ++r) {
            rows_ok = rows_ok && rows[static_cast<std::size_t>(r) * main_width] == static_cast<float>(history.size());
            history.push_back(static_cast<std::uint32_t>(rows[static_cast<std::size_t>(r) * main_width + 1U]));
        }
    }
    Draft draft(std::uint32_t token) override {
        Draft d;
        d.tokens[0] = token;
        std::vector<std::uint32_t> guess(history);
        guess.push_back(token);
        std::uniform_real_distribution<float> u(0.0F, 1.0F);
        for (std::uint32_t j = 0; j < block_size; ++j) {
            std::uint32_t g = toy_target(guess, guess.size());
            const bool wrong = u(random) > 0.75F;
            if (wrong) g = (g + 1U) % 61U;
            guess.push_back(g);
            d.tokens[j + 1U] = g;
            // An informative but noisy confidence (overlapping ranges), as the confidence head should be.
            d.confidence[j] = wrong ? u(random) * 3.0F - 2.0F : u(random) * 3.0F;
        }
        return d;
    }
};
void test_driver() {
    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5};
    ToyTarget plain;
    const auto greedy = generate_greedy(plain, prompt, 300);
    for (const char* window : {"fixed:0", "fixed:1", "fixed:3", "fixed:5", "auto", "survival", "controller"}) {
        WindowPolicy policy;
        if (std::string(window) == "controller") policy.controller = std::make_shared<WindowController>();
        else if (std::string(window).rfind("auto", 0) == 0) policy.automatic = true;
        else if (std::string(window).rfind("survival", 0) == 0) policy.survival = std::make_shared<SurvivalController>(policy.cost);
        else policy.drafts = static_cast<std::uint32_t>(std::stoul(std::string(window).substr(6)));
        ToyTarget target;
        ToyDrafter drafter;
        SpeculativeStats stats;
        const auto tokens = generate_speculative(target, drafter, prompt, 300, policy, &stats);
        expect(tokens == greedy, std::string("driver, window ") + window + ": tokens equal target-only greedy");
        // Every committed row is appended once, in order; the target was fed exactly the committed tokens.
        expect(drafter.rows_ok && drafter.history.size() <= target.seq.size(), std::string("driver, window ") + window + ": rows appended in order");
        std::cout << "driver, window " << window << ": " << stats.windows << " windows, " << stats.accepted << " of " << stats.verified
                  << " drafts accepted, " << stats.target_steps << " target steps, tokens identical\n";
    }
}

// The window controller: measured costs with interpolation, the initial sweep, the gate against single steps,
// exploration every 16th decision, and the same decisions for two copies fed the same inputs (the two ranks).
void test_controller() {
    WindowController::Costs c;
    c.verify[1] = 0.050F;
    c.verify[6] = 0.088F;
    c.draft = 0.007F;
    WindowController w;
    w.set_costs(c);
    expect(std::abs(w.verify_cost(3) - (0.050 + 0.038 * 2.0 / 5.0)) < 1e-6, "controller: R3 interpolated between R1 and R6");
    c.verify[6] = 0.0F;
    c.verify[4] = 0.070F;
    w.set_costs(c);
    expect(std::abs(w.verify_cost(6) - (0.070 + 2.0 * (0.070 - 0.050) / 3.0)) < 1e-6, "controller: R6 extrapolated from R1 and R4");
    c.verify[4] = 0.0F;
    w.set_costs(c);
    expect(std::abs(w.verify_cost(2) - 0.050 * 1.15) < 1e-6, "controller: only R1 measured, +15 % per row");
    // Sweep: the first five windows verify 5, 4, 3, 2, 1 drafts whatever the drafts say.
    Draft d{};
    for (std::uint32_t k = 5; k >= 1; --k) {
        expect(w.draft_next(), "controller: the sweep drafts");
        expect(w.choose(d) == k, "controller: sweep order");
        w.observe(d, k, 0);  // every first draft wrong
    }
    // With every draft wrong so far, single steps win, except the exploration decision every 16th time.
    std::uint32_t drafted = 0;
    for (std::uint32_t i = 0; i < 64; ++i) drafted += w.draft_next();
    expect(drafted >= 3U && drafted <= 5U, "controller: low survival -> single steps, explored every 16th decision");
    // Good drafts: survival rises, the gate opens and long windows win.
    WindowController g, g2;
    c.verify[6] = 0.088F;
    g.set_costs(c), g2.set_costs(c);
    for (std::uint32_t k = 5; k >= 1; --k) {
        (void)g.draft_next(), (void)g2.draft_next();
        (void)g.choose(d), (void)g2.choose(d);
    }
    for (int i = 0; i < 40; ++i) {
        d.confidence.fill(3.0F);
        g.observe(d, 5, 5), g2.observe(d, 5, 5);
    }
    expect(g.draft_next(), "controller: high survival drafts");
    (void)g2.draft_next();
    d.confidence.fill(3.0F);
    expect(g.choose(d) == 5U, "controller: high survival verifies all five drafts");
    (void)g2.choose(d);
    bool same = true;
    for (int i = 0; i < 100; ++i) {
        d.confidence.fill(static_cast<float>(i % 7) - 2.0F);
        const bool a = g.draft_next(), b = g2.draft_next();
        (void)g.draft_next(), (void)g2.draft_next();
        same = same && a == b;
        const auto ka = g.choose(d), kb = g2.choose(d);
        same = same && ka == kb;
        g.observe(d, ka, i % 4), g2.observe(d, kb, i % 4);
    }
    expect(same, "controller: two copies fed the same inputs decide alike (ranks)");
    std::cout << "controller: costs, sweep, gate, exploration and rank symmetry ok\n";
}

// Batch window controller: cost model, stage 1 (who drafts) and stage 2 (rows) under the row budget, exploration,
// per-request survival, and a toy batch whose every request must end with its greedy tokens.
void test_batch_controller() {
    BatchWindowController w(4);
    BatchWindowController::Costs c;
    c.plain[1] = 0.0383F, c.plain[2] = 0.0465F, c.plain[4] = 0.0604F;
    c.row = 0.0048F, c.draft = 0.0075F, c.extra = 0.0F;
    w.set_costs(c);
    expect(std::abs(w.plain_cost(3) - (0.0465 + 0.0604) / 2.0) < 1e-6, "batch controller: plain[3] interpolated");
    const std::uint32_t rows22[2] = {2, 2};
    expect(std::abs(w.step_cost(rows22, 2) - (0.0465 + 2 * 0.0048 + 2 * 0.0075)) < 1e-6, "batch controller: step cost of two drafted windows");
    const std::uint32_t slots[4] = {0, 1, 2, 3}, limit[4] = {6, 6, 6, 6};
    // nothing observed yet: the pooled prior (1 + 0) / (2 + 0) = 0.5 per depth
    // every request accepts everything: requests 0 and 1 draft long windows
    Draft good{};
    good.confidence.fill(4.0F);
    for (int i = 0; i < 64; ++i) w.observe(0, good, 5, 5), w.observe(1, good, 5, 5);
    // request 2 rejects its first draft every time, request 3 is new (pooled prior)
    for (int i = 0; i < 64; ++i) w.observe(2, good, 1, 0);
    const auto who = w.plan_drafts(std::span(slots, 3), std::span(limit, 3), 8);
    // (8 rows for 3 requests: one long window, one draft call, beats two medium ones)
    expect(who.size() == 3U && (who[0] || who[1]) && !who[2], "batch controller: stage 1 drafts a request that accepts, not the one that rejects");
    std::vector<Draft> drafts(3, good);
    const auto rows = w.choose_rows(std::span(slots, 3), std::span(limit, 3), 8, who, drafts);
    std::uint32_t total = 0;
    for (const auto r : rows) total += r;
    expect(total <= 8U && rows[2] == 1U && rows[0] + rows[1] >= 6U, "batch controller: stage 2 gives the budget to the good window");
    // expensive drafts: plain steps win (no exploration on these plans)
    BatchWindowController e(2);
    c.draft = 0.5F;
    e.set_costs(c);
    bool any = false;
    for (int i = 0; i < 15; ++i) {
        const auto d = e.plan_drafts(std::span(slots, 2), std::span(limit, 2), 8);
        any = any || d[0] || d[1];
    }
    expect(!any, "batch controller: drafts dearer than their tokens -> plain rows");
    const auto ex = e.plan_drafts(std::span(slots, 2), std::span(limit, 2), 8);
    expect((ex[0] ? 1 : 0) + (ex[1] ? 1 : 0) == 1, "batch controller: every 16th plan explores (one request drafts)");
    const std::uint32_t one[2] = {1, 1};
    const auto noroom = e.plan_drafts(std::span(slots, 2), std::span(one, 2), 8);
    expect(!noroom[0] && !noroom[1], "batch controller: no room, no draft");
    // the measured prior (seed) and the request's own evidence (design notes)
    {
        BatchWindowController s(2);
        s.set_costs(c);
        Draft low{};
        low.confidence.fill(-0.5F);  // a never-verified bin: the unseen default 0.5 (pooled q 0.5)
        expect(std::abs(s.probability(3, -0.5F) - 0.5) < 1e-9, "batch controller: unseen bin = default");
        BatchWindowController::BinTable seen{}, hits{};
        for (auto& r : seen) r.fill(32U);
        for (auto& r : hits) r.fill(24U);
        s.seed(seen, hits);
        expect(std::abs(s.probability(3, -0.5F) - 0.75) < 0.01, "batch controller: the seeded bin carries the measured rate");
        BatchWindowController::BinTable bad{};
        bad[0][0] = 1U;
        bool threw = false;
        try {
            s.seed(BatchWindowController::BinTable{}, bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "batch controller: a seed with hits > seen is refused");
        // a request that accepts everything: with its evidence on, stage 2 gives it at least as many rows as without
        const std::uint32_t sl[1] = {0}, lim[1] = {6};
        const std::vector<bool> drafted(1, true);
        const std::vector<Draft> dd(1, low);
        for (int i = 0; i < 6; ++i) s.observe(0, low, 5, 5);
        const auto r0 = s.choose_rows(std::span(sl, 1), std::span(lim, 1), 8, drafted, dd);
        s.set_request_weight(4.0);
        const auto r1 = s.choose_rows(std::span(sl, 1), std::span(lim, 1), 8, drafted, dd);
        expect(r1[0] >= r0[0] && r1[0] == 6U, "batch controller: the request's own full acceptance lengthens its window");
    }
    // the local search (more than 4 requests) respects the budget and finds the obvious plan
    BatchWindowController big(8);
    c.draft = 0.0075F;
    c.plain[8] = 0.0897F;
    big.set_costs(c);
    Draft poor{};
    poor.confidence.fill(-1.5F);  // the confidence head tells the poor drafts apart (stage 2 is calibrated on it)
    for (std::uint32_t s = 0; s < 8; ++s)
        for (int i = 0; i < 64; ++i) big.observe(s, s < 2U ? good : poor, 5, s < 2U ? 5U : 0U);
    const std::uint32_t slots8[8] = {0, 1, 2, 3, 4, 5, 6, 7}, limit8[8] = {6, 6, 6, 6, 6, 6, 6, 6};
    std::vector<bool> all(8, true);
    std::vector<Draft> d8(8, poor);
    d8[0] = good, d8[1] = good;
    const auto r8 = big.choose_rows(slots8, limit8, 12, all, d8);
    total = 0;
    for (const auto r : r8) total += r;
    expect(total <= 12U && r8[0] + r8[1] > 2U, "batch controller: local search under a 12-row budget");
    // toy batch: requests with their own greedy text and drafts right with probability q_i; any plan the controller
    // makes, every request must end with exactly its greedy text
    std::mt19937 rng(7);
    const std::uint32_t n = 3, length = 200;
    std::vector<std::vector<std::uint32_t>> text(n);
    for (auto& t : text)
        for (std::uint32_t k = 0; k < length + 8U; ++k) t.push_back(static_cast<std::uint32_t>(rng() % 1000U));
    // Preserve the original seeded inputs and draft stream, then remove the
    // eight lookahead tokens so an overlong request fails the bounds checks.
    for (auto& t : text) t.resize(length);
    const double q[n] = {0.95, 0.6, 0.1};
    std::vector<std::vector<std::uint32_t>> out(n, std::vector<std::uint32_t>{});
    BatchWindowController toy(n);
    c.plain[3] = 0.053F;
    toy.set_costs(c);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uint64_t windows = 0;
    for (;;) {
        // Retire finished requests. A plain row still consumes a target token,
        // even while another request is catching up.
        std::vector<std::uint32_t> sl, lim;
        for (std::uint32_t slot = 0; slot < n; ++slot) {
            if (out[slot].size() >= length) continue;
            sl.push_back(slot);
            lim.push_back(std::min(block_size + 1U, length - static_cast<std::uint32_t>(out[slot].size())));
        }
        if (sl.empty()) break;
        const auto dr = toy.plan_drafts(sl, lim, 8);
        std::vector<Draft> ds(sl.size());
        for (std::size_t i = 0; i < sl.size(); ++i) {
            const auto slot = sl[i];
            const auto at = out[slot].size();
            ds[i].tokens[0] = at ? out[slot].back() : 0U;
            for (std::uint32_t j = 1; j < lim[i]; ++j) {
                const bool right = u(rng) < q[slot];
                ds[i].tokens[j] = right ? text[slot].at(at + j - 1U) : 5000U + j;
                ds[i].confidence[j - 1U] = right ? 3.0F : -1.0F;
            }
        }
        const auto R = toy.choose_rows(sl, lim, 8, dr, ds);
        std::uint32_t tot = 0;
        for (std::size_t i = 0; i < sl.size(); ++i) {
            const auto slot = sl[i];
            tot += R[i];
            expect(R[i] >= 1U && R[i] <= lim[i] && (R[i] == 1U || dr[i]), "batch controller: rows within the request's limit, windows only if drafted");
            const auto at = out[slot].size();
            std::uint32_t accepted = 0;
            while (accepted + 1U < R[i] && ds[i].tokens.at(accepted + 1U) == text[slot].at(at + accepted)) ++accepted;
            for (std::uint32_t j = 0; j <= accepted; ++j) out[slot].push_back(text[slot].at(at + j));
            if (dr[i]) toy.observe(slot, ds[i], std::max(R[i] - 1U, 1U), R[i] > 1U ? accepted : 0U);
            windows += R[i] > 1U;
        }
        expect(tot <= 8U, "batch controller: the step's rows fit the budget");
    }
    expect(out == text && windows > 0U, "batch controller: toy batch ends with every request's greedy text");
    expect(toy.slot_survival(0, 0) > toy.slot_survival(2, 0) + 0.3, "batch controller: per-request survival separates the requests");
    std::cout << "batch controller: costs, two stages, budget, exploration, local search and toy batch ok\n";
}

// The host drafter on the real weights (STRIX_DS41_Q2_GGUF, STRIX_DS41_DSPARK_GGUF): the same inputs as
// the device fixture; with STRIX_DS41_DSPARK_DUMP the inputs and outputs are written for the
// independent float64 oracle.
void run_real_host(const std::string& q2, const std::string& dspark, const std::string& dir) {
    using namespace ds41_dspark_test;
    const auto t0 = std::chrono::steady_clock::now();
    const auto model = load_model({q2, dspark});
    const auto& w = model->w;
    const auto seed = normal_values(static_cast<std::size_t>(130) * main_width, 1.0F, 77);
    dump(dir, "main_hidden_seed.f32", seed.data(), seed.size() * 4U);
    State state;
    const auto main_x = main_rows(w, seed, 130);
    append(w, state, std::span<const float>(main_x).first(static_cast<std::size_t>(128) * hidden), 128);
    append(w, state, std::span<const float>(main_x).subspan(static_cast<std::size_t>(128) * hidden), 2);
    const auto t1 = std::chrono::steady_clock::now();
    const auto d1 = draft(w, state, 1000U, true);
    const auto t2 = std::chrono::steady_clock::now();
    dump(dir, "draft1_logits.f32", d1.logits.data(), d1.logits.size() * 4U);
    dump(dir, "draft1_tokens.u32", d1.tokens.data(), d1.tokens.size() * 4U);
    for (std::uint32_t s = 0; s < stages; ++s)
        dump(dir, "draft1_stage" + std::to_string(s) + ".f32", d1.stage_out[s].data(), d1.stage_out[s].size() * 4U);
    dump(dir, "draft1_confidence.f32", d1.confidence.data(), d1.confidence.size() * 4U);
    const auto accepted = normal_values(static_cast<std::size_t>(3) * main_width, 1.0F, 78);
    dump(dir, "main_hidden_accepted.f32", accepted.data(), accepted.size() * 4U);
    append(w, state, main_rows(w, accepted, 3), 3);
    const auto d2 = draft(w, state, d1.tokens[3], true);
    dump(dir, "draft2_logits.f32", d2.logits.data(), d2.logits.size() * 4U);
    dump(dir, "draft2_tokens.u32", d2.tokens.data(), d2.tokens.size() * 4U);
    for (std::uint32_t s = 0; s < stages; ++s)
        dump(dir, "draft2_stage" + std::to_string(s) + ".f32", d2.stage_out[s].data(), d2.stage_out[s].size() * 4U);
    std::cout << "host drafter on the real weights: load + 130 main rows + seeding "
              << std::chrono::duration<double>(t1 - t0).count() << " s, one host draft step " << std::chrono::duration<double>(t2 - t1).count()
              << " s\ndraft 1 tokens";
    for (const auto t : d1.tokens) std::cout << ' ' << t;
    std::cout << ", confidence";
    for (const auto c : d1.confidence) std::cout << ' ' << c;
    std::cout << "\ndraft 2 tokens";
    for (const auto t : d2.tokens) std::cout << ' ' << t;
    std::cout << '\n';
}

} // namespace

int main() {
    {
        using namespace strix::ds41::dspark;
        expect(vocabulary_asset_files("files:a.bin,b.bin") == std::vector<std::string>{"a.bin", "b.bin"}, "fixed vocabulary inventory");
        expect(vocabulary_asset_files("full").empty(), "full vocabulary has no files");
        for (const auto* spec : {"auto:/missing", "auto:/irrelevant-loop"}) {
            bool refused = false;
            try { (void)vocabulary_asset_files(spec); }
            catch (const std::exception& e) { refused = std::string(e.what()).find("session cache: auto vocabulary") != std::string::npos; }
            expect(refused, "auto session vocabulary must refuse without traversing directory");
        }
        const auto dir = std::filesystem::temp_directory_path() / ("ds41-auto-session-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(dir);
        const std::uint32_t id = 7;
        std::ofstream(dir / "core48k.bin", std::ios::binary).write(reinterpret_cast<const char*>(&id), sizeof(id));
        const auto spec = "auto:" + dir.string();
        const auto before = choose_vocabulary(spec, {}).vocabulary.extra;
        std::ofstream(dir / "README") << "irrelevant";
#ifndef _WIN32
        std::filesystem::create_symlink("loop", dir / "loop");
#endif
        expect(choose_vocabulary(spec, {}).vocabulary.extra == before, "ordinary auto ignores README and irrelevant symlink loop");
        bool refused = false;
        try { (void)vocabulary_asset_files(spec); }
        catch (const std::exception& e) { refused = std::string(e.what()).find("session cache: auto vocabulary") != std::string::npos; }
        expect(refused, "session auto refuses before directory inventory");
        std::filesystem::remove_all(dir);
        expect(choose_vocabulary("full", {}).label == "full", "ordinary vocabulary selection unchanged");
    }

    test_f16();
    test_draft_readback();
    test_pinned_reply_record();
    test_e4m3();
    test_wave_sum();
    test_sinkhorn();
    test_rope();
    test_block_attention();
    test_verify();
    test_speculative_simulation();
    test_driver();
    test_controller();
    test_batch_controller();
    const char* q2 = ::strix::levers::raw("STRIX_DS41_Q2_GGUF");
    const char* dspark = ::strix::levers::raw("STRIX_DS41_DSPARK_GGUF");
    const char* dir = ::strix::levers::raw("STRIX_DS41_DSPARK_DUMP");
    if (q2 && *q2 && dspark && *dspark) run_real_host(q2, dspark, dir ? dir : "");
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ds41 dspark CPU tests passed\n";
    return 0;
}
